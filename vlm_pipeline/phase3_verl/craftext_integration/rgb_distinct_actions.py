"""An exact masked categorical policy over the SLM's Crafter action strings."""

import numpy as np
import torch
from sample_factory.algo.utils.tensor_dict import TensorDict
from torch.nn.utils.rnn import pad_sequence

from eval_slm_rgb_env import HORIZON, PLANS, TOP_K
from slm_plan_text import EOS, NAMES, parse_plan


def action_strings(text):
    return [text.encode(name + ",", add_special_tokens=False) for name in NAMES]


def left_pad(rows, device):
    ids = pad_sequence([torch.tensor(row[::-1], dtype=torch.long) for row in rows], batch_first=True).flip(1)
    lengths = torch.tensor([len(row) for row in rows])[:, None]
    mask = torch.arange(ids.shape[1], 0, -1)[None, :] <= lengths
    return ids.to(device), mask.to(device)


def model_prompt(learner, model, images, context, context_mask):
    visual, mask, _ = model.prefix(*learner.inputs(images))
    return torch.cat((visual, model.embed(context).float()), 1), torch.cat((mask, context_mask), 1)


def positions(mask):
    return (mask.long().cumsum(1) - 1).clamp_min(0)


def action_log_weights(learner, model, images, context, context_mask):
    """Sum log probabilities of the canonical name and delimiter, before action masking."""
    device = images.device
    words = [torch.tensor(row, device=device) for row in action_strings(learner.tokenizer)]
    lengths = torch.tensor([len(row) for row in words], device=device)
    tokens = pad_sequence(words, batch_first=True)
    mask = torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]
    count = len(tokens)
    scores = []
    for frames, ids, ids_mask in zip(images.split(8), context.split(8), context_mask.split(8), strict=True):
        prefix, prefix_mask = model_prompt(learner, model, frames, ids, ids_mask)
        batch = len(frames)
        text = tokens.repeat(batch, 1)
        masks = torch.cat((prefix_mask.repeat_interleave(count, 0), mask.repeat(batch, 1)), dim=1)
        inputs = torch.cat((prefix.repeat_interleave(count, 0), model.embed(text).float()), dim=1)
        states = model.backbone(inputs_embeds=inputs, attention_mask=masks, position_ids=positions(masks),
                                use_cache=False).last_hidden_state[:, prefix.shape[1] - 1:-1]
        logits = model.lm_head(states).float().log_softmax(-1)
        logp = logits.gather(-1, text[..., None]).squeeze(-1).masked_fill(~mask.repeat(batch, 1), 0)
        scores.append(logp.sum(1).reshape(batch, count))
    return torch.cat(scores)


def conditional_log_probs(weights, allowed):
    return weights[:, None, :].masked_fill(~allowed, -torch.inf).log_softmax(-1)


def draw_distinct(weights, rng):
    available = torch.ones_like(weights, dtype=torch.bool)
    chosen, allowed, logp = [], [], []
    for _ in range(PLANS):
        allowed.append(available.clone())
        probs = weights.masked_fill(~available, -torch.inf).log_softmax(-1)
        action = torch.multinomial(probs.exp(), 1, generator=rng)
        chosen.append(action[:, 0])
        logp.append(probs.gather(1, action)[:, 0])
        available.scatter_(1, action, False)
    return torch.stack(chosen, dim=1), torch.stack(allowed, dim=1), torch.stack(logp, dim=1)


def finish(learner, windows, prompts, rng, chunk, max_tokens):
    model = learner.actor_critic
    answers = []
    for start in range(0, len(windows), chunk):
        images = windows[start:start + chunk]
        prompts_at_batch = prompts[start:start + chunk]
        ids, present = left_pad(prompts_at_batch, windows.device)
        inputs, mask = model_prompt(learner, model, images, ids, present)
        out = model.backbone(inputs_embeds=inputs, attention_mask=mask, position_ids=positions(mask), use_cache=True)
        h, past = out.last_hidden_state[:, -1], out.past_key_values
        remaining = max_tokens - torch.tensor([len(p) for p in prompts_at_batch], device=windows.device)
        tokens = []
        done = remaining <= 0
        for index in range(int(remaining.max().item())):
            logits, choices = model.lm_head(h).float().topk(TOP_K, dim=-1)
            token = choices.gather(1, torch.multinomial(logits.softmax(-1), 1, generator=rng))
            token = token.masked_fill(done[:, None], EOS)
            tokens.append(token)
            done |= (token[:, 0] == EOS) | (remaining <= index + 1)
            if done.all():
                break
            mask = torch.cat((mask, torch.ones_like(token)), 1)
            out = model.backbone(inputs_embeds=model.embed(token).float(), attention_mask=mask,
                                 position_ids=positions(mask)[:, -1:], past_key_values=past, use_cache=True)
            h, past = out.last_hidden_state[:, -1], out.past_key_values
        suffixes = torch.cat(tokens, dim=1).tolist() if tokens else [[] for _ in prompts_at_batch]
        for prefix, suffix in zip(prompts_at_batch, suffixes, strict=True):
            end = suffix.index(EOS) if EOS in suffix else len(suffix)
            answers.append(prefix + suffix[:end])
    return answers


@torch.inference_mode()
def distinct_proposals(learner, images, raw_groups, rng, args):
    text = learner.tokenizer
    words = action_strings(text)
    prefixes = []
    for group in raw_groups:
        # The same sampled reasoning conditions all actions in one state.
        raw = text.decode(group[0][0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        prefix = raw.split("<plan>", 1)[0] + "<plan>" if "<plan>" in raw else "<plan>"
        ids = text.encode(prefix, add_special_tokens=False)
        if len(ids) + max(map(len, words)) >= args.max_tokens:
            ids = text.encode("<plan>", add_special_tokens=False)
        prefixes.append(ids)
    ids, mask = left_pad(prefixes, images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        weights = action_log_weights(learner, learner.actor_critic, images, ids, mask)
        chosen, allowed, logp = draw_distinct(weights, rng)
        prompts = [prefix + words[a] for prefix, actions in zip(prefixes, chosen.tolist(), strict=True) for a in actions]
        responses = finish(learner, images.repeat_interleave(PLANS, 0), prompts, rng, args.chunk, args.max_tokens)
    candidates = []
    for index, action in enumerate(chosen.flatten().tolist()):
        response = responses[index]
        decoded = text.decode(response, skip_special_tokens=False)
        # Canonicalize the first action even if the sampled suffix failed to close its tag.
        parsed = tuple(a for a in (parse_plan(decoded) or ()) if a is not None)
        plan = parsed[:HORIZON] if parsed and parsed[0] == action else (action,)
        candidates.append((response, plan))
    return [candidates[i:i + PLANS] for i in range(0, len(candidates), PLANS)], dict(
        prefixes=prefixes, actions=chosen, allowed=allowed, behavior_logp=logp, behavior_weights=weights,
    )


def pack_action_groups(frames, samples, advantages, device):
    prefixes = [ids for sample in samples for ids in sample["prefixes"]]
    ids, mask = left_pad(prefixes, device)
    return TensorDict({
        "input_ids": ids,
        "prefix_mask": mask,
        "response_mask": torch.ones_like(advantages, dtype=torch.bool, device=device),
        "pixel_values": torch.as_tensor(np.stack(frames), device=device),
        "advantages": advantages.to(device),
        **{key: torch.cat([sample[key] for sample in samples])
           for key in ("actions", "allowed", "behavior_logp", "behavior_weights")},
    })
