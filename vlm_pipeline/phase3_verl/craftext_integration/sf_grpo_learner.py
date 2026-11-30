"""Sample Factory learner for grouped, autoregressive Crafter plans."""

from types import SimpleNamespace
from time import time

import torch
import torch.nn.functional as F
from sample_factory.algo.learning.learner import Learner, get_lr_scheduler
from sample_factory.algo.utils.model_sharing import ParameterServer
from sample_factory.algo.utils.tensor_dict import TensorDict


def center_plan_scores(scores):
    """The text + KL reference centers rewards within a state without STD scaling."""
    return scores - scores.mean(dim=1, keepdim=True)


def policy_terms(current, old, advantages, mask, weights=None):
    current, old = current[mask], old[mask]
    advantage = advantages[:, None].expand_as(mask)[mask]
    log_ratio = (current - old).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    plain = -advantage * ratio
    clipped = -advantage * ratio.clamp(0.8, 1.2)
    loss = torch.maximum(plain, clipped)
    loss = torch.where(advantage < 0, torch.minimum(loss, -3.0 * advantage), loss)
    if weights is None:
        policy_loss = loss.mean()
    else:
        weights = weights[mask]
        policy_loss = (loss * weights).sum() / weights.sum().clamp_min(1e-6)
    return policy_loss, -log_ratio.detach(), (clipped > plain).float().mean().detach()


def grpo_losses(current, old, reference, advantages, mask):
    loss, old_kl, clip_fraction = policy_terms(current, old, advantages, mask)
    delta = (reference[mask] - current[mask]).clamp(-20.0, 20.0)
    kl = (delta.exp() - delta - 1.0).clamp(-10.0, 10.0)
    stats = dict(clip_fraction=clip_fraction, reference_kl=kl.mean().detach())
    return loss, 0.01 * kl.mean(), old_kl, stats


def response_logits(model, batch):
    start = batch.input_ids.shape[1] - batch.response_mask.shape[1]
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                   pixel_values=batch.pixel_values, use_cache=False).logits[:, start - 1:-1]
    return logits, batch.input_ids[:, start:]


def token_log_probs(model, batch, entropy=False, forward=response_logits):
    logits, labels = forward(model, batch)
    logits = logits.float()
    if entropy:
        log_probs = logits.log_softmax(dim=-1)
        finite_log_probs = torch.where(log_probs.isfinite(), log_probs, 0.0)
        per_token = -(log_probs.exp() * finite_log_probs).sum(dim=-1)
        return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1), per_token
    return -F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")


class CrafterGroupLearner(Learner):
    """Use Sample Factory's minibatching, AdamW step, clipping and policy version."""

    cache_reference_log_probs = True
    forward_responses = staticmethod(response_logits)

    def __init__(self, actor, reference, batch_size):
        cfg = SimpleNamespace(serial_mode=True, rollout=1, recurrence=1, with_vtrace=False,
                              shuffle_minibatches=False, lr_schedule="constant", num_epochs=1,
                              num_batches_per_epoch=1, max_grad_norm=1.0)
        versions = torch.zeros(1, dtype=torch.long)
        super().__init__(cfg, None, versions, 0, ParameterServer(0, versions, serial_mode=True))
        self.actor_critic = actor
        self.reference = reference.eval().requires_grad_(False)
        self.device = next(actor.parameters()).device
        self.batch_size = batch_size
        self.curr_lr = 1e-5
        # Keep FP32 optimizer state while BF16 autocast handles the forward pass.
        self.optimizer = torch.optim.AdamW(actor.parameters(), lr=self.curr_lr, weight_decay=0.01)
        self.lr_scheduler = get_lr_scheduler(cfg)
        self.param_server.init(actor, self.train_step, self.device)
        self.is_initialized = True

    def log_probs(self, model, batch, entropy=False):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return token_log_probs(model, batch, entropy, self.forward_responses)

    def _calculate_losses(self, mb, num_invalids):
        current = self.log_probs(self.actor_critic, mb)
        pg, kl, old_kl, stats = grpo_losses(current, mb.old_log_probs, mb.reference_log_probs,
                                           mb.advantages, mb.response_mask)
        return None, pg, 0.0, old_kl, kl, 0.0, stats

    def _record_summaries(self, variables):
        self.last_summary_time = time()
        return {name: float(variables[name]) for name in
                ("policy_loss", "kl_loss", "reference_kl", "clip_fraction", "kl_old_mean")}

    def train_groups(self, batch, real_steps):
        size = len(batch["input_ids"])
        if size == 0 or size % self.batch_size:
            raise ValueError(f"Expected whole minibatches of {self.batch_size} plans, got {size}")
        self.cfg.num_batches_per_epoch = size // self.batch_size
        self.actor_critic.eval()
        old, reference, entropy = [], [], []
        with torch.no_grad():
            for start in range(0, size, self.batch_size):
                mb = SimpleNamespace(**batch[start:start + self.batch_size])
                log_probs, ent = self.log_probs(self.actor_critic, mb, entropy=True)
                old.append(log_probs)
                entropy.append(ent[mb.response_mask])
                if self.cache_reference_log_probs:
                    reference.append(self.log_probs(self.reference, mb))
        batch["old_log_probs"] = torch.cat(old)
        if reference:
            batch["reference_log_probs"] = torch.cat(reference)
        self.actor_critic.train()
        stats = self._train(batch, self.batch_size, size, 0) or {}
        self.env_steps += real_steps
        return {**stats, "entropy": float(torch.cat(entropy).mean()), "optimizer_steps": self.train_step}


def pack_responses(plans, pad_id, device, tokenizer=None):
    prompts = {len(plan["prompt_ids"]) for plan in plans}
    if len(prompts) != 1:
        raise ValueError("The Crafter all-achievements task must use one prompt length")
    prompt_size = prompts.pop()
    lengths = [len(plan["response_ids"]) for plan in plans]
    if min(lengths) < 1:
        raise ValueError("Empty plans cannot be used as GRPO candidates")
    max_response = max(lengths)
    ids = torch.full((len(plans), prompt_size + max_response), pad_id, dtype=torch.long)
    for i, (plan, length) in enumerate(zip(plans, lengths, strict=True)):
        ids[i, :prompt_size + length] = torch.tensor(plan["prompt_ids"] + plan["response_ids"])
    mask = torch.arange(max_response)[None, :] < torch.tensor(lengths)[:, None]
    batch = TensorDict(input_ids=ids, attention_mask=torch.cat((torch.ones_like(ids[:, :prompt_size]), mask), dim=1),
                       response_mask=mask, pixel_values=torch.stack([torch.as_tensor(p["window"]) for p in plans]).float())
    if tokenizer is not None:
        from .phasic_actor import text_roles

        batch["text_mask"] = torch.zeros_like(mask)
        for i, (plan, length) in enumerate(zip(plans, lengths, strict=True)):
            batch["text_mask"][i, :length] = text_roles(tokenizer, plan["response_ids"])
    return TensorDict({name: value.to(device) for name, value in batch.items()})


def make_plan_batch(groups, n_plans, pad_id, device, *, normalize=False, tokenizer=None):
    if not groups or any(len(group) != n_plans for group in groups):
        raise ValueError("Every sampled state must have a complete group of plans")
    plans = [plan for group in groups for plan in group]
    batch = pack_responses(plans, pad_id, device, tokenizer)
    scores = torch.tensor([[p["reward"] for p in group] for group in groups], dtype=torch.float32)
    if not torch.isfinite(scores).all():
        raise ValueError("Dreamer returned non-finite plan scores")
    advantages = center_plan_scores(scores)
    reward_std = scores.std(dim=1, keepdim=True)
    if normalize:
        advantages = advantages / (reward_std + 1e-6)
    batch["advantages"] = advantages.flatten().to(device)
    stats = dict(groups=len(groups), plans=len(plans), dream_score=float(scores.mean()),
                 reward_std=float(reward_std.mean()), advantage_std=float(advantages.std(dim=1).mean()),
                 parse_rate=sum(p["parsed"] for p in plans) / len(plans))
    return batch, stats
