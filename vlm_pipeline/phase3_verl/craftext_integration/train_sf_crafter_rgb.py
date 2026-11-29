"""Stage 2 GRPO on plans evaluated in copies of the real Crafter environment."""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sample_factory.algo.utils.tensor_dict import TensorDict
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from eval_slm_rgb_env import HORIZON, PLAN_LENGTH, PLANS, TOP_K, complete_plan, crafter_worlds, end_values, sample_plans
from hl_critic import attach_for
from slm_plan_text import EOS, NAMES, prompt_parts
from train_slm_reason_act_d4 import SLMCrafterRGB, load_split
from .plan_advantages import PLAN_FORMAT_ADVANTAGE, first_action_advantages, plan_advantages
from .phasic_actor import text_roles
from .rgb_distinct_actions import action_log_weights, conditional_log_probs, pack_action_groups
from .rgb_replan import RGBReplanner
from .sf_grpo_learner import policy_terms
from .sf_grpo_phasic import PhasicGroupLearner, masked_kl


def pad_responses(frames, responses, tokenizer):
    lengths = torch.tensor([len(row) for row in responses])
    width = int(lengths.max())
    ids = torch.full((len(responses), width), EOS, dtype=torch.long)
    roles = torch.zeros_like(ids, dtype=torch.bool)
    for i, response in enumerate(responses):
        ids[i, :len(response)] = torch.tensor(response)
        roles[i, :len(response)] = text_roles(tokenizer, response)
    present = torch.arange(width)[None, :] < lengths[:, None]
    return TensorDict(input_ids=ids.cuda(), response_mask=present.cuda(), text_mask=roles.cuda(),
                      pixel_values=torch.as_tensor(np.asarray(frames)).cuda())


def action_spans(tokenizer, tokens):
    """Locate the first action and the scored continuation in a plan response."""
    def decode(prefix):
        return tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    answer = decode(tokens)
    plan = re.search(r"<plan>(.*?)</plan>", answer, re.S)
    if plan is None:
        return 0, 0, 0
    actions = [part for part in re.finditer(r"[^,]+", plan[1]) if part[0].strip() in NAMES]
    if not actions:
        return 0, 0, 0
    first = plan.start(1) + actions[0].start()
    start = plan.start(1) + actions[0].end() if len(actions) > 1 else plan.end(1)
    stop = plan.start(1) + actions[HORIZON - 1].end() if len(actions) >= HORIZON else plan.end()

    def boundary(char_index):
        lo, hi = 0, len(tokens)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(decode(tokens[:mid])) < char_index:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return boundary(first), boundary(start), boundary(stop)


class RGBLearner(PhasicGroupLearner):
    def __init__(self, actor, reference, batch_size, pre, post, tokenizer):
        super().__init__(actor, reference, batch_size)
        self.pre, self.post, self.tokenizer = pre, post, tokenizer
        self.hl = hasattr(actor.value_head, "logits")
        self.value_optimizer = torch.optim.AdamW(actor.value_head.parameters(), lr=self.curr_lr, weight_decay=0.01)

    def inputs(self, frames):
        post = self.post.expand(len(frames), -1)
        return frames, self.pre, post, torch.ones_like(post)

    def forward_responses(self, model, batch):
        _, logits, _ = model(*self.inputs(batch.pixel_values), batch.input_ids, batch.response_mask)
        return logits, batch.input_ids

    def categorical_log_probs(self, model, batch):
        with self.autocast():
            weights = action_log_weights(self, model, batch.pixel_values, batch.input_ids, batch.prefix_mask)
        return conditional_log_probs(weights, batch.allowed)

    def log_probs(self, model, batch, entropy=False):
        if not hasattr(batch, "actions"):
            return super().log_probs(model, batch, entropy)
        if entropy:
            logp = conditional_log_probs(batch.behavior_weights, batch.allowed)
            ent = -(logp.exp() * logp.masked_fill(~batch.allowed, 0)).sum(-1)
            return batch.behavior_logp, ent
        logp = self.categorical_log_probs(model, batch)
        return logp.gather(-1, batch.actions[..., None]).squeeze(-1)

    def _calculate_losses(self, mb, num_invalids):
        if not hasattr(mb, "actions"):
            return super()._calculate_losses(mb, num_invalids)
        logp = self.categorical_log_probs(self.actor_critic, mb)
        previous = conditional_log_probs(mb.behavior_weights, mb.allowed)
        delta = previous.masked_fill(~mb.allowed, 0) - logp.masked_fill(~mb.allowed, 0)
        action_kl = (previous.exp() * delta).sum(-1).detach()
        text_batch = SimpleNamespace(pixel_values=mb.pixel_values, input_ids=mb.reason_ids,
                                     response_mask=mb.reason_present)
        with self.autocast():
            logits, _ = self.forward_responses(self.actor_critic, text_batch)
            text_kl = masked_kl(self.reference, text_batch, logits, mb.reason_mask, self.forward_responses)
        taken = logp.gather(-1, mb.actions[..., None]).flatten()[:, None]
        pg, _, clip_fraction = policy_terms(
            taken, mb.old_log_probs.flatten()[:, None], mb.advantages.flatten(), mb.response_mask.flatten()[:, None],
        )
        tokens = mb.reason_mask.sum()
        self.observed_kl.append(torch.stack((text_kl.detach() * tokens, tokens.float())))
        return None, pg, 0.0, action_kl.flatten(), self.text_kl_beta * text_kl, 0.0, {
            "clip_fraction": clip_fraction, "reference_kl": text_kl.detach(),
        }

    def fit_value(self, frames, targets):
        self.value_optimizer.zero_grad(set_to_none=True)
        error = torch.zeros((), device=self.device)
        for start in range(0, len(frames), self.batch_size):
            images = torch.as_tensor(np.stack(frames[start:start + self.batch_size])).cuda()
            expected = targets[start:start + self.batch_size]
            with torch.no_grad(), self.autocast():
                emb, mask, _ = self.actor_critic.prefix(*self.inputs(images))
                hidden = self.actor_critic.backbone(inputs_embeds=emb, attention_mask=mask).last_hidden_state[:, -1]
            if self.hl:
                head = self.actor_critic.value_head
                loss = head.loss(head.logits(hidden.float()), expected) * (len(images) / len(frames))
            else:
                value = self.actor_critic.value_head(hidden.float()).squeeze(-1)
                loss = F.mse_loss(value, expected, reduction="sum") / len(frames)
            loss.backward()
            error += loss.detach()
        torch.nn.utils.clip_grad_norm_(self.actor_critic.value_head.parameters(), 1.0, error_if_nonfinite=True)
        self.value_optimizer.step()
        return float(error)

    def teacher_phase(self, teacher, step, steps, batch_size):
        if self.plan_anchor is None:
            self.plan_anchor = deepcopy(self.reference)
        self.plan_anchor.load_state_dict(self.actor_critic.state_dict())
        stats = []
        for index in range(steps):
            frames, tokens, targets, valid = teacher.sample(batch_size, step, index, self)
            mb = SimpleNamespace(**pad_responses(frames, tokens, self.tokenizer))
            self.aux_optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                _, logits, values = self.actor_critic(*self.inputs(mb.pixel_values), mb.input_ids, mb.response_mask,
                                                     return_value_logits=self.hl)
                ce = F.cross_entropy(logits[mb.text_mask], mb.input_ids[mb.text_mask])
                plan_kl = masked_kl(self.plan_anchor, mb, logits, mb.response_mask & ~mb.text_mask,
                                    self.forward_responses)
                expected = torch.as_tensor(targets, device=self.device)
                valid = torch.as_tensor(valid, device=self.device)
                if self.hl:
                    value_loss = self.actor_critic.value_head.loss(values, expected, valid)
                else:
                    squared = (values - expected).square()
                    value_loss = (squared * valid).sum() / valid.sum().clamp_min(1)
            (ce + plan_kl + value_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), 1.0, error_if_nonfinite=True)
            self.aux_optimizer.step()
            self.aux_steps += 1
            stats.append((float(ce.detach()), float(plan_kl.detach()), float(value_loss.detach()), int(valid.sum())))
        loss_key = "aux/critic_hl_ce" if self.hl else "aux/critic_mse"
        return {"aux/bc_ce": mean(row[0] for row in stats), "aux/bc_plan_kl": mean(row[1] for row in stats),
                loss_key: mean(row[2] for row in stats), "aux/value_targets": sum(row[3] for row in stats),
                "aux/bc_updates": steps, "aux/bc_updates_total": self.aux_steps}

    def restore(self, state):
        self.actor_critic.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.value_optimizer.load_state_dict(state["value_optimizer"])
        self.aux_optimizer.load_state_dict(state["phasic"]["optimizer"])
        self.text_kl_beta = state["phasic"]["text_kl_beta"]
        self.aux_steps = state["phasic"]["aux_steps"]
        self.curr_lr = state["curr_lr"]
        self.best_performance = state["best_performance"]
        self.env_steps = state["env_steps"]
        self.train_step = state["train_step"]
        self.param_server.init(self.actor_critic, self.train_step, self.device)


class RGBTeacher:
    def __init__(self, dataset, labels, tokenizer, stage1):
        self.frames, starts, lengths = load_split(dataset)
        self.actions = np.load(dataset / "actions.npy", mmap_mode="r")
        rewards = np.load(dataset / "rewards.npy", mmap_mode="r")
        death = np.load(dataset / "terminal_in.npy", mmap_mode="r")
        self.first = np.repeat(np.asarray(starts, dtype=np.int32), lengths)
        self.end = np.repeat(np.asarray(starts, dtype=np.int32) + lengths, lengths)
        self.returns = np.zeros(len(self.frames), np.float32)
        self.valid = np.zeros(len(self.frames), np.bool_)
        for start, length in zip(starts, lengths, strict=True):
            end = start + length
            value = 0.0
            for row in range(end - 2, start - 1, -1):
                value = float(rewards[row]) + stage1["value_gamma"] * value
                self.returns[row] = value
                self.valid[row] = death[end - 1] or end - 1 - row >= stage1["value_horizon"]
        self.tokenizer, self.max_tokens = tokenizer, stage1["max_target"]
        self.gamma, self.lam = stage1["value_gamma"], stage1.get("value_gae_lambda")
        self.rewards = rewards
        self.horizon = stage1.get("value_gae_horizon", 32)
        self.labels = labels.open("rb")
        offsets = []
        offset = 0
        for line in self.labels:
            offsets.append(offset)
            offset += len(line)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        print(f"RGB_TEACHER {len(self.frames)} frames {len(self.offsets)} labels", flush=True)

    def visual(self, indices):
        histories = np.maximum(indices[:, None] + np.arange(-3, 1), self.first[indices, None])
        return self.frames[histories, :63, :63]

    def gae_target(self, indices, learner):
        offsets = np.arange(self.horizon)
        steps = indices[:, None] + offsets
        ends = self.end[indices, None] - 1
        rewards = np.where(steps < ends, self.rewards[np.minimum(steps, len(self.rewards) - 1)], 0)
        needs_value = steps + 1 < ends
        states, inverse = np.unique(steps[needs_value] + 1, return_inverse=True)
        values = np.zeros_like(rewards, dtype=np.float32)
        if len(states):
            previous_mode = learner.actor_critic.training
            learner.actor_critic.eval()
            try:
                values[needs_value] = np.asarray(end_values(
                    learner.actor_critic, self.visual(states), learner.pre, learner.post, 256,
                ))[inverse]
            finally:
                learner.actor_critic.train(previous_mode)
        discount = (self.gamma * self.lam) ** offsets
        weights = self.gamma * discount * (1 - self.lam)
        weights[-1] = self.gamma * discount[-1]
        return (rewards @ discount + values @ weights).astype(np.float32)

    def sample(self, batch, step, index, learner):
        rng = np.random.default_rng([42, step, index])
        rows, targets = [], []
        while len(rows) < batch:
            texts, candidates = [], []
            for offset in self.offsets[rng.integers(len(self.offsets), size=batch - len(rows))]:
                self.labels.seek(int(offset))
                label = json.loads(self.labels.readline())
                row = label["row"]
                actions = self.actions[row:min(row + PLAN_LENGTH, int(self.end[row]) - 1)]
                if not len(actions):
                    continue
                plan = ", ".join(NAMES[action] for action in actions)
                texts.append(f"<reasoning>\n{label['reasoning']}\n</reasoning>\n<plan>{plan}</plan>")
                candidates.append(row)
            if not texts:
                continue
            for row, ids in zip(candidates, self.tokenizer(texts, add_special_tokens=False)["input_ids"], strict=True):
                if len(ids) < self.max_tokens:
                    targets.append([*ids, EOS])
                    rows.append(row)
        indices = np.asarray(rows)
        if self.lam is not None:
            return self.visual(indices), targets, self.gae_target(indices, learner), indices < self.end[indices] - 1
        return self.visual(indices), targets, self.returns[indices], self.valid[indices]


@torch.inference_mode()
def plan_step(learner, histories, request, rng, args, timings, *, training_sample=False, dreamer=None):
    seeds = list(histories)
    images = torch.as_tensor(np.stack([histories[seed] for seed in seeds])).cuda()
    start = perf_counter()
    groups = sample_plans(learner.actor_critic, images, learner.pre, learner.post, learner.tokenizer, rng,
                          args.chunk, args.max_tokens, keep_tokens=True, compact_eos=args.compact_eos)
    if args.first_action_grpo and training_sample:
        first_actions = [{plan[0] for _, plan in group if plan} for group in groups]
        retries = [index for index, actions in enumerate(first_actions) if len(actions) < 2]
        if retries:
            alternatives = sample_plans(learner.actor_critic, images[retries], learner.pre, learner.post,
                                        learner.tokenizer, rng, args.chunk, args.max_tokens, keep_tokens=True,
                                        compact_eos=args.compact_eos)
            timings["first_action_resampled_groups"] += len(retries)
            for index, proposals in zip(retries, alternatives, strict=True):
                group, actions = groups[index], first_actions[index]
                slots = [slot for slot, (_, plan) in enumerate(group) if plan or not actions]
                added = 0
                for tokens, plan in proposals:
                    if plan and plan[0] not in actions:
                        group[slots.pop()] = tokens, plan
                        actions.add(plan[0])
                        added += 1
                        if len(actions) == 2:
                            timings["first_action_recovered_groups"] += 1
                            break
                timings["first_action_added_candidates"] += added
    if args.first_action_grpo:
        groups = [[(tokens, complete_plan(plan)) for tokens, plan in group] for group in groups]
    timings["generation"] += perf_counter() - start
    start = perf_counter()
    if dreamer is None:
        branches = request("score", {seed: [plan for _, plan in group if plan]
                                     for seed, group in zip(seeds, groups, strict=True)})
    else:
        branches = dreamer.score(request, histories, groups)
    timings["branches"] += perf_counter() - start
    start = perf_counter()
    endings = ([] if dreamer is not None else
               [frame for seed in seeds for _, _, frame in branches[seed].values() if frame is not None])
    values = iter(end_values(learner.actor_critic, endings, learner.pre, learner.post, args.chunk)) if endings else iter(())
    scores, returns, actions = [], [], {}
    for seed, group in zip(seeds, groups, strict=True):
        if dreamer is None:
            value = {plan: reward + args.value_weight * discount * next(values) if frames is not None else reward
                     for plan, (reward, discount, frames) in branches[seed].items()}
        else:
            value = {plan: reward + args.value_weight * tail for plan, (reward, tail) in branches[seed].items()}
        scores.append([value.get(plan, 0.0) for _, plan in group])
        returns.append([branches[seed][plan][0] if plan else 0.0 for _, plan in group])
        actions[seed] = max(value, key=value.__getitem__)[0] if value else 0
    outcomes = request("step", actions)
    if dreamer is not None:
        dreamer.observe(request, actions, outcomes)
    timings["value_and_env"] += perf_counter() - start
    return groups, scores, returns, outcomes


def collect(learner, histories, request, rng, args, gamma, episode_steps, dreamer=None, gae_lambda=None, replanner=None):
    timings = Counter()
    sampled, reward_steps, terminals, episodes = [], [], [], []
    next_windows = []
    for index in range(args.rollout_steps):
        training_sample = index % args.train_every == 0
        if replanner is None:
            groups, scores, returns, outcomes = plan_step(learner, histories, request, rng, args, timings,
                                                           training_sample=training_sample, dreamer=dreamer)
        else:
            groups, scores, returns, outcomes = replanner.step(
                learner, histories, request, rng, args, timings, training_sample,
            )
        if training_sample:
            sampled.append((index, list(histories.values()), groups, scores, returns))
        resets = {}
        for seed, (frames, reward, achievements, done) in outcomes.items():
            histories[seed] = frames
            episode_steps[seed] += 1
            if done or episode_steps[seed] >= args.train_cap:
                # The cap truncates the episode. Its last observation can still provide bootstrap Value.
                episodes.append(len(achievements))
                episode_steps[seed] = 0
                resets[seed] = None
        reward_steps.append([item[1] for item in outcomes.values()])
        if replanner is not None:
            timings["executed_reward"] += sum(item[1] for item in outcomes.values())
        if gae_lambda is not None:
            next_windows.extend(item[0] for item in outcomes.values())
        end_frames = [item[0] for seed, item in outcomes.items() if seed in resets and not item[3]]
        terminal_values = iter(end_values(learner.actor_critic, end_frames, learner.pre, learner.post, args.chunk)) if end_frames else iter(())
        terminals.append([(0.0 if item[3] else next(terminal_values)) if seed in resets else None
                          for seed, item in outcomes.items()])
        histories.update(request("reset", resets))
        if resets and dreamer is not None:
            dreamer.reset(request, resets)
        if resets and replanner is not None:
            replanner.reset(request, resets)

    if gae_lambda is None:
        targets = np.asarray(end_values(learner.actor_critic, list(histories.values()), learner.pre, learner.post, args.chunk))
    else:
        next_values = np.asarray(end_values(learner.actor_critic, next_windows, learner.pre, learner.post,
                                            min(args.chunk, 256))).reshape(args.rollout_steps, args.envs)
        targets = next_values[-1]
    values = {}
    sampled_steps = {index for index, *_ in sampled}
    for index in reversed(range(args.rollout_steps)):
        continuation = [value if stop is None else stop for value, stop in zip(targets, terminals[index], strict=True)]
        if gae_lambda is not None:
            bootstrap = [value if stop is None else stop for value, stop in
                         zip(next_values[index], terminals[index], strict=True)]
            continuation = (1 - gae_lambda) * np.asarray(bootstrap) + gae_lambda * np.asarray(continuation)
        targets = np.asarray(reward_steps[index]) + gamma * np.asarray(continuation)
        if index in sampled_steps:
            values[index] = targets
    return sampled, values, episodes, timings


def validate(learner, request, args, dreamer=None, report=False, replanner=None):
    seeds = range(150000000, 150000000 + args.val_envs)
    histories = request("rewind", dict.fromkeys(seeds))
    values = {}
    episodes = {seed: dict(seed=seed, steps=0, achievements=[], end="timeout") for seed in seeds}
    parsed = plans = 0
    if dreamer is not None:
        dreamer.clear_validation(request)
    if replanner is not None:
        replanner.reset(request, seeds)
    rng = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(args.val_cap):
        if replanner is None:
            groups, _, _, outcomes = plan_step(learner, histories, request, rng, args, Counter(), dreamer=dreamer)
        else:
            groups, _, _, outcomes = replanner.step(learner, histories, request, rng, args, Counter(), False)
        if report:
            parsed += sum(bool(plan) for group in groups for _, plan in group)
            plans += sum(len(group) for group in groups)
            for seed, row in outcomes.items():
                episode = episodes[seed]
                episode["steps"] += 1
                episode["achievements"] = row[2]
                if row[3]:
                    episode["end"] = row[3]
        histories = {seed: row[0] for seed, row in outcomes.items() if not row[3]}
        values.update({seed: len(row[2]) for seed, row in outcomes.items()})
        if not histories:
            break
    score = mean(values.values())
    if report:
        return score, list(episodes.values()), parsed / plans
    return score


def log(output, **metrics):
    line = json.dumps(metrics, allow_nan=False)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def save(output, step, learner, cfg, tasks, settings, request, episode_steps, rng, dreamer=None, replanner=None):
    destination = output / f"checkpoint_{step:04d}.pt"
    temporary = destination.with_suffix(".tmp")
    payload = learner._get_checkpoint_dict()
    payload.update(step=step, args=cfg, tasks=tasks, settings=settings, episode_steps=episode_steps,
                   worlds=request("snapshot", dict.fromkeys(episode_steps)), value_optimizer=learner.value_optimizer.state_dict(),
                   rollout_rng=rng.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    if learner.hl:
        payload["critic_hl"] = learner.actor_critic.value_head.cfg
    if dreamer is not None:
        payload["dreamer"] = dreamer.state_dict()
    if replanner is not None:
        payload["carried_tails"] = replanner.tails.get(request, {})
    torch.save(payload, temporary)
    temporary.replace(destination)


def make_learner(checkpoint, minibatch):
    cfg, tasks = checkpoint["args"], checkpoint["tasks"]
    text = PreTrainedTokenizerFast(tokenizer_file=str(Path(cfg["text_tokenizer"]) / "tokenizer.json"))
    lm_cfg = AutoConfig.from_pretrained(cfg["init_checkpoint"])
    lm_cfg.vocab_size = len(text)
    actor = attach_for(SLMCrafterRGB(AutoModelForCausalLM.from_config(lm_cfg), cfg["readout"]).cuda(), checkpoint)
    actor.load_state_dict(checkpoint["model"])
    pre, post = [torch.tensor([text.encode(part, add_special_tokens=False)], device="cuda")
                 for part in prompt_parts(tasks[0], PLAN_LENGTH)]
    return RGBLearner(actor, deepcopy(actor), minibatch, pre, post, text)


def run(args, checkpoint, histories, request, validation):
    cfg, tasks = checkpoint["args"], checkpoint["tasks"]
    learner = make_learner(checkpoint, args.minibatch)
    actor = learner.actor_critic
    replanner = RGBReplanner(args.replan_mode) if args.replan_mode else None
    action_only = args.replan_mode == "distinct_first"
    dreamer = None
    if args.dreamer_heads:
        from .rgb_dreamer_rollout import RGBDreamer

        dreamer = RGBDreamer(args, learner, tasks, request, cfg["value_gamma"])
    rng = torch.Generator(device="cuda").manual_seed(42)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.pop("evaluate_checkpoint")
    if replanner is None:
        settings.pop("replan_mode")
    else:
        settings.update(advantage_horizon=2, advantage_bootstrap="real_replanning_value", replan_gamma=args.replan_gamma,
                        carry_previous_plan=args.replan_mode == "carry", masked_behavior_kl=action_only)
    for key in ("compact_eos", "shared_prefix_rollouts"):
        if not settings[key]:
            settings.pop(key)
    if not args.continuation_advantage:
        settings.pop("continuation_advantage")
    settings.update(norm_adv_by_std_in_grpo=True, plan_score="real_reward_plus_value", plans=PLANS,
                    top_k=TOP_K, value_gamma=cfg["value_gamma"], imagine=False)
    if args.first_action_grpo:
        settings.update(plan_score="real_reward_plus_weighted_value", fixed_horizon=HORIZON,
                        short_plan_continuation="Noop", format_valid_bonus=0.0, advantage_scope="first_action")
        if args.continuation_advantage:
            settings["advantage_scope"] = "first_action_and_continuation"
        if action_only:
            settings["advantage_scope"] = "distinct_first_action"
    else:
        for key in ("first_action_grpo", "value_weight", "format_penalty", "std_floor"):
            settings.pop(key)
    if dreamer is None:
        for key in ("dreamer_heads", "dreamer_dyn", "dreamer_tok", "dreamer_chunk", "dreamer_update_steps",
                    "dreamer_batch", "dreamer_buffer", "eval_output"):
            settings.pop(key)
    else:
        settings.update(plan_score="dreamer_reward_plus_weighted_value", imagine=True,
                        critic="hl-gauss", value_gae_lambda=cfg["value_gae_lambda"])
    if args.profile:
        start = perf_counter()
        timing = Counter()
        parsed = plans = 0
        trajectory = sha256()
        for index in range(args.rollout_steps):
            if replanner is None:
                groups, _, _, outcomes = plan_step(learner, histories, request, rng, args, timing, dreamer=dreamer)
            else:
                groups, _, _, outcomes = replanner.step(learner, histories, request, rng, args, timing, index == 0)
            trajectory.update(json.dumps([[plan for _, plan in group] for group in groups]).encode())
            trajectory.update(json.dumps([(seed, value[1], value[2], value[3])
                                          for seed, value in outcomes.items()]).encode())
            parsed += sum(bool(plan) for group in groups for _, plan in group)
            plans += sum(len(group) for group in groups)
            histories.update({seed: values[0] for seed, values in outcomes.items()})
        log(args.output, profile=True, chunk=args.chunk, real_steps=len(histories) * args.rollout_steps,
            seconds=perf_counter() - start, timing=timing, peak_gib=torch.cuda.max_memory_reserved() / 2**30,
            parse_rate=parsed / plans, candidates=plans, trajectory_sha256=trajectory.hexdigest(),
            compact_eos=args.compact_eos, shared_prefix_rollouts=args.shared_prefix_rollouts)
        return
    start_step = 0
    episode_steps = dict.fromkeys(histories, 0)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_settings = dict(resume["settings"])
        if any(settings[key] != saved_settings.get(key) for key in settings if key not in ("resume", "updates")):
            raise ValueError("Resume must use the saved configuration")
        learner.restore(resume)
        histories.update(request("restore", resume["worlds"]))
        episode_steps = resume["episode_steps"]
        if dreamer is not None:
            dreamer.restore(resume["dreamer"])
        if replanner is not None:
            replanner.tails[request] = dict(resume["carried_tails"])
        rng.set_state(resume["rollout_rng"])
        torch.set_rng_state(resume["torch_rng"])
        torch.cuda.set_rng_state(resume["cuda_rng"])
        start_step = resume["step"]
        print(f"RGB_RESUMED {start_step} {learner.env_steps} {learner.aux_steps}", flush=True)
        print(f"RGB_RESUMED_OPTIMIZERS policy={len(learner.optimizer.state)} "
              f"value={len(learner.value_optimizer.state)} bc={len(learner.aux_optimizer.state)}", flush=True)
    else:
        with (args.output / "settings.json").open("x", encoding="utf-8") as stream:
            json.dump(settings, stream, indent=2)
    teacher = RGBTeacher(args.teacher_train, args.teacher_labels, learner.tokenizer, cfg)
    for step in range(start_step + 1, args.updates + 1):
        start = perf_counter()
        actor.eval()
        if replanner is not None:
            replanner.action_samples.clear()
        sampled, targets, episodes, timing = collect(
            learner, histories, request, rng, args, cfg["value_gamma"], episode_steps, dreamer=dreamer,
            gae_lambda=cfg.get("value_gae_lambda"), replanner=replanner,
        )
        rollout_seconds = perf_counter() - start
        world_metrics = {"dreamer": dreamer.update()} if dreamer is not None else {}
        parsed, responses, policy_frames, value_frames, all_scores, all_returns, all_plans = [], [], [], [], [], [], []
        for _, frames, groups, scores, returns in sampled:
            for frames_at_state, group in zip(frames, groups, strict=True):
                for tokens, plan in group:
                    policy_frames.append(frames_at_state)
                    responses.append(tokens)
                    parsed.append(bool(plan))
            value_frames.extend(frames)
            all_scores.extend(scores)
            all_returns.extend(returns)
            if args.first_action_grpo:
                all_plans.extend([plan for _, plan in group] for group in groups)
        scores = torch.tensor(all_scores, dtype=torch.float32)
        parsed_groups = torch.tensor(parsed, dtype=torch.bool).reshape_as(scores)
        batch = None if action_only else pad_responses(policy_frames, responses, learner.tokenizer)
        extra_metrics = {}
        if args.first_action_grpo:
            adv, weights, reward_std, distinct, tail_adv, tail_weights = first_action_advantages(
                scores, all_plans, format_penalty=args.format_penalty, std_floor=args.std_floor,
                score_continuations=args.continuation_advantage)
            if not action_only:
                if args.replan_mode == "carry":
                    spans = [action_spans(learner.tokenizer, tokens) for tokens in responses]
                    action_weights = torch.zeros(batch["response_mask"].shape, dtype=torch.float32)
                    for index, (weight, valid, span) in enumerate(zip(weights.flatten().tolist(), parsed, spans, strict=True)):
                        first, end = span[:2] if valid else (0, len(responses[index]))
                        if end > first:
                            action_weights[index, first:end] = weight / (end - first)
                    batch["policy_weights"] = action_weights.cuda()
                else:
                    token_counts = batch["response_mask"].sum(dim=1).clamp_min(1)
                    batch["policy_weights"] = ((weights.flatten().cuda() / token_counts)[:, None]
                                               .expand_as(batch["response_mask"]).contiguous())
            returns = torch.tensor(all_returns, dtype=torch.float32)
            valid_count = parsed_groups.sum().clamp_min(1)
            extra_metrics = dict(
                **{"dream_branch_reward" if dreamer is not None else "real_branch_reward":
                   float(returns[parsed_groups].sum() / valid_count)},
                weighted_terminal_value=float((scores - returns)[parsed_groups].sum() / valid_count),
                unique_first_actions=mean(distinct),
                single_first_action_group_rate=mean(count == 1 for count in distinct),
                zero_quality_advantage_group_rate=float(((reward_std == 0) &
                                                         ~tail_adv.ne(0).any(dim=1)).float().mean()),
                first_action_resampled_groups=timing.pop("first_action_resampled_groups", 0),
                first_action_recovered_groups=timing.pop("first_action_recovered_groups", 0),
                first_action_added_candidates=timing.pop("first_action_added_candidates", 0),
            )
            if args.continuation_advantage:
                suffix_weights = torch.zeros(batch["response_mask"].shape, dtype=torch.float32)
                for index, weight in enumerate(tail_weights.flatten().tolist()):
                    if weight:
                        _, suffix_start, suffix_end = (spans[index] if args.replan_mode == "carry"
                                                     else action_spans(learner.tokenizer, responses[index]))
                        if suffix_end > suffix_start:
                            suffix_weights[index, suffix_start:suffix_end] = weight / (suffix_end - suffix_start)
                batch["continuation_weights"] = suffix_weights.cuda()
                batch["continuation_advantages"] = tail_adv.flatten().cuda()
                extra_metrics.update(continuation_advantage_std=float(tail_adv.std(dim=1).mean()),
                                     continuation_signal_group_rate=float(tail_adv.ne(0).any(dim=1).float().mean()))
        else:
            adv, _, reward_std = plan_advantages(scores, parsed_groups, normalize=True)
        if not torch.isfinite(adv).all():
            raise ValueError("Non-finite real-plan advantage")
        actor_start = perf_counter()
        if action_only:
            batch = pack_action_groups(value_frames, replanner.action_samples, adv, learner.device)
            reason = pad_responses(value_frames, [ids for sample in replanner.action_samples for ids in sample["prefixes"]],
                                   learner.tokenizer)
            batch["reason_ids"] = reason["input_ids"]
            batch["reason_present"] = reason["response_mask"]
            batch["reason_mask"] = reason["text_mask"] & reason["response_mask"]
            learner.batch_size = args.minibatch // PLANS
            try:
                actor_metrics = learner.train_groups(batch, args.envs * args.rollout_steps)
            finally:
                learner.batch_size = args.minibatch
            actor_metrics["actor/action_kl"] = actor_metrics["kl_old_mean"]
            extra_metrics["raw_do_rate"] = timing["raw_do_candidates"] / max(timing["raw_valid_candidates"], 1)
            extra_metrics["raw_parse_rate"] = timing["raw_valid_candidates"] / max(timing["raw_candidates"], 1)
        else:
            batch["advantages"] = adv.flatten().cuda()
            actor_metrics = learner.train_groups(batch, args.envs * args.rollout_steps)
        if replanner is not None:
            extra_metrics["executed_mean_reward"] = timing.pop("executed_reward") / (args.envs * args.rollout_steps)
            extra_metrics["executed_do_rate"] = timing["executed_do"] / (args.envs * args.rollout_steps)
        actor_seconds = perf_counter() - actor_start
        del batch, policy_frames, responses
        value_start = perf_counter()
        expected = torch.as_tensor(np.concatenate([targets[index] for index, *_ in sampled]), dtype=torch.float32, device="cuda")
        value_loss = learner.fit_value(value_frames, expected)
        value_seconds = perf_counter() - value_start
        teacher_metrics = {}
        bc_start = perf_counter()
        if step % args.phasic_every == 0:
            teacher_metrics = learner.teacher_phase(teacher, step, args.phasic_steps, args.phasic_batch)
        seconds = perf_counter() - start
        log(args.output, update=step, real_steps=learner.env_steps, seconds=seconds, rollout_seconds=rollout_seconds,
            actor_seconds=actor_seconds, value_seconds=value_seconds, bc_seconds=perf_counter() - bc_start,
            real_steps_per_second=args.envs * args.rollout_steps / seconds, rollout_chunks_seconds=timing,
            groups=len(scores), plans=scores.numel(), parse_rate=mean(parsed),
            **{"dream_score" if dreamer is not None else "real_plan_score":
               float(scores[parsed_groups].sum() / parsed_groups.sum().clamp_min(1))},
            format_advantage=0.0 if args.first_action_grpo else PLAN_FORMAT_ADVANTAGE,
            no_valid_plan_group_rate=float((~parsed_groups.any(dim=1)).float().mean()),
            reward_std=float(reward_std.mean()), advantage_std=float(adv.std(dim=1).mean()),
            episodes=len(episodes), train_achievements=mean(episodes) if episodes else None,
            peak_gpu_gib=torch.cuda.max_memory_reserved() / 2**30,
            **{"online_value_hl_ce" if learner.hl else "online_value_mse": value_loss},
            **actor_metrics, **teacher_metrics, **extra_metrics, **world_metrics)
        if step in (2, args.updates) or step % args.save_every == 0:
            save(args.output, step, learner, cfg, tasks, settings, request, episode_steps, rng,
                 dreamer=dreamer, replanner=replanner)
        if step % args.validate_every == 0:
            actor.eval()
            log(args.output, update=step, real_steps=learner.env_steps, val_worlds=args.val_envs,
                val_cap=args.val_cap, val_achievements=validate(learner, validation, args, dreamer=dreamer, replanner=replanner))
    print(f"RGB_GRPO_DONE {args.updates}", flush=True)


def evaluate_dreamer(args, checkpoint):
    from .rgb_dreamer_rollout import RGBDreamer

    with crafter_worlds(range(150000000, 150000000 + args.val_envs), args.workers,
                        checkpoint["args"]["value_gamma"], replayable=True) as (_, request):
        learner = make_learner(checkpoint, args.minibatch)
        learner.actor_critic.eval()
        dreamer = RGBDreamer(args, learner, checkpoint["tasks"], None, checkpoint["args"]["value_gamma"])
        dreamer.world.online.load_state_dict(checkpoint["dreamer"]["world"])
        start = perf_counter()
        score, episodes, rate = validate(learner, request, args, dreamer=dreamer, report=True)
    result = dict(score=score, step=checkpoint["step"], episodes_n=len(episodes), episodes=episodes,
                  parse_rate=rate, seconds=perf_counter() - start, plan=PLAN_LENGTH, horizon=HORIZON)
    result["args"] = dict(game="crafter", seeds=f"150000000:{150000000 + args.val_envs}", max_steps=args.val_cap,
                          seed=0, protocol="crafter-all-128" if (args.val_envs, args.val_cap) == (128, 2000) else None,
                          imagine=True, plans=PLANS, decode="topk", top_k=TOP_K, temperature=1.0, gamma=.99,
                          score="reward", K=1, execute=1, horizon=HORIZON, value_weight=args.value_weight,
                          fixed_horizon=True, value_input="decoded_dreamer_rgb", short_plan_continuation="Noop")
    temporary = args.eval_output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.eval_output)
    print(f"RGB_DREAMER_EVAL_DONE {len(episodes)} worlds score={score:.6f}", flush=True)


def evaluate_real_env(args, checkpoint):
    if checkpoint["settings"].get("replan_mode") != args.replan_mode:
        raise ValueError("Evaluation must use the checkpoint's replanning policy")
    seeds = range(150000000, 150000000 + args.val_envs)
    replanner = RGBReplanner(args.replan_mode) if args.replan_mode else None
    with crafter_worlds(seeds, args.workers, checkpoint["args"]["value_gamma"], replayable=True,
                        shared_prefixes=args.shared_prefix_rollouts) as (_, request):
        learner = make_learner(checkpoint, args.minibatch)
        learner.actor_critic.eval()
        start = perf_counter()
        score, episodes, rate = validate(learner, request, args, report=True, replanner=replanner)
    protocol = "crafter-all-128" if (args.val_envs, args.val_cap) == (128, 2000) else None
    result = dict(score=score, step=checkpoint["step"], episodes_n=len(episodes), episodes=episodes,
                  parse_rate=rate, seconds=perf_counter() - start, plan=PLAN_LENGTH, horizon=HORIZON,
                  args=dict(game="crafter", seeds=f"150000000:{150000000 + args.val_envs}", max_steps=args.val_cap,
                            seed=0, protocol=protocol, imagine=False, plans=PLANS, decode="topk", top_k=TOP_K,
                            temperature=1.0, gamma=checkpoint["args"]["value_gamma"],
                            score="real_reward_plus_value", execute=1, horizon=HORIZON,
                            value_weight=args.value_weight, replan_mode=args.replan_mode,
                            carried_plan=args.replan_mode == "carry"))
    pending = args.eval_output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(args.eval_output)
    print(f"RGB_ENV_EVAL_DONE {len(episodes)} worlds score={score:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "teacher-train", "teacher-labels"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, value in dict(envs=128, rollout_steps=32, train_every=16, minibatch=32, updates=400, workers=8,
                            train_cap=1000, val_envs=16, val_cap=1000, validate_every=20, save_every=10,
                            phasic_every=2, phasic_steps=64, phasic_batch=64, chunk=256).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compact-eos", action="store_true")
    parser.add_argument("--shared-prefix-rollouts", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--first-action-grpo", action="store_true")
    parser.add_argument("--continuation-advantage", action="store_true")
    parser.add_argument("--replan-mode", choices=("carry", "distinct_first"))
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--format-penalty", type=float, default=.25)
    parser.add_argument("--std-floor", type=float, default=.05)
    for key in ("dreamer-tok", "dreamer-dyn", "dreamer-heads", "evaluate-checkpoint", "eval-output"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--dreamer-chunk", type=int, default=256)
    parser.add_argument("--dreamer-update-steps", type=int, default=8)
    parser.add_argument("--dreamer-batch", type=int, default=16)
    parser.add_argument("--dreamer-buffer", type=int, default=2048)
    args = parser.parse_args()
    counts = (args.envs, args.rollout_steps, args.train_every, args.minibatch, args.updates, args.workers,
              args.train_cap, args.val_envs, args.val_cap, args.validate_every, args.save_every,
              args.phasic_every, args.phasic_steps, args.phasic_batch)
    if min(counts) < 1 or args.chunk < PLANS or args.rollout_steps % args.train_every:
        parser.error("Positive rollout settings and complete eight-plan groups are required")
    if (args.envs * PLANS * args.rollout_steps // args.train_every) % args.minibatch:
        parser.error("Each GRPO collection must fit whole minibatches of eight-plan groups")
    if not 0 <= args.value_weight <= 1 or not 0 <= args.format_penalty <= 1 or not 0 < args.std_floor <= 1:
        parser.error("Check value-weight, format-penalty and std-floor")
    if not args.first_action_grpo and args.value_weight != 1:
        parser.error("Weighted Value requires the fixed-horizon first-action GRPO variant")
    if args.continuation_advantage and not args.first_action_grpo:
        parser.error("Continuation advantage requires first-action GRPO")
    use_dreamer = bool(args.dreamer_heads)
    if use_dreamer and args.shared_prefix_rollouts:
        parser.error("Shared-prefix world rollouts are a Crafter variant")
    if use_dreamer and (not args.first_action_grpo or not args.dreamer_dyn or not args.dreamer_tok
                        or min(args.dreamer_chunk, args.dreamer_update_steps, args.dreamer_batch) < 1
                        or args.dreamer_batch > args.dreamer_buffer):
        parser.error("Dreamer requires first-action GRPO, all three world checkpoints and positive world batches")
    if args.replan_mode and (use_dreamer or not args.first_action_grpo
                             or args.continuation_advantage != (args.replan_mode == "carry")):
        parser.error("Replanning requires Crafter and the matching first-action or continuation objective")
    if args.replan_mode == "distinct_first" and args.minibatch % PLANS:
        parser.error("Distinct-first GRPO requires a whole number of plan groups per minibatch")
    if args.evaluate_checkpoint and not args.eval_output:
        parser.error("Evaluation requires --eval-output")
    checkpoint = torch.load(args.evaluate_checkpoint or args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["args"]
    value_ok = (checkpoint.get("critic_hl") and cfg.get("value_gae_lambda") is not None if use_dreamer else
                cfg["value_loss"] == "mse")
    if (not args.evaluate_checkpoint and checkpoint["step"] != 60000
            or not cfg.get("rgb_policy") or cfg["plan"] != PLAN_LENGTH or not value_ok):
        parser.error("Expected final Stage 1 RGB plan16 with HL-Gauss + GAE for Dreamer or scalar Value for Crafter")
    args.max_tokens = cfg["gen_tokens"]
    if args.replan_mode:
        args.replan_gamma = cfg["value_gamma"]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    if args.evaluate_checkpoint:
        if use_dreamer:
            evaluate_dreamer(args, checkpoint)
        else:
            evaluate_real_env(args, checkpoint)
        return
    with ExitStack() as stack:
        histories, request = stack.enter_context(crafter_worlds(range(170000000, 170000000 + args.envs), args.workers,
                                                               cfg["value_gamma"], replayable=True,
                                                               shared_prefixes=args.shared_prefix_rollouts))
        validation = None
        if not args.profile:
            _, validation = stack.enter_context(crafter_worlds(range(150000000, 150000000 + args.val_envs), args.workers,
                                                              cfg["value_gamma"], replayable=True,
                                                              shared_prefixes=args.shared_prefix_rollouts))
        run(args, checkpoint, histories, request, validation)


if __name__ == "__main__":
    main()
