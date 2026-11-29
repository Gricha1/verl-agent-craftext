"""Stage 2 GRPO on plans evaluated in copies of the real Crafter environment."""

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sample_factory.algo.utils.tensor_dict import TensorDict
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from eval_slm_rgb_env import HORIZON, PLAN_LENGTH, PLANS, TOP_K, complete_plan, crafter_worlds, end_values, sample_plans
from slm_plan_text import EOS, NAMES, prompt_parts
from train_slm_reason_act_d4 import SLMCrafterRGB, load_split
from .plan_advantages import PLAN_FORMAT_ADVANTAGE, first_action_advantages, plan_advantages
from .phasic_actor import text_roles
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


class RGBLearner(PhasicGroupLearner):
    def __init__(self, actor, reference, batch_size, pre, post, tokenizer):
        super().__init__(actor, reference, batch_size)
        self.pre, self.post, self.tokenizer = pre, post, tokenizer
        self.value_optimizer = torch.optim.AdamW(actor.value_head.parameters(), lr=self.curr_lr, weight_decay=0.01)

    def inputs(self, frames):
        post = self.post.expand(len(frames), -1)
        return frames, self.pre, post, torch.ones_like(post)

    def forward_responses(self, model, batch):
        _, logits, _ = model(*self.inputs(batch.pixel_values), batch.input_ids, batch.response_mask)
        return logits, batch.input_ids

    def fit_value(self, frames, targets):
        self.value_optimizer.zero_grad(set_to_none=True)
        error = torch.zeros((), device=self.device)
        for start in range(0, len(frames), self.batch_size):
            images = torch.as_tensor(np.stack(frames[start:start + self.batch_size])).cuda()
            expected = targets[start:start + self.batch_size]
            with torch.no_grad(), self.autocast():
                emb, mask, _ = self.actor_critic.prefix(*self.inputs(images))
                hidden = self.actor_critic.backbone(inputs_embeds=emb, attention_mask=mask).last_hidden_state[:, -1]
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
            frames, tokens, targets, valid = teacher.sample(batch_size, step, index)
            mb = SimpleNamespace(**pad_responses(frames, tokens, self.tokenizer))
            self.aux_optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                _, logits, values = self.actor_critic(*self.inputs(mb.pixel_values), mb.input_ids, mb.response_mask)
                ce = F.cross_entropy(logits[mb.text_mask], mb.input_ids[mb.text_mask])
                plan_kl = masked_kl(self.plan_anchor, mb, logits, mb.response_mask & ~mb.text_mask,
                                    self.forward_responses)
                squared = (values - torch.as_tensor(targets, device=self.device)).square()
                valid = torch.as_tensor(valid, device=self.device)
                value_loss = (squared * valid).sum() / valid.sum().clamp_min(1)
            (ce + plan_kl + value_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), 1.0, error_if_nonfinite=True)
            self.aux_optimizer.step()
            self.aux_steps += 1
            stats.append((float(ce.detach()), float(plan_kl.detach()), float(value_loss.detach()), int(valid.sum())))
        return {"aux/bc_ce": mean(row[0] for row in stats), "aux/bc_plan_kl": mean(row[1] for row in stats),
                "aux/critic_mse": mean(row[2] for row in stats), "aux/value_targets": sum(row[3] for row in stats),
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
        self.labels = labels.open("rb")
        offsets = []
        offset = 0
        for line in self.labels:
            offsets.append(offset)
            offset += len(line)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        print(f"RGB_TEACHER {len(self.frames)} frames {len(self.offsets)} labels", flush=True)

    def sample(self, batch, step, index):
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
        histories = np.maximum(indices[:, None] + np.arange(-3, 1), self.first[indices, None])
        return self.frames[histories, :63, :63], targets, self.returns[indices], self.valid[indices]


@torch.inference_mode()
def plan_step(learner, histories, request, rng, args, timings, *, training_sample=False):
    seeds = list(histories)
    images = torch.as_tensor(np.stack([histories[seed] for seed in seeds])).cuda()
    start = perf_counter()
    groups = sample_plans(learner.actor_critic, images, learner.pre, learner.post, learner.tokenizer, rng,
                          args.chunk, args.max_tokens, keep_tokens=True)
    if args.first_action_grpo and training_sample:
        first_actions = [{plan[0] for _, plan in group if plan} for group in groups]
        retries = [index for index, actions in enumerate(first_actions) if len(actions) < 2]
        if retries:
            alternatives = sample_plans(learner.actor_critic, images[retries], learner.pre, learner.post,
                                        learner.tokenizer, rng, args.chunk, args.max_tokens, keep_tokens=True)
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
    branches = request("score", {seed: [plan for _, plan in group if plan]
                                 for seed, group in zip(seeds, groups, strict=True)})
    timings["branches"] += perf_counter() - start
    start = perf_counter()
    endings = [frame for seed in seeds for _, _, frame in branches[seed].values() if frame is not None]
    values = iter(end_values(learner.actor_critic, endings, learner.pre, learner.post, args.chunk)) if endings else iter(())
    scores, returns, actions = [], [], {}
    for seed, group in zip(seeds, groups, strict=True):
        value = {plan: reward + args.value_weight * discount * next(values) if frames is not None else reward
                 for plan, (reward, discount, frames) in branches[seed].items()}
        scores.append([value.get(plan, 0.0) for _, plan in group])
        returns.append([branches[seed][plan][0] if plan else 0.0 for _, plan in group])
        actions[seed] = max(value, key=value.__getitem__)[0] if value else 0
    outcomes = request("step", actions)
    timings["value_and_env"] += perf_counter() - start
    return groups, scores, returns, outcomes


def collect(learner, histories, request, rng, args, gamma, episode_steps):
    timings = Counter()
    sampled, reward_steps, terminals, episodes = [], [], [], []
    for index in range(args.rollout_steps):
        training_sample = index % args.train_every == 0
        groups, scores, returns, outcomes = plan_step(learner, histories, request, rng, args, timings,
                                                       training_sample=training_sample)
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
        end_frames = [item[0] for seed, item in outcomes.items() if seed in resets and not item[3]]
        terminal_values = iter(end_values(learner.actor_critic, end_frames, learner.pre, learner.post, args.chunk)) if end_frames else iter(())
        terminals.append([(0.0 if item[3] else next(terminal_values)) if seed in resets else None
                          for seed, item in outcomes.items()])
        histories.update(request("reset", resets))

    targets = np.asarray(end_values(learner.actor_critic, list(histories.values()), learner.pre, learner.post, args.chunk))
    values = {}
    sampled_steps = {index for index, *_ in sampled}
    for index in reversed(range(args.rollout_steps)):
        continuation = [value if stop is None else stop for value, stop in zip(targets, terminals[index], strict=True)]
        targets = np.asarray(reward_steps[index]) + gamma * np.asarray(continuation)
        if index in sampled_steps:
            values[index] = targets
    return sampled, values, episodes, timings


def validate(learner, request, args):
    seeds = range(150000000, 150000000 + args.val_envs)
    histories = request("rewind", dict.fromkeys(seeds))
    values = {}
    rng = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(args.val_cap):
        _, _, _, outcomes = plan_step(learner, histories, request, rng, args, Counter())
        histories = {seed: row[0] for seed, row in outcomes.items() if not row[3]}
        values.update({seed: len(row[2]) for seed, row in outcomes.items()})
        if not histories:
            break
    return mean(values.values())


def log(output, **metrics):
    line = json.dumps(metrics, allow_nan=False)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def save(output, step, learner, cfg, tasks, settings, request, episode_steps, rng):
    destination = output / f"checkpoint_{step:04d}.pt"
    temporary = destination.with_suffix(".tmp")
    payload = learner._get_checkpoint_dict()
    payload.update(step=step, args=cfg, tasks=tasks, settings=settings, episode_steps=episode_steps,
                   worlds=request("snapshot", dict.fromkeys(episode_steps)), value_optimizer=learner.value_optimizer.state_dict(),
                   rollout_rng=rng.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    torch.save(payload, temporary)
    temporary.replace(destination)


def run(args, checkpoint, histories, request, validation):
    cfg, tasks = checkpoint["args"], checkpoint["tasks"]
    text = PreTrainedTokenizerFast(tokenizer_file=str(Path(cfg["text_tokenizer"]) / "tokenizer.json"))
    lm_cfg = AutoConfig.from_pretrained(cfg["init_checkpoint"])
    lm_cfg.vocab_size = len(text)
    actor = SLMCrafterRGB(AutoModelForCausalLM.from_config(lm_cfg), cfg["readout"]).cuda()
    actor.load_state_dict(checkpoint["model"])
    pre, post = [torch.tensor([text.encode(part, add_special_tokens=False)], device="cuda")
                 for part in prompt_parts(tasks[0], PLAN_LENGTH)]
    learner = RGBLearner(actor, deepcopy(actor), args.minibatch, pre, post, text)
    rng = torch.Generator(device="cuda").manual_seed(42)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(norm_adv_by_std_in_grpo=True, plan_score="real_reward_plus_value", plans=PLANS,
                    top_k=TOP_K, value_gamma=cfg["value_gamma"], imagine=False)
    if args.first_action_grpo:
        settings.update(plan_score="real_reward_plus_weighted_value", fixed_horizon=HORIZON,
                        short_plan_continuation="Noop", format_valid_bonus=0.0, advantage_scope="first_action")
    else:
        for key in ("first_action_grpo", "value_weight", "format_penalty", "std_floor"):
            settings.pop(key)
    if args.profile:
        start = perf_counter()
        timing = Counter()
        for _ in range(args.rollout_steps):
            _, _, _, outcomes = plan_step(learner, histories, request, rng, args, timing)
            histories.update({seed: values[0] for seed, values in outcomes.items()})
        log(args.output, profile=True, chunk=args.chunk, real_steps=len(histories) * args.rollout_steps,
            seconds=perf_counter() - start, timing=timing, peak_gib=torch.cuda.max_memory_reserved() / 2**30)
        return
    start_step = 0
    episode_steps = dict.fromkeys(histories, 0)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if any(settings[key] != resume["settings"][key] for key in settings if key not in ("resume", "updates")):
            raise ValueError("Resume must use the saved configuration")
        learner.restore(resume)
        histories.update(request("restore", resume["worlds"]))
        episode_steps = resume["episode_steps"]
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
    teacher = RGBTeacher(args.teacher_train, args.teacher_labels, text, cfg)
    for step in range(start_step + 1, args.updates + 1):
        start = perf_counter()
        actor.eval()
        sampled, targets, episodes, timing = collect(learner, histories, request, rng, args, cfg["value_gamma"], episode_steps)
        rollout_seconds = perf_counter() - start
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
        batch = pad_responses(policy_frames, responses, text)
        extra_metrics = {}
        if args.first_action_grpo:
            adv, weights, reward_std, distinct = first_action_advantages(
                scores, all_plans, format_penalty=args.format_penalty, std_floor=args.std_floor)
            token_counts = batch["response_mask"].sum(dim=1).clamp_min(1)
            batch["policy_weights"] = ((weights.flatten().cuda() / token_counts)[:, None]
                                       .expand_as(batch["response_mask"]).contiguous())
            returns = torch.tensor(all_returns, dtype=torch.float32)
            valid_count = parsed_groups.sum().clamp_min(1)
            extra_metrics = dict(
                real_branch_reward=float(returns[parsed_groups].sum() / valid_count),
                weighted_terminal_value=float((scores - returns)[parsed_groups].sum() / valid_count),
                unique_first_actions=mean(distinct),
                single_first_action_group_rate=mean(count == 1 for count in distinct),
                zero_quality_advantage_group_rate=float((reward_std == 0).float().mean()),
                first_action_resampled_groups=timing.pop("first_action_resampled_groups", 0),
                first_action_recovered_groups=timing.pop("first_action_recovered_groups", 0),
                first_action_added_candidates=timing.pop("first_action_added_candidates", 0),
            )
        else:
            adv, _, reward_std = plan_advantages(scores, parsed_groups, normalize=True)
        if not torch.isfinite(adv).all():
            raise ValueError("Non-finite real-plan advantage")
        batch["advantages"] = adv.flatten().cuda()
        actor_start = perf_counter()
        actor_metrics = learner.train_groups(batch, args.envs * args.rollout_steps)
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
            real_plan_score=float(scores[parsed_groups].sum() / parsed_groups.sum().clamp_min(1)),
            format_advantage=0.0 if args.first_action_grpo else PLAN_FORMAT_ADVANTAGE,
            no_valid_plan_group_rate=float((~parsed_groups.any(dim=1)).float().mean()),
            reward_std=float(reward_std.mean()), advantage_std=float(adv.std(dim=1).mean()),
            episodes=len(episodes), train_achievements=mean(episodes) if episodes else None,
            online_value_mse=value_loss, peak_gpu_gib=torch.cuda.max_memory_reserved() / 2**30,
            **actor_metrics, **teacher_metrics, **extra_metrics)
        if step in (2, args.updates) or step % args.save_every == 0:
            save(args.output, step, learner, cfg, tasks, settings, request, episode_steps, rng)
        if step % args.validate_every == 0:
            actor.eval()
            log(args.output, update=step, real_steps=learner.env_steps, val_worlds=args.val_envs,
                val_cap=args.val_cap, val_achievements=validate(learner, validation, args))
    print(f"RGB_GRPO_DONE {args.updates}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "teacher-train", "teacher-labels"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, value in dict(envs=128, rollout_steps=32, train_every=16, minibatch=32, updates=400, workers=8,
                            train_cap=1000, val_envs=16, val_cap=1000, validate_every=20, save_every=10,
                            phasic_every=2, phasic_steps=64, phasic_batch=64, chunk=256).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--first-action-grpo", action="store_true")
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--format-penalty", type=float, default=.25)
    parser.add_argument("--std-floor", type=float, default=.05)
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
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["args"]
    if checkpoint["step"] != 60000 or not cfg.get("rgb_policy") or cfg["plan"] != PLAN_LENGTH or cfg["value_loss"] != "mse":
        parser.error("Expected the final RGB Stage 1 plan16 checkpoint with scalar Value")
    args.max_tokens = cfg["gen_tokens"]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    with ExitStack() as stack:
        histories, request = stack.enter_context(crafter_worlds(range(170000000, 170000000 + args.envs), args.workers,
                                                               cfg["value_gamma"], replayable=True))
        validation = None
        if not args.profile:
            _, validation = stack.enter_context(crafter_worlds(range(150000000, 150000000 + args.val_envs), args.workers,
                                                              cfg["value_gamma"], replayable=True))
        run(args, checkpoint, histories, request, validation)


if __name__ == "__main__":
    main()
