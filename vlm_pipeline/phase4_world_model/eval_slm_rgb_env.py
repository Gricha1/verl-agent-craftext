"""Evaluate the RGB SLM on stock Crafter with real-environment plan scoring."""

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from hl_critic import attach_for
from slm_plan_text import EOS, parse_plan, prompt_parts
from train_slm_reason_act_d4 import SLMCrafterRGB


PLANS, PLAN_LENGTH, HORIZON, TOP_K = 8, 16, 8, 20
CANONICAL_SEEDS = "150000000:150000128"


def complete_plan(plan):
    return plan + (0,) * (HORIZON - len(plan)) if plan else plan


@torch.inference_mode()
def decode_compact(model, h, past, mask, rng, max_tokens):
    """Free KV rows after EOS, retaining the original order and sampling shape."""
    rows = torch.arange(len(h), device=h.device)
    tokens = torch.full((len(h), max_tokens), EOS, dtype=torch.long, device=h.device)
    full_probs = torch.empty((len(h), TOP_K), dtype=torch.float32, device=h.device)
    done = torch.zeros(len(h), dtype=torch.bool, device=h.device)
    for position in range(max_tokens):
        logits, ids = model.lm_head(h).float().topk(TOP_K, dim=-1)
        full_probs.index_copy_(0, rows, logits.softmax(-1))
        choices = torch.multinomial(full_probs, 1, generator=rng).index_select(0, rows)
        token = ids.gather(1, choices).masked_fill(done[:, None], EOS)
        tokens[rows, position] = token[:, 0]
        done |= token[:, 0] == EOS
        if done.all():
            return tokens[:, :position + 1]
        if (position + 1) % 16 == 0:
            keep = (~done).nonzero(as_tuple=True)[0]
            if len(keep) * 4 <= len(rows) * 3:
                past.batch_select_indices(keep)
                rows = rows.index_select(0, keep)
                mask = mask.index_select(0, keep)
                token = token.index_select(0, keep)
                done = done.index_select(0, keep)
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
        out = model.backbone(inputs_embeds=model.embed(token), attention_mask=mask,
                             past_key_values=past, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
    return tokens


@torch.inference_mode()
def sample_plans(model, windows, pre, post, text, rng, chunk, max_tokens, *, keep_tokens=False, compact_eos=False,
                 plans_per_state=PLANS):
    answers = []
    for batch in windows.split(chunk // plans_per_state):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, mask, _ = model.prefix(batch, pre, post.expand(len(batch), -1),
                                        torch.ones_like(post).expand(len(batch), -1))
            out = model.backbone(inputs_embeds=emb, attention_mask=mask, use_cache=True)
            h = out.last_hidden_state[:, -1].repeat_interleave(plans_per_state, dim=0)
            past = out.past_key_values
            past.batch_repeat_interleave(plans_per_state)
            mask = mask.repeat_interleave(plans_per_state, dim=0)
            if compact_eos:
                sampled = decode_compact(model, h, past, mask, rng, max_tokens)
            else:
                done = torch.zeros(len(h), dtype=torch.bool, device=h.device)
                tokens = []
                for _ in range(max_tokens):
                    logits, ids = model.lm_head(h).float().topk(TOP_K, dim=-1)
                    picked = torch.multinomial(logits.softmax(-1), 1, generator=rng)
                    token = ids.gather(1, picked).masked_fill(done[:, None], EOS)
                    tokens.append(token)
                    done |= token[:, 0] == EOS
                    if done.all():
                        break
                    mask = torch.cat((mask, torch.ones_like(token)), dim=1)
                    out = model.backbone(inputs_embeds=model.embed(token), attention_mask=mask,
                                         past_key_values=past, use_cache=True)
                    past, h = out.past_key_values, out.last_hidden_state[:, -1]
                sampled = torch.cat(tokens, dim=1)
        for row in sampled.tolist():
            stop = row.index(EOS) if EOS in row else len(row)
            plan = tuple(action for action in (parse_plan(text.decode(row[:stop])) or ()) if action is not None)[:HORIZON]
            answers.append((row[:stop + 1], plan) if keep_tokens else plan)
    return [answers[i:i + plans_per_state] for i in range(0, len(answers), plans_per_state)]


def roll_out(world, history, plans, gamma):
    results = {}
    for plan in dict.fromkeys(plans):
        if not plan:
            continue
        branch = deepcopy(world, {id(world._textures): world._textures})
        frames, total, discount, done = list(history), 0.0, 1.0, False
        for action in plan:
            frame, reward, done, _ = branch.step(action)
            frames.append(frame[:63, :63])
            total += discount * reward
            discount *= gamma
            if done:
                break
        results[plan] = (total, discount, None if done else np.stack(frames[-4:]))
    return results


def roll_out_shared_prefix(world, history, plans, gamma):
    """Reuse common transitions in the replayable Crafter environment."""
    ordered_plans = list(dict.fromkeys(plan for plan in plans if plan))
    if not ordered_plans:
        return {}
    trie = {}
    for plan in ordered_plans:
        node = trie
        for action in plan:
            node = node.setdefault(action, {})
        node[None] = plan
    results = {}

    def finish(node, total, discount):
        for action, child in node.items():
            if action is None:
                results[child] = total, discount, None
            else:
                finish(child, total, discount)

    def visit(node, branch, frames, total, discount):
        plan = node.get(None)
        if plan is not None:
            results[plan] = total, discount, np.stack(frames)
        children = [(action, child) for action, child in node.items() if action is not None]
        for index, (action, child) in enumerate(children):
            active = branch if index == len(children) - 1 else deepcopy(branch, {id(branch._textures): branch._textures})
            frame, reward, done, _ = active.step(action)
            score = total + discount * reward
            if done:
                finish(child, score, discount * gamma)
            else:
                visit(child, active, frames[1:] + [frame[:63, :63]], score, discount * gamma)

    visit(trie, deepcopy(world, {id(world._textures): world._textures}), list(history), 0.0, 1.0)
    return {plan: results[plan] for plan in ordered_plans}


def dreamer_context(env):
    import crafter
    from crafter_balrog_text import frame_info, relative_frame
    from prepare import ACHIEVEMENT_IDS, describe

    player = env._player
    observed = frame_info(env, dict(inventory=player.inventory, player_pos=player.pos, semantic=env._sem_view()))
    observed.update(daylight=env._world.daylight, ripe_plants=[
        obj.pos for obj in env._world.objects if isinstance(obj, crafter.objects.Plant) and obj.ripe
    ])
    packed = np.empty(66, dtype=np.int32)
    packed[:-1] = describe(relative_frame(observed)[0])[0]
    packed[-1] = sum(1 << ACHIEVEMENT_IDS[name] for name, count in player.achievements.items() if count > 0)
    return packed


def crafter_worker(connection, seeds, gamma, replayable, shared_prefixes=False):
    import crafter

    if replayable:
        from crafter_state_bank import ReplayEnv, freeze, thaw

    env_type = ReplayEnv if replayable else crafter.Env
    run_branches = roll_out_shared_prefix if shared_prefixes else roll_out
    worlds = {seed: env_type(size=(64, 64), seed=seed, length=10**9) for seed in seeds}
    if replayable:
        for world in worlds.values():
            world.order_salt = 0
    histories = {seed: [world.reset()[:63, :63]] * 4 for seed, world in worlds.items()}
    connection.send(histories)
    while request := connection.recv():
        command, inputs = request
        if command == "score":
            output = {seed: run_branches(worlds[seed], histories[seed], plans, gamma)
                      for seed, plans in inputs.items()}
        elif command == "preview_steps" and replayable:
            output = {}
            for seed, actions in inputs.items():
                world = worlds[seed]
                results = {}
                for action in actions:
                    branch = deepcopy(world, {id(world._textures): world._textures})
                    frame, reward, done, _ = branch.step(action)
                    window = histories[seed][1:] + [frame[:63, :63]]
                    results[action] = float(reward), window, None if done else freeze(branch, window)
                output[seed] = results
        elif command == "score_previews" and replayable:
            output = {}
            for seed, previews in inputs.items():
                output[seed] = {}
                for action, (state, plans) in previews.items():
                    branch, window = thaw(state, worlds[seed]._textures)
                    # Reuse common action prefixes within this cloned world.
                    output[seed][action] = run_branches(branch, window, plans, gamma)
        elif command == "context":
            output = {seed: dreamer_context(worlds[seed]) for seed in inputs}
        elif command == "step":
            output = {}
            for seed, action in inputs.items():
                frame, reward, done, info = worlds[seed].step(action)
                histories[seed] = histories[seed][1:] + [frame[:63, :63]]
                achievements = sorted(key for key, count in info["achievements"].items() if count > 0)
                end = ("death" if info["inventory"]["health"] <= 0 else "other") if done else ""
                output[seed] = histories[seed], float(reward), achievements, end
        elif command in ("reset", "rewind") and replayable:
            for seed in inputs:
                if command == "rewind":
                    worlds[seed]._episode = 0
                histories[seed] = [worlds[seed].reset()[:63, :63]] * 4
            output = {seed: histories[seed] for seed in inputs}
        elif command == "snapshot" and replayable:
            output = {seed: freeze(worlds[seed], histories[seed]) for seed in inputs}
        elif command == "restore" and replayable:
            for seed, payload in inputs.items():
                worlds[seed], histories[seed] = thaw(payload, worlds[seed]._textures)
            output = {seed: histories[seed] for seed in inputs}
        else:
            raise ValueError(f"Unknown Crafter worker command {command}")
        connection.send(output)
    connection.close()


@contextmanager
def crafter_worlds(seeds, workers, gamma, *, replayable=False, shared_prefixes=False):
    # Fork before CUDA is initialized. Workers only run CPU Crafter.
    if shared_prefixes and not replayable:
        raise ValueError("Shared prefixes require replayable Crafter")
    ctx = get_context("fork")
    processes, clients = [], []
    try:
        for group in np.array_split(list(seeds), min(workers, len(seeds))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=crafter_worker, args=(child, group.tolist(), gamma, replayable, shared_prefixes),
                                  daemon=True)
            process.start()
            child.close()
            processes.append(process)
            clients.append((parent, group.tolist()))
        histories = {}
        for pipe, _ in clients:
            histories.update(pipe.recv())

        def request(command, inputs):
            waiting = []
            for pipe, group in clients:
                shard = {seed: inputs[seed] for seed in group if seed in inputs}
                if shard:
                    pipe.send((command, shard))
                    waiting.append(pipe)
            result = {}
            for pipe in waiting:
                result.update(pipe.recv())
            return result

        yield histories, request
    finally:
        for pipe, _ in clients:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
            pipe.close()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()


@torch.inference_mode()
def end_values(model, frames, pre, post, chunk):
    values = []
    for part in np.array_split(frames, (len(frames) + chunk - 1) // chunk):
        batch = torch.from_numpy(np.stack(part)).cuda()
        post_ids = post.expand(len(batch), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, mask, _ = model.prefix(batch, pre, post_ids, torch.ones_like(post_ids))
            state = model.backbone(inputs_embeds=emb, attention_mask=mask).last_hidden_state[:, -1]
            outputs = model.value_head(state)
        values.extend(outputs.float().reshape(-1).tolist())
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol", choices=("crafter-all-128",))
    parser.add_argument("--seeds", default=CANONICAL_SEEDS)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--value-weight", type=float)
    args = parser.parse_args()
    if args.protocol and (args.seeds, args.max_steps, args.seed) != (CANONICAL_SEEDS, 2000, 0):
        parser.error("crafter-all-128 uses seeds 150000000–150000127, 2000 steps and planning seed 0")
    if args.chunk < PLANS or args.workers < 1:
        parser.error("chunk must accommodate a group of 8 plans, and workers must be positive")
    if args.value_weight is not None and not 0 <= args.value_weight <= 1:
        parser.error("value-weight must be between 0 and 1")

    clock = perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["args"]
    if not cfg.get("rgb_policy") or cfg["plan"] != PLAN_LENGTH or len(checkpoint["tasks"]) != 1:
        raise ValueError("Expected an RGB All Achievements policy trained on 16-action plans")
    start, stop = map(int, args.seeds.split(":"))
    if stop <= start:
        parser.error("At least one Crafter seed is required")
    with crafter_worlds(range(start, stop), args.workers, cfg["value_gamma"]) as (histories, request):
        result = evaluate(args, checkpoint, cfg, histories, request, clock)
    pending = args.out.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(args.out)
    print(f"EVAL_DONE {result['episodes_n']} worlds, score={result['score']:.6f}", flush=True)


def evaluate(args, checkpoint, cfg, histories, request, clock):
    text = PreTrainedTokenizerFast(tokenizer_file=str(Path(cfg["text_tokenizer"]) / "tokenizer.json"))
    lm_cfg = AutoConfig.from_pretrained(cfg["init_checkpoint"])
    lm_cfg.vocab_size = len(text)
    lm = AutoModelForCausalLM.from_config(lm_cfg)
    model = attach_for(SLMCrafterRGB(lm, cfg["readout"]).cuda(), checkpoint)
    if cfg.get("cql_alpha", 0.0) > 0:
        model.add_action_value_head()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    pre_text, post_text = prompt_parts(checkpoint["tasks"][0], PLAN_LENGTH)
    pre, post = [torch.tensor([text.encode(s, add_special_tokens=False)], device="cuda")
                 for s in (pre_text, post_text)]
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    active = sorted(histories)
    records = {seed: dict(seed=seed, steps=0, ret=0.0, achievements=[], end="timeout") for seed in active}
    timing = Counter()
    parsed = candidates = 0
    fixed_horizon = args.value_weight is not None
    value_weight = args.value_weight if fixed_horizon else 1.0

    for step in range(args.max_steps):
        start_step = perf_counter()
        windows = torch.from_numpy(np.stack([histories[i] for i in active])).cuda()
        plans = sample_plans(model, windows, pre, post, text, rng, args.chunk, cfg["gen_tokens"] or 176)
        timing["generation"] += perf_counter() - start_step
        candidates += len(active) * PLANS
        parsed += sum(bool(plan) for group in plans for plan in group)
        if fixed_horizon:
            plans = [[complete_plan(plan) for plan in group] for group in plans]
        start_branches = perf_counter()
        branches = request("score", dict(zip(active, plans, strict=True)))
        timing["branches"] += perf_counter() - start_branches
        start_value = perf_counter()
        endings = [window for seed in active for _, _, window in branches[seed].values() if window is not None]
        values = iter(end_values(model, endings, pre, post, args.chunk)) if endings else iter(())
        actions = {}
        for seed in active:
            scores = {plan: reward + value_weight * gamma * next(values) if window is not None else reward
                      for plan, (reward, gamma, window) in branches[seed].items()}
            actions[seed] = max(scores, key=scores.get)[0] if scores else 0
        outcomes = request("step", actions)
        next_active = []
        for seed in active:
            histories[seed], reward, achievements, end = outcomes[seed]
            rec = records[seed]
            rec["steps"] += 1
            rec["ret"] += reward
            rec["achievements"] = achievements
            if end:
                rec["end"] = end
            else:
                next_active.append(seed)
        timing["value_and_env"] += perf_counter() - start_value
        active = next_active
        if step % 20 == 0 or not active:
            print(json.dumps(dict(step=step + 1, active=len(active), worlds=len(records),
                                  parse_rate=parsed / candidates, elapsed=perf_counter() - clock,
                                  timing=timing)), flush=True)
        if not active:
            break
    episodes = list(records.values())
    score = sum(len(ep["achievements"]) for ep in episodes) / len(episodes)
    protocol = {**vars(args), "checkpoint": str(args.checkpoint), "out": str(args.out),
                "game": "crafter", "imagine": False, "score": "real_reward_plus_value",
                "horizon": HORIZON, "plans": PLANS, "execute": 1,
                "decode": "topk", "top_k": TOP_K, "temperature": 1.0, "gamma": cfg["value_gamma"]}
    if fixed_horizon:
        protocol.update(fixed_horizon=True, short_plan_continuation="Noop")
    return dict(score=score, step=checkpoint["step"], args=protocol, plan=PLAN_LENGTH,
                horizon=HORIZON, episodes_n=len(episodes), episodes=episodes,
                parse_rate=parsed / candidates, seconds=perf_counter() - clock, timing=timing)


if __name__ == "__main__":
    main()
