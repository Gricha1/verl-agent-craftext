"""Crafter scoring for carried proposals and counterfactual replanning."""

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import torch

from eval_slm_rgb_env import PLANS, complete_plan, end_values, sample_plans
from slm_plan_text import NAMES


def rank_branches(learner, branches, chunk, value_weight):
    ends = [frame for plans in branches.values() for _, _, frame in plans.values() if frame is not None]
    values = iter(end_values(learner.actor_critic, ends, learner.pre, learner.post, chunk)) if ends else iter(())
    return {
        state: {plan: (reward, 0.0 if frame is None else discount * next(values), frame is None)
                for plan, (reward, discount, frame) in plans.items()}
        for state, plans in branches.items()
    }


def pick(proposals, ranks, value_weight):
    plans = dict.fromkeys(complete_plan(p) for p in proposals if p)
    if not plans:
        return (0,)
    winner = max(plans, key=lambda p: ranks[p][0] + value_weight * ranks[p][1])
    return next(p for p in proposals if p and complete_plan(p) == winner)


class RGBReplanner:
    def __init__(self, mode):
        self.mode = mode
        self.tails = {}
        self.action_samples = []

    def reset(self, request, seeds):
        tails = self.tails.setdefault(request, {})
        for seed in seeds:
            tails.pop(seed, None)

    def propose(self, learner, histories, rng, args, timings, *, measure_raw=False):
        images = torch.as_tensor(np.stack(list(histories.values())), device="cuda")
        groups = sample_plans(learner.actor_critic, images, learner.pre, learner.post, learner.tokenizer,
                              rng, args.chunk, args.max_tokens, keep_tokens=True,
                              plans_per_state=1 if self.mode == "distinct_first" and not measure_raw else PLANS)
        if self.mode != "distinct_first":
            return dict(zip(histories, groups, strict=True)), None
        from .rgb_distinct_actions import distinct_proposals

        if measure_raw:
            timings["raw_candidates"] += sum(len(group) for group in groups)
            timings["raw_do_candidates"] += sum(bool(p) and p[0] == NAMES.index("Do") for group in groups for _, p in group)
            timings["raw_valid_candidates"] += sum(bool(p) for group in groups for _, p in group)
        proposed, policy = distinct_proposals(learner, images, groups, rng, args)
        return dict(zip(histories, proposed, strict=True)), policy

    def receding_scores(self, learner, request, groups, rng, args, timings):
        actions = {seed: list(dict.fromkeys(p[0] for _, p in group if p)) for seed, group in groups.items()}
        previews = request("preview_steps", actions)
        active = {(seed, act): state[1] for seed, rows in previews.items() for act, state in rows.items()
                  if state[2] is not None}
        next_plans = {}
        if active:
            start = perf_counter()
            fresh, _ = self.propose(learner, active, rng, args, Counter())
            timings["replan_generation"] += perf_counter() - start
            next_plans = {key: [p for _, p in proposals if p] for key, proposals in fresh.items()}
        requests = defaultdict(dict)
        for (seed, act), fresh in next_plans.items():
            candidates = fresh or [(0,)]
            if self.mode == "carry":
                candidates = [*candidates, *(p[1:] for _, p in groups[seed] if len(p) > 1 and p[0] == act)]
            to_score = list(dict.fromkeys(complete_plan(p) for p in candidates))
            to_score.extend((p[0],) for p in list(to_score) if (p[0],) not in to_score)
            requests[seed][act] = previews[seed][act][2], to_score
        start = perf_counter()
        second = request("score_previews", requests) if requests else {}
        ranks = rank_branches(learner, {(seed, act): plans for seed, row in second.items() for act, plans in row.items()},
                              args.chunk, args.value_weight)
        scores, returns = {}, {}
        for seed, group in groups.items():
            scores[seed], returns[seed] = [], []
            for _, plan in group:
                reward, target = 0.0, 0.0
                if plan:
                    action = plan[0]
                    reward, _, state = previews[seed][action]
                    target = reward
                    if state is not None:
                        key = seed, action
                        fresh = next_plans[key]
                        tail = plan[1:] if self.mode == "carry" else ()
                        proposals = [*fresh, tail] if fresh or tail else [(0,)]
                        picked = pick(proposals, ranks[key], args.value_weight)
                        r1, continuation_value, _ = ranks[key][(picked[0],)]
                        reward += args.replan_gamma * r1
                        target = reward + args.replan_gamma * continuation_value
                        timings["replan_suffix_proposals"] += bool(tail)
                        timings["replan_suffix_won"] += bool(tail and picked == tail)
                scores[seed].append(target)
                returns[seed].append(reward)
        timings["replan_branches"] += perf_counter() - start
        return scores, returns

    def resample_first(self, learner, histories, groups, rng, args, timings):
        starts = {seed: {p[0] for _, p in group if p} for seed, group in groups.items()}
        unclear = {seed: histories[seed] for seed, moves in starts.items() if len(moves) < 2}
        if not unclear:
            return
        extra, _ = self.propose(learner, unclear, rng, args, Counter())
        for seed, fresh in extra.items():
            group, known = groups[seed], starts[seed]
            slots = [i for i, (_, p) in enumerate(group) if p or not known]
            for tokens, plan in fresh:
                if not plan or plan[0] in known:
                    continue
                group[slots.pop()] = tokens, plan
                known.add(plan[0])
                timings["first_action_added_candidates"] += 1
                if len(known) == 2:
                    timings["first_action_recovered_groups"] += 1
                    break
        timings["first_action_resampled_groups"] += len(unclear)

    @torch.inference_mode()
    def step(self, learner, histories, request, rng, args, timings, training_sample):
        start = perf_counter()
        groups, policy = self.propose(learner, histories, rng, args, timings, measure_raw=training_sample)
        if training_sample and self.mode == "carry":
            self.resample_first(learner, histories, groups, rng, args, timings)
        timings["generation"] += perf_counter() - start
        tails = self.tails.setdefault(request, {})
        options = {seed: [p for _, p in group if p] for seed, group in groups.items()}
        if self.mode == "carry":
            for seed, row in options.items():
                if tail := tails.get(seed):
                    row.append(tail)
                    timings["carried_candidates"] += 1
        start = perf_counter()
        branches = request("score", {seed: list(dict.fromkeys(complete_plan(p) for p in row))
                                     for seed, row in options.items()})
        ranks = rank_branches(learner, branches, args.chunk, args.value_weight)
        selected = {seed: pick(row, ranks[seed], args.value_weight) for seed, row in options.items()}
        timings["branches"] += perf_counter() - start
        scores, returns = {}, {}
        if training_sample:
            scores, returns = self.receding_scores(learner, request, groups, rng, args, timings)
            if policy is not None:
                self.action_samples.append(policy)
        start = perf_counter()
        outcomes = request("step", {seed: p[0] for seed, p in selected.items()})
        timings["executed_do"] += sum(p[0] == NAMES.index("Do") for p in selected.values())
        timings["value_and_env"] += perf_counter() - start
        if self.mode == "carry":
            for seed, winner in selected.items():
                timings["carried_winners"] += bool(tails.get(seed) == winner)
                if winner[1:] and not outcomes[seed][3]:
                    tails[seed] = winner[1:]
                else:
                    tails.pop(seed, None)
        return (list(groups.values()), [scores[s] for s in histories] if training_sample else [],
                [returns[s] for s in histories] if training_sample else [], outcomes)
