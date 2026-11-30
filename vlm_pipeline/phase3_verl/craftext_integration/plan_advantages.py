"""Group-relative plan quality and a separate parser signal for the Crafter actor."""

from collections import defaultdict

import torch
from torch.nn.utils.rnn import pad_sequence


PLAN_FORMAT_ADVANTAGE = 0.25


def first_action_advantages(scores, plans, *, format_penalty, std_floor, score_continuations=False):
    """Compare first actions across groups and distinct continuations within each group."""
    advantages = torch.zeros_like(scores)
    response_weights = torch.zeros_like(scores)
    continuation = torch.zeros_like(scores)
    continuation_weights = torch.zeros_like(scores)
    score_std = scores.new_zeros(len(plans))
    distinct = []
    for index, group in enumerate(plans):
        candidates = defaultdict(lambda: defaultdict(list))
        for slot, plan in enumerate(group):
            if plan:
                candidates[plan[0]][plan].append(slot)
            else:
                advantages[index, slot] = -format_penalty
                response_weights[index, slot] = 1.0
        distinct.append(len(candidates))
        if not candidates:
            continue
        branch_scores = [scores[index, [slots[0] for slots in branches.values()]]
                         for branches in candidates.values()]
        means = torch.stack([branch.mean() for branch in branch_scores])
        if len(candidates) > 1:
            score_std[index] = means.std()
        scaled = (means - means.mean()) / score_std[index].clamp_min(std_floor)
        for branches, branch, value in zip(candidates.values(), branch_scores, scaled, strict=True):
            slots = [slot for copies in branches.values() for slot in copies]
            advantages[index, slots] = value
            if value != 0:
                response_weights[index, slots] = 1.0 / len(slots)
            if score_continuations and len(branches) > 1:
                relative = (branch - branch.mean()) / branch.std().clamp_min(std_floor)
                for copies, advantage in zip(branches.values(), relative, strict=True):
                    continuation[index, copies] = advantage
                    if advantage != 0:
                        continuation_weights[index, copies] = 1.0 / (len(branches) * len(copies))
    return advantages, response_weights, score_std, distinct, continuation, continuation_weights


def plan_advantages(scores, parsed, *, normalize):
    """Normalize scores among parsed candidates, then add the per-response format signal."""
    counts = parsed.sum(dim=1, keepdim=True)
    valid_scores = scores.masked_fill(~parsed, 0)
    average = valid_scores.sum(dim=1, keepdim=True) / counts.clamp_min(1)
    centered = (valid_scores - average).masked_fill(~parsed, 0)
    variance = centered.square().sum(dim=1, keepdim=True) / (counts - 1).clamp_min(1)
    std = variance.sqrt()
    quality = centered / (std + 1e-6) if normalize else centered
    format_signal = torch.where(parsed, PLAN_FORMAT_ADVANTAGE, -PLAN_FORMAT_ADVANTAGE)
    return quality + format_signal, quality, std


def ragged_plan_advantages(scores, parsed, group_ids, *, normalize):
    """Pack the veRL rows by rollout UID without including padding in any group."""
    group_rows = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        group_rows[group_id].append(index)
    indices = pad_sequence([torch.as_tensor(group, device=scores.device) for group in group_rows.values()],
                           batch_first=True, padding_value=-1)
    occupied = indices >= 0
    gather = indices.clamp_min(0)
    valid = parsed[gather] & occupied
    advantage, quality, std = plan_advantages(scores[gather], valid, normalize=normalize)
    rows = indices[occupied]
    return (torch.zeros_like(scores).scatter_(0, rows, advantage[occupied]),
            torch.zeros_like(scores).scatter_(0, rows, quality[occupied]),
            std, ~valid.any(dim=1))
