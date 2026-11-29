"""Group-relative plan quality and a separate parser signal for the Crafter actor."""

from collections import defaultdict

import torch
from torch.nn.utils.rnn import pad_sequence


PLAN_FORMAT_ADVANTAGE = 0.25


def first_action_advantages(scores, plans, *, format_penalty, std_floor):
    """Weight unique first actions equally and exclude duplicate branches from their scores."""
    advantages = torch.zeros_like(scores)
    response_weights = torch.zeros_like(scores)
    score_std = scores.new_zeros(len(plans))
    distinct = []
    for index, group in enumerate(plans):
        candidates = defaultdict(list)
        for slot, plan in enumerate(group):
            if plan:
                candidates[plan[0]].append(slot)
            else:
                advantages[index, slot] = -format_penalty
                response_weights[index, slot] = 1.0
        distinct.append(len(candidates))
        if len(candidates) < 2:
            continue
        action_scores = torch.stack([
            scores[index, list({group[slot]: slot for slot in slots}.values())].mean()
            for slots in candidates.values()
        ])
        std = action_scores.std()
        score_std[index] = std
        scaled = (action_scores - action_scores.mean()) / std.clamp_min(std_floor)
        for slots, value in zip(candidates.values(), scaled, strict=True):
            advantages[index, slots] = value
            if value != 0:
                response_weights[index, slots] = 1.0 / len(slots)
    return advantages, response_weights, score_std, distinct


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
