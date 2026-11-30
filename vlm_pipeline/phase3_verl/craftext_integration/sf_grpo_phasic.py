"""Text-only GRPO KL and the separate teacher phase for the Sample Factory learner."""

from copy import deepcopy
from statistics import mean
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .phasic_actor import topk_forward_kl
from .sf_grpo_learner import CrafterGroupLearner, pack_responses, policy_terms, response_logits


def masked_kl(reference, batch, logits, mask, forward=response_logits):
    if not mask.any():
        return logits[mask].sum()
    with torch.no_grad():
        old_logits, _ = forward(reference, batch)
    return topk_forward_kl(old_logits[mask], logits[mask]).mean()


class PhasicGroupLearner(CrafterGroupLearner):
    """Keep separate Adam state for teacher updates and match the veRL text/plan masks."""

    cache_reference_log_probs = False

    def __init__(self, actor, reference, batch_size):
        super().__init__(actor, reference, batch_size)
        self.aux_optimizer = torch.optim.Adam(actor.parameters(), lr=1e-5)
        self.plan_anchor = None
        self.text_kl_beta = 0.1
        self.target_kl = 0.02
        self.aux_steps = 0

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def _calculate_losses(self, mb, num_invalids):
        with self.autocast():
            logits, labels = self.forward_responses(self.actor_critic, mb)
            text_kl = masked_kl(self.reference, mb, logits, mb.text_mask, self.forward_responses)
        current = -F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
        pg, old_kl, clip_fraction = policy_terms(current, mb.old_log_probs, mb.advantages, mb.response_mask,
                                                getattr(mb, "policy_weights", None))
        if hasattr(mb, "continuation_advantages"):
            continuation_loss, _, _ = policy_terms(current, mb.old_log_probs, mb.continuation_advantages,
                                                   mb.response_mask, mb.continuation_weights)
            pg = pg + continuation_loss
        tokens = mb.text_mask.sum()
        self.observed_kl.append(torch.stack((text_kl.detach() * tokens, tokens.float())))
        stats = dict(clip_fraction=clip_fraction, reference_kl=text_kl.detach())
        return None, pg, 0.0, old_kl, self.text_kl_beta * text_kl, 0.0, stats

    def train_groups(self, batch, real_steps):
        self.observed_kl = []
        stats = super().train_groups(batch, real_steps)
        total, count = torch.stack(self.observed_kl).sum(dim=0).tolist()
        observed = total / max(count, 1)
        beta = self.text_kl_beta
        if observed > 1.5 * self.target_kl:
            self.text_kl_beta = min(beta * 2, 10.0)
        elif observed < self.target_kl / 1.5:
            self.text_kl_beta = max(beta / 2, 0.01)
        return {**stats, "actor/text_kl": observed, "actor/text_kl_beta": beta}

    def auxiliary(self, teacher, step, steps, batch_size):
        if self.plan_anchor is None:
            self.plan_anchor = deepcopy(self.reference)
        self.plan_anchor.load_state_dict(self.actor_critic.state_dict())
        prompt = teacher.prompt.tolist()
        pad_id = teacher.tokenizer.pad_token_id
        batches, text_losses, plan_losses = [], [], []
        for index in range(steps):
            examples = teacher.sample(batch_size, f"crafter-phasic:{step}:{index}", include_rows=True)
            plans = [dict(prompt_ids=prompt, response_ids=response.tolist(), window=window.reshape(-1))
                     for response, window, _ in examples]
            mb = SimpleNamespace(**pack_responses(plans, pad_id, self.device, teacher.tokenizer))
            self.aux_optimizer.zero_grad(set_to_none=True)
            with self.autocast():
                logits, labels = response_logits(self.actor_critic, mb)
                ce = F.cross_entropy(logits[mb.text_mask].float(), labels[mb.text_mask])
                action_mask = mb.response_mask & ~mb.text_mask
                plan_kl = masked_kl(self.plan_anchor, mb, logits, action_mask)
            loss = ce + plan_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), 1.0, error_if_nonfinite=True)
            self.aux_optimizer.step()
            self.aux_steps += 1
            batches.append([int(row) for _, _, row in examples])
            text_losses.append(float(ce.detach()))
            plan_losses.append(float(plan_kl.detach()))
        return {"aux/bc_ce": mean(text_losses), "aux/bc_plan_kl": mean(plan_losses),
                "aux/bc_updates": steps, "aux/bc_updates_total": self.aux_steps}, batches

    def _get_checkpoint_dict(self):
        state = super()._get_checkpoint_dict()
        state["phasic"] = dict(optimizer=self.aux_optimizer.state_dict(), text_kl_beta=self.text_kl_beta,
                               aux_steps=self.aux_steps)
        return state
