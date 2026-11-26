"""Crafter actor regularization and the separate supervised phase in veRL."""

import copy
import math
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForCausalLM

from craftext_integration.teacher_bc import teacher_responses
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_sum
from verl.workers.utils.padding import no_padding_2_padding


def text_roles(tokenizer, ids):
    """Mark reasoning, tags, and the stop token. The contents of <plan> are action tokens."""
    def decode(prefix):
        return tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    answer = decode(ids)
    start = answer.find("<plan>")
    finish = answer.find("</plan>", start + len("<plan>")) if start >= 0 else -1
    mask = torch.ones(len(ids), dtype=torch.bool)
    if start < 0:
        return mask

    def token_boundary(char_index, include_overlap):
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            length = len(decode(ids[:mid]))
            if length < char_index or (include_overlap and length == char_index):
                lo = mid + 1
            else:
                hi = mid
        return lo

    first = max(0, token_boundary(start + len("<plan>"), True) - 1)
    last = token_boundary(finish, False) if finish >= 0 else len(ids)
    mask[first:last] = False
    return mask


def topk_forward_kl(reference_logits, logits, k=20):
    reference = reference_logits.float().log_softmax(-1)
    policy = logits.float().log_softmax(-1)
    ref_top, ids = reference.topk(k, dim=-1)
    pol_top = policy.gather(-1, ids)
    ref_mass = ref_top.exp()
    ref_rest = (1 - ref_mass.sum(-1)).clamp_min(1e-7)
    pol_rest = (1 - pol_top.exp().sum(-1)).clamp_min(1e-7)
    return (ref_mass * (ref_top - pol_top)).sum(-1) + ref_rest * (ref_rest.log() - pol_rest.log())


def role_mask(data):
    roles, responses = data["crafter_text_roles"], data["response_mask"]
    roles = roles.to_padded_tensor(False) if roles.is_nested else roles
    responses = responses.to_padded_tensor(0) if responses.is_nested else responses
    return roles, responses.bool()


class PhasicActor:
    def __init__(self, worker, model_path):
        self.worker = worker
        self.engine = worker.engine
        if self.engine.get_data_parallel_size() != 1:
            raise ValueError("Crafter phasic training currently uses one actor GPU")
        # The fixed supervised anchor is independent of the trainable veRL actor and the rollout replicas.
        self.anchor = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, dtype=torch.bfloat16)
        self.anchor = self.anchor.to(torch.cuda.current_device()).eval().requires_grad_(False)
        self.plan_anchor = None
        self.aux_optimizer = torch.optim.Adam(self.engine.module.parameters(), lr=1e-5)
        self.beta = 0.1
        self.target = 0.02

    def kl(self, logits, inputs, data):
        auxiliary = tu.get_non_tensor_data(data, key="crafter_auxiliary", default=False)
        roles, responses = role_mask(data)
        mask = (~roles if auxiliary else roles) & responses
        rows, tokens = mask.nonzero(as_tuple=True)
        if rows.numel() == 0:
            return logits[rows, tokens].sum()
        prompts = data["prompts"]
        prefix_lengths = prompts.offsets().diff()[rows] if prompts.is_nested else prompts.shape[1]
        positions = prefix_lengths + tokens - 1
        anchor = self.plan_anchor if auxiliary else self.anchor
        # Multimodal inputs come from non-tensor batch metadata and can still be on the CPU.
        anchor_inputs = {key: value.to(logits.device) if torch.is_tensor(value) else value
                         for key, value in inputs.items()}
        with torch.no_grad():
            reference = anchor(**anchor_inputs, use_cache=False).logits[rows, positions]
        return topk_forward_kl(reference, logits[rows, positions]).sum()

    def adapt(self, observation):
        if observation > 1.5 * self.target:
            self.beta = min(self.beta * 2, 10.0)
        elif observation < self.target / 1.5:
            self.beta = max(self.beta / 2, 0.01)

    @staticmethod
    def auxiliary_loss(model_output, data, dp_group=None):
        log_probs = no_padding_2_padding(model_output["log_probs"], data)
        roles, responses = role_mask(data)
        mask = roles & responses
        ce = -masked_sum(log_probs, mask) / data["crafter_phase_text_tokens"]
        plan_kl = model_output["crafter_phase_kl_sum"] / max(data["crafter_phase_action_tokens"], 1)
        metrics = {
            "bc_ce": Metric(value=ce, aggregation=AggregationType.SUM),
            "bc_plan_kl": Metric(value=plan_kl, aggregation=AggregationType.SUM),
        }
        return ce + plan_kl, metrics

    def auxiliary(self, source, step, steps, batch_size):
        teacher = teacher_responses(*source)
        if self.plan_anchor is None:
            self.plan_anchor = copy.deepcopy(self.anchor)
        self.plan_anchor.load_state_dict(self.engine.module.state_dict())
        original_optimizer, original_loss = self.engine.optimizer, self.worker.loss_fn
        self.engine.optimizer = self.aux_optimizer
        self.worker.set_loss_fn(self.auxiliary_loss)
        batches, results = [], []
        try:
            with self.engine.train_mode(disable_auto_offload=True):
                for index in range(steps):
                    examples = teacher.sample(batch_size, f"crafter-phasic:{step}:{index}", include_rows=True)
                    batch, rows = self.teacher_batch(teacher, examples)
                    result = self.worker.train_batch(batch)
                    metrics = tu.get(result, "metrics")
                    results.append({
                        "bc_ce": Metric.aggregate_dp(metrics["bc_ce"]),
                        "bc_plan_kl": Metric.aggregate_dp(metrics["bc_plan_kl"]),
                        "grad_norm": metrics["grad_norm"],
                    })
                    batches.append(rows)
        finally:
            self.engine.optimizer = original_optimizer
            self.worker.set_loss_fn(original_loss)
        metrics = {f"aux/{key}": mean(r[key] for r in results) for key in ("bc_ce", "bc_plan_kl", "grad_norm")}
        if not all(map(math.isfinite, metrics.values())):
            raise FloatingPointError("Nonfinite Crafter auxiliary actor metrics")
        return dict(metrics=metrics, rows=batches)

    @staticmethod
    def teacher_batch(teacher, examples):
        responses, windows, rows = zip(*examples, strict=True)
        sequences = [torch.cat((teacher.prompt, response)) for response in responses]
        roles = [text_roles(teacher.tokenizer, response.tolist()) for response in responses]
        masks = [torch.ones_like(response, dtype=torch.bool) for response in responses]
        jagged = tu.nested_tensor_from_tensor_list
        num_text = sum(int(role.sum()) for role in roles)
        return tu.get_tensordict(
            tensor_dict={
                "prompts": jagged([teacher.prompt] * len(rows)),
                "responses": jagged(list(responses)),
                "input_ids": jagged(sequences),
                "position_ids": jagged([torch.arange(len(seq)) for seq in sequences]),
                "response_mask": jagged(masks),
                "loss_mask": jagged(masks),
                "crafter_text_roles": jagged(roles),
                "multi_modal_inputs": [{"pixel_values": window} for window in windows],
            },
            non_tensor_dict={
                "temperature": 1.0,
                "disable_auto_offload": True,
                "global_token_num": [len(seq) for seq in sequences],
                "crafter_auxiliary": True,
                "crafter_phase_text_tokens": num_text,
                "crafter_phase_action_tokens": sum(len(r) for r in responses) - num_text,
            },
        ), list(rows)

    def save(self, folder):
        path = Path(folder) / "crafter_phasic.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"optimizer": self.aux_optimizer.state_dict(), "text_kl_beta": self.beta}, temporary)
        temporary.replace(path)

    def load(self, folder):
        state = torch.load(Path(folder) / "crafter_phasic.pt", map_location="cpu", weights_only=True)
        self.aux_optimizer.load_state_dict(state["optimizer"])
        self.beta = state["text_kl_beta"]
