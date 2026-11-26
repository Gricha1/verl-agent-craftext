"""Sample teacher responses for the Stage 2 actor's auxiliary BC loss."""

import json
import random
from array import array
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from tensordict import NonTensorData
from transformers import AutoTokenizer

from verl.utils import tensordict_utils as tu


class TeacherResponses:
    def __init__(self, model_path, train_dir, label_file, latent_file, plan_length, max_target):
        from sys import path

        path.insert(0, str(Path(__file__).resolve().parents[2] / "phase4_world_model"))
        from slm_plan_text import EOS, NAMES, prompt_parts

        self.eos = EOS
        self.action_names = NAMES
        self.plan_length = plan_length
        self.max_target = max_target
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        markers = [self.tokenizer.convert_tokens_to_ids(f"<|crafter_visual_{i}|>") for i in range(320)]
        if any(marker is None or marker == self.tokenizer.unk_token_id for marker in markers):
            raise ValueError("BC requires the materialized Crafter visual tokenizer")
        pre, post = prompt_parts("Unlock as many achievements as possible.", plan_length)
        self.prompt = torch.tensor(self.encode(pre) + markers + self.encode(post), dtype=torch.long)

        train_dir = Path(train_dir)
        manifest = json.loads((train_dir / "manifest.json").read_text())
        self.starts = np.asarray(manifest["starts"], dtype=np.int64)
        self.ends = self.starts + np.asarray(manifest["lengths"], dtype=np.int64)
        self.actions = np.load(train_dir / "actions.npy", mmap_mode="r")
        self.latents = torch.load(latent_file, map_location="cpu", mmap=True, weights_only=True)
        if self.latents.shape != (len(self.actions), 64, 16):
            raise ValueError("BC requires the Stage 1 latent cache aligned with the teacher's training frames")

        self.label_file = label_file
        self.offsets = array("Q")
        with open(label_file, "rb") as labels:
            offset = 0
            for line in labels:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)
        if not self.offsets:
            raise ValueError(f"No teacher labels in {label_file}")
        print(f"Crafter BC: indexed {len(self.offsets):,} teacher labels from {label_file}", flush=True)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def sample(self, count, seed, *, include_rows=False):
        generator = random.Random(seed)
        selected = {}
        with open(self.label_file, "rb") as labels:
            for _ in range(count * 30):
                if len(selected) == count:
                    break
                labels.seek(generator.choice(self.offsets))
                label = json.loads(labels.readline())
                row = int(label["row"])
                ep = int(np.searchsorted(self.starts, row, side="right")) - 1
                if row in selected or ep < 0 or not row < self.ends[ep] - 1:
                    continue
                actions = self.actions[row:min(row + self.plan_length, self.ends[ep] - 1)]
                plan = ", ".join(self.action_names[int(action)] for action in actions)
                response = self.encode(f"<reasoning>\n{label['reasoning']}\n</reasoning>\n<plan>{plan}</plan>") + [self.eos]
                if len(response) <= self.max_target:
                    selected[row] = (ep, torch.tensor(response, dtype=torch.long))
        if len(selected) != count:
            raise RuntimeError(f"Sampled {len(selected)} of {count} requested teacher responses")
        result = []
        for row, (ep, response) in selected.items():
            frames = np.maximum(np.arange(row - 3, row + 1), self.starts[ep])
            window = self.latents[frames].float().reshape(1, -1)
            result.append((response, window, row) if include_rows else (response, window))
        return result


@lru_cache(maxsize=1)
def teacher_responses(model_path, train_dir, label_file, latent_file, plan_length, max_target):
    return TeacherResponses(model_path, train_dir, label_file, latent_file, plan_length, max_target)


def append_teacher_responses(data, settings, seed):
    """Append supervised rows after GRPO advantages have already been computed."""
    weight, count, *source = settings
    teacher = teacher_responses(*source)
    examples = teacher.sample(count, seed)
    responses = [response for response, _ in examples]
    sequences = [torch.cat((teacher.prompt, response)) for response in responses]
    masks = [torch.ones_like(response, dtype=data["response_mask"].dtype) for response in responses]
    jagged = tu.nested_tensor_from_tensor_list
    demo_fields = {
        "prompts": jagged([teacher.prompt] * count),
        "responses": jagged(responses),
        "input_ids": jagged(sequences),
        "position_ids": jagged([torch.arange(len(sequence)) for sequence in sequences]),
        "response_mask": jagged(masks),
        "loss_mask": jagged([mask.to(data["loss_mask"].dtype) for mask in masks]),
        "advantages": jagged([torch.zeros_like(response, dtype=data["advantages"].dtype) for response in responses]),
        "old_log_probs": jagged([torch.zeros_like(response, dtype=data["old_log_probs"].dtype) for response in responses]),
        "multi_modal_inputs": [{"pixel_values": window} for _, window in examples],
    }
    policy = data.select(*demo_fields)
    policy["crafter_teacher_demo"] = torch.zeros(len(policy), dtype=torch.bool)
    demo_fields["crafter_teacher_demo"] = torch.ones(count, dtype=torch.bool)
    mini_batch = tu.concat_tensordict([policy, tu.get_tensordict(demo_fields)])
    for key, value in data.items():
        if isinstance(value, NonTensorData):
            mini_batch[key] = value
    tu.assign_non_tensor(
        mini_batch,
        crafter_bc_weight=weight,
        crafter_bc_tokens=sum(response.numel() for response in responses),
    )
    return mini_batch
