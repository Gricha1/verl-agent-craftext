#!/usr/bin/env python3
"""SLM over frozen Dreamer 4 latents, behaviour cloning of reasoning + action as text in the format of Alexey Skrynnik's
ZeroHero Crafter student (8.78 after SFT, 13.41 after PPO; branch crafter-memory-student-20261106, train_fast.py), plus the
reconstruction of x_t and the value of the task.

ZeroHero student (zerohero/rl/crafter_screen_policy.py memory_prompt_ids, crafter_qwen_student_data.rel_memory_target):
  prompt  "System:\n" + SYSTEM + "\nUser:\n" + <vision_start> 64 image tokens <vision_end> + "\n" + context + "\nAssistant:\n"
  target  "<reasoning>\n{reasoning}\n</reasoning>\n<action>{Action Name}</action>\n<memory>{memory}</memory>" + EOS
  loss    token cross-entropy on the target only (labels -100 on the prompt); AdamW lr 6e-4, betas (0.9, 0.95), weight decay
          0.1, warmup 500, cosine to 5% of the peak, batch 128, gradient clip 1.

Here, the same layout with our data:
  prompt  "System:\n" + SYSTEM + "\nUser:\n" + [adapter(z_{t-3..t}) 256 tokens ; 64 readout tokens] + "\nTask: " + g + "\nAssistant:\n"
  target  "<reasoning>\n{Gemma reasoning}\n</reasoning>\n<action>{Action Name}</action>" + EOS
          (no <memory>: the wood2200 PPO teacher has none; action names as in ZeroHero: Move West, Do, ...)
  heads   reconstruction from the readout tokens -> frozen Dreamer 4 decoder (MSE + 0.2 LPIPS, train_slm_recon_d4.py);
          value V(g, Z) on the last prompt position ("Assistant:\n"), MSE to G_t = gamma^(T-1-t) on success (add_value_targets).
  loss    L = sum_i L_i / sg(EMA_i) over reconstruction, text CE, value (each term divided by its running mean).
Frames without a reasoning label (episodes the teacher failed, not labelled) train reconstruction and value only.

--plan K: a plan of actions instead of one action (user, 2026-11-18): target
  "<reasoning>\n{reasoning}\n</reasoning>\n<plan>{a_t}, {a_t+1}, ..., {a_t+K-1}</plan>" + EOS, the teacher's next K actions of
  the episode (fewer at its end); the system text asks for the next K actions. Evaluation: share of greedy plans whose k-th
  action is the teacher's k-th next action, for every k, and the mean length of the matching prefix.
--accum M: the batch is split into M micro-batches whose gradients are summed (same update, less memory).
--dreamer-h DIR: h_train.pt / h_val.pt of cache_dreamer_h.py, the agent-token outputs h_t (n_agent x d) of a Dreamer 4 phase-2
  model (task as text, reward / value / instruction heads) on the real window ending at frame t. They enter the prompt as
  n_agent more tokens after the latents, e_h = MLP(h) + slot: the SLM reads the world model's own task-aware state.

--frame-labels DIR (Qwen-teacher Crafter data of Alexey, 2026-11-19): the episodes come from the --train / --val dirs of
build_qwen_crafter64.py (actions.npy, rewards.npy, terminal_in.npy, manifest.json) and the reasoning from DIR/{train,val}.jsonl
of build_qwen_slm_labels.py (the teacher Qwen's own <reasoning>, its memory dropped). There is one task (--task-text) and no
instruction success, so the value is the return of the native Crafter reward, G_t = sum_k gamma^k r_{t+k}, trained where the
episode ended in a death or at least --value-horizon steps remain before the collection cut it. Targets longer than
--max-target tokens are left unlabelled (reconstruction and value only).
--value-loss hl-gauss fits the same returns with cross-entropy over HL-Gauss bins during joint Stage 1 training.
--value-gae-lambda enables a finite-window GAE return for joint Crafter BC training. Bootstrap values come from the
current SLM before the optimizer update, without gradients. Validation value MSE retains the original return target.

Reasoning labels: rows of the phase-2 reasoning data dir of wood2200 (Gemma-4, label_reasoning.py --context;
reason_wood2200_h200_20261106/data/{train,valid}.jsonl), cot_target "<reasoning>R</reasoning>\nACTION: X".

  python train_slm_reason_act_d4.py --tok <tok> --init-checkpoint <initial_random> --text-tokenizer <dir with tokenizer.json> \
     --raw-data <wood2200 raw> --reasoning <dir with train.jsonl valid.jsonl> --train <wood2200_v3> --val <wood2200_d4/val> \
     --latent-cache <dir> --readout 64 --out <dir> [--from-run <train_slm_recon_d4 run dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_slm_recon_d4 import OBJECTS, SLMRecon, decode, encode_split, load_split, windows

from slm_plan_text import EOS, NAMES, SYSTEM, SYSTEM_PLAN, parse_action, parse_plan  # noqa: E402,F401  (one source)


class SLMReasonAct(SLMRecon):
    def __init__(self, lm, readout, n_h=0, d_h=0, **kw):
        super().__init__(lm, readout, **kw)
        d = lm.config.hidden_size
        self.embed = lm.get_input_embeddings()
        self.lm_head = lm.lm_head
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.n_h = n_h
        if n_h:   # Dreamer 4 agent-token outputs h_t as extra prompt tokens (--dreamer-h)
            self.h_adapter = nn.Sequential(nn.Linear(d_h, d), nn.GELU(), nn.Linear(d, d))
            self.h_slot = nn.Parameter(torch.randn(n_h, d) * .02)

    def prefix(self, Z, pre, post, post_mask, Hd=None):
        """Embeddings of the prompt: pre text, latents (+ Dreamer h tokens) + readouts, post text (task, padded)
        -> (embeds, mask, readout slice)."""
        B = Z.shape[0]
        e = self.visual_tokens(Z)
        parts = [self.embed(pre).expand(B, -1, -1), e.reshape(B, -1, e.shape[-1])]
        if self.n_h:
            parts.append(self.h_adapter(Hd.float()) + self.h_slot)
        parts += [self.readout.expand(B, -1, -1), self.embed(post)]
        lengths = [p.shape[1] for p in parts]
        mask = torch.cat([torch.ones(B, sum(lengths[:-1]), dtype=torch.long, device=Z.device), post_mask], 1)
        start = sum(lengths[:-2])
        return torch.cat([p.float() for p in parts], 1), mask, slice(start, start + self.R)

    def visual_tokens(self, Z):
        return self.adapter(Z) + self.slot + self.index

    def recon(self, h, sl):
        zhat = torch.tanh(self.head(h[:, sl]))
        B = h.shape[0]
        if self.R == 1:
            return zhat.view(B, self.w, self.n_lat, self.d_lat)
        return zhat.view(B, self.n_lat, self.w, self.d_lat).transpose(1, 2)

    def forward(self, Z, pre, post, post_mask, target, target_mask, Hd=None, return_value_logits=False,
                return_action_values=False):
        emb, mask, sl = self.prefix(Z, pre, post, post_mask, Hd)
        P = emb.shape[1]
        x = torch.cat([emb, self.embed(target).float()], 1)
        mask = torch.cat([mask, target_mask], 1)
        h = self.backbone(inputs_embeds=x, attention_mask=mask).last_hidden_state
        value_state = h[:, P - 1]  # last prompt position, "Assistant:\n"
        value = (self.value_head.logits(value_state) if return_value_logits
                 else self.value_head(value_state).squeeze(-1).float())
        logits = self.lm_head(h[:, P - 1:-1]).float()             # predicts target[0..L-1]
        if return_action_values:
            return self.recon(h, sl), logits, value, self.action_value_head(value_state).float()
        return self.recon(h, sl), logits, value

    @torch.no_grad()
    def generate(self, Z, pre, post, post_mask, max_tokens=64, Hd=None):
        emb, mask, _ = self.prefix(Z, pre, post, post_mask, Hd)
        out = self.backbone(inputs_embeds=emb, attention_mask=mask, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        B = Z.shape[0]
        done = torch.zeros(B, dtype=torch.bool, device=Z.device)
        written = []
        for _ in range(max_tokens):
            tok = self.lm_head(h).argmax(-1)
            tok = torch.where(done, torch.zeros_like(tok), tok)
            written.append(tok)
            done |= tok == EOS
            if bool(done.all()):
                break
            mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], 1)
            out = self.backbone(inputs_embeds=self.embed(tok[:, None]).float(), attention_mask=mask, past_key_values=past,
                                use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
        return torch.stack(written, 1)


class SLMCrafterRGB(SLMReasonAct):
    """Trainable visual encoder for four real 63×63 RGB observations."""

    def __init__(self, lm, readout):
        super().__init__(lm, readout)
        width = lm.config.hidden_size
        self.adapter = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=7),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Conv2d(64, width, kernel_size=1),
        )
        del self.head

    def visual_tokens(self, frames):
        batch, time, height, width, channels = frames.shape
        images = frames.reshape(batch * time, height, width, channels).permute(0, 3, 1, 2)
        features = self.adapter(images.to(dtype=torch.float32) / 255)
        return features.flatten(2).transpose(1, 2).reshape(batch, time, self.n_lat, -1) + self.slot + self.index

    def recon(self, h, sl):
        return None

    def add_action_value_head(self):
        width = self.embed.embedding_dim
        self.action_value_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, len(NAMES)))
        self.action_value_head.to(self.embed.weight.device)


def conservative_q_loss(action_values, action, target, valid):
    action = torch.where(valid.bool(), action, 0)
    logged_q = action_values.gather(1, action[:, None]).squeeze(1)
    weight = valid.sum().clamp_min(1)
    regression = ((logged_q - target).square() * valid).sum() / weight
    penalty = ((action_values.logsumexp(dim=1) - logged_q) * valid).sum() / weight
    return regression, penalty


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tok", default="")
    p.add_argument("--rgb-policy", action="store_true", help="Train directly on four RGB frames with a trainable CNN")
    p.add_argument("--init-checkpoint", required=True, help="initial_random of the SLM (architecture and random weights)")
    p.add_argument("--text-tokenizer", required=True, help="dir with the tokenizer of the reasoning data (wood2200 SLM)")
    p.add_argument("--raw-data", default="")
    p.add_argument("--reasoning", default="")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--from-run", default="")
    p.add_argument("--resume-checkpoint", type=Path, help="resume a checkpoint from this Stage 1 trainer")
    p.add_argument("--repo", default="/w/repo")
    p.add_argument("--readout", type=int, default=64)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--final-lr-fraction", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--val-samples", type=int, default=2048)
    p.add_argument("--generate-samples", type=int, default=512)
    p.add_argument("--lpips-weight", type=float, default=0.2)
    p.add_argument("--value-gamma", type=float, default=0.99)
    p.add_argument("--value-loss", choices=("mse", "hl-gauss"), default="mse")
    p.add_argument("--value-gae-lambda", type=float, default=None)
    p.add_argument("--value-gae-horizon", type=int, default=32)
    p.add_argument("--value-gae-chunk", type=int, default=128, help="bootstrap states per inference batch")
    p.add_argument("--cql-alpha", type=float, default=0.0, help="conservative penalty in the RGB scalar GAE auxiliary Q loss")
    p.add_argument("--seed", type=int, default=7950)
    p.add_argument("--latent-cache", default="")
    p.add_argument("--mmap-frames", action="store_true", help="read reconstruction targets from the mapped dataset")
    p.add_argument("--plan", type=int, default=0, help="K > 0: target <plan> with the teacher's next K actions instead of <action>")
    p.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (batch / accum examples each)")
    p.add_argument("--frame-labels", default="", help="dir with {train,val}.jsonl of build_qwen_slm_labels.py (Qwen Crafter data)")
    p.add_argument("--task-text", default="Unlock as many achievements as possible.")
    p.add_argument("--value-horizon", type=int, default=300)
    p.add_argument("--max-target", type=int, default=384)
    p.add_argument("--gen-tokens", type=int, default=0, help="greedy generation length at eval (0: 80 + 6 * plan)")
    p.add_argument("--critic-from", default="", help="critic mode (hl_critic.py, user 2026-11-21): a copy of this SLM checkpoint "
                   "with an HL-Gauss value head, trained on the value targets only (cross-entropy), as the ZeroHero critic")
    p.add_argument("--dreamer-h", default="", help="dir with h_train.pt / h_val.pt (cache_dreamer_h.py): Dreamer 4 h_t tokens")
    a = p.parse_args()
    if a.rgb_policy:
        if not a.frame_labels or not a.plan or any((a.tok, a.latent_cache, a.dreamer_h, a.critic_from, a.from_run)):
            p.error("--rgb-policy requires Crafter frame labels and plans and uses its own trainable visual encoder")
    elif not a.tok:
        p.error("--tok is required for the Dreamer policy")
    joint_hl = a.value_loss == "hl-gauss"
    if a.value_gae_chunk < 1:
        p.error("--value-gae-chunk must be positive")
    if not np.isfinite(a.cql_alpha) or a.cql_alpha < 0 or (a.cql_alpha and (
            not a.rgb_policy or joint_hl or a.value_gae_lambda is None)):
        p.error("--cql-alpha must be nonnegative and requires RGB scalar GAE when enabled")
    cql = a.cql_alpha > 0
    if a.resume_checkpoint and a.from_run:
        p.error("--resume-checkpoint restores the existing training state")
    if a.value_gae_lambda is not None:
        if not 0 <= a.value_gae_lambda <= 1 or not 1 <= a.value_gae_horizon <= a.value_horizon:
            p.error("GAE requires lambda in [0, 1] and a horizon within the valid reward window")
        if not a.frame_labels or a.from_run or a.critic_from:
            p.error("GAE requires joint training from scratch with Crafter --frame-labels")
    sys.path.insert(0, f"{a.repo}/vlm_pipeline/phase4_world_model")
    from train_slm_world_model import ACTIONS, add_value_targets, load_episodes
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    saved_args = {**vars(a), "resume_checkpoint": str(a.resume_checkpoint) if a.resume_checkpoint else ""}
    (out / "args.json").write_text(json.dumps(saved_args, indent=1))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda")
    if not a.rgb_policy:
        from imagine_eval import classify_tiles, tile_prototypes
        from dreamer4.models.tokenizer import FrozenTokenizer
        from dreamer4.train.perceptual import LpipsPerceptual

        tok = FrozenTokenizer(a.tok, history=4, device=device)
        lpips = None if a.critic_from else LpipsPerceptual(net="alex", up=128).to(device)
        protos, index, names = tile_prototypes()
        protos, index, names = torch.from_numpy(protos).to(device), torch.from_numpy(index).to(device), list(names)
    text = PreTrainedTokenizerFast(tokenizer_file=str(Path(a.text_tokenizer) / "tokenizer.json"))
    enc = lambda s: text.encode(s, add_special_tokens=False)
    unk = text.convert_tokens_to_ids(text.unk_token) if text.unk_token else None

    if a.frame_labels:
        episodes, tasks = None, [a.task_text]
    else:
        episodes = load_episodes(Path(a.raw_data), None, None)
        add_value_targets(episodes, a.value_gamma)
        tasks = sorted({ep[0]["instruction"] for ep in episodes.values()})
    reasoning, mismatch = {}, 0
    for split in (() if a.frame_labels else ("train", "valid")):
        for line in open(Path(a.reasoning) / f"{split}.jsonl"):
            r = json.loads(line)
            m = re.match(r"<reasoning>(.*)</reasoning>\nACTION: (\S+)$", r["cot_target"], re.S)
            key = (int(r["source_episode_id"]), int(r["step"]))
            if m is None or m.group(2) != r["action"]:
                mismatch += 1; continue
            reasoning[key] = (m.group(1).strip(), ACTIONS.index(r["action"]))
    print("reasoning labels", len(reasoning), "unparsed", mismatch, flush=True)

    system = SYSTEM_PLAN.format(a.plan) if a.plan else SYSTEM
    pre = torch.tensor([enc("System:\n" + system + "\nUser:\n")], device=device)
    posts = [enc(f"\nTask: {t}\nAssistant:\n") for t in tasks]
    Lp = max(map(len, posts))
    post_ids = torch.zeros(len(tasks), Lp, dtype=torch.long, device=device)
    post_mask = torch.zeros(len(tasks), Lp, dtype=torch.long, device=device)
    for i, ids in enumerate(posts):   # right-aligned so that "Assistant:\n" is always the last prompt position
        post_ids[i, Lp - len(ids):] = torch.tensor(ids); post_mask[i, Lp - len(ids):] = 1

    def split_data(root, tag):
        man_path = Path(root) / ("manifest.json" if (Path(root) / "manifest.json").exists() else "wood_manifest.json")
        man = json.loads(man_path.read_text())
        task, value, vmask, targets, has, teacher = [], [], [], [], [], []
        for key, n in zip(man["episode_ids"], man["lengths"]):
            ep = episodes[int(key)]
            assert len(ep) == n
            for t, it in enumerate(ep):
                task.append(tasks.index(ep[0]["instruction"])); value.append(it["value"]); vmask.append(it["value_mask"])
                teacher.append(it["action"])
                lab = reasoning.get((int(key), t))
                if lab is not None and lab[1] == it["action"]:
                    if a.plan:   # the teacher's next K actions of this episode (fewer near its end)
                        plan = ", ".join(NAMES[x["action"]] for x in ep[t:t + a.plan])
                        ids = enc(f"<reasoning>\n{lab[0]}\n</reasoning>\n<plan>{plan}</plan>") + [EOS]
                    else:
                        ids = enc(f"<reasoning>\n{lab[0]}\n</reasoning>\n<action>{NAMES[it['action']]}</action>") + [EOS]
                    targets.append(ids); has.append(1)
                else:
                    targets.append([EOS]); has.append(0)
        return pack(tag, task, value, vmask, targets, has, teacher)

    def pack(tag, task, value, vmask, targets, has, teacher):
        T = max(map(len, targets))
        tgt = np.zeros((len(targets), T), np.int16)   # token ids < 32768; int16 / bool keep 3M frames x 384 tokens small
        tmask = np.zeros((len(targets), T), bool)
        for i, ids in enumerate(targets):
            tgt[i, :len(ids)] = ids; tmask[i, :len(ids)] = True
        tgt, tmask = torch.from_numpy(tgt), torch.from_numpy(tmask)
        if unk is not None:
            print(tag, "unknown tokens in targets", int((tgt == unk).sum()), flush=True)
        lens = tmask.sum(1)[torch.tensor(has, dtype=torch.bool)].float()
        print(tag, "frames", len(task), "with reasoning", sum(has), "target tokens mean/max", round(float(lens.mean()), 1),
              int(lens.max()), flush=True)
        return [x.to(device) for x in (torch.as_tensor(task), torch.as_tensor(value, dtype=torch.float32),
                                       torch.as_tensor(vmask, dtype=torch.float32), tgt, tmask,
                                       torch.as_tensor(has, dtype=torch.float32), torch.as_tensor(teacher, dtype=torch.long))]

    def frame_split_data(root, tag):   # --frame-labels: Qwen-teacher Crafter episodes, native-reward return as the value
        root = Path(root)
        man = json.loads((root / "manifest.json").read_text())
        acts = np.load(root / "actions.npy").astype(np.int64); rew = np.load(root / "rewards.npy").astype(np.float64)
        died = np.load(root / "terminal_in.npy")
        N = len(acts)
        value, vmask = np.zeros(N, np.float32), np.zeros(N, np.float32)
        lab = {}
        if not a.critic_from:
            with open(Path(a.frame_labels) / f"{root.name}.jsonl") as labels:
                for line in labels:
                    r = json.loads(line); lab[r["row"]] = r["reasoning"]
        rows, texts = [], []
        if a.rgb_policy:
            # Keep only one tokenizer batch as Python objects for the 3M-frame corpus.
            packed_targets = np.zeros((N, a.max_target), dtype=np.int16)
            packed_targets[:, 0] = EOS
            lengths = np.ones(N, dtype=np.int16)
            long_count = 0

            def flush_targets():
                nonlocal long_count
                if not rows:
                    return
                for r, tokens in zip(rows, text(texts, add_special_tokens=False)["input_ids"], strict=True):
                    n_tokens = len(tokens) + 1
                    if n_tokens > a.max_target:
                        long_count += 1
                        continue
                    packed_targets[r, :n_tokens] = [*tokens, EOS]
                    lengths[r] = n_tokens
                rows.clear()
                texts.clear()

        for s, n in zip(man["starts"], man["lengths"]):
            G, ended = 0.0, bool(died[s + n - 1])
            for t in range(n - 2, -1, -1):   # rewards[s + t] is the reward of the action in frame t; the last frame has none
                G = rew[s + t] + a.value_gamma * G
                value[s + t] = G; vmask[s + t] = float(ended or n - 1 - t >= a.value_horizon)
            if a.critic_from:
                continue
            for t in range(n - 1):
                if s + t in lab:
                    nxt = acts[s + t:min(s + t + max(a.plan, 1), s + n - 1)]
                    act = (f"<plan>{', '.join(NAMES[x] for x in nxt)}</plan>" if a.plan else f"<action>{NAMES[nxt[0]]}</action>")
                    rows.append(s + t); texts.append(f"<reasoning>\n{lab[s + t]}\n</reasoning>\n{act}")
                    if a.rgb_policy and len(rows) == 4096:
                        flush_targets()
        if a.critic_from:
            return (torch.zeros(N, dtype=torch.long, device=device), torch.from_numpy(value).to(device),
                    torch.from_numpy(vmask).to(device), None, None, None, None)
        if a.rgb_policy:
            flush_targets()
            has_text = lengths > 1
            width = int(lengths.max())
            valid_tokens = np.arange(width, dtype=np.int16) < lengths[:, None]
            print(tag, "frames", N, "with reasoning", int(has_text.sum()), "longer than",
                  a.max_target, "tokens", long_count, "value targets", int(vmask.sum()), flush=True)
            arrays = (np.zeros(N, np.int64), value, vmask, packed_targets[:, :width], valid_tokens,
                      has_text.astype(np.float32), acts)
            return tuple(torch.from_numpy(array).to(device) for array in arrays)
        ids = text(texts, add_special_tokens=False)["input_ids"]
        targets, has = [[EOS] for _ in range(N)], np.zeros(N, np.float32)
        long_ = 0
        for r, x in zip(rows, ids):
            if len(x) + 1 > a.max_target:
                long_ += 1; continue
            targets[r] = x + [EOS]; has[r] = 1
        print(tag, "labels", len(rows), "longer than", a.max_target, "tokens", long_, "value targets", int(vmask.sum()),
              "mean", round(float((value * vmask).sum() / max(vmask.sum(), 1)), 3), flush=True)
        return pack(tag, np.zeros(N, np.int64), value, vmask, targets, has, acts)

    data = {}
    for tag, root in (("train", a.train), ("val", a.val)):
        frames, starts, lengths = load_split(root)
        if a.rgb_policy:
            z, x, first = frames, None, np.repeat(np.asarray(starts, dtype=np.int64), lengths)
        else:
            cache = Path(a.latent_cache) / f"z_{tag}.pt" if a.latent_cache else None
            z, x, first = encode_split(tok, frames, starts, lengths, device, cache, mapped_frames=a.mmap_frames)
        data[tag] = (z, x, first, *(frame_split_data if a.frame_labels else split_data)(root, tag))
        if tag == "val":   # end (exclusive) of each frame's episode, for the teacher's next actions
            vend = torch.cat([torch.full((n,), s + n, dtype=torch.long) for s, n in
                              zip(np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths)]).to(device)
    zt, xt, ft, gt, vt, mt, Tt, TMt, Ht, At = data["train"]
    zv, xv, fv, gv, vv, mv, Tv, TMv, Hv, Av = data["val"]
    if a.dreamer_h:   # [N, n_agent, d] per frame, same order as the latents
        hT = torch.load(Path(a.dreamer_h) / "h_train.pt").to(device); hV = torch.load(Path(a.dreamer_h) / "h_val.pt").to(device)
        assert len(hT) == len(zt) and len(hV) == len(zv), (hT.shape, zt.shape, hV.shape, zv.shape)
        n_h, d_h = hT.shape[1:]
        print("Dreamer h tokens", tuple(hT.shape), flush=True)
    else:
        hT = hV = None; n_h = d_h = 0
    HD = lambda h, idx: None if h is None else h[idx]
    gen = torch.Generator().manual_seed(a.seed)
    val_idx = torch.randperm(len(zv), generator=gen)[:a.val_samples].to(device)
    vmean = float((vt * mt).sum() / mt.sum())

    if a.rgb_policy:
        from transformers import AutoConfig

        lm_config = AutoConfig.from_pretrained(a.init_checkpoint)
        lm_config.vocab_size = len(text)
        lm = AutoModelForCausalLM.from_config(lm_config)
    else:
        lm = AutoModelForCausalLM.from_pretrained(a.init_checkpoint, dtype=torch.float32)
    lm.resize_token_embeddings(len(text))
    nn.init.normal_(lm.get_input_embeddings().weight, std=lm.config.initializer_range)   # new vocabulary, random rows
    lm.tie_weights()
    if a.rgb_policy:
        model = SLMCrafterRGB(lm, a.readout).to(device)
    else:
        model = SLMReasonAct(lm, a.readout, n_h=n_h, d_h=d_h).to(device)
    if a.from_run:
        state = torch.load(Path(a.from_run) / "latest.pt", map_location="cpu", weights_only=False)
        sd = {k: v for k, v in state["model"].items() if "embed_tokens" not in k}   # its embeddings were never used
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("fine-tune from", a.from_run, "step", state["step"], "not loaded:", sorted({k.split(".")[0] for k in missing}),
              "unexpected:", unexpected, flush=True)
    if a.critic_from:   # the ZeroHero critic: a deep copy of the SFT student's trunk, own head, no weight shared with the actor
        from hl_critic import attach
        src = torch.load(a.critic_from, map_location="cpu", weights_only=False)
        model.load_state_dict(src["model"])
        attach(model)
        print("critic mode: trunk of", a.critic_from, "step", src.get("step"), "HL-Gauss head", model.value_head.cfg, flush=True)
    elif joint_hl:
        from hl_critic import attach
        # Keep initialization of the shared parameters and the batch sampling RNG identical to the MSE run.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            attach(model)
        print("joint Stage 1: HL-Gauss Value", model.value_head.cfg, flush=True)
    if cql:
        # Preserve the shared initialization and first sampled batch for the GAE comparison.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model.add_action_value_head()
        print(f"RGB conservative Q auxiliary alpha={a.cql_alpha} actions={len(NAMES)}", flush=True)
    n_par = sum(v.numel() for v in model.parameters())
    print(f"parameters {n_par/1e6:.2f}M, vocabulary {len(text)}, prompt {pre.shape[1]}+{256 + n_h + a.readout}+{Lp} tokens", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = min(a.warmup, max(1, a.steps // 20))
    lr_at = lambda s: a.lr * ((s + 1) / warm if s < warm else
                              a.final_lr_fraction + (1 - a.final_lr_fraction) * .5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))

    def to_img(x):
        return x.permute(0, 3, 1, 2).float() / 255

    def visual_windows(observations, first, idx):
        if not a.rgb_policy:
            return windows(observations, first, idx)
        rows = idx.cpu().numpy()
        back = np.maximum(rows[:, None] - np.arange(3, -1, -1), first[rows, None])
        return torch.from_numpy(np.ascontiguousarray(observations[back, :63, :63])).to(device)

    def batch_inputs(idx, T, TM, g):
        w = int(TM[idx].sum(1).max())
        return post_ids[g[idx]], post_mask[g[idx]], T[idx, :w].long(), TM[idx, :w].long()

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        s = dict(mse=0.0, lpips=0.0, nll=0.0, tok=0.0, tok_acc=0.0); n = 0
        vse = vn = vconst = value_ce = q_mse = q_gap = 0.0
        hit = {o: 0 for o in OBJECTS}; real_n = {o: 0 for o in OBJECTS}
        for st in range(0, len(val_idx), 128):
            idx = val_idx[st:st + 128]
            Z = visual_windows(zv, fv, idx)
            po, pm, tg, tm = batch_inputs(idx, Tv, TMv, gv)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(Z, pre, po, pm, tg, tm, Hd=HD(hV, idx), return_value_logits=joint_hl,
                               return_action_values=cql)
            zhat, logits, value = output[:3]
            b = len(idx); n += b
            if not a.rgb_policy:
                x = to_img(xv[idx.cpu()].to(device))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xh = decode(tok, zhat.float()).float()
                s["mse"] += F.mse_loss(xh, x).item() * b; s["lpips"] += lpips(xh, x).item() * b
            lm_mask = tm.bool() & Hv[idx].bool()[:, None]
            ce = F.cross_entropy(logits.transpose(1, 2), tg, reduction="none")
            s["nll"] += float((ce * lm_mask).sum()); s["tok"] += float(lm_mask.sum())
            s["tok_acc"] += float(((logits.argmax(-1) == tg) & lm_mask).sum())
            m = mv[idx]
            if cql:
                q_error, gap = conservative_q_loss(output[3], Av[idx], vv[idx], m)
                q_mse += float(q_error) * float(m.sum())
                q_gap += float(gap) * float(m.sum())
            if joint_hl:
                value_ce += float(model.value_head.loss(value, vv[idx], m)) * float(m.sum())
                value = model.value_head.mean(value)
            vse += float(((value - vv[idx]) ** 2 * m).sum()); vconst += float(((vmean - vv[idx]) ** 2 * m).sum()); vn += float(m.sum())
            if not a.rgb_policy:
                real, pred = classify_tiles(x, protos, index)[0], classify_tiles(xh, protos, index)[0]
                for o in OBJECTS:
                    c = names.index(o); r = real == c
                    real_n[o] += int(r.sum()); hit[o] += int(((pred == c) & r).sum())
        res = dict(text_nll=s["nll"] / max(s["tok"], 1), text_token_acc=s["tok_acc"] / max(s["tok"], 1))
        if not a.rgb_policy:
            res.update(mse=s["mse"] / n, lpips=s["lpips"] / n,
                       psnr=float(10 * np.log10(1 / max(s["mse"] / n, 1e-10))))
        res["value_mse"] = vse / max(vn, 1); res["value_mse_const"] = vconst / max(vn, 1)
        if joint_hl:
            res["value_ce"] = value_ce / max(vn, 1)
        if cql:
            res.update(q_mc_mse=q_mse / max(vn, 1), cql_penalty=q_gap / max(vn, 1))
        if not a.rgb_policy:
            for o in OBJECTS:
                res[f"slm_recall_{o}"] = hit[o] / max(real_n[o], 1)
        # greedy generation: is the action inside <action></action> the teacher's?
        gi = val_idx[:a.generate_samples]
        ok = parsed = 0; examples = []
        K = max(a.plan, 1)
        pos_hit, pos_n, prefix = np.zeros(K), np.zeros(K), []
        for st in range(0, len(gi), 128):
            idx = gi[st:st + 128]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids = model.generate(visual_windows(zv, fv, idx), pre, post_ids[gv[idx]], post_mask[gv[idx]],
                                     max_tokens=a.gen_tokens or 80 + 6 * a.plan, Hd=HD(hV, idx))
            for i, row in enumerate(ids.tolist()):
                row = row[:row.index(EOS)] if EOS in row else row
                txt = text.decode(row)
                j = int(idx[i])
                teacher = [int(Av[j + k]) for k in range(K) if j + k < int(vend[j])]
                if a.plan:
                    plan = parse_plan(txt)
                    parsed += plan is not None
                    plan = plan or []
                    good = 0
                    for k, want in enumerate(teacher):
                        pos_n[k] += 1
                        same = k < len(plan) and plan[k] == want
                        pos_hit[k] += same
                        good = good + 1 if same and good == k else good
                    prefix.append(good)
                    ok += bool(plan) and plan[0] == teacher[0]
                else:
                    act = parse_action(txt)
                    parsed += act is not None; ok += act == teacher[0]
                if len(examples) < 6:
                    examples.append(dict(frame=j, task=tasks[int(gv[j])], teacher=", ".join(NAMES[t] for t in teacher), text=txt))
        res["action_acc_greedy"] = ok / len(gi); res["action_parsed"] = parsed / len(gi)
        if a.plan:   # share of plans whose k-th action is the teacher's k-th next action; matching prefix length
            res["plan_acc_by_position"] = (pos_hit / np.maximum(pos_n, 1)).round(4).tolist()
            res["plan_matching_prefix"] = float(np.mean(prefix))
        res["examples"] = examples; res["real_tiles"] = real_n; res["step"] = step
        model.train()
        return res

    def critic_value_logits(idx, zz, ff, hh, gg):
        Z = windows(zz, ff, idx)
        emb, mask, _ = model.prefix(Z, pre, post_ids[gg[idx]], post_mask[gg[idx]], HD(hh, idx))
        h = model.backbone(inputs_embeds=emb, attention_mask=mask).last_hidden_state[:, -1]
        return model.value_head.logits(h)

    @torch.no_grad()
    def evaluate_critic(step):
        model.eval()
        ce = se = sc = n = 0.0; ys, ps = [], []
        vi = torch.nonzero(mv > 0)[:, 0]
        vi = vi[torch.randperm(len(vi), generator=gen)[:8192].to(device)]
        for st in range(0, len(vi), 256):
            idx = vi[st:st + 256]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = critic_value_logits(idx, zv, fv, hV, gv)
            v = model.value_head.mean(lg)
            ce += float(model.value_head.loss(lg, vv[idx])) * len(idx); n += len(idx)
            se += float(((v - vv[idx]) ** 2).sum()); sc += float(((vmean - vv[idx]) ** 2).sum())
            ys.append(vv[idx].cpu()); ps.append(v.cpu())
        y, pr = torch.cat(ys), torch.cat(ps)
        model.train()
        return dict(step=step, value_ce=ce / n, value_mse=se / n, value_mse_const=sc / n,
                    value_corr=float(torch.corrcoef(torch.stack([y, pr]))[0, 1]), value_mean_pred=float(pr.mean()),
                    value_mean_target=float(y.mean()), n=int(n))

    def restore_training_state():
        state = torch.load(a.resume_checkpoint, map_location="cpu", weights_only=False)
        step = int(state["step"])
        if not 0 <= step < a.steps:
            raise ValueError(f"Checkpoint step {step} is outside the requested training schedule")
        if (state["tasks"] != tasks or bool(state.get("critic_hl")) != (joint_hl or bool(a.critic_from))
                or bool(state.get("critic_from")) != bool(a.critic_from)
                or state["args"].get("cql_alpha", 0.0) != a.cql_alpha):
            raise ValueError("Checkpoint task definitions or critic architecture differ")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        np.random.set_state(state["numpy_rng"])
        print(f"Stage 1 restored full training state at step {step}", flush=True)
        return state

    def save_training_state(state, targets):
        state.update(optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device), numpy_rng=np.random.get_state())
        for path in targets:
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(path)

    log = open(out / "metrics.jsonl", "a")
    if a.critic_from:   # stage-1 critic: value cross-entropy only, on the frames with a value target
        ti = torch.nonzero(mt > 0)[:, 0]
        best, step, t0, run_ce = None, 0, time.time(), 0.0
        if a.resume_checkpoint:
            state = restore_training_state()
            best, step = state["best"], int(state["step"])
            gen.set_state(state["val_rng"])
        else:
            res = evaluate_critic(0); log.write(json.dumps(res) + "\n"); log.flush(); print("[val]", json.dumps(res), flush=True)
        start_step = step
        model.train()
        while step < a.steps:
            for g_ in opt.param_groups:
                g_["lr"] = lr_at(step)
            idx = ti[torch.randint(0, len(ti), (a.batch,), device=device)]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = critic_value_logits(idx, zt, ft, hT, gt)
            loss = model.value_head.loss(lg, vt[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1; run_ce += float(loss)
            if (step - start_step) % 100 == 0 or step == a.steps:
                count = (step - start_step) % 100 or 100
                print(f"step {step} value_ce {run_ce / count:.4f} lr {lr_at(step):.2e} gnorm {gn.item():.2f} "
                      f"{(step - start_step) / (time.time() - t0):.2f} it/s", flush=True); run_ce = 0.0
            if step % a.eval_every == 0 or step == a.steps:
                res = evaluate_critic(step); log.write(json.dumps(res) + "\n"); log.flush(); print("[val]", json.dumps(res), flush=True)
                targets = [out / "latest.pt"]
                if best is None or res["value_ce"] < best:
                    best = res["value_ce"]
                    targets.append(out / "best.pt")
                state = dict(model=model.state_dict(), step=step, args=saved_args, val=res, tasks=tasks, best=best,
                             critic_hl=model.value_head.cfg, critic_from=a.critic_from, val_rng=gen.get_state())
                save_training_state(state, targets)
        print("TRAIN_DONE", step, flush=True)
        return
    if a.from_run:
        res = evaluate(0); log.write(json.dumps(res) + "\n"); log.flush(); print("[val]", json.dumps(res)[:1500], flush=True)
    if a.value_gae_lambda is not None:
        horizon = a.value_gae_horizon
        lam = a.value_gae_lambda
        gamma = a.value_gamma
        root = Path(a.train)
        manifest = json.loads((root / "manifest.json").read_text())
        lengths = torch.as_tensor(manifest["lengths"], device=device)
        last_frame = (lengths.cumsum(0) - 1).repeat_interleave(lengths, output_size=len(zt))
        rewards = torch.as_tensor(np.load(root / "rewards.npy"), device=device, dtype=torch.float32)
        offsets = torch.arange(horizon, device=device)
        discounts = (gamma * lam) ** offsets
        value_weights = gamma * discounts * (1 - lam)
        value_weights[-1] = gamma * discounts[-1]
        print(f"Joint GAE gamma={gamma} lambda={lam} horizon={horizon}", flush=True)

    @torch.no_grad()
    def gae_target(idx):
        steps = idx[:, None] + offsets
        ends = last_frame[idx, None]
        transition = steps < ends
        r = rewards[steps.clamp_max(len(rewards) - 1)].masked_fill(~transition, 0)
        bootstrap = steps + 1 < ends
        states, inverse = torch.unique(steps[bootstrap] + 1, return_inverse=True)
        v = torch.zeros_like(r)
        if states.numel():
            values = []
            for chunk in states.split(a.value_gae_chunk):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb, mask, _ = model.prefix(visual_windows(zt, ft, chunk), pre,
                                                post_ids[gt[chunk]], post_mask[gt[chunk]], Hd=HD(hT, chunk))
                    h = model.backbone(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state
                    values.append(model.value_head(h[:, -1]).squeeze(-1).float())
            v[bootstrap] = torch.cat(values)[inverse]
        return (r * discounts + v * value_weights).sum(dim=1)

    ema = {}
    step, t0 = 0, time.time()
    start_step = step
    run = {k: 0.0 for k in ("rec", "text", "val", "q", "cql_penalty")}
    model.train()
    best = None
    if a.resume_checkpoint:
        state = restore_training_state()
        step = start_step = int(state["step"])
        ema, best = dict(state["loss_ema"]), state["best"]
    value_metric = "val_hl_ce" if joint_hl else "val_mse"
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):   # a.batch examples per optimizer step, in a.accum micro-batches
            idx = torch.randint(0, len(zt), (a.batch // a.accum,), device=device)
            Z = visual_windows(zt, ft, idx)
            po, pm, tg, tm = batch_inputs(idx, Tt, TMt, gt)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(Z, pre, po, pm, tg, tm, Hd=HD(hT, idx), return_value_logits=joint_hl,
                               return_action_values=cql)
            zhat, logits, value = output[:3]
            lm_mask = (tm.bool() & Ht[idx].bool()[:, None]).float()
            ce = F.cross_entropy(logits.transpose(1, 2), tg, reduction="none")
            target = vt[idx] if a.value_gae_lambda is None else gae_target(idx)
            vm = mt[idx]
            value_loss = (model.value_head.loss(value, target, vm) if joint_hl
                          else ((value - target) ** 2 * vm).sum() / vm.sum().clamp_min(1))
            terms = {}
            if not a.rgb_policy:
                x = to_img(xt[idx.cpu()].to(device, non_blocking=True))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xh = decode(tok, zhat).float()
                terms["rec"] = F.mse_loss(xh, x) + a.lpips_weight * lpips(xh, x)
            terms["text"] = (ce * lm_mask).sum() / lm_mask.sum().clamp_min(1)
            terms["val"] = value_loss
            if cql:
                q_error, penalty = conservative_q_loss(output[3], At[idx], target, vm)
                terms["q"] = 0.5 * q_error + a.cql_alpha * penalty
                run["cql_penalty"] += penalty.item() / a.accum
            loss = 0.0
            for k, v in terms.items():
                ema[k] = v.item() if k not in ema else .99 * ema[k] + .01 * v.item()
                loss = loss + v / max(ema[k], 1e-8)
            (loss / a.accum).backward()
            for k in terms:
                run[k] += terms[k].item() / a.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        if step % 100 == 0:
            reconstruction = "" if a.rgb_policy else f"rec {run['rec']/100:.5f} "
            q_terms = f" q_loss {run['q']/100:.5f} cql_penalty {run['cql_penalty']/100:.5f}" if cql else ""
            print(f"step {step} {reconstruction}text_ce {run['text']/100:.4f} {value_metric} {run['val']/100:.5f} "
                  f"lr {lr_at(step):.2e} gnorm {gn.item():.2f}{q_terms} {(step-start_step)/(time.time()-t0):.2f} it/s", flush=True)
            run = {k: 0.0 for k in run}
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(step)
            log.write(json.dumps(res) + "\n"); log.flush()
            print("[val]", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()})[:1500], flush=True)
            is_best = best is None or res["text_nll"] < best
            if is_best:
                best = res["text_nll"]
            state = dict(model=model.state_dict(), step=step, args=saved_args, val=res, tasks=tasks,
                         loss_ema=ema, best=best)
            if joint_hl:
                state["critic_hl"] = model.value_head.cfg
            (out / "checkpoints").mkdir(exist_ok=True)
            targets = [out / "checkpoints" / f"step_{step:06d}.pt", out / "latest.pt"]
            if is_best:
                targets.append(out / "best.pt")
            save_training_state(state, targets)
    print(f"CUDA_PEAK_MIB {torch.cuda.max_memory_reserved() / 2**20:.0f}", flush=True)
    print("TRAIN_DONE", step, flush=True)


if __name__ == "__main__":
    main()
