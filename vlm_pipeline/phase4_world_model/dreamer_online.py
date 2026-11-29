"""Update the Dreamer scorer from real Crafter transitions between veRL rollouts."""

import json
import os
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F


class OnlineDreamer:
    def __init__(self, service, world):
        from copy import deepcopy

        from dreamer4.models.tokenizer import patchify
        from dreamer4.train.common import LossCombiner
        from dreamer4.train.dynamics_objectives import clean_context_loss

        self.service = service
        self.patchify = patchify
        self.dynamics_loss = clean_context_loss
        self.model_cfg, self.objective = world.model_cfg, world.objective
        self.replay = deque(maxlen=service.a.world_buffer)
        self.version = 0
        self.anchor = deepcopy(service.tok.tok.encoder).eval().requires_grad_(False)
        modules = (service.tok.tok, service.dyn, service.heads)
        for module in modules:
            module.requires_grad_(True)
        self.params = [p for module in modules for p in module.parameters()]
        self.opt = torch.optim.AdamW(self.params, lr=service.a.world_lr)
        # Match the Stage-1 convention of RMS-normalizing different Dreamer
        # objectives. Reconstruction and the coordinate anchor update only the codec.
        self.losses = LossCombiner(
            {"flow": 1., "bootstrap": .5, "reward": 1., "terminal": 1., "value": 1., "clone": 1.},
            normalize=True, device=service.dev,
        )
        self.critic_params = list(service.critics[0].parameters())
        service.critics[0].requires_grad_(True)
        self.critic_opt = (None if service.shared_rgb_critic else
                           torch.optim.AdamW(self.critic_params, lr=service.a.critic_lr))
        self.gae_lambda = None
        self.gae_samples = 0
        self.teacher_data = None

    def teacher_critic(self, train_dir, latent_file, batches):
        """Apply the Stage 1 return target to the critic on the teacher examples, with Dreamer frozen."""
        if self.teacher_data is None:
            root = Path(train_dir)
            manifest = json.loads((root / "manifest.json").read_text())
            rewards = np.load(root / "rewards.npy", mmap_mode="r")
            terminal = np.load(root / "terminal_in.npy", mmap_mode="r")
            first = np.empty(len(rewards), dtype=np.int64)
            returns = np.zeros(len(rewards), dtype=np.float32)
            valid = np.zeros(len(rewards), dtype=np.bool_)
            gamma = self.service.a.gamma
            for start, size in zip(manifest["starts"], manifest["lengths"], strict=True):
                end = start + size
                first[start:end] = start
                cumulative = 0.0
                for row in range(end - 2, start - 1, -1):
                    cumulative = float(rewards[row]) + gamma * cumulative
                    returns[row] = cumulative
                valid[start:(end - 1 if terminal[end - 1] else max(start, end - 300))] = True
            latents = torch.load(latent_file, map_location="cpu", mmap=True, weights_only=True)
            if len(latents) != len(rewards):
                raise ValueError("Crafter teacher latent cache and returns are not aligned")
            self.teacher_data = latents, first, returns, valid
        latents, first, returns, valid = self.teacher_data
        s = self.service
        total, updates = 0.0, 0
        for rows in batches:
            rows = np.asarray(rows, dtype=np.int64)
            rows = rows[valid[rows]]
            if not len(rows):
                continue
            indices = np.maximum(rows[:, None] - np.arange(3, -1, -1), first[rows, None])
            windows = latents[indices].to(s.dev, dtype=torch.float32)
            target = torch.from_numpy(returns[rows]).to(s.dev)
            task = torch.zeros(len(rows), dtype=torch.long, device=s.dev)
            self.critic_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = s._critic_out(s.critics[0], windows, task)
                loss = s.critics[0].value_head.loss(prediction, target) if s.hl else F.mse_loss(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic_params, 1., error_if_nonfinite=True)
            self.critic_opt.step()
            total += float(loss.detach())
            updates += 1
        return {"aux/critic_loss": total / max(updates, 1), "aux/critic_updates": updates}

    def add(self, frames, actions, reward, end, task):
        self.add_batch([(frames, actions, reward, end, task)])

    def add_batch(self, samples):
        # Eight frames give five consecutive four-frame encodings. Keep pixels on
        # host RAM so every replay sample can be encoded under the current tokenizer.
        clips = torch.stack([torch.stack(frames) for frames, *_ in samples]).cpu()
        for clip, (_, actions, reward, end, task, *context) in zip(clips, samples, strict=True):
            row = (clip.clone(), tuple(actions), reward, end == "terminal", task)
            if context:
                row += (torch.as_tensor(context[0], dtype=torch.int32).clone(),)
            self.replay.append(row)

    def update(self):
        s = self.service
        if len(self.replay) < s.a.world_batch:
            return {"world_updates": 0, "world_replay": len(self.replay)}
        started = perf_counter()
        totals = {}
        for _ in range(s.a.world_ft_steps):
            picks = torch.randint(len(self.replay), (s.a.world_batch,)).tolist()
            rows = [self.replay[i] for i in picks]
            frame_rows, action_rows, rewards, terminal, tasks = zip(*(row[:5] for row in rows), strict=True)
            contexts = torch.stack([row[5] for row in rows]).to(s.dev) if s.conditioned else None
            frames = torch.stack(frame_rows).to(s.dev)
            acts = torch.tensor(action_rows, device=s.dev)
            reward = torch.tensor(rewards, device=s.dev)
            done = torch.tensor(terminal, device=s.dev)
            gi = torch.tensor(tasks, device=s.dev)
            gae_target = (torch.tensor([row[-1] for row in rows], device=s.dev)
                          if self.gae_lambda is not None else None)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # Train the encoder and decoder on real clips. Anchor the coordinate
                # system for the SLM and stop the dynamics target from chasing itself.
                pixels = frames[:, -4:].permute(0, 1, 4, 2, 3).float() / 255
                patches = self.patchify(pixels.contiguous(), s.tok.patch_size)
                encoded, _ = s.tok.tok.encoder(patches)
                recon = F.mse_loss(s.tok.tok.decoder(encoded).float(), patches.float())
                with torch.no_grad():
                    anchor, _ = self.anchor(patches)
                    z = s.tok.encode_frames(frames)[:, 3:].float()
                latent_anchor = F.mse_loss(encoded.float(), anchor.float())

                # The first token is an action sentinel. Each subsequent action
                # leads into that slot, as in Dreamer scoring and pretraining.
                seq = F.one_hot(acts, 18).float()
                sentinel = F.one_hot(torch.full_like(acts[:, :1], 17), 18).float()
                aligned = torch.cat([sentinel, seq], dim=1)
                old_z, new_z = z[:, :-1], z[:, 1:]
                do_sched = float(torch.rand(())) < self.objective.get("sched_sample_prob", 0)
                dynamics = s.dyn
                if contexts is not None:
                    dynamics = s.bind_text(s.dyn, s.prior_text(contexts[:, 1:], scheduled_target=3 if do_sched else None))
                dyn_terms, _ = self.dynamics_loss(
                    dynamics, new_z, torch.cat([sentinel, seq[:, 1:]], dim=1),
                    p=3, k_max=s.k_max, K=self.model_cfg["K"], tau_ctx=s.tau_ctx,
                    ctx_noise_min=self.objective.get("ctx_noise_min") or None,
                    ctx_noise_max=self.objective.get("ctx_noise_max") or None,
                    do_sched=do_sched,
                    bootstrap_frac=float(self.objective.get("bootstrap_frac", 0) or 0),
                )
                prediction = sum(t for t in dyn_terms.values() if t is not None)
                head_task = torch.tensor([s.head_task[s.tasks[t]] for t in tasks], device=s.dev)
                step = torch.full_like(acts, s._log2_int(s.k_max))
                sig = torch.full_like(acts, min(round((1 - s.tau_ctx) * s.k_max), s.k_max))
                tokens = s.heads.tokens(step.shape, task_ids=head_task[:, None].expand_as(step), device=s.dev)

                def features(latents, actions, context):
                    model = s.dyn if context is None else s.bind_text(s.dyn, s.prior_text(context))
                    out = model(actions, step, sig, (1 - s.tau_ctx) * latents, agent_tokens=tokens)
                    return s.flatten_agent_out(out[-1][:, -1].float())

                before = features(old_z, aligned[:, :4], None if contexts is None else contexts[:, :-1])
                after = features(new_z, torch.cat([sentinel, seq[:, 1:]], dim=1), None if contexts is None else contexts[:, 1:])
                reward_loss = s.heads.reward.loss(s.heads.reward.at(after, 0), reward)
                cont_loss = reward_loss.new_zeros(())
                if s.cont:
                    cont_loss = F.binary_cross_entropy_with_logits(s.heads.cont(after).squeeze(-1).float(), done.float())
                with torch.no_grad():
                    next_input = frames[:, -4:] if s.shared_rgb_critic else new_z
                    next_v = s._critic_mean(s._critic_out(s.critics[0], next_input, gi))
                    target = reward + s.a.gamma * (~done) * next_v
                value_loss = s.heads.value.loss(s.heads.value.at(before, 0), target)
                clone_loss = F.cross_entropy(s.heads.policy.at(before, 0).float(), acts[:, -1])
                critic_loss = None
                if self.critic_opt is not None:
                    critic = s._critic_out(s.critics[0], old_z, gi)
                    critic_target = target if gae_target is None else gae_target
                    critic_loss = (s.critics[0].value_head.loss(critic, critic_target) if s.hl
                                   else F.mse_loss(critic, critic_target))
                # Separate gradient paths: RL loss belongs to veRL; auxiliary
                # objectives train the scorer only on real transitions.
                world_loss, _ = self.losses(dict(
                    flow=dyn_terms.get("flow"), bootstrap=dyn_terms.get("bootstrap"),
                    reward=reward_loss, terminal=cont_loss if s.cont else None,
                    value=value_loss, clone=clone_loss,
                ))
                loss = recon + latent_anchor + world_loss
            terms = dict(recon=recon, anchor=latent_anchor, dynamics=prediction, reward=reward_loss,
                         terminal=cont_loss, value=value_loss, clone=clone_loss)
            if critic_loss is not None:
                terms["slm_value"] = critic_loss
            if not torch.stack([v.detach() for v in terms.values()]).isfinite().all():
                raise FloatingPointError("non-finite online Dreamer loss")
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
            self.opt.step()
            if self.critic_opt is not None:
                self.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic_params, 1., error_if_nonfinite=True)
                self.critic_opt.step()
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.) + float(value.detach())
        self.version += 1
        gae_samples, self.gae_samples = self.gae_samples, 0
        return dict(world_updates=s.a.world_ft_steps, world_replay=len(self.replay), gae_samples=gae_samples,
                    critic_target=("shared_rgb" if s.shared_rgb_critic else
                                   "gae" if self.gae_lambda is not None else "td1"),
                    world_seconds=perf_counter() - started,
                    **{f"world_loss_{k}": v / s.a.world_ft_steps for k, v in totals.items()})

    def state_dict(self):
        s = self.service
        return dict(tokenizer=s.tok.tok.state_dict(), dynamics=s.dyn.state_dict(), heads=s.heads.state_dict(),
                    critic=s.critics[0].state_dict(), optimizer=self.opt.state_dict(),
                    critic_optimizer=None if self.critic_opt is None else self.critic_opt.state_dict(),
                    loss_normalizer=self.losses.state_dict(), replay=list(self.replay), version=self.version,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(s.dev))

    def save(self, directory, step):
        path = Path(directory) / "dreamer_online.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(self.state_dict(), step=step), tmp)
        os.replace(tmp, path)

    def restore(self, path):
        path = Path(path)
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        step = int(path.parent.name.removeprefix("global_step_"))
        if state["step"] != step:
            raise ValueError(f"Dreamer checkpoint step {state['step']} differs from {step}")
        self.load_state_dict(state)
        return {"restored_online_step": step, "world_version": self.version, "world_replay": len(self.replay)}

    def load_state_dict(self, state):
        s = self.service
        if len(state["replay"]) > self.replay.maxlen:
            raise ValueError("Online Dreamer checkpoint replay exceeds the configured buffer")
        s.tok.tok.load_state_dict(state["tokenizer"])
        s.dyn.load_state_dict(state["dynamics"])
        s.heads.load_state_dict(state["heads"])
        if not s.shared_rgb_critic:
            s.critics[0].load_state_dict(state["critic"])
        self.opt.load_state_dict(state["optimizer"])
        if self.critic_opt is not None:
            self.critic_opt.load_state_dict(state["critic_optimizer"])
        self.losses.load_state_dict(state["loss_normalizer"])
        self.replay.clear()
        self.replay.extend(state["replay"])
        self.version = state["version"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], s.dev)
