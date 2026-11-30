"""Text-conditioned Dreamer scoring with an RGB actor and shared HL-Gauss Value."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

from dreamer_service import Service
from eval_slm_rgb_env import HORIZON


@dataclass
class History:
    frames: list
    texts: list
    actions: list = field(default_factory=list)
    latents: list = field(default_factory=list)
    tick: int = 0
    needs_frame: bool = True


class RGBDreamer:
    def __init__(self, args, learner, tasks, training_request, gamma):
        self.training_request = training_request
        self.histories = {}
        self.world = Service(SimpleNamespace(
            tok=args.dreamer_tok, dyn=args.dreamer_dyn, heads=args.dreamer_heads,
            out=args.output, world_resume=None, critic_ft_steps=0, require_hl=True,
            world_ft_steps=args.dreamer_update_steps, world_batch=args.dreamer_batch,
            world_buffer=args.dreamer_buffer, world_lr=1e-5, critic_gae_lambda=None,
            critic_pessimism=0.0, chunk=args.dreamer_chunk, decode_chunk=32,
            seed=42, K=1, horizon=HORIZON, dream_samples=1, gamma=gamma,
        ), rgb_critic=learner.actor_critic, rgb_text=learner.tokenizer, rgb_tasks=tasks)
        if not self.world.conditioned:
            raise ValueError("RGB Dreamer needs the text-conditioned world checkpoint")

    @torch.no_grad()
    def encode(self, lanes):
        work = {}
        for lane in lanes:
            if not lane.needs_frame:
                continue
            start = -1 if lane.latents else -min(4, len(lane.frames))
            for end in range(len(lane.frames) + start + 1, len(lane.frames) + 1):
                frames = lane.frames[max(0, end - 4):end]
                work.setdefault(len(frames), []).append((lane, end, frames))
        features = {id(lane): {} for lane in lanes if lane.needs_frame}
        for items in work.values():
            for start in range(0, len(items), self.world.a.chunk):
                batch = items[start:start + self.world.a.chunk]
                pixels = torch.as_tensor(np.stack([frames for _, _, frames in batch]), device=self.world.dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    latents = self.world.tok.encode_frames(pixels)[:, -1].float()
                for (lane, end, _), latent in zip(batch, latents, strict=True):
                    features[id(lane)][end] = latent
        for lane in lanes:
            if lane.needs_frame:
                newest = features[id(lane)]
                cached = (lane.latents + [newest[end] for end in sorted(newest)])[-4:]
                lane.latents = [cached[0]] * (4 - len(cached)) + cached
                lane.needs_frame = False

    def reset(self, request, seeds):
        histories = self.histories.setdefault(request, {})
        for seed in seeds:
            histories.pop(seed, None)

    @torch.no_grad()
    def score(self, request, histories, groups):
        states = self.histories.setdefault(request, {})
        missing = [seed for seed in histories if seed not in states]
        if missing:
            contexts = request("context", dict.fromkeys(missing))
            for seed in missing:
                states[seed] = History([histories[seed][-1]], [contexts[seed]])
        lanes = [states[seed] for seed in histories]
        self.encode(lanes)
        flat = [(seed, plan) for seed, group in zip(histories, groups, strict=True)
                for plan in dict.fromkeys(plan for _, plan in group) if plan]
        result = {seed: {} for seed in histories}
        for start in range(0, len(flat), self.world.a.chunk):
            batch = flat[start:start + self.world.a.chunk]
            rows = [states[seed] for seed, _ in batch]
            dev = self.world.dev
            z = torch.stack([torch.stack(row.latents) for row in rows])
            actions = torch.tensor([([0] * 3 + row.actions)[-3:] for row in rows], device=dev)
            ticks = torch.tensor([row.tick for row in rows], device=dev)
            task = torch.zeros(len(rows), dtype=torch.long, device=dev)
            prior = np.zeros((len(rows), 4 + HORIZON, 66), dtype=np.int32)
            for index, row in enumerate(rows):
                past = row.texts
                if len(past) > 1:
                    prior[index, 5 - len(past):4] = past[:-1]
                prior[index, 4:] = past[-1]
            rewards, values = self.world.score_rows(z, actions, ticks, task, [plan for _, plan in batch],
                                                     torch.as_tensor(prior, device=dev), components=True)
            for (seed, plan), reward, value in zip(batch, rewards.tolist(), values.tolist(), strict=True):
                result[seed][plan] = reward, value
        return result

    def observe(self, request, actions, outcomes):
        contexts = request("context", dict.fromkeys(outcomes))
        samples = []
        for seed, (frames, reward, _, end) in outcomes.items():
            lane = self.histories[request][seed]
            lane.frames = lane.frames[-7:] + [frames[-1]]
            lane.actions = lane.actions[-3:] + [actions[seed]]
            lane.texts = lane.texts[-4:] + [contexts[seed]]
            lane.tick += 1
            lane.needs_frame = True
            if request is self.training_request and len(lane.frames) == 8 and (end or (seed + lane.tick) % 4 == 0):
                samples.append(([torch.from_numpy(frame) for frame in lane.frames], lane.actions,
                                reward, "terminal" if end else "", 0, np.stack(lane.texts)))
        if samples:
            self.world.online.add_batch(samples)

    def update(self):
        metrics = self.world.online.update()
        if metrics["world_updates"]:
            for histories in self.histories.values():
                for lane in histories.values():
                    lane.latents.clear()
                    lane.needs_frame = True
        return metrics

    def clear_validation(self, request):
        self.histories.pop(request, None)

    def state_dict(self):
        return {
            "world": self.world.online.state_dict(),
            "histories": {seed: (lane.frames, lane.texts, lane.actions, lane.tick)
                          for seed, lane in self.histories[self.training_request].items()},
        }

    def restore(self, state):
        self.world.online.load_state_dict(state["world"])
        self.histories[self.training_request] = {
            seed: History(frames=frames, texts=texts, actions=actions, tick=tick)
            for seed, (frames, texts, actions, tick) in state["histories"].items()
        }
