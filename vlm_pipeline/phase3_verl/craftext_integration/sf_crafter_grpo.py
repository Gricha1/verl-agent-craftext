"""Synchronous Stage 2 Crafter planner with a Sample Factory group learner."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .plan_manager import CraftextPlanVectorAgentLoopWorker, CrafterVectorEnv, DreamerClient
from .sf_grpo_learner import CrafterGroupLearner, make_plan_batch


class CrafterVllmWeights:
    """Refresh the resident rollout model after each complete learner update."""

    def load_crafter_actor(self, filename):
        model = self.model_runner.model
        return len(model.load_weights(load_file(filename).items()))


class VllmPlans:
    def __init__(self, args):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        self.generated_tokens = 0
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=args.model, trust_remote_code=True, dtype="bfloat16", seed=42,
            gpu_memory_utilization=args.vllm_memory, enforce_eager=True,
            max_model_len=1024, max_num_seqs=1024, max_num_batched_tokens=65536,
            enable_chunked_prefill=True, enable_prefix_caching=True, disable_log_stats=True,
            limit_mm_per_prompt={"image": 1}, scheduling_policy="fcfs",
            worker_extension_cls=f"{__package__}.sf_crafter_grpo.CrafterVllmWeights",
        ))

    async def generate(self, request_id, prompt_ids, sampling_params, image_data, priority):
        from vllm import SamplingParams, TokensPrompt

        prompt = TokensPrompt(prompt_token_ids=prompt_ids, multi_modal_data={"image": image_data})
        params = SamplingParams(**sampling_params)
        async for reply in self.engine.generate(prompt, params, request_id, priority=priority):
            result = reply.outputs[0]
        self.generated_tokens += len(result.token_ids)
        return SimpleNamespace(token_ids=result.token_ids, log_probs=None)

    async def update(self, actor, output):
        # Clone tied tensors once so safetensors can write all names independently.
        filename = output / ".vllm-policy.safetensors"
        try:
            save_file({name: weight.detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
                       for name, weight in actor.state_dict().items()}, filename)
            loaded = await self.engine.collective_rpc("load_crafter_actor", args=(str(filename),))
            if len(loaded) != 1 or loaded[0] <= 0:
                raise RuntimeError(f"No vLLM weights were refreshed: {loaded}")
            if not await self.engine.reset_prefix_cache():
                raise RuntimeError("vLLM did not invalidate the old policy's prefix cache")
            return loaded[0]
        finally:
            filename.unlink(missing_ok=True)


class Planner:
    # Reuse the established Crafter prompt, parser, and plan evaluation directly.
    _prompt = CraftextPlanVectorAgentLoopWorker._prompt
    _plans = CraftextPlanVectorAgentLoopWorker._plans
    _plan_of = CraftextPlanVectorAgentLoopWorker._plan_of
    _turn = CraftextPlanVectorAgentLoopWorker._turn
    _chunks = CraftextPlanVectorAgentLoopWorker._chunks

    def __init__(self, args, tokenizer, llm_client):
        self.args = args
        self.tokenizer, self.llm_client = tokenizer, llm_client
        self.n_plans, self.plan_len, self.n_chunks = 8, 16, 4
        self.per_turn_max_tokens, self.dreamer_text = 400, True
        self.codec = SimpleNamespace(rollout_config=SimpleNamespace(response_length=416))
        self.visual_marker_ids = [tokenizer.convert_tokens_to_ids(f"<|crafter_visual_{i}|>") for i in range(320)]
        if (len(set(self.visual_marker_ids)) != 320 or tokenizer.unk_token_id in self.visual_marker_ids
                or None in self.visual_marker_ids):
            raise ValueError("Stage 1 tokenizer must contain the 320 Crafter visual markers")

    @staticmethod
    def _sampling_params(validate):
        return dict(temperature=1.0, top_k=20, top_p=1.0)

    async def connect(self, stack, num_envs, seed, cap, learn):
        env = await asyncio.to_thread(CrafterVectorEnv, num_envs, seed, cap, "Unlock as many achievements as possible.")
        tasks, windows, lanes_and_clients = env.tasks(), {}, []
        for lanes in self._chunks(num_envs):
            client = await asyncio.to_thread(DreamerClient, self.args.dreamer_socket)
            stack.callback(client.close)
            reply = await asyncio.to_thread(client.first, [env.frames[lane] for lane in lanes],
                                            [tasks[lane] for lane in lanes], learn, env.text_contexts(lanes))
            windows.update(zip(lanes, map(np.asarray, reply), strict=True))
            lanes_and_clients.append((lanes, client))
        return SimpleNamespace(env=env, tasks=tasks, windows=windows, chunks=lanes_and_clients, turn=0)

    async def collect(self, state, steps, training):
        stats, timing = [], {}

        async def play(lanes, client):
            groups = {}
            active = list(lanes)
            for local_step in range(steps):
                turn = state.turn + local_step
                if not active:
                    break
                rows, outcomes, _ = await self._turn(
                    state.env, client, state.windows, active, state.tasks, not training,
                    training and turn % self.args.train_every == 0, lambda lane: (turn, lane),
                    off=lanes[0], timing=timing,
                )
                for row in rows:
                    groups.setdefault(row["uid"], []).append(row)
                ended = [lane for lane, out in zip(active, outcomes, strict=True) if out[1]]
                stats.extend(state.env.episode_stats(lane) for lane in ended)
                if not training:
                    active = [lane for lane in active if lane not in ended]
                elif ended:
                    for lane in ended:
                        state.env.reset_lane(lane)
                    reply = await asyncio.to_thread(client.reset, [lane - lanes[0] for lane in ended],
                                                    [state.env.frames[lane] for lane in ended],
                                                    [state.tasks[lane] for lane in ended],
                                                    state.env.text_contexts(ended))
                    state.windows.update(zip(ended, map(np.asarray, reply), strict=True))
            return groups

        by_chunk = await asyncio.gather(*(play(lanes, client) for lanes, client in state.chunks))
        state.turn += steps
        all_groups = sorted(pair for groups in by_chunk for pair in groups.items())
        return [group for _, group in all_groups], stats, timing

    @staticmethod
    async def update_dreamer(state):
        info = await asyncio.to_thread(state.chunks[0][1].update)
        if info.get("world_updates"):
            results = await asyncio.gather(*(asyncio.to_thread(client.refresh) for _, client in state.chunks))
            for (lanes, _), windows in zip(state.chunks, results, strict=True):
                state.windows.update(zip(lanes, map(np.asarray, windows), strict=True))
        return info


def write_metrics(output, metrics):
    line = json.dumps(metrics, allow_nan=False)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


async def checkpoint(output, step, state, learner):
    directory = output / f"checkpoint_{step:04d}"
    temporary = directory.with_name(f".{directory.name}.pending")
    temporary.mkdir()
    actor = learner._get_checkpoint_dict()
    actor.update(update=step, numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state())
    await asyncio.to_thread(torch.save, actor, temporary / "actor.pt")
    await asyncio.to_thread(state.chunks[0][1]._call, "checkpoint", str(temporary), step)
    if not (temporary / "dreamer_online.pt").is_file():
        raise RuntimeError("Dreamer did not save its checkpoint")
    temporary.rename(directory)


async def train(args):
    from contextlib import ExitStack

    output = Path(args.output)
    with (output / "settings.json").open("x", encoding="utf-8") as file:
        json.dump({**vars(args), "norm_adv_by_std_in_grpo": bool(args.phasic_every)}, file, indent=2)
    np.random.seed(42)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    planner = Planner(args, tokenizer, VllmPlans(args))
    actor = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                attn_implementation="sdpa").cuda().float()
    reference = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                    attn_implementation="sdpa").cuda().float()
    teacher = None
    if args.phasic_every:
        from .sf_grpo_phasic import PhasicGroupLearner
        from .teacher_bc import teacher_responses

        teacher = await asyncio.to_thread(teacher_responses, args.model, args.teacher_train_dir,
                                          args.teacher_label_file, args.teacher_latent_file, planner.plan_len, 384)
        learner = PhasicGroupLearner(actor, reference, args.minibatch)
    else:
        learner = CrafterGroupLearner(actor, reference, args.minibatch)
    with ExitStack() as stack:
        state = await planner.connect(stack, args.envs, 170000000, 1000, True)
        for step in range(1, args.updates + 1):
            start = perf_counter()
            tokens_before = planner.llm_client.generated_tokens
            groups, episodes, timing = await planner.collect(state, args.rollout_steps, True)
            collected = perf_counter()
            dreamer = await planner.update_dreamer(state)
            world_updated = perf_counter()
            batch, metrics = make_plan_batch(groups, planner.n_plans, tokenizer.pad_token_id, learner.device,
                                             normalize=teacher is not None, tokenizer=tokenizer if teacher else None)
            expected_groups = args.envs * (args.rollout_steps // args.train_every)
            if len(groups) != expected_groups:
                raise RuntimeError(f"Collected {len(groups)} complete GRPO groups, expected {expected_groups}")
            actor_metrics = learner.train_groups(batch, args.envs * args.rollout_steps)
            actor_updated = perf_counter()
            auxiliary_metrics = {}
            if teacher is not None and step % args.phasic_every == 0:
                print(f"Teacher BC phase after GRPO update {step}", flush=True)
                auxiliary_metrics, rows = learner.auxiliary(teacher, step, args.phasic_steps, args.phasic_batch)
                critic_metrics = await asyncio.to_thread(state.chunks[0][1]._call, "teacher_critic",
                                                        args.teacher_train_dir, args.teacher_latent_file, rows)
                if critic_metrics["aux/critic_updates"] == 0:
                    raise RuntimeError("Teacher phase produced no HL-Gauss critic updates")
                auxiliary_metrics.update(critic_metrics)
                auxiliary_metrics["bc_seconds"] = perf_counter() - actor_updated
            sync_start = perf_counter()
            synced = await planner.llm_client.update(actor, output)
            write_metrics(output, dict(update=step, real_steps=learner.env_steps,
                                        seconds=perf_counter() - start, rollout_seconds=collected - start,
                                        world_seconds=world_updated - collected, actor_seconds=actor_updated - world_updated,
                                        sync_seconds=perf_counter() - sync_start, vllm_parameters_loaded=synced,
                                        generated_tokens=planner.llm_client.generated_tokens - tokens_before,
                                        real_steps_per_second=args.envs * args.rollout_steps / (perf_counter() - start),
                                        cuda_actor_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                                        episodes=len(episodes), train_achievements=float(np.mean(
                                            [ep["achievements"] for ep in episodes])) if episodes else None,
                                        rollout_chunks_seconds=timing, dreamer=dreamer, **metrics, **actor_metrics,
                                        **auxiliary_metrics))
            if step % args.validate_every == 0:
                with ExitStack() as validation_stack:
                    validation = await planner.connect(validation_stack, args.val_envs, 150000000, args.val_cap, False)
                    _, episodes, _ = await planner.collect(validation, args.val_cap, False)
                write_metrics(output, dict(update=step, val_worlds=len(episodes),
                                            val_achievements=float(np.mean([ep["achievements"] for ep in episodes]))))
            if step % args.save_every == 0:
                await checkpoint(output, step, state, learner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "dreamer-socket"):
        parser.add_argument("--" + name, required=True)
    for name, default in (("envs", 128), ("rollout-steps", 32), ("train-every", 16), ("minibatch", 32),
                          ("updates", 400), ("val-envs", 16), ("val-cap", 1000), ("validate-every", 20), ("save-every", 10)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--vllm-memory", type=float, default=0.35)
    parser.add_argument("--phasic-every", type=int, default=0)
    parser.add_argument("--phasic-steps", type=int, default=64)
    parser.add_argument("--phasic-batch", type=int, default=64)
    parser.add_argument("--teacher-train-dir")
    parser.add_argument("--teacher-label-file")
    parser.add_argument("--teacher-latent-file")
    args = parser.parse_args()
    if min(args.envs, args.rollout_steps, args.train_every, args.minibatch, args.updates,
           args.val_envs, args.val_cap, args.validate_every, args.save_every) < 1 or args.rollout_steps % args.train_every:
        parser.error("positive counts and rollout-steps divisible by train-every are required")
    if args.phasic_every < 0 or (args.phasic_every and (
        min(args.phasic_steps, args.phasic_batch) < 1 or not all((
            args.teacher_train_dir, args.teacher_label_file, args.teacher_latent_file,
        ))
    )):
        parser.error("phasic BC requires positive update counts and teacher dataset paths")
    asyncio.run(train(args))


if __name__ == "__main__":
    main()
