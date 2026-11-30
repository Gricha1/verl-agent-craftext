"""Freeze Crafter frames, environment state and RNG for a paired planning audit."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
import zlib

import crafter
import numpy as np


class ReplayEnv(crafter.Env):
    def _balance_object(self, chunk, objects, *args):
        # Crafter's chunk sets otherwise pick creatures according to object identity.
        # Their order must survive cloning and restoration in a different process.
        def creature_order(obj):
            index = int(self._world._obj_map[tuple(obj.pos)])
            return hash((index, self.order_salt)) if self.order_salt else index

        super()._balance_object(chunk, sorted(objects, key=creature_order), *args)


def freeze(env, frame):
    data = io.BytesIO()
    writer = pickle.Pickler(data, protocol=5)
    writer.persistent_id = lambda item: "textures" if item is env._textures else None
    writer.dump((env, frame))
    return zlib.compress(data.getvalue(), level=3)


def restore(path, expected, textures):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected state snapshot: {path}")
    return thaw(data, textures)


def thaw(data, textures):
    class Reader(pickle.Unpickler):
        def persistent_load(self, key):
            if key != "textures":
                raise pickle.UnpicklingError(f"Unexpected persistent key: {key}")
            return textures

    return Reader(io.BytesIO(zlib.decompress(data))).load()


def build_episode(archive, directory):
    identifier = archive["recording"]
    target = directory / identifier
    target.mkdir(parents=True, exist_ok=True)
    actions = archive["actions"]
    for salt in range(24):
        env = ReplayEnv(size=(64, 64), seed=archive["seed"], length=10**9)
        env.order_salt = salt
        frame = env.reset()
        hashes, snapshots = [], []
        for step, action in enumerate(actions):
            snapshot = freeze(env, frame)
            (target / f"{step:04d}.state").write_bytes(snapshot)
            snapshots.append(sha256(snapshot).hexdigest())
            hashes.append(sha256(np.ascontiguousarray(frame[:63, :63]).tobytes()).hexdigest())
            frame, _, done, _ = env.step(action)
            if done and step + 1 < len(actions):
                break
        if len(hashes) == len(actions):
            matched = sum(old == new for old, new in zip(archive["rgb_sha256"], hashes, strict=True))
            print(f"{identifier} seed={archive['seed']} steps={len(actions)} salt={salt} rgb_matching_archive={matched}",
                  flush=True)
            return {"recording": identifier, "seed": archive["seed"], "actions": actions,
                    "rgb_sha256": hashes, "snapshot_sha256": snapshots,
                    "order_salt": salt, "rgb_matching_archive": matched}
    raise RuntimeError(f"Recorded actions end early on seed {archive['seed']} in all rebuilt variants")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archived = [json.loads(path.read_bytes()) for path in args.archives]
    episodes = [build_episode(row, args.out) for row in sorted(archived, key=lambda row: row["seed"])]
    manifest = args.out / "bank.json"
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps({"protocol": "rebuilt-crafter-states", "episodes": episodes}, indent=2) + "\n",
                       encoding="utf-8")
    pending.replace(manifest)


if __name__ == "__main__":
    # The stored class should be importable when another process restores the bank.
    from crafter_state_bank import main as build_main

    build_main()
