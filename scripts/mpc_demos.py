"""Record MPC docking episodes as demonstrations for SAC's replay buffer.

    uv run python scripts/mpc_demos.py --episodes 20

Flies the MPC baseline (cone + glide slope, from benchmark.py) through the docking env and
saves every transition (obs, action, reward, next_obs, done) exactly as SAC would have stored
it. SAC loads the file with `demo_path: results/mpc_demos.npz` in its config.

The env settings must match the SAC run (obs_mode, reward weights), or the demos describe a
different task: pass them with --env-kwargs, default = the setup the agents were trained with.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import make_controllers  # noqa: E402

from rl_docking.envs import make_env  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=20000, help="first start; evaluation uses 10000+")
    p.add_argument("--env-kwargs", default='{"obs_mode": "rich", "w_vel": 0.0, "w_cost": 0.0}')
    p.add_argument("--out", default="results/mpc_demos.npz")
    args = p.parse_args()

    env = make_env("CWDocking-v0", **json.loads(args.env_kwargs))
    base = env.unwrapped
    mpc = make_controllers(env)["MPC (cone + glide slope)"]   # restarts its clock when steps == 0

    data = {k: [] for k in ("obs", "action", "reward", "next_obs", "done")}
    for ep in range(args.episodes):
        t0 = time.perf_counter()
        obs, _ = env.reset(seed=args.seed + ep)
        ret = 0.0
        while True:
            action = mpc(base.state)                     # MPC sees the true state, acts in [-1, 1]^3
            next_obs, reward, terminated, truncated, info = env.step(action)
            # done = terminated only, the same rule SAC's training loop uses
            for k, v in zip(data, (obs, action, reward, next_obs, float(terminated))):
                data[k].append(v)
            ret += reward
            obs = next_obs
            if terminated or truncated:
                break
        outcome = "success" if info["success"] else "crash" if info["crash"] else "other"
        print(f"episode {ep:2d}  {outcome:7s}  return {ret:6.1f}  steps {base.steps:3d}  "
              f"{time.perf_counter() - t0:5.1f} s", flush=True)

    arrays = {k: np.asarray(v, np.float32) for k, v in data.items()}
    np.savez(args.out, **arrays)
    print(f"saved {len(arrays['reward'])} transitions to {args.out}")


if __name__ == "__main__":
    main()
