"""Classical baselines flown through the docking env: the bar the RL agents have to reach.

    uv run python scripts/benchmark.py [--episodes 10]

Every controller sees the same random starts (seeds 0..N-1) and is judged by the env alone
(its success / crash / out-of-bounds rules, its reward and its costs). Controllers act on
the TRUE state env.unwrapped.state; RL agents will act on the normalised observation.
Writes results/baselines.csv (per episode) and prints the summary.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rl_docking.controllers import LQRController, MPCController, bryson
from rl_docking.cw_dynamics import orbital_period
from rl_docking.envs import make_env


def run_episode(env, act, seed):
    """act(true_state) -> action in [-1, 1]^3. Returns one row of metrics."""
    env.reset(seed=seed)
    base = env.unwrapped
    start = float(np.linalg.norm(base.state[:3]))
    ret, cone, glide, steps = 0.0, 0.0, 0.0, 0
    while True:
        _, r, term, trunc, info = env.step(act(base.state))
        ret += r
        cone += info["costs"]["cone"]
        glide += info["costs"]["glide"]
        steps += 1
        if term or trunc:
            break
    outcome = ("success" if info["success"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    return {"seed": seed, "start_m": start, "outcome": outcome, "return": ret,
            "fuel_cm_s": 100 * info["fuel"], "time_min": steps * base.dt / 60,
            "cone_viol_%": 100 * cone / steps, "glide_viol_%": 100 * glide / steps}


def make_controllers(env):
    base = env.unwrapped
    dyn, u_max = base.dyn, base.u_max
    rng = np.random.default_rng(0)

    def lqr(*w):
        K = LQRController(dyn, *bryson(*w)).K
        return lambda s: np.clip(-K @ s / u_max, -1, 1).astype(np.float32)

    n_half = int(0.5 * orbital_period(dyn.n) / dyn.dt)  # MPC deadline: half an orbit
    mpc = MPCController(dyn, n_half, u_max, cache=True)

    def mpc_act(s):
        if base.steps == 0:  # new episode: restart the deadline clock
            mpc.reset()
        return np.clip(mpc(s) / u_max, -1, 1).astype(np.float32)

    return {
        "no thrust": lambda s: np.zeros(3, np.float32),
        "random": lambda s: rng.uniform(-1, 1, 3).astype(np.float32),
        "LQR aggressive": lqr(1, 0.1, 0.01),
        "LQR balanced": lqr(10, 0.1, 0.01),
        "LQR fuel saver": lqr(100, 1, 1e-4),
        "MPC (cone + glide slope)": mpc_act,
    }


def summarise(df):
    g = df.groupby("controller", sort=False)
    out = pd.DataFrame({
        "success_%": g["outcome"].apply(lambda o: 100 * (o == "success").mean()),
        "crash_%": g["outcome"].apply(lambda o: 100 * (o == "crash").mean()),
        "oob_%": g["outcome"].apply(lambda o: 100 * (o == "out_of_bounds").mean()),
        "timeout_%": g["outcome"].apply(lambda o: 100 * (o == "timeout").mean()),
        "return": g["return"].mean(),
        "return_std": g["return"].std(),
        "fuel_cm_s": g["fuel_cm_s"].mean(),
        "time_min": g["time_min"].mean(),
        "cone_viol_%": g["cone_viol_%"].mean(),
        "glide_viol_%": g["glide_viol_%"].mean(),
    })
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--env-kwargs", default="{}", help='env options as JSON, e.g. \'{"w_vel": 0, "w_cost": 0}\'')
    p.add_argument("--out", default="results/baselines.csv")
    args = p.parse_args()
    env = make_env("CWDocking-v0", **json.loads(args.env_kwargs))
    rows = []
    for name, act in make_controllers(env).items():
        t0 = time.perf_counter()
        for seed in range(args.episodes):
            rows.append({"controller": name, **run_episode(env, act, seed)})
        print(f"{name:26s} done in {time.perf_counter() - t0:6.1f} s", flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.round(4).to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print(summarise(df).round(2).to_string())
    print(f"saved {args.out}")
