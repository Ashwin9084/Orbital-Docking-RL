"""Constrained RL evaluation: PPO vs PPO + CaT (vs LQR), nominal and under the stress tests.

    uv run python scripts/constrained_eval.py              # about 20 minutes on one CPU core
    uv run python scripts/constrained_eval.py --summarise  # tables from the saved episodes

Every learned method = 5 training seeds (final agent.pt, deterministic). Per episode we record the
outcome, fuel, time, and the approach rules measured on the TRUE state every step:
    glide_%      steps over the glide-slope limit (any amount)
    glide_x      median speed / limit over the episode (1.0 = exactly at the limit)
    glide_10m_x  median speed / limit inside 10 m
    glide_1.5_%  steps more than 1.5x over the limit
    cone_%       steps outside the 30 deg cone
Nominal: 100 starts (seeds 50000+, the Gate A table's). Stress: the 8 scenarios of
stress_test.py, 10 starts each. MPC is not rerun (slow): its numbers come from the Gate A
table and results/stress.csv (0 % violations by construction).
Writes results/constrained_episodes.csv, constrained_table.csv and constrained_stress.csv.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import make_controllers  # noqa: E402
from stress_test import SCENARIOS, obs_from_state, sensed, stress_env  # noqa: E402

from rl_docking.algos.ppo import PPOAgent  # noqa: E402
from rl_docking.envs import space_dims  # noqa: E402

METHODS = {
    "PPO + curriculum": "results/runs/ppo_curriculum_sd*",
    "PPO + CaT": "results/runs/ppo_cat_sd*",
}
NOMINAL_STARTS, STRESS_STARTS = 100, 10


def load(run_dir, env):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    agent = PPOAgent(*space_dims(env), cfg, torch.device("cpu"))
    agent.load_state_dict(torch.load(run_dir / "agent.pt", map_location="cpu"))
    return agent


def episode(env, act, seed, sc):
    """Like stress_test.episode, plus the approach rules on the true state every step."""
    env.reset(seed=seed)
    base = env.unwrapped
    rng = np.random.default_rng(seed + 999)
    ratio, near, cone = [], [], []
    while True:
        _, _, term, trunc, info = env.step(act(sensed(base, sc, rng)))
        speed, along = info["speed"], max(-base.state[1], 0.0)
        r = speed / (base.glide_v0 + base.glide_c * along)       # speed / limit, also when under it
        ratio.append(r)
        if info["dist"] < 10:
            near.append(r)
        cone.append(info["costs"]["cone"])
        if term or trunc:
            break
    ratio = np.array(ratio)
    outcome = ("success" if info["success"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    return {"outcome": outcome, "fuel_cm_s": 100 * info["fuel"], "time_min": len(ratio) * base.dt / 60,
            "glide_%": 100 * (ratio > 1).mean(), "glide_x": float(np.median(ratio)),
            "glide_10m_x": float(np.median(near)) if near else np.nan,
            "glide_1.5_%": 100 * (ratio > 1.5).mean(), "cone_%": 100 * np.mean(cone)}


def run(only, out):
    torch.set_num_threads(1)
    rows = []
    jobs = []  # (method, train_seed, run_dir or None)
    for name, pat in METHODS.items():
        if only and name not in only:
            continue
        for d in sorted(glob.glob(pat)):
            jobs.append((name, int(d.split("_sd")[-1].split("_")[0]), Path(d)))
    if not only or "LQR balanced" in only:
        jobs.append(("LQR balanced", 0, None))
    for name, train_seed, run_dir in jobs:
        for sc_name, sc in {"nominal": {}, **SCENARIOS}.items():
            n = NOMINAL_STARTS if sc_name == "nominal" else STRESS_STARTS
            for i in range(n):
                seed = 50000 + i if sc_name == "nominal" else i
                env = stress_env(sc, seed)
                base = env.unwrapped
                if run_dir is None:
                    act = make_controllers(env)["LQR balanced"]
                else:
                    agent = load(run_dir, env)
                    act = (lambda ag: lambda s: ag.act(obs_from_state(base, s), deterministic=True))(agent)
                rows.append({"method": name, "train_seed": train_seed, "scenario": sc_name, "seed": seed,
                             **episode(env, act, seed, sc)})
        print(f"{name} sd{train_seed} done", flush=True)
        pd.DataFrame(rows).round(4).to_csv(out, index=False)


def summarise():
    df = pd.read_csv("results/constrained_episodes.csv")
    order = ["LQR balanced", *METHODS]
    df["docked"] = 100 * (df["outcome"] == "success")
    nom = df[df.scenario == "nominal"]
    per_seed = nom.groupby(["method", "train_seed"]).agg(
        docked=("docked", "mean"), fuel=("fuel_cm_s", "mean"), time=("time_min", "mean"),
        glide=("glide_%", "mean"), glide_x=("glide_x", "median"), glide_10m_x=("glide_10m_x", "median"),
        glide_15=("glide_1.5_%", "mean"), cone=("cone_%", "mean")).reset_index()
    fmt = lambda v: f"{v.mean():.1f} ± {v.std(ddof=0):.1f}" if len(v) > 1 else f"{v.mean():.1f}"
    table = pd.DataFrame([{"method": m, "seeds": len(g), **{c: fmt(g[c]) for c in
                           ["docked", "fuel", "time", "glide", "glide_15", "glide_x", "glide_10m_x", "cone"]}}
                          for m in order for g in [per_seed[per_seed.method == m]] if len(g)])
    table.to_csv("results/constrained_table.csv", index=False)
    stress = (df[df.scenario != "nominal"].groupby(["scenario", "method"], sort=False)
              .agg(docked=("docked", "mean"), glide_15=("glide_1.5_%", "mean"), fuel=("fuel_cm_s", "mean"))
              .round(1).reset_index())
    stress.to_csv("results/constrained_stress.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(table.to_string(index=False))
    print(stress.pivot(index="scenario", columns="method", values="docked")
          .reindex(columns=[m for m in order if m in set(stress.method)]).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="comma-separated method names (exact)")
    p.add_argument("--summarise", action="store_true")
    args = p.parse_args()
    if args.summarise:
        summarise()
    else:
        run(args.only and set(args.only.split(",")), "results/constrained_episodes.csv")
        summarise()
