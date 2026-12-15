"""Full comparison: LQR, MPC, PPO and SAC on the same 100 fresh starts, 5 seeds per learned method.

    uv run python scripts/evaluate_all.py --episodes 100
    uv run python scripts/evaluate_all.py --only learned     # skip the (slow) MPC
    uv run python scripts/evaluate_all.py --summarise        # just rebuild the table from the CSV

Learned policies: the FINAL checkpoint (agent.pt) of each run, deterministic actions. Not
agent_best.pt: it was picked on the 10 evaluation starts during training, which would flatter it.
Starts 50000+ are used by neither training evaluation (10000+) nor the MPC demos (20000+).

Writes results/evaluation_episodes.csv (one row per episode) and results/evaluation_table.csv
(mean +- std over seeds for the learned methods).
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import make_controllers, run_episode  # noqa: E402
from load import load_agent  # noqa: E402

from rl_docking.envs import make_env  # noqa: E402

ENV_KWARGS = {"obs_mode": "rich", "w_vel": 0.0, "w_cost": 0.0}
FIRST_SEED = 50000
METHODS = {   # method name -> run-folder pattern (one folder per training seed)
    "PPO + curriculum": "results/runs/ppo_curriculum_sd*",
    "PPO": "results/runs/ppo_sd*",
    "SAC + 20 MPC demos": "results/runs/sac_demos_sd*",
}
EPISODES_CSV, TABLE_CSV = "results/evaluation_episodes.csv", "results/evaluation_table.csv"


def evaluate(env, act, method, train_seed, n):
    rows = [run_episode(env, act, FIRST_SEED + i) for i in range(n)]
    for r in rows:
        r.update(method=method, train_seed=train_seed)
    print(f"{method:22s} seed {train_seed}: {100 * np.mean([r['outcome'] == 'success' for r in rows]):5.1f} % docked",
          flush=True)
    return rows


def summarise(df):
    # 1. per (method, training seed): rates over the 100 starts, means over the episodes
    per_seed = df.groupby(["method", "train_seed"], sort=False).agg(
        success=("outcome", lambda o: 100 * (o == "success").mean()),
        crash=("outcome", lambda o: 100 * (o == "crash").mean()),
        fuel=("fuel_cm_s", "mean"), time=("time_min", "mean"),
        cone=("cone_viol_%", "mean"), glide=("glide_viol_%", "mean"))
    # 2. across training seeds: mean +- std (baselines have one "seed", so std is 0)
    g = per_seed.groupby("method", sort=False)
    fmt = lambda m, s: f"{m:.1f} ± {s:.1f}"
    table = pd.DataFrame({col: [fmt(a, b) for a, b in zip(g[col].mean(), g[col].std(ddof=0))]
                          for col in per_seed.columns}, index=g.mean().index)
    table.insert(0, "seeds", g.size())
    table.columns = ["seeds", "success_%", "crash_%", "fuel_cm_s", "time_min", "cone_viol_%", "glide_viol_%"]
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--only", choices=["learned", "baselines"], default=None)
    p.add_argument("--summarise", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)

    if not args.summarise:
        env = make_env("CWDocking-v0", **ENV_KWARGS)
        base = env.unwrapped
        rows = []
        if args.only != "learned":
            ctrls = make_controllers(env)
            for name in ["LQR balanced", "MPC (cone + glide slope)"]:
                rows += evaluate(env, ctrls[name], name, 0, args.episodes)
        if args.only != "baselines":
            for method, pattern in METHODS.items():
                for run in sorted(glob.glob(pattern)):
                    _, agent = load_agent(Path(run), env)
                    seed = int(run.split("_sd")[1].split("_")[0])
                    # run_episode passes the true state; the agent acts on the env's observation of it
                    act = lambda s, ag=agent: ag.act(base._obs(), deterministic=True)
                    rows += evaluate(env, act, method, seed, args.episodes)
        new = pd.DataFrame(rows)
        if Path(EPISODES_CSV).exists():   # merge with rows from the other --only half
            old = pd.read_csv(EPISODES_CSV)
            new = pd.concat([old[~old["method"].isin(new["method"].unique())], new])
        new.round(4).to_csv(EPISODES_CSV, index=False)

    table = summarise(pd.read_csv(EPISODES_CSV))
    table.to_csv(TABLE_CSV)
    pd.set_option("display.width", 200)
    print(table.to_string())
    print(f"saved {TABLE_CSV}")


if __name__ == "__main__":
    main()
