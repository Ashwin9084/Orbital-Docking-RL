"""Sanity check: Stable-Baselines3 PPO on the same docking task, with the same settings as our PPO.

    uv run python scripts/sb3_check.py --seed 0            # train 1.5M steps, then evaluate
    uv run python scripts/sb3_check.py --summarise          # table over the seeds trained so far

If a well-tested library reaches the same success, fuel and violations as our own PPO, our
implementation is not what limits the results. Hyperparameters copy configs/ppo_docking.yaml
(8 envs x 1024 steps, 10 epochs, 32 minibatches, 2 x 64 tanh MLP, gamma 0.995, lambda 0.95,
lr 3e-4 annealed, clip 0.2, no entropy bonus). Evaluation: the final policy, deterministic, on the
same 100 starts (50000+) as scripts/evaluate_all.py.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import run_episode  # noqa: E402

import rl_docking  # noqa: E402,F401  (registers CWDocking-v0)
from rl_docking.envs import make_env  # noqa: E402

ENV_KWARGS = {"obs_mode": "rich", "w_vel": 0.0, "w_cost": 0.0}
OUT_DIR, CSV = Path("runs/sb3"), Path("results/sb3_check.csv")


def train(seed, total_steps):
    envs = make_vec_env(lambda: make_env("CWDocking-v0", **ENV_KWARGS), n_envs=8, seed=seed)
    model = PPO(
        "MlpPolicy", envs, n_steps=1024, batch_size=8 * 1024 // 32, n_epochs=10,
        gamma=0.995, gae_lambda=0.95, learning_rate=lambda progress: 3e-4 * progress,  # linear anneal
        clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True,
        policy_kwargs={"net_arch": [64, 64], "activation_fn": nn.Tanh}, seed=seed, device="cpu", verbose=0,
    )
    model.learn(total_timesteps=total_steps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(OUT_DIR / f"ppo_sd{seed}")
    return model


def evaluate(model, seed, n=100):
    env = make_env("CWDocking-v0", **ENV_KWARGS)
    base = env.unwrapped
    act = lambda s: model.predict(base._obs(), deterministic=True)[0]
    rows = [run_episode(env, act, 50000 + i) | {"train_seed": seed} for i in range(n)]
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_500_000)
    p.add_argument("--summarise", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)

    if not args.summarise:
        df = evaluate(train(args.seed, args.steps), args.seed)
        print(f"SB3 PPO seed {args.seed}: {100 * (df.outcome == 'success').mean():.0f} % docked, "
              f"fuel {df.fuel_cm_s.mean():.0f} cm/s", flush=True)
        df.round(4).to_csv(OUT_DIR / f"eval_sd{args.seed}.csv", index=False)

    df = pd.concat([pd.read_csv(f) for f in sorted(OUT_DIR.glob("eval_sd*.csv"))])
    per_seed = df.groupby("train_seed").agg(
        success=("outcome", lambda o: 100 * (o == "success").mean()),
        crash=("outcome", lambda o: 100 * (o == "crash").mean()),
        fuel=("fuel_cm_s", "mean"), time=("time_min", "mean"),
        cone=("cone_viol_%", "mean"), glide=("glide_viol_%", "mean"))
    per_seed.round(2).to_csv(CSV)
    print(per_seed.round(1).to_string())
    print("mean over seeds:", per_seed.mean().round(1).to_dict())


if __name__ == "__main__":
    main()
