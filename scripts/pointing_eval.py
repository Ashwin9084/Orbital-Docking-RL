"""Does the rotation representation matter? PPO on Pointing-v0 with three observations.

    uv run python scripts/pointing_eval.py            # static target
    uv run python scripts/pointing_eval.py --moving   # tumbling target (target_spin 0.02)

Every trained agent (results/runs/pointing_<mode>_sd<k>) and the PD baseline fly the same 100
starts (seeds 10000..10099, never seen in training). Writes
    results/pointing_episodes.csv   one row per (method, seed, start)
    results/pointing_table.csv      mean per method (and the spread over training seeds)
    results/pointing_curves.png     evaluation return during training, per mode
Also splits the raw-quaternion agents' results by the sign of the starting quaternion (w > 0 vs
w < 0): a policy that only learned one sign fails on the other half of the starts.
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from load import load_agent  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402
from rl_docking.pointing_baseline import pd_action  # noqa: E402

MODES = ["quat", "canonical", "6d"]
N_STARTS, SEED0 = 100, 10_000
COLOR = {"quat": "#f47230", "canonical": "#257de0", "6d": "#00b894"}
INK, MUTED = "#191919", "#666666"


def episode(env, act, seed):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    w0 = float(base.q[0] * base.q_target[0] + base.q[1:] @ base.q_target[1:])  # w of the error quat
    ret, held, first = 0.0, 0, None
    for t in range(base.max_steps):
        obs, r, term, trunc, info = env.step(act(obs))
        ret += r
        held += info["success"]
        if info["success"] and first is None:
            first = t + 1
        if term or trunc:
            break
    return {"return": ret, "held_frac": held / base.max_steps, "success_end": bool(info["success"]),
            "first_hold": first if first is not None else np.nan, "final_err_deg": info["err_deg"],
            "start_w_sign": "w>0" if w0 > 0 else "w<0"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--moving", action="store_true")
    moving = p.parse_args().moving
    kw = {"target_spin": 0.02} if moving else {}
    modes = ["canonical", "6d"] if moving else MODES
    pre = "moving_" if moving else ""
    out = "results/pointing_moving" if moving else "results/pointing"
    rows = []
    for mode in modes:
        env = make_env("Pointing-v0", obs_mode=mode, **kw)
        for run in sorted(glob.glob(f"results/runs/pointing_{pre}{mode}_sd*")):
            sd = int(run.split("_sd")[1].split("_")[0])
            _, agent = load_agent(Path(run), env)
            for k in range(N_STARTS):
                rows.append({"method": f"PPO {mode}", "train_seed": sd, "start": k,
                             **episode(env, lambda o: agent.act(o, deterministic=True), SEED0 + k)})
            print("done", mode, sd)
    env = make_env("Pointing-v0", obs_mode="canonical", **kw)
    for k in range(N_STARTS):
        rows.append({"method": "PD controller", "train_seed": 0, "start": k,
                     **episode(env, lambda o: pd_action(o, "canonical"), SEED0 + k)})
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv(f"{out}_episodes.csv", index=False)

    per_seed = df.groupby(["method", "train_seed"]).agg(
        ret=("return", "mean"), held=("held_frac", "mean"), success=("success_end", "mean"),
        first=("first_hold", "median")).reset_index()
    fmt = lambda s: f"{s.mean():.2f} ± {s.std(ddof=0):.2f}" if len(s) > 1 else f"{s.mean():.2f}"
    table = per_seed.groupby("method").agg(
        seeds=("train_seed", "count"),
        seeds_learned=("success", lambda s: int((s > 0.9).sum())),
        return_=("ret", fmt), held_pct=("held", lambda s: fmt(100 * s)),
        success_end_pct=("success", lambda s: fmt(100 * s)), first_hold_step=("first", fmt))
    table.to_csv(f"{out}_table.csv")
    print(table.to_string())
    print("\nper seed:\n", per_seed.round(3).to_string(index=False))

    if moving:
        plot_curves(df, modes, pre, out, "PPO pointing at a tumbling target (up to 0.02 rad/s)")
        return
    q = df[df.method == "PPO quat"]
    split = q.groupby(["train_seed", "start_w_sign"]).success_end.mean().unstack().mul(100).round(0)
    print("\nraw quaternion: % still holding at the end, by the sign of the starting error quaternion\n",
          split.to_string())
    split.to_csv("results/pointing_quat_sign_split.csv")

    plot_curves(df, modes, pre, out, "PPO pointing: the same task seen through three rotation representations")


def plot_curves(df, modes, pre, out, title):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    pd_ret = df[df.method == "PD controller"]["return"].mean()
    for mode in modes:
        for i, run in enumerate(sorted(glob.glob(f"results/runs/pointing_{pre}{mode}_sd*"))):
            log = pd.read_csv(Path(run) / "log.csv").dropna(subset=["eval_return"])
            ax.plot(log.step / 1e6, log.eval_return, color=COLOR[mode], lw=1.3, alpha=0.8,
                    label=f"{mode} (5 seeds)" if i == 0 else None)
    ax.axhline(pd_ret, color=INK, ls="--", lw=1)
    ax.text(0.98, pd_ret - 1.4, "PD controller", fontsize=9, color=INK, ha="right")
    ax.set_xlabel("environment steps [millions]", fontsize=9, color=MUTED)
    ax.set_ylabel("evaluation return (20 starts)", fontsize=9, color=MUTED)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{out}_curves.png", dpi=120)
    print(f"saved {out}_curves.png")


if __name__ == "__main__":
    main()
