"""Result figures for the docking study.

    uv run python scripts/figures.py

Writes
    results/learning_curves.png   real-task success vs environment steps, 5 seeds per method
    results/evaluation.png             success, fuel and glide-slope violations, 100 fresh starts
    results/sac_fixes.png         SAC training return: no fix, LayerNorm, MPC demos, both
"""

import csv
import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"PPO + curriculum": "#257de0", "SAC + MPC demos": "#f47230", "MPC": "#00b894",
         "LQR balanced": "#f2a600", "PPO": "#ee7fac"}
RUNS = {"PPO + curriculum": "results/runs/ppo_curriculum_sd*",
        "PPO": "results/runs/ppo_sd*",
        "SAC + MPC demos": "results/runs/sac_demos_sd*"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path, col):
    rows = [r for r in csv.DictReader(open(path)) if r.get(col)]
    return np.array([int(r["step"]) for r in rows]), np.array([float(r[col]) for r in rows])


def learning_curves():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, pattern in RUNS.items():
        curves = [read(f"{run}/log.csv", "eval_success") for run in sorted(glob.glob(pattern))]
        grid = np.geomspace(1e4, 1.5e6, 200)
        # each seed on a common log-spaced grid, then the mean across seeds = % of seeds' evaluations docked
        on_grid = [np.interp(grid, s, 100 * v, left=np.nan, right=np.nan) for s, v in curves]
        for s, v in curves:
            ax.plot(s, 100 * v, color=COLOR[name], lw=0.8, alpha=0.25)
        med = np.nanmean(on_grid, axis=0)
        ax.plot(grid, med, color=COLOR[name], lw=2)
        last = np.where(~np.isnan(med))[0][-1]
        ax.annotate(name, (grid[last], med[last]), xytext=(6, {"PPO": -14, "SAC + MPC demos": 6}.get(name, 4)),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1e4, 4e6)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("environment steps (log scale)")
    ax.set_ylabel("docked, % of 10 evaluation starts")
    ax.set_title("Real-task docking success during training: mean of 5 seeds (thick), each seed (thin)",
                 loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig("results/learning_curves.png", dpi=150)
    plt.close(fig)


def evaluation():
    df = pd.read_csv("results/evaluation_episodes.csv")
    df["method"] = df["method"].replace({"SAC + 20 MPC demos": "SAC + MPC demos", "MPC (cone + glide slope)": "MPC"})
    per_seed = df.groupby(["method", "train_seed"]).agg(
        success=("outcome", lambda o: 100 * (o == "success").mean()),
        fuel=("fuel_cm_s", "mean"), glide=("glide_viol_%", "mean")).reset_index()
    # (label, method, training seeds to include); the last row is SAC without the seed that never docked
    rows = [("MPC", "MPC", None), ("LQR balanced", "LQR balanced", None),
            ("PPO + curriculum", "PPO + curriculum", None), ("PPO", "PPO", None),
            ("SAC + MPC demos, all 5 seeds", "SAC + MPC demos", None),
            ("SAC + MPC demos, 3 seeds that learned", "SAC + MPC demos", [0, 2, 4])]
    panels = [("success", "docked [%]", False), ("fuel", "fuel, delta-v [cm/s] (log scale)", True),
              ("glide", "steps faster than the glide slope [%]", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (col, label, log) in zip(axes, panels):
        for yi, (_, name, seeds) in zip(y, rows):
            sel = per_seed["method"] == name
            if seeds is not None:
                sel &= per_seed["train_seed"].isin(seeds)
            vals = per_seed.loc[sel, col].to_numpy()
            ax.barh(yi, vals.mean(), height=0.6, color=COLOR[name],
                    hatch="////" if seeds is not None else None, edgecolor="white", lw=0)
            if len(vals) > 1:   # learned methods: one dot per training seed
                ax.plot(vals, np.full(len(vals), yi), "o", ms=4, mfc="white", mec=INK, mew=0.8)
            ax.annotate(f"{vals.mean():.0f}", (vals.max() if not log else vals.max() * 1.15, yi),
                        xytext=(5 if not log else 0, -3), textcoords="offset points", fontsize=9, color=INK)
        if log:
            ax.set_xscale("log")
            ax.set_xlim(3, 2000)
        else:
            ax.set_xlim(0, 118)
        ax.set_xlabel(label)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows])
    fig.suptitle("100 fresh starts per policy. Bars: mean over training seeds; dots: each seed",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig("results/evaluation.png", dpi=150)
    plt.close(fig)


def sac_fixes():
    runs = {"no fix": ("no_fix", "#8a8a8a"), "critic LayerNorm": ("layernorm", "#6a4ce2"),
            "LayerNorm + MPC demos": ("layernorm_demos", "#008a17"), "MPC demos": ("demos", COLOR["SAC + MPC demos"])}
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, (tag, c) in runs.items():
        s, v = read(f"results/runs/sac_ablation/{tag}/log.csv", "train_return")
        k = 10                                       # smooth over 10 log points (10k steps)
        sm = np.convolve(v, np.ones(k) / k, mode="valid")
        ax.plot(s[k - 1:], sm, color=c, lw=2)
        dy = {"no fix": 6, "LayerNorm + MPC demos": -8}.get(name, -3)
        ax.annotate(name, (s[-1], sm[-1]), xytext=(6, dy), textcoords="offset points", fontsize=9, color=INK)
    ax.axhline(-50, color=MUTED, lw=0.8, ls=":")
    ax.text(1.02e5, -77, "out of bounds = -50 (dotted)", fontsize=8, color=MUTED)
    ax.axhline(23, color=MUTED, lw=0.8, ls=":")
    ax.text(1.02e5, 25, "docking = about +23", fontsize=8, color=MUTED)
    ax.set_xlim(0, 1.45e5)
    ax.set_ylim(-80, 35)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("training return (10k-step average)")
    ax.set_title("SAC, seed 0, same 100k steps: only the MPC demonstrations move it off the out-of-bounds floor",
                 loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig("results/sac_fixes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    evaluation()
    sac_fixes()
    print("saved results/learning_curves.png, evaluation.png, sac_fixes.png")
