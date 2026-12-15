"""Animate docking approaches side by side, one panel per controller.

    uv run python scripts/animate.py

Writes
    results/media/docking.gif     PPO, SAC, MPC and LQR from the same start (nominal world)
    results/media/nav_noise.gif   PPO vs MPC when the measured state is noisy (5 cm, 2 mm/s)

View: distance along the approach axis (along-track, the target is at 0) against the lateral
distance from that axis, sqrt(x^2 + z^2). The grey wedge is the 30 degree approach cone. Each panel
plays at its own speed (all finish together); the clock shows real time.
"""

import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import make_controllers  # noqa: E402
from stress_test import SCENARIOS, obs_from_state, sensed, stress_env  # noqa: E402
from load import load_agent  # noqa: E402

from rl_docking.envs import make_env  # noqa: E402

ENV_KWARGS = {"obs_mode": "rich", "w_vel": 0.0, "w_cost": 0.0}
CONE = np.radians(30.0)
FRAMES, FPS, HOLD = 150, 20, 30
INK, MUTED = "#191919", "#666666"
COLOR = {"PPO + curriculum": "#257de0", "SAC + MPC demos": "#f47230", "MPC": "#00b894", "LQR balanced": "#f2a600"}
RUN = {"PPO + curriculum": "results/runs/ppo_curriculum_sd0", "SAC + MPC demos": "results/runs/sac_demos_sd0"}


def fly(env, act, seed, sc=None):
    """One episode. act(sensed_state) -> action in [-1, 1]^3. Returns true states, actions, outcome."""
    env.reset(seed=seed)
    base = env.unwrapped
    rng = np.random.default_rng(seed + 999)
    states, actions = [base.state.copy()], []
    while True:
        s = sensed(base, sc, rng) if sc else base.state.copy()
        a = np.asarray(act(s), float)
        _, _, term, trunc, info = env.step(a)
        states.append(base.state.copy())
        actions.append(a)
        if term or trunc:
            break
    outcome = "docked" if info["success"] else "crashed" if info["crash"] else \
        "out of bounds" if info["out_of_bounds"] else "timed out"
    return np.array(states), np.array(actions), outcome, base.dt, base.u_max


def controllers(env, sc=None):
    base = env.unwrapped
    ctrls = make_controllers(env)
    out = {}
    for name, pattern in RUN.items():
        _, agent = load_agent(Path(sorted(glob.glob(pattern))[-1]), env)
        out[name] = (lambda ag: lambda s: ag.act(obs_from_state(base, s), deterministic=True))(agent)
    out["MPC"] = ctrls["MPC (cone + glide slope)"]
    out["LQR balanced"] = ctrls["LQR balanced"]
    return out


def animate(runs, title, path, xmax):
    n = len(runs)
    cols = 2 if n > 2 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 3.6 * rows), squeeze=False)
    ymax = 0.75 * xmax * np.tan(CONE)
    artists = []
    for ax, (name, (st, ac, outcome, dt, u_max)) in zip(axes.flat, runs.items()):
        along = -st[:, 1]                                   # metres behind the target
        lat = np.hypot(st[:, 0], st[:, 2])                  # distance from the approach axis
        xs = np.array([0, xmax])
        ax.fill_between(xs, 0, np.tan(CONE) * xs, color=INK, alpha=0.05, lw=0)
        ax.plot(xs, np.tan(CONE) * xs, ":", color=MUTED, lw=0.8)
        ax.plot(0, 0, "*", color=INK, ms=13)
        ax.plot(along, lat, color=COLOR[name], lw=1, alpha=0.25)      # full path, faint
        trail, = ax.plot([], [], color=COLOR[name], lw=2)
        dot, = ax.plot([], [], "o", color=COLOR[name], ms=9, mec="white", mew=2)
        txt = ax.text(0.98, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=9,
                      family="monospace", color=INK, bbox=dict(fc="white", ec="0.85", alpha=0.95))
        ax.set_title(name, fontsize=11, color=INK, loc="left")
        ax.set_xlim(xmax, -0.03 * xmax)                     # chaser flies right to left, towards the star
        ax.set_ylim(-0.03 * ymax, ymax)
        ax.set_xlabel("distance behind the target along the approach axis [m]", fontsize=8, color=MUTED)
        ax.set_ylabel("off-axis distance [m]", fontsize=8, color=MUTED)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        artists.append((st, ac, outcome, dt, u_max, along, lat, trail, dot, txt))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()

    def update(f):
        frac = min(f / (FRAMES - 1), 1.0)
        out = []
        for st, ac, outcome, dt, u_max, along, lat, trail, dot, txt in artists:
            k = int(round(frac * len(ac)))
            trail.set_data(along[: k + 1], lat[: k + 1])
            dot.set_data([along[k]], [lat[k]])
            fuel = 100 * np.linalg.norm(ac[:k] * u_max, axis=1).sum() * dt
            speed = 100 * np.linalg.norm(st[k, 3:])
            status = outcome.upper() if k >= len(ac) else ""
            txt.set_text(f"t {k * dt / 60:5.1f} min  fuel {fuel:5.0f} cm/s\n"
                         f"range {np.linalg.norm(st[k, :3]):6.1f} m  speed {speed:5.1f} cm/s\n{status:>32s}")
            out += [trail, dot, txt]
        return out

    anim = FuncAnimation(fig, update, frames=FRAMES + HOLD, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=80)
    plt.close(fig)
    print("saved", path, f"{path.stat().st_size / 1e6:.1f} MB")


def main():
    # 1. nominal world: a long approach (start ~80 m away) flown by all four controllers
    env = make_env("CWDocking-v0", **ENV_KWARGS)
    seed = next(s for s in range(50000, 50100)
                if 75 < np.linalg.norm((env.reset(seed=s), env.unwrapped.state[:3])[1]) < 90)
    runs = {name: fly(env, act, seed) for name, act in controllers(env).items()}
    for name, r in runs.items():
        print(f"{name:18s} {r[2]:10s} {len(r[1]) * r[3] / 60:5.1f} min")
    animate(runs, "Docking from the same start: learned policies (top) vs classical controllers (bottom)",
            Path("results/media/docking.gif"), xmax=95)

    # 2. noisy navigation: the controller sees the state with 5 cm / 2 mm/s noise
    sc = SCENARIOS["nav noise 5 cm, 2 mm/s"]
    env = stress_env(sc, 0)
    ctrls = controllers(env, sc)
    runs = {name: fly(env, ctrls[name], 0, sc) for name in ["PPO + curriculum", "MPC"]}
    for name, r in runs.items():
        print(f"{name:18s} {r[2]:10s} {len(r[1]) * r[3] / 60:5.1f} min")
    far = max(np.max(-r[0][:, 1]) for r in runs.values())
    animate(runs, "Noisy navigation (5 cm, 2 mm/s): MPC's hard constraints become infeasible and it drifts away",
            Path("results/media/nav_noise.gif"), xmax=1.05 * far)


if __name__ == "__main__":
    main()
