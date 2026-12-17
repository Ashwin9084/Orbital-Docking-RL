"""Animate the pointing task, several controllers from the same start.

    uv run python scripts/pointing_animate.py            # static target
    uv run python scripts/pointing_animate.py --moving   # tumbling target

Top: each controller's spacecraft (a coloured box; the thick arrow is its camera or docking-port
axis) and the goal: a grey dashed copy of the box in the target orientation (it turns when the
target tumbles). Holding = the coloured box sits exactly on the grey one, roll included.
Bottom: pointing error over time for all of them; the green band is "holding" (under 2 degrees).
The error is the FULL orientation error, roll about the arrow included: an arrow pointing at the
target with the box rolled 140 degrees still counts as 140 degrees off.
"""

import argparse
import glob
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, str(Path(__file__).parent))
from load import load_agent  # noqa: E402

from rl_docking import attitude as att  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402
from rl_docking.pointing_baseline import pd_action  # noqa: E402

INK, MUTED, GREEN = "#191919", "#666666", "#00b894"
BOX = np.array([[x, y, z] for x in (-1, 1) for y in (-0.6, 0.6) for z in (-0.4, 0.4)])
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(BOX[i] != BOX[j]) == 1]


def fly(env, act, seed):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    qs, qts, errs, holds = [base.q.copy()], [base.q_target.copy()], [], []
    errs.append(np.degrees(att.attitude_error_angle(base.q_target, base.q)))
    for _ in range(base.max_steps):
        obs, _, term, trunc, info = env.step(act(obs))
        qs.append(base.q.copy())
        qts.append(base.q_target.copy())
        errs.append(info["err_deg"])
        holds.append(info["success"])
        if term or trunc:
            break
    return np.array(qs), np.array(qts), np.array(errs), np.array(holds)


def run_dir(tag, seed):
    return Path(f"results/runs/pointing_{tag}_sd{seed}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--moving", action="store_true")
    p.add_argument("--start", type=int, default=None, help="reset seed (default: a start ~160 deg off)")
    args = p.parse_args()
    kw = {"target_spin": 0.02} if args.moving else {}

    if args.moving:
        ctrls = [("PD controller", "canonical", None, "#191919"),
                 ("PPO canonical", "canonical", ("moving_canonical", 0), "#257de0"),
                 ("PPO 6d", "6d", ("moving_6d", 0), "#00b894")]
    else:
        ctrls = [("PD controller", "canonical", None, "#191919"),
                 ("PPO raw quaternion (a seed that never learned to hold)", "quat", ("quat", 1), "#f47230"),
                 ("PPO canonical", "canonical", ("canonical", 0), "#257de0"),
                 ("PPO 6d", "6d", ("6d", 0), "#00b894")]

    probe = make_env("Pointing-v0", obs_mode="canonical", **kw)
    seed = args.start
    if seed is None:   # a hard start: the target is almost behind us
        # matplotlib's default 3D camera looks along this direction (elev 30, azim -60)
        view = np.array([np.cos(np.radians(30)) * np.cos(np.radians(-60)),
                         np.cos(np.radians(30)) * np.sin(np.radians(-60)), np.sin(np.radians(30))])

        def good(s):
            probe.reset(seed=s)
            b = probe.unwrapped
            far = att.attitude_error_angle(b.q_target, b.q) > np.radians(160)
            # the goal's arrow should lie across the view, not point at the camera
            side_on = not args.moving or abs(att.quat_to_matrix(b.q_target)[:, 0] @ view) < 0.3
            return far and side_on
        seed = next(s for s in range(20_000, 22_000) if good(s))

    runs = []
    for name, mode, rd, color in ctrls:
        env = make_env("Pointing-v0", obs_mode=mode, **kw)
        if rd is None:
            act = (lambda m: lambda o: pd_action(o, m))(mode)
        else:
            _, agent = load_agent(run_dir(*rd), env)
            act = (lambda ag: lambda o: ag.act(o, deterministic=True))(agent)
        runs.append((name, color) + fly(env, act, seed))
        r = runs[-1]
        print(f"{name:55s} held {r[5].sum():3d}/200  final error {r[4][-1]:5.1f} deg")

    n = len(runs)
    fig = plt.figure(figsize=(3.3 * n, 5.6))
    gs = fig.add_gridspec(2, n, height_ratios=[1.1, 1], hspace=0.05)
    axes3 = [fig.add_subplot(gs[0, k], projection="3d") for k in range(n)]
    axe = fig.add_subplot(gs[1, :])
    T = len(runs[0][4])
    t = np.arange(T)

    axe.axhspan(0, 2, color=GREEN, alpha=0.15, lw=0)
    axe.text(2, 0.35, "holding: under 2 deg and turning with the target", ha="left", fontsize=8, color="#00805f")
    traces = []
    for name, color, qs, qts, errs, holds in runs:
        axe.plot(t, errs, color=color, lw=1, alpha=0.2)
        tr, = axe.plot([], [], color=color, lw=2, label=name)
        traces.append(tr)
    axe.set_yscale("symlog", linthresh=2)
    axe.set_ylim(0, 200)
    axe.set_yticks([0, 2, 10, 45, 180])
    axe.set_yticklabels(["0", "2", "10", "45", "180"])
    axe.set_xlim(0, T - 1)
    axe.set_xlabel("time [s]", fontsize=9, color=MUTED)
    axe.set_ylabel("pointing error [deg]", fontsize=9, color=MUTED)
    axe.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(runs))
    axe.grid(alpha=0.2)
    for s in ("top", "right"):
        axe.spines[s].set_visible(False)

    artists = []
    for ax, (name, color, *_rest) in zip(axes3, runs):
        for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setter(-1.5, 1.5)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(name.split(" (")[0], fontsize=9, color=color)
        edges = [ax.plot([], [], [], color=color, lw=1.2)[0] for _ in EDGES]
        arrow, = ax.plot([], [], [], color=color, lw=3.5)
        # the goal: a grey "ghost" of the spacecraft in the target orientation (drawn first, behind)
        tgt = [ax.plot([], [], [], color="#b0b0b0", lw=1.0, ls="--")[0] for _ in EDGES]
        tgt += [ax.plot([], [], [], color="#b0b0b0", lw=3.0, alpha=0.8)[0]]
        tgt_label = ax.text(0, 0, 0, "goal", fontsize=7, color=MUTED)
        status = ax.text2D(0.5, -0.02, "", transform=ax.transAxes, ha="center", fontsize=8, color=INK)
        artists.append((edges, arrow, tgt, tgt_label, status))
    title = "Pointing: turn to face the target and hold" + (" (the target tumbles)" if args.moving else "")
    fig.suptitle(title, fontsize=11, color=INK, y=0.985)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.17, wspace=0.0)

    stride = 2
    frames = list(range(0, T, stride)) + [T - 1] * 12

    def update(k):
        out = []
        for (name, color, qs, qts, errs, holds), (edges, arrow, tgt, tgt_label, status), tr in zip(runs, artists, traces):
            R, Rt = att.quat_to_matrix(qs[k]), att.quat_to_matrix(qts[k])
            P = BOX @ R.T
            for ln, (i, j) in zip(edges, EDGES):
                ln.set_data([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]])
                ln.set_3d_properties([P[i, 2], P[j, 2]])
            tip = R @ np.array([1.6, 0, 0])
            arrow.set_data([0, tip[0]], [0, tip[1]])
            arrow.set_3d_properties([0, tip[2]])
            G = BOX @ Rt.T                                     # ghost box in the target orientation
            for ln, (i, j) in zip(tgt[:-1], EDGES):
                ln.set_data([G[i, 0], G[j, 0]], [G[i, 1], G[j, 1]])
                ln.set_3d_properties([G[i, 2], G[j, 2]])
            gtip = Rt @ np.array([1.6, 0, 0])
            tgt[-1].set_data([0, gtip[0]], [0, gtip[1]])
            tgt[-1].set_3d_properties([0, gtip[2]])
            tx = Rt[:, 0] * 1.8
            tgt_label.set_position((tx[0], tx[1]))
            tgt_label.set_3d_properties(tx[2], None)
            hold_now = k > 0 and holds[k - 1]
            status.set_text(f"error {errs[k]:5.1f} deg" + ("  HOLDING" if hold_now else ""))
            tr.set_data(t[: k + 1], errs[: k + 1])
            out += edges + [arrow, status, tr] + tgt
        return out

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = Path("results/media") / ("pointing_moving.gif" if args.moving else "pointing.gif")
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=15), dpi=65)
    plt.close(fig)
    print("saved", path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
