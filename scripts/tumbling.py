"""A tumbling rigid body with quaternions.

    uv run python scripts/tumbling.py

Writes
    results/tumbling_conservation.png       momentum and energy stay constant while the body tumbles
    results/tumbling_intermediate_axis.png  spins about the three principal axes: only the middle one flips
    results/media/tumbling_flip.gif         a T-handle spun about its middle axis (Dzhanibekov effect)

The body is a box with principal inertias I = [1, 2, 3] (x smallest, y middle, z largest).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl_docking import attitude as att  # noqa: E402

I = np.array([1.0, 2.0, 3.0])
DT = 0.01
AXES = ["x (smallest I)", "y (middle I)", "z (largest I)"]
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED = "#191919", "#666666"
OUT = Path("results")


def tidy(ax):
    ax.grid(alpha=0.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def conservation():
    """A random tumble: plot omega in the body frame (changes) and H, T (do not)."""
    q0 = att.quat_from_axis_angle([1, 2, 3], 0.7)
    w0 = np.array([0.4, 1.0, 0.3])
    qs, ws = att.propagate(q0, w0, I, DT, 6000)
    t = np.arange(len(ws)) * DT
    H = np.array([att.angular_momentum_inertial(q, w, I) for q, w in zip(qs, ws)])
    T = np.array([att.rotational_energy(w, I) for w in ws])

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for k in range(3):
        axes[0].plot(t, ws[:, k], color=COLORS[k], lw=1.5, label=f"omega {'xyz'[k]}")
        axes[1].plot(t, H[:, k], color=COLORS[k], lw=1.5, label=f"H {'xyz'[k]}")
    axes[0].set_title("angular velocity in the body frame: keeps changing", loc="left", fontsize=10)
    axes[1].set_title("angular momentum in the inertial frame: constant", loc="left", fontsize=10)
    axes[2].semilogy(t[1:], np.abs(T[1:] - T[0]) / T[0] + 1e-17, color=INK, lw=1, label="energy")
    axes[2].semilogy(t[1:], np.linalg.norm(H[1:] - H[0], axis=1) / np.linalg.norm(H[0]) + 1e-17,
                     color=MUTED, lw=1, label="momentum")
    axes[2].set_ylim(1e-16, 1e-6)
    axes[2].set_title("relative drift (numerical error, RK4, dt = 0.01 s)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("time [s]", fontsize=9, color=MUTED)
        ax.legend(fontsize=8, frameon=False, loc="upper right" if ax is axes[2] else "best")
        tidy(ax)
    axes[0].set_ylabel("rad/s", fontsize=9, color=MUTED)
    axes[1].set_ylabel("kg m^2/s (I in kg m^2)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "tumbling_conservation.png", dpi=120)
    plt.close(fig)
    print("energy drift", np.max(np.abs(T - T[0])) / T[0], " momentum drift",
          np.max(np.linalg.norm(H - H[0], axis=1)) / np.linalg.norm(H[0]))


def intermediate_axis():
    """Spin at 1 rad/s about each principal axis, with a 0.001 rad/s nudge on the other two."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), sharey=True)
    for k, ax in enumerate(axes):
        w0 = np.full(3, 1e-3)
        w0[k] = 1.0
        _, ws = att.propagate(att.IDENTITY, w0, I, DT, 4000)
        t = np.arange(len(ws)) * DT
        for j in range(3):
            ax.plot(t, ws[:, j], color=COLORS[j], lw=2 if j == k else 1, label=f"omega {'xyz'[j]}")
        ax.set_title(f"spin about {AXES[k]}: {'FLIPS' if ws[:, k].min() < 0 else 'stable'}",
                     loc="left", fontsize=10)
        ax.set_xlabel("time [s]", fontsize=9, color=MUTED)
        tidy(ax)
    axes[0].set_ylabel("angular velocity, body frame [rad/s]", fontsize=9, color=MUTED)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Intermediate axis theorem: a tiny wobble grows only for the middle axis", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "tumbling_intermediate_axis.png", dpi=120)
    plt.close(fig)


def t_handle_points():
    """A T-handle (like Dzhanibekov's wing nut) as line segments in the body frame.

    Stem along y (the spin axis, middle I), crossbar along x. Only the picture is a T; the dynamics
    use the inertias I above.
    """
    return [np.array([[-1.0, 0, 0], [1.0, 0, 0]]),         # crossbar
            np.array([[0, 0, 0], [0, 1.4, 0]]),              # stem (the spin axis)
            np.array([[0.9, 0, -0.15], [0.9, 0, 0.15]]),     # small marks so you can see it turn
            np.array([[-0.9, 0, -0.15], [-0.9, 0, 0.15]])]


def flip_gif():
    w0 = np.array([1e-3, 4.0, 1e-3])                         # fast spin about the middle axis
    qs, ws = att.propagate(att.IDENTITY, w0, I, 0.005, 3000)  # 15 s
    stride = 15
    frames = range(0, len(qs), stride)
    segs = t_handle_points()

    fig = plt.figure(figsize=(9, 4.2))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    t = np.arange(len(qs)) * 0.005
    stem_dir = np.array([att.quat_rotate(q, [0, 1, 0])[1] for q in qs])   # inertial y of the stem
    ax2.plot(t, stem_dir, color=MUTED, lw=1, alpha=0.4)
    trace, = ax2.plot([], [], color=COLORS[1], lw=2)
    dot, = ax2.plot([], [], "o", color=COLORS[1])
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_xlabel("time [s]", fontsize=9, color=MUTED)
    ax2.set_ylabel("stem direction (inertial y component)", fontsize=9, color=MUTED)
    ax2.set_title("+1 = stem points right, -1 = flipped", loc="left", fontsize=10)
    tidy(ax2)
    lines = [ax3.plot([], [], [], color=c, lw=w)[0]
             for c, w in zip([INK, COLORS[1], INK, INK], [3, 4, 2, 2])]
    for setter in (ax3.set_xlim, ax3.set_ylim, ax3.set_zlim):
        setter(-1.4, 1.4)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_axis_off()
    ax3.set_title("T-handle spun about its middle axis", fontsize=10)

    def update(k):
        R = att.quat_to_matrix(qs[k])
        for ln, seg in zip(lines, segs):
            p = seg @ R.T
            ln.set_data(p[:, 0], p[:, 1])
            ln.set_3d_properties(p[:, 2])
        trace.set_data(t[: k + 1], stem_dir[: k + 1])
        dot.set_data([t[k]], [stem_dir[k]])
        return lines + [trace, dot]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = OUT / "media" / "tumbling_flip.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=20), dpi=70)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    conservation()
    intermediate_axis()
    flip_gif()
