"""Stress test: PPO and SAC vs MPC vs LQR in perturbed worlds, through the docking env (option-B rule).

    uv run python scripts/stress_test.py --episodes 10

Every controller believes the nominal CW model (MPC/LQR by design, PPO and SAC because they were
trained on it). The world it flies in can differ:
  thrust_scale   every burn is X times what was commanded (calibration error)
  misalign_deg   every burn is rotated by this angle (mounting error)
  outage_p       each step, the thrusters deliver nothing with this probability (intermittent failure)
  nonlinear      full two-body gravity instead of linear CW
  nav_noise      the controller sees the state with noise: (position sigma [m], velocity sigma [m/s])
  spawn_dist     start range [m]; 100-150 m is outside PPO's training range (20-100 m)

Same seeds for every controller. Writes results/stress.csv and prints a summary.
"""

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import make_controllers  # noqa: E402
from load import load_agent  # noqa: E402

from rl_docking.cw_dynamics import nonlinear_relative_trajectory  # noqa: E402
from rl_docking.envs import make_env  # noqa: E402

ENV_KWARGS = {"obs_mode": "rich", "w_vel": 0.0, "w_cost": 0.0}

SCENARIOS = {
    "nominal": {},
    "real (nonlinear) gravity": {"nonlinear": True},
    "thrust +10%": {"thrust_scale": 1.10},
    "thrust -20%": {"thrust_scale": 0.80},
    "thrust misaligned 5 deg": {"misalign_deg": 5.0},
    "thruster outage 10% of steps": {"outage_p": 0.10},
    "nav noise 5 cm, 2 mm/s": {"nav_noise": (0.05, 0.002)},
    "far start 100-150 m": {"spawn_dist": (100.0, 150.0)},
}

AGENT_RUNS = {
    "PPO curriculum sd0": "results/runs/ppo_curriculum_sd0",
    "PPO curriculum sd1": "results/runs/ppo_curriculum_sd1",
    "PPO no curriculum sd0": "results/runs/ppo_sd0",
    # the three SAC seeds that docked 100 % in the evaluation (seed 3 never learned to dock)
    "SAC demos sd0": "results/runs/sac_demos_sd0",
    "SAC demos sd2": "results/runs/sac_demos_sd2",
    "SAC demos sd4": "results/runs/sac_demos_sd4",
}


def rotation(deg, axis=np.array([1.0, 1.0, 1.0])):
    """Rotation matrix by deg about a fixed oblique axis (Rodrigues)."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def stress_env(sc, seed):
    """The docking env with its dynamics swapped for a perturbed 'true world'."""
    env = make_env("CWDocking-v0", **ENV_KWARGS, **({"spawn_dist": sc["spawn_dist"]} if "spawn_dist" in sc else {}))
    base = env.unwrapped
    nominal_step = base.dyn.step
    R = rotation(sc.get("misalign_deg", 0.0))
    scale, p_out, nonlinear = sc.get("thrust_scale", 1.0), sc.get("outage_p", 0.0), sc.get("nonlinear", False)
    rng = np.random.default_rng(seed + 777)

    def world_step(s, u):
        u = scale * (R @ u)
        if p_out and rng.random() < p_out:
            u = np.zeros(3)
        if nonlinear:  # restart the target on its circular orbit each step: exact in LVLH
            return nonlinear_relative_trajectory(s, base.dyn_alt, np.array([0.0, base.dt]), u_lvlh=lambda _t: u)[-1]
        return nominal_step(s, u)

    base.dyn_alt = 400e3
    base.dyn.step = world_step  # the env's physics now runs in the perturbed world
    return env


def sensed(base, sc, rng):
    """What the controller sees: the true state, or the true state plus navigation noise."""
    s = base.state.copy()
    if "nav_noise" in sc:
        sp, sv = sc["nav_noise"]
        s[:3] += rng.normal(0, sp, 3)
        s[3:] += rng.normal(0, sv, 3)
    return s


def obs_from_state(base, s):
    """The observation the env would produce for state s (PPO sees the noisy state too)."""
    true = base.state
    base.state = s
    obs = base._obs()
    base.state = true
    return obs


def episode(env, act, seed, sc):
    """act(sensed_state) -> action in [-1, 1]^3."""
    env.reset(seed=seed)
    base = env.unwrapped
    rng = np.random.default_rng(seed + 999)
    steps = 0
    while True:
        _, _, term, trunc, info = env.step(act(sensed(base, sc, rng)))
        steps += 1
        if term or trunc:
            break
    outcome = ("success" if info["success"] else "crash" if info["crash"]
               else "out_of_bounds" if info["out_of_bounds"] else "timeout")
    return {"outcome": outcome, "fuel_cm_s": 100 * info["fuel"], "time_min": steps * base.dt / 60,
            "final_speed_cm_s": 100 * info["speed"], "final_dist_m": info["dist"]}


def load_run(pattern):
    run = Path(sorted(glob.glob(pattern))[-1])
    env = make_env("CWDocking-v0", **ENV_KWARGS)
    _, agent = load_agent(run, env)
    return agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--only", default=None, help="substring: run only controllers whose name contains it")
    p.add_argument("--out", default="results/stress.csv")
    args = p.parse_args()
    torch.set_num_threads(1)

    agents = {name: load_run(pat) for name, pat in AGENT_RUNS.items()}
    rows = []
    for sc_name, sc in SCENARIOS.items():
        t0 = time.perf_counter()
        for seed in range(args.episodes):
            env = stress_env(sc, seed)
            base = env.unwrapped
            ctrls = make_controllers(env)
            controllers = {"MPC": ctrls["MPC (cone + glide slope)"], "LQR balanced": ctrls["LQR balanced"]}
            for name, agent in agents.items():
                controllers[name] = (lambda ag: lambda s: ag.act(obs_from_state(base, s), deterministic=True))(agent)
            for name, act in controllers.items():
                if args.only and args.only not in name:
                    continue
                rows.append({"scenario": sc_name, "controller": name, "seed": seed, **episode(env, act, seed, sc)})
        print(f"{sc_name:30s} done in {time.perf_counter() - t0:6.1f} s", flush=True)
        pd.DataFrame(rows).round(4).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    g = df.groupby(["scenario", "controller"], sort=False)
    summary = pd.DataFrame({
        "success_%": g["outcome"].apply(lambda o: 100 * (o == "success").mean()),
        "crash_%": g["outcome"].apply(lambda o: 100 * (o == "crash").mean()),
        "fuel_cm_s": g["fuel_cm_s"].mean(),
        "time_min": g["time_min"].mean(),
    }).round(1)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(summary.to_string())
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
