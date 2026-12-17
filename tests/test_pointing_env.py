import gymnasium as gym
import numpy as np
import pytest

import rl_docking  # noqa: F401  (registers Pointing-v0)
from rl_docking import attitude as att
from rl_docking.envs import make_env
from rl_docking.evaluate import evaluate
from rl_docking.pointing_env import PointingEnv
from rl_docking.pointing_baseline import pd_action

MODES = ["quat", "canonical", "6d"]


@pytest.mark.parametrize("mode", MODES)
def test_spaces_and_registration(mode):
    env = make_env("Pointing-v0", obs_mode=mode)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert obs.shape == ((9,) if mode == "6d" else (7,))
    obs, r, term, trunc, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs) and np.isfinite(r)
    assert {"success", "err_deg", "costs"} <= set(info)


def test_modes_describe_the_same_orientation():
    """quat and canonical agree up to sign; 6d is the rotation matrix of the same quaternion."""
    envs = {m: PointingEnv(obs_mode=m) for m in MODES}
    obs = {m: e.reset(seed=7)[0] for m, e in envs.items()}
    q = obs["quat"][:4]
    assert np.allclose(obs["canonical"][:4], att.canonical(q), atol=1e-6)
    R = att.quat_to_matrix(q)
    assert np.allclose(obs["6d"][:6], np.concatenate([R[:, 0], R[:, 1]]), atol=1e-6)


def test_q_and_minus_q_only_change_the_raw_observation():
    for m in MODES:
        env = PointingEnv(obs_mode=m)
        env.reset(seed=3)
        o1 = env._obs()
        env.q = -env.q
        o2 = env._obs()
        assert np.allclose(o1, o2) == (m != "quat"), m


def test_raw_starts_have_both_signs():
    env = PointingEnv(obs_mode="quat")
    neg = np.mean([env.reset(seed=s)[0][0] < 0 for s in range(400)])
    assert 0.4 < neg < 0.6


def test_physics_matches_attitude_module():
    env = PointingEnv()
    env.reset(seed=1)
    q0, w0 = env.q.copy(), env.omega.copy()
    a = np.array([0.5, -1.0, 0.2])
    env.step(a)
    q1, w1 = att.step(q0, w0, env.I, env.dt, a * env.tau_max)
    assert np.allclose(env.q, q1) and np.allclose(env.omega, w1)


def test_actions_are_clipped():
    e1, e2 = PointingEnv(), PointingEnv()
    e1.reset(seed=2), e2.reset(seed=2)
    _, r1, *_ = e1.step(np.array([5.0, -9.0, 1.0]))
    _, r2, *_ = e2.step(np.array([1.0, -1.0, 1.0]))
    assert np.allclose(e1.q, e2.q) and np.isclose(r1, r2)


def test_progress_reward_telescopes():
    """With zero torque cost and no hold, the return is w_progress * (start error - final error)."""
    env = PointingEnv(w_torque=0.0, hold_bonus=0.0)
    env.reset(seed=4)
    err0 = att.attitude_error_angle(env.q_target, env.q)
    rng = np.random.default_rng(0)
    total = sum(env.step(rng.uniform(-1, 1, 3))[1] for _ in range(50))
    err1 = att.attitude_error_angle(env.q_target, env.q)
    assert np.isclose(total, env.w_progress * (err0 - err1))


def test_torque_cost_is_on_the_action():
    env = PointingEnv(w_progress=0.0, hold_bonus=0.0, w_torque=0.01)
    env.reset(seed=5)
    _, r, *_ = env.step(np.array([1.0, -1.0, 0.5]))
    assert np.isclose(r, -0.01 * 2.5)


def test_holding_needs_small_error_and_small_spin():
    env = PointingEnv(w_progress=0.0, w_torque=0.0)
    env.reset(seed=0)
    env.q, env.omega = att.IDENTITY.copy(), np.zeros(3)
    _, r, _, _, info = env.step(np.zeros(3))
    assert info["success"] and np.isclose(r, env.hold_bonus)
    env.q, env.omega = att.IDENTITY.copy(), np.array([0.0, 0.0, 0.02])   # on target but turning
    _, r, _, _, info = env.step(np.zeros(3))
    assert not info["success"] and r == 0.0


def test_never_terminates_truncates_at_time_limit():
    env = PointingEnv(max_steps=30)
    env.reset(seed=0)
    for k in range(30):
        _, _, term, trunc, _ = env.step(np.zeros(3))
        assert not term
        assert trunc == (k == 29)


def test_pd_baseline_holds_and_evaluator_reports_it():
    m = evaluate(lambda o: pd_action(o, "canonical"), "Pointing-v0", n_episodes=5,
                 env_kwargs={"obs_mode": "canonical"})
    assert m["eval_success"] == 1.0
    assert m["eval_off_target_viol"] < 0.35          # holds for most of the episode
    assert "eval_crash" not in m                     # docking-only metrics stay out


# ---------------------------------------------------------------- stage 2: moving target
def test_static_target_is_unchanged():
    env = PointingEnv(obs_mode="canonical")
    assert env.observation_space.shape == (7,) and not env.moving
    env.reset(seed=0)
    assert np.allclose(env.q_target, att.IDENTITY) and np.allclose(env._omega_rel(), env.omega)


@pytest.mark.parametrize("mode", ["canonical", "6d"])
def test_moving_target_spaces(mode):
    env = make_env("Pointing-v0", obs_mode=mode, target_spin=0.02)
    obs, _ = env.reset(seed=0)
    assert obs.shape == ((12,) if mode == "6d" else (10,))
    assert env.observation_space.contains(obs)


def test_target_moves_torque_free():
    env = PointingEnv(target_spin=0.05)
    env.reset(seed=1)
    qt0, wt0 = env.q_target.copy(), env.omega_t.copy()
    H0 = att.angular_momentum_inertial(qt0, wt0, env.I_target)
    for _ in range(100):
        env.step(np.zeros(3))
    assert att.attitude_error_angle(qt0, env.q_target) > 0.05            # it turned
    assert 0 < np.linalg.norm(wt0) <= 0.05
    H1 = att.angular_momentum_inertial(env.q_target, env.omega_t, env.I_target)
    assert np.allclose(H0, H1, atol=1e-9)                                # no torque on it


def test_relative_spin_is_zero_when_turning_with_the_target():
    env = PointingEnv(target_spin=0.05)
    env.reset(seed=2)
    env.q = env.q_target.copy()
    env.omega = env.omega_t.copy()          # same orientation, same body-frame spin
    assert np.allclose(env._omega_rel(), 0.0)
    _, _, _, _, info = env.step(np.zeros(3))
    assert info["err_deg"] < 0.5            # still aligned after a step


def test_pd_holds_on_a_moving_target():
    m = evaluate(lambda o: pd_action(o, "canonical"), "Pointing-v0", n_episodes=10,
                 env_kwargs={"obs_mode": "canonical", "target_spin": 0.02})
    assert m["eval_success"] == 1.0 and m["eval_off_target_viol"] < 0.35
