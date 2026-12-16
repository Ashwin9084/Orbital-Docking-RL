"""Behaviour of the CW docking env: API, spawn, physics hookup, outcomes, costs and reward."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_docking.controllers import LQRController, bryson
from rl_docking.docking_env import DockingEnv
from rl_docking.envs import make_env

ZERO = np.zeros(3, np.float32)


def put(env, state):
    """Place the chaser in a chosen state (tests only)."""
    env.reset(seed=0)
    env.state = np.asarray(state, dtype=float)


def test_gymnasium_api():
    check_env(DockingEnv())


def test_registered_and_kwargs_pass_through():
    env = make_env("CWDocking-v0", seed=0, lab_mode=True)
    assert env.unwrapped.dyn.n == 0.0
    assert env.observation_space.shape == (6,) and env.action_space.shape == (3,)


def test_same_seed_same_start():
    env = DockingEnv()
    o1, _ = env.reset(seed=7)
    o2, _ = env.reset(seed=7)
    np.testing.assert_array_equal(o1, o2)


def test_spawn_inside_range_and_cone_at_rest():
    env = DockingEnv()
    for seed in range(500):
        env.reset(seed=seed)
        r, v = env.state[:3], env.state[3:]
        d = np.linalg.norm(r)
        assert 20.0 - 1e-9 <= d <= 100.0 + 1e-9
        assert np.linalg.norm(r[[0, 2]]) <= np.tan(np.radians(30)) * -r[1] + 1e-9
        assert np.all(v == 0)


def test_observation_is_normalised_true_state():
    env = DockingEnv()
    obs, _ = env.reset(seed=3)
    np.testing.assert_allclose(obs[:3], env.state[:3] / 100.0, rtol=1e-6)
    np.testing.assert_allclose(obs[3:], env.state[3:] / 0.1, rtol=1e-6)


def test_step_is_cw_physics_with_scaled_clipped_action():
    env = DockingEnv()
    env.reset(seed=1)
    s0 = env.state.copy()
    env.step(np.array([5.0, -0.5, 0.0], np.float32))  # 5 is clipped to 1
    u = np.array([0.01, -0.005, 0.0])
    np.testing.assert_allclose(env.state, env.dyn.Ad @ s0 + env.dyn.Bd @ u, atol=1e-12)
    assert env.fuel == pytest.approx(np.linalg.norm(u) * 10.0)


def test_fly_through_is_a_crash_even_between_samples():
    env = DockingEnv()
    put(env, [0, -1.0, 0, 0, 0.2, 0])  # 1 m behind -> 1 m in front within one 10 s step
    _, r, term, trunc, info = env.step(ZERO)
    assert info["dist"] > env.dock_radius  # both end points are outside the dock sphere...
    assert info["crash"] and term and not trunc  # ...but the segment passes through it
    assert r < -5


def test_slow_arrival_is_success():
    env = DockingEnv()
    put(env, [0, -0.6, 0, 0, 0.015, 0])
    _, r, term, _, info = env.step(ZERO)
    assert info["success"] and term and r > 5


def test_out_of_bounds_terminates():
    env = DockingEnv()
    put(env, [0, -150.0, 0, 0, -10.0, 0])
    _, _, term, _, info = env.step(ZERO)
    assert info["out_of_bounds"] and term


def test_costs_flag_cone_and_glide_violations():
    env = DockingEnv()
    put(env, [30.0, -30.0, 0, 0, 0, 0])  # 45 deg off axis
    assert env.step(ZERO)[4]["costs"]["cone"] == 1.0
    put(env, [0, -10.0, 0, 0, 0.1, 0])  # 10 cm/s at 10 m, limit 2.5 cm/s
    assert env.step(ZERO)[4]["costs"]["glide"] == 1.0
    put(env, [0, -50.0, 0, 0, 0.01, 0])  # on axis, slow
    assert env.step(ZERO)[4]["costs"] == {"cone": 0.0, "glide": 0.0}


def test_truncation_at_one_orbit_not_termination():
    env = DockingEnv(spawn_dist=(20.0, 20.0), spawn_cone_deg=0.0)  # on V-bar: an equilibrium
    env.reset(seed=0)
    for k in range(env.max_steps):
        _, _, term, trunc, _ = env.step(ZERO)
        assert not term
        if trunc:
            break
    assert trunc and k + 1 == env.max_steps == 555


def test_reward_terms_sum_to_reward():
    env = DockingEnv()
    env.reset(seed=2)
    _, r, *_, info = env.step(np.array([0.3, 0.8, -0.2], np.float32))
    assert r == pytest.approx(sum(info["reward_terms"].values()))


def test_speed_penalty_prefers_slow_over_fast_near_target():
    """Squared speed: covering the same metre slowly must cost less in total."""
    env = DockingEnv()

    def total_vel_penalty(speed):
        put(env, [0, -2.0, 0, 0, speed, 0])
        tot = 0.0
        while True:
            _, _, term, trunc, info = env.step(ZERO)
            tot += info["reward_terms"]["vel"]
            if term or trunc or env.state[1] > -1.0:
                return tot

    assert total_vel_penalty(0.01) > total_vel_penalty(0.1)


def test_reward_ranks_lqr_docking_above_doing_nothing():
    env = DockingEnv()

    def ret(policy):
        env.reset(seed=1)
        tot = 0.0
        while True:
            _, r, term, trunc, info = env.step(policy(env.state))
            tot += r
            if term or trunc:
                return tot, info

    K = LQRController(env.dyn, *bryson(10, 0.1, 0.01)).K
    lqr_ret, lqr_info = ret(lambda s: np.clip(-K @ s / env.u_max, -1, 1).astype(np.float32))
    zero_ret, _ = ret(lambda s: ZERO)
    assert lqr_info["success"] and lqr_ret > 0 > zero_ret


def test_quitting_never_beats_hovering():
    """v1 lesson: if flying out of bounds is cheaper than staying, PPO learns to quit."""
    env = DockingEnv()

    def ret(policy):
        env.reset(seed=1)
        tot = 0.0
        while True:
            _, r, term, trunc, _ = env.step(policy(env.state))
            tot += r
            if term or trunc:
                return tot

    quit_ret = ret(lambda s: np.array([0, -1, 0], np.float32))          # full thrust away
    hover_ret = ret(lambda s: np.clip(-s[3:] / 0.1, -1, 1).astype(np.float32))  # stop and wait
    assert quit_ret < hover_ret < 0


def test_curriculum_starts_easy_and_reaches_the_real_task():
    from rl_docking.curriculum import DockingCurriculum

    env = DockingCurriculum(DockingEnv(), step=0.5, threshold=0.5, window=4)
    base = env.unwrapped
    assert (base.spawn_dist, base.dock_radius, base.dock_speed) == ((2.0, 10.0), 2.0, 0.1)
    for _ in range(20):  # 20 successes that pass every level: 0.6 m away, 1.5 cm/s inward -> 0.45 m
        env.reset(seed=0)
        base.state = np.array([0, -0.6, 0, 0, 0.015, 0])
        _, _, term, _, info = env.step(ZERO)
        assert term and info["success"]
    assert env.d == 1.0
    assert np.allclose([*base.spawn_dist, base.dock_radius, base.dock_speed], [20.0, 100.0, 0.5, 0.02])


def test_curriculum_env_registered():
    env = make_env("CWDockingCurriculum-v0", seed=0)
    assert env.unwrapped.dock_radius == 2.0 and env.unwrapped.spawn_dist == (2.0, 10.0)


def test_rich_obs_separates_near_states():
    env = DockingEnv(obs_mode="rich")
    check_env(env, skip_render_check=True)
    put(env, [0, -2.0, 0, 0, 0, 0]); near = env._obs()
    put(env, [0, -3.0, 0, 0, 0, 0]); nearer = env._obs()
    assert near.shape == (10,)
    assert np.allclose(near[6:9], [0, -1, 0])                     # unit direction
    assert abs(near[9] - nearer[9]) > 0.3                         # log-distance differs clearly
    assert abs(near[1] - nearer[1]) < 0.02                        # basic position barely does


def test_curriculum_can_keep_the_real_radius():
    env = make_env("CWDockingCurriculum-v0", seed=0, ease_radius=False)
    base = env.unwrapped
    assert base.dock_radius == 0.5 and base.dock_speed == 0.1 and base.spawn_dist == (2.0, 10.0)



# ---- option B: capture zone (0.5 m) + port contact (0.1 m) -----------------------------

def test_fast_into_zone_is_not_a_crash_and_braking_then_docks():
    env = DockingEnv()
    put(env, [0, -0.8, 0, 0, 0.05, 0])                 # 5 cm/s: ends at 0.3 m, inside the zone, too fast
    _, _, term, _, info = env.step(ZERO)
    assert not term and 0.1 < info["dist"] < 0.5        # no contact yet -> episode continues
    _, _, term, _, info = env.step(np.array([0, -0.45, 0], np.float32))   # brake 4.5 cm/s
    assert term and info["success"] and not info["crash"]


def test_fast_port_contact_is_a_crash_even_if_the_step_ends_slow():
    env = DockingEnv()
    put(env, [0, -0.3, 0, 0, 0.11, 0])                 # 11 cm/s straight at the port, 0.3 m away
    _, _, term, _, info = env.step(np.array([0, -1.0, 0], np.float32))    # full brake: ends ~1 cm/s
    assert info["speed"] < 0.02 and info["dist"] < 0.5  # ends slow and inside the zone ...
    assert term and info["crash"] and not info["success"]   # ... but it hit the port at ~8 cm/s


def test_gentle_port_contact_is_a_success():
    env = DockingEnv()
    put(env, [0, -0.15, 0, 0, 0.015, 0])               # 1.5 cm/s: reaches the port mid-step
    _, _, term, _, info = env.step(ZERO)
    assert term and info["success"]


def test_curriculum_steps_back_down_when_failing():
    from rl_docking.curriculum import DockingCurriculum

    env = DockingCurriculum(DockingEnv(), step=0.1, window=4, demote_below=0.2)
    env.set_difficulty(0.5)
    for _ in range(4):                                  # 4 failures: fly straight out of bounds
        env.reset(seed=0)
        env.unwrapped.state = np.array([0, -199.0, 0, 0, -1.0, 0])
        _, _, term, _, info = env.step(ZERO)
        assert term and info["out_of_bounds"]
    assert env.d == 0.4


# ---- CaT: violation sizes and the termination probability delta ---------------------------
# lab_mode (n = 0) + zero thrust: the chaser coasts in a straight line, so the state after one
# 10 s step is r + 10 v, which makes the expected violation easy to compute by hand.

def cat_step(state, cat_p_max=0.2):
    env = DockingEnv(lab_mode=True, cat_p_max=cat_p_max)
    env.reset(seed=0)
    put(env, state)
    return env.step(np.zeros(3))[-1]


def test_cat_delta_is_zero_when_rules_are_obeyed():
    info = cat_step([0, -50.5, 0, 0, 0.05, 0])          # 49.5 m out, limit 10.4 cm/s, moving at 5
    assert info["violations"] == {"cone": 0.0, "glide": 0.0}
    assert info["cat_delta"] == 0.0


def test_cat_delta_grows_with_glide_violation_and_caps_at_p_max():
    # after the step: 20 m out on the axis, glide limit 0.5 + 0.2 * 20 = 4.5 cm/s.
    # Default cat_full_at = 19: delta reaches p_max at 20x the limit, linear below that.
    half = cat_step([0, -20.675, 0, 0, 0.0675, 0])      # 1.5x the limit -> violation 0.5
    ten = cat_step([0, -24.5, 0, 0, 0.45, 0])          # 10x the limit  -> violation 9
    over = cat_step([0, -31.25, 0, 0, 1.125, 0])        # 25x the limit  -> violation 24
    assert half["violations"]["glide"] == pytest.approx(0.5)
    assert half["cat_delta"] == pytest.approx(0.2 * 0.5 / 19)
    assert ten["cat_delta"] == pytest.approx(0.2 * 9 / 19)
    assert over["cat_delta"] == pytest.approx(0.2)      # capped at p_max


def test_cat_cone_violation_stays_finite_next_to_the_port():
    # 0.2 m along the axis, 0.6 m sideways: the cone allows only 0.115 m, floored at 0.5 m
    info = cat_step([0.6, -0.2, 0, 0, 0, 0])
    expected = (0.6 - np.tan(np.radians(30)) * 0.2) / 0.5
    assert info["violations"]["cone"] == pytest.approx(expected)
    assert info["cat_delta"] == pytest.approx(0.2 * min(1.0, expected / 19))


def test_cat_cone_is_off_inside_the_capture_zone():
    info = cat_step([0.3, -0.1, 0, 0, 0, 0])           # 0.32 m away, far off-axis, at rest
    assert info["violations"]["cone"] == 0.0


def test_cat_is_off_by_default():
    env = DockingEnv(lab_mode=True)
    env.reset(seed=0)
    put(env, [0, -21.8, 0, 0, 0.18, 0])                 # 4x the glide limit
    info = env.step(np.zeros(3))[-1]
    assert info["violations"]["glide"] > 1.0             # still measured
    assert info["cat_delta"] == 0.0                      # but no termination pressure


def test_cat_min_p_floors_any_violation_but_not_compliance():
    # 2 % over the glide limit at 20 m: without min_p delta is tiny, with it at least min_p
    tiny = [0, -20.459, 0, 0, 0.0459, 0]                 # ends the step 20 m out at 1.02x the limit
    assert cat_step(tiny, cat_p_max=0.5)["cat_delta"] < 0.01
    env = DockingEnv(lab_mode=True, cat_p_max=0.5, cat_min_p=0.05)
    env.reset(seed=0)
    put(env, tiny)
    assert env.step(np.zeros(3))[-1]["cat_delta"] == pytest.approx(0.05 + 0.45 * 0.02 / 19, rel=1e-3)
    put(env, [0, -20.4, 0, 0, 0.04, 0])                 # under the limit: still exactly 0
    assert env.step(np.zeros(3))[-1]["cat_delta"] == 0.0


def test_cat_margin_penalises_just_under_the_real_limit():
    # ends the step 20 m out at 0.9x the real glide limit (4.05 vs 4.5 cm/s)
    under = [0, -20.405, 0, 0, 0.0405, 0]
    assert cat_step(under, cat_p_max=0.5)["cat_delta"] == 0.0          # no margin: compliant
    env = DockingEnv(lab_mode=True, cat_p_max=0.5, cat_margin=0.8)
    env.reset(seed=0)
    put(env, under)
    info = env.step(np.zeros(3))[-1]
    assert info["violations"]["glide"] == 0.0                         # logged against the real limit
    assert info["cat_delta"] == pytest.approx(0.5 * (0.0405 / 0.036 - 1) / 19)   # 0.8 x 4.5 = 3.6
