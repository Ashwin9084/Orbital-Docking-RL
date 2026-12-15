"""Checks for the shared plumbing (not for the algorithms). Run: uv run pytest -q"""

import numpy as np
import pytest
import torch

from rl_docking.common import CSVLogger, ReplayBuffer, mlp
from rl_docking.envs import EpisodeStats, make_env, make_vec_env, space_dims
from rl_docking.evaluate import evaluate


def test_actions_rescaled_to_unit_box():
    env = make_env("Pendulum-v1", seed=0)
    assert np.allclose(env.action_space.low, -1) and np.allclose(env.action_space.high, 1)
    assert space_dims(env) == (3, 1)
    # +1 in the agent's units is the env's full torque (2.0): the true torque shows up in the cost
    env.reset(seed=0)
    _, r_full, *_ = env.step(np.array([1.0], np.float32))
    env.reset(seed=0)
    _, r_zero, *_ = env.step(np.array([0.0], np.float32))
    assert r_full - r_zero == pytest.approx(-0.001 * 2.0**2, abs=1e-6)


def test_pendulum_only_truncates_at_200():
    env = make_env("Pendulum-v1", seed=0)
    env.reset(seed=0)
    for t in range(1, 201):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert not terminated
        assert truncated == (t == 200)


def test_vec_env_same_step_autoreset_gives_final_obs():
    envs = make_vec_env("Pendulum-v1", num_envs=2, seed=0)
    stats = EpisodeStats(2)
    finished = []
    for t in range(1, 201):
        obs, r, term, trunc, info = envs.step(envs.action_space.sample())
        finished += stats.update(r, term, trunc)
    assert trunc.all() and not term.any()
    assert info["_final_obs"].all()
    final = np.stack(info["final_obs"])
    # obs is already the first observation of the next episode, not the last one of this episode
    assert not np.allclose(final, obs)
    assert len(finished) == 2 and all(length == 200 for _, length in finished)


def test_episode_stats_resets_per_env():
    s = EpisodeStats(2)
    assert s.update([1, 2], [False, True], [False, False]) == [(2.0, 1)]
    assert s.update([1, 1], [False, False], [True, False]) == [(2.0, 2)]


def test_replay_buffer_wraps_and_samples():
    buf = ReplayBuffer(obs_dim=3, act_dim=1, capacity=5, device=torch.device("cpu"))
    for i in range(7):
        buf.add(np.full(3, i), np.array([i]), float(i), np.full(3, i + 1), i % 2)
    assert len(buf) == 5
    batch = buf.sample(64)
    assert batch["obs"].shape == (64, 3) and batch["done"].shape == (64,)
    assert batch["obs"].min() >= 2  # the two oldest transitions were overwritten
    assert torch.equal(batch["next_obs"], batch["obs"] + 1)


def test_logger_widens_header(tmp_path):
    log = CSVLogger(tmp_path)
    log.log({"a": 1.0}, step=10)
    log.log({"a": 2.0, "eval_return": -150.0}, step=20)
    lines = (tmp_path / "log.csv").read_text().splitlines()
    assert lines[0] == "step,time,a,eval_return" and len(lines) == 3


def test_mlp_shapes():
    net = mlp(3, 2, hidden=16, n_layers=2)
    assert net(torch.zeros(5, 3)).shape == (5, 2)


def test_evaluate_random_and_zero_policies():
    rng = np.random.default_rng(0)
    rand = evaluate(lambda o: rng.uniform(-1, 1, size=1).astype(np.float32), "Pendulum-v1", n_episodes=5)
    zero = evaluate(lambda o: np.zeros(1, np.float32), "Pendulum-v1", n_episodes=5)
    assert rand["eval_length"] == 200
    assert -2000 < rand["eval_return"] < -500   # random play never swings up
    # same seeds -> same start states: evaluating the same controller twice gives the same result
    assert evaluate(lambda o: np.zeros(1, np.float32), "Pendulum-v1", n_episodes=5) == zero


def test_train_cli_end_to_end(tmp_path, monkeypatch):
    """train.py with a stand-in algorithm: run dir, config, eval logging and agent.pt all appear."""
    import sys
    import types

    import yaml

    from rl_docking import train as train_mod

    class ZeroAgent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def act(self, obs, deterministic=False):
            return np.zeros(1, np.float32)

    def fake_train(run):
        agent = ZeroAgent()
        run.logger.log({"train_return": -1000.0}, step=100)
        run.evaluate(agent, step=200)
        return agent

    fake = types.ModuleType("fake_algo")
    fake.train = fake_train
    monkeypatch.setitem(sys.modules, "fake_algo", fake)
    monkeypatch.setitem(train_mod.ALGOS, "fake", "fake_algo")
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"algo": "fake", "env_id": "Pendulum-v1", "eval_episodes": 2}))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(cfg), "--seed", "3", "--cpu",
                                      "--set", "tag=smoke", "lr=1e-3"])
    train_mod.main()

    (run_dir,) = (tmp_path / "runs").iterdir()
    assert run_dir.name.startswith("Pendulum-v1_fake_smoke_sd3_")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["lr"] == 1e-3 and saved["seed"] == 3
    assert (run_dir / "agent.pt").exists()
    assert "eval_return" in (run_dir / "log.csv").read_text().splitlines()[0]


def test_out_of_range_actions_are_clipped_and_sampling_stays_in_box():
    env = make_env("Pendulum-v1", seed=0)
    samples = np.stack([env.action_space.sample() for _ in range(1000)])
    assert samples.min() >= -1 and samples.max() <= 1
    env.reset(seed=0)
    _, r_big, *_ = env.step(np.array([5.0], np.float32))   # clipped to 1.0 -> torque 2.0
    env.reset(seed=0)
    _, r_one, *_ = env.step(np.array([1.0], np.float32))
    assert r_big == pytest.approx(r_one)


def test_mlp_layer_norm_is_optional():
    from torch import nn
    from rl_docking.common import mlp
    plain, normed = mlp(4, 1, 8, 2), mlp(4, 1, 8, 2, layer_norm=True)
    assert not any(isinstance(m, nn.LayerNorm) for m in plain)
    assert sum(isinstance(m, nn.LayerNorm) for m in normed) == 2      # one per hidden layer
