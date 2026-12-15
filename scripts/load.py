"""Load a trained agent from a run folder (config.yaml + agent.pt)."""

import importlib
from pathlib import Path

import torch
import yaml

from rl_docking.envs import space_dims
from rl_docking.train import ALGOS


def load_agent(run_dir: Path, env, checkpoint: str = "agent.pt"):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    module = importlib.import_module(ALGOS[cfg["algo"]])
    agent_cls = {"sac": "SACAgent", "ppo": "PPOAgent"}[cfg["algo"]]
    obs_dim, act_dim = space_dims(env)
    agent = getattr(module, agent_cls)(obs_dim, act_dim, cfg, torch.device("cpu"))
    agent.load_state_dict(torch.load(run_dir / checkpoint, map_location="cpu"))
    return cfg, agent
