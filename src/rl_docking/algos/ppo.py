"""Proximal Policy Optimisation, written from scratch.

    def train(run) -> agent,  agent.act(obs, deterministic=False) -> np.ndarray in [-1, 1]^act_dim

Gaussian actor with a state-independent log-std and a separate value network; rollouts in
cfg["num_envs"] parallel envs; GAE(lambda) with terminated vs truncated handled separately;
several epochs of clipped-surrogate minibatch updates with advantage normalisation, gradient-norm
clipping and optional learning-rate annealing (details from "The 37 implementation details of PPO").
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal

from rl_docking.common import mlp
from dataclasses import dataclass

from rl_docking.envs import EpisodeStats, make_vec_env, space_dims


def ortho_init(net: nn.Sequential, last_gain: float) -> nn.Sequential:
    """Orthogonal weights (gain sqrt(2) for hidden layers, last_gain for the output), zero biases.
    37-details #2: keeps activations well scaled through the Tanh layers at the start."""
    linears = [m for m in net if isinstance(m, nn.Linear)]
    for i, layer in enumerate(linears):
        nn.init.orthogonal_(layer.weight, gain=last_gain if i == len(linears) - 1 else np.sqrt(2))
        nn.init.zeros_(layer.bias)
    return net


class PPOAgent(nn.Module):
    """Gaussian actor with a state-independent log-std, and a separate value network V(s)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device):
        super().__init__()
        self.device = device
        h, n = cfg["hidden"], cfg["n_layers"]
        # last_gain 0.01: initial means are ~0, so early actions are centred and only the std explores
        self.actor_mean = ortho_init(mlp(obs_dim, act_dim, h, n, activation=nn.Tanh), last_gain=0.01)
        # One learned log-std per action dimension, shared by all states. Starts at 0 -> std = 1,
        # which in our [-1, 1] action units means wide exploration at the start.
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.critic = ortho_init(mlp(obs_dim, 1, h, n, activation=nn.Tanh), last_gain=1.0)
        # One optimizer for actor + critic (one combined loss in step 4). eps=1e-5: 37-details #3.
        self.optimizer = torch.optim.Adam(self.parameters(), lr=cfg["lr"], eps=1e-5)
        self.to(device)

    def dist(self, obs: torch.Tensor) -> Independent:
        mean = self.actor_mean(obs)                            # (B, act_dim)
        std = self.log_std.exp().expand_as(mean)               # same noise for every state
        return Independent(Normal(mean, std), 1)               # log_prob / entropy -> (B,)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)                    # (B,), same trap as SAC's critic

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        d = self.dist(obs_t)
        action = d.mean if deterministic else d.sample()       # no tanh: the env clips to [-1, 1]
        return action.squeeze(0).cpu().numpy()
    



@dataclass
class Rollout:
    """T steps x N envs of on-policy data. Every tensor is (T, N, ...) on the agent's device."""
    obs: torch.Tensor          # (T, N, obs_dim)  state the action was taken in
    actions: torch.Tensor      # (T, N, act_dim)  UNCLIPPED Gaussian samples
    log_probs: torch.Tensor    # (T, N)           log pi_old(a|s), fixed during the update
    values: torch.Tensor       # (T, N)           V_old(s)
    rewards: torch.Tensor      # (T, N)
    terminated: torch.Tensor   # (T, N)  1.0 where the episode really ended after this step
    truncated: torch.Tensor    # (T, N)  1.0 where it was cut by the time limit after this step
    final_values: torch.Tensor # (T, N)  V(final_obs) where truncated, else 0
    last_value: torch.Tensor   # (N,)    V(obs after the last step): bootstraps the cut-off rollout


def collect_rollout(agent, envs, obs, num_steps, stats, device):
    """Step all envs num_steps times with the current policy. Returns (rollout, next obs, finished)."""
    to_t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    buf = {k: [] for k in ["obs", "actions", "log_probs", "values", "rewards",
                           "terminated", "truncated", "final_values"]}
    finished = []                                    # (return, length) of episodes that ended

    for _ in range(num_steps):
        obs_t = to_t(obs)                                            # (N, obs_dim)
        with torch.no_grad():                                        # data collection: no grads
            dist = agent.dist(obs_t)
            action = dist.sample()                                   # (N, act_dim), unclipped
            log_prob = dist.log_prob(action)                         # (N,)
            value = agent.value(obs_t)                               # (N,)

        next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())

        # SAME_STEP autoreset: next_obs already holds the NEW episode's first obs where an env
        # finished. For truncated envs we need V of the REAL last obs to bootstrap later.
        final_value = torch.zeros(len(reward), device=device)
        if truncated.any():
            idx = np.flatnonzero(truncated)
            final_obs = np.stack([info["final_obs"][i] for i in idx])
            with torch.no_grad():
                final_value[idx] = agent.value(to_t(final_obs))

        for k, v in [("obs", obs_t), ("actions", action), ("log_probs", log_prob),
                     ("values", value), ("rewards", to_t(reward)),
                     ("terminated", to_t(terminated)), ("truncated", to_t(truncated)),
                     ("final_values", final_value)]:
            buf[k].append(v)
        finished += stats.update(reward, terminated, truncated)
        obs = next_obs

    with torch.no_grad():
        last_value = agent.value(to_t(obs))          # the rollout stops mid-episode for most envs
    rollout = Rollout(**{k: torch.stack(v) for k, v in buf.items()}, last_value=last_value)
    return rollout, obs, finished


def compute_gae(r: Rollout, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimates and value targets (returns), both (T, N)."""
    T = r.rewards.shape[0]
    advantages = torch.zeros_like(r.rewards)
    next_adv = torch.zeros_like(r.last_value)          # A_{t+1}; zero beyond the rollout
    for t in reversed(range(T)):
        # V(s_{t+1}) for each env, depending on how step t ended:
        #   normal step -> V of the next stored obs (or last_value after the final step)
        #   truncated   -> V(final_obs): the episode was cut, its future still counts
        #   terminated  -> 0: there is no future
        next_value = r.last_value if t == T - 1 else r.values[t + 1]
        next_value = torch.where(r.truncated[t].bool(), r.final_values[t], next_value)
        next_value = next_value * (1.0 - r.terminated[t])

        delta = r.rewards[t] + gamma * next_value - r.values[t]

        # The lambda-chain must stop at ANY episode end: values[t+1] there belongs to a
        # different episode (autoreset), so its advantage says nothing about this one.
        episode_end = torch.maximum(r.terminated[t], r.truncated[t])
        advantages[t] = next_adv = delta + gamma * lam * (1.0 - episode_end) * next_adv
    returns = advantages + r.values                    # targets for V: A = G - V  =>  G = A + V
    return advantages, returns


def ppo_update(agent, r: Rollout, advantages, returns, cfg) -> dict[str, float]:
    """Several epochs of minibatch updates on one rollout. Returns averaged diagnostics."""
    # Flatten time and envs: every (t, n) pair is one sample. (T, N, ...) -> (T*N, ...)
    obs = r.obs.flatten(0, 1)
    actions = r.actions.flatten(0, 1)
    old_log_probs = r.log_probs.flatten(0, 1)
    adv, ret = advantages.flatten(0, 1), returns.flatten(0, 1)
    batch_size = obs.shape[0]
    mb_size = batch_size // cfg["num_minibatches"]

    logs = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
    for _ in range(cfg["update_epochs"]):
        perm = torch.randperm(batch_size, device=obs.device)      # new shuffle every epoch
        for start in range(0, batch_size, mb_size):
            mb = perm[start:start + mb_size]
            dist = agent.dist(obs[mb])
            new_log_prob = dist.log_prob(actions[mb])               # pi_new of the SAME actions
            entropy = dist.entropy().mean()

            # ratio = pi_new / pi_old, computed in log space for stability
            log_ratio = new_log_prob - old_log_probs[mb]
            ratio = log_ratio.exp()

            mb_adv = adv[mb]
            if cfg["norm_adv"]:                                     # per-minibatch normalisation
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            # Clipped surrogate: take the more pessimistic (smaller) of the two objectives,
            # then negate because optimizers minimise.
            surr1 = ratio * mb_adv
            surr2 = ratio.clamp(1 - cfg["clip_coef"], 1 + cfg["clip_coef"]) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = 0.5 * (agent.value(obs[mb]) - ret[mb]).pow(2).mean()

            loss = policy_loss + cfg["vf_coef"] * value_loss - cfg["ent_coef"] * entropy
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
            agent.optimizer.step()

            with torch.no_grad():
                # KL(old || new) estimate (Schulman's k3): low variance, always >= 0
                logs["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                logs["clip_frac"].append(((ratio - 1).abs() > cfg["clip_coef"]).float().mean().item())
            logs["policy_loss"].append(policy_loss.item())
            logs["value_loss"].append(value_loss.item())
            logs["entropy"].append(entropy.item())
    return {k: float(np.mean(v)) for k, v in logs.items()}


def train(run):
    cfg = run.cfg
    n_envs, n_steps = cfg["num_envs"], cfg["num_steps"]
    envs = make_vec_env(cfg["env_id"], n_envs, seed=run.seed, **cfg.get("env_kwargs", {}))
    obs_dim, act_dim = space_dims(envs)
    agent = PPOAgent(obs_dim, act_dim, cfg, run.device)
    stats = EpisodeStats(n_envs)

    steps_per_rollout = n_envs * n_steps
    num_iterations = cfg["total_steps"] // steps_per_rollout
    obs, _ = envs.reset(seed=run.seed)
    step, next_eval = 0, cfg["eval_every"]

    for it in range(1, num_iterations + 1):
        if cfg["anneal_lr"]:                     # linear decay to 0 over training (37-details #4)
            for g in agent.optimizer.param_groups:
                g["lr"] = cfg["lr"] * (1 - (it - 1) / num_iterations)

        rollout, obs, finished = collect_rollout(agent, envs, obs, n_steps, stats, run.device)
        step += steps_per_rollout
        advantages, returns = compute_gae(rollout, cfg["gamma"], cfg["gae_lambda"])
        info = ppo_update(agent, rollout, advantages, returns, cfg)

        info["std"] = agent.log_std.exp().mean().item()
        if finished:
            info["train_return"] = float(np.mean([ret for ret, _ in finished]))
        run.logger.log(info, step)

        if step >= next_eval:
            m = run.evaluate(agent, step)
            next_eval += cfg["eval_every"]
            print(f"step {step:7d}  eval_return {m['eval_return']:8.1f}  std {info['std']:.2f}  "
                  f"kl {info['approx_kl']:.4f}  clip {info['clip_frac']:.2f}")
    envs.close()
    return agent