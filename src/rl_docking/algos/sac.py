"""Soft Actor-Critic, written from scratch.

    def train(run) -> agent,  agent.act(obs, deterministic=False) -> np.ndarray in [-1, 1]^act_dim

Tanh-squashed Gaussian actor, two critics with Polyak-averaged targets, entropy-regularised
targets with the min over the two target critics, and a learned temperature (alpha). One gradient
step per environment step. Optional, all off by default: reward scaling, a custom target entropy,
LayerNorm in the critics, and seeding the replay buffer with demonstrations (`demo_path`).
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Independent, Normal, TanhTransform, TransformedDistribution

from rl_docking.common import mlp
from rl_docking.common import ReplayBuffer        
from rl_docking.envs import EpisodeStats, make_env, space_dims



LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0   # std between ~2e-9 and ~7.4


class Actor(nn.Module):
    """obs -> tanh-squashed Gaussian over actions in (-1, 1)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, n_layers: int):
        super().__init__()
        # One shared body; the last layer outputs mean AND log_std for every action dimension.
        # (HW3 used separate heads; one net with 2*act_dim outputs is equivalent and simpler.)
        self.net = mlp(obs_dim, 2 * act_dim, hidden, n_layers)

    def forward(self, obs: torch.Tensor) -> TransformedDistribution:
        mean, log_std = self.net(obs).chunk(2, dim=-1)        # each (B, act_dim)

        # Unclamped, log_std can run off to -inf (std -> 0: log_prob explodes, entropy -> -inf)
        # or +inf (std huge: tanh saturates at +-1 and gradients vanish). Clamping keeps both sane.
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

        # Normal gives one log-prob PER action dimension: shape (B, act_dim).
        # Independent(..., 1) treats the last dim as one joint event, so log_prob sums over it
        # -> shape (B,). This is log pi(a|s) for the whole action vector.
        base = Independent(Normal(mean, log_std.exp()), 1)

        # tanh squashes samples into (-1, 1). TransformedDistribution also corrects the
        # log-prob for the squash: log pi(a) = log N(u) - sum log(1 - tanh(u)^2).
        # cache_size=1 remembers the pre-tanh u from the last rsample(), so log_prob(a)
        # doesn't have to invert tanh (atanh(+-1) = inf when a saturates).
        return TransformedDistribution(base, [TanhTransform(cache_size=1)])
    
    
class Critic(nn.Module):
    """(obs, action) -> Q(s, a), shape (B,)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, n_layers: int, layer_norm: bool = False):
        super().__init__()
        # layer_norm: LayerNorm after every hidden Linear. On docking the plain critic's Q drifted
        # to +56 while real returns were ~-50 (best possible ~+25); LayerNorm keeps Q bounded.
        # Refs: RLPD (Ball et al. 2023), Yue et al. NeurIPS 2023 on Q-value divergence.
        self.net = mlp(obs_dim + act_dim, 1, hidden, n_layers, layer_norm=layer_norm)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Concatenate along features: (B, obs_dim) + (B, act_dim) -> (B, obs_dim + act_dim).
        # squeeze(-1): (B, 1) -> (B,), so it lines up with rewards of shape (B,).
        # Without it, reward + gamma * q would broadcast (B,) + (B, 1) -> (B, B): no error,
        # just a silently wrong loss.
        return self.net(torch.cat([obs, action], dim=-1)).squeeze(-1)



class SACAgent(nn.Module):
    """Actor, two critics (+ frozen target copies) and a learned temperature."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: dict, device: torch.device):
        super().__init__()
        self.cfg, self.device = cfg, device
        hidden, n_layers = cfg["hidden"], cfg["n_layers"]

        self.actor = Actor(obs_dim, act_dim, hidden, n_layers)
        # ModuleList (not a Python list) so .to(device), .parameters() and state_dict() see them.
        layer_norm = cfg.get("critic_layer_norm", False)
        self.critics = nn.ModuleList([Critic(obs_dim, act_dim, hidden, n_layers, layer_norm) for _ in range(2)])
        # Targets start as exact copies and only ever change through the Polyak update, never an
        # optimizer. requires_grad_(False) makes that explicit and saves autograd work.
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)

        # Learn log(alpha), so alpha = exp(.) stays positive whatever the optimizer does.
        self.log_alpha = nn.Parameter(torch.tensor(float(np.log(cfg["init_alpha"]))))
        self.target_entropy = float(cfg.get("target_entropy", -act_dim))   # default -act_dim (SAC paper)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg["critic_lr"])
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["alpha_lr"])
        self.to(device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()      # a constant wherever it is used as a weight

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, obs_dim)
        dist = self.actor(obs_t)
        if deterministic:
            # TransformedDistribution -> .base_dist is the Independent -> .base_dist is the Normal.
            # Its mean is the pre-tanh mean; squash it the same way a sample would be.
            action = torch.tanh(dist.base_dist.base_dist.mean)
        else:
            action = dist.sample()
        return action.squeeze(0).cpu().numpy()        # (act_dim,)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs, action, reward = batch["obs"], batch["action"], batch["reward"]
        next_obs, done = batch["next_obs"], batch["done"]
        gamma, alpha = self.cfg["gamma"], self.alpha

        # ---- 1. critics ---------------------------------------------------------------------
        with torch.no_grad():
            next_dist = self.actor(next_obs)
            next_action = next_dist.sample()                       # a' ~ pi(.|s'), no grad needed
            next_log_prob = next_dist.log_prob(next_action)        # (B,)
            next_q = torch.stack([q(next_obs, next_action) for q in self.target_critics])  # (2, B)
            # Clipped double Q: take the smaller estimate to fight overestimation.
            # Soft value: subtract alpha * log pi, i.e. add the next state's entropy bonus.
            ## managing teh entropy term is important for stability. If alpha is too high, the agent will prioritize exploration too much and not learn effectively. If it's too low, the agent may converge prematurely to suboptimal policies.
            next_v = next_q.min(dim=0).values - alpha * next_log_prob                       # (B,)
            target = reward + gamma * (1.0 - done) * next_v                                 # (B,)

        qs = torch.stack([q(obs, action) for q in self.critics])  # (2, B)
        # Both critics regress onto the SAME target ((B,) expanded to (2, B)).
        critic_loss = F.mse_loss(qs, target.expand_as(qs))
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- 2. actor -----------------------------------------------------------------------
        dist = self.actor(obs)
        new_action = dist.rsample()                    # reparameterised: grad flows into the actor
        log_prob = dist.log_prob(new_action)           # (B,)
        q_new = torch.stack([q(obs, new_action) for q in self.critics]).min(dim=0).values
        # Maximise Q - alpha * log pi  <=>  minimise alpha * log pi - Q.
        actor_loss = (alpha * log_prob - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()                          # also leaves grads on the critics' weights...
        self.actor_opt.step()                          # ...but only the actor steps; critic_opt.zero_grad()
                                                       # clears those before the next critic step

        # ---- 3. temperature -----------------------------------------------------------------
        # Gradient wrt log_alpha = -(log_prob + target_entropy) = entropy - target_entropy:
        # entropy above target -> log_alpha goes down; below target -> goes up.
        alpha_loss = torch.zeros(())
        if self.cfg["auto_alpha"]:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        # ---- 4. target critics: Polyak averaging ----------------------------------------------
        tau = self.cfg["tau"]
        with torch.no_grad():
            for p, p_targ in zip(self.critics.parameters(), self.target_critics.parameters()):
                p_targ.lerp_(p, tau)                   # p_targ <- p_targ + tau * (p - p_targ)

        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "alpha_loss": alpha_loss.item(), "alpha": self.alpha.item(),
                "q_mean": qs.mean().item(), "entropy": -log_prob.mean().item()}



def train(run):
    cfg = run.cfg
    env = make_env(cfg["env_id"], seed=run.seed, **cfg.get("env_kwargs", {}))
    obs_dim, act_dim = space_dims(env)
    agent = SACAgent(obs_dim, act_dim, cfg, run.device)
    buffer = ReplayBuffer(obs_dim, act_dim, cfg["buffer_size"], run.device)
    stats = EpisodeStats()
    recent: list[float] = []          # returns of episodes finished since the last log line
    update_info: dict = {}

    # 0. optional: seed the buffer with expert transitions (e.g. MPC dockings recorded by
    #    scripts/mpc_demos.py). Random exploration almost never docks, so without them the
    #    critic has no example of what docking is worth. They are ordinary transitions: the
    #    FIFO keeps them until buffer_size newer ones push them out (never, for 1M > total_steps).
    if cfg.get("demo_path"):
        demos = np.load(cfg["demo_path"])
        for o, a, r, o2, d in zip(demos["obs"], demos["action"], demos["reward"], demos["next_obs"], demos["done"]):
            buffer.add(o, a, cfg.get("reward_scale", 1.0) * r, o2, d)    # same scaling as live data
        print(f"buffer seeded with {len(buffer)} demo transitions from {cfg['demo_path']}")

    obs, _ = env.reset(seed=run.seed)
    for step in range(1, cfg["total_steps"] + 1):
        # 1. act: uniform random first (fills the buffer with diverse data), then the policy
        if step <= cfg["random_steps"]:
            action = env.action_space.sample()
        else:
            action = agent.act(obs)                      # stochastic: SAC explores by sampling

        # 2. step
        next_obs, reward, terminated, truncated, _ = env.step(action)

        # 3. store. done = terminated ONLY: at a time limit the future still exists, so the
        #    target must keep bootstrapping from Q(next_obs, a'). next_obs here is the real
        #    last state (single env, no autoreset).
        buffer.add(obs, action, cfg.get("reward_scale", 1.0) * reward, next_obs, float(terminated))

        # 4. bookkeeping for the training-return curve
        recent += [ret for ret, _ in stats.update(reward, terminated, truncated)]

        # 5. reset on EITHER flag: the episode is over for data collection
        obs = env.reset()[0] if (terminated or truncated) else next_obs

        # 6. one gradient step per environment step once there is enough data
        if step >= cfg["training_starts"]:
            update_info = agent.update(buffer.sample(cfg["batch_size"]))

        # 7. log training metrics
        if step % cfg["log_every"] == 0:
            metrics = dict(update_info)
            if recent:
                metrics["train_return"] = float(np.mean(recent))
                recent = []
            run.logger.log(metrics, step)

        # 8. evaluate the deterministic policy
        if step % cfg["eval_every"] == 0:
            m = run.evaluate(agent, step)
            print(f"step {step:7d}  eval_return {m['eval_return']:8.1f}  "
                  f"alpha {update_info.get('alpha', float('nan')):.3f}")

    env.close()
    return agent
