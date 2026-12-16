# Details: environment, training and what went wrong

[Back to the README](../README.md)

## The environment

### Dynamics

The chaser moves in the target's local frame (LVLH): **x** radial (away from Earth), **y** along-track (direction of motion), **z** cross-track. Close to a target in a circular orbit, relative motion follows the Clohessy–Wiltshire equations,

```
x'' =  3n² x + 2n y' + a_x
y'' = −2n x'          + a_y
z'' = −n² z           + a_z
```

with n the target's orbital rate (one orbit = 92.6 minutes at 400 km) and a the thrust acceleration. The environment steps them with an exact zero-order-hold discretisation, s(k+1) = A_d s(k) + B_d u(k), every **10 s**. A test checks this against full two-body integration of both spacecraft. At docking range (under 150 m) the two agree to millimetres, which is why the "full nonlinear gravity" stress test changes nothing.

### Episode

| | |
|---|---|
| Start | at rest, 20 to 100 m away, inside a 30° cone behind the target (random direction) |
| Action | thrust per axis in [−1, 1] × 10 mm/s² (about 1 N on a 100 kg spacecraft); one full step changes velocity by up to 10 cm/s |
| Time limit | one orbit, 555 steps (truncation) |
| Success | end a step inside the 0.5 m capture zone at under 2 cm/s, or touch the 0.1 m port gently |
| Crash | the path during a step touches the 0.1 m port at 2 cm/s or more |
| Out of bounds | more than 200 m away |

**Observation (10 numbers):** position / 100 m, velocity / 0.1 m/s, the unit direction to the chaser, and log(distance).

### The soft-capture success rule

The first version treated the 0.5 m sphere as a wall: crossing it slowly was a dock, crossing it fast was a crash. That boundary was imaginary, and it made the last push an irreversible gamble. A policy whose arrival speed was uncertain by about the size of the safe window learned to stop just outside instead.

The final rule follows how real docking systems work: a **capture zone** you may enter at any speed and brake inside, and a small **port** that you must not hit fast. A crash only happens at real contact. Collision checking is continuous: the step is treated as a straight segment, so a fast chaser cannot pass through the port between two samples.

### Reward

| Term | Value | Purpose |
|---|---|---|
| Progress | +10 per 100 m closer (−10 per 100 m away) | dense guidance; telescopes over an episode, so it cannot be farmed |
| Fuel | −0.1 per step at full thrust on one axis | prefer coasting |
| Time | −0.01 per step | waiting forever is not free |
| Docked | +20 | |
| Crash | −10 | |
| Out of bounds | −50 | larger than anything left to lose, so quitting never pays |
| Speed near the target | off (weight 0) | see below |
| Approach-rule costs | off (weight 0), always measured | see below |

**Approach rules**, the same ones the MPC enforces as hard constraints:
- **Cone:** stay within 30° of the approach axis, outside the capture zone.
- **Glide slope:** speed at most 0.5 cm/s + 0.2 cm/s per metre of along-track distance.

Every step reports both rules as 0/1 costs, so violations are measured even when they are not in the reward.

## Training setups

| Setup | Algorithm details |
|---|---|
| **PPO** | 8 parallel envs × 1024 steps per update, 10 epochs, 32 minibatches, 2 × 64 network, γ 0.995, λ 0.95, clip 0.2, learning rate 3e-4 annealed, 1.5M steps |
| **PPO + curriculum** | the same, trained through the curriculum wrapper (below); evaluated on the real task |
| **PPO + CaT** | PPO + curriculum with constraints as terminations (below): p_max 0.5, full δ at 20× the limit, 0.8 safety margin; no time penalty; 5 seeds |
| **SAC + MPC demonstrations** | 2 × 256 networks, batch 256, γ 0.995, automatic temperature (target entropy −3), one update per env step, 300k steps; replay buffer seeded with 20 MPC dockings (5,333 transitions) |

**Curriculum** (reverse curriculum, Florensa et al. 2017):
- One difficulty knob d in [0, 1] interpolates the start distance (2 to 10 m → 20 to 100 m) and the docking speed limit (10 → 2 cm/s). The 0.5 m capture radius stays real throughout.
- d rises by 0.1 when at least half of the last 30 training episodes docked, and falls by 0.1 below 20 % (as in Isaac Lab's terrain curriculum).

## What went wrong, and why each fix worked

These are in the order they happened. Each describes the policy's behaviour, the cause, and the fix.

1. **It quit on purpose.** Flying out of bounds ended the episode for −10, which was cheaper than paying small per-step penalties for the rest of the episode. *Fix:* out of bounds −50, a +20 docking bonus and a small time penalty, so quitting can never beat trying.

2. **It parked.** With no way to quit, the policy hovered at 20 m. Docking was rare enough under random exploration that it never discovered the bonus. *Fix (partly):* the curriculum, which starts some episodes close enough that docking happens by accident.

3. **It output the same thrust everywhere.** Position / 100 m is about 0.02 at 2 m, so the network could not tell near states apart. *Fix:* add the unit direction and log(distance) to the observation. That gives equal detail at every range.

4. **It parked at the edge of the training capture zone.** When the curriculum also eased the capture radius, the policy learned to stop right at its training edge. *Fix:* keep the real radius from the start and ease only the start distance and speed limit.

5. **It retreated to about 17 m.** A speed penalty that grows near the target is the reward-shaped version of a glide slope. For a policy that is still noisy, it made the region near the target three to four times more expensive than staying away, and the policy learned that before it learned to dock. *Fix:* remove it (weight 0). The crash rule already forces a slow arrival.

6. **It learned to dock 100 %, then collapsed.**
   - Once the curriculum reached the real 2 cm/s limit, every seed fell from 100 % to 0 %. It parked about 8 cm outside the old docking sphere and relied on exploration noise for the final push.
   - A sweep from that spot showed the problem: pushes of 0.02 to 0.20 of full thrust dock, 0.22 or more crash. The safe window was the same size as the policy's noise (σ 0.14).
   - *Fix:* the soft-capture success rule above. After it, no seed collapsed, with or without the curriculum.

7. **Adding the approach-rule costs back does not enforce the glide slope.**

   | Weight on the cone and glide-slope costs | Docked | Outside the cone | Faster than the glide slope |
   |---|---|---|---|
   | 0.1 per broken rule per step | 100 % | **0 %** | 92 % |
   | 0.02 per broken rule per step | 100 % | 3 % | 94 % |

   - The cone is cheap to respect: the straight line to the target is inside it.
   - The glide slope is not. A compliant approach takes about 266 steps (−2.7 in time penalty), while rushing in takes about 22 steps that break the rule (−2.2 in rule costs).
   - A per-step cost on how fast you go is a cost on time spent, and a fast agent spends little time. Hard approach rules need constrained RL, such as constraints treated as terminations or a Lagrangian method, not a weight.

8. **SAC never docked until it saw demonstrations.**
   - Plain SAC's training episodes kept ending out of bounds. Random exploration almost never docks, so the replay buffer had nothing to learn the value of docking from. The critic's value estimates grew while real returns stayed at the out-of-bounds level.
   - Scaling the rewards, lowering the temperature, or removing the curriculum did not help. Neither did LayerNorm in the critics, a standard fix for diverging critics, alone or combined with demonstrations.
   - Seeding the buffer with 20 MPC dockings worked on 4 of 5 seeds.
   - A caveat on reading SAC's critic values: they include the expected entropy bonus (about α × entropy / (1 − γ)), so they can sit above the best achievable return without being wrong.

## Robustness: why MPC fails under noisy navigation

- With 5 cm and 2 mm/s noise on the measured state, the MPC's optimisation problem is infeasible on 57 to 68 % of steps, starting 3 to 14 m from the target.
- Near the target, the glide slope allows only 0.5 to 1.5 cm/s, and the noisy state often appears to break it already, or to be outside the cone. When there is no feasible plan, the controller returns zero thrust; the chaser drifts on its orbit and never recovers.
- A flight MPC would use a state estimator (a Kalman filter) and soft constraints with a penalty. Both are standard; neither is in this comparison.

## Constrained RL: constraints as terminations (CaT)

### How it works here

- **The environment reports a termination probability δ every step** (`info["cat_delta"]`). The episode does not actually stop; δ only enters training.
- **Violation sizes, not 0/1:** glide slope (speed − limit) / limit; cone (sideways distance − allowed) / max(allowed, 0.5 m), off inside the capture zone. The worst of the two decides.
- **δ = p_max · min(1, violation / 19):** it grows linearly up to p_max = 0.5 at 20 times the limit.
- **Safety margin:** violations are measured against 80 % of the real limits (`cat_margin: 0.8`), so the policy settles under the real ones. The same idea as constraint tightening in robust MPC.
- **In PPO's GAE**, a step with violation probability δ keeps only (1 − δ) of its future: `cat_done = max(terminated, δ)` multiplies both the bootstrapped value and the λ-chain. On the step an episode ends, δ is read from `final_info` (same-step autoreset).
- **Training reward:** no approach-rule costs, no speed penalty, no time penalty. Evaluation runs on the plain environment, so scores compare directly with PPO.

### What we tried on the way (3 seeds each)

| Variant | Docked | Fuel (cm/s) | Speed vs glide limit (median) | What happened |
|---|---|---|---|---|
| δ full at 2× the limit | 100 % | 125 to 138 | 8.5× | **rushed harder:** PPO flies at 3 to 17× the limit, so δ was already at its maximum; slowing down earned nothing, only fewer violating steps did |
| δ full at 20×, p_max 0.2 | 100 % | 43 | 1.8× | slows down |
| δ full at 20×, p_max 0.5 | 100 % | 38 | 1.2× | **rides the limit:** being 1 % over costs almost nothing |
| + minimum δ for any violation (0.05) | 100 % | 73 | 5.9× | rushes again: δ is nearly flat near the limit, the same saturation from the other end |
| SCoCaT (CaT + success critic) | 100 % | 89 | 5.5× | rushes: the success critic learns γ^(steps to dock), so its advantage pays for docking sooner |
| **+ safety margin 0.8 (final)** | **100 %** | **35** | **0.8×** | settles under the limit |

**Lessons:**
- **δ has to keep growing over the violation sizes the policy actually visits.** If it saturates, or is flat near zero, the cheapest way to cut risk is to break the rules for fewer steps, which means going faster.
- **We never saw the "park outside the goal" failure that SCoCaT is designed to fix**, probably thanks to the curriculum and the soft-capture rule. In this setting the success critic does not help, and plain CaT works better.

### Why the rules matter

The stress test shows the reason for the glide slope directly. Across all variants, every failure was a crash into the port with thrust 20 % weak or thrusters dropping out, by a fast policy whose final braking burn came up short. The slow, constrained policies docked in every perturbed world.

## Limitations

- **Plain PPO and SAC ignore the glide slope and use about 11 times the MPC's fuel.** PPO + CaT follows the rules mostly (not as strictly as MPC's hard constraints) and still uses about 4.5 times MPC's fuel; one of its five seeds is noticeably looser on the glide slope.
- **Translation only (3 degrees of freedom), true or lightly noisy state, a target that does not rotate.**
- **SAC's results depend on expert demonstrations, and its seeds vary widely.** Five seeds are enough to see that, not to pin down the spread.
- **The stress test used 10 starts per scenario.** MPC and LQR: one controller each; PPO + curriculum and PPO + CaT: all five policies (`scripts/constrained_eval.py`); SAC: the three seeds that learned fully.
