# 🛰️ Orbital Docking RL

![Docking from the same start: PPO, SAC, MPC and LQR](results/media/docking.gif)

A chaser spacecraft starts 20 to 100 m behind a target in a 400 km orbit and has to dock: reach a 0.5 m capture zone at under 2 cm/s, without hitting the docking port fast. This repository compares two reinforcement learning agents written from scratch (PPO and SAC) with two classical controllers (LQR and a constrained MPC) on the same docking environment, the same 100 starting positions and the same stress tests, and then makes PPO follow the approach rules with constrained RL (constraints as terminations).

## Results

![Docking success, fuel and approach-rule violations](results/evaluation.png)

Final policies, no exploration noise, 100 fresh starts each. PPO and SAC were trained with 5 random seeds; numbers are the mean ± spread over seeds. The all-seeds SAC row is pulled down by one seed that never learned to dock (0 %, 804 cm/s); the second SAC row shows what a SAC run that does learn looks like.

| Controller | Docked | Fuel (Δv) | Time | Outside the 30° approach cone | Faster than the glide slope |
|---|---|---|---|---|---|
| MPC (cone + glide-slope constraints) | 100 % | **7.7 cm/s** | 44 min | 0 % | 0 % |
| LQR (balanced tuning) | 100 % | 90 cm/s | 8.4 min | 0 % | 93 % |
| PPO + curriculum | **100 ± 0 %** | 88 ± 3 cm/s | **3.5 min** | 7 ± 3 % | 96 % |
| PPO | **100 ± 0 %** | 87 ± 9 cm/s | 3.6 min | 12 ± 8 % | 96 % |
| SAC + 20 MPC demonstrations, all 5 seeds | 78 ± 39 % (seeds: 100, 89, 100, 0, 100) | 263 ± 271 cm/s | 23 min | 49 % | 80 % |
| SAC + 20 MPC demonstrations, the 3 seeds that learned fully | 100 ± 0 % | 114 ± 9 cm/s | 4.8 min | 41 ± 16 % | 98 % |
| Stable-Baselines3 PPO (sanity check) | 100 ± 0 % | 92 cm/s | 3.4 min | 13 % | 96 % |
| **PPO + CaT (approach rules as terminations)** | **100 ± 0 %** | 35 ± 7 cm/s | 30 min | **0 %** | 18 ± 15 % |

### Learning speed

![Docking success during training](results/learning_curves.png)

| Method | Environment steps until the first 100 % evaluation (5 seeds) |
|---|---|
| SAC + 20 MPC demonstrations | 70k to 245k on 4 seeds; 1 seed never docked in 300k |
| PPO + curriculum | 330k to 460k |
| PPO | 460k to 1.15M |

### Robustness

![Noisy navigation: PPO docks, MPC drifts away](results/media/nav_noise.gif)

Every controller still believes the nominal model; the world it flies in is perturbed. 10 starts per scenario (100 for "none"). PPO + curriculum and PPO + CaT = all five trained policies, fuel averaged over them; SAC = the three seeds that docked 100 % in the evaluation.

| Perturbation | MPC docked (fuel) | LQR docked (fuel) | PPO + curriculum docked (fuel) | PPO + CaT docked (fuel) | SAC docked (fuel) |
|---|---|---|---|---|---|
| none | 100 % (8 cm/s) | 100 % (96) | 100 % (88) | 100 % (35) | 100 % (115 to 123) |
| full nonlinear two-body gravity | 100 % (8) | 100 % (96) | 100 % (91) | 100 % (38) | 100 % (115 to 123) |
| thrusters 10 % too strong | 100 % (9) | 100 % (89) | 100 % (84) | 100 % (35) | 100 % (105 to 114) |
| **thrusters 20 % too weak** | 100 % (10) | 100 % (115) | **90 %** (111) | 100 % (46) | 100 % (142 to 173) |
| thrust misaligned by 5° | 100 % (8.5) | 100 % (96) | 100 % (91) | 100 % (38) | 100 % (115 to 123) |
| thrusters fail on 10 % of steps | 100 % (10) | 100 % (104) | 100 % (100) | 100 % (42) | 100 % (132 to 143) |
| **noisy navigation (5 cm, 2 mm/s)** | **30 %** (74) | 100 % (100) | 100 % (91) | 100 % (92) | 100 % (115 to 125) |
| start 100 to 150 m away (agents trained on 20 to 100 m) | 100 % (19) | 100 % (176) | 100 % (136) | 100 % (77) | 97 % (177 to 234) |

### SAC needed demonstrations

![SAC training return with and without the fixes](results/sac_fixes.png)

Plain SAC never docked: its training episodes kept ending out of bounds. Seeding the replay buffer with 20 MPC dockings (5,333 transitions) was the only change that worked; LayerNorm in the critics, alone or with the demonstrations, did not help here.

### What the results show

- **PPO docked from every start on every seed**, and arrived in 3.5 minutes. In the stress tests it docked everywhere except with thrusters 20 % too weak, where 5 of 50 runs (two of the five policies) crashed: it brakes at the last moment, and the weaker burn comes up short. An independent PPO (Stable-Baselines3) with the same settings gives the same numbers, so the result is not an artefact of this implementation.
- **PPO and SAC were never trained to follow the approach rules.** Their reward has no cone or glide-slope term; only the arrival speed is enforced, through the 2 cm/s capture rule. They fly in fast and brake at the end, which is why they break the glide slope on about 96 % of steps and are 12 times faster than MPC, which obeys both rules as hard constraints. The time and fuel comparison with MPC is therefore not like for like.
- **MPC is still the best controller wherever it works**: about 11 times less fuel than PPO and no approach-rule violations at all. It is also the slowest (44 minutes, a deadline chosen for fuel).
- **MPC fails under noisy navigation (30 % docked)**: close to the target the noisy state makes its hard constraints infeasible on about two thirds of the steps, its fallback is zero thrust, and it drifts away. The learned policy has no constraints to violate and keeps docking.
- **SAC learns about 4 to 5 times faster than plain PPO in environment steps (medians), but is far less reliable**: one seed in five never docked, and two collapsed for a while late in training. It also only worked with expert demonstrations. The SAC policies that did learn were robust too: 100 % in every stress test except one far-start episode (29 of 30), using about 30 % more fuel than PPO.
- **The curriculum (start close, move out with success) makes PPO learn faster and more evenly** (330k to 460k steps instead of 460k to 1.15M) but is not necessary once the reward and success rule are right.

How the environment, reward and success rule were designed, what went wrong on the way and why each fix worked: **[docs/details.md](docs/details.md)**.

### Why the approach rules need constrained RL

PPO breaks the glide slope on 93 % of steps: about 3 times the speed limit far out and 10 to 17 times inside 10 m, where it still moves at 17 cm/s against a limit of about 1 cm/s. It accelerates to about 38 cm/s, cruises, and brakes on its last step, which is also where most of its fuel goes.

Adding the rules to the reward as a per-step penalty does not fix this, for any weight tried (curriculum PPO, 1.5M steps each, [results/reward_shaping_sweep.csv](results/reward_shaping_sweep.csv)):

| Penalty per broken rule per step | Docked | What it learns |
|---|---|---|
| 0 (the agents above) | 100 % | rushes in, ignores the glide slope |
| 0.5 to 1 | 0 % | obeys the rules by parking 17 to 40 m away |
| 2 | 0 % | flies out of bounds on purpose: one −50 is cheaper than paying every step |

Near the target the speed limit is about 1 cm/s, so almost every exploratory step there breaks it; the region around the goal becomes a penalty minefield and staying out is the best deal the reward offers. A higher discount factor (0.999) and removing the time penalty did not change this (the time penalty turned out to be unnecessary even for the unconstrained agent). No fixed weight gives both docking and compliance, so the rules need constrained RL.

### Constrained RL: PPO + CaT

![PPO rushes in and brakes at the end; PPO + CaT follows the glide slope down](results/media/glide_slope.gif)

Constraints as terminations (CaT): breaking a rule ends the episode with a probability δ that grows with the size of the violation, so a violation costs part of everything still to come instead of a fixed penalty. Here δ is measured against 80 % of the real limits (a safety margin) and enters PPO's advantage estimate as a soft termination; the reward itself has no rule terms. Same 100 starts, 5 seeds each ([results/constrained_table.csv](results/constrained_table.csv)):

| | Docked | Fuel (Δv) | Time | Steps faster than the glide slope | More than 1.5× too fast | Speed vs limit inside 10 m | Outside the cone | Stress-test crashes |
|---|---|---|---|---|---|---|---|---|
| MPC (hard constraints) | 100 % | **7.7 cm/s** | 44 min | 0 % | 0 % | at most 1× | 0 % | none, but 30 % docked under noisy navigation |
| PPO + curriculum | 100 % | 88 cm/s | 3.5 min | 96 % | 92 % | 14× | 7 % | 5 of 350 |
| **PPO + CaT** | **100 %** | **35 cm/s** | 30 min | **18 %** | **7 %** | **0.7×** | **0 %** | **0 of 350** |

- **CaT makes PPO follow the approach rules and still dock every time.** Inside 10 m it flies at about 0.7 times the speed limit instead of 14 times, never leaves the cone, and uses 60 % less fuel, because it no longer sprints and brakes.
- **The rules make it safer, measured:** every stress-test crash in this repository comes from a policy that rushes in and depends on a hard final braking burn. PPO + CaT docked in all 350 stress runs, including noisy navigation, where MPC docks 30 % of the time.
- **It is not as strict or as frugal as MPC:** one of the five seeds is noticeably looser on the glide slope (45 % of steps over), and the fuel is still about 4.5 times MPC's.
- **The details of δ matter.** If δ reaches its maximum too early, or gives a fixed minimum for any violation, slowing down earns nothing and PPO rushes even harder. A separate success critic (SCoCaT) did not help here: it addresses agents that park outside the goal, which never happened in this setting, and plain CaT works better. See [the details](docs/details.md#constrained-rl-constraints-as-terminations-cat).

## Code layout

| Path | Contents |
|---|---|
| `src/rl_docking/docking_env.py` | the docking environment (`CWDocking-v0`): CW dynamics, observation, reward, soft-capture success rule, approach-rule costs |
| `src/rl_docking/curriculum.py` | reverse-curriculum wrapper (`CWDockingCurriculum-v0`) |
| `src/rl_docking/algos/ppo.py`, `sac.py` | PPO (with optional CaT and a success critic) and SAC from scratch |
| `src/rl_docking/cw_dynamics.py`, `controllers.py` | Clohessy–Wiltshire dynamics, two-body truth model, LQR and MPC |
| `src/rl_docking/train.py`, `evaluate.py` | training from a YAML config, controller-agnostic evaluation |
| `configs/` | the four training setups |
| `scripts/evaluate_all.py` | the comparison table and per-episode results |
| `scripts/stress_test.py` | perturbed-world tests |
| `scripts/constrained_eval.py` | PPO vs PPO + CaT vs LQR: approach-rule compliance, nominal and under every stress test |
| `scripts/mpc_demos.py` | records MPC dockings for SAC's replay buffer |
| `scripts/sb3_check.py` | Stable-Baselines3 PPO with the same settings |
| `scripts/figures.py`, `scripts/animate.py` | figures and GIFs |
| `results/runs/` | all 20 trained agents (weights, config, training log) and the SAC ablation logs |
| `tests/` | dynamics against two-body gravity, environment rules, curriculum, CaT, plumbing |

## Run it

```bash
uv sync
uv run pytest
uv run python scripts/evaluate_all.py --only learned     # the trained agents, about 2 minutes
uv run python scripts/evaluate_all.py --only baselines   # LQR and MPC, about 20 minutes
uv run python scripts/stress_test.py --episodes 10       # about 1 hour (MPC solves a problem every step)
uv run python scripts/constrained_eval.py                # PPO vs PPO + CaT, about 20 minutes
uv run python scripts/figures.py && uv run python scripts/animate.py
```

Train an agent yourself (PPO: about 5 minutes on one CPU core; SAC: about 70 minutes):

```bash
uv run python -m rl_docking.train --config configs/ppo_docking_curriculum.yaml --seed 0 --cpu
uv run python -m rl_docking.train --config configs/sac_docking.yaml --seed 0 --cpu
uv run python -m rl_docking.train --config configs/ppo_docking_cat.yaml --seed 0 --cpu   # about 7 minutes
```

## References

- W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for Satellite Rendezvous", *Journal of the Aerospace Sciences*, 1960.
- J. Schulman et al., "Proximal Policy Optimization Algorithms", 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- T. Haarnoja et al., "Soft Actor-Critic Algorithms and Applications", 2018. [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)
- S. Huang et al., "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track, 2022. [link](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- C. Florensa et al., "Reverse Curriculum Generation for Reinforcement Learning", CoRL 2017. [arXiv:1707.05300](https://arxiv.org/abs/1707.05300)
- A. Nair et al., "Overcoming Exploration in Reinforcement Learning with Demonstrations", ICRA 2018. [arXiv:1709.10089](https://arxiv.org/abs/1709.10089)
- P. J. Ball et al., "Efficient Online Reinforcement Learning with Offline Data" (RLPD), ICML 2023. [arXiv:2302.02948](https://arxiv.org/abs/2302.02948)
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations", *JMLR*, 2021.
- E. Chane-Sane et al., "CaT: Constraints as Terminations for Legged Locomotion Learning", IROS 2024.
- A. Arora, R. Marsal I Castan, M. El-Hariry and M. Olivares-Mendez, "SCoCaT: Success Conditioned Constrained Reinforcement Learning for Spacecraft Docking", CoRL 2026. [code](https://github.com/snt-spacer/scocat-cstr-RL-docking)
- J. B. Rawlings, D. Q. Mayne and M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., 2017.
