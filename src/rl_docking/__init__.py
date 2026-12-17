"""rl_docking: a CW docking environment, an attitude pointing task, PPO and SAC from scratch, and LQR/MPC baselines."""

import gymnasium as gym

# Register the docking env so gym.make("CWDocking-v0") / make_env("CWDocking-v0") work.
# Any keyword of DockingEnv can be passed through make(), e.g. make_env("CWDocking-v0", obs_mode="rich").
if "CWDocking-v0" not in gym.registry:
    gym.register(id="CWDocking-v0", entry_point="rl_docking.docking_env:DockingEnv")
if "CWDockingCurriculum-v0" not in gym.registry:
    # same env, but docking tolerances start lenient and tighten with success (training only)
    gym.register(id="CWDockingCurriculum-v0", entry_point="rl_docking.curriculum:make_curriculum_env")
if "Pointing-v0" not in gym.registry:
    # turn a rigid spacecraft to face a (possibly tumbling) target orientation and hold it
    gym.register(id="Pointing-v0", entry_point="rl_docking.pointing_env:PointingEnv")
