"""RSL-RL API adapters shared by training and playback."""

import math
from importlib.metadata import version
from inspect import signature

import torch
from packaging.version import Version


def prepare_agent_cfg(cfg):
    """Migrate the Isaac Lab runner config when the installed release requires it."""
    installed_version = version("rsl-rl-lib")
    if Version(installed_version) < Version("3.0.1"):
        raise RuntimeError(f"RSL-RL >= 3.0.1 is required; found {installed_version}.")
    try:
        from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    except ImportError:
        return cfg
    return handle_deprecated_rsl_rl_cfg(cfg, installed_version)


def load_weights(runner, checkpoint):
    """Load a native checkpoint without restoring training state for playback."""
    if "load_cfg" in signature(runner.load).parameters:
        runner.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False})
    else:
        runner.load(checkpoint, load_optimizer=False)


def reset_action_noise(runner, noise_std: float) -> None:
    """Reset checkpointed exploration noise and its optimizer momentum."""
    if noise_std <= 0.0:
        raise ValueError(f"Action noise standard deviation must be positive, got {noise_std}.")
    policy = runner.alg.policy
    if getattr(policy, "state_dependent_std", False):
        raise ValueError("Balance-rescue noise reset does not support state-dependent standard deviation.")
    noise_param = policy.log_std if policy.noise_std_type == "log" else policy.std
    value = math.log(noise_std) if policy.noise_std_type == "log" else noise_std
    with torch.no_grad():
        noise_param.fill_(value)
    # Adam moments from the old checkpoint would otherwise immediately pull
    # the reset value back toward its previous exploration level.
    runner.alg.optimizer.state.pop(noise_param, None)
