# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


_T1_MOTION_DIR = str(Path(__file__).resolve().parents[1] / "data" / "t1")


@configclass
class AmpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "AMPPPO"

    amp_motion_dir: str = _T1_MOTION_DIR
    # The eight directional footwork clips: forward/back, left/right, and
    # four diagonal approaches. Keep receiving/idle/serve clips out of this
    # footwork-focused AMP phase.
    amp_motion_pattern: str = "*_step_*_FINAL.npz"
    amp_transition_steps: int = 4
    amp_reward_dt: float = 0.02
    amp_hidden_dims: list[int] = [256, 128]
    amp_learning_rate: float = 3.0e-5
    amp_style_reward_weight: float = 0.10
    amp_reward_clip: float = 1.0
    amp_policy_samples_per_step: int = 256
    amp_batch_size: int = 512
    amp_discriminator_updates: int = 1
    amp_discriminator_update_interval: int = 2
    amp_replay_rollouts: int = 8
    amp_expert_noise_std: float = 0.02
    amp_gradient_penalty: float = 10.0
    amp_logit_regularization: float = 0.001
    amp_freeze_discriminator: bool = False


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 500
    experiment_name = "badmintonlab_game"
    # Temporarily increase resumed exploration during the footwork-rescue phase.
    # Restore to 0.2 when normal joint hitting/balance fine-tuning resumes.
    resume_noise_std: float | None = 0.3
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.3,
        noise_std_type="log",
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = AmpPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0002,
        num_learning_epochs=5,
        num_mini_batches=16,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
