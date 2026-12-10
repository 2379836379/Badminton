# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Export a native 125-observation badminton checkpoint as TorchScript."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game", help="Registered badminton task.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of two-player courts used to build the runner.")
parser.add_argument(
    "--output_dir",
    default=None,
    help="Directory for the exported model. Defaults to <checkpoint directory>/exported.",
)
parser.add_argument("--filename", default="policy_jit.pt", help="TorchScript output filename.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, export_policy_as_jit
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import load_weights, prepare_agent_cfg


EXPECTED_OBSERVATION_DIM = 125


def validate_checkpoint_observation_dim(checkpoint: str) -> None:
    """Reject checkpoints that were not trained with the 125-D observation."""
    payload = torch.load(checkpoint, weights_only=False, map_location="cpu")
    model_state = payload.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise RuntimeError(f"Checkpoint has no model_state_dict: {checkpoint}")
    actor_input = model_state.get("actor.0.weight")
    if actor_input is None or actor_input.ndim != 2:
        raise RuntimeError("Checkpoint has no valid actor.0.weight input layer.")
    checkpoint_dim = int(actor_input.shape[1])
    if checkpoint_dim != EXPECTED_OBSERVATION_DIM:
        raise RuntimeError(
            f"export_125.py only accepts {EXPECTED_OBSERVATION_DIM}-D checkpoints; "
            f"the supplied checkpoint uses {checkpoint_dim} observations."
        )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Strictly restore a native 125-D checkpoint and export TorchScript."""
    agent_cfg = prepare_agent_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    checkpoint = (
        retrieve_file_path(args_cli.checkpoint)
        if args_cli.checkpoint
        else get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    )
    checkpoint = os.path.abspath(checkpoint)
    output_dir = os.path.abspath(args_cli.output_dir or os.path.join(os.path.dirname(checkpoint), "exported"))
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, args_cli.filename)
    print(f"[INFO] Exporting checkpoint: {checkpoint}")
    print(f"[INFO] TorchScript output: {output_path}")
    validate_checkpoint_observation_dim(checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        policy_input_dim = int(runner.alg.policy.actor[0].in_features)
        if policy_input_dim != EXPECTED_OBSERVATION_DIM:
            raise RuntimeError(
                f"Current environment produces {policy_input_dim} policy observations; "
                f"export_125.py requires exactly {EXPECTED_OBSERVATION_DIM}."
            )
        load_weights(runner, checkpoint)
        policy_module = runner.alg.policy
        export_policy_as_jit(
            policy_module,
            policy_module.actor_obs_normalizer,
            output_dir,
            filename=args_cli.filename,
        )

        # Verify that the submitted artifact is independently loadable on CPU.
        policy = torch.jit.load(output_path, map_location="cpu")
        with torch.inference_mode():
            action = policy(torch.zeros(1, EXPECTED_OBSERVATION_DIM, dtype=torch.float32))
        if action.ndim != 2 or action.shape[0] != 1:
            raise RuntimeError(f"Unexpected TorchScript output shape: {tuple(action.shape)}")
        print(
            f"[INFO] TorchScript validation passed: "
            f"input=(1, {EXPECTED_OBSERVATION_DIM}), output={tuple(action.shape)}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
