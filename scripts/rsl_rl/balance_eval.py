# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate deterministic policy balance in fixed-duration, non-rally episodes."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="BadmintonLab-Game", help="Registered badminton task.")
parser.add_argument("--num_envs", type=int, default=100, help="Number of parallel two-player courts.")
parser.add_argument("--episodes", type=int, default=1000, help="Total number of court episodes to evaluate.")
parser.add_argument("--duration", type=float, default=10.0, help="Forced duration of every episode in seconds.")
parser.add_argument("--seed", type=int, default=12345, help="Evaluation seed; use one not used for training.")
parser.add_argument("--upright_height", type=float, default=0.60, help="Minimum root height for an upright sample.")
parser.add_argument("--upright_tilt_deg", type=float, default=25.0, help="Maximum tilt for an upright sample.")
parser.add_argument("--output", type=str, default=None, help="Optional path for the JSON report.")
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
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import badmintonlab_game.tasks  # noqa: F401
from badmintonlab_game.tasks.manager_based.badmintonlab_game.shared_policy_wrapper import SharedPolicyVecEnvWrapper

from common import load_weights, prepare_agent_cfg


def _wilson_lower(successes: int, total: int, z: float = 1.959963984540054) -> float:
    """Lower endpoint of a two-sided 95% Wilson binomial confidence interval."""
    if total <= 0:
        return float("nan")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    margin = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total))
    return (center - margin) / denominator


def _quantile(values: list[torch.Tensor], q: float) -> float:
    if not values:
        return float("nan")
    return torch.quantile(torch.cat(values), q).item()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Run a checkpoint for full ten-second episodes and report balance statistics."""
    if args_cli.num_envs <= 0 or args_cli.episodes <= 0 or args_cli.duration <= 0.0:
        raise ValueError("num_envs, episodes, and duration must all be positive.")

    agent_cfg = prepare_agent_cfg(cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = args_cli.duration
    env_cfg.terminations.rally_resolved = None
    env_cfg.seed = args_cli.seed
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
    env_cfg.log_dir = os.path.dirname(checkpoint)
    print(f"[INFO] Evaluating checkpoint: {checkpoint}")
    print(
        f"[INFO] Balance protocol: {args_cli.episodes} court episodes, "
        f"{args_cli.duration:.2f}s each, rally termination disabled, deterministic policy."
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        env = SharedPolicyVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        load_weights(runner, checkpoint)
        policy = runner.get_inference_policy(device=env.device)
        obs = env.get_observations()

        base_env = env.unwrapped
        steps_per_episode = int(base_env.max_episode_length)
        actual_duration = steps_per_episode * float(base_env.step_dt)
        if not math.isclose(actual_duration, args_cli.duration, rel_tol=0.0, abs_tol=base_env.step_dt + 1e-9):
            raise RuntimeError(
                f"Configured duration {args_cli.duration}s became {actual_duration}s "
                f"({steps_per_episode} steps at dt={base_env.step_dt})."
            )

        no_fall = torch.zeros(2, dtype=torch.long)
        fall_events = torch.zeros(2, dtype=torch.long)
        upright_samples = torch.zeros(2, dtype=torch.long)
        sample_counts = torch.zeros(2, dtype=torch.long)
        rp_rate_sq_sum = torch.zeros(2, dtype=torch.float64)
        vertical_speed_sq_sum = torch.zeros(2, dtype=torch.float64)
        first_fall_times: list[list[float]] = [[], []]
        tilt_samples: list[list[torch.Tensor]] = [[], []]
        height_samples: list[list[torch.Tensor]] = [[], []]

        completed = 0
        while completed < args_cli.episodes and simulation_app.is_running():
            take = min(args_cli.num_envs, args_cli.episodes - completed)
            fallen = torch.zeros((take, 2), dtype=torch.bool, device=env.device)
            fall_candidate_steps = torch.zeros((take, 2), dtype=torch.long, device=env.device)
            recovery_candidate_steps = torch.zeros((take, 2), dtype=torch.long, device=env.device)
            episode_falls = torch.zeros((take, 2), dtype=torch.long, device=env.device)
            first_fall_step = torch.full((take, 2), -1, dtype=torch.long, device=env.device)

            for step in range(steps_per_episode):
                heights = []
                tilts = []
                rp_rates = []
                vertical_speeds = []
                for robot in base_env._robots:
                    height = robot.data.root_pos_w[:take, 2] - base_env.scene.env_origins[:take, 2]
                    upright_cos = torch.clamp(-robot.data.projected_gravity_b[:take, 2], -1.0, 1.0)
                    heights.append(height)
                    tilts.append(torch.acos(upright_cos))
                    rp_rates.append(torch.linalg.vector_norm(robot.data.root_ang_vel_b[:take, :2], dim=-1))
                    vertical_speeds.append(robot.data.root_lin_vel_w[:take, 2])

                height = torch.stack(heights, dim=1)
                tilt = torch.stack(tilts, dim=1)
                rp_rate = torch.stack(rp_rates, dim=1)
                vertical_speed = torch.stack(vertical_speeds, dim=1)

                unstable = (height < base_env._fall_height) | (tilt > base_env._fall_tilt)
                stable = (height > base_env._recovery_height) & (tilt < base_env._recovery_tilt)
                fall_candidate = (~fallen) & unstable
                fall_candidate_steps = torch.where(
                    fall_candidate, fall_candidate_steps + 1, torch.zeros_like(fall_candidate_steps)
                )
                newly_fallen = (~fallen) & (fall_candidate_steps >= base_env._fall_persistence_steps)
                first_fall_step = torch.where(
                    newly_fallen & (first_fall_step < 0),
                    torch.full_like(first_fall_step, step),
                    first_fall_step,
                )
                episode_falls += newly_fallen.long()
                fallen |= newly_fallen
                fall_candidate_steps[newly_fallen] = 0

                recovery_candidate = fallen & stable
                recovery_candidate_steps = torch.where(
                    recovery_candidate, recovery_candidate_steps + 1, torch.zeros_like(recovery_candidate_steps)
                )
                newly_recovered = fallen & (
                    recovery_candidate_steps >= base_env._recovery_persistence_steps
                )
                fallen[newly_recovered] = False
                recovery_candidate_steps[newly_recovered] = 0

                upright = (height > args_cli.upright_height) & (
                    tilt < math.radians(args_cli.upright_tilt_deg)
                )
                for side in range(2):
                    tilt_samples[side].append(tilt[:, side].detach().cpu())
                    height_samples[side].append(height[:, side].detach().cpu())
                    upright_samples[side] += upright[:, side].sum().cpu()
                    sample_counts[side] += take
                    rp_rate_sq_sum[side] += torch.square(rp_rate[:, side]).sum().double().cpu()
                    vertical_speed_sq_sum[side] += torch.square(vertical_speed[:, side]).sum().double().cpu()

                with torch.inference_mode():
                    obs, _, _, _ = env.step(policy(obs))

            episode_falls_cpu = episode_falls.cpu()
            first_fall_step_cpu = first_fall_step.cpu()
            for side in range(2):
                no_fall[side] += (episode_falls_cpu[:, side] == 0).sum()
                fall_events[side] += episode_falls_cpu[:, side].sum()
                fallen_mask = first_fall_step_cpu[:, side] >= 0
                first_fall_times[side].extend(
                    (first_fall_step_cpu[fallen_mask, side].float() * base_env.step_dt).tolist()
                )
            completed += take
            print(f"[INFO] Completed {completed}/{args_cli.episodes} episodes.")

        if completed != args_cli.episodes:
            raise RuntimeError(f"Simulation stopped after {completed}/{args_cli.episodes} episodes.")

        players = []
        for side in range(2):
            first_fall = first_fall_times[side]
            players.append(
                {
                    "player": side,
                    "episodes": completed,
                    "no_fall_rate": no_fall[side].item() / completed,
                    "no_fall_rate_wilson_95_lower": _wilson_lower(no_fall[side].item(), completed),
                    "mean_fall_events_per_episode": fall_events[side].item() / completed,
                    "mean_first_fall_time_s_when_fallen": (
                        sum(first_fall) / len(first_fall) if first_fall else None
                    ),
                    "upright_fraction": upright_samples[side].item() / sample_counts[side].item(),
                    "tilt_mean_deg": math.degrees(torch.cat(tilt_samples[side]).mean().item()),
                    "tilt_p95_deg": math.degrees(_quantile(tilt_samples[side], 0.95)),
                    "tilt_max_deg": math.degrees(torch.cat(tilt_samples[side]).max().item()),
                    "root_height_p05_m": _quantile(height_samples[side], 0.05),
                    "root_height_mean_m": torch.cat(height_samples[side]).mean().item(),
                    "roll_pitch_rate_rms_rad_s": math.sqrt(
                        rp_rate_sq_sum[side].item() / sample_counts[side].item()
                    ),
                    "vertical_speed_rms_m_s": math.sqrt(
                        vertical_speed_sq_sum[side].item() / sample_counts[side].item()
                    ),
                }
            )

        report = {
            "checkpoint": checkpoint,
            "seed": args_cli.seed,
            "court_episodes": completed,
            "episode_duration_s": actual_duration,
            "steps_per_episode": steps_per_episode,
            "step_dt_s": float(base_env.step_dt),
            "rally_termination_disabled": True,
            "deterministic_policy": True,
            "fall_definition": {
                "root_height_below_m": base_env._fall_height,
                "tilt_above_deg": math.degrees(base_env._fall_tilt),
                "persistence_steps": base_env._fall_persistence_steps,
            },
            "upright_definition": {
                "root_height_above_m": args_cli.upright_height,
                "tilt_below_deg": args_cli.upright_tilt_deg,
            },
            "players": players,
        }
        print(json.dumps(report, indent=2))
        if args_cli.output:
            output = Path(args_cli.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[INFO] Wrote balance report: {output}")
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
