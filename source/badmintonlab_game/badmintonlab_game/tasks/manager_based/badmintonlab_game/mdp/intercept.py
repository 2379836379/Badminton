from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def predict_intercept_from_state(
    position_w: torch.Tensor,
    velocity_w: torch.Tensor,
    sweet_pos_w: torch.Tensor,
    origins: torch.Tensor,
    court,
    side: int,
    horizon: float,
    prediction_dt: float,
    min_height: float,
    max_height: float,
    shuttle_mass: float,
    shuttle_drag_k: float,
    gravity_z: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-only implementation shared by observations and reward state."""
    position_w = position_w.clone()
    velocity_w = velocity_w.clone()
    count = position_w.shape[0]
    best_point_w = torch.zeros_like(position_w)
    best_time = torch.zeros(count, device=position_w.device, dtype=position_w.dtype)
    best_required_speed = torch.full_like(best_time, torch.inf)
    valid_any = torch.zeros(count, device=position_w.device, dtype=torch.bool)

    dt = max(float(prediction_dt), 1.0e-4)
    steps = max(int(round(float(horizon) / dt)), 1)
    drag_over_mass = float(shuttle_drag_k) / max(float(shuttle_mass), 1.0e-8)
    gravity = torch.zeros_like(position_w)
    gravity[:, 2] = float(gravity_z)
    sign = 1.0 if side == 0 else -1.0
    half_width = court.singles_half_width

    for step in range(1, steps + 1):
        acceleration = gravity - drag_over_mass * torch.linalg.norm(
            velocity_w, dim=-1, keepdim=True
        ) * velocity_w
        velocity_w = velocity_w + acceleration * dt
        position_w = position_w + velocity_w * dt
        local = position_w - origins
        canonical_x = sign * local[:, 0]
        candidate = (
            (canonical_x < court.net_x)
            & (canonical_x >= -court.half_length)
            & (local[:, 1].abs() <= half_width)
            & (local[:, 2] >= min_height)
            & (local[:, 2] <= max_height)
        )
        time_to_intercept = step * dt
        distance = torch.linalg.norm(position_w - sweet_pos_w, dim=-1)
        required_speed = distance / max(time_to_intercept, 1.0e-6)
        better = candidate & (required_speed < best_required_speed)
        best_required_speed = torch.where(better, required_speed, best_required_speed)
        best_point_w = torch.where(better.unsqueeze(-1), position_w, best_point_w)
        best_time = torch.where(better, torch.full_like(best_time, time_to_intercept), best_time)
        valid_any |= candidate

    return best_point_w, best_time, valid_any


def predict_intercept_state(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    shuttle_cfg: SceneEntityCfg,
    side: int,
    horizon: float = 0.6,
    prediction_dt: float = 0.02,
    min_height: float = 0.5,
    max_height: float = 2.0,
    shuttle_mass: float = 0.00519,
    shuttle_drag_k: float = 0.00110,
    gravity_z: float = -9.81,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Predict a reachable shuttle point using the match flight model.

    Candidate points must be inside the receiver's singles half and within the
    configured hitting-height interval.  The selected point minimizes the
    required average racket speed ``distance / time_to_intercept``.

    Returns:
        World-frame intercept point, time-to-intercept in seconds, and a valid
        mask.  Invalid rows contain zeros for both point and time.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    shuttle: RigidObject = env.scene[shuttle_cfg.name]
    sweet_pos_w = robot.data.body_pos_w[:, asset_cfg.body_ids[0]]
    return predict_intercept_from_state(
        shuttle.data.root_pos_w,
        shuttle.data.root_lin_vel_w,
        sweet_pos_w,
        env.scene.env_origins,
        env.cfg.court,
        side,
        horizon,
        prediction_dt,
        min_height,
        max_height,
        shuttle_mass,
        shuttle_drag_k,
        gravity_z,
    )


def predicted_intercept_observation(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    shuttle_cfg: SceneEntityCfg,
    side: int,
    horizon: float = 0.6,
    prediction_dt: float = 0.02,
    min_height: float = 0.5,
    max_height: float = 2.0,
    shuttle_mass: float = 0.00519,
    shuttle_drag_k: float = 0.00110,
    gravity_z: float = -9.81,
) -> torch.Tensor:
    """Return ``[intercept_position_b(3), normalized_time, valid]``."""
    if all(hasattr(env, name) for name in ("intercept_point_w", "intercept_time", "intercept_valid")):
        point_w = env.intercept_point_w[:, side]
        time_s = env.intercept_time[:, side]
        valid = env.intercept_valid[:, side]
    else:
        # The fallback keeps this observation usable by a plain manager-based
        # environment before DualAgentBadmintonEnv has initialized its cache.
        point_w, time_s, valid = predict_intercept_state(
            env,
            asset_cfg,
            shuttle_cfg,
            side,
            horizon,
            prediction_dt,
            min_height,
            max_height,
            shuttle_mass,
            shuttle_drag_k,
            gravity_z,
        )
    robot: Articulation = env.scene[asset_cfg.name]
    relative_b = quat_apply_inverse(robot.data.root_quat_w, point_w - robot.data.root_pos_w)
    relative_b = torch.where(valid.unsqueeze(-1), relative_b, torch.zeros_like(relative_b))
    normalized_time = torch.where(valid, time_s / max(float(horizon), 1.0e-6), torch.zeros_like(time_s))
    return torch.cat((relative_b, normalized_time.unsqueeze(-1), valid.float().unsqueeze(-1)), dim=-1)
