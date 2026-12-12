from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardManager
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

from badmintonlab_game.assets.court import crossed_net, is_net_fault, is_out_of_bounds

from .amp_motion import AMP_TRANSITION_STEPS, T1_DOF_NAMES, build_amp_state, get_amp_state_dim
from .mdp.intercept import predict_intercept_from_state


class DualAgentBadmintonEnv(ManagerBasedRLEnv):
    """Two-player court whose learning interface is provided by SharedPolicyVecEnvWrapper."""

    READY = 0
    RECOVER = 1

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        n = self.num_envs

        self.single_agent_action_dim = self.action_manager.get_term("player_0").action_dim
        self.agent_reward_buf = torch.zeros((n, 2), device=self.device)
        self.just_hit = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.initial_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.next_hitter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.hit_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.last_hitter = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.rally_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_just_resolved = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.rally_loser = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.shuttle_landed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.prev_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.curr_shuttle_pos_w = torch.zeros((n, 3), device=self.device)
        self.net_fault = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.out_fault = torch.zeros(n, dtype=torch.bool, device=self.device)

        self.outgoing_eval_step = torch.full((n, 2), -1, dtype=torch.long, device=self.device)

        self.approach_min_distance = torch.full((n, 2), torch.inf, device=self.device)
        self.approach_event_distance = torch.zeros((n, 2), device=self.device)
        self.approach_reward_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.approach_reward_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.intercept_point_w = torch.zeros((n, 2, 3), device=self.device)
        self.intercept_time = torch.zeros((n, 2), device=self.device)
        self.intercept_valid = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.intercept_progress = torch.zeros((n, 2), device=self.device)
        self.base_intercept_progress = torch.zeros((n, 2), device=self.device)
        self.support_center_intercept_progress = torch.zeros((n, 2), device=self.device)
        self.footstep_intercept_progress = torch.zeros((n, 2), device=self.device)
        self.both_feet_intercept_progress = torch.zeros((n, 2), device=self.device)
        self.stance_stretch = torch.zeros((n, 2), device=self.device)
        self._previous_sweet_pos_w = torch.zeros((n, 2, 3), device=self.device)
        self._previous_root_pos_w = torch.zeros((n, 2, 3), device=self.device)
        self._previous_foot_pos_w = torch.zeros((n, 2, 2, 3), device=self.device)
        self._episode_root_start_w = torch.zeros((n, 2, 3), device=self.device)
        self._root_speed_sum = torch.zeros((n, 2), device=self.device)
        self._root_speed_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._base_progress_sum = torch.zeros((n, 2), device=self.device)
        self._support_center_progress_sum = torch.zeros((n, 2), device=self.device)
        self._episode_support_center_start_xy = torch.zeros((n, 2, 2), device=self.device)
        self._locked_stance_target_xy = torch.zeros((n, 2, 2), device=self.device)
        self._locked_stance_time = torch.zeros((n, 2), device=self.device)
        self._locked_stance_valid = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._opportunity_support_start_xy = torch.zeros((n, 2, 2), device=self.device)
        self._opportunity_foot_start_xy = torch.zeros((n, 2, 2, 2), device=self.device)
        self._previous_both_feet_potential = torch.zeros((n, 2), device=self.device)
        self._swing_foot = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        self._swing_takeoff_xy = torch.zeros((n, 2, 2), device=self.device)
        self._pending_trailing_foot = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._gait_lead_foot = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        self.completed_gait_cycle_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.lean_without_step = torch.zeros((n, 2), device=self.device)
        self._both_feet_progress_sum = torch.zeros((n, 2), device=self.device)
        self._completed_gait_cycle_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._trailing_step_length_sum = torch.zeros((n, 2), device=self.device)
        self._stance_stretch_sum = torch.zeros((n, 2), device=self.device)
        self._stance_stretch_active_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._lean_without_step_sum = torch.zeros((n, 2), device=self.device)
        self._lean_active_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)

        self.return_history_window = max(int(cfg.return_history_window), 1)
        self.return_history = torch.zeros((n, 2, self.return_history_window), dtype=torch.bool, device=self.device)
        self.return_history_next = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.return_opportunity_slot = torch.full((n, 2), -1, dtype=torch.long, device=self.device)
        self.return_opportunity_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.return_hit_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.successful_cross_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.return_opportunity_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.return_contact_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.successful_return_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.missed_receive_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.missed_receive_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.contact_failed_return_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.opponent_fault_ended_opportunity_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.net_fault_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self.out_fault_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)

        self.stable_hit_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._stable_hit_pending = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._stable_hit_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._stable_hit_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._stable_hit_window_steps = max(int(cfg.stable_hit_window_steps), 1)
        self._stable_hit_min_height = float(cfg.stable_hit_min_height)
        self._stable_hit_max_tilt = math.radians(float(cfg.stable_hit_max_tilt_deg))

        self.agent_state = torch.full((n, 2), self.READY, dtype=torch.long, device=self.device)

        # Falling is a recoverable player state, not a rally termination.  The
        # persistence counters debounce short pose excursions so event rewards
        # are emitted exactly once per genuine fall/recovery transition.
        self.fallen = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.fall_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self.recovery_event = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        self._fall_candidate_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._recovery_candidate_steps = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._fall_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._recovery_count = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._fall_height = float(cfg.fall_height)
        self._fall_tilt = math.radians(float(cfg.fall_tilt_deg))
        self._fall_persistence_steps = max(int(cfg.fall_persistence_steps), 1)
        self._recovery_height = float(cfg.recovery_height)
        self._recovery_tilt = math.radians(float(cfg.recovery_tilt_deg))
        self._recovery_persistence_steps = max(int(cfg.recovery_persistence_steps), 1)

        self._shuttle: RigidObject = self.scene["shuttle"]
        self._robots: tuple[Articulation, Articulation] = (self.scene["robot_0"], self.scene["robot_1"])
        self._sweet_spot_ids = tuple(robot.find_bodies("racket_sweet_spot")[0][0] for robot in self._robots)
        self._foot_body_ids = tuple(
            robot.find_bodies(["left_foot_link", "right_foot_link"])[0] for robot in self._robots
        )
        self._contacts: tuple[ContactSensor, ContactSensor] = (
            self.scene.sensors["racket_contact_0"],
            self.scene.sensors["racket_contact_1"],
        )
        self._amp_joint_ids = []
        for side, robot in enumerate(self._robots):
            joint_ids, joint_names = robot.find_joints(list(T1_DOF_NAMES), preserve_order=True)
            if tuple(joint_names) != T1_DOF_NAMES:
                raise RuntimeError(
                    f"Player {side} AMP joint order does not match the T1 reference schema: "
                    f"expected {T1_DOF_NAMES}, got {tuple(joint_names)}"
                )
            self._amp_joint_ids.append(joint_ids)
        amp_state_dim = get_amp_state_dim(len(T1_DOF_NAMES))
        self._amp_state_history = torch.zeros(
            (n, 2, AMP_TRANSITION_STEPS, amp_state_dim), device=self.device
        )
        self._amp_history_length = torch.zeros((n, 2), dtype=torch.long, device=self.device)
        self._reset_amp_history(torch.arange(n, device=self.device))

        self.player_1_reward_manager = RewardManager(cfg.player_1_rewards, self)
        self._drag_k = float(cfg.shuttle_drag_k)
        self._mass = float(cfg.shuttle_mass)
        self._g_vec = torch.tensor((0.0, 0.0, float(cfg.gravity_z)), device=self.device)
        for sensor_name in ("racket_contact_0", "racket_contact_1"):
            history_len = int(getattr(self.cfg.scene, sensor_name).history_length)
            if history_len != int(self.cfg.decimation):
                raise ValueError(
                    f"{sensor_name}.history_length ({history_len}) must equal decimation "
                    f"({self.cfg.decimation}): the hit detector reduces the whole history "
                    "window, which must cover exactly one control step's substeps."
                )
        self._reset_intercept_state(torch.arange(n, device=self.device))
        self._reset_movement_state(torch.arange(n, device=self.device))

    def step(self, action: torch.Tensor):
        """Advance physics, update event state, compute rewards, and handle resets."""
        self.action_manager.process_action(action.to(self.device))
        self.recorder_manager.record_pre_step()
        rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self.action_manager.apply_action()
            self._apply_shuttle_forces()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.recorder_manager.record_post_physics_decimation_step()
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)
            self._detect_landing()

        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._update_hits()
        self._update_rally_result()
        self._update_approach_state()
        self._update_return_history()
        self._update_intercept_state()
        self._update_fall_state()
        self._update_stable_hit_state()
        self._update_amp_history()
        # Clone before reset mutates the backing history for completed courts.
        self.extras["amp_transition"] = self._amp_state_history.flatten(2).clone()
        self.extras["amp_valid"] = (self._amp_history_length >= AMP_TRANSITION_STEPS).clone()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        reward_0 = self.reward_manager.compute(dt=self.step_dt)
        reward_1 = self.player_1_reward_manager.compute(dt=self.step_dt)
        self.approach_reward_event.zero_()
        self.agent_reward_buf = torch.stack((reward_0, reward_1), dim=1)
        self.reward_buf = self.agent_reward_buf.mean(dim=1)
        reset_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_ids) > 0:
            self.recorder_manager.record_pre_reset(reset_ids)
            self._reset_idx(reset_ids)
            self.recorder_manager.record_post_reset(reset_ids)
        self.command_manager.compute(dt=self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute(update_history=True)
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _apply_shuttle_forces(self):
        """Apply aerodynamic drag and gravity to the shuttlecock."""
        velocity = self._shuttle.data.root_lin_vel_w
        force = -self._drag_k * torch.linalg.norm(velocity, dim=-1, keepdim=True) * velocity + self._mass * self._g_vec
        force_b = quat_apply_inverse(self._shuttle.data.root_quat_w, force)
        self._shuttle.set_external_force_and_torque(
            force_b.unsqueeze(1), torch.zeros_like(force_b).unsqueeze(1), is_global=False
        )

    def _detect_landing(self):
        """Update the instantaneous landed flag from the shuttlecock height."""
        local_z = self._shuttle.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
        self.shuttle_landed.copy_(local_z <= self.cfg.shuttle_landing_detection_height)

    def _compute_amp_state(self, side: int) -> torch.Tensor:
        robot = self._robots[side]
        joint_ids = self._amp_joint_ids[side]
        return build_amp_state(
            robot.data.root_lin_vel_b,
            robot.data.root_ang_vel_b,
            robot.data.joint_pos[:, joint_ids],
            robot.data.joint_vel[:, joint_ids],
        )

    def _update_amp_history(self) -> None:
        for side in range(2):
            self._amp_state_history[:, side] = torch.roll(
                self._amp_state_history[:, side], shifts=-1, dims=1
            )
            self._amp_state_history[:, side, -1] = self._compute_amp_state(side)
        self._amp_history_length.add_(1).clamp_(max=AMP_TRANSITION_STEPS)

    def _reset_amp_history(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        for side in range(2):
            initial_state = self._compute_amp_state(side)[env_ids]
            self._amp_state_history[env_ids, side] = initial_state.unsqueeze(1)
        # The repeated reset pose is only a seed; three subsequent control steps
        # are required before a four-frame transition is valid for AMP.
        self._amp_history_length[env_ids] = 1

    def _update_hits(self):
        """Detect valid alternating hits and advance the two-agent state machine."""
        self.just_hit.zero_()
        expected_hitter = self.next_hitter.clone()
        for side, contact in enumerate(self._contacts):
            contact_force = (
                torch.linalg.norm(contact.data.force_matrix_w_history, dim=-1).amax(dim=1).amax(dim=-1).amax(dim=-1)
            )
            hit = (contact_force > self.cfg.hit_contact_threshold) & (expected_hitter == side) & (~self.rally_resolved)
            self.just_hit[:, side] = hit
            self.hit_count[:, side] += hit.long()
            self.last_hitter[hit] = side
            self.outgoing_eval_step[hit, side] = self.episode_length_buf[hit] + 1
        hit_ids = self.just_hit.nonzero(as_tuple=False)
        if hit_ids.numel() > 0:
            self.next_hitter[hit_ids[:, 0]] = 1 - hit_ids[:, 1]

        self.agent_state[self.just_hit[:, 1], 0] = self.READY
        self.agent_state[self.just_hit[:, 0], 1] = self.READY
        self.agent_state[self.just_hit] = self.RECOVER

        for side in range(2):
            ready_ids = self.just_hit[:, 1 - side].nonzero(as_tuple=False).flatten()
            if ready_ids.numel() > 0:
                self.approach_reward_pending[ready_ids, side] = True
                self.approach_min_distance[ready_ids, side] = torch.inf
                slots = self.return_history_next[ready_ids, side]
                self.return_history[ready_ids, side, slots] = False
                self.return_history_next[ready_ids, side] = (slots + 1) % self.return_history_window
                self.return_opportunity_slot[ready_ids, side] = slots
                self.return_opportunity_pending[ready_ids, side] = True
                self.return_hit_pending[ready_ids, side] = False
                self.return_opportunity_count[ready_ids, side] += 1

    def _update_rally_result(self):
        """Resolve a rally exclusively from shuttlecock events.

        A robot falling or tilting is deliberately not a scoring event.  The
        rally continues until the shuttle lands, goes out, hits the net, or
        the episode times out, so a policy cannot win merely by inducing an
        opponent posture that makes the opponent fall.
        """
        self.rally_just_resolved.zero_()
        self.prev_shuttle_pos_w.copy_(self.curr_shuttle_pos_w)
        self.curr_shuttle_pos_w.copy_(self._shuttle.data.root_pos_w)
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        prev_local = self.prev_shuttle_pos_w - self.scene.env_origins
        self.net_fault = is_net_fault(prev_local, local, self.cfg.court) & ~self.rally_resolved
        self.out_fault = is_out_of_bounds(local, self.cfg.court) & ~self.rally_resolved & (self.last_hitter >= 0)
        self.rally_just_resolved = ~self.rally_resolved & (self.net_fault | self.out_fault | self.shuttle_landed)
        fault_with_hitter = (self.net_fault | self.out_fault) & (self.last_hitter >= 0)
        landing_loser = (local[:, 0] >= 0.0).long()
        loser = torch.where(fault_with_hitter, self.last_hitter, landing_loser)
        self.rally_loser[self.rally_just_resolved] = loser[self.rally_just_resolved]

        for side in range(2):
            hitter_fault = self.rally_just_resolved & (self.last_hitter == side)
            self.net_fault_count[hitter_fault & self.net_fault, side] += 1
            self.out_fault_count[hitter_fault & self.out_fault, side] += 1

        self.rally_resolved |= self.rally_just_resolved

    def _update_approach_state(self) -> None:
        """Track minimum racket distance while a READY agent receives the shuttlecock."""
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        for side, robot in enumerate(self._robots):
            reward_cfg = self.cfg.rewards if side == 0 else self.cfg.player_1_rewards
            params = reward_cfg.interval_approach.params
            sign = 1.0 if side == 0 else -1.0
            min_height = float(params["min_height"])
            max_height = float(params["max_height"])
            canonical_x = sign * local[:, 0]
            in_window = (local[:, 2] >= min_height) & (local[:, 2] <= max_height)
            tracking = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & in_window
                & (canonical_x < 0.0)
            )
            sweet_pos = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
            distance = torch.linalg.norm(self._shuttle.data.root_pos_w - sweet_pos, dim=-1)
            self.approach_min_distance[:, side] = torch.where(
                tracking,
                torch.minimum(self.approach_min_distance[:, side], distance),
                self.approach_min_distance[:, side],
            )

            hit = self.just_hit[:, side]
            crossed_interval = (previous_local[:, 2] >= max_height) & (local[:, 2] < min_height)
            missed = (
                (self.agent_state[:, side] == self.READY)
                & self.approach_reward_pending[:, side]
                & (previous_local[:, 2] >= min_height)
                & (local[:, 2] < min_height)
                & ((self.approach_min_distance[:, side] < torch.inf) | crossed_interval)
                & (canonical_x < 0.0)
            )
            completed = self.approach_reward_pending[:, side] & (hit | missed)
            event_distance = torch.where(
                self.approach_min_distance[:, side] < torch.inf,
                self.approach_min_distance[:, side],
                distance,
            )
            self.approach_event_distance[completed, side] = event_distance[completed]
            self.approach_reward_event[completed, side] = True
            self.approach_reward_pending[completed, side] = False
            self.approach_min_distance[completed, side] = torch.inf

    def _predict_intercept(self, side: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        robot = self._robots[side]
        sweet_pos_w = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
        return predict_intercept_from_state(
            self._shuttle.data.root_pos_w,
            self._shuttle.data.root_lin_vel_w,
            sweet_pos_w,
            self.scene.env_origins,
            self.cfg.court,
            side,
            self.cfg.intercept_horizon,
            self.cfg.intercept_prediction_dt,
            self.cfg.intercept_min_height,
            self.cfg.intercept_max_height,
            self.cfg.shuttle_mass,
            self.cfg.shuttle_drag_k,
            self.cfg.gravity_z,
        )

    def _update_intercept_state(self) -> None:
        """Update predicted intercepts and locked opportunity-level movement targets."""
        self.intercept_progress.zero_()
        self.base_intercept_progress.zero_()
        self.support_center_intercept_progress.zero_()
        self.footstep_intercept_progress.zero_()
        self.both_feet_intercept_progress.zero_()
        self.stance_stretch.zero_()
        self.completed_gait_cycle_event.zero_()
        self.lean_without_step.zero_()
        env_indices = torch.arange(self.num_envs, device=self.device)
        for side, robot in enumerate(self._robots):
            point_w, time_s, valid = self._predict_intercept(side)
            sweet_pos_w = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
            previous_distance = torch.linalg.norm(point_w - self._previous_sweet_pos_w[:, side], dim=-1)
            current_distance = torch.linalg.norm(point_w - sweet_pos_w, dim=-1)
            receiving = self.return_opportunity_pending[:, side] & (
                (self.next_hitter == side) | self.just_hit[:, side]
            )
            intercept_active = valid & receiving & (~self.rally_resolved)
            self.intercept_progress[:, side] = torch.where(
                intercept_active,
                previous_distance - current_distance,
                torch.zeros_like(current_distance),
            )

            foot_pos_w = robot.data.body_pos_w[:, self._foot_body_ids[side], :]
            foot_vel_w = robot.data.body_lin_vel_w[:, self._foot_body_ids[side], :]
            previous_foot_pos_w = self._previous_foot_pos_w[:, side]
            support_center_xy = foot_pos_w[..., :2].mean(dim=1)
            previous_support_center_xy = previous_foot_pos_w[..., :2].mean(dim=1)

            predicted_stance_xy = point_w[:, :2].clone()
            own_court_direction = 1.0 if side == 0 else -1.0
            predicted_stance_xy[:, 0] -= own_court_direction * float(
                self.cfg.base_intercept_stance_offset
            )

            ended = (~receiving) | self.rally_resolved
            self._locked_stance_valid[ended, side] = False
            self._locked_stance_time[ended, side] = 0.0
            self._swing_foot[ended, side] = -1
            self._pending_trailing_foot[ended, side] = False
            self._gait_lead_foot[ended, side] = -1
            self._previous_both_feet_potential[ended, side] = 0.0

            new_opportunity = (
                receiving
                & valid
                & (~self._locked_stance_valid[:, side])
                & (~self.rally_resolved)
            )
            self._locked_stance_target_xy[new_opportunity, side] = predicted_stance_xy[
                new_opportunity
            ]
            self._locked_stance_time[new_opportunity, side] = time_s[new_opportunity]
            self._opportunity_support_start_xy[new_opportunity, side] = support_center_xy[
                new_opportunity
            ]
            self._opportunity_foot_start_xy[new_opportunity, side] = foot_pos_w[
                new_opportunity, :, :2
            ]
            self._previous_both_feet_potential[new_opportunity, side] = 0.0
            self._pending_trailing_foot[new_opportunity, side] = False
            self._gait_lead_foot[new_opportunity, side] = -1
            self._locked_stance_valid[new_opportunity, side] = True

            continuing = self._locked_stance_valid[:, side] & (~new_opportunity)
            self._locked_stance_time[continuing, side] = torch.clamp(
                self._locked_stance_time[continuing, side] - float(self.step_dt),
                min=float(self.cfg.base_intercept_min_time),
            )
            movement_active = (
                receiving
                & self._locked_stance_valid[:, side]
                & (~self.rally_resolved)
            )
            stance_target_xy = self._locked_stance_target_xy[:, side]
            target_direction = stance_target_xy - self._opportunity_support_start_xy[:, side]
            opportunity_target_distance = torch.linalg.norm(
                target_direction, dim=-1, keepdim=True
            )
            target_direction = target_direction / opportunity_target_distance.clamp(min=1.0e-6)

            root_xy = robot.data.root_pos_w[:, :2]
            previous_root_distance = torch.linalg.norm(
                stance_target_xy - self._previous_root_pos_w[:, side, :2], dim=-1
            )
            current_root_distance = torch.linalg.norm(stance_target_xy - root_xy, dim=-1)
            base_progress = previous_root_distance - current_root_distance
            urgency = torch.clamp(
                float(self.cfg.base_intercept_time_reference)
                / self._locked_stance_time[:, side].clamp(
                    min=float(self.cfg.base_intercept_min_time)
                ),
                min=float(self.cfg.base_intercept_min_urgency),
                max=float(self.cfg.base_intercept_max_urgency),
            )
            time_weighted_progress = base_progress * urgency
            self.base_intercept_progress[:, side] = torch.where(
                movement_active,
                time_weighted_progress,
                torch.zeros_like(time_weighted_progress),
            )

            previous_support_distance = torch.linalg.norm(
                stance_target_xy - previous_support_center_xy, dim=-1
            )
            current_support_distance = torch.linalg.norm(
                stance_target_xy - support_center_xy, dim=-1
            )
            support_center_progress = previous_support_distance - current_support_distance
            time_weighted_support_progress = support_center_progress * urgency
            self.support_center_intercept_progress[:, side] = torch.where(
                movement_active,
                time_weighted_support_progress,
                torch.zeros_like(time_weighted_support_progress),
            )

            # Use the lagging foot's cumulative displacement as a potential.
            # Moving only the lead foot leaves this value unchanged; reward is
            # produced when the trailing foot follows and the whole stance moves.
            foot_displacement_from_start = (
                foot_pos_w[..., :2] - self._opportunity_foot_start_xy[:, side]
            )
            foot_forward_displacement = torch.sum(
                foot_displacement_from_start * target_direction.unsqueeze(1), dim=-1
            )
            foot_forward_displacement = torch.minimum(
                foot_forward_displacement,
                opportunity_target_distance,
            )
            both_feet_potential = foot_forward_displacement.amin(dim=-1)
            both_feet_progress = (
                both_feet_potential - self._previous_both_feet_potential[:, side]
            ) * urgency
            self.both_feet_intercept_progress[:, side] = torch.where(
                movement_active,
                both_feet_progress,
                torch.zeros_like(both_feet_progress),
            )
            self._previous_both_feet_potential[:, side] = torch.where(
                movement_active,
                both_feet_potential,
                torch.zeros_like(both_feet_potential),
            )

            previous_foot_distance = torch.linalg.norm(
                stance_target_xy.unsqueeze(1) - previous_foot_pos_w[..., :2], dim=-1
            )
            current_foot_distance = torch.linalg.norm(
                stance_target_xy.unsqueeze(1) - foot_pos_w[..., :2], dim=-1
            )
            foot_progress = previous_foot_distance - current_foot_distance
            foot_clearance = foot_pos_w[..., 2] - foot_pos_w[..., 2].amin(dim=-1, keepdim=True)
            foot_is_swinging = foot_clearance > float(self.cfg.base_intercept_foot_clearance)
            single_swing = foot_is_swinging.sum(dim=-1) == 1
            support_vertical_speed = torch.where(
                foot_is_swinging,
                torch.zeros_like(foot_vel_w[..., 2]),
                foot_vel_w[..., 2].abs(),
            ).amax(dim=-1)
            support_stable = support_vertical_speed < float(
                self.cfg.base_intercept_support_max_vertical_speed
            )
            signed_swing_progress = torch.where(
                foot_is_swinging, foot_progress, torch.zeros_like(foot_progress)
            ).sum(dim=-1)
            support_progress_gate = torch.clamp(
                support_center_progress / float(self.cfg.base_intercept_support_progress_scale),
                min=0.0,
                max=1.0,
            )
            valid_step = (
                movement_active
                & single_swing
                & support_stable
                & (current_root_distance > float(self.cfg.base_intercept_foot_min_target_distance))
            )
            gated_foot_progress = signed_swing_progress * support_progress_gate
            self.footstep_intercept_progress[:, side] = torch.where(
                valid_step, gated_foot_progress, torch.zeros_like(gated_foot_progress)
            )

            starting_swing = (
                movement_active
                & single_swing
                & support_stable
                & (self._swing_foot[:, side] < 0)
            )
            current_swing_foot = foot_is_swinging.long().argmax(dim=-1)
            current_swing_pos_xy = foot_pos_w[
                env_indices, current_swing_foot, :2
            ]
            self._swing_foot[starting_swing, side] = current_swing_foot[starting_swing]
            self._swing_takeoff_xy[starting_swing, side] = current_swing_pos_xy[
                starting_swing
            ]

            swing_in_progress = movement_active & (self._swing_foot[:, side] >= 0)
            tracked_foot = self._swing_foot[:, side].clamp(min=0)
            tracked_clearance = foot_clearance.gather(
                1, tracked_foot.unsqueeze(-1)
            ).squeeze(-1)
            landed = (
                swing_in_progress
                & (tracked_clearance < float(self.cfg.base_intercept_foot_landing_clearance))
            )
            tracked_foot_pos_xy = foot_pos_w[env_indices, tracked_foot, :2]
            step_displacement = (
                tracked_foot_pos_xy - self._swing_takeoff_xy[:, side]
            )
            directed_step_length = torch.sum(step_displacement * target_direction, dim=-1)
            opportunity_start_distance = opportunity_target_distance.squeeze(-1)
            opportunity_support_progress = opportunity_start_distance - current_support_distance
            qualifying_landing = (
                landed
                & (directed_step_length >= float(self.cfg.base_intercept_min_step_length))
                & (
                    opportunity_support_progress
                    >= float(self.cfg.base_intercept_min_completed_support_progress)
                )
            )
            lead_landing = qualifying_landing & (~self._pending_trailing_foot[:, side])
            trailing_landing = (
                landed
                & self._pending_trailing_foot[:, side]
                & (tracked_foot != self._gait_lead_foot[:, side])
                & (
                    directed_step_length
                    >= float(self.cfg.base_intercept_min_trailing_step_length)
                )
                & (
                    both_feet_potential
                    >= float(self.cfg.base_intercept_min_gait_cycle_progress)
                )
            )
            self._pending_trailing_foot[lead_landing, side] = True
            self._gait_lead_foot[lead_landing, side] = tracked_foot[lead_landing]
            self.completed_gait_cycle_event[:, side] = trailing_landing
            self._completed_gait_cycle_count[trailing_landing, side] += 1
            self._trailing_step_length_sum[trailing_landing, side] += directed_step_length[
                trailing_landing
            ]
            self._pending_trailing_foot[trailing_landing, side] = False
            self._gait_lead_foot[trailing_landing, side] = -1
            self._swing_foot[landed, side] = -1

            initial_foot_projection = torch.sum(
                self._opportunity_foot_start_xy[:, side]
                * target_direction.unsqueeze(1),
                dim=-1,
            )
            current_foot_projection = torch.sum(
                foot_pos_w[..., :2] * target_direction.unsqueeze(1), dim=-1
            )
            initial_stance_span = torch.abs(
                initial_foot_projection[:, 0] - initial_foot_projection[:, 1]
            )
            current_stance_span = torch.abs(
                current_foot_projection[:, 0] - current_foot_projection[:, 1]
            )
            excessive_stance_span = torch.relu(
                current_stance_span
                - initial_stance_span
                - float(self.cfg.base_intercept_max_extra_stance_span)
            )
            normalized_stance_stretch = torch.clamp(
                excessive_stance_span
                / float(self.cfg.base_intercept_stance_stretch_scale),
                min=0.0,
                max=1.0,
            )
            stretch_active = movement_active & self._pending_trailing_foot[:, side]
            self.stance_stretch[:, side] = torch.where(
                stretch_active,
                normalized_stance_stretch,
                torch.zeros_like(normalized_stance_stretch),
            )

            root_speed = torch.linalg.norm(robot.data.root_lin_vel_w[:, :2], dim=-1)
            support_center_speed = torch.linalg.norm(
                support_center_xy - previous_support_center_xy, dim=-1
            ) / max(float(self.step_dt), 1.0e-6)
            leaning_without_step = (
                movement_active
                & (
                    current_support_distance
                    > float(self.cfg.base_intercept_lean_min_target_distance)
                )
                & (root_speed > float(self.cfg.base_intercept_lean_min_root_speed))
                & (
                    support_center_speed
                    < float(self.cfg.base_intercept_lean_max_support_speed)
                )
            )
            self.lean_without_step[:, side] = leaning_without_step.float()
            self._lean_without_step_sum[:, side] += leaning_without_step.float()
            self._lean_active_steps[:, side] += movement_active.long()
            self._previous_foot_pos_w[:, side] = foot_pos_w

            episode_active = ~self.rally_resolved
            self._root_speed_sum[:, side] += torch.where(
                episode_active, root_speed, torch.zeros_like(root_speed)
            )
            self._root_speed_steps[:, side] += episode_active.long()
            self._base_progress_sum[:, side] += self.base_intercept_progress[:, side]
            self._support_center_progress_sum[:, side] += self.support_center_intercept_progress[:, side]
            self._both_feet_progress_sum[:, side] += self.both_feet_intercept_progress[:, side]
            self._stance_stretch_sum[:, side] += self.stance_stretch[:, side]
            self._stance_stretch_active_steps[:, side] += stretch_active.long()
            self.intercept_point_w[:, side] = point_w
            self.intercept_time[:, side] = time_s
            self.intercept_valid[:, side] = valid
            self._previous_sweet_pos_w[:, side] = sweet_pos_w
            self._previous_root_pos_w[:, side] = robot.data.root_pos_w

    def _reset_intercept_state(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        """Seed racket positions and prediction state without emitting progress."""
        if len(env_ids) == 0:
            return
        for side, robot in enumerate(self._robots):
            point_w, time_s, valid = self._predict_intercept(side)
            sweet_pos_w = robot.data.body_pos_w[:, self._sweet_spot_ids[side]]
            self.intercept_point_w[env_ids, side] = point_w[env_ids]
            self.intercept_time[env_ids, side] = time_s[env_ids]
            self.intercept_valid[env_ids, side] = valid[env_ids]
            self.intercept_progress[env_ids, side] = 0.0
            self._previous_sweet_pos_w[env_ids, side] = sweet_pos_w[env_ids]

    def _reset_movement_state(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        """Reset root-motion diagnostics and the base-progress potential."""
        if len(env_ids) == 0:
            return
        for side, robot in enumerate(self._robots):
            root_pos_w = robot.data.root_pos_w[env_ids]
            self._previous_root_pos_w[env_ids, side] = root_pos_w
            self._episode_root_start_w[env_ids, side] = root_pos_w
        self.base_intercept_progress[env_ids] = 0.0
        self.support_center_intercept_progress[env_ids] = 0.0
        self.footstep_intercept_progress[env_ids] = 0.0
        self.both_feet_intercept_progress[env_ids] = 0.0
        self.stance_stretch[env_ids] = 0.0
        for side, robot in enumerate(self._robots):
            self._previous_foot_pos_w[env_ids, side] = robot.data.body_pos_w[env_ids][
                :, self._foot_body_ids[side], :
            ]
        self._root_speed_sum[env_ids] = 0.0
        self._root_speed_steps[env_ids] = 0
        self._base_progress_sum[env_ids] = 0.0
        self._support_center_progress_sum[env_ids] = 0.0
        self._episode_support_center_start_xy[env_ids] = self._previous_foot_pos_w[
            env_ids, :, :, :2
        ].mean(dim=2)
        self._locked_stance_target_xy[env_ids] = 0.0
        self._locked_stance_time[env_ids] = 0.0
        self._locked_stance_valid[env_ids] = False
        self._opportunity_support_start_xy[env_ids] = 0.0
        self._opportunity_foot_start_xy[env_ids] = 0.0
        self._previous_both_feet_potential[env_ids] = 0.0
        self._swing_foot[env_ids] = -1
        self._swing_takeoff_xy[env_ids] = 0.0
        self._pending_trailing_foot[env_ids] = False
        self._gait_lead_foot[env_ids] = -1
        self.completed_gait_cycle_event[env_ids] = False
        self.lean_without_step[env_ids] = 0.0
        self._both_feet_progress_sum[env_ids] = 0.0
        self._completed_gait_cycle_count[env_ids] = 0
        self._trailing_step_length_sum[env_ids] = 0.0
        self._stance_stretch_sum[env_ids] = 0.0
        self._stance_stretch_active_steps[env_ids] = 0
        self._lean_without_step_sum[env_ids] = 0.0
        self._lean_active_steps[env_ids] = 0

    def _update_return_history(self) -> None:
        """Record whether each receive opportunity produces a successful return."""
        self.successful_cross_event.zero_()
        self.missed_receive_event.zero_()
        local = self.curr_shuttle_pos_w - self.scene.env_origins
        previous_local = self.prev_shuttle_pos_w - self.scene.env_origins
        crossed_net_plane = crossed_net(previous_local, local, self.cfg.court)
        for side in range(2):
            received_contact = self.just_hit[:, side] & self.return_opportunity_pending[:, side]
            self.return_contact_count[received_contact, side] += 1
            self.return_hit_pending[received_contact, side] = True
            if side == 0:
                crossed = (previous_local[:, 0] <= 0.0) & (local[:, 0] > 0.0)
            else:
                crossed = (previous_local[:, 0] >= 0.0) & (local[:, 0] < 0.0)
            successful_cross = (
                crossed
                & crossed_net_plane
                & (~self.net_fault)
                & (~self.out_fault)
                & (self.last_hitter == side)
            )
            self.successful_cross_event[:, side] = successful_cross
            success = successful_cross & self.return_opportunity_pending[:, side] & self.return_hit_pending[:, side]
            success_ids = success.nonzero(as_tuple=False).squeeze(-1)
            if len(success_ids):
                self.successful_return_count[success_ids, side] += 1
                slots = self.return_opportunity_slot[success_ids, side]
                self.return_history[success_ids, side, slots] = True
                self.return_opportunity_pending[success_ids, side] = False
                self.return_hit_pending[success_ids, side] = False
                self.return_opportunity_slot[success_ids, side] = -1

            resolved = self.rally_just_resolved & self.return_opportunity_pending[:, side]
            resolved_ids = resolved.nonzero(as_tuple=False).squeeze(-1)
            if len(resolved_ids):
                ended_by_fault = self.net_fault[resolved_ids] | self.out_fault[resolved_ids]
                opponent_fault = ended_by_fault & (self.last_hitter[resolved_ids] == 1 - side)
                receiver_lost_landing = (
                    (~ended_by_fault) & (self.rally_loser[resolved_ids] == side)
                )
                no_contact_miss = receiver_lost_landing & (~self.return_hit_pending[resolved_ids, side])
                contacted_but_failed = (
                    (self.rally_loser[resolved_ids] == side)
                    & self.return_hit_pending[resolved_ids, side]
                )
                self.opponent_fault_ended_opportunity_count[resolved_ids[opponent_fault], side] += 1
                self.missed_receive_count[resolved_ids[no_contact_miss], side] += 1
                self.missed_receive_event[resolved_ids[no_contact_miss], side] = True
                self.contact_failed_return_count[resolved_ids[contacted_but_failed], side] += 1
                self.return_opportunity_pending[resolved_ids, side] = False
                self.return_hit_pending[resolved_ids, side] = False
                self.return_opportunity_slot[resolved_ids, side] = -1

    def _update_fall_state(self) -> None:
        """Debounce fall/recovery transitions without resolving the rally."""
        self.fall_event.zero_()
        self.recovery_event.zero_()

        for side, robot in enumerate(self._robots):
            root_height = robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            upright_cos = torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0)
            tilt = torch.acos(upright_cos)
            unstable = (root_height < self._fall_height) | (tilt > self._fall_tilt)
            stable = (root_height > self._recovery_height) & (tilt < self._recovery_tilt)

            fall_candidate = (~self.fallen[:, side]) & unstable
            self._fall_candidate_steps[:, side] = torch.where(
                fall_candidate,
                self._fall_candidate_steps[:, side] + 1,
                torch.zeros_like(self._fall_candidate_steps[:, side]),
            )
            newly_fallen = (~self.fallen[:, side]) & (
                self._fall_candidate_steps[:, side] >= self._fall_persistence_steps
            )
            self.fall_event[newly_fallen, side] = True
            self.fallen[newly_fallen, side] = True
            self._fall_count[newly_fallen, side] += 1
            self._fall_candidate_steps[newly_fallen, side] = 0

            recovery_candidate = self.fallen[:, side] & stable
            self._recovery_candidate_steps[:, side] = torch.where(
                recovery_candidate,
                self._recovery_candidate_steps[:, side] + 1,
                torch.zeros_like(self._recovery_candidate_steps[:, side]),
            )
            newly_recovered = self.fallen[:, side] & (
                self._recovery_candidate_steps[:, side] >= self._recovery_persistence_steps
            )
            self.recovery_event[newly_recovered, side] = True
            self.fallen[newly_recovered, side] = False
            self._recovery_count[newly_recovered, side] += 1
            self._recovery_candidate_steps[newly_recovered, side] = 0

    def _update_stable_hit_state(self) -> None:
        """Reward a legal hit only after the hitter stays upright for 0.3 seconds."""
        self.stable_hit_event.zero_()

        # First advance observation windows opened by earlier legal hits.  A
        # confirmed fall cancels the pending event permanently for that hit.
        active = self._stable_hit_pending & (~self.fallen)
        self._stable_hit_pending &= ~self.fallen
        self._stable_hit_steps = torch.where(
            active,
            self._stable_hit_steps + 1,
            torch.zeros_like(self._stable_hit_steps),
        )
        completed = self._stable_hit_pending & (
            self._stable_hit_steps >= self._stable_hit_window_steps
        )

        for side, robot in enumerate(self._robots):
            root_height = robot.data.root_pos_w[:, 2] - self.scene.env_origins[:, 2]
            upright_cos = torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0)
            tilt = torch.acos(upright_cos)
            upright = (root_height > self._stable_hit_min_height) & (
                tilt < self._stable_hit_max_tilt
            )
            success = completed[:, side] & upright & (~self.fallen[:, side])
            self.stable_hit_event[success, side] = True
            self._stable_hit_count[success, side] += 1

        self._stable_hit_pending[completed] = False
        self._stable_hit_steps[completed] = 0

        # A new legal hit starts a fresh window after older windows have been
        # evaluated.  Hits made while already fallen do not qualify.
        new_pending = self.just_hit & (~self.fallen)
        self._stable_hit_pending[new_pending] = True
        self._stable_hit_steps[new_pending] = 0

    def _reset_idx(self, env_ids: Sequence[int]):
        """Log episode statistics and reset all per-environment event state."""
        player_0_hits = self.hit_count[env_ids, 0].float().mean()
        player_1_hits = self.hit_count[env_ids, 1].float().mean()
        player_0_opening_rate = (self.initial_hitter[env_ids] == 0).float().mean()
        player_0_return_rate = self.return_history[env_ids, 0].float().mean()
        player_1_return_rate = self.return_history[env_ids, 1].float().mean()
        player_0_falls = self._fall_count[env_ids, 0].float().mean()
        player_1_falls = self._fall_count[env_ids, 1].float().mean()
        player_0_recoveries = self._recovery_count[env_ids, 0].float().mean()
        player_1_recoveries = self._recovery_count[env_ids, 1].float().mean()
        mean_root_speeds = (
            self._root_speed_sum[env_ids]
            / self._root_speed_steps[env_ids].clamp(min=1).float()
        ).mean(dim=0)
        root_displacements = torch.stack(
            [
                torch.linalg.norm(
                    robot.data.root_pos_w[env_ids, :2]
                    - self._episode_root_start_w[env_ids, side, :2],
                    dim=-1,
                ).mean()
                for side, robot in enumerate(self._robots)
            ]
        )
        support_center_displacements = torch.stack(
            [
                torch.linalg.norm(
                    robot.data.body_pos_w[env_ids][
                        :, self._foot_body_ids[side], :2
                    ].mean(dim=1)
                    - self._episode_support_center_start_xy[env_ids, side],
                    dim=-1,
                ).mean()
                for side, robot in enumerate(self._robots)
            ]
        )
        mean_base_progress = self._base_progress_sum[env_ids].mean(dim=0)
        mean_support_center_progress = self._support_center_progress_sum[env_ids].mean(dim=0)
        mean_both_feet_progress = self._both_feet_progress_sum[env_ids].mean(dim=0)
        mean_completed_gait_cycles = self._completed_gait_cycle_count[env_ids].float().mean(dim=0)
        mean_trailing_step_lengths = self._trailing_step_length_sum[env_ids].sum(dim=0) / (
            self._completed_gait_cycle_count[env_ids].sum(dim=0).clamp(min=1).float()
        )
        stance_stretch_rates = self._stance_stretch_sum[env_ids].sum(dim=0) / (
            self._stance_stretch_active_steps[env_ids].sum(dim=0).clamp(min=1).float()
        )
        lean_without_step_rates = self._lean_without_step_sum[env_ids].sum(dim=0) / (
            self._lean_active_steps[env_ids].sum(dim=0).clamp(min=1).float()
        )
        player_0_stable_hit_rate = self._stable_hit_count[env_ids, 0].sum().float() / self.hit_count[
            env_ids, 0
        ].sum().clamp(min=1).float()
        player_1_stable_hit_rate = self._stable_hit_count[env_ids, 1].sum().float() / self.hit_count[
            env_ids, 1
        ].sum().clamp(min=1).float()
        return_counts = torch.stack(
            (
                self.return_opportunity_count[env_ids].sum(dim=0),
                self.return_contact_count[env_ids].sum(dim=0),
                self.successful_return_count[env_ids].sum(dim=0),
            ),
            dim=0,
        ).float()
        cross_given_contact_rates = return_counts[2] / return_counts[1].clamp(min=1.0)
        opponent_fault_ended = self.opponent_fault_ended_opportunity_count[env_ids].sum(dim=0).float()
        playable_opportunities = (return_counts[0] - opponent_fault_ended).clamp(min=0.0)
        contact_rates = return_counts[1] / playable_opportunities.clamp(min=1.0)
        super()._reset_idx(env_ids)
        for key in list(self.extras["log"]):
            if key.startswith("Episode_Reward/"):
                self.extras["log"][f"Player0/{key}"] = self.extras["log"].pop(key)
        player_1_info = self.player_1_reward_manager.reset(env_ids)
        self.extras["log"].update({f"Player1/{key}": value for key, value in player_1_info.items()})
        self.extras["log"]["Metrics/Rally/player_0_mean_hits"] = player_0_hits
        self.extras["log"]["Metrics/Rally/player_1_mean_hits"] = player_1_hits
        self.extras["log"]["Metrics/Rally/player_0_opening_rate"] = player_0_opening_rate
        self.extras["log"]["Metrics/Rally/player_0_return_rate"] = player_0_return_rate
        self.extras["log"]["Metrics/Rally/player_1_return_rate"] = player_1_return_rate
        for side in range(2):
            player = f"player_{side}"
            self.extras["log"][f"Metrics/Return/{player}_opportunities"] = (
                self.return_opportunity_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_contacts"] = (
                self.return_contact_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_successful_returns"] = (
                self.successful_return_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_missed_receives"] = (
                self.missed_receive_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_contact_failed_returns"] = (
                self.contact_failed_return_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_opponent_fault_ended_opportunities"] = (
                self.opponent_fault_ended_opportunity_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_contact_rate"] = contact_rates[side]
            self.extras["log"][f"Metrics/Return/{player}_cross_given_contact_rate"] = (
                cross_given_contact_rates[side]
            )
            self.extras["log"][f"Metrics/Return/{player}_net_faults"] = (
                self.net_fault_count[env_ids, side].float().mean()
            )
            self.extras["log"][f"Metrics/Return/{player}_out_faults"] = (
                self.out_fault_count[env_ids, side].float().mean()
            )
        self.extras["log"]["Metrics/Balance/player_0_mean_falls"] = player_0_falls
        self.extras["log"]["Metrics/Balance/player_1_mean_falls"] = player_1_falls
        self.extras["log"]["Metrics/Balance/player_0_mean_recoveries"] = player_0_recoveries
        self.extras["log"]["Metrics/Balance/player_1_mean_recoveries"] = player_1_recoveries
        self.extras["log"]["Metrics/Balance/player_0_stable_hit_rate"] = player_0_stable_hit_rate
        self.extras["log"]["Metrics/Balance/player_1_stable_hit_rate"] = player_1_stable_hit_rate
        for side in range(2):
            player = f"player_{side}"
            self.extras["log"][f"Metrics/Movement/{player}_mean_root_speed"] = mean_root_speeds[side]
            self.extras["log"][f"Metrics/Movement/{player}_root_displacement"] = root_displacements[side]
            self.extras["log"][f"Metrics/Movement/{player}_base_progress"] = mean_base_progress[side]
            self.extras["log"][f"Metrics/Movement/{player}_support_center_progress"] = (
                mean_support_center_progress[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_support_center_displacement"] = (
                support_center_displacements[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_both_feet_progress"] = (
                mean_both_feet_progress[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_completed_gait_cycles"] = (
                mean_completed_gait_cycles[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_mean_trailing_step_length"] = (
                mean_trailing_step_lengths[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_stance_stretch_rate"] = (
                stance_stretch_rates[side]
            )
            self.extras["log"][f"Metrics/Movement/{player}_lean_without_step_rate"] = (
                lean_without_step_rates[side]
            )
        opening_hitter = self.initial_hitter[env_ids]
        self.just_hit[env_ids] = False
        self.next_hitter[env_ids] = opening_hitter
        self.hit_count[env_ids] = 0
        self.last_hitter[env_ids] = -1
        self.rally_resolved[env_ids] = False
        self.rally_just_resolved[env_ids] = False
        self.rally_loser[env_ids] = -1
        self.shuttle_landed[env_ids] = False
        self.net_fault[env_ids] = False
        self.out_fault[env_ids] = False
        self.outgoing_eval_step[env_ids] = -1
        self.approach_min_distance[env_ids] = torch.inf
        self.approach_event_distance[env_ids] = 0.0
        self.approach_reward_event[env_ids] = False
        self.approach_reward_pending[env_ids] = False
        self.approach_reward_pending[env_ids, opening_hitter] = True
        self.intercept_progress[env_ids] = 0.0
        self.base_intercept_progress[env_ids] = 0.0
        self.return_opportunity_slot[env_ids] = -1
        self.return_opportunity_pending[env_ids] = False
        self.return_hit_pending[env_ids] = False
        self.successful_cross_event[env_ids] = False
        self.return_opportunity_count[env_ids] = 0
        self.return_contact_count[env_ids] = 0
        self.successful_return_count[env_ids] = 0
        self.missed_receive_count[env_ids] = 0
        self.missed_receive_event[env_ids] = False
        self.contact_failed_return_count[env_ids] = 0
        self.opponent_fault_ended_opportunity_count[env_ids] = 0
        self.net_fault_count[env_ids] = 0
        self.out_fault_count[env_ids] = 0
        self.stable_hit_event[env_ids] = False
        self._stable_hit_pending[env_ids] = False
        self._stable_hit_steps[env_ids] = 0
        self._stable_hit_count[env_ids] = 0
        opening_slots = self.return_history_next[env_ids, opening_hitter]
        self.return_history[env_ids, opening_hitter, opening_slots] = False
        self.return_history_next[env_ids, opening_hitter] = (opening_slots + 1) % self.return_history_window
        self.return_opportunity_slot[env_ids, opening_hitter] = opening_slots
        self.return_opportunity_pending[env_ids, opening_hitter] = True
        self.return_opportunity_count[env_ids, opening_hitter] += 1
        self.agent_state[env_ids] = self.READY
        self.fallen[env_ids] = False
        self.fall_event[env_ids] = False
        self.recovery_event[env_ids] = False
        self._fall_candidate_steps[env_ids] = 0
        self._recovery_candidate_steps[env_ids] = 0
        self._fall_count[env_ids] = 0
        self._recovery_count[env_ids] = 0
        new_pos = self._shuttle.data.root_pos_w[env_ids]
        self.prev_shuttle_pos_w[env_ids] = new_pos
        self.curr_shuttle_pos_w[env_ids] = new_pos
        if hasattr(self, "_amp_state_history"):
            self._reset_amp_history(env_ids)
        if hasattr(self, "intercept_point_w"):
            self._reset_intercept_state(env_ids)
        if hasattr(self, "_episode_root_start_w"):
            self._reset_movement_state(env_ids)
