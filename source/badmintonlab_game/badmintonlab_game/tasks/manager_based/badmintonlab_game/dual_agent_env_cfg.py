import math

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from badmintonlab_game.assets.robots.booster import T1_ACTION_SCALE

from . import mdp
from .badminton_scene_cfg import (
    _COURT_CFG,
    _ROBOT_RESET_Y_RANGE,
    DualAgentSceneCfg,
)


@configclass
class DualActionsCfg:
    player_0 = mdp.JointPositionActionCfg(
        asset_name="robot_0", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )
    player_1 = mdp.JointPositionActionCfg(
        asset_name="robot_1", joint_names=[".*"], use_default_offset=True, scale=T1_ACTION_SCALE
    )


@configclass
class DualObservationsCfg:
    @configclass
    class Player0Cfg(ObsGroup):
        robot_heading_court = ObsTerm(
            func=mdp.canonical_robot_heading_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
        )
        robot_pos_court = ObsTerm(
            func=mdp.canonical_robot_pos_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 0}
        )
        shuttle_pos_b = ObsTerm(
            func=mdp.shuttle_pos_b,
            params={"asset_cfg": SceneEntityCfg("robot_0"), "shuttle_cfg": SceneEntityCfg("shuttle")},
        )
        shuttle_vel_b = ObsTerm(
            func=mdp.shuttle_vel_b,
            params={"asset_cfg": SceneEntityCfg("robot_0"), "shuttle_cfg": SceneEntityCfg("shuttle")},
        )
        opponent_heading_court = ObsTerm(
            func=mdp.canonical_robot_heading_court, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 0}
        )
        opponent_pos_court = ObsTerm(
            func=mdp.canonical_robot_pos_court, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 0}
        )
        opponent_projected_gravity = ObsTerm(
            func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot_1")}
        )
        opponent_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_1")})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot_0")})
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot_0")})
        projected_gravity = ObsTerm(func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot_0")})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "player_0"})
        predicted_intercept = ObsTerm(
            func=mdp.predicted_intercept_observation,
            params={
                "asset_cfg": SceneEntityCfg("robot_0", body_names=["racket_sweet_spot"]),
                "shuttle_cfg": SceneEntityCfg("shuttle"),
                "side": 0,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class Player1Cfg(ObsGroup):
        robot_heading_court = ObsTerm(
            func=mdp.canonical_robot_heading_court, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
        )
        robot_pos_court = ObsTerm(
            func=mdp.canonical_robot_pos_court, params={"asset_cfg": SceneEntityCfg("robot_1"), "side": 1}
        )
        shuttle_pos_b = ObsTerm(
            func=mdp.shuttle_pos_b,
            params={"asset_cfg": SceneEntityCfg("robot_1"), "shuttle_cfg": SceneEntityCfg("shuttle")},
        )
        shuttle_vel_b = ObsTerm(
            func=mdp.shuttle_vel_b,
            params={"asset_cfg": SceneEntityCfg("robot_1"), "shuttle_cfg": SceneEntityCfg("shuttle")},
        )
        opponent_heading_court = ObsTerm(
            func=mdp.canonical_robot_heading_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 1}
        )
        opponent_pos_court = ObsTerm(
            func=mdp.canonical_robot_pos_court, params={"asset_cfg": SceneEntityCfg("robot_0"), "side": 1}
        )
        opponent_projected_gravity = ObsTerm(
            func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot_0")}
        )
        opponent_joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_0")})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, params={"asset_cfg": SceneEntityCfg("robot_1")})
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, params={"asset_cfg": SceneEntityCfg("robot_1")})
        projected_gravity = ObsTerm(func=mdp.projected_gravity, params={"asset_cfg": SceneEntityCfg("robot_1")})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot_1")})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot_1")})
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "player_1"})
        predicted_intercept = ObsTerm(
            func=mdp.predicted_intercept_observation,
            params={
                "asset_cfg": SceneEntityCfg("robot_1", body_names=["racket_sweet_spot"]),
                "shuttle_cfg": SceneEntityCfg("shuttle"),
                "side": 1,
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    player_0: Player0Cfg = Player0Cfg()
    player_1: Player1Cfg = Player1Cfg()


@configclass
class DualEventsCfg:
    reset_robot_0_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0"),
            "pose_range": {
                "x": (-0.5 * _COURT_CFG.half_length - 0.35, -0.5 * _COURT_CFG.half_length + 0.35),
                "y": _ROBOT_RESET_Y_RANGE,
                "z": (-0.01, 0.01),
                "roll": (-0.03, 0.03),
                "pitch": (-0.03, 0.03),
                "yaw": (-0.12, 0.12),
            },
            "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_1_root = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_1"),
            "pose_range": {
                "x": (0.5 * _COURT_CFG.half_length - 0.35, 0.5 * _COURT_CFG.half_length + 0.35),
                "y": _ROBOT_RESET_Y_RANGE,
                "z": (-0.01, 0.01),
                "roll": (-0.03, 0.03),
                "pitch": (-0.03, 0.03),
                "yaw": (math.pi - 0.12, math.pi + 0.12),
            },
            "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_robot_0_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"]),
            "position_range": (0.98, 1.02),
            "velocity_range": (0.0, 0.0),
        },
    )
    reset_robot_1_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot_1", joint_names=[".*"]),
            "position_range": (0.98, 1.02),
            "velocity_range": (0.0, 0.0),
        },
    )
    reset_shuttle_pose = EventTerm(
        func=mdp.reset_shuttle_drop_state,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("shuttle"),
            "canonical_position": (-0.5 * _COURT_CFG.half_length + 0.8, 0.0, 2.2),
        },
    )


@configclass
class Player0RewardsCfg:
    """Default duel objective: win/loss plus zero-at-ideal task and control costs."""

    anti_fall = RewTerm(
        func=mdp.agent_root_height_violation_cost,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "minimum_height": 0.55, "height_sigma": 10.0},
    )
    root_orientation = RewTerm(
        func=mdp.agent_root_orientation_violation_cost,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot_0"),
            "side": 0,
            "max_rp_angle_deg": 45.0,
            "max_yaw_angle_deg": 90.0,
            "rad_sigma": 10.0,
        },
    )
    balance = RewTerm(
        func=mdp.agent_balance_cost,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot_0"),
            "target_height": 0.65,
            "height_scale": 0.15,
            "tilt_weight": 1.0,
            "max_cost": 2.0,
        },
    )
    fall = RewTerm(func=mdp.agent_fall_event_cost, weight=-1.5, params={"side": 0})
    recovery = RewTerm(func=mdp.agent_recovery_event_reward, weight=0.25, params={"side": 0})
    base_roll_pitch_rate = RewTerm(
        func=mdp.agent_base_roll_pitch_angular_velocity_cost,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "max_cost": 25.0},
    )
    base_vertical_velocity = RewTerm(
        func=mdp.agent_base_vertical_velocity_cost,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot_0"), "max_cost": 9.0},
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_0", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot_0", joint_names=[".*"])}
    )
    action_rate = RewTerm(func=mdp.agent_action_rate_l2, weight=-0.01, params={"action_name": "player_0"})
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_0", body_names=["left_foot_link", "right_foot_link"])},
    )
    interval_approach = RewTerm(
        func=mdp.agent_interval_approach_cost,
        weight=-0.25,
        params={
            "side": 0,
            "min_height": 0.5,
            "max_height": 2.0,
            "full_reward_radius": 0.1,
            "distance_sigma": 0.45,
        },
    )
    intercept_progress = RewTerm(
        func=mdp.agent_intercept_progress_reward,
        weight=0.10,
        params={"side": 0, "max_progress": 0.02},
    )
    base_intercept_progress = RewTerm(
        func=mdp.agent_base_intercept_progress_reward,
        weight=0.0,
        params={"side": 0, "max_progress": 0.05},
    )
    support_center_intercept_progress = RewTerm(
        func=mdp.agent_support_center_intercept_progress_reward,
        weight=1.0,
        params={"side": 0, "max_progress": 0.05},
    )
    footstep_intercept_progress = RewTerm(
        func=mdp.agent_footstep_intercept_progress_reward,
        weight=0.5,
        params={"side": 0, "max_progress": 0.02},
    )
    both_feet_intercept_progress = RewTerm(
        func=mdp.agent_both_feet_intercept_progress_reward,
        weight=4.0,
        params={"side": 0, "max_progress": 0.02},
    )
    completed_gait_cycle = RewTerm(
        func=mdp.agent_completed_gait_cycle_reward,
        weight=2.0,
        params={"side": 0},
    )
    stance_stretch = RewTerm(func=mdp.agent_stance_stretch_cost, weight=-1.0, params={"side": 0})
    lean_without_step = RewTerm(
        func=mdp.agent_lean_without_step_cost,
        weight=-0.5,
        params={"side": 0},
    )
    outgoing_quality = RewTerm(
        func=mdp.agent_outgoing_shot_quality_cost,
        weight=-0.25,
        params={
            "shuttle_cfg": SceneEntityCfg("shuttle"),
            "side": 0,
            "target_speed": 10.0,
            "minimum_net_clearance_height": 1.55,
            "direction_sigma": 0.15,
        },
    )
    effective_hit = RewTerm(func=mdp.agent_effective_hit_reward, weight=2.0, params={"side": 0})
    missed_receive = RewTerm(func=mdp.agent_missed_receive_cost, weight=-1.0, params={"side": 0})
    successful_cross = RewTerm(func=mdp.agent_successful_cross_reward, weight=2.0, params={"side": 0})
    stable_after_hit = RewTerm(func=mdp.agent_stable_after_hit_reward, weight=1.0, params={"side": 0})
    rally_result = RewTerm(func=mdp.agent_rally_result_reward, weight=10.0, params={"side": 0})


@configclass
class Player1RewardsCfg:
    """Player-1 mirror of the default duel objective."""

    anti_fall = RewTerm(
        func=mdp.agent_root_height_violation_cost,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "minimum_height": 0.55, "height_sigma": 10.0},
    )
    root_orientation = RewTerm(
        func=mdp.agent_root_orientation_violation_cost,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot_1"),
            "side": 1,
            "max_rp_angle_deg": 45.0,
            "max_yaw_angle_deg": 90.0,
            "rad_sigma": 10.0,
        },
    )
    balance = RewTerm(
        func=mdp.agent_balance_cost,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot_1"),
            "target_height": 0.65,
            "height_scale": 0.15,
            "tilt_weight": 1.0,
            "max_cost": 2.0,
        },
    )
    fall = RewTerm(func=mdp.agent_fall_event_cost, weight=-1.5, params={"side": 1})
    recovery = RewTerm(func=mdp.agent_recovery_event_reward, weight=0.25, params={"side": 1})
    base_roll_pitch_rate = RewTerm(
        func=mdp.agent_base_roll_pitch_angular_velocity_cost,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "max_cost": 25.0},
    )
    base_vertical_velocity = RewTerm(
        func=mdp.agent_base_vertical_velocity_cost,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot_1"), "max_cost": 9.0},
    )
    racket_ground = RewTerm(
        func=mdp.racket_ground_support_penalty,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("racket_ground_contact_1", body_names=["racket_link"]),
            "force_threshold": 3.0,
            "force_scale": 10.0,
            "max_penalty": 1.0,
        },
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits, weight=-3.0, params={"asset_cfg": SceneEntityCfg("robot_1", joint_names=[".*"])}
    )
    action_rate = RewTerm(func=mdp.agent_action_rate_l2, weight=-0.01, params={"action_name": "player_1"})
    foot_slip = RewTerm(
        func=mdp.foot_slip_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot_1", body_names=["left_foot_link", "right_foot_link"])},
    )
    interval_approach = RewTerm(
        func=mdp.agent_interval_approach_cost,
        weight=-0.25,
        params={
            "side": 1,
            "min_height": 0.5,
            "max_height": 2.0,
            "full_reward_radius": 0.1,
            "distance_sigma": 0.45,
        },
    )
    intercept_progress = RewTerm(
        func=mdp.agent_intercept_progress_reward,
        weight=0.10,
        params={"side": 1, "max_progress": 0.02},
    )
    base_intercept_progress = RewTerm(
        func=mdp.agent_base_intercept_progress_reward,
        weight=0.0,
        params={"side": 1, "max_progress": 0.05},
    )
    support_center_intercept_progress = RewTerm(
        func=mdp.agent_support_center_intercept_progress_reward,
        weight=1.0,
        params={"side": 1, "max_progress": 0.05},
    )
    footstep_intercept_progress = RewTerm(
        func=mdp.agent_footstep_intercept_progress_reward,
        weight=0.5,
        params={"side": 1, "max_progress": 0.02},
    )
    both_feet_intercept_progress = RewTerm(
        func=mdp.agent_both_feet_intercept_progress_reward,
        weight=4.0,
        params={"side": 1, "max_progress": 0.02},
    )
    completed_gait_cycle = RewTerm(
        func=mdp.agent_completed_gait_cycle_reward,
        weight=2.0,
        params={"side": 1},
    )
    stance_stretch = RewTerm(func=mdp.agent_stance_stretch_cost, weight=-1.0, params={"side": 1})
    lean_without_step = RewTerm(
        func=mdp.agent_lean_without_step_cost,
        weight=-0.5,
        params={"side": 1},
    )
    outgoing_quality = RewTerm(
        func=mdp.agent_outgoing_shot_quality_cost,
        weight=-0.25,
        params={
            "shuttle_cfg": SceneEntityCfg("shuttle"),
            "side": 1,
            "target_speed": 10.0,
            "minimum_net_clearance_height": 1.55,
            "direction_sigma": 0.15,
        },
    )
    effective_hit = RewTerm(func=mdp.agent_effective_hit_reward, weight=2.0, params={"side": 1})
    missed_receive = RewTerm(func=mdp.agent_missed_receive_cost, weight=-1.0, params={"side": 1})
    successful_cross = RewTerm(func=mdp.agent_successful_cross_reward, weight=2.0, params={"side": 1})
    stable_after_hit = RewTerm(func=mdp.agent_stable_after_hit_reward, weight=1.0, params={"side": 1})
    rally_result = RewTerm(func=mdp.agent_rally_result_reward, weight=10.0, params={"side": 1})


@configclass
class DualTerminationsCfg:
    # Match episodes end only on badminton events; the configured episode
    # length remains metadata for the RL runner and must not reset a rally.
    time_out = None
    rally_resolved = DoneTerm(func=mdp.rally_resolved)


@configclass
class DualAgentBadmintonEnvCfg(ManagerBasedRLEnvCfg):
    scene: DualAgentSceneCfg = DualAgentSceneCfg(num_envs=2048, env_spacing=15.0)
    observations: DualObservationsCfg = DualObservationsCfg()
    actions: DualActionsCfg = DualActionsCfg()
    events: DualEventsCfg = DualEventsCfg()
    rewards: Player0RewardsCfg = Player0RewardsCfg()
    player_1_rewards: Player1RewardsCfg = Player1RewardsCfg()
    terminations: DualTerminationsCfg = DualTerminationsCfg()
    shuttle_mass = 0.00519
    shuttle_drag_k = 0.00110
    gravity_z = -9.81
    shuttle_landing_detection_height = 0.03
    hit_contact_threshold = 1.0
    return_history_window = 8
    intercept_horizon = 0.6
    intercept_prediction_dt = 0.02
    intercept_min_height = 0.5
    intercept_max_height = 2.0
    base_intercept_stance_offset = 0.5
    base_intercept_foot_clearance = 0.035
    base_intercept_support_max_vertical_speed = 0.2
    base_intercept_foot_min_target_distance = 0.15
    base_intercept_support_progress_scale = 0.005
    base_intercept_foot_landing_clearance = 0.0175
    base_intercept_min_step_length = 0.08
    base_intercept_min_trailing_step_length = 0.06
    base_intercept_min_completed_support_progress = 0.03
    base_intercept_min_gait_cycle_progress = 0.05
    base_intercept_max_extra_stance_span = 0.18
    base_intercept_stance_stretch_scale = 0.12
    base_intercept_lean_min_target_distance = 0.25
    base_intercept_lean_min_root_speed = 0.15
    base_intercept_lean_max_support_speed = 0.03
    base_intercept_time_reference = 0.2
    base_intercept_min_time = 0.1
    base_intercept_min_urgency = 0.5
    base_intercept_max_urgency = 2.0

    # Fall/recovery hysteresis.  These states affect reward only: a fall never
    # resolves the rally or terminates the episode.
    fall_height = 0.52
    fall_tilt_deg = 60.0
    fall_persistence_steps = 5
    recovery_height = 0.65
    recovery_tilt_deg = 20.0
    recovery_persistence_steps = 10
    stable_hit_window_steps = 15
    stable_hit_min_height = 0.60
    stable_hit_max_tilt_deg = 30.0

    process_reward_cap: int = 4

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.viewer.origin_type = "world"
        self.viewer.eye = (7.0, -9.0, 5.0)
        self.viewer.lookat = (0.0, 0.0, 0.8)
        self.court = _COURT_CFG
        from badmintonlab_game.assets.court import create_badminton_court

        for asset_name, asset_cfg in create_badminton_court(self.court).items():
            setattr(self.scene, asset_name, asset_cfg)
