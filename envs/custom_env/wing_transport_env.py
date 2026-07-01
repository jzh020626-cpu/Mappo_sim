"""Pure Python task-level simulator for three-AGV wing transport.

This module intentionally has no ROS2, Gazebo, networking, or real-machine
control dependency. It models the task-level interface needed by light_mappo.
"""

from __future__ import annotations

from pathlib import Path
import math
import os
from typing import Any

import numpy as np
import yaml

from envs.custom_env.wing_actuator import apply_deadband, default_deadband_flags
from envs.custom_env.wing_comm_cache import DelayDropModel, ScheduledMessageChannel, watchdog_mode
from envs.custom_env.wing_force_proxy import compute_force_proxy, flatten_force_metrics
from envs.custom_env.wing_geometry import (
    body_frame_error,
    finite_array,
    formation_error,
    rot2,
    target_support_points,
    wrap_angle,
)
from envs.custom_env.wing_reward import compute_reward
from envs.custom_env.wing_role_reward import compute_role_rewards, flatten_role_reward_metrics
from envs.custom_env.wing_rule_policy import WingRulePolicy
from envs.custom_env.wing_parameter_action import (
    compute_parameter_penalty,
    default_parameter_values,
    map_parameter_action,
)
from envs.custom_env.wing_slide_model import SlideModel, flatten_slide_metrics
from envs.custom_env.wing_scenarios import get_scenario, sample_scenario, Scenario


PHASES = ['standby', 'approach', 'slide_align', 'level_recenter', 'transport', 'abort']


class WingTransportEnv:
    """Three-agent task-level wing transport environment."""

    def __init__(self, config_path: str | None = None, scenario_name: str | None = None, seed: int = 0):
        project_root = Path(__file__).resolve().parents[2]
        default_config = project_root / 'configs' / 'wing_three_agv_real_aligned.yaml'
        self.config_path = Path(config_path or os.environ.get('WING_CONFIG_PATH', default_config))
        with self.config_path.open('r', encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f)
        self.robot_names = list(self.cfg['robots']['names'])
        self.agent_num = len(self.robot_names)
        self.chassis_action_dim = 2
        self.dt = float(self.cfg['control']['actor_dt'])
        self.v_max = float(self.cfg['control']['v_max_transport'])
        self.w_max = float(self.cfg['control']['w_max_transport'])
        self.dv_max = float(self.cfg['control']['dv_max'])
        self.dw_max = float(self.cfg['control']['dw_max'])
        self.base_max_steps = int(self.cfg['task']['max_steps'])
        self.max_steps = self.base_max_steps
        self.settle_steps_after_path_finished = 0
        self.bounds = np.asarray(self.cfg['task']['workspace_bounds'], dtype=np.float64)
        self.collision_distance = float(self.cfg['task'].get('collision_distance', 0.15))
        self.thresholds = dict(self.cfg['thresholds'])
        self.reward_weights = dict(self.cfg.get('reward', {}))
        self.control_mode = str(self.cfg.get('control_mode', self.cfg.get('control', {}).get('control_mode', 'direct'))).lower()
        self.residual_cfg = dict(self.cfg.get('residual_action', {}))
        self.residual_penalty_cfg = dict(self.cfg.get('residual_penalty', {}))
        self.residual_enabled = bool(self.residual_cfg.get('enabled', False)) or self.control_mode == 'residual'
        self.residual_base_policy = str(self.residual_cfg.get('base_policy', 'payload_rule'))
        self.delta_v_max = float(self.residual_cfg.get('delta_v_max', 0.03))
        self.delta_w_max = float(self.residual_cfg.get('delta_w_max', 0.08))
        self.residual_saturation_threshold = float(self.residual_cfg.get('saturation_threshold', 0.98))
        self.parameter_cfg = dict(self.cfg.get('parameter_action', {}))
        self.parameter_penalty_cfg = dict(self.cfg.get('parameter_penalty', {}))
        self.parameter_enabled = bool(self.parameter_cfg.get('enabled', False)) or self.control_mode in ('parameter', 'parameter_slow')
        self.parameter_action_dim = int(self.parameter_cfg.get('action_dim', 4))
        self.parameter_update_cfg = dict(self.cfg.get('parameter_update', {}))
        self.parameter_slow_enabled = bool(self.parameter_enabled and (self.control_mode == 'parameter_slow' or self.parameter_update_cfg.get('mode', 'step') == 'hold'))
        self.parameter_update_period_steps = max(1, int(self.parameter_update_cfg.get('update_period_steps', 1)))
        if self.residual_enabled and self.residual_base_policy != 'payload_rule':
            raise ValueError(f'unsupported residual base policy {self.residual_base_policy!r}')
        if self.parameter_enabled and self.residual_enabled:
            raise ValueError('parameter and residual control modes are mutually exclusive')
        if self.parameter_enabled and self.parameter_action_dim not in (3, 4):
            raise ValueError(f'parameter action_dim must be 3 or 4, got {self.parameter_action_dim}')
        self.action_dim = self.parameter_action_dim if self.parameter_enabled else self.chassis_action_dim
        self.actuator_cfg = dict(self.cfg.get('actuator', {}))
        self.slide_cfg = dict(self.cfg.get('slide', {}))
        self.force_cfg = dict(self.cfg.get('force_proxy', {}))
        self.role_reward_cfg = dict(self.cfg.get('role_reward', {}))
        self.rng = np.random.default_rng(seed)
        self.seed_value = seed
        self.fixed_scenario_name = scenario_name or os.environ.get('WING_SCENARIO')
        support = [self.cfg['payload']['support_offsets'][name] for name in self.robot_names]
        yaw_deg = [self.cfg['payload']['yaw_offsets_deg'][name] for name in self.robot_names]
        self.base_support_offsets = np.asarray(support, dtype=np.float64)
        self.base_yaw_offsets_rad = np.deg2rad(np.asarray(yaw_deg, dtype=np.float64))
        self.chassis_action_low = np.asarray([-self.v_max, -self.w_max], dtype=np.float32)
        self.chassis_action_high = np.asarray([self.v_max, self.w_max], dtype=np.float32)
        if self.parameter_enabled:
            self.action_low = -np.ones(self.action_dim, dtype=np.float32)
            self.action_high = np.ones(self.action_dim, dtype=np.float32)
        else:
            self.action_low = self.chassis_action_low.copy()
            self.action_high = self.chassis_action_high.copy()
        self.axis_direction_uncertain_for_real_machine = bool(
            self.cfg['mocap'].get('axis_direction_uncertain_for_real_machine', True)
        )
        self.obs_dim = 39
        self.state_dim = self.obs_dim * self.agent_num
        self.reset()

    def seed(self, seed: int) -> None:
        self.seed_value = int(seed)
        self.rng = np.random.default_rng(self.seed_value)

    def reset(self, scenario_name: str | None = None) -> np.ndarray:
        if scenario_name is not None:
            self.scenario = get_scenario(scenario_name)
        elif self.fixed_scenario_name:
            self.scenario = get_scenario(self.fixed_scenario_name)
        elif bool(self.cfg.get('scenarios', {}).get('randomize_on_reset', False)):
            self.scenario = sample_scenario(self.rng)
        else:
            self.scenario = get_scenario(self.cfg.get('scenarios', {}).get('default', 'straight_transport'))

        self.max_steps = int(getattr(self.scenario, 'max_steps', None) or self.base_max_steps)
        self.settle_steps_after_path_finished = int(getattr(self.scenario, 'settle_steps_after_path_finished', 0))
        self.time = 0.0
        self.step_count = 0
        self.path_finished_step: int | None = None
        self.path_progress = 0.0
        self.prev_path_progress = 0.0
        self.phase = 'approach'
        self.done_reason = 'running'
        slide_default = float(self.slide_cfg.get('displacement_default_m', 0.0))
        self.slide_displacement = np.full(self.agent_num, slide_default, dtype=np.float64)
        self.slide_models = [SlideModel(self.slide_cfg) for _ in range(self.agent_num)]
        for slide_model in self.slide_models:
            slide_model.reset()
        self._apply_scenario_slide_stress()
        self.prev_support_errors_for_force = np.zeros(self.agent_num, dtype=np.float64)
        self.last_force_result = None
        self.last_force_metrics_flat: dict[str, Any] = {}
        self.last_slide_metrics_flat: dict[str, Any] = {}
        self.support_offsets = self.base_support_offsets.copy()
        self.support_offset_noise = np.zeros_like(self.support_offsets)
        self.diagnostic_support_offset_bias = self._scenario_vector('support_offset_bias_m', (self.agent_num, 2))
        if self.scenario.support_offset_noise_m > 0.0:
            self.support_offset_noise = self.rng.normal(0.0, self.scenario.support_offset_noise_m, self.support_offsets.shape)
            self.support_offsets += self.support_offset_noise
        self.support_offsets += self.diagnostic_support_offset_bias
        self.yaw_offsets_rad = self.base_yaw_offsets_rad.copy()
        self.diagnostic_yaw_offset_bias_rad = self._scenario_vector('yaw_offset_bias_rad', (self.agent_num,))
        self.yaw_offsets_rad += self.diagnostic_yaw_offset_bias_rad
        self.diagnostic_payload_yaw_error_rad = float(getattr(self.scenario, 'diagnostic_payload_yaw_error_rad', 0.0))
        self.wing_pose = self.scenario.pose_at(0.0)
        targets, target_yaws = target_support_points(self.wing_pose, self.support_offsets, self.yaw_offsets_rad)
        backoff = rot2(self.wing_pose[2]) @ np.array([-self.scenario.init_backoff_m, 0.0])
        noise_xy = float(self.cfg['domain_randomization'].get('init_pose_noise_xy', 0.0))
        noise_yaw = float(self.cfg['domain_randomization'].get('init_yaw_noise_rad', 0.0))
        self.robot_state = np.zeros((self.agent_num, 5), dtype=np.float64)
        for i in range(self.agent_num):
            self.robot_state[i, 0:2] = targets[i] + backoff + self.rng.normal(0.0, noise_xy, 2)
            self.robot_state[i, 2] = wrap_angle(target_yaws[i] + self.rng.normal(0.0, noise_yaw))
        self.prev_support_errors_for_force = np.linalg.norm(self.robot_state[:, :2] - targets, axis=1)
        self.prev_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_raw_action = np.zeros((self.agent_num, self.action_dim), dtype=np.float64)
        self.last_applied_action = np.zeros_like(self.prev_action)
        self.last_actual_action = np.zeros_like(self.prev_action)
        self.last_deadband_flags = default_deadband_flags(self.agent_num)
        self.last_clamp_flags = np.zeros(self.agent_num, dtype=bool)
        self.last_rate_limit_flags = np.zeros(self.agent_num, dtype=bool)
        self.watchdog_modes = ['normal'] * self.agent_num
        self.last_action_delta = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self._reset_residual_logs()
        self._reset_parameter_logs()
        self.last_metrics: dict[str, Any] | None = None
        self.last_reward_components: dict[str, float] = {}
        self.last_reward_total = 0.0
        self.channels = self._build_channels()
        self._reset_channels()
        obs = self._build_obs()
        self._assert_obs(obs)
        return obs

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        actions = np.asarray(actions, dtype=np.float64)
        assert actions.shape == (self.agent_num, self.action_dim), actions.shape
        if not np.all(np.isfinite(actions)):
            raise FloatingPointError(f'action contains NaN/Inf: {actions}')
        self.last_raw_action = actions.copy()
        t_next = self.time + self.dt
        self.prev_path_progress = self.path_progress

        source_actions = self._resolve_control_source_actions(actions)
        commanded = self._commands_after_scheduler_watchdog(source_actions, t_next)
        actual = self._apply_actuator_model(commanded)
        self.last_applied_action = commanded.copy()
        self.last_actual_action = actual.copy()
        self._integrate_robots(actual)
        self._step_slide_models()
        self.path_progress = self.scenario.advance(self.path_progress, self.dt)
        self.wing_pose = self.scenario.pose_at(self.path_progress)
        self.time = t_next
        self.step_count += 1
        if self.path_progress >= self.scenario.total_length - 1e-9 and self.path_finished_step is None:
            self.path_finished_step = self.step_count
        self._update_observation_channels()

        metrics = self._compute_metrics(commanded)
        reward_result = compute_reward(metrics, self.reward_weights)
        self.last_metrics = metrics
        self.last_reward_components = dict(reward_result.components)
        self.last_reward_total = float(reward_result.reward)
        obs = self._build_obs(metrics)
        self._assert_obs(obs)
        if metrics.get('role_reward', {}).get('include_in_training_reward', False):
            reward = np.asarray(metrics['role_reward']['total'], dtype=np.float32).reshape(self.agent_num, 1)
        else:
            reward = np.full((self.agent_num, 1), reward_result.reward, dtype=np.float32)
        done = np.full((self.agent_num,), bool(metrics['done']), dtype=bool)
        info = []
        for i, name in enumerate(self.robot_names):
            info.append(
                {
                    'robot': name,
                    'scenario': self.scenario.name,
                    'phase': self.phase,
                    'done_reason': self.done_reason,
                    'success': bool(metrics['success']),
                    'failure': bool(metrics['failure']),
                    'support_error': float(metrics['support_errors'][i]),
                    'yaw_error': float(metrics['yaw_errors'][i]),
                    'path_progress': float(self.path_progress / max(1e-9, self.scenario.total_length)),
                    'aoi': dict(metrics['aoi']),
                    'watchdog_mode': self.watchdog_modes[i],
                    'reward_components': dict(reward_result.components),
                    'applied_action': commanded[i].astype(float).tolist(),
                    'actual_action': actual[i].astype(float).tolist(),
                    'slide_state': metrics['slide_metrics'][i],
                    'force_proxy': {
                        'force_proxy_n': float(metrics['force_proxy']['per_agent']['force_proxy_n'][i]),
                        'force_lateral_proxy_n': float(metrics['force_proxy']['per_agent']['force_lateral_proxy_n'][i]),
                        'force_vertical_proxy_n': float(metrics['force_proxy']['per_agent']['force_vertical_proxy_n'][i]),
                        'force_rate_nps': float(metrics['force_proxy']['per_agent']['force_rate_nps'][i]),
                        'force_overload_flag': bool(metrics['force_proxy']['per_agent']['force_overload_flag'][i]),
                    },
                    'role_reward': {
                        'team': float(metrics['role_reward']['team']),
                        'local': float(metrics['role_reward']['local'][i]),
                        'role': float(metrics['role_reward']['role'][i]),
                        'total': float(metrics['role_reward']['total'][i]),
                    },
                }
            )
        return obs, reward, done, info

    def get_global_state(self) -> np.ndarray:
        return self._build_obs().reshape(-1).astype(np.float32)

    def current_targets(self) -> tuple[np.ndarray, np.ndarray]:
        return target_support_points(self.wing_pose, self.support_offsets, self.yaw_offsets_rad)

    def _reset_residual_logs(self) -> None:
        self.last_policy_action_raw = np.zeros((self.agent_num, self.action_dim), dtype=np.float64)
        self.last_base_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.prev_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_residual_rate = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_final_action_source = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_residual_saturation_flags = np.zeros(self.agent_num, dtype=bool)

    def _reset_parameter_logs(self) -> None:
        self.last_parameter_action_raw = np.zeros((self.agent_num, self.action_dim), dtype=np.float64)
        self.last_parameter_values = default_parameter_values(self.agent_num, self.parameter_cfg)
        self.prev_parameter_values = self.last_parameter_values.copy()
        self.last_parameter_rate = np.zeros((self.agent_num, 4), dtype=np.float64)
        self.last_parameter_saturation_flags = np.zeros(self.agent_num, dtype=bool)
        self.last_parameter_force_relief_scale = np.ones(self.agent_num, dtype=np.float64)
        self.last_parameter_hold_active = False
        self.parameter_update_count = 0

    def _resolve_control_source_actions(self, actions: np.ndarray) -> np.ndarray:
        if self.parameter_enabled:
            return self._resolve_parameter_actions(actions)
        if not self.residual_enabled:
            self.last_policy_action_raw = actions.copy()
            self.last_base_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
            self.last_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
            self.prev_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
            self.last_residual_rate = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
            self.last_final_action_source = actions.copy()
            self.last_residual_saturation_flags = np.zeros(self.agent_num, dtype=bool)
            return actions

        raw = np.asarray(actions, dtype=np.float64)
        bounded = np.tanh(raw)
        scale = np.array([self.delta_v_max, self.delta_w_max], dtype=np.float64)
        residual = bounded * scale
        previous_residual = self.prev_residual_action.copy()
        base = WingRulePolicy(self).act().astype(np.float64)
        final = base + residual
        self.last_policy_action_raw = raw.copy()
        self.last_base_action = base.copy()
        self.last_residual_action = residual.copy()
        self.last_residual_rate = (residual - previous_residual) / max(1e-9, self.dt)
        self.prev_residual_action = residual.copy()
        self.last_final_action_source = final.copy()
        self.last_residual_saturation_flags = np.any(np.abs(bounded) >= self.residual_saturation_threshold, axis=1)
        return final

    def _resolve_parameter_actions(self, actions: np.ndarray) -> np.ndarray:
        raw = np.asarray(actions, dtype=np.float64)
        update_now = (not self.parameter_slow_enabled) or (self.step_count % self.parameter_update_period_steps == 0)
        previous = self.prev_parameter_values.copy()
        if update_now:
            mapped = map_parameter_action(raw, self.parameter_cfg)
            parameter_values = mapped.values.copy()
            parameter_rate = (parameter_values - previous) / max(1e-9, self.dt)
            saturation_flags = mapped.saturation_flags.copy()
            self.parameter_update_count += 1
            self.last_parameter_hold_active = False
        else:
            parameter_values = self.last_parameter_values.copy()
            parameter_rate = np.zeros((self.agent_num, 4), dtype=np.float64)
            saturation_flags = np.zeros(self.agent_num, dtype=bool)
            self.last_parameter_hold_active = True
        base = WingRulePolicy(self).act(parameter_values=parameter_values).astype(np.float64)
        final = base.copy()
        relief_scale = np.ones(self.agent_num, dtype=np.float64)
        force_gain = parameter_values[:, 3]
        if np.any(force_gain > 1e-12) and self.last_force_result is not None:
            force_data = self.last_force_result.as_dict()['per_agent']
            force_values = np.asarray(force_data.get('force_proxy_n', np.zeros(self.agent_num)), dtype=np.float64)
            mean_force = float(np.mean(force_values))
            force_limit = max(1e-9, float(self.force_cfg.get('force_limit_n', 65.0)))
            overload_fraction = np.clip((force_values - mean_force) / force_limit, 0.0, 0.10)
            relief_scale = 1.0 - force_gain * overload_fraction
            final[:, 0] *= relief_scale
        self.last_policy_action_raw = raw.copy()
        self.last_parameter_action_raw = raw.copy()
        self.last_parameter_values = parameter_values.copy()
        self.last_parameter_rate = parameter_rate.copy()
        self.prev_parameter_values = parameter_values.copy()
        self.last_parameter_saturation_flags = saturation_flags.copy()
        self.last_parameter_force_relief_scale = relief_scale.copy()
        self.last_base_action = base.copy()
        self.last_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.prev_residual_action = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_residual_rate = np.zeros((self.agent_num, self.chassis_action_dim), dtype=np.float64)
        self.last_final_action_source = final.copy()
        self.last_residual_saturation_flags = np.zeros(self.agent_num, dtype=bool)
        return final

    def _compute_residual_penalty(self) -> dict[str, Any]:
        enabled = bool(self.residual_penalty_cfg.get('enabled', False)) and bool(self.residual_enabled)
        residual = np.asarray(getattr(self, 'last_residual_action', np.zeros((self.agent_num, self.action_dim))), dtype=np.float64)
        residual_rate = np.asarray(getattr(self, 'last_residual_rate', np.zeros_like(residual)), dtype=np.float64)
        saturation = np.asarray(getattr(self, 'last_residual_saturation_flags', np.zeros(self.agent_num, dtype=bool)), dtype=bool)
        zeros = np.zeros(self.agent_num, dtype=np.float64)
        if not enabled:
            return {
                'residual_penalty_enabled': False,
                'residual_penalty_per_agent': zeros,
                'residual_penalty_total': 0.0,
                'residual_penalty_mean': 0.0,
                'residual_delta_v_l2_total': 0.0,
                'residual_delta_w_l2_total': 0.0,
                'residual_norm_penalty_total': 0.0,
                'residual_rate_penalty_total': 0.0,
                'residual_saturation_penalty_total': 0.0,
                'residual_rate_norm_mean': 0.0,
            }

        cfg = self.residual_penalty_cfg
        delta_v_l2 = float(cfg.get('delta_v_l2', 0.0)) * residual[:, 0] ** 2
        delta_w_l2 = float(cfg.get('delta_w_l2', 0.0)) * residual[:, 1] ** 2
        residual_norm_l2 = float(cfg.get('residual_norm_l2', 0.0)) * np.sum(residual ** 2, axis=1)
        residual_rate_l2 = float(cfg.get('residual_rate_l2', 0.0)) * np.sum(residual_rate ** 2, axis=1)
        saturation_penalty = float(cfg.get('saturation_penalty', 0.0)) * saturation.astype(np.float64)
        per_agent = delta_v_l2 + delta_w_l2 + residual_norm_l2 + residual_rate_l2 + saturation_penalty
        if not np.all(np.isfinite(per_agent)):
            raise FloatingPointError(f'residual penalty contains NaN/Inf: {per_agent}')
        return {
            'residual_penalty_enabled': True,
            'residual_penalty_per_agent': per_agent.astype(np.float64),
            'residual_penalty_total': float(np.sum(per_agent)),
            'residual_penalty_mean': float(np.mean(per_agent)),
            'residual_delta_v_l2_total': float(np.sum(delta_v_l2)),
            'residual_delta_w_l2_total': float(np.sum(delta_w_l2)),
            'residual_norm_penalty_total': float(np.sum(residual_norm_l2)),
            'residual_rate_penalty_total': float(np.sum(residual_rate_l2)),
            'residual_saturation_penalty_total': float(np.sum(saturation_penalty)),
            'residual_rate_norm_mean': float(np.mean(np.linalg.norm(residual_rate, axis=1))),
        }

    def _compute_parameter_penalty(self) -> dict[str, Any]:
        if not self.parameter_enabled:
            zeros = np.zeros(self.agent_num, dtype=np.float64)
            return {
                'parameter_penalty_enabled': False,
                'parameter_penalty_per_agent': zeros,
                'parameter_penalty_total': 0.0,
                'parameter_penalty_mean': 0.0,
                'parameter_speed_scale_l2_total': 0.0,
                'parameter_yaw_gain_l2_total': 0.0,
                'parameter_support_gain_l2_total': 0.0,
                'parameter_force_gain_l2_total': 0.0,
                'parameter_rate_penalty_total': 0.0,
                'parameter_saturation_penalty_total': 0.0,
                'parameter_rate_mean': 0.0,
                'parameter_saturation_ratio': 0.0,
                'default_like_parameter_ratio': 1.0,
            }
        return compute_parameter_penalty(
            self.last_parameter_values,
            self.last_parameter_values - self.last_parameter_rate * max(1e-9, self.dt),
            self.last_parameter_saturation_flags,
            self.parameter_penalty_cfg,
            self.parameter_cfg,
            self.dt,
        )

    def _build_channels(self) -> dict[str, Any]:
        comm = self.cfg['communication']
        scheduler = self.cfg['scheduler']
        delay = comm['delay_ms']
        sensor_period = comm['sensor_period_ms']
        drop_prob = comm['drop_prob']
        delay_scale = float(getattr(self, 'scenario', get_scenario('straight_transport')).delay_scale)
        drop_scale = float(getattr(self, 'scenario', get_scenario('straight_transport')).drop_scale)

        def make_channel(kind: str, send_newest: bool = True) -> ScheduledMessageChannel:
            model = DelayDropModel(
                mean_s=0.001 * float(delay['mean']) * delay_scale,
                std_s=0.001 * float(delay['std']) * delay_scale,
                max_s=0.001 * float(delay['max']) * max(1.0, delay_scale),
                drop_prob=min(1.0, float(drop_prob.get(kind, 0.0)) * drop_scale),
                rng=self.rng,
            )
            return ScheduledMessageChannel(
                sensor_period_s=0.001 * float(sensor_period.get(kind, sensor_period.get('pose', 20))),
                scheduler_tick_s=1.0 / float(scheduler['tick_hz']),
                t_min_s=0.001 * float(scheduler['t_min_ms']),
                t_max_s=0.001 * float(scheduler['t_max_ms']),
                age_threshold_s=0.001 * float(scheduler['age_th_ms']),
                delay_model=model,
                send_newest=send_newest,
            )

        return {
            'pose': [make_channel('pose') for _ in range(self.agent_num)],
            'cmd': [make_channel('cmd') for _ in range(self.agent_num)],
            'wing': make_channel('wing'),
            'terminal': [make_channel('terminal') for _ in range(self.agent_num)],
        }

    def _reset_channels(self) -> None:
        for i in range(self.agent_num):
            self.channels['pose'][i].reset(self.robot_state[i, :3], 0.0, valid=True)
            self.channels['cmd'][i].reset(np.zeros(2, dtype=np.float64), 0.0, valid=True)
            self.channels['terminal'][i].reset(np.zeros(3, dtype=np.float64), 0.0, valid=True)
        self.channels['wing'].reset(self.wing_pose, 0.0, valid=True)

    def _update_observation_channels(self) -> None:
        terminal_vec = self._terminal_vector()
        for i in range(self.agent_num):
            self.channels['pose'][i].update(self.time, self.robot_state[i, :3])
            self.channels['terminal'][i].update(self.time, terminal_vec)
        self.channels['wing'].update(self.time, self.wing_pose)

    def _commands_after_scheduler_watchdog(self, actions: np.ndarray, t_next: float) -> np.ndarray:
        clipped_source = np.clip(actions, self.chassis_action_low, self.chassis_action_high)
        applied = np.zeros_like(clipped_source)
        previous_action = self.prev_action.copy()
        self.last_clamp_flags = np.any(np.abs(clipped_source - actions) > 1e-9, axis=1)
        rate_limited = np.zeros(self.agent_num, dtype=bool)
        age_safe = 0.001 * float(self.cfg['watchdog']['age_safe_ms'])
        age_stop = 0.001 * float(self.cfg['watchdog']['age_stop_ms'])
        modes = []
        for i in range(self.agent_num):
            ch = self.channels['cmd'][i]
            ch.submit(self.time, clipped_source[i])
            ch.update(t_next)
            cmd_aoi = ch.cache.aoi(t_next)
            mode, scale = watchdog_mode(cmd_aoi, age_safe, age_stop)
            modes.append(mode)
            desired = np.zeros(2, dtype=np.float64) if not ch.cache.valid else np.asarray(ch.cache.latest_value, dtype=np.float64)
            desired = np.clip(desired * scale, self.chassis_action_low, self.chassis_action_high)
            raw_dv = desired[0] - self.prev_action[i, 0]
            raw_dw = desired[1] - self.prev_action[i, 1]
            dv = np.clip(raw_dv, -self.dv_max * self.dt, self.dv_max * self.dt)
            dw = np.clip(raw_dw, -self.dw_max * self.dt, self.dw_max * self.dt)
            rate_limited[i] = bool(abs(dv - raw_dv) > 1e-12 or abs(dw - raw_dw) > 1e-12)
            applied[i, 0] = self.prev_action[i, 0] + dv
            applied[i, 1] = self.prev_action[i, 1] + dw
        self.watchdog_modes = modes
        self.last_rate_limit_flags = rate_limited
        self.last_action_delta = applied - previous_action
        self.prev_action = applied.copy()
        return applied

    def _apply_actuator_model(self, commanded: np.ndarray) -> np.ndarray:
        actual, flags = apply_deadband(commanded, self.actuator_cfg)
        self.last_deadband_flags = flags
        return actual

    def _integrate_robots(self, applied: np.ndarray) -> None:
        for i in range(self.agent_num):
            v = float(applied[i, 0])
            w = float(applied[i, 1])
            theta = float(self.robot_state[i, 2])
            self.robot_state[i, 0] += v * math.cos(theta) * self.dt
            self.robot_state[i, 1] += v * math.sin(theta) * self.dt
            self.robot_state[i, 2] = wrap_angle(theta + w * self.dt)
            self.robot_state[i, 3] = v
            self.robot_state[i, 4] = w

    def _step_slide_models(self) -> None:
        for slide_model in self.slide_models:
            slide_model.step(self.dt)

    def _apply_scenario_slide_stress(self) -> None:
        offsets = self._scenario_vector('slide_z_offsets_mm', (self.agent_num,))
        if not np.any(np.abs(offsets) > 1e-12):
            return
        for slide_model, offset in zip(self.slide_models, offsets):
            slide_model.state.z_mm += float(offset)
            slide_model.clamp_position()
            if slide_model.state.mode == 'LIMIT_STOP':
                continue
            slide_model.apply_locked_mode(reset_age=True)

    def _scenario_vector(self, attr: str, shape: tuple[int, ...]) -> np.ndarray:
        raw = getattr(self.scenario, attr, np.zeros(shape, dtype=np.float64))
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != shape:
            raise ValueError(f'scenario {self.scenario.name} {attr} shape {arr.shape} != {shape}')
        return arr.astype(np.float64)

    def _phase_from_progress(self) -> str:
        ratio = self.path_progress / max(1e-9, self.scenario.total_length)
        if self.done_reason == 'abort':
            return 'abort'
        if ratio < 0.12:
            return 'approach'
        if self.scenario.terminal and ratio > 0.75:
            return 'slide_align'
        if ratio < 0.25:
            return 'level_recenter'
        return 'transport'

    def _terminal_vector(self) -> np.ndarray:
        final_pose = self.scenario.pose_at(self.scenario.total_length)
        delta = final_pose[:2] - self.wing_pose[:2]
        yaw = wrap_angle(final_pose[2] - self.wing_pose[2])
        return np.array([delta[0], delta[1], yaw], dtype=np.float64)

    def _terminal_entry_active(self) -> bool:
        if not bool(getattr(self.scenario, 'terminal', False)):
            return False
        ratio = self.path_progress / max(1e-9, self.scenario.total_length)
        entry = self.scenario.terminal_entry_ratio() if hasattr(self.scenario, 'terminal_entry_ratio') else float(self.scenario.terminal_precision_start)
        return bool(ratio >= entry)

    def _compute_force_coupling_components(
        self,
        support_errors: np.ndarray,
        yaw_errors: np.ndarray,
        terminal_residual: float,
    ) -> dict[str, Any]:
        enabled = bool(getattr(self.scenario, 'diagnostic_force_coupling', False))
        zeros = np.zeros(self.agent_num, dtype=np.float64)
        if not enabled:
            return {
                'enabled': False,
                'curvature_component': zeros,
                'terminal_component': zeros,
                'support_lag_component': zeros,
                'yaw_correction_component': zeros,
                'total_bias': zeros,
                'curvature_abs': 0.0,
                'terminal_entry_active': False,
            }
        curvature = abs(float(self.scenario.curvature_at(self.path_progress))) if hasattr(self.scenario, 'curvature_at') else 0.0
        progress_ratio = self.path_progress / max(1e-9, self.scenario.total_length)
        activation_start = float(getattr(self.scenario, 'force_activation_progress', 0.0))
        activation = float(np.clip((progress_ratio - activation_start) / 0.15, 0.0, 1.0))
        role_scale = np.array([0.85, 0.85, 1.15], dtype=np.float64)
        curvature_component = activation * float(getattr(self.scenario, 'curvature_force_gain_n', 0.0)) * curvature * role_scale
        terminal_component = zeros.copy()
        terminal_entry_active = self._terminal_entry_active()
        if terminal_entry_active:
            terminal_component = activation * float(getattr(self.scenario, 'terminal_force_gain_n', 0.0)) * float(terminal_residual) * np.array([0.75, 0.75, 1.20], dtype=np.float64)
        support_lag = np.abs(np.asarray(support_errors, dtype=np.float64) - self.prev_support_errors_for_force) / max(1e-9, self.dt)
        support_lag_component = activation * float(getattr(self.scenario, 'support_lag_force_gain_n', 0.0)) * support_lag
        yaw_correction_component = activation * float(getattr(self.scenario, 'yaw_correction_force_gain_n', 0.0)) * np.abs(np.asarray(yaw_errors, dtype=np.float64)) * np.array([0.60, 0.60, 1.35], dtype=np.float64)
        cap = float(getattr(self.scenario, 'force_component_cap_n', 0.0))
        if cap > 0.0:
            curvature_component = np.clip(curvature_component, 0.0, cap)
            terminal_component = np.clip(terminal_component, 0.0, cap)
            support_lag_component = np.clip(support_lag_component, 0.0, cap)
            yaw_correction_component = np.clip(yaw_correction_component, 0.0, cap)
        total = curvature_component + terminal_component + support_lag_component + yaw_correction_component
        if not np.all(np.isfinite(total)):
            raise FloatingPointError(f'force coupling contains NaN/Inf: {total}')
        return {
            'enabled': True,
            'curvature_component': curvature_component,
            'terminal_component': terminal_component,
            'support_lag_component': support_lag_component,
            'yaw_correction_component': yaw_correction_component,
            'total_bias': total,
            'curvature_abs': curvature,
            'terminal_entry_active': terminal_entry_active,
            'force_activation': activation,
        }

    def _flatten_force_coupling_metrics(self, coupling: dict[str, Any]) -> dict[str, Any]:
        flat: dict[str, Any] = {
            'diagnostic_force_coupling': bool(coupling.get('enabled', False)),
            'path_curvature_abs': float(coupling.get('curvature_abs', 0.0)),
            'terminal_entry_active': bool(coupling.get('terminal_entry_active', False)),
            'force_coupling_activation': float(coupling.get('force_activation', 0.0)),
        }
        component_map = {
            'curvature_force_component_n': 'curvature_component',
            'terminal_force_component_n': 'terminal_component',
            'support_lag_force_component_n': 'support_lag_component',
            'yaw_correction_force_component_n': 'yaw_correction_component',
            'force_coupling_total_bias_n': 'total_bias',
        }
        for out_key, source_key in component_map.items():
            arr = np.asarray(coupling.get(source_key, np.zeros(self.agent_num)), dtype=np.float64)
            flat[out_key] = float(np.sum(arr))
            for idx, name in enumerate(self.robot_names):
                flat[f'{name}_{out_key}'] = float(arr[idx])
        return flat

    def _compute_metrics(self, applied: np.ndarray) -> dict[str, Any]:
        targets, target_yaws = self.current_targets()
        positions = self.robot_state[:, :2]
        support_errors = np.linalg.norm(positions - targets, axis=1)
        yaw_errors = wrap_angle(self.robot_state[:, 2] - target_yaws)
        rel_error = formation_error(positions, self.support_offsets)
        terminal_vec = self._terminal_vector()
        terminal_lateral_residual = float(np.linalg.norm(terminal_vec[:2]))
        terminal_yaw_residual = float(abs(terminal_vec[2]))
        terminal_residual = float(terminal_lateral_residual + 0.25 * terminal_yaw_residual)
        force_coupling = self._compute_force_coupling_components(support_errors, yaw_errors, terminal_residual)
        slide_states = [slide_model.get_state() for slide_model in self.slide_models]
        force_cfg = dict(self.force_cfg)
        base_bias = self._scenario_vector('diagnostic_force_bias_n', (self.agent_num,))
        force_cfg['diagnostic_force_bias_n'] = base_bias + np.asarray(force_coupling['total_bias'], dtype=np.float64)
        force_result = compute_force_proxy(support_errors, self.prev_support_errors_for_force, self.dt, slide_states, force_cfg)
        self.prev_support_errors_for_force = support_errors.copy()
        self.last_force_result = force_result
        self.last_force_metrics_flat = flatten_force_metrics(self.robot_names, force_result)
        self.last_force_metrics_flat.update(self._flatten_force_coupling_metrics(force_coupling))
        self.last_slide_metrics_flat = flatten_slide_metrics(self.robot_names, slide_states)
        aoi = self._aoi_dict()
        self.phase = self._phase_from_progress()
        smoothness = float(np.sum(np.abs(self.last_action_delta)))
        progress_delta = (self.path_progress - self.prev_path_progress) / max(1e-9, self.scenario.total_length)

        path_finished = bool(self.path_progress >= self.scenario.total_length - 1e-9)
        mean_support_ok = float(np.mean(support_errors)) <= float(self.thresholds['support_error_success'])
        max_support_ok = float(np.max(support_errors)) <= float(self.thresholds['support_error_success'])
        support_ok = bool(mean_support_ok and max_support_ok)
        yaw_success_threshold = float(self.thresholds.get('yaw_error_success_rad', self.thresholds['yaw_error_abort_rad']))
        yaw_ok = bool(float(np.max(np.abs(yaw_errors))) <= yaw_success_threshold)
        terminal_required = bool(self.scenario.terminal)
        terminal_entry_active = self._terminal_entry_active()
        terminal_lateral_ok = terminal_lateral_residual <= float(getattr(self.scenario, 'terminal_lateral_tolerance_m', self.thresholds['terminal_residual_success']))
        terminal_yaw_ok = terminal_yaw_residual <= float(getattr(self.scenario, 'terminal_yaw_tolerance_rad', self.thresholds.get('yaw_error_success_rad', self.thresholds['yaw_error_abort_rad'])))
        terminal_ok = bool((not terminal_required) or (terminal_residual <= float(self.thresholds['terminal_residual_success']) and terminal_lateral_ok and terminal_yaw_ok))
        watchdog_ok = bool('stop' not in self.watchdog_modes)
        bounds_ok = bool(not self._out_of_bounds())
        collision_ok = bool(not self._collision_proxy())
        terminal_reward_enabled = bool(self.scenario.terminal or self.reward_weights.get('enable_terminal_reward_all', False))
        force_reward_enabled = bool(self.force_cfg.get('include_in_reward', False))

        success = False
        failure = False
        done_reason = 'running'
        if path_finished and support_ok and yaw_ok and terminal_ok and watchdog_ok and bounds_ok and collision_ok:
            success = True
            done_reason = 'success'
        if not success:
            if float(np.max(support_errors)) > float(self.thresholds['support_error_abort']):
                failure = True
                done_reason = 'support_error_abort'
            elif rel_error > float(self.thresholds['rel_error_abort']):
                failure = True
                done_reason = 'relative_formation_abort'
            elif float(np.max(np.abs(yaw_errors))) > float(self.thresholds['yaw_error_abort_rad']):
                failure = True
                done_reason = 'yaw_error_abort'
            elif not watchdog_ok:
                failure = True
                done_reason = 'watchdog_stop'
            elif not bounds_ok:
                failure = True
                done_reason = 'out_of_workspace'
            elif not collision_ok:
                failure = True
                done_reason = 'collision_proxy'
            elif self.step_count >= self.max_steps:
                failure = True
                if path_finished:
                    if not support_ok:
                        done_reason = 'timeout_after_path_finished_support_not_settled'
                    elif not yaw_ok:
                        done_reason = 'timeout_after_path_finished_yaw_not_settled'
                    elif not terminal_ok:
                        done_reason = 'timeout_terminal_residual_not_settled'
                    else:
                        done_reason = 'timeout_after_path_finished_unknown'
                else:
                    done_reason = 'episode_timeout'
        self.done_reason = done_reason
        if failure:
            self.phase = 'abort'
        metrics = {
            'support_errors': support_errors,
            'yaw_errors': yaw_errors,
            'mean_support_error': float(np.mean(support_errors)),
            'max_support_error': float(np.max(support_errors)),
            'mean_abs_yaw_error': float(np.mean(np.abs(yaw_errors))),
            'role_payload_yaw_error': float(np.mean(np.abs(yaw_errors)) + abs(self.diagnostic_payload_yaw_error_rad)),
            'diagnostic_payload_yaw_error_rad': float(self.diagnostic_payload_yaw_error_rad),
            'force_stress_level': str(getattr(self.scenario, 'force_stress_level', 'none')),
            'diagnostic_only_scenario': bool(getattr(self.scenario, 'diagnostic_only', False)),
            'relative_formation_error': float(rel_error),
            'terminal_residual': float(terminal_residual),
            'terminal_lateral_residual': float(terminal_lateral_residual),
            'terminal_yaw_residual': float(terminal_yaw_residual),
            'terminal_entry_active': bool(terminal_entry_active),
            'terminal_lateral_ok': bool(terminal_lateral_ok),
            'terminal_yaw_ok': bool(terminal_yaw_ok),
            'force_coupling': dict(force_coupling),
            'progress_delta': float(progress_delta),
            'smoothness': smoothness,
            'aoi': aoi,
            'phase': self.phase,
            'path_finished': path_finished,
            'path_finished_step': -1 if self.path_finished_step is None else int(self.path_finished_step),
            'settle_steps_after_path_finished': 0 if self.path_finished_step is None else int(max(0, self.step_count - self.path_finished_step)),
            'success_gate_support_pass': support_ok,
            'success_gate_mean_support_pass': bool(mean_support_ok),
            'success_gate_max_support_pass': bool(max_support_ok),
            'success_gate_yaw_pass': yaw_ok,
            'success_gate_terminal_pass': terminal_ok,
            'success_gate_terminal_required': terminal_required,
            'success_gate_watchdog_pass': watchdog_ok,
            'success_gate_bounds_pass': bounds_ok,
            'success_gate_collision_pass': collision_ok,
            'terminal_reward_enabled': terminal_reward_enabled,
            'force_reward_enabled': force_reward_enabled,
            'force_proxy': force_result.as_dict(),
            'force_metrics_flat': dict(self.last_force_metrics_flat),
            'slide_metrics': [state.as_dict() for state in slide_states],
            'slide_metrics_flat': dict(self.last_slide_metrics_flat),
            'success': success,
            'failure': failure,
            'done': success or failure,
            'done_reason': self.done_reason,
            'smoothness_per_agent': np.sum(np.abs(self.last_action_delta), axis=1),
        }
        residual_penalty = self._compute_residual_penalty()
        parameter_penalty = self._compute_parameter_penalty()
        metrics.update(residual_penalty)
        metrics.update(parameter_penalty)
        metrics.update({
            'parameter_enabled': bool(self.parameter_enabled),
            'parameter_values': self.last_parameter_values.copy(),
            'parameter_saturation_flags': self.last_parameter_saturation_flags.copy(),
            'parameter_force_relief_scale': self.last_parameter_force_relief_scale.copy(),
            'parameter_update_count': int(self.parameter_update_count),
            'parameter_update_period_steps': int(self.parameter_update_period_steps),
            'parameter_hold_active': bool(self.last_parameter_hold_active),
        })
        role_reward_result = compute_role_rewards(metrics, self.role_reward_cfg, self.robot_names)
        role_reward_dict = role_reward_result.as_dict()
        role_reward_flat = flatten_role_reward_metrics(self.robot_names, role_reward_result)
        norm_cfg = dict(self.cfg.get('reward_component_normalization', {}) or {})
        residual_guard_cfg = dict(norm_cfg.get('residual_geometry_guard', {}) or {})
        residual_guard_enabled = bool(residual_guard_cfg.get('enabled', False))
        residual_penalty_scale = 1.0
        if residual_guard_enabled:
            residual_penalty_scale = float(np.clip(float(residual_guard_cfg.get('residual_penalty_scale', 1.0)), 0.0, 1.0))
        total_penalty = np.zeros(self.agent_num, dtype=np.float64)
        if residual_penalty['residual_penalty_enabled']:
            residual_penalty_raw = np.asarray(residual_penalty['residual_penalty_per_agent'], dtype=np.float64)
            residual_penalty_applied = residual_penalty_raw * residual_penalty_scale
            total_penalty += residual_penalty_applied
            residual_total_before = float(residual_penalty['residual_penalty_total'])
            residual_total_after = float(np.sum(residual_penalty_applied))
            residual_mean_after = float(np.mean(residual_penalty_applied))
            role_reward_dict.setdefault('components', {})['residual_penalty_total'] = residual_total_after
            role_reward_dict['components']['residual_penalty_mean'] = residual_mean_after
            role_reward_dict['components']['residual_penalty_total_before_guard'] = residual_total_before
            role_reward_dict['components']['residual_penalty_total_after_guard'] = residual_total_after
            role_reward_dict['components']['residual_penalty_guard_enabled'] = bool(residual_guard_enabled)
            role_reward_dict['components']['residual_penalty_guard_scale'] = residual_penalty_scale
            role_reward_dict['components']['residual_rate_penalty_total'] = float(residual_penalty['residual_rate_penalty_total']) * residual_penalty_scale
            role_reward_dict['components']['residual_saturation_penalty_total'] = float(residual_penalty['residual_saturation_penalty_total']) * residual_penalty_scale
            role_reward_flat['residual_penalty_total'] = residual_total_after
            role_reward_flat['residual_penalty_mean'] = residual_mean_after
            role_reward_flat['residual_penalty_total_before_guard'] = residual_total_before
            role_reward_flat['residual_penalty_total_after_guard'] = residual_total_after
            role_reward_flat['residual_penalty_guard_enabled'] = bool(residual_guard_enabled)
            role_reward_flat['residual_penalty_guard_scale'] = residual_penalty_scale
            role_reward_flat['residual_rate_penalty_total'] = float(residual_penalty['residual_rate_penalty_total']) * residual_penalty_scale
            role_reward_flat['residual_saturation_penalty_total'] = float(residual_penalty['residual_saturation_penalty_total']) * residual_penalty_scale
        if parameter_penalty['parameter_penalty_enabled']:
            total_penalty += np.asarray(parameter_penalty['parameter_penalty_per_agent'], dtype=np.float64)
            role_reward_dict.setdefault('components', {})['parameter_penalty_total'] = float(parameter_penalty['parameter_penalty_total'])
            role_reward_dict['components']['parameter_penalty_mean'] = float(parameter_penalty['parameter_penalty_mean'])
            role_reward_dict['components']['parameter_rate_penalty_total'] = float(parameter_penalty['parameter_rate_penalty_total'])
            role_reward_dict['components']['parameter_saturation_penalty_total'] = float(parameter_penalty['parameter_saturation_penalty_total'])
            role_reward_flat['parameter_penalty_total'] = float(parameter_penalty['parameter_penalty_total'])
            role_reward_flat['parameter_penalty_mean'] = float(parameter_penalty['parameter_penalty_mean'])
            role_reward_flat['parameter_rate_penalty_total'] = float(parameter_penalty['parameter_rate_penalty_total'])
            role_reward_flat['parameter_saturation_penalty_total'] = float(parameter_penalty['parameter_saturation_penalty_total'])
        guard_v5_penalty = self._compute_o1_guard_v5_penalty(metrics, norm_cfg)
        if guard_v5_penalty['enabled']:
            total_penalty += np.asarray(guard_v5_penalty['per_agent'], dtype=np.float64)
            role_reward_dict.setdefault('components', {}).update(guard_v5_penalty['components'])
            role_reward_flat.update(guard_v5_penalty['flat'])
        if np.any(total_penalty > 0.0):
            adjusted_total = np.asarray(role_reward_dict['total'], dtype=np.float64) - total_penalty
            role_reward_dict['total'] = adjusted_total.astype(float).tolist()
            for idx, name in enumerate(self.robot_names):
                if residual_penalty['residual_penalty_enabled']:
                    residual_penalty_value = float(residual_penalty['residual_penalty_per_agent'][idx]) * residual_penalty_scale
                    role_reward_dict['components'][f'residual_penalty_{name}'] = residual_penalty_value
                    role_reward_dict['components'][f'residual_penalty_before_guard_{name}'] = float(residual_penalty['residual_penalty_per_agent'][idx])
                    role_reward_flat[f'residual_penalty_{name}'] = residual_penalty_value
                    role_reward_flat[f'residual_penalty_before_guard_{name}'] = float(residual_penalty['residual_penalty_per_agent'][idx])
                if parameter_penalty['parameter_penalty_enabled']:
                    role_reward_dict['components'][f'parameter_penalty_{name}'] = float(parameter_penalty['parameter_penalty_per_agent'][idx])
                    role_reward_flat[f'parameter_penalty_{name}'] = float(parameter_penalty['parameter_penalty_per_agent'][idx])
                role_reward_dict['components'][f'reward_total_{name}'] = float(adjusted_total[idx])
                role_reward_flat[f'reward_total_{name}'] = float(adjusted_total[idx])
        metrics['role_reward'] = role_reward_dict
        metrics['role_reward_flat'] = role_reward_flat
        return metrics

    def _compute_o1_guard_v5_penalty(self, metrics: dict[str, Any], norm_cfg: dict[str, Any]) -> dict[str, Any]:
        guard_cfg = dict(norm_cfg.get('hidden_degradation_guard_v5', {}) or self.cfg.get('hidden_degradation_guard_v5', {}) or {})
        zeros = np.zeros(self.agent_num, dtype=np.float64)
        if not bool(guard_cfg.get('enabled', False)):
            return {'enabled': False, 'per_agent': zeros, 'components': {}, 'flat': {}}

        yaw_errors = np.asarray(metrics.get('yaw_errors', zeros), dtype=np.float64)
        max_abs_yaw = float(np.max(np.abs(yaw_errors))) if yaw_errors.size else 0.0
        mean_abs_yaw = float(metrics.get('mean_abs_yaw_error', 0.0))
        terminal_yaw = abs(float(metrics.get('terminal_yaw_residual', 0.0)))
        support_max = float(metrics.get('max_support_error', 0.0))
        force_global = dict(metrics.get('force_proxy', {}).get('global_metrics', {}) or {})
        force_mean = float(force_global.get('force_mean_n', 0.0))
        force_imbalance = float(force_global.get('force_imbalance_n', 0.0))
        force_overload = float(force_global.get('force_overload_count', 0.0))
        force_rate = float(force_global.get('force_rate_max_nps', 0.0))
        residual_energy = float(metrics.get('residual_norm_penalty_total', 0.0)) + float(metrics.get('residual_rate_penalty_total', 0.0))
        phase = str(metrics.get('phase', 'unknown'))
        terminal_active = bool(metrics.get('terminal_entry_active', False))

        def excess(value: float, threshold: float) -> float:
            return max(0.0, value - threshold)

        yaw_threshold = float(guard_cfg.get('max_yaw_error_threshold', guard_cfg.get('yaw_threshold', 0.008)))
        terminal_threshold = float(guard_cfg.get('terminal_yaw_margin', 0.01))
        support_threshold = float(guard_cfg.get('support_error_margin', 0.005))
        residual_threshold = float(guard_cfg.get('residual_energy_threshold', 0.0025))
        force_rate_threshold = float(guard_cfg.get('force_rate_guard_threshold', 100.0))
        force_proxy_reference = max(1e-9, float(guard_cfg.get('mild_force_proxy_reference_n', 20.0)))
        mild_stress_max = float(guard_cfg.get('mild_stress_proxy_max', 1.20))
        imbalance_threshold = float(guard_cfg.get('mild_force_imbalance_threshold_n', 10.0))
        yaw_weight = float(guard_cfg.get('yaw_penalty_weight', 1.0))
        max_yaw_weight = float(guard_cfg.get('max_yaw_weight', 1.0))
        terminal_weight = float(guard_cfg.get('terminal_penalty_weight', 1.0))
        support_weight = float(guard_cfg.get('support_penalty_weight', 1.0))
        mild_force_weight = float(guard_cfg.get('mild_force_penalty_weight', 1.0))
        overload_weight = float(guard_cfg.get('force_overload_penalty_weight', 1.0))
        force_rate_weight = float(guard_cfg.get('force_rate_penalty_weight', 1.0))
        residual_weight = float(guard_cfg.get('residual_energy_penalty_weight', 1.0))

        phase_scope = set(guard_cfg.get('phase_scope', ['transport', 'level_recenter', 'approach']))
        yaw_active = bool(guard_cfg.get('phase_specific_yaw_guard', True)) and phase in phase_scope
        max_yaw_active = bool(guard_cfg.get('use_max_yaw', True))
        terminal_active_guard = bool(guard_cfg.get('terminal_margin_guard', True)) and terminal_active
        stress_proxy = force_mean / force_proxy_reference
        mild_force_active = bool(guard_cfg.get('mild_force_guard', True)) and stress_proxy <= mild_stress_max
        residual_active = bool(guard_cfg.get('residual_energy_guard', True))

        yaw_penalty = yaw_weight * excess(mean_abs_yaw, yaw_threshold)
        max_yaw_penalty = max_yaw_weight * excess(max_abs_yaw, yaw_threshold) if yaw_active and max_yaw_active else 0.0
        terminal_penalty = terminal_weight * excess(terminal_yaw, terminal_threshold) if terminal_active_guard else 0.0
        support_penalty = support_weight * excess(support_max, support_threshold)
        mild_force_penalty = mild_force_weight * excess(force_imbalance, imbalance_threshold) * max(0.0, mild_stress_max - stress_proxy) if mild_force_active else 0.0
        overload_penalty = overload_weight * max(0.0, force_overload)
        force_rate_penalty = force_rate_weight * excess(force_rate, force_rate_threshold)
        residual_penalty = residual_weight * excess(residual_energy, residual_threshold) if residual_active else 0.0
        total = max(0.0, yaw_penalty + max_yaw_penalty + terminal_penalty + support_penalty + mild_force_penalty + overload_penalty + force_rate_penalty + residual_penalty)
        per_agent = np.full(self.agent_num, total / max(1, self.agent_num), dtype=np.float64)
        components = {
            'guard_v5_enabled': True,
            'guard_v5_total_penalty': float(total),
            'guard_v5_yaw_penalty': float(yaw_penalty),
            'guard_v5_max_yaw_penalty': float(max_yaw_penalty),
            'guard_v5_terminal_penalty': float(terminal_penalty),
            'guard_v5_support_penalty': float(support_penalty),
            'guard_v5_mild_force_penalty': float(mild_force_penalty),
            'guard_v5_force_overload_penalty': float(overload_penalty),
            'guard_v5_force_rate_penalty': float(force_rate_penalty),
            'guard_v5_residual_energy_penalty': float(residual_penalty),
            'guard_v5_max_abs_yaw_error': float(max_abs_yaw),
            'guard_v5_mean_abs_yaw_error': float(mean_abs_yaw),
            'guard_v5_terminal_yaw_residual': float(terminal_yaw),
            'guard_v5_force_stress_proxy': float(stress_proxy),
            'guard_v5_residual_energy': float(residual_energy),
            'guard_v5_phase_specific_yaw_active': bool(yaw_active),
            'guard_v5_mild_force_active': bool(mild_force_active),
            'guard_v5_terminal_active': bool(terminal_active_guard),
        }
        return {'enabled': True, 'per_agent': per_agent, 'components': dict(components), 'flat': dict(components)}

    def _aoi_dict(self) -> dict[str, float]:
        data: dict[str, float] = {}
        for i, name in enumerate(self.robot_names):
            data[f'pose_{name}'] = self.channels['pose'][i].cache.aoi(self.time)
            data[f'cmd_{name}'] = self.channels['cmd'][i].cache.aoi(self.time)
            data[f'terminal_{name}'] = self.channels['terminal'][i].cache.aoi(self.time)
        data['wing'] = self.channels['wing'].cache.aoi(self.time)
        return data

    def _build_obs(self, metrics: dict[str, Any] | None = None) -> np.ndarray:
        targets, target_yaws = self.current_targets()
        terminal_vec = self._terminal_vector()
        terminal_residual = float(np.linalg.norm(terminal_vec[:2]) + 0.25 * abs(terminal_vec[2]))
        aoi = self._aoi_dict()
        phase = self.phase if metrics is None else str(metrics['phase'])
        phase_onehot = np.zeros(len(PHASES), dtype=np.float64)
        phase_onehot[PHASES.index(phase if phase in PHASES else 'abort')] = 1.0
        obs = []
        age_stop = 0.001 * float(self.cfg['watchdog']['age_stop_ms'])
        age_safe = 0.001 * float(self.cfg['watchdog']['age_safe_ms'])
        for i, name in enumerate(self.robot_names):
            pose = self.robot_state[i, :3]
            vec = []
            vec.extend([pose[0] / 3.0, pose[1] / 3.0, math.cos(pose[2]), math.sin(pose[2])])
            vec.extend([self.robot_state[i, 3] / max(1e-9, self.v_max), self.robot_state[i, 4] / max(1e-9, self.w_max)])
            err_body = body_frame_error(pose, targets[i])
            vec.extend(np.clip(err_body, -1.0, 1.0).tolist())
            vec.append(float(wrap_angle(pose[2] - target_yaws[i]) / math.pi))
            for j in range(self.agent_num):
                if j == i:
                    continue
                rel_body = rot2(-pose[2]) @ (self.robot_state[j, :2] - pose[:2])
                vec.extend((rel_body / 3.0).tolist())
            wing_rel = rot2(-pose[2]) @ (self.wing_pose[:2] - pose[:2])
            vec.extend((wing_rel / 3.0).tolist())
            vec.append(float(wrap_angle(self.wing_pose[2] - pose[2]) / math.pi))
            vec.extend(phase_onehot.tolist())
            pose_aoi = aoi[f'pose_{name}']
            wing_aoi = aoi['wing']
            cmd_aoi = aoi[f'cmd_{name}']
            terminal_aoi = aoi[f'terminal_{name}']
            vec.extend([min(pose_aoi, 2.0) / age_stop, min(wing_aoi, 2.0) / age_stop, min(cmd_aoi, 2.0) / age_stop, min(terminal_aoi, 2.0) / age_stop])
            vec.extend([float(pose_aoi > age_safe), float(wing_aoi > age_safe), float(cmd_aoi > age_safe), float(terminal_aoi > age_safe)])
            mode = self.watchdog_modes[i]
            vec.extend([float(mode == 'normal'), float(mode == 'decay'), float(mode == 'stop')])
            vec.append(terminal_residual)
            vec.extend([self.prev_action[i, 0] / max(1e-9, self.v_max), self.prev_action[i, 1] / max(1e-9, self.w_max)])
            role = np.zeros(self.agent_num, dtype=np.float64)
            role[i] = 1.0
            vec.extend(role.tolist())
            obs.append(finite_array(vec, f'obs_{name}'))
        return np.stack(obs).astype(np.float32)

    def _assert_obs(self, obs: np.ndarray) -> None:
        assert obs.shape == (self.agent_num, self.obs_dim), obs.shape
        if not np.all(np.isfinite(obs)):
            raise FloatingPointError('observation contains NaN/Inf')

    def _out_of_bounds(self) -> bool:
        xmin, xmax, ymin, ymax = self.bounds
        x = self.robot_state[:, 0]
        y = self.robot_state[:, 1]
        return bool(np.any((x < xmin) | (x > xmax) | (y < ymin) | (y > ymax)))

    def _collision_proxy(self) -> bool:
        pts = self.robot_state[:, :2]
        for i in range(self.agent_num):
            for j in range(i + 1, self.agent_num):
                if np.linalg.norm(pts[i] - pts[j]) < self.collision_distance:
                    return True
        return False
