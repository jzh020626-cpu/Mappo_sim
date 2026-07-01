"""CSV diagnostics for wing-transport scenario sanity and policy evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from envs.custom_env.wing_terminal_quality import compute_terminal_quality_metrics
from envs.custom_env.wing_lf_dominance_breaking import compute_lf_dominance_metrics


SCENARIOS = [
    'straight_transport',
    'l_turn_transport',
    'terminal_approach',
    'stale_pose_delay',
    'support_offset_noise',
    'force_imbalance_stress_mild',
    'force_imbalance_stress_medium',
    'force_imbalance_stress_high',
]


def disable_domain_randomization(env: Any) -> None:
    """Disable initial pose/yaw randomization while keeping scenario-specific effects."""
    env.cfg.setdefault('domain_randomization', {})['init_pose_noise_xy'] = 0.0
    env.cfg.setdefault('domain_randomization', {})['init_yaw_noise_rad'] = 0.0


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float('nan')


def finite_max(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if np.isfinite(float(v))]
    return float(np.max(vals)) if vals else float('nan')


def aggregate_watchdog_mode(modes: list[str]) -> str:
    if any(mode == 'stop' for mode in modes):
        return 'stop'
    if any(mode == 'decay' for mode in modes):
        return 'decay'
    return 'normal'


def theoretical_steps_for_scenario(scenario: Any, dt: float) -> float:
    if scenario.terminal and scenario.total_length > 1e-9:
        first = scenario.total_length * float(scenario.terminal_precision_start)
        second = scenario.total_length - first
        precision_speed = float(scenario.speed_mps) * float(scenario.terminal_speed_scale)
        return float(first / max(1e-9, scenario.speed_mps) / dt + second / max(1e-9, precision_speed) / dt)
    return float(scenario.total_length / max(1e-9, scenario.speed_mps) / dt)


def collect_step_metrics(env: Any, episode: int, seed: int, done: bool) -> dict[str, Any]:
    """Collect one flat row of per-step diagnostics from the latest env.step()."""
    metrics = env.last_metrics
    if metrics is None:
        raise RuntimeError('collect_step_metrics requires at least one env.step()')
    targets, target_yaws = env.current_targets()
    aoi = metrics['aoi']
    reward_components = env.last_reward_components
    names = env.robot_names
    age_safe = 0.001 * float(env.cfg['watchdog']['age_safe_ms'])
    terminal_aois = [aoi[f'terminal_{name}'] for name in names]
    cmd_aois = [aoi[f'cmd_{name}'] for name in names]
    stale_values = [float(v) for v in aoi.values() if np.isfinite(float(v))]
    watchdog_mode = aggregate_watchdog_mode(list(env.watchdog_modes))
    noise_norms = np.linalg.norm(env.support_offset_noise, axis=1)
    flags = getattr(env, 'last_deadband_flags', {})
    false_flags = np.zeros(env.agent_num, dtype=bool)
    v_dead = np.asarray(flags.get('v_deadband_active', false_flags), dtype=bool)
    w_dead = np.asarray(flags.get('w_deadband_active', false_flags), dtype=bool)
    v_low = np.asarray(flags.get('v_low_speed_region_active', false_flags), dtype=bool)
    w_low = np.asarray(flags.get('w_low_speed_region_active', false_flags), dtype=bool)
    deadband_active = np.logical_or(v_dead, w_dead)
    low_speed_active = np.logical_or(v_low, w_low)
    actual_action = getattr(env, 'last_actual_action', env.last_applied_action)
    parameter_values = np.asarray(
        metrics.get('parameter_values', getattr(env, 'last_parameter_values', np.zeros((env.agent_num, 4)))),
        dtype=np.float64,
    )
    if parameter_values.shape != (env.agent_num, 4):
        parameter_values = np.zeros((env.agent_num, 4), dtype=np.float64)
    slide_flat = dict(metrics.get('slide_metrics_flat', {}))
    force_flat = dict(metrics.get('force_metrics_flat', {}))
    role_flat = dict(metrics.get('role_reward_flat', {}))
    row: dict[str, Any] = {
        'episode': int(episode),
        'step': int(env.step_count),
        't': float(env.time),
        'scenario': env.scenario.name,
        'stress_level': str(metrics.get('force_stress_level', getattr(env.scenario, 'force_stress_level', 'none'))),
        'diagnostic_only_scenario': bool(metrics.get('diagnostic_only_scenario', getattr(env.scenario, 'diagnostic_only', False))),
        'phase': env.phase,
        'done': bool(done),
        'done_reason': env.done_reason,
        'path_progress': float(env.path_progress / max(1e-9, env.scenario.total_length)),
        'path_s': float(env.path_progress),
        'path_s_total': float(env.scenario.total_length),
        'reference_speed': float(env.scenario.speed_mps),
        'theoretical_steps': theoretical_steps_for_scenario(env.scenario, env.dt),
        'max_steps': int(env.max_steps),
        'settle_window_steps': int(getattr(env.scenario, 'settle_steps_after_path_finished', 0)),
        'slide_mode': str(env.slide_cfg.get('mode', 'unknown')),
        'wing_ref_x': float(env.wing_pose[0]),
        'wing_ref_y': float(env.wing_pose[1]),
        'wing_ref_theta': float(env.wing_pose[2]),
        'wing_x': float(env.wing_pose[0]),
        'wing_y': float(env.wing_pose[1]),
        'wing_theta': float(env.wing_pose[2]),
        'terminal_residual': float(metrics['terminal_residual']),
        'terminal_lateral_residual': float(metrics.get('terminal_lateral_residual', metrics['terminal_residual'])),
        'terminal_yaw_residual': float(metrics.get('terminal_yaw_residual', 0.0)),
        'terminal_entry_active': bool(metrics.get('terminal_entry_active', False)),
        'terminal_entered': bool(metrics.get('terminal_entry_active', False)),
        'terminal_lateral_error_t': float(metrics.get('terminal_lateral_residual', metrics['terminal_residual'])) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_yaw_error_t': float(metrics.get('terminal_yaw_residual', 0.0)) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_residual_norm_t': float(metrics['terminal_residual']) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_support_error_t': float(metrics['mean_support_error']) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_force_imbalance_t': float(force_flat.get('force_imbalance_n', 0.0)) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_force_rate_t': float(force_flat.get('force_rate_max_nps', 0.0)) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_speed_t': float(np.mean(np.abs(actual_action[:, 0]))) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_cmd_v_t': float(np.mean(np.abs(env.last_applied_action[:, 0]))) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_cmd_w_t': float(np.mean(np.abs(env.last_applied_action[:, 1]))) if bool(metrics.get('terminal_entry_active', False)) else 0.0,
        'terminal_quality_lateral_threshold': float(getattr(env.scenario, 'terminal_quality_lateral_threshold_m', 0.045)),
        'terminal_quality_yaw_threshold': float(getattr(env.scenario, 'terminal_quality_yaw_threshold_rad', 0.09)),
        'terminal_quality_speed_threshold': float(getattr(env.scenario, 'terminal_quality_speed_threshold_mps', 0.08)),
        'terminal_dwell_required_steps': int(getattr(env.scenario, 'terminal_dwell_steps', 0)),
        'terminal_lateral_ok': bool(metrics.get('terminal_lateral_ok', True)),
        'terminal_yaw_ok': bool(metrics.get('terminal_yaw_ok', True)),
        'mean_support_error': float(metrics['mean_support_error']),
        'max_support_error': float(metrics['max_support_error']),
        'mean_yaw_error': float(metrics['mean_abs_yaw_error']),
        'rel_formation_error': float(metrics['relative_formation_error']),
        'action_norm': float(np.linalg.norm(env.last_applied_action)),
        'delta_action_norm': float(np.linalg.norm(env.last_action_delta)),
        'control_mode': str(getattr(env, 'control_mode', 'direct')),
        'residual_enabled': bool(getattr(env, 'residual_enabled', False)),
        'parameter_enabled': bool(getattr(env, 'parameter_enabled', False)),
        'mean_speed_scale': float(np.mean(parameter_values[:, 0])),
        'mean_yaw_gain_scale': float(np.mean(parameter_values[:, 1])),
        'mean_support_gain_scale': float(np.mean(parameter_values[:, 2])),
        'mean_force_balance_gain': float(np.mean(parameter_values[:, 3])),
        'parameter_saturation_ratio': float(metrics.get('parameter_saturation_ratio', 0.0)),
        'parameter_rate_mean': float(metrics.get('parameter_rate_mean', 0.0)),
        'parameter_penalty_total': float(metrics.get('parameter_penalty_total', 0.0)),
        'parameter_penalty_mean': float(metrics.get('parameter_penalty_mean', 0.0)),
        'parameter_rate_penalty_total': float(metrics.get('parameter_rate_penalty_total', 0.0)),
        'parameter_saturation_penalty_total': float(metrics.get('parameter_saturation_penalty_total', 0.0)),
        'parameter_force_relief_scale_mean': float(np.mean(metrics.get('parameter_force_relief_scale', np.ones(env.agent_num)))),
        'default_like_parameter_ratio': float(metrics.get('default_like_parameter_ratio', 1.0)),
        'parameter_update_count': int(metrics.get('parameter_update_count', 0)),
        'parameter_update_period_steps': int(metrics.get('parameter_update_period_steps', 1)),
        'parameter_hold_active': bool(metrics.get('parameter_hold_active', False)),
        'mean_residual_norm': float(np.mean(np.linalg.norm(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action)), axis=1))),
        'max_residual_norm': float(np.max(np.linalg.norm(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action)), axis=1))),
        'residual_saturation_ratio': float(np.mean(getattr(env, 'last_residual_saturation_flags', np.zeros(env.agent_num, dtype=bool)))),
        'mean_residual_rate': float(np.mean(np.linalg.norm(getattr(env, 'last_residual_rate', np.zeros_like(env.last_applied_action)), axis=1))),
        'residual_penalty_total': float(metrics.get('residual_penalty_total', 0.0)),
        'residual_penalty_mean': float(metrics.get('residual_penalty_mean', 0.0)),
        'residual_delta_v_l2_total': float(metrics.get('residual_delta_v_l2_total', 0.0)),
        'residual_delta_w_l2_total': float(metrics.get('residual_delta_w_l2_total', 0.0)),
        'residual_norm_penalty_total': float(metrics.get('residual_norm_penalty_total', 0.0)),
        'residual_rate_penalty_total': float(metrics.get('residual_rate_penalty_total', 0.0)),
        'residual_saturation_penalty_total': float(metrics.get('residual_saturation_penalty_total', 0.0)),
        'mean_delta_v': float(np.mean(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[:, 0])),
        'mean_delta_w': float(np.mean(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[:, 1])),
        'mean_abs_delta_v': float(np.mean(np.abs(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[:, 0]))),
        'mean_abs_delta_w': float(np.mean(np.abs(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[:, 1]))),
        'mean_base_cmd_v': float(np.mean(np.abs(getattr(env, 'last_base_action', np.zeros_like(env.last_applied_action))[:, 0]))),
        'mean_base_cmd_w': float(np.mean(np.abs(getattr(env, 'last_base_action', np.zeros_like(env.last_applied_action))[:, 1]))),
        'mean_final_cmd_v': float(np.mean(np.abs(getattr(env, 'last_final_action_source', env.last_applied_action)[:, 0]))),
        'mean_final_cmd_w': float(np.mean(np.abs(getattr(env, 'last_final_action_source', env.last_applied_action)[:, 1]))),
        'clamp_flag': bool(np.any(env.last_clamp_flags)),
        'rate_limit_flag': bool(np.any(env.last_rate_limit_flags)),
        'deadband_active_ratio': float(np.mean(deadband_active)),
        'low_speed_region_ratio': float(np.mean(low_speed_active)),
        'mean_cmd_v': float(np.mean(np.abs(env.last_applied_action[:, 0]))),
        'mean_actual_v': float(np.mean(np.abs(actual_action[:, 0]))),
        'wing_aoi': float(aoi['wing']),
        'terminal_aoi_mean': finite_mean(terminal_aois),
        'cmd_aoi_mean': finite_mean(cmd_aois),
        'stale_flag': bool(any(value > age_safe for value in stale_values)),
        'watchdog_mode': watchdog_mode,
        'watchdog_decay': bool(watchdog_mode == 'decay'),
        'watchdog_stop': bool(watchdog_mode == 'stop'),
        'reward_total': float(reward_components.get('total', env.last_reward_total)),
        'r_progress': float(reward_components.get('progress', 0.0)),
        'r_support': float(reward_components.get('support', 0.0)),
        'r_rel': float(reward_components.get('relative', 0.0)),
        'r_yaw': float(reward_components.get('yaw', 0.0)),
        'r_smooth': float(reward_components.get('smooth', 0.0)),
        'r_terminal': float(reward_components.get('terminal', 0.0)),
        'r_stale': float(reward_components.get('stale', 0.0)),
        'r_success_or_failure': float(reward_components.get('success_or_failure', 0.0)),
        'terminal_reward_enabled': float(reward_components.get('terminal_reward_enabled', 0.0)),
        'terminal_weight_effective': float(reward_components.get('terminal_weight_effective', 0.0)),
        'path_finished': bool(metrics.get('path_finished', False)),
        'path_finished_step': int(metrics.get('path_finished_step', -1)),
        'settle_steps_after_path_finished': int(metrics.get('settle_steps_after_path_finished', 0)),
        'success_gate_support_pass': bool(metrics.get('success_gate_support_pass', False)),
        'success_gate_yaw_pass': bool(metrics.get('success_gate_yaw_pass', False)),
        'success_gate_terminal_pass': bool(metrics.get('success_gate_terminal_pass', False)),
        'success_gate_watchdog_pass': bool(metrics.get('success_gate_watchdog_pass', False)),
        'success_gate_collision_pass': bool(metrics.get('success_gate_collision_pass', False)),
        'active_support_offsets_json': json.dumps(env.support_offsets.tolist(), separators=(',', ':')),
        'diagnostic_support_offset_bias_json': json.dumps(getattr(env, 'diagnostic_support_offset_bias', np.zeros_like(env.support_offsets)).tolist(), separators=(',', ':')),
        'support_offset_noise_norm_mean': float(np.mean(noise_norms)),
        'support_offset_noise_norm_max': float(np.max(noise_norms)),
        'force_imbalance_n': float(force_flat.get('force_imbalance_n', 0.0)),
        'force_max_n': float(force_flat.get('force_max_n', 0.0)),
        'force_min_n': float(force_flat.get('force_min_n', 0.0)),
        'force_mean_n': float(force_flat.get('force_mean_n', 0.0)),
        'force_overload_any': bool(force_flat.get('force_overload_any', False)),
        'force_overload_count': int(force_flat.get('force_overload_count', 0)),
        'force_rate_max_nps': float(force_flat.get('force_rate_max_nps', 0.0)),
        'diagnostic_force_coupling': bool(force_flat.get('diagnostic_force_coupling', False)),
        'path_curvature_abs': float(force_flat.get('path_curvature_abs', 0.0)),
        'curvature_force_component_n': float(force_flat.get('curvature_force_component_n', 0.0)),
        'terminal_force_component_n': float(force_flat.get('terminal_force_component_n', 0.0)),
        'support_lag_force_component_n': float(force_flat.get('support_lag_force_component_n', 0.0)),
        'yaw_correction_force_component_n': float(force_flat.get('yaw_correction_force_component_n', 0.0)),
        'force_coupling_total_bias_n': float(force_flat.get('force_coupling_total_bias_n', 0.0)),
        'reward_team': float(role_flat.get('reward_team', 0.0)),
        'role_penalty_support_global': float(role_flat.get('role_penalty_support_global', 0.0)),
        'role_penalty_yaw_global': float(role_flat.get('role_penalty_yaw_global', 0.0)),
        'role_penalty_geometry': float(role_flat.get('role_penalty_geometry', 0.0)),
        'role_penalty_force_imbalance': float(role_flat.get('role_penalty_force_imbalance', 0.0)),
        'role_penalty_force_overload': float(role_flat.get('role_penalty_force_overload', 0.0)),
        'front_pair_support_balance': float(role_flat.get('front_pair_support_balance', 0.0)),
        'front_pair_force_balance': float(role_flat.get('front_pair_force_balance', 0.0)),
        'rear_yaw_force_coupling': float(role_flat.get('rear_yaw_force_coupling', 0.0)),
    }
    for idx, name in enumerate(names):
        state = env.robot_state[idx]
        row.update(
            {
                f'{name}_x': float(state[0]),
                f'{name}_y': float(state[1]),
                f'{name}_theta': float(state[2]),
                f'{name}_v': float(state[3]),
                f'{name}_w': float(state[4]),
                f'{name}_target_x': float(targets[idx, 0]),
                f'{name}_target_y': float(targets[idx, 1]),
                f'{name}_target_theta': float(target_yaws[idx]),
                f'{name}_support_error': float(metrics['support_errors'][idx]),
                f'{name}_yaw_error': float(metrics['yaw_errors'][idx]),
                f'{name}_v_cmd': float(env.last_applied_action[idx, 0]),
                f'{name}_w_cmd': float(env.last_applied_action[idx, 1]),
                f'{name}_base_v_cmd': float(getattr(env, 'last_base_action', np.zeros_like(env.last_applied_action))[idx, 0]),
                f'{name}_base_w_cmd': float(getattr(env, 'last_base_action', np.zeros_like(env.last_applied_action))[idx, 1]),
                f'{name}_delta_v_cmd': float(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[idx, 0]),
                f'{name}_delta_w_cmd': float(getattr(env, 'last_residual_action', np.zeros_like(env.last_applied_action))[idx, 1]),
                f'{name}_speed_scale': float(parameter_values[idx, 0]),
                f'{name}_yaw_gain_scale': float(parameter_values[idx, 1]),
                f'{name}_support_gain_scale': float(parameter_values[idx, 2]),
                f'{name}_force_balance_gain': float(parameter_values[idx, 3]),
                f'{name}_parameter_saturation_flag': bool(getattr(env, 'last_parameter_saturation_flags', np.zeros(env.agent_num, dtype=bool))[idx]) if hasattr(env, 'last_parameter_saturation_flags') else False,
                f'{name}_parameter_force_relief_scale': float(metrics.get('parameter_force_relief_scale', np.ones(env.agent_num))[idx]),
                f'{name}_final_v_cmd_source': float(getattr(env, 'last_final_action_source', env.last_applied_action)[idx, 0]),
                f'{name}_final_w_cmd_source': float(getattr(env, 'last_final_action_source', env.last_applied_action)[idx, 1]),
                f'{name}_v_actual': float(actual_action[idx, 0]),
                f'{name}_w_actual': float(actual_action[idx, 1]),
                f'{name}_v_deadband_active': bool(v_dead[idx]),
                f'{name}_w_deadband_active': bool(w_dead[idx]),
                f'{name}_low_speed_region_active': bool(low_speed_active[idx]),
                f'{name}_pose_aoi': float(aoi[f'pose_{name}']),
                f'{name}_support_noise_x': float(env.support_offset_noise[idx, 0]),
                f'{name}_support_noise_y': float(env.support_offset_noise[idx, 1]),
                f'{name}_slide_x_mm': float(slide_flat.get(f'{name}_slide_x_mm', 0.0)),
                f'{name}_slide_y_mm': float(slide_flat.get(f'{name}_slide_y_mm', 0.0)),
                f'{name}_slide_z_mm': float(slide_flat.get(f'{name}_slide_z_mm', 0.0)),
                f'{name}_slide_vx_mmps': float(slide_flat.get(f'{name}_slide_vx_mmps', 0.0)),
                f'{name}_slide_vy_mmps': float(slide_flat.get(f'{name}_slide_vy_mmps', 0.0)),
                f'{name}_slide_vz_mmps': float(slide_flat.get(f'{name}_slide_vz_mmps', 0.0)),
                f'{name}_slide_mode': str(slide_flat.get(f'{name}_slide_mode', 'unknown')),
                f'{name}_slide_limit_flag': bool(slide_flat.get(f'{name}_slide_limit_flag', False)),
                f'{name}_slide_watchdog_flag': bool(slide_flat.get(f'{name}_slide_watchdog_flag', False)),
                f'{name}_force_proxy_n': float(force_flat.get(f'{name}_force_proxy_n', 0.0)),
                f'{name}_diagnostic_force_bias_n': float(force_flat.get(f'{name}_diagnostic_force_bias_n', 0.0)),
                f'{name}_force_rate_nps': float(force_flat.get(f'{name}_force_rate_nps', 0.0)),
                f'{name}_force_overload_flag': bool(force_flat.get(f'{name}_force_overload_flag', False)),
                f'{name}_curvature_force_component_n': float(force_flat.get(f'{name}_curvature_force_component_n', 0.0)),
                f'{name}_terminal_force_component_n': float(force_flat.get(f'{name}_terminal_force_component_n', 0.0)),
                f'{name}_support_lag_force_component_n': float(force_flat.get(f'{name}_support_lag_force_component_n', 0.0)),
                f'{name}_yaw_correction_force_component_n': float(force_flat.get(f'{name}_yaw_correction_force_component_n', 0.0)),
                f'{name}_force_coupling_total_bias_n': float(force_flat.get(f'{name}_force_coupling_total_bias_n', 0.0)),
                f'reward_local_{name}': float(role_flat.get(f'reward_local_{name}', 0.0)),
                f'reward_role_{name}': float(role_flat.get(f'reward_role_{name}', 0.0)),
                f'reward_total_{name}': float(role_flat.get(f'reward_total_{name}', 0.0)),
            }
        )
    return row


def summarize_episode(rows: list[dict[str, Any]], episode: int, scenario: str, seed: int) -> dict[str, Any]:
    """Summarize one episode from flat step metric rows."""
    if not rows:
        raise ValueError('cannot summarize an empty episode')
    final = rows[-1]
    yaw_cols = [key for key in final if key.endswith('_yaw_error')]
    support_cols = [key for key in final if key.endswith('_support_error')]
    robot_names = sorted({key.split('_slide_')[0] for key in final if '_slide_' in key and key.endswith('_slide_mode')})
    if not robot_names:
        robot_names = ['tracer1', 'tracer2', 'tracer3']
    slide_locked_ok = all(
        str(row.get(f'{name}_slide_mode', 'LOCKED')) == 'LOCKED'
        and abs(float(row.get(f'{name}_slide_vx_mmps', 0.0))) <= 1e-12
        and abs(float(row.get(f'{name}_slide_vy_mmps', 0.0))) <= 1e-12
        and abs(float(row.get(f'{name}_slide_vz_mmps', 0.0))) <= 1e-12
        for row in rows
        for name in robot_names
    )
    force_values = [float(row.get(f'{name}_force_proxy_n', float('nan'))) for row in rows for name in robot_names]
    force_proxy_valid = bool(force_values and all(np.isfinite(value) for value in force_values))
    role_scale_values = [abs(finite_mean(row.get('reward_team', 0.0) for row in rows))]
    role_scale_values.extend(abs(finite_mean(row.get(f'reward_local_{name}', 0.0) for row in rows)) for name in robot_names)
    role_scale_values.extend(abs(finite_mean(row.get(f'reward_role_{name}', 0.0) for row in rows)) for name in robot_names)
    positive_role_scales = [value for value in role_scale_values if value > 1e-12]
    reward_component_scale_ratio = (max(positive_role_scales) / min(positive_role_scales)) if positive_role_scales else 0.0
    penalty_sums = {'reward_team': 0.0}
    penalty_sums['reward_team'] = sum(min(0.0, float(row.get('reward_team', 0.0))) for row in rows)
    for name in robot_names:
        penalty_sums[f'reward_local_{name}'] = sum(min(0.0, float(row.get(f'reward_local_{name}', 0.0))) for row in rows)
        penalty_sums[f'reward_role_{name}'] = sum(min(0.0, float(row.get(f'reward_role_{name}', 0.0))) for row in rows)
    dominant_reward_penalty_component = min(penalty_sums, key=penalty_sums.get)
    time_values = [float(row.get('t', idx)) for idx, row in enumerate(rows)]
    if len(time_values) >= 2:
        diffs = np.diff(time_values)
        dt = float(np.median(diffs[np.isfinite(diffs)])) if np.any(np.isfinite(diffs)) else 0.05
    else:
        dt = 0.05
    terminal_quality = compute_terminal_quality_metrics(
        rows,
        dt=max(0.0, dt),
        quality_lateral_threshold=float(final.get('terminal_quality_lateral_threshold', 0.045)),
        quality_yaw_threshold=float(final.get('terminal_quality_yaw_threshold', 0.09)),
        quality_speed_threshold=float(final.get('terminal_quality_speed_threshold', 0.08)),
        dwell_required_steps=int(final.get('terminal_dwell_required_steps', 0)),
    )
    lf_dominance = compute_lf_dominance_metrics(rows, dt=max(0.0, dt))
    return {
        'episode': int(episode),
        'scenario': scenario,
        'stress_level': str(final.get('stress_level', 'none')),
        'diagnostic_only_scenario': bool(final.get('diagnostic_only_scenario', False)),
        'seed': int(seed),
        **terminal_quality,
        **lf_dominance,
        'success': final['done_reason'] == 'success',
        'done_reason': final['done_reason'],
        'steps': len(rows),
        'final_path_progress': float(final['path_progress']),
        'path_s_total': float(final['path_s_total']),
        'reference_speed': float(final['reference_speed']),
        'theoretical_steps': float(final['theoretical_steps']),
        'max_steps': int(final['max_steps']),
        'settle_window_steps': int(final['settle_window_steps']),
        'slide_mode': str(final['slide_mode']),
        'mean_support_error': finite_mean(row['mean_support_error'] for row in rows),
        'max_support_error': finite_max(row['max_support_error'] for row in rows),
        'final_support_error': finite_mean(final[key] for key in support_cols),
        'final_mean_support_error': float(final['mean_support_error']),
        'final_max_support_error': float(final['max_support_error']),
        'mean_yaw_error': finite_mean(row['mean_yaw_error'] for row in rows),
        'max_yaw_error': finite_max(abs(row[key]) for row in rows for key in yaw_cols),
        'final_mean_yaw_error': float(final['mean_yaw_error']),
        'final_max_yaw_error': finite_max(abs(final[key]) for key in yaw_cols),
        'rel_formation_error_mean': finite_mean(row['rel_formation_error'] for row in rows),
        'rel_formation_error_max': finite_max(row['rel_formation_error'] for row in rows),
        'terminal_residual_final': float(final['terminal_residual']),
        'final_terminal_residual': float(final['terminal_residual']),
        'terminal_lateral_residual_final': float(final.get('terminal_lateral_residual', final['terminal_residual'])),
        'terminal_yaw_residual_final': float(final.get('terminal_yaw_residual', 0.0)),
        'terminal_entry_rate': float(np.mean([bool(row.get('terminal_entry_active', False)) for row in rows])),
        'terminal_success_rate': float(np.mean([bool(row.get('success_gate_terminal_pass', True)) for row in rows if bool(row.get('terminal_entry_active', False))])) if any(bool(row.get('terminal_entry_active', False)) for row in rows) else float(bool(final.get('success_gate_terminal_pass', True))),
        'terminal_dwell_success_rate': float(bool(final.get('success_gate_terminal_pass', True)) and bool(final.get('path_finished', False))),
        'path_finished': bool(final['path_finished']),
        'path_finished_step': int(final['path_finished_step']),
        'settle_steps_after_path_finished': int(final['settle_steps_after_path_finished']),
        'success_gate_support_pass': bool(final['success_gate_support_pass']),
        'success_gate_yaw_pass': bool(final['success_gate_yaw_pass']),
        'success_gate_terminal_pass': bool(final['success_gate_terminal_pass']),
        'success_gate_watchdog_pass': bool(final['success_gate_watchdog_pass']),
        'success_gate_collision_pass': bool(final['success_gate_collision_pass']),
        'active_support_offsets_json': str(final['active_support_offsets_json']),
        'diagnostic_support_offset_bias_json': str(final.get('diagnostic_support_offset_bias_json', '[]')),
        'support_offset_noise_norm_mean': float(final['support_offset_noise_norm_mean']),
        'support_offset_noise_norm_max': float(final['support_offset_noise_norm_max']),
        'stale_exposure_ratio': float(np.mean([bool(row['stale_flag']) for row in rows])),
        'watchdog_stop_count': int(np.sum([bool(row['watchdog_stop']) for row in rows])),
        'clamp_ratio': float(np.mean([bool(row['clamp_flag']) for row in rows])),
        'rate_limit_ratio': float(np.mean([bool(row['rate_limit_flag']) for row in rows])),
        'deadband_active_ratio': finite_mean(row['deadband_active_ratio'] for row in rows),
        'low_speed_region_ratio': finite_mean(row['low_speed_region_ratio'] for row in rows),
        'mean_cmd_v': finite_mean(row['mean_cmd_v'] for row in rows),
        'mean_actual_v': finite_mean(row['mean_actual_v'] for row in rows),
        'mean_residual_norm': finite_mean(row.get('mean_residual_norm', 0.0) for row in rows),
        'max_residual_norm': finite_max(row.get('max_residual_norm', 0.0) for row in rows),
        'residual_saturation_ratio': finite_mean(row.get('residual_saturation_ratio', 0.0) for row in rows),
        'mean_residual_rate': finite_mean(row.get('mean_residual_rate', 0.0) for row in rows),
        'residual_penalty_total': float(np.sum([row.get('residual_penalty_total', 0.0) for row in rows])),
        'residual_penalty_mean': finite_mean(row.get('residual_penalty_mean', 0.0) for row in rows),
        'residual_rate_penalty_total': float(np.sum([row.get('residual_rate_penalty_total', 0.0) for row in rows])),
        'residual_saturation_penalty_total': float(np.sum([row.get('residual_saturation_penalty_total', 0.0) for row in rows])),
        'mean_delta_v': finite_mean(row.get('mean_delta_v', 0.0) for row in rows),
        'mean_delta_w': finite_mean(row.get('mean_delta_w', 0.0) for row in rows),
        'mean_abs_delta_v': finite_mean(row.get('mean_abs_delta_v', 0.0) for row in rows),
        'mean_abs_delta_w': finite_mean(row.get('mean_abs_delta_w', 0.0) for row in rows),
        'mean_base_cmd_v': finite_mean(row.get('mean_base_cmd_v', 0.0) for row in rows),
        'mean_base_cmd_w': finite_mean(row.get('mean_base_cmd_w', 0.0) for row in rows),
        'mean_speed_scale': finite_mean(row.get('mean_speed_scale', 1.0) for row in rows),
        'p95_speed_scale': float(np.percentile([float(row.get('mean_speed_scale', 1.0)) for row in rows], 95)),
        'mean_yaw_gain_scale': finite_mean(row.get('mean_yaw_gain_scale', 1.0) for row in rows),
        'p95_yaw_gain_scale': float(np.percentile([float(row.get('mean_yaw_gain_scale', 1.0)) for row in rows], 95)),
        'mean_support_gain_scale': finite_mean(row.get('mean_support_gain_scale', 1.0) for row in rows),
        'p95_support_gain_scale': float(np.percentile([float(row.get('mean_support_gain_scale', 1.0)) for row in rows], 95)),
        'mean_force_balance_gain': finite_mean(row.get('mean_force_balance_gain', 0.0) for row in rows),
        'p95_force_balance_gain': float(np.percentile([float(row.get('mean_force_balance_gain', 0.0)) for row in rows], 95)),
        'parameter_saturation_ratio': finite_mean(row.get('parameter_saturation_ratio', 0.0) for row in rows),
        'parameter_rate_mean': finite_mean(row.get('parameter_rate_mean', 0.0) for row in rows),
        'parameter_penalty_total': float(np.sum([row.get('parameter_penalty_total', 0.0) for row in rows])),
        'parameter_penalty_mean': finite_mean(row.get('parameter_penalty_mean', 0.0) for row in rows),
        'parameter_rate_penalty_total': float(np.sum([row.get('parameter_rate_penalty_total', 0.0) for row in rows])),
        'parameter_saturation_penalty_total': float(np.sum([row.get('parameter_saturation_penalty_total', 0.0) for row in rows])),
        'default_like_parameter_ratio': finite_mean(row.get('default_like_parameter_ratio', 1.0) for row in rows),
        'parameter_update_count': int(max(row.get('parameter_update_count', 0) for row in rows)),
        'mean_final_cmd_v': finite_mean(row.get('mean_final_cmd_v', 0.0) for row in rows),
        'mean_final_cmd_w': finite_mean(row.get('mean_final_cmd_w', 0.0) for row in rows),
        'episode_return': float(np.sum([row['reward_total'] for row in rows])),
        'reward_progress_sum': float(np.sum([row['r_progress'] for row in rows])),
        'reward_support_sum': float(np.sum([row['r_support'] for row in rows])),
        'reward_rel_sum': float(np.sum([row['r_rel'] for row in rows])),
        'reward_yaw_sum': float(np.sum([row['r_yaw'] for row in rows])),
        'reward_smooth_sum': float(np.sum([row['r_smooth'] for row in rows])),
        'reward_terminal_sum': float(np.sum([row['r_terminal'] for row in rows])),
        'reward_stale_sum': float(np.sum([row['r_stale'] for row in rows])),
        'slide_locked_ok': bool(slide_locked_ok),
        'force_proxy_valid': bool(force_proxy_valid),
        'force_imbalance_mean_n': finite_mean(row.get('force_imbalance_n', 0.0) for row in rows),
        'force_imbalance_max_n': finite_max(row.get('force_imbalance_n', 0.0) for row in rows),
        'force_max_n': finite_max(row.get('force_max_n', 0.0) for row in rows),
        'force_overload_count': int(np.sum([int(row.get('force_overload_count', 0)) for row in rows])),
        'force_overload_any': bool(any(bool(row.get('force_overload_any', False)) for row in rows)),
        'diagnostic_force_coupling': bool(any(bool(row.get('diagnostic_force_coupling', False)) for row in rows)),
        'curvature_force_component_mean': finite_mean(row.get('curvature_force_component_n', 0.0) for row in rows),
        'terminal_force_component_mean': finite_mean(row.get('terminal_force_component_n', 0.0) for row in rows),
        'support_lag_force_component_mean': finite_mean(row.get('support_lag_force_component_n', 0.0) for row in rows),
        'yaw_correction_force_component_mean': finite_mean(row.get('yaw_correction_force_component_n', 0.0) for row in rows),
        'mean_reward_team': finite_mean(row.get('reward_team', 0.0) for row in rows),
        'mean_reward_local_tracer1': finite_mean(row.get('reward_local_tracer1', 0.0) for row in rows),
        'mean_reward_local_tracer2': finite_mean(row.get('reward_local_tracer2', 0.0) for row in rows),
        'mean_reward_local_tracer3': finite_mean(row.get('reward_local_tracer3', 0.0) for row in rows),
        'mean_reward_role_tracer1': finite_mean(row.get('reward_role_tracer1', 0.0) for row in rows),
        'mean_reward_role_tracer2': finite_mean(row.get('reward_role_tracer2', 0.0) for row in rows),
        'mean_reward_role_tracer3': finite_mean(row.get('reward_role_tracer3', 0.0) for row in rows),
        'mean_reward_total_tracer1': finite_mean(row.get('reward_total_tracer1', 0.0) for row in rows),
        'mean_reward_total_tracer2': finite_mean(row.get('reward_total_tracer2', 0.0) for row in rows),
        'mean_reward_total_tracer3': finite_mean(row.get('reward_total_tracer3', 0.0) for row in rows),
        'mean_front_pair_force_balance': finite_mean(row.get('front_pair_force_balance', 0.0) for row in rows),
        'mean_front_pair_support_balance': finite_mean(row.get('front_pair_support_balance', 0.0) for row in rows),
        'mean_rear_yaw_force_coupling': finite_mean(row.get('rear_yaw_force_coupling', 0.0) for row in rows),
        'reward_component_scale_ratio': float(reward_component_scale_ratio),
        'dominant_reward_penalty_component': str(dominant_reward_penalty_component),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV with stable field order from the first row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fieldnames = list(rows[0].keys())
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def aggregate_by_scenario(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate episode summaries into compact scenario-level rows."""
    output = []
    for scenario in sorted({row['scenario'] for row in summary_rows}):
        rows = [row for row in summary_rows if row['scenario'] == scenario]
        failures = [str(row['done_reason']) for row in rows if row['done_reason'] != 'success']
        main_failure = 'none'
        if failures:
            main_failure = max(sorted(set(failures)), key=failures.count)
        output.append(
            {
                'scenario': scenario,
                'episodes': len(rows),
                'success_rate': float(np.mean([bool(row['success']) for row in rows])),
                'mean_support_error': finite_mean(row['mean_support_error'] for row in rows),
                'max_support_error': finite_max(row['max_support_error'] for row in rows),
                'final_mean_support_error': finite_mean(row['final_mean_support_error'] for row in rows),
                'final_max_support_error': finite_max(row['final_max_support_error'] for row in rows),
                'mean_yaw_error': finite_mean(row['mean_yaw_error'] for row in rows),
                'final_progress': finite_mean(row['final_path_progress'] for row in rows),
                'path_s_total': finite_mean(row['path_s_total'] for row in rows),
                'reference_speed': finite_mean(row['reference_speed'] for row in rows),
                'theoretical_steps': finite_mean(row['theoretical_steps'] for row in rows),
                'max_steps': finite_mean(row['max_steps'] for row in rows),
                'settle_window_steps': finite_mean(row['settle_window_steps'] for row in rows),
                'mean_cmd_v': finite_mean(row['mean_cmd_v'] for row in rows),
                'mean_actual_v': finite_mean(row['mean_actual_v'] for row in rows),
                'deadband_active_ratio': finite_mean(row['deadband_active_ratio'] for row in rows),
                'low_speed_region_ratio': finite_mean(row['low_speed_region_ratio'] for row in rows),
                'slide_mode': str(rows[0].get('slide_mode', 'unknown')),
                'watchdog_stop_rate': float(np.mean([row['done_reason'] == 'watchdog_stop' for row in rows])),
                'stale_exposure': finite_mean(row['stale_exposure_ratio'] for row in rows),
                'slide_locked_ok': bool(all(bool(row.get('slide_locked_ok', False)) for row in rows)),
                'force_proxy_valid': bool(all(bool(row.get('force_proxy_valid', False)) for row in rows)),
                'force_imbalance_mean_n': finite_mean(row.get('force_imbalance_mean_n', 0.0) for row in rows),
                'force_overload_count': int(np.sum([int(row.get('force_overload_count', 0)) for row in rows])),
                'main_failure_reason': main_failure,
            }
        )
    return output


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print a compact text table without external dependencies."""
    if not rows:
        print('(no rows)')
        return
    headers = list(rows[0].keys())
    widths = {key: max(len(key), *(len(_format(rows_i[key])) for rows_i in rows)) for key in headers}
    print(' | '.join(key.ljust(widths[key]) for key in headers))
    print('-+-'.join('-' * widths[key] for key in headers))
    for row in rows:
        print(' | '.join(_format(row[key]).ljust(widths[key]) for key in headers))


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f'{value:.6g}'
    return str(value)
