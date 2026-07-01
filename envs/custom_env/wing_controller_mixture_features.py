"""Feature helpers for oracle-guided controller mixture diagnostics.

These helpers are intentionally feature-only. They do not create controllers,
do not run an environment, and do not expose oracle losses as observations.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

FEATURE_GROUPS: dict[str, list[str]] = {
    'progress_phase': [
        'progress', 'distance_to_terminal', 'is_terminal_zone', 'terminal_entry_flag',
        'terminal_zone_steps_scaled', 'phase_early', 'phase_mid', 'phase_late', 'phase_terminal',
    ],
    'geometry': [
        'payload_yaw_error', 'payload_yaw_rate_proxy', 'payload_frame_distortion',
        'support_error_mean', 'support_error_max', 'support_synchronization_error',
        'relative_offset_error', 'front_pair_balance_error', 'rear_support_error',
    ],
    'terminal': [
        'terminal_lateral_error', 'terminal_yaw_error', 'terminal_residual_norm',
        'terminal_residual_integral_so_far', 'terminal_settling_progress',
        'terminal_dwell_violation_count_so_far', 'terminal_correction_effort_so_far',
    ],
    'force': [
        'force_imbalance', 'force_rate', 'terminal_force_imbalance_so_far',
        'terminal_force_rate_so_far', 'terminal_yaw_force_coupling_so_far',
        'terminal_support_lag_force_so_far',
    ],
    'controller_disagreement': [
        'u_lf_vs_norm', 'u_lf_tr_norm', 'u_vs_tr_norm',
        'delta_v_lf_vs', 'delta_w_lf_vs', 'delta_v_lf_tr', 'delta_w_lf_tr',
        'delta_v_vs_tr', 'delta_w_vs_tr',
    ],
    'smoothness': [
        'current_cmd_v', 'current_cmd_w', 'cmd_accel_proxy', 'rate_limit_active',
        'deadband_active', 'low_speed_region', 'clamp_ratio_recent',
    ],
}

FEATURE_ABLATIONS: dict[str, list[str]] = {
    'A_progress_phase': ['progress_phase'],
    'B_geometry': ['geometry'],
    'C_geometry_terminal': ['geometry', 'terminal'],
    'D_geometry_terminal_force': ['geometry', 'terminal', 'force'],
    'E_geometry_terminal_force_controller_disagreement': ['geometry', 'terminal', 'force', 'controller_disagreement'],
}

_FORBIDDEN = {
    'label', 'label_index', 'oracle_label', 'selected_method', 'selected_controller',
    'loss_LF', 'loss_VS', 'loss_TR', 'oracle_loss', 'best_single_loss',
    'oracle_gain_vs_best_single', 'oracle_gain_vs_LF', 'oracle_gain_vs_VS', 'oracle_gain_vs_TunedResidual',
    'future_terminal_residual', 'future_success', 'done_reason', 'success',
}

_ALIASES: dict[str, tuple[str, ...]] = {
    'progress': ('progress', 'path_progress', 'terminal_entry_progress'),
    'distance_to_terminal': ('distance_to_terminal',),
    'is_terminal_zone': ('is_terminal_zone', 'terminal_entry_active', 'terminal_entered'),
    'terminal_entry_flag': ('terminal_entry_flag', 'terminal_entered'),
    'terminal_zone_steps_scaled': ('terminal_zone_steps_scaled', 'terminal_zone_visit_rate'),
    'payload_yaw_error': ('payload_yaw_error', 'terminal_payload_yaw_residual_mean', 'terminal_yaw_residual_mean', 'mean_yaw_error'),
    'payload_yaw_rate_proxy': ('payload_yaw_rate_proxy', 'terminal_yaw_residual_p95', 'terminal_force_rate_t'),
    'payload_frame_distortion': ('payload_frame_distortion', 'terminal_payload_frame_distortion_mean', 'terminal_payload_frame_distortion'),
    'support_error_mean': ('support_error_mean', 'mean_support_error', 'terminal_support_error_mean'),
    'support_error_max': ('support_error_max', 'max_support_error', 'final_max_support_error'),
    'support_synchronization_error': ('support_synchronization_error', 'rel_formation_error', 'rel_formation_error_mean'),
    'relative_offset_error': ('relative_offset_error', 'terminal_relative_offset_error_mean'),
    'front_pair_balance_error': ('front_pair_balance_error', 'terminal_front_pair_lag'),
    'rear_support_error': ('rear_support_error', 'terminal_rear_support_lag'),
    'terminal_lateral_error': ('terminal_lateral_error', 'terminal_lateral_error_t', 'terminal_lateral_residual_mean'),
    'terminal_yaw_error': ('terminal_yaw_error', 'terminal_yaw_error_t', 'terminal_yaw_residual_mean'),
    'terminal_residual_norm': ('terminal_residual_norm', 'terminal_residual_norm_t', 'terminal_residual_norm_mean'),
    'terminal_residual_integral_so_far': ('terminal_residual_integral_so_far', 'terminal_residual_norm_integral'),
    'terminal_settling_progress': ('terminal_settling_progress', 'terminal_first_quality_progress'),
    'terminal_dwell_violation_count_so_far': ('terminal_dwell_violation_count_so_far', 'terminal_dwell_violation_count'),
    'terminal_correction_effort_so_far': ('terminal_correction_effort_so_far', 'terminal_correction_effort'),
    'force_imbalance': ('force_imbalance', 'terminal_force_imbalance_t', 'force_imbalance_mean_n', 'terminal_force_imbalance_mean'),
    'force_rate': ('force_rate', 'terminal_force_rate_t', 'terminal_force_rate_max'),
    'terminal_force_imbalance_so_far': ('terminal_force_imbalance_so_far', 'terminal_force_imbalance_integral'),
    'terminal_force_rate_so_far': ('terminal_force_rate_so_far', 'terminal_force_rate_integral'),
    'terminal_yaw_force_coupling_so_far': ('terminal_yaw_force_coupling_so_far', 'terminal_yaw_correction_force_integral'),
    'terminal_support_lag_force_so_far': ('terminal_support_lag_force_so_far', 'terminal_support_lag_force_integral'),
    'current_cmd_v': ('current_cmd_v', 'mean_final_cmd_v', 'mean_cmd_v', 'terminal_cmd_v_t'),
    'current_cmd_w': ('current_cmd_w', 'mean_final_cmd_w', 'mean_cmd_w', 'terminal_cmd_w_t'),
    'cmd_accel_proxy': ('cmd_accel_proxy', 'terminal_cmd_accel_integral', 'delta_action_norm'),
    'rate_limit_active': ('rate_limit_active', 'rate_limit_flag', 'rate_limit_ratio', 'terminal_rate_limit_ratio'),
    'deadband_active': ('deadband_active', 'deadband_active_ratio', 'terminal_deadband_ratio'),
    'low_speed_region': ('low_speed_region', 'low_speed_region_ratio', 'terminal_low_speed_ratio'),
    'clamp_ratio_recent': ('clamp_ratio_recent', 'clamp_flag', 'clamp_ratio', 'terminal_clamp_ratio'),
}


def forbidden_leakage_features() -> list[str]:
    return sorted(_FORBIDDEN)


def allowed_feature_groups() -> dict[str, list[str]]:
    return {key: list(value) for key, value in FEATURE_GROUPS.items()}


def get_feature_columns(groups: Iterable[str] | None = None) -> list[str]:
    selected = list(groups or FEATURE_GROUPS.keys())
    cols: list[str] = []
    for group in selected:
        if group not in FEATURE_GROUPS:
            raise KeyError(f'unknown feature group {group!r}')
        cols.extend(FEATURE_GROUPS[group])
    forbidden = set(forbidden_leakage_features())
    leaked = sorted(set(cols) & forbidden)
    if leaked:
        raise ValueError(f'feature set contains leakage fields: {leaked}')
    return cols


def feature_groups_for_ablation() -> dict[str, list[str]]:
    return {name: get_feature_columns(groups) for name, groups in FEATURE_ABLATIONS.items()}


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {'true', 'yes'}:
            return 1.0
        if lower in {'false', 'no', ''}:
            return 0.0
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _phase_value(row: dict[str, Any], feature: str) -> float:
    phase = str(row.get('phase') or row.get('progress_bin') or '').lower()
    progress = _to_float(row.get('progress', row.get('path_progress', 0.0)))
    if feature == 'phase_terminal':
        return 1.0 if ('terminal' in phase or _to_float(row.get('is_terminal_zone', 0.0)) > 0.5) else 0.0
    if feature == 'phase_early':
        return 1.0 if progress < 0.33 and 'terminal' not in phase else 0.0
    if feature == 'phase_mid':
        return 1.0 if 0.33 <= progress < 0.67 and 'terminal' not in phase else 0.0
    if feature == 'phase_late':
        return 1.0 if progress >= 0.67 and 'terminal' not in phase else 0.0
    return 0.0


def row_feature_value(row: dict[str, Any], feature: str) -> float:
    if feature in {'phase_early', 'phase_mid', 'phase_late', 'phase_terminal'}:
        return _phase_value(row, feature)
    if feature == 'distance_to_terminal':
        if 'distance_to_terminal' in row:
            return _to_float(row['distance_to_terminal'])
        return max(0.0, 1.0 - _to_float(row.get('progress', row.get('path_progress', 0.0))))
    if feature in row:
        return _to_float(row.get(feature))
    for key in _ALIASES.get(feature, (feature,)):
        if key in row:
            return _to_float(row.get(key))
    return 0.0


def row_to_features(row: dict[str, Any], feature_names: Iterable[str]) -> list[float]:
    return [row_feature_value(row, name) for name in feature_names]


def build_feature_matrix(rows: list[dict[str, Any]], feature_names: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    names = list(feature_names)
    forbidden = set(forbidden_leakage_features())
    leaked = sorted(set(names) & forbidden)
    if leaked:
        raise ValueError(f'feature set contains leakage fields: {leaked}')
    matrix = np.asarray([row_to_features(row, names) for row in rows], dtype=np.float32)
    if matrix.size and not np.isfinite(matrix).all():
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return matrix, names


def summarize_feature_matrix(matrix: np.ndarray, feature_names: list[str]) -> list[dict[str, float | str]]:
    if matrix.size == 0:
        return []
    rows: list[dict[str, float | str]] = []
    for idx, name in enumerate(feature_names):
        col = matrix[:, idx]
        rows.append({
            'feature': name,
            'mean': float(np.mean(col)),
            'std': float(np.std(col)),
            'min': float(np.min(col)),
            'max': float(np.max(col)),
            'finite_ratio': float(np.isfinite(col).mean()),
        })
    return rows
