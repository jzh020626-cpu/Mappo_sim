"""Leader-Follower dominance-breaking diagnostics.

These metrics are diagnostic-only. They expose payload-frame terminal yaw,
follower-lag, dwell-stability, and terminal force-rate costs without modifying
control actions, observations, success gates, or abort thresholds.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def lf_dominance_defaults() -> dict[str, Any]:
    return {
        'diagnostic_only': True,
        'slide_include_in_action': False,
        'payload_yaw_quality_reference': 0.10,
        'relative_offset_reference': 0.05,
        'force_rate_reference_nps': 5.0,
    }


def _bool_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def _value(row: dict[str, Any], keys: Iterable[str], default: float = 0.0) -> float:
    for key in keys:
        if key not in row:
            continue
        try:
            value = float(row[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return float(value)
    return float(default)


def _finite_array(values: Iterable[float]) -> np.ndarray:
    out: list[float] = []
    for value in values:
        try:
            f = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return np.asarray(out, dtype=np.float64)


def finite_mean(values: Iterable[float], default: float = 0.0) -> float:
    arr = _finite_array(values)
    return float(np.mean(arr)) if arr.size else float(default)


def finite_max(values: Iterable[float], default: float = 0.0) -> float:
    arr = _finite_array(values)
    return float(np.max(arr)) if arr.size else float(default)


def finite_percentile(values: Iterable[float], percentile: float, default: float = 0.0) -> float:
    arr = _finite_array(values)
    return float(np.percentile(arr, float(percentile))) if arr.size else float(default)


def finite_std(values: Iterable[float], default: float = 0.0) -> float:
    arr = _finite_array(values)
    return float(np.std(arr)) if arr.size else float(default)


def _integral(values: Iterable[float], dt: float) -> float:
    return float(np.sum(_finite_array(values)) * max(0.0, float(dt)))


def _terminal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        active = _bool_value(row.get('terminal_entry_active', row.get('terminal_entered', False)))
        if not active and str(row.get('progress_bin', '')) == 'terminal_zone':
            active = True
        if active:
            out.append(row)
    return out


def _support_values(row: dict[str, Any]) -> tuple[float, float, float]:
    s1 = _value(row, ('tracer1_support_error',), _value(row, ('mean_support_error',), 0.0))
    s2 = _value(row, ('tracer2_support_error',), _value(row, ('mean_support_error',), 0.0))
    s3 = _value(row, ('tracer3_support_error',), _value(row, ('mean_support_error',), 0.0))
    return abs(s1), abs(s2), abs(s3)


def _payload_frame_distortion(row: dict[str, Any]) -> float:
    s1, s2, s3 = _support_values(row)
    spread = max(s1, s2, s3) - min(s1, s2, s3)
    front_balance = abs(_value(row, ('front_pair_support_balance',), abs(s1 - s2)))
    rel = abs(_value(row, ('rel_formation_error',), 0.0))
    yaw_spread = max(
        abs(_value(row, ('tracer1_yaw_error',), 0.0)),
        abs(_value(row, ('tracer2_yaw_error',), 0.0)),
        abs(_value(row, ('tracer3_yaw_error',), 0.0)),
    ) - min(
        abs(_value(row, ('tracer1_yaw_error',), 0.0)),
        abs(_value(row, ('tracer2_yaw_error',), 0.0)),
        abs(_value(row, ('tracer3_yaw_error',), 0.0)),
    )
    return float(rel + front_balance + spread + 0.25 * yaw_spread)


def _relative_offset_error(row: dict[str, Any]) -> float:
    s1, s2, s3 = _support_values(row)
    front_pair = abs(s1 - s2)
    rear_vs_front = abs(s3 - 0.5 * (s1 + s2))
    rel = abs(_value(row, ('rel_formation_error',), 0.0))
    return float(front_pair + rear_vs_front + rel)


def _support_phase_lag(row: dict[str, Any]) -> float:
    s1, s2, s3 = _support_values(row)
    return float(max(s1, s2, s3) - min(s1, s2, s3))


def compute_lf_dominance_metrics(rows: list[dict[str, Any]], *, dt: float = 0.05) -> dict[str, Any]:
    terminal_rows = _terminal_rows(rows)
    entered = bool(terminal_rows)
    if not entered:
        return {
            'terminal_entered_for_lf_dominance': False,
            'terminal_payload_yaw_entry_error': 0.0,
            'terminal_payload_yaw_residual_integral': 0.0,
            'terminal_payload_yaw_residual_mean': 0.0,
            'terminal_payload_yaw_residual_p95': 0.0,
            'terminal_payload_yaw_residual_max': 0.0,
            'terminal_payload_yaw_settling_steps': 0.0,
            'terminal_payload_yaw_dwell_std': 0.0,
            'terminal_payload_pose_consistency_error': 0.0,
            'terminal_payload_frame_distortion': 0.0,
            'terminal_payload_frame_distortion_integral': 0.0,
            'terminal_payload_frame_distortion_mean': 0.0,
            'terminal_payload_frame_distortion_p95': 0.0,
            'terminal_front_pair_lag': 0.0,
            'terminal_rear_support_lag': 0.0,
            'terminal_support_phase_lag': 0.0,
            'terminal_relative_offset_error_integral': 0.0,
            'terminal_relative_offset_error_mean': 0.0,
            'terminal_relative_offset_error_p95': 0.0,
            'terminal_relative_offset_error_max': 0.0,
            'terminal_dwell_support_std': 0.0,
            'terminal_dwell_payload_frame_distortion_std': 0.0,
            'terminal_dwell_stability_cost': 0.0,
            'terminal_force_rate_integral': 0.0,
            'terminal_yaw_correction_force_integral': 0.0,
            'terminal_support_lag_force_integral': 0.0,
            'terminal_rear_yaw_force_coupling_integral': 0.0,
            'terminal_front_pair_force_balance_integral': 0.0,
            'terminal_force_rate_penalty_proxy': 0.0,
        }

    yaw = [abs(_value(row, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)) for row in terminal_rows]
    distortion = [_payload_frame_distortion(row) for row in terminal_rows]
    rel_offset = [_relative_offset_error(row) for row in terminal_rows]
    front_lag = [abs(_value(row, ('front_pair_support_balance',), abs(_support_values(row)[0] - _support_values(row)[1]))) for row in terminal_rows]
    rear_lag = [abs(_support_values(row)[2] - 0.5 * (_support_values(row)[0] + _support_values(row)[1])) for row in terminal_rows]
    phase_lag = [_support_phase_lag(row) for row in terminal_rows]
    force_rate = [abs(_value(row, ('terminal_force_rate_t', 'force_rate_max_nps'), 0.0)) for row in terminal_rows]
    yaw_force = [abs(_value(row, ('yaw_correction_force_component_n', 'terminal_yaw_force_coupling_t'), 0.0)) for row in terminal_rows]
    support_force = [abs(_value(row, ('support_lag_force_component_n',), 0.0)) for row in terminal_rows]
    rear_yaw_force = [abs(_value(row, ('rear_yaw_force_coupling',), 0.0)) for row in terminal_rows]
    front_force = [abs(_value(row, ('front_pair_force_balance',), 0.0)) for row in terminal_rows]
    support_mean = [_value(row, ('terminal_support_error_t', 'mean_support_error'), 0.0) for row in terminal_rows]

    quality_thr = _value(terminal_rows[0], ('terminal_quality_yaw_threshold',), 0.09)
    settle_idx = next((idx for idx, value in enumerate(yaw) if value <= quality_thr), len(yaw))
    dwell_rows = terminal_rows[settle_idx:] if settle_idx < len(terminal_rows) else terminal_rows[-min(5, len(terminal_rows)):]
    dwell_yaw = [abs(_value(row, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)) for row in dwell_rows]
    dwell_lat = [abs(_value(row, ('terminal_lateral_error_t', 'terminal_lateral_residual'), 0.0)) for row in dwell_rows]
    dwell_force = [abs(_value(row, ('terminal_force_imbalance_t', 'force_imbalance_n'), 0.0)) for row in dwell_rows]
    dwell_cmd_v = [abs(_value(row, ('terminal_cmd_v_t', 'mean_cmd_v'), 0.0)) for row in dwell_rows]
    dwell_cmd_w = [abs(_value(row, ('terminal_cmd_w_t', 'mean_final_cmd_w', 'mean_cmd_w'), 0.0)) for row in dwell_rows]
    dwell_distortion = [_payload_frame_distortion(row) for row in dwell_rows]
    dwell_support = [_support_phase_lag(row) for row in dwell_rows]

    dwell_stability_cost = (
        finite_std(dwell_yaw)
        + finite_std(dwell_lat)
        + finite_std(dwell_support)
        + finite_std(dwell_force)
        + finite_std(dwell_cmd_v)
        + finite_std(dwell_cmd_w)
        + finite_std(dwell_distortion)
    )
    first = terminal_rows[0]
    return {
        'terminal_entered_for_lf_dominance': True,
        'terminal_payload_yaw_entry_error': abs(_value(first, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)),
        'terminal_payload_yaw_residual_integral': _integral(yaw, dt),
        'terminal_payload_yaw_residual_mean': finite_mean(yaw),
        'terminal_payload_yaw_residual_p95': finite_percentile(yaw, 95.0),
        'terminal_payload_yaw_residual_max': finite_max(yaw),
        'terminal_payload_yaw_settling_steps': float(settle_idx),
        'terminal_payload_yaw_dwell_std': finite_std(dwell_yaw),
        'terminal_payload_pose_consistency_error': finite_mean(distortion),
        'terminal_payload_frame_distortion': finite_mean(distortion),
        'terminal_payload_frame_distortion_integral': _integral(distortion, dt),
        'terminal_payload_frame_distortion_mean': finite_mean(distortion),
        'terminal_payload_frame_distortion_p95': finite_percentile(distortion, 95.0),
        'terminal_front_pair_lag': finite_mean(front_lag),
        'terminal_rear_support_lag': finite_mean(rear_lag),
        'terminal_support_phase_lag': finite_mean(phase_lag),
        'terminal_relative_offset_error_integral': _integral(rel_offset, dt),
        'terminal_relative_offset_error_mean': finite_mean(rel_offset),
        'terminal_relative_offset_error_p95': finite_percentile(rel_offset, 95.0),
        'terminal_relative_offset_error_max': finite_max(rel_offset),
        'terminal_payload_frame_distortion_mean': finite_mean(distortion),
        'terminal_payload_frame_distortion_p95': finite_percentile(distortion, 95.0),
        'terminal_dwell_support_std': finite_std(dwell_support),
        'terminal_dwell_payload_frame_distortion_std': finite_std(dwell_distortion),
        'terminal_dwell_stability_cost': float(dwell_stability_cost),
        'terminal_force_rate_integral': _integral(force_rate, dt),
        'terminal_yaw_correction_force_integral': _integral(yaw_force, dt),
        'terminal_support_lag_force_integral': _integral(support_force, dt),
        'terminal_rear_yaw_force_coupling_integral': _integral(rear_yaw_force, dt),
        'terminal_front_pair_force_balance_integral': _integral(front_force, dt),
        'terminal_force_rate_penalty_proxy': _integral(force_rate, dt),
        'terminal_support_error_for_lag_mean': finite_mean(support_mean),
    }


def _gap(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float:
    vals = []
    for row in rows:
        value = _value(row, keys, float('nan'))
        if np.isfinite(value):
            vals.append(value)
    if not vals:
        return 0.0
    return float(max(vals) - min(vals))


def _norm_gap(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float:
    vals = []
    for row in rows:
        value = _value(row, keys, float('nan'))
        if np.isfinite(value):
            vals.append(value)
    if not vals:
        return 0.0
    denom = max(1e-9, max(abs(v) for v in vals))
    return float((max(vals) - min(vals)) / denom)


def compute_dominance_gap_summary(method_rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload_yaw_gap = _gap(method_rows, ('terminal_payload_yaw_residual_integral',)) + _gap(method_rows, ('terminal_payload_frame_distortion_integral',))
    follower_lag_gap = _gap(method_rows, ('terminal_relative_offset_error_integral',)) + _gap(method_rows, ('terminal_support_phase_lag',))
    dwell_gap = _gap(method_rows, ('terminal_dwell_stability_cost',))
    force_rate_gap = _gap(method_rows, ('terminal_force_rate_integral',)) + _gap(method_rows, ('terminal_yaw_correction_force_integral',)) + _gap(method_rows, ('terminal_support_lag_force_integral',))
    payload_force_gap = _gap(method_rows, ('terminal_force_imbalance_integral', 'terminal_force_imbalance_mean')) + _gap(method_rows, ('terminal_rear_yaw_force_coupling_integral',))
    dominance_gap = (
        _norm_gap(method_rows, ('terminal_payload_yaw_residual_integral',))
        + _norm_gap(method_rows, ('terminal_payload_frame_distortion_integral',))
        + _norm_gap(method_rows, ('terminal_relative_offset_error_integral',))
        + _norm_gap(method_rows, ('terminal_dwell_stability_cost',))
        + _norm_gap(method_rows, ('terminal_force_rate_integral',))
    )
    return {
        'payload_yaw_terminal_gap': float(payload_yaw_gap),
        'follower_lag_gap': float(follower_lag_gap),
        'dwell_stability_gap': float(dwell_gap),
        'terminal_force_rate_gap': float(force_rate_gap),
        'terminal_payload_force_gap': float(payload_force_gap),
        'terminal_dominance_breaking_gap': float(dominance_gap),
    }


__all__ = [
    'compute_lf_dominance_metrics',
    'compute_dominance_gap_summary',
    'lf_dominance_defaults',
    'finite_mean',
    'finite_max',
    'finite_percentile',
]
