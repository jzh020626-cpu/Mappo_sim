"""Terminal dynamic quality diagnostics for wing transport.

The metrics in this module are diagnostic-only. They summarize what happens after
terminal entry without changing success gates, abort thresholds, observations, or
actions.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def terminal_quality_defaults() -> dict[str, Any]:
    return {
        'diagnostic_only': True,
        'entry_lateral_reference': 0.10,
        'entry_yaw_reference': 0.20,
        'quality_lateral_threshold': 0.045,
        'quality_yaw_threshold': 0.09,
        'quality_speed_threshold': 0.08,
        'dwell_required_steps': 5,
    }


def _value(row: dict[str, Any], keys: Iterable[str], default: float = 0.0) -> float:
    for key in keys:
        if key not in row:
            continue
        try:
            value = float(row[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value
    return float(default)


def _bool_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def _finite_array(values: Iterable[float]) -> np.ndarray:
    out = []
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


def pearson_safe(xs: Iterable[float], ys: Iterable[float]) -> float:
    x = _finite_array(xs)
    y = _finite_array(ys)
    n = min(x.size, y.size)
    if n < 2:
        return 0.0
    x = x[:n]
    y = y[:n]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    return corr if np.isfinite(corr) else 0.0


def _terminal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        active = _bool_value(row.get('terminal_entry_active', row.get('terminal_entered', False)))
        if not active and str(row.get('progress_bin', '')) == 'terminal_zone':
            active = True
        if active:
            out.append(row)
    return out


def _residual_norm(row: dict[str, Any]) -> float:
    if 'terminal_residual_norm_t' in row:
        return _value(row, ('terminal_residual_norm_t',), 0.0)
    return _value(row, ('terminal_residual',), _value(row, ('terminal_lateral_residual',), 0.0) + 0.25 * abs(_value(row, ('terminal_yaw_residual',), 0.0)))


def _cmd_v(row: dict[str, Any]) -> float:
    return abs(_value(row, ('terminal_cmd_v_t', 'mean_cmd_v', 'mean_final_cmd_v'), 0.0))


def _cmd_w(row: dict[str, Any]) -> float:
    return abs(_value(row, ('terminal_cmd_w_t', 'mean_cmd_w', 'mean_final_cmd_w'), 0.0))


def _speed(row: dict[str, Any]) -> float:
    return abs(_value(row, ('terminal_speed_t', 'mean_actual_v', 'mean_cmd_v'), 0.0))


def _integral(values: Iterable[float], dt: float) -> float:
    return float(np.sum(_finite_array(values)) * max(0.0, float(dt)))


def compute_terminal_quality_metrics(
    rows: list[dict[str, Any]],
    *,
    dt: float = 0.05,
    quality_lateral_threshold: float | None = None,
    quality_yaw_threshold: float | None = None,
    quality_speed_threshold: float | None = None,
    dwell_required_steps: int | None = None,
) -> dict[str, Any]:
    defaults = terminal_quality_defaults()
    lat_thr = float(defaults['quality_lateral_threshold'] if quality_lateral_threshold is None else quality_lateral_threshold)
    yaw_thr = float(defaults['quality_yaw_threshold'] if quality_yaw_threshold is None else quality_yaw_threshold)
    speed_thr = float(defaults['quality_speed_threshold'] if quality_speed_threshold is None else quality_speed_threshold)
    dwell_required = int(defaults['dwell_required_steps'] if dwell_required_steps is None else dwell_required_steps)
    terminal_rows = _terminal_rows(rows)
    entered = bool(terminal_rows)
    first = terminal_rows[0] if entered else {}
    zone_steps = len(terminal_rows)
    total_steps = max(1, len(rows))

    lateral = [_value(row, ('terminal_lateral_error_t', 'terminal_lateral_residual'), 0.0) for row in terminal_rows]
    yaw = [abs(_value(row, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)) for row in terminal_rows]
    residual = [_residual_norm(row) for row in terminal_rows]
    support = [_value(row, ('terminal_support_error_t', 'mean_support_error'), 0.0) for row in terminal_rows]
    force = [_value(row, ('terminal_force_imbalance_t', 'force_imbalance_n'), 0.0) for row in terminal_rows]
    force_rate = [_value(row, ('terminal_force_rate_t', 'force_rate_max_nps'), 0.0) for row in terminal_rows]
    cmd_v = [_cmd_v(row) for row in terminal_rows]
    cmd_w = [_cmd_w(row) for row in terminal_rows]
    speed = [_speed(row) for row in terminal_rows]
    force_component = [_value(row, ('terminal_force_component_n',), 0.0) for row in terminal_rows]
    yaw_force = [_value(row, ('rear_yaw_force_coupling', 'terminal_yaw_force_coupling_t'), 0.0) for row in terminal_rows]
    support_lag_force = [_value(row, ('support_lag_force_component_n',), 0.0) for row in terminal_rows]
    correction_force = [_value(row, ('yaw_correction_force_component_n',), 0.0) for row in terminal_rows]

    quality_flags = [
        bool(l <= lat_thr and y <= yaw_thr and s <= speed_thr)
        for l, y, s in zip(lateral, yaw, speed)
    ]
    quality_reached = any(quality_flags)
    first_quality_idx = quality_flags.index(True) if quality_reached else -1
    first_step = int(_value(first, ('step',), -1.0)) if entered else -1
    first_quality_step = int(_value(terminal_rows[first_quality_idx], ('step',), -1.0)) if quality_reached else -1
    settling_steps = int(max(0, first_quality_idx)) if quality_reached else int(zone_steps)
    after_quality = terminal_rows[first_quality_idx:] if quality_reached else []
    dwell_flags = quality_flags[first_quality_idx:] if quality_reached else []
    dwell_actual = 0
    for flag in dwell_flags:
        if flag:
            dwell_actual += 1
        else:
            break
    dwell_success = bool(quality_reached and dwell_actual >= max(0, dwell_required))
    dwell_rows = after_quality[:dwell_actual] if dwell_actual > 0 else []

    cmd_mag = [v + w for v, w in zip(cmd_v, cmd_w)]
    cmd_accel = np.abs(np.diff(np.asarray(cmd_mag, dtype=np.float64))) if len(cmd_mag) >= 2 else np.asarray([], dtype=np.float64)
    cmd_jerk = np.abs(np.diff(cmd_accel)) if cmd_accel.size >= 2 else np.asarray([], dtype=np.float64)
    effort = _integral(cmd_v, dt) + _integral(cmd_w, dt) + float(np.sum(cmd_accel)) + float(np.sum(cmd_jerk))

    metrics: dict[str, Any] = {
        'terminal_entered': entered,
        'terminal_entry_step': first_step,
        'terminal_entry_progress': _value(first, ('path_progress',), 0.0) if entered else 0.0,
        'terminal_entry_lateral_error': _value(first, ('terminal_lateral_error_t', 'terminal_lateral_residual'), 0.0) if entered else 0.0,
        'terminal_entry_yaw_error': abs(_value(first, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)) if entered else 0.0,
        'terminal_entry_residual_norm': _residual_norm(first) if entered else 0.0,
        'terminal_entry_support_error': _value(first, ('terminal_support_error_t', 'mean_support_error'), 0.0) if entered else 0.0,
        'terminal_entry_force_imbalance': _value(first, ('terminal_force_imbalance_t', 'force_imbalance_n'), 0.0) if entered else 0.0,
        'terminal_entry_force_rate': _value(first, ('terminal_force_rate_t', 'force_rate_max_nps'), 0.0) if entered else 0.0,
        'terminal_entry_speed': _speed(first) if entered else 0.0,
        'terminal_entry_cmd_v': _cmd_v(first) if entered else 0.0,
        'terminal_entry_cmd_w': _cmd_w(first) if entered else 0.0,
        'terminal_zone_steps': int(zone_steps),
        'terminal_zone_visit_rate': float(zone_steps / total_steps),
        'terminal_lateral_residual_integral': _integral(lateral, dt),
        'terminal_yaw_residual_integral': _integral(yaw, dt),
        'terminal_residual_norm_integral': _integral(residual, dt),
        'terminal_lateral_residual_mean': finite_mean(lateral),
        'terminal_yaw_residual_mean': finite_mean(yaw),
        'terminal_residual_norm_mean': finite_mean(residual),
        'terminal_lateral_residual_p95': finite_percentile(lateral, 95.0),
        'terminal_yaw_residual_p95': finite_percentile(yaw, 95.0),
        'terminal_residual_norm_p95': finite_percentile(residual, 95.0),
        'terminal_lateral_residual_max': finite_max(lateral),
        'terminal_yaw_residual_max': finite_max(yaw),
        'terminal_residual_norm_max': finite_max(residual),
        'terminal_quality_reached': bool(quality_reached),
        'terminal_first_quality_step': first_quality_step,
        'terminal_first_quality_progress': _value(terminal_rows[first_quality_idx], ('path_progress',), 0.0) if quality_reached else 0.0,
        'terminal_settling_steps': int(settling_steps),
        'terminal_time_to_quality': float(settling_steps * max(0.0, float(dt))) if quality_reached else float(zone_steps * max(0.0, float(dt))),
        'terminal_settling_failure': bool(not quality_reached),
        'terminal_dwell_required_steps': int(dwell_required),
        'terminal_dwell_actual_steps': int(dwell_actual),
        'terminal_dwell_success': bool(dwell_success),
        'terminal_dwell_violation_count': int(max(0, len(dwell_flags) - dwell_actual)) if quality_reached else int(zone_steps),
        'terminal_dwell_lateral_std': finite_std(_value(row, ('terminal_lateral_error_t', 'terminal_lateral_residual'), 0.0) for row in dwell_rows),
        'terminal_dwell_yaw_std': finite_std(abs(_value(row, ('terminal_yaw_error_t', 'terminal_yaw_residual'), 0.0)) for row in dwell_rows),
        'terminal_dwell_residual_norm_std': finite_std(_residual_norm(row) for row in dwell_rows),
        'terminal_dwell_force_std': finite_std(_value(row, ('terminal_force_imbalance_t', 'force_imbalance_n'), 0.0) for row in dwell_rows),
        'terminal_dwell_cmd_v_std': finite_std(_cmd_v(row) for row in dwell_rows),
        'terminal_dwell_cmd_w_std': finite_std(_cmd_w(row) for row in dwell_rows),
        'terminal_cmd_v_integral': _integral(cmd_v, dt),
        'terminal_cmd_w_integral': _integral(cmd_w, dt),
        'terminal_abs_cmd_v_integral': _integral(cmd_v, dt),
        'terminal_abs_cmd_w_integral': _integral(cmd_w, dt),
        'terminal_cmd_accel_integral': float(np.sum(cmd_accel)),
        'terminal_cmd_jerk_integral': float(np.sum(cmd_jerk)),
        'terminal_rate_limit_ratio': finite_mean(float(_bool_value(row.get('rate_limit_flag', False))) for row in terminal_rows),
        'terminal_clamp_ratio': finite_mean(float(_bool_value(row.get('clamp_flag', False))) for row in terminal_rows),
        'terminal_deadband_ratio': finite_mean(_value(row, ('deadband_active_ratio',), 0.0) for row in terminal_rows),
        'terminal_low_speed_ratio': finite_mean(_value(row, ('low_speed_region_ratio',), 0.0) for row in terminal_rows),
        'terminal_correction_effort': float(effort),
        'terminal_force_imbalance_integral': _integral(force, dt),
        'terminal_force_imbalance_mean': finite_mean(force),
        'terminal_force_imbalance_p95': finite_percentile(force, 95.0),
        'terminal_force_imbalance_max': finite_max(force),
        'terminal_force_rate_max': finite_max(force_rate),
        'terminal_force_overload_count': int(np.sum([int(_value(row, ('force_overload_count',), 0.0)) for row in terminal_rows])),
        'terminal_force_component_integral': _integral(force_component, dt),
        'terminal_yaw_force_coupling_integral': _integral(yaw_force, dt),
        'terminal_support_lag_force_integral': _integral(support_lag_force, dt),
        'terminal_correction_force_integral': _integral(correction_force, dt),
        'terminal_force_residual_correlation': pearson_safe(residual, force),
        'terminal_force_effort_correlation': pearson_safe(cmd_mag, force),
        'terminal_yaw_force_correlation': pearson_safe(yaw, yaw_force),
        'terminal_support_error_mean': finite_mean(support),
        'terminal_support_error_integral': _integral(support, dt),
    }
    metrics['terminal_quality_reached_rate'] = float(metrics['terminal_quality_reached'])
    metrics['terminal_settling_failure_rate'] = float(metrics['terminal_settling_failure'])
    metrics['terminal_dwell_success_rate'] = float(metrics['terminal_dwell_success'])
    return metrics


def _gap(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float:
    values = [_value(row, keys, float('nan')) for row in rows]
    arr = _finite_array(values)
    return float(np.max(arr) - np.min(arr)) if arr.size else 0.0


def _variance(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float:
    values = [_value(row, keys, float('nan')) for row in rows]
    arr = _finite_array(values)
    return float(np.var(arr)) if arr.size else 0.0


def _normalized_gap(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float:
    values = [_value(row, keys, float('nan')) for row in rows]
    arr = _finite_array(values)
    if not arr.size:
        return 0.0
    denom = max(1e-9, float(np.max(np.abs(arr))))
    return float((np.max(arr) - np.min(arr)) / denom)


def compute_terminal_gap_summary(method_rows: list[dict[str, Any]]) -> dict[str, Any]:
    entry_gap = _gap(method_rows, ('terminal_entry_residual_norm_mean', 'terminal_entry_residual_norm'))
    dynamic_gap = _gap(method_rows, ('terminal_residual_norm_integral',))
    settling_gap = _gap(method_rows, ('terminal_settling_steps', 'terminal_time_to_quality'))
    effort_gap = _gap(method_rows, ('terminal_correction_effort',))
    final_gap = _gap(method_rows, ('final_terminal_residual', 'terminal_residual_final', 'terminal_residual'))
    terminal_force_gap = _gap(method_rows, ('terminal_force_imbalance_integral', 'terminal_force_imbalance_mean'))
    terminal_gap = (
        _normalized_gap(method_rows, ('terminal_entry_residual_norm_mean', 'terminal_entry_residual_norm'))
        + _normalized_gap(method_rows, ('terminal_residual_norm_integral',))
        + _normalized_gap(method_rows, ('terminal_settling_steps', 'terminal_time_to_quality'))
        + _normalized_gap(method_rows, ('terminal_correction_effort',))
    )
    return {
        'terminal_entry_gap': float(entry_gap),
        'terminal_dynamic_gap': float(dynamic_gap),
        'terminal_settling_gap': float(settling_gap),
        'terminal_effort_gap': float(effort_gap),
        'terminal_final_gap': float(final_gap),
        'terminal_gap': float(terminal_gap),
        'terminal_force_gap': float(terminal_force_gap),
        'terminal_residual_method_variance': _variance(method_rows, ('terminal_residual_norm_integral',)),
        'terminal_force_method_variance': _variance(method_rows, ('terminal_force_imbalance_integral', 'terminal_force_imbalance_mean')),
    }
