"""Updated terminal pose-yaw metrics for residual smoke audits.

Pure evaluation helpers. No training, ROS2, cmd_vel, or slide action.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

METRIC_UPDATE_NO_RL_TRAINING = True
METRIC_UPDATE_NO_ROS2_OR_CMD_VEL = True
METRIC_UPDATE_NO_SLIDE_ACTION = True

POSE_YAW_SCORE_WEIGHTS = {
    'payload_yaw_error_p95': 0.30,
    'payload_yaw_error_integral': 0.25,
    'terminal_yaw_integral': 0.20,
    'terminal_residual_integral': 0.15,
    'terminal_yaw_last5_mean': 0.10,
}


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _b(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def _vals(rows: Iterable[dict[str, Any]], *keys: str) -> list[float]:
    vals: list[float] = []
    for row in rows:
        for key in keys:
            if key in row:
                vals.append(abs(_f(row.get(key))))
                break
    return vals


def _mean(vals: list[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(float(v))]
    return float(np.mean(vals)) if vals else 0.0


def _p95(vals: list[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(float(v))]
    return float(np.percentile(vals, 95.0)) if vals else 0.0


def _slope(vals: list[float]) -> float:
    vals = [float(v) for v in vals if np.isfinite(float(v))]
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals), dtype=np.float64)
    y = np.asarray(vals, dtype=np.float64)
    if float(np.std(x)) <= 1e-12:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def _last_mean(vals: list[float], n: int) -> float:
    vals = [float(v) for v in vals if np.isfinite(float(v))]
    return _mean(vals[-int(n):]) if vals else 0.0


def pose_yaw_sensitive_score(metrics: dict[str, Any]) -> float:
    return float(sum(float(POSE_YAW_SCORE_WEIGHTS[k]) * _f(metrics.get(k)) for k in POSE_YAW_SCORE_WEIGHTS))


def compute_updated_terminal_metrics(step_rows: list[dict[str, Any]], *, method: str = '', config_id: str = '', candidate_id: str = '', episode_id: Any = '') -> dict[str, Any]:
    terminal = [r for r in step_rows if _b(r.get('terminal_entry_active', r.get('terminal_entered', False)))]
    if not terminal:
        terminal = list(step_rows)
    payload_yaw = _vals(terminal, 'payload_yaw_error_t', 'role_payload_yaw_error', 'mean_yaw_error', 'terminal_yaw_error_t')
    terminal_yaw = _vals(terminal, 'terminal_yaw_error_t', 'terminal_yaw_residual', 'mean_yaw_error')
    terminal_residual = _vals(terminal, 'terminal_residual_norm_t', 'terminal_residual')
    terminal_lateral = _vals(terminal, 'terminal_lateral_error_t', 'terminal_lateral_residual', 'terminal_residual_norm_t')
    force_rate = _vals(terminal, 'terminal_force_rate_t', 'force_rate_max_nps', 'force_rate_p95')
    support = _vals(terminal, 'max_support_error', 'support_error_p95')
    force_imbalance = _vals(terminal, 'force_imbalance_n', 'force_imbalance_p95')
    out: dict[str, Any] = {
        'method': method,
        'config_id': config_id,
        'candidate_id': candidate_id,
        'episode_id': episode_id,
        'payload_yaw_error_p95': _p95(payload_yaw),
        'payload_yaw_error_mean': _mean(payload_yaw),
        'payload_yaw_error_integral': float(np.sum(payload_yaw)) if payload_yaw else 0.0,
        'payload_yaw_error_last5_mean': _last_mean(payload_yaw, 5),
        'payload_yaw_error_last10_mean': _last_mean(payload_yaw, 10),
        'payload_yaw_error_slope': _slope(payload_yaw),
        'terminal_yaw_integral': float(np.sum(terminal_yaw)) if terminal_yaw else 0.0,
        'terminal_yaw_last5_mean': _last_mean(terminal_yaw, 5),
        'terminal_yaw_last10_mean': _last_mean(terminal_yaw, 10),
        'terminal_yaw_slope': _slope(terminal_yaw),
        'terminal_residual_integral': float(np.sum(terminal_residual)) if terminal_residual else 0.0,
        'terminal_residual_last5_mean': _last_mean(terminal_residual, 5),
        'terminal_residual_last10_mean': _last_mean(terminal_residual, 10),
        'terminal_residual_slope': _slope(terminal_residual),
        'terminal_lateral_integral': float(np.sum(terminal_lateral)) if terminal_lateral else 0.0,
        'terminal_lateral_last5_mean': _last_mean(terminal_lateral, 5),
        'terminal_lateral_last10_mean': _last_mean(terminal_lateral, 10),
        'yaw_moment_correct_rate': _mean([_f(r.get('yaw_moment_correct', 0.0)) for r in terminal]),
        'force_rate_p95': _p95(force_rate),
        'support_error_p95': _p95(support),
        'force_imbalance_p95': _p95(force_imbalance),
        'success': bool(_b(step_rows[-1].get('success', step_rows[-1].get('done_reason', '') == 'success'))) if step_rows else False,
        'done_reason': str(step_rows[-1].get('done_reason', 'not_available')) if step_rows else 'not_available',
    }
    out['pose_yaw_sensitive_score'] = pose_yaw_sensitive_score(out)
    return out


def compute_updated_terminal_metrics_from_episode_summary(row: dict[str, Any]) -> dict[str, Any]:
    steps = max(1.0, _f(row.get('terminal_zone_steps'), 1.0))
    payload_p95 = _f(row.get('payload_yaw_error_p95'), _f(row.get('terminal_yaw_error_p95')))
    payload_mean = _f(row.get('payload_yaw_error_mean'), payload_p95)
    yaw_mean = _f(row.get('terminal_yaw_error_mean'), _f(row.get('terminal_yaw_error_p95')))
    residual_mean = _f(row.get('terminal_residual_mean'), _f(row.get('terminal_residual_p95')))
    out = {
        'method': row.get('method', ''),
        'config_id': row.get('config_id', ''),
        'candidate_id': row.get('candidate_id', ''),
        'episode_id': row.get('episode_id', ''),
        'payload_yaw_error_p95': payload_p95,
        'payload_yaw_error_mean': payload_mean,
        'payload_yaw_error_integral': payload_mean * steps,
        'payload_yaw_error_last5_mean': payload_mean,
        'payload_yaw_error_last10_mean': payload_mean,
        'payload_yaw_error_slope': 0.0,
        'terminal_yaw_integral': yaw_mean * steps,
        'terminal_yaw_last5_mean': yaw_mean,
        'terminal_yaw_last10_mean': yaw_mean,
        'terminal_yaw_slope': 0.0,
        'terminal_residual_integral': residual_mean * steps,
        'terminal_residual_last5_mean': residual_mean,
        'terminal_residual_last10_mean': residual_mean,
        'terminal_residual_slope': 0.0,
        'terminal_lateral_integral': _f(row.get('terminal_lateral_residual_mean'), residual_mean) * steps,
        'terminal_lateral_last5_mean': _f(row.get('terminal_lateral_residual_mean'), residual_mean),
        'terminal_lateral_last10_mean': _f(row.get('terminal_lateral_residual_mean'), residual_mean),
        'yaw_moment_correct_rate': _f(row.get('yaw_moment_correct_rate'), 0.0),
        'force_rate_p95': _f(row.get('force_rate_p95')),
        'support_error_p95': _f(row.get('support_error_p95')),
        'force_imbalance_p95': _f(row.get('force_imbalance_p95')),
        'success': _b(row.get('success', True)),
        'done_reason': row.get('done_reason', row.get('dominant_done_reason', 'not_available')),
    }
    out['pose_yaw_sensitive_score'] = pose_yaw_sensitive_score(out)
    return out
