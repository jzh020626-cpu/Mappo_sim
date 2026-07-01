"""History and direction features for controller-option BC repair.

All features are computed from current or past option rows. Oracle labels,
losses, and future outcomes are explicitly excluded from feature columns.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Iterable

import numpy as np

from envs.custom_env.wing_controller_mixture_features import (
    build_feature_matrix,
    forbidden_leakage_features,
    get_feature_columns,
)

HISTORY_BASE_FIELDS = [
    'payload_yaw_error', 'payload_yaw_rate_proxy', 'terminal_lateral_error',
    'terminal_yaw_error', 'terminal_residual_norm', 'support_error_mean',
    'support_error_max', 'relative_offset_error', 'payload_frame_distortion',
    'force_imbalance', 'force_rate', 'terminal_force_imbalance_so_far',
    'terminal_force_rate_so_far', 'terminal_correction_effort_so_far',
    'terminal_dwell_violation_count_so_far', 'current_cmd_v', 'current_cmd_w',
    'cmd_accel_proxy',
]

WINDOWS = (5, 10, 20)
STATS = ('current', 'mean', 'std', 'max', 'delta', 'slope')

DIRECTION_FEATURES = [
    'sign_disagreement_omega_lf_vs', 'sign_disagreement_omega_lf_tr', 'sign_disagreement_omega_vs_tr',
    'sign_disagreement_velocity_lf_vs', 'sign_disagreement_velocity_lf_tr', 'sign_disagreement_velocity_vs_tr',
    'mean_abs_delta_v', 'mean_abs_delta_w', 'max_abs_delta_v', 'max_abs_delta_w',
    'delta_v_lf_vs_signed', 'delta_w_lf_vs_signed', 'delta_v_lf_tr_signed', 'delta_w_lf_tr_signed',
    'delta_v_vs_tr_signed', 'delta_w_vs_tr_signed',
]

PROJECTED_FEATURES = [
    'controller_alignment_with_terminal_error', 'controller_alignment_with_yaw_correction',
    'lf_vs_yaw_correction_direction', 'tr_vs_lf_correction_magnitude_ratio',
    'vs_vs_lf_payload_frame_correction_ratio', 'does_controller_reduce_payload_yaw_error_proxy',
    'does_controller_reduce_terminal_lateral_error_proxy',
]

SUBPHASE_FEATURES = [
    'is_pre_terminal', 'is_terminal_entry', 'is_terminal_correction', 'is_terminal_dwell',
    'terminal_zone_steps_normalized', 'distance_to_terminal_entry', 'distance_since_terminal_entry',
]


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


def _key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row.get('candidate_id', 'unknown')), int(_to_float(row.get('seed', 0)))


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (str(r.get('candidate_id', '')), int(_to_float(r.get('seed', 0))), int(_to_float(r.get('option_step', r.get('step', 0))))))


def _row_value(row: dict[str, Any], field: str) -> float:
    aliases = {
        'payload_yaw_error': ('payload_yaw_error', 'terminal_yaw_error', 'terminal_yaw_residual_mean'),
        'payload_yaw_rate_proxy': ('payload_yaw_rate_proxy', 'force_rate'),
        'terminal_lateral_error': ('terminal_lateral_error', 'terminal_lateral_residual_mean'),
        'terminal_yaw_error': ('terminal_yaw_error', 'terminal_yaw_residual_mean'),
        'terminal_residual_norm': ('terminal_residual_norm', 'terminal_residual_norm_mean'),
        'support_error_mean': ('support_error_mean', 'mean_support_error'),
        'support_error_max': ('support_error_max', 'max_support_error'),
        'relative_offset_error': ('relative_offset_error', 'terminal_relative_offset_error_mean'),
        'payload_frame_distortion': ('payload_frame_distortion', 'terminal_payload_frame_distortion_mean'),
        'force_imbalance': ('force_imbalance', 'terminal_force_imbalance_mean'),
        'force_rate': ('force_rate', 'terminal_force_rate_max'),
        'current_cmd_v': ('current_cmd_v', 'mean_final_cmd_v', 'mean_cmd_v'),
        'current_cmd_w': ('current_cmd_w', 'mean_final_cmd_w', 'mean_cmd_w'),
    }
    for key in aliases.get(field, (field,)):
        if key in row:
            return _to_float(row.get(key))
    return 0.0


def compute_history_window_features(rows: list[dict[str, Any]], window_steps: int = 5) -> list[dict[str, Any]]:
    out = [dict(row) for row in _sort_rows(rows)]
    buffers: dict[tuple[str, int], dict[str, deque[float]]] = defaultdict(lambda: {field: deque(maxlen=int(window_steps)) for field in HISTORY_BASE_FIELDS})
    for row in out:
        key = _key(row)
        for field in HISTORY_BASE_FIELDS:
            value = _row_value(row, field)
            buf = buffers[key][field]
            prev = buf[-1] if buf else value
            buf.append(value)
            arr = np.asarray(list(buf), dtype=np.float64)
            row[f'{field}_w{window_steps}_current'] = float(value)
            row[f'{field}_w{window_steps}_mean'] = float(np.mean(arr))
            row[f'{field}_w{window_steps}_std'] = float(np.std(arr))
            row[f'{field}_w{window_steps}_max'] = float(np.max(arr))
            row[f'{field}_w{window_steps}_delta'] = float(value - (arr[0] if arr.size else value))
            row[f'{field}_w{window_steps}_slope'] = float((value - prev) / max(1, arr.size - 1))
    return out


def add_all_history_windows(rows: list[dict[str, Any]], windows: Iterable[int] = WINDOWS) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    for window in windows:
        out = compute_history_window_features(out, int(window))
    return out


def compute_controller_disagreement_direction_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    for row in out:
        dv_lf_vs = _to_float(row.get('delta_v_lf_vs'))
        dw_lf_vs = _to_float(row.get('delta_w_lf_vs'))
        dv_lf_tr = _to_float(row.get('delta_v_lf_tr'))
        dw_lf_tr = _to_float(row.get('delta_w_lf_tr'))
        dv_vs_tr = _to_float(row.get('delta_v_vs_tr'))
        dw_vs_tr = _to_float(row.get('delta_w_vs_tr'))
        row['delta_v_lf_vs_signed'] = dv_lf_vs
        row['delta_w_lf_vs_signed'] = dw_lf_vs
        row['delta_v_lf_tr_signed'] = dv_lf_tr
        row['delta_w_lf_tr_signed'] = dw_lf_tr
        row['delta_v_vs_tr_signed'] = dv_vs_tr
        row['delta_w_vs_tr_signed'] = dw_vs_tr
        row['sign_disagreement_omega_lf_vs'] = 1.0 if np.sign(dw_lf_vs) != 0 else 0.0
        row['sign_disagreement_omega_lf_tr'] = 1.0 if np.sign(dw_lf_tr) != 0 else 0.0
        row['sign_disagreement_omega_vs_tr'] = 1.0 if np.sign(dw_vs_tr) != 0 else 0.0
        row['sign_disagreement_velocity_lf_vs'] = 1.0 if np.sign(dv_lf_vs) != 0 else 0.0
        row['sign_disagreement_velocity_lf_tr'] = 1.0 if np.sign(dv_lf_tr) != 0 else 0.0
        row['sign_disagreement_velocity_vs_tr'] = 1.0 if np.sign(dv_vs_tr) != 0 else 0.0
        row['mean_abs_delta_v'] = float(np.mean([abs(dv_lf_vs), abs(dv_lf_tr), abs(dv_vs_tr)]))
        row['mean_abs_delta_w'] = float(np.mean([abs(dw_lf_vs), abs(dw_lf_tr), abs(dw_vs_tr)]))
        row['max_abs_delta_v'] = float(np.max([abs(dv_lf_vs), abs(dv_lf_tr), abs(dv_vs_tr)]))
        row['max_abs_delta_w'] = float(np.max([abs(dw_lf_vs), abs(dw_lf_tr), abs(dw_vs_tr)]))
    return out


def compute_terminal_projected_correction_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    for row in out:
        yaw = _row_value(row, 'terminal_yaw_error') or _row_value(row, 'payload_yaw_error')
        lat = _row_value(row, 'terminal_lateral_error')
        cmd_w = _row_value(row, 'current_cmd_w')
        cmd_v = _row_value(row, 'current_cmd_v')
        dv_lf_vs = _to_float(row.get('delta_v_lf_vs'))
        dw_lf_vs = _to_float(row.get('delta_w_lf_vs'))
        dv_lf_tr = _to_float(row.get('delta_v_lf_tr'))
        dw_lf_tr = _to_float(row.get('delta_w_lf_tr'))
        denom = abs(cmd_w) + 1e-6
        row['controller_alignment_with_yaw_correction'] = float(-np.sign(yaw) * np.sign(cmd_w)) if abs(yaw) > 1e-9 and abs(cmd_w) > 1e-9 else 0.0
        row['controller_alignment_with_terminal_error'] = float(-np.sign(lat) * np.sign(cmd_v)) if abs(lat) > 1e-9 and abs(cmd_v) > 1e-9 else 0.0
        row['lf_vs_yaw_correction_direction'] = float(-np.sign(yaw) * np.sign(dw_lf_vs)) if abs(yaw) > 1e-9 and abs(dw_lf_vs) > 1e-9 else 0.0
        row['tr_vs_lf_correction_magnitude_ratio'] = float(abs(dw_lf_tr) / denom)
        row['vs_vs_lf_payload_frame_correction_ratio'] = float((abs(dv_lf_vs) + abs(dw_lf_vs)) / (abs(cmd_v) + abs(cmd_w) + 1e-6))
        row['does_controller_reduce_payload_yaw_error_proxy'] = 1.0 if row['controller_alignment_with_yaw_correction'] > 0 else 0.0
        row['does_controller_reduce_terminal_lateral_error_proxy'] = 1.0 if row['controller_alignment_with_terminal_error'] > 0 else 0.0
    return out


def add_terminal_subphase_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [dict(row) for row in rows]
    for row in out:
        progress = _to_float(row.get('progress'))
        is_terminal = bool(str(row.get('is_terminal_zone')).lower() in {'true', '1'}) or 'terminal' in str(row.get('phase', '')).lower()
        residual = _row_value(row, 'terminal_residual_norm')
        dwell = _to_float(row.get('terminal_dwell_violation_count_so_far'))
        if not is_terminal:
            sub = 'pre_terminal'
        elif residual > 0.35:
            sub = 'terminal_entry'
        elif dwell > 0:
            sub = 'terminal_dwell'
        elif residual > 0.05:
            sub = 'terminal_correction'
        else:
            sub = 'post_quality'
        for key in ('is_pre_terminal', 'is_terminal_entry', 'is_terminal_correction', 'is_terminal_dwell'):
            row[key] = 0.0
        if sub == 'pre_terminal': row['is_pre_terminal'] = 1.0
        if sub == 'terminal_entry': row['is_terminal_entry'] = 1.0
        if sub == 'terminal_correction': row['is_terminal_correction'] = 1.0
        if sub == 'terminal_dwell': row['is_terminal_dwell'] = 1.0
        row['terminal_subphase'] = sub
        row['terminal_zone_steps_normalized'] = _to_float(row.get('terminal_zone_steps_scaled', row.get('terminal_zone_visit_rate', 0.0)))
        row['distance_to_terminal_entry'] = max(0.0, 0.6 - progress)
        row['distance_since_terminal_entry'] = max(0.0, progress - 0.6)
    return out


def enrich_repaired_features(rows: list[dict[str, Any]], *, add_history: bool = True, add_direction: bool = True, add_projection: bool = True) -> list[dict[str, Any]]:
    out = add_terminal_subphase_features(rows)
    if add_history:
        out = add_all_history_windows(out)
    if add_direction:
        out = compute_controller_disagreement_direction_features(out)
    if add_projection:
        out = compute_terminal_projected_correction_features(out)
    return out


def _history_cols(windows: Iterable[int] = WINDOWS) -> list[str]:
    return [f'{field}_w{window}_{stat}' for window in windows for field in HISTORY_BASE_FIELDS for stat in STATS]


def repaired_feature_columns(feature_variant: str = 'history_direction_projection') -> list[str]:
    base = get_feature_columns(['progress_phase', 'geometry', 'terminal', 'force', 'controller_disagreement', 'smoothness'])
    if feature_variant in {'original', 'current'}:
        cols = base
    elif feature_variant == 'history':
        cols = base + _history_cols()
    elif feature_variant == 'history_direction':
        cols = base + _history_cols() + DIRECTION_FEATURES + SUBPHASE_FEATURES
    elif feature_variant == 'history_direction_projection':
        cols = base + _history_cols() + DIRECTION_FEATURES + PROJECTED_FEATURES + SUBPHASE_FEATURES
    else:
        raise KeyError(f'unknown repaired feature variant {feature_variant!r}')
    leaked = sorted(set(cols) & set(forbidden_leakage_features()))
    if leaked:
        raise ValueError(f'feature variant contains leakage fields: {leaked}')
    return cols


def build_repaired_feature_matrix(rows: list[dict[str, Any]], feature_variant: str = 'history_direction_projection') -> tuple[np.ndarray, list[str]]:
    enriched = enrich_repaired_features(rows, add_history=feature_variant != 'original', add_direction='direction' in feature_variant, add_projection='projection' in feature_variant)
    cols = repaired_feature_columns(feature_variant)
    return build_feature_matrix(enriched, cols)
