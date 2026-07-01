"""Diagnostic controller-cost feature and target utilities.

This module builds offline supervised targets for LF / VS / TunedResidual cost
ranking. It never runs a controller in closed loop and excludes all oracle loss
or future outcome fields from features.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

CONTROLLERS = ('LF', 'VS', 'TR')
TEMPERATURES = (0.05, 0.10, 0.20, 0.50, 1.00)

PROJECTED_COST_FEATURES = [
    'LF_projected_yaw_reduction_proxy', 'VS_projected_yaw_reduction_proxy', 'TR_projected_yaw_reduction_proxy',
    'LF_projected_lateral_reduction_proxy', 'VS_projected_lateral_reduction_proxy', 'TR_projected_lateral_reduction_proxy',
    'LF_projected_force_rate_proxy', 'VS_projected_force_rate_proxy', 'TR_projected_force_rate_proxy',
    'LF_projected_correction_effort_proxy', 'VS_projected_correction_effort_proxy', 'TR_projected_correction_effort_proxy',
    'LF_vs_VS_projected_yaw_advantage', 'LF_vs_TR_projected_yaw_advantage', 'VS_vs_TR_projected_yaw_advantage',
    'LF_vs_VS_projected_force_advantage', 'LF_vs_TR_projected_force_advantage', 'VS_vs_TR_projected_force_advantage',
    'LF_vs_VS_projected_effort_advantage', 'LF_vs_TR_projected_effort_advantage', 'VS_vs_TR_projected_effort_advantage',
]


def cost_forbidden_leakage_features() -> list[str]:
    return [
        'loss_LF', 'loss_VS', 'loss_TR', 'loss_LF_raw', 'loss_VS_raw', 'loss_TR_raw',
        'loss_LF_norm', 'loss_VS_norm', 'loss_TR_norm', 'oracle_label', 'label',
        'future_terminal_residual', 'future_force_rate', 'future_success', 'future_oracle_gain',
        'regret', 'target_soft_label', 'soft_LF', 'soft_VS', 'soft_TR',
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


def _row_value(row: dict[str, Any], *names: str) -> float:
    for name in names:
        if name in row:
            return _to_float(row.get(name))
    return 0.0


def build_cost_targets(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    raw = np.asarray([[_to_float(r.get('loss_LF')), _to_float(r.get('loss_VS')), _to_float(r.get('loss_TR'))] for r in rows], dtype=np.float32)
    minv = raw.min(axis=1, keepdims=True)
    span = raw.max(axis=1, keepdims=True) - minv
    norm = np.where(span > 1e-8, (raw - minv) / np.maximum(span, 1e-8), 0.0).astype(np.float32)
    order = np.argsort(raw, axis=1)
    best = order[:, 0].astype(np.int64)
    second = order[:, 1].astype(np.int64)
    margins = raw[np.arange(len(raw)), second] - raw[np.arange(len(raw)), best]
    positive = margins[margins > 1e-8]
    tie_threshold = float(np.percentile(positive, 10)) if positive.size else 1e-6
    near_tie = margins <= tie_threshold
    return {
        'loss_raw': raw,
        'loss_norm': norm,
        'best_controller': best,
        'second_controller': second,
        'loss_margin_best_second': margins.astype(np.float32),
        'tie_threshold': np.asarray(tie_threshold, dtype=np.float32),
        'near_tie_flag': near_tie.astype(bool),
    }


def build_pairwise_targets(loss_raw: np.ndarray, tie_threshold: float | None = None) -> dict[str, np.ndarray]:
    loss = np.asarray(loss_raw, dtype=np.float32)
    margins = np.stack([
        loss[:, 1] - loss[:, 0],  # positive means LF better than VS
        loss[:, 2] - loss[:, 0],  # positive means LF better than TR
        loss[:, 2] - loss[:, 1],  # positive means VS better than TR
    ], axis=1).astype(np.float32)
    labels = (margins > 0).astype(np.float32)
    abs_m = np.abs(margins).reshape(-1)
    positive = abs_m[abs_m > 1e-8]
    thr = float(tie_threshold) if tie_threshold is not None else (float(np.percentile(positive, 10)) if positive.size else 1e-6)
    non_tie = np.abs(margins) >= thr
    return {
        'pairwise_labels': labels,
        'pairwise_margins': margins,
        'pairwise_tie_threshold': np.asarray(thr, dtype=np.float32),
        'pairwise_non_tie_mask': non_tie.astype(bool),
    }


def build_soft_labels(loss_norm: np.ndarray, temperatures: Iterable[float] = TEMPERATURES) -> dict[str, np.ndarray]:
    losses = np.asarray(loss_norm, dtype=np.float32)
    temps = np.asarray(list(temperatures), dtype=np.float32)
    soft = []
    entropy = []
    for temp in temps:
        logits = -losses / max(float(temp), 1e-6)
        logits = logits - logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob = prob / np.maximum(prob.sum(axis=1, keepdims=True), 1e-8)
        soft.append(prob.astype(np.float32))
        entropy.append((-prob * np.log(np.maximum(prob, 1e-8))).sum(axis=1))
    arr = np.stack(soft, axis=1)
    ent = np.stack(entropy, axis=1).astype(np.float32)
    return {
        'temperatures': temps,
        'soft_labels': arr,
        'soft_entropy': ent,
        'soft_top1': np.argmax(arr, axis=2).astype(np.int64),
        'soft_top2': np.argsort(-arr, axis=2)[:, :, :2].astype(np.int64),
    }


def _controller_outputs(row: dict[str, Any]) -> dict[str, tuple[float, float]]:
    lf_v = _row_value(row, 'current_cmd_v', 'mean_final_cmd_v', 'mean_cmd_v')
    lf_w = _row_value(row, 'current_cmd_w', 'mean_final_cmd_w', 'mean_cmd_w')
    vs_v = lf_v + _row_value(row, 'delta_v_lf_vs')
    vs_w = lf_w + _row_value(row, 'delta_w_lf_vs')
    tr_v = lf_v + _row_value(row, 'delta_v_lf_tr')
    tr_w = lf_w + _row_value(row, 'delta_w_lf_tr')
    return {'LF': (lf_v, lf_w), 'VS': (vs_v, vs_w), 'TR': (tr_v, tr_w)}


def add_controller_projected_cost_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        r = dict(row)
        yaw = _row_value(r, 'terminal_yaw_error', 'payload_yaw_error', 'terminal_payload_yaw_residual_mean')
        lat = _row_value(r, 'terminal_lateral_error', 'terminal_lateral_residual_mean')
        force = abs(_row_value(r, 'force_imbalance', 'terminal_force_imbalance_mean'))
        force_rate = abs(_row_value(r, 'force_rate', 'terminal_force_rate_max'))
        outputs = _controller_outputs(r)
        yaw_scores: dict[str, float] = {}
        lateral_scores: dict[str, float] = {}
        force_costs: dict[str, float] = {}
        effort_costs: dict[str, float] = {}
        for name, (v, w) in outputs.items():
            yaw_scores[name] = float(-np.sign(yaw) * w) if abs(yaw) > 1e-9 else 0.0
            lateral_scores[name] = float(-np.sign(lat) * v) if abs(lat) > 1e-9 else 0.0
            force_costs[name] = float(abs(w) * (1.0 + force_rate) + 0.25 * abs(v) * force)
            effort_costs[name] = float(abs(v) + abs(w))
            r[f'{name}_projected_yaw_reduction_proxy'] = yaw_scores[name]
            r[f'{name}_projected_lateral_reduction_proxy'] = lateral_scores[name]
            r[f'{name}_projected_force_rate_proxy'] = force_costs[name]
            r[f'{name}_projected_correction_effort_proxy'] = effort_costs[name]
        for a, b in [('LF', 'VS'), ('LF', 'TR'), ('VS', 'TR')]:
            r[f'{a}_vs_{b}_projected_yaw_advantage'] = yaw_scores[a] - yaw_scores[b]
            r[f'{a}_vs_{b}_projected_force_advantage'] = force_costs[b] - force_costs[a]
            r[f'{a}_vs_{b}_projected_effort_advantage'] = effort_costs[b] - effort_costs[a]
        out.append(r)
    return out


def cost_feature_columns() -> list[str]:
    return list(PROJECTED_COST_FEATURES)


def build_controller_cost_feature_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    enriched = add_controller_projected_cost_features(rows)
    cols = cost_feature_columns()
    leaked = sorted(set(cols) & set(cost_forbidden_leakage_features()))
    if leaked:
        raise ValueError(f'leaking controller-cost feature columns: {leaked}')
    X = np.asarray([[_row_value(row, col) for col in cols] for row in enriched], dtype=np.float32)
    X[~np.isfinite(X)] = 0.0
    return X, cols
