"""Terminal-entry repair helpers for calibrated balanced-profile audits.

The utilities in this module are evaluation-only. They make terminal entry easier
for diagnostic boundary candidates while preserving terminal quality thresholds,
global abort thresholds, controller behavior, action spaces, and slide-action
status.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np

from envs.custom_env.wing_scenario_families import ScenarioCandidate
from envs.custom_env.wing_terminal_quality import compute_terminal_gap_summary
from envs.custom_env.wing_lf_dominance_breaking import compute_dominance_gap_summary

TERMINAL_ENTRY_REPAIR_FAMILIES = (
    'terminal_entry_repair_family',
    'terminal_entry_stabilized_force_family',
)


def terminal_entry_repair_defaults() -> dict[str, Any]:
    return {
        'diagnostic_only': True,
        'slide_include_in_action': False,
        'min_turn_angle_deg': 3.0,
        'max_turn_angle_deg': 6.0,
        'entry_progress_shift_options': (0.03, 0.05),
        'entry_gate_scale_options': (1.15, 1.30),
        'quality_metric_preserved': True,
    }


def _safe_id(text: str) -> str:
    return text.replace('.', 'p').replace('-', 'm').replace(' ', '_')


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _value(row: dict[str, Any], keys: Iterable[str] | str, default: float = 0.0) -> float:
    if isinstance(keys, str):
        keys = (keys,)
    for key in keys:
        if key in row:
            value = _float(row.get(key), float('nan'))
            if np.isfinite(value):
                return value
    return float(default)


def _finite_mean(values: Iterable[Any], default: float = 0.0) -> float:
    vals: list[float] = []
    for value in values:
        f = _float(value, float('nan'))
        if np.isfinite(f):
            vals.append(f)
    return float(np.mean(vals)) if vals else float(default)


def _finite_max(values: Iterable[Any], default: float = 0.0) -> float:
    vals: list[float] = []
    for value in values:
        f = _float(value, float('nan'))
        if np.isfinite(f):
            vals.append(f)
    return float(np.max(vals)) if vals else float(default)


def _bounded_turn_angle(params: dict[str, Any]) -> float:
    return float(min(6.0, max(3.0, _float(params.get('turn_angle_deg'), 4.0))))


def _base_params(base: ScenarioCandidate, family: str, variant_index: int) -> dict[str, Any]:
    params = dict(base.params)
    params.update({
        'source_candidate_id': base.candidate_id,
        'source_family': base.family,
        'turn_angle_deg': _bounded_turn_angle(params),
        'terminal_entry_repair_family': family,
        'diagnostic_only': True,
        'slide_include_in_action': False,
        'profile_name': 'combined_terminal_force_balanced_024',
        'variant_index': int(variant_index),
    })
    return params


def _repair_variant(base: ScenarioCandidate, idx: int, *, family: str, shift: float, yaw_scale: float, lat_scale: float, speed_scale: float, dwell: int, quality_level: str) -> ScenarioCandidate:
    params = _base_params(base, family, idx)
    params.update({
        'pre_terminal_stabilization_length': 'extra_long' if shift >= 0.05 else 'long',
        'terminal_entry_gate_level': 'loose_plus' if max(yaw_scale, lat_scale, speed_scale) > 1.15 else 'loose',
        'terminal_entry_progress_shift': float(shift),
        'terminal_yaw_target_mode': 'gradual' if idx % 2 == 0 else 'staged',
        'terminal_entry_yaw_gate_scale': float(yaw_scale),
        'terminal_entry_lateral_gate_scale': float(lat_scale),
        'terminal_entry_speed_gate_scale': float(speed_scale),
        'terminal_quality_level': quality_level,
        'terminal_dwell_required_steps': int(dwell),
    })
    scenario = base.scenario
    entry = max(0.35, min(0.70, scenario.terminal_entry_ratio() - float(shift)))
    precision_start = entry
    # Entry tolerances are intentionally relaxed, while quality thresholds below
    # remain at least as strict as the base candidate. Terminal speed is reduced
    # after entry to increase terminal-zone coverage without changing global
    # abort thresholds or final quality metrics.
    lateral_gate = scenario.terminal_lateral_tolerance_m * float(lat_scale)
    yaw_gate = scenario.terminal_yaw_tolerance_rad * float(yaw_scale)
    quality_lat = scenario.terminal_quality_lateral_threshold_m
    quality_yaw = scenario.terminal_quality_yaw_threshold_rad
    if quality_level == 'strict':
        quality_lat = min(quality_lat, 0.045)
        quality_yaw = min(quality_yaw, 0.09)
    quality_speed = scenario.terminal_quality_speed_threshold_mps
    speed_reduction = 0.78 if family == 'terminal_entry_stabilized_force_family' else 0.84
    terminal_speed_scale = max(0.55, min(1.0, scenario.terminal_speed_scale * speed_reduction))
    params['terminal_approach_speed_entry_limit'] = terminal_speed_scale
    settle = max(scenario.settle_steps_after_path_finished, 100 + int(dwell))
    max_steps = (scenario.max_steps or 500) + max(30, int(dwell))
    if family == 'terminal_entry_stabilized_force_family':
        terminal_force_gain = max(scenario.terminal_force_gain_n, 12.0 * 0.50)
        yaw_force_gain = max(scenario.yaw_correction_force_gain_n, 4.0 * 0.75)
        support_lag_gain = max(scenario.support_lag_force_gain_n, 12.0 * 0.75)
        cap = max(scenario.force_component_cap_n, 4.0)
        params.update({
            'terminal_force_scale': 0.50,
            'terminal_yaw_correction_force_scale': 0.75,
            'terminal_force_rate_scale': 0.75,
            'terminal_support_lag_force_scale': 0.75,
            'force_component_cap_n': cap,
        })
    else:
        terminal_force_gain = max(scenario.terminal_force_gain_n, 12.0 * 0.25)
        yaw_force_gain = max(scenario.yaw_correction_force_gain_n, 4.0 * 0.50)
        support_lag_gain = max(scenario.support_lag_force_gain_n, 12.0 * 0.50)
        cap = max(scenario.force_component_cap_n, 3.0)
        params.update({
            'terminal_force_scale': 0.25,
            'terminal_yaw_correction_force_scale': 0.50,
            'terminal_force_rate_scale': 0.50,
            'terminal_support_lag_force_scale': 0.50,
            'force_component_cap_n': cap,
        })
    name = _safe_id(f'terminal_entry_{family}_{base.candidate_id}_{idx:03d}')
    repaired = replace(
        scenario,
        name=name,
        terminal=True,
        diagnostic_only=True,
        diagnostic_force_coupling=True,
        terminal_entry_progress=entry,
        terminal_precision_start=precision_start,
        terminal_speed_scale=terminal_speed_scale,
        terminal_lateral_tolerance_m=lateral_gate,
        terminal_yaw_tolerance_rad=yaw_gate,
        terminal_dwell_steps=max(int(dwell), scenario.terminal_dwell_steps, 10),
        terminal_quality_lateral_threshold_m=quality_lat,
        terminal_quality_yaw_threshold_rad=quality_yaw,
        terminal_quality_speed_threshold_mps=quality_speed,
        max_steps=max_steps,
        settle_steps_after_path_finished=settle,
        terminal_force_gain_n=terminal_force_gain,
        yaw_correction_force_gain_n=yaw_force_gain,
        support_lag_force_gain_n=support_lag_gain,
        force_component_cap_n=cap,
    )
    return ScenarioCandidate(name, family, params, repaired)


def derive_terminal_entry_repair_variants(base_candidates: list[ScenarioCandidate], *, max_variants: int = 12) -> list[ScenarioCandidate]:
    """Derive a bounded set of entry-repair variants from prior candidates."""
    specs = [
        ('terminal_entry_repair_family', 0.03, 1.15, 1.15, 1.15, 10, 'medium'),
        ('terminal_entry_stabilized_force_family', 0.03, 1.15, 1.15, 1.15, 10, 'medium'),
        ('terminal_entry_repair_family', 0.05, 1.30, 1.15, 1.30, 20, 'medium'),
        ('terminal_entry_stabilized_force_family', 0.05, 1.30, 1.15, 1.30, 20, 'strict'),
    ]
    variants: list[ScenarioCandidate] = []
    for base in base_candidates:
        for local_idx, spec in enumerate(specs):
            variants.append(_repair_variant(base, len(variants), family=spec[0], shift=spec[1], yaw_scale=spec[2], lat_scale=spec[3], speed_scale=spec[4], dwell=spec[5], quality_level=spec[6]))
            if len(variants) >= int(max_variants):
                return variants[: int(max_variants)]
    return variants[: int(max_variants)]


def compute_terminal_entry_gate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    terminal_gaps = compute_terminal_gap_summary(rows) if rows else {}
    dominance_gaps = compute_dominance_gap_summary(rows) if rows else {}
    summary: dict[str, Any] = {
        'candidate_id': str(rows[0].get('candidate_id', rows[0].get('scenario', 'unknown'))) if rows else 'unknown',
        'terminal_entry_rate': _finite_mean(_value(row, 'terminal_entry_rate', float(row.get('terminal_entered', False))) for row in rows),
        'terminal_zone_steps': _finite_mean(_value(row, ('terminal_zone_steps_mean', 'terminal_zone_steps'), 0.0) for row in rows),
        'terminal_zone_visit_rate': _finite_mean(_value(row, ('terminal_zone_visit_rate',), 0.0) for row in rows),
        'yaw_abort_rate': _finite_mean(_value(row, 'yaw_abort_rate', 1.0 if str(row.get('done_reason', '')) == 'yaw_error_abort' else 0.0) for row in rows),
        'support_abort_rate': _finite_mean(_value(row, 'support_abort_rate', 1.0 if str(row.get('done_reason', '')) == 'support_error_abort' else 0.0) for row in rows),
        'force_overload_abort_rate': _finite_mean(_value(row, 'force_overload_abort_rate', 1.0 if str(row.get('done_reason', '')) == 'force_overload_abort' else 0.0) for row in rows),
        'success_rate': _finite_mean(_value(row, 'success_rate', 1.0 if str(row.get('success', '')).lower() in {'true', '1'} or row.get('success') is True else 0.0) for row in rows),
        'final_progress_mean': _finite_mean(_value(row, ('final_progress', 'path_progress'), 0.0) for row in rows),
        'path_finished_ratio': _finite_mean(_value(row, ('path_finished_ratio',), 0.0) for row in rows),
        'selected_LF_ratio': _finite_mean(_value(row, 'selected_LF_ratio', 1.0) for row in rows),
        'selected_VS_ratio': _finite_mean(_value(row, 'selected_VS_ratio', 0.0) for row in rows),
        'selected_TunedResidual_ratio': _finite_mean(_value(row, 'selected_TunedResidual_ratio', 0.0) for row in rows),
        'oracle_gain_vs_best_single': _finite_max(_value(row, 'oracle_gain_vs_best_single', 0.0) for row in rows),
        'oracle_gain_vs_LF': _finite_max(_value(row, 'oracle_gain_vs_LF', 0.0) for row in rows),
        'oracle_gain_vs_VS': _finite_max(_value(row, 'oracle_gain_vs_VS', 0.0) for row in rows),
        'oracle_gain_vs_TunedResidual': _finite_max(_value(row, 'oracle_gain_vs_TunedResidual', 0.0) for row in rows),
        'tradeoff_index': int(round(_finite_max(_value(row, 'tradeoff_index', 0.0) for row in rows))),
        'method_rank_variance': _finite_max(_value(row, 'method_rank_variance', 0.0) for row in rows),
        'best_single_method': str(rows[0].get('best_single_method', '')) if rows else '',
    }
    existing_terminal_gap = _finite_max(_value(row, 'terminal_gap', 0.0) for row in rows)
    existing_terminal_force_gap = _finite_max(_value(row, 'terminal_force_gap', 0.0) for row in rows)
    existing_terminal_force_rate_gap = _finite_max(_value(row, 'terminal_force_rate_gap', 0.0) for row in rows)
    existing_dwell_gap = _finite_max(_value(row, ('dwell_gap', 'dwell_stability_gap'), 0.0) for row in rows)
    existing_effort_gap = _finite_max(_value(row, ('correction_effort_gap', 'terminal_effort_gap'), 0.0) for row in rows)
    summary.update(terminal_gaps)
    summary.update(dominance_gaps)
    summary['terminal_gap'] = max(float(summary.get('terminal_gap', 0.0)), existing_terminal_gap)
    summary['terminal_force_gap'] = max(float(summary.get('terminal_force_gap', 0.0)), existing_terminal_force_gap)
    summary['terminal_force_rate_gap'] = max(float(summary.get('terminal_force_rate_gap', 0.0)), existing_terminal_force_rate_gap)
    summary['dwell_gap'] = max(float(summary.get('dwell_stability_gap', 0.0)), existing_dwell_gap)
    summary['correction_effort_gap'] = max(float(summary.get('terminal_effort_gap', 0.0)), existing_effort_gap)
    return {key: (float(value) if isinstance(value, np.floating) else value) for key, value in summary.items()}


def classify_terminal_entry_repair_candidate(summary: dict[str, Any]) -> str:
    entry = _float(summary.get('terminal_entry_rate'), 0.0)
    lf_ratio = _float(summary.get('selected_LF_ratio'), 1.0)
    non_lf = _float(summary.get('selected_VS_ratio'), 0.0) + _float(summary.get('selected_TunedResidual_ratio'), 0.0)
    gain = _float(summary.get('oracle_gain_vs_best_single'), 0.0)
    tradeoff = int(round(_float(summary.get('tradeoff_index'), 0.0)))
    terminal_gap = _float(summary.get('terminal_gap'), 0.0)
    force_gap = _float(summary.get('terminal_force_gap'), 0.0)
    if entry < 0.5:
        return 'Reject_NoTerminalEntry'
    if lf_ratio >= 1.0 - 1e-12 or gain <= 0.0:
        if entry >= 0.6:
            return 'Feasible_EntryOnly'
        return 'Reject_ProfileBreakLost'
    if entry >= 0.7 and lf_ratio <= 0.75 and non_lf >= 0.25 and gain > 0.03 and tradeoff >= 3:
        return 'Candidate_ProfileBreak_Strong'
    if entry >= 0.6 and lf_ratio < 0.9 and non_lf > 0.1 and gain > 0.0 and tradeoff >= 2 and terminal_gap > 0.0 and force_gap > 0.0:
        return 'Candidate_ProfileBreak_Go'
    if entry >= 0.6:
        return 'Feasible_EntryOnly'
    if lf_ratio < 0.9 and gain > 0.0:
        return 'Feasible_ProfileBreak_NeedsEntry'
    return 'Reject_ProfileBreakLost'


__all__ = [
    'TERMINAL_ENTRY_REPAIR_FAMILIES',
    'classify_terminal_entry_repair_candidate',
    'compute_terminal_entry_gate_summary',
    'derive_terminal_entry_repair_variants',
    'terminal_entry_repair_defaults',
]
