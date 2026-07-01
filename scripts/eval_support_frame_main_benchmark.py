#!/usr/bin/env python3
"""Evaluate main benchmark execution for support-frame residual modifier."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

NO_RL_OR_MAPPO_TRAINING = True
NO_ROS2_OR_CMD_VEL = True
NO_SLIDE_ACTION = True
PRED = 'LF_plus_predicted_support_frame_residual'
ORACLE = 'LF_plus_oracle_support_frame_residual'
PER_AGENT = 'LF_plus_per_agent_pose_yaw_residual'
LF = 'LF_baseline'
TR = 'TunedTinyResidual'
VS = 'VirtualStructure'
PRIMARY_CONFIG = 'support_frame_earlier_activation'


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark-dir', required=True)
    p.add_argument('--protocol-dir', required=False)
    p.add_argument('--target-dir', required=False)
    p.add_argument('--regression-dir', required=False)
    p.add_argument('--output-dir', required=True)
    return p.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _row(rows: list[dict[str, Any]], method: str, config: str = PRIMARY_CONFIG) -> dict[str, Any]:
    return next((row for row in rows if row.get('method') == method and row.get('config_id') == config), {})


def _delta(row: dict[str, Any], base: dict[str, Any], metric: str) -> float:
    return _f(row.get(metric)) - _f(base.get(metric))


def _rel_reduction(row: dict[str, Any], base: dict[str, Any], metric: str) -> float:
    return -_delta(row, base, metric) / max(1e-12, abs(_f(base.get(metric))))


def _safety(row: dict[str, Any], base: dict[str, Any]) -> bool:
    return bool(row and _f(row.get('abort_rate')) <= _f(base.get('abort_rate')) + 1e-9 and _f(row.get('support_abort_rate')) <= _f(base.get('support_abort_rate')) + 1e-9 and _f(row.get('force_overload_abort_rate')) <= _f(base.get('force_overload_abort_rate')) + 1e-9 and _f(row.get('support_error_p95')) <= 1.05 * max(1e-12, _f(base.get('support_error_p95'))) and _f(row.get('force_imbalance_p95')) <= 1.05 * max(1e-12, _f(base.get('force_imbalance_p95'))) and _f(row.get('support_frame_distortion_proxy_p95')) <= 1.05 * max(1e-12, _f(base.get('support_frame_distortion_proxy_p95'))))


def _pose_gate(row: dict[str, Any], base: dict[str, Any]) -> bool:
    return bool(_rel_reduction(row, base, 'payload_yaw_error_integral') >= 0.05 or _rel_reduction(row, base, 'terminal_yaw_integral') >= 0.05 or _rel_reduction(row, base, 'terminal_residual_integral') >= 0.05 or _rel_reduction(row, base, 'pose_yaw_sensitive_score') >= 0.05)


def _support_gate(row: dict[str, Any], base: dict[str, Any]) -> bool:
    return bool(_f(row.get('support_frame_rotation_correct_rate')) >= 0.70 and _delta(row, base, 'support_frame_distortion_proxy_p95') <= 0.05 * max(1e-12, _f(base.get('support_frame_distortion_proxy_p95'))))


def _force_gate(row: dict[str, Any], base: dict[str, Any]) -> bool:
    return bool(_f(row.get('terminal_force_rate_p95')) <= 1.05 * max(1e-12, _f(base.get('terminal_force_rate_p95'))) and _f(row.get('force_imbalance_p95')) <= 1.05 * max(1e-12, _f(base.get('force_imbalance_p95'))))


def _comparison(pred: dict[str, Any], other: dict[str, Any], label: str) -> dict[str, Any]:
    return {
        'comparison': label,
        'pose_yaw_sensitive_score_delta': _delta(pred, other, 'pose_yaw_sensitive_score'),
        'payload_yaw_error_integral_delta': _delta(pred, other, 'payload_yaw_error_integral'),
        'terminal_yaw_integral_delta': _delta(pred, other, 'terminal_yaw_integral'),
        'support_frame_rotation_correct_rate_delta': _delta(pred, other, 'support_frame_rotation_correct_rate'),
        'support_error_p95_delta': _delta(pred, other, 'support_error_p95'),
        'force_imbalance_p95_delta': _delta(pred, other, 'force_imbalance_p95'),
        'terminal_force_rate_p95_delta': _delta(pred, other, 'terminal_force_rate_p95'),
        'success_rate_delta': _delta(pred, other, 'success_rate'),
    }


def _candidate_summary(candidate_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = sorted({row.get('candidate_id') for row in candidate_rows if row.get('candidate_id')})
    detail: list[dict[str, Any]] = []
    for cid in candidates:
        pred = next((row for row in candidate_rows if row.get('candidate_id') == cid and row.get('method') == PRED and row.get('config_id') == PRIMARY_CONFIG), {})
        base = next((row for row in candidate_rows if row.get('candidate_id') == cid and row.get('method') == LF and row.get('config_id') == PRIMARY_CONFIG), {})
        if not pred or not base:
            continue
        safety = _safety(pred, base); pose = _pose_gate(pred, base); support = _support_gate(pred, base); force = _force_gate(pred, base)
        detail.append({
            'candidate_id': cid,
            'pose_yaw_sensitive_score_delta': _delta(pred, base, 'pose_yaw_sensitive_score'),
            'payload_yaw_error_integral_delta': _delta(pred, base, 'payload_yaw_error_integral'),
            'support_frame_rotation_correct_rate': _f(pred.get('support_frame_rotation_correct_rate')),
            'support_error_delta': _delta(pred, base, 'support_error_p95'),
            'force_imbalance_delta': _delta(pred, base, 'force_imbalance_p95'),
            'distortion_delta': _delta(pred, base, 'support_frame_distortion_proxy_p95'),
            'safety_pass': safety,
            'pose_yaw_improved': pose,
            'support_frame_improved': support,
            'force_tradeoff_pass': force,
            'candidate_pass': bool(safety and pose and support and force),
        })
    total = len(detail)
    summary = {
        'num_candidates_total': total,
        'num_candidates_safety_pass': sum(1 for row in detail if row['safety_pass']),
        'num_candidates_pose_yaw_improved': sum(1 for row in detail if row['pose_yaw_improved']),
        'num_candidates_support_frame_improved': sum(1 for row in detail if row['support_frame_improved']),
        'num_candidates_force_tradeoff_pass': sum(1 for row in detail if row['force_tradeoff_pass']),
        'candidate_pass_rate': sum(1 for row in detail if row['candidate_pass']) / total if total else 0.0,
        'positive_candidate_rate': sum(1 for row in detail if _f(row['pose_yaw_sensitive_score_delta']) < 0.0) / total if total else 0.0,
        'worst_candidate_pose_yaw_delta': max([_f(row['pose_yaw_sensitive_score_delta']) for row in detail], default=0.0),
        'worst_candidate_support_error_delta': max([_f(row['support_error_delta']) for row in detail], default=0.0),
        'worst_candidate_force_imbalance_delta': max([_f(row['force_imbalance_delta']) for row in detail], default=0.0),
        'worst_candidate_distortion_delta': max([_f(row['distortion_delta']) for row in detail], default=0.0),
    }
    summary['candidate_level_collapse_detected'] = 'YES' if summary['num_candidates_safety_pass'] < total or summary['worst_candidate_support_error_delta'] > 0.05 or summary['worst_candidate_force_imbalance_delta'] > 0.05 else 'NO'
    return detail, summary


def _episode_deltas(episode_rows: list[dict[str, Any]], comparison_method: str, metric: str, config: str = PRIMARY_CONFIG) -> list[float]:
    keys = sorted({(row.get('candidate_id'), row.get('episode_id')) for row in episode_rows if row.get('config_id') == config})
    deltas: list[float] = []
    for cid, ep in keys:
        pred = next((row for row in episode_rows if row.get('candidate_id') == cid and row.get('episode_id') == ep and row.get('method') == PRED and row.get('config_id') == config), None)
        other = next((row for row in episode_rows if row.get('candidate_id') == cid and row.get('episode_id') == ep and row.get('method') == comparison_method and row.get('config_id') == config), None)
        if pred and other:
            deltas.append(_delta(pred, other, metric))
    return deltas


def _stat_summary(episode_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for comp_method, label in [(LF, 'PredictedSupportFrame vs LF'), (PER_AGENT, 'PredictedSupportFrame vs PerAgentPoseYaw'), (TR, 'PredictedSupportFrame vs TunedTinyResidual'), (VS, 'PredictedSupportFrame vs VirtualStructure'), (ORACLE, 'PredictedSupportFrame vs OracleSupportFrame')]:
        for metric in ['pose_yaw_sensitive_score', 'payload_yaw_error_integral', 'terminal_yaw_integral']:
            arr = np.asarray(_episode_deltas(episode_rows, comp_method, metric), dtype=np.float64)
            if arr.size:
                mean = float(np.mean(arr)); med = float(np.median(arr)); p25 = float(np.percentile(arr, 25)); p75 = float(np.percentile(arr, 75))
                rng = np.random.default_rng(11)
                boots = [float(np.mean(rng.choice(arr, size=arr.size, replace=True))) for _ in range(1000)]
                ci_low = float(np.percentile(boots, 2.5)); ci_high = float(np.percentile(boots, 97.5))
                pos_ep = float(np.mean(arr < 0.0)); bootstrap_reduced = 'NO'
            else:
                mean = med = p25 = p75 = ci_low = ci_high = pos_ep = 0.0; bootstrap_reduced = 'not_available'
            rows.append({'comparison': label, 'metric': metric, 'mean_delta': mean, 'median_delta': med, 'p25_delta': p25, 'p75_delta': p75, 'bootstrap_ci_low': ci_low, 'bootstrap_ci_high': ci_high, 'positive_episode_rate': pos_ep, 'positive_candidate_rate': pos_ep, 'effect_direction_consistent': bool(pos_ep >= 0.67 and ci_high <= 0.0), 'bootstrap_reduced': bootstrap_reduced})
    return rows


def evaluate_main_benchmark(benchmark_dir: Path) -> dict[str, Any]:
    method_rows = _read_csv(benchmark_dir / 'main_benchmark_method_summary.csv')
    candidate_rows = _read_csv(benchmark_dir / 'main_benchmark_candidate_summary.csv')
    episode_rows = _read_csv(benchmark_dir / 'main_benchmark_episode_summary.csv')
    pred = _row(method_rows, PRED); lf = _row(method_rows, LF); oracle = _row(method_rows, ORACLE); per = _row(method_rows, PER_AGENT); tr = _row(method_rows, TR); vs = _row(method_rows, VS)
    completed = len([row for row in episode_rows if row.get('config_id') == PRIMARY_CONFIG])
    candidates = len({row.get('candidate_id') for row in episode_rows if row.get('config_id') == PRIMARY_CONFIG})
    episodes = len({row.get('episode_id') for row in episode_rows if row.get('config_id') == PRIMARY_CONFIG})
    methods = len({row.get('method') for row in episode_rows if row.get('config_id') == PRIMARY_CONFIG})
    nan = any(not np.isfinite(_f(row.get('pose_yaw_sensitive_score'))) for row in episode_rows)
    missing_outputs: list[str] = []
    required = ['main_benchmark_episode_summary.csv','main_benchmark_method_summary.csv','main_benchmark_candidate_summary.csv']
    for name in required:
        if not (benchmark_dir / name).exists():
            missing_outputs.append(name)
    execution_gate = bool(completed == 1080 and candidates == 6 and episodes == 30 and methods == 6 and not nan and not missing_outputs)
    safety_gate = _safety(pred, lf)
    support_gate = _support_gate(pred, lf)
    pose_gate = _pose_gate(pred, lf)
    baseline = {
        'vs_LF': 'PASS' if pose_gate and safety_gate else 'FAIL',
        'vs_per_agent_pose_yaw': 'PASS' if ((_delta(pred, per, 'pose_yaw_sensitive_score') < 0.0 or _delta(pred, per, 'support_frame_rotation_correct_rate') > 0.0) and _safety(pred, lf)) else 'FAIL',
        'vs_TunedTinyResidual': 'PASS' if ((_delta(pred, tr, 'pose_yaw_sensitive_score') < 0.0 or _delta(pred, tr, 'support_frame_rotation_correct_rate') > 0.0) and _safety(pred, lf)) else 'FAIL',
        'vs_VirtualStructure': 'PASS' if (_delta(pred, vs, 'pose_yaw_sensitive_score') < 0.0 and _delta(pred, vs, 'support_error_p95') <= 0.0 and _delta(pred, vs, 'force_imbalance_p95') <= 0.0) else 'FAIL',
    }
    baseline_gate = all(v == 'PASS' for v in baseline.values())
    oracle_effect = max(0.0, _rel_reduction(oracle, lf, 'pose_yaw_sensitive_score'))
    pred_effect = max(0.0, _rel_reduction(pred, lf, 'pose_yaw_sensitive_score'))
    transfer = pred_effect / max(1e-12, oracle_effect)
    trend = 'aligned' if pred_effect > 0 and oracle_effect > 0 else 'weak'
    oracle_gate = bool(trend == 'aligned' and transfer >= 0.5)
    cand_detail, cand_summary = _candidate_summary(candidate_rows)
    candidate_gate = bool(cand_summary['candidate_pass_rate'] >= 0.67 and cand_summary['positive_candidate_rate'] >= 0.67 and cand_summary['candidate_level_collapse_detected'] == 'NO')
    stats = _stat_summary(episode_rows)
    main_stat = next((row for row in stats if row['comparison'] == 'PredictedSupportFrame vs LF' and row['metric'] == 'pose_yaw_sensitive_score'), {})
    stat_gate = bool(_f(main_stat.get('positive_candidate_rate')) >= 0.67 and _f(main_stat.get('positive_episode_rate')) >= 0.67 and _f(main_stat.get('bootstrap_ci_high')) <= 0.0)
    force_gate = _force_gate(pred, lf)
    all_gates = bool(execution_gate and safety_gate and support_gate and pose_gate and baseline_gate and oracle_gate and candidate_gate and stat_gate and force_gate)
    if not execution_gate or not safety_gate or cand_summary['candidate_level_collapse_detected'] == 'YES':
        classification = 'MainBenchmark_Failed'
    elif not support_gate and not pose_gate:
        classification = 'MainBenchmark_SafetyOnly'
    elif all_gates and cand_summary['candidate_pass_rate'] >= 0.83 and transfer >= 0.8:
        classification = 'MainBenchmark_ReadyForEvidencePackage'
    elif all_gates:
        classification = 'MainBenchmark_StrongGo'
    elif support_gate and pose_gate and candidate_gate and force_gate:
        classification = 'MainBenchmark_PredictedGo'
    elif support_gate or pose_gate:
        classification = 'MainBenchmark_PartialGo'
    else:
        classification = 'MainBenchmark_DowngradeToForceSmoothness'
    next_step = {
        'MainBenchmark_Failed': 'Return to benchmark runner / support-frame modifier safety repair.',
        'MainBenchmark_SafetyOnly': 'Reposition method toward force/smoothness residual or revisit support-frame target.',
        'MainBenchmark_PartialGo': 'Analyze candidate-level or baseline-specific weaknesses. Do not train MAPPO.',
        'MainBenchmark_PredictedGo': 'Run ablation / sensitivity plan before paper evidence packaging.',
        'MainBenchmark_StrongGo': 'Build paper evidence package: main table, candidate-level table, ablation plan, figure scripts, method narrative skeleton. Still no MAPPO and no ROS2.',
        'MainBenchmark_ReadyForEvidencePackage': 'Build paper evidence package: main table, candidate-level table, ablation plan, figure scripts, method narrative skeleton. Still no MAPPO and no ROS2.',
        'MainBenchmark_DowngradeToForceSmoothness': 'Reposition method toward force/smoothness residual or revisit support-frame target.',
    }[classification]
    return {'classification': classification, 'next_step': next_step, 'completed_episodes': completed, 'candidates': candidates, 'episodes': episodes, 'methods': methods, 'nan_or_inf_detected': 'YES' if nan else 'NO', 'missing_outputs': ','.join(missing_outputs) if missing_outputs else 'none', 'execution_gate': 'PASS' if execution_gate else 'FAIL', 'safety_gate': 'PASS' if safety_gate else 'FAIL', 'support_gate': 'PASS' if support_gate else 'FAIL', 'pose_gate': 'PASS' if pose_gate else 'FAIL', 'baseline_gates': baseline, 'baseline_superiority_gate': 'PASS' if baseline_gate else 'FAIL', 'oracle_trend_gate': 'PASS' if oracle_gate else 'FAIL', 'trend_vs_oracle': trend, 'relative_effect_transfer_ratio': transfer, 'predicted_oracle_gap': oracle_effect - pred_effect, 'candidate_gate': 'PASS' if candidate_gate else 'FAIL', 'candidate_summary': cand_summary, 'candidate_detail': cand_detail, 'stat_gate': 'PASS' if stat_gate else 'FAIL', 'stat_summary': stats, 'main_stat': main_stat, 'force_gate': 'PASS' if force_gate else 'FAIL', 'pred': pred, 'lf': lf, 'oracle': oracle, 'per_agent': per, 'tr': tr, 'vs': vs}


def _d(result: dict[str, Any], row_key: str, metric: str) -> float:
    return _delta(result[row_key], result['lf'], metric)


def _summary(result: dict[str, Any], artifact: Path) -> str:
    cand = result['candidate_summary']; stat = result['main_stat']
    methods = 'LF_baseline, VirtualStructure, TunedTinyResidual, LF_plus_per_agent_pose_yaw_residual, LF_plus_predicted_support_frame_residual, LF_plus_oracle_support_frame_residual'
    return '\n'.join([
        '=== Main Benchmark Execution for Support-Frame Residual Modifier Summary ===', '',
        'Artifact:', f'  {artifact}/', '',
        'Benchmark scale:', f"  candidates: {result['candidates']}", f"  episodes_per_candidate: {result['episodes']}", f'  methods: {methods}', '  primary_config: support_frame_earlier_activation', '  secondary_config: not_run', f"  completed_episodes: {result['completed_episodes']}", '',
        'Execution:', f"  nan_or_inf_detected: {result['nan_or_inf_detected']}", f"  missing_outputs: {result['missing_outputs']}", f"  gate: {result['execution_gate']}", '',
        'Safety:', f"  abort_delta_vs_LF: {_d(result, 'pred', 'abort_rate'):.6f}", f"  support_p95_delta_vs_LF: {_d(result, 'pred', 'support_error_p95'):.6f}", f"  force_p95_delta_vs_LF: {_d(result, 'pred', 'force_imbalance_p95'):.6f}", f"  support_frame_distortion_delta_vs_LF: {_d(result, 'pred', 'support_frame_distortion_proxy_p95'):.6f}", f"  gate: {result['safety_gate']}", '',
        'Support-frame effect:', f"  support_frame_rotation_correct_rate: {_f(result['pred'].get('support_frame_rotation_correct_rate')):.6f}", f"  support_frame_rotation_proxy_delta: {_d(result, 'pred', 'support_frame_rotation_proxy_p95'):.6f}", f"  support_frame_distortion_delta: {_d(result, 'pred', 'support_frame_distortion_proxy_p95'):.6f}", f"  gate: {result['support_gate']}", '',
        'Pose-yaw effect:', f"  payload_yaw_error_p95_delta: {_d(result, 'pred', 'payload_yaw_error_p95'):.6f}", f"  payload_yaw_integral_delta: {_d(result, 'pred', 'payload_yaw_error_integral'):.6f}", f"  terminal_yaw_integral_delta: {_d(result, 'pred', 'terminal_yaw_integral'):.6f}", f"  terminal_residual_integral_delta: {_d(result, 'pred', 'terminal_residual_integral'):.6f}", f"  pose_yaw_sensitive_score_delta: {_d(result, 'pred', 'pose_yaw_sensitive_score'):.6f}", f"  gate: {result['pose_gate']}", '',
        'Baseline superiority:', f"  vs_LF: {result['baseline_gates']['vs_LF']}", f"  vs_per_agent_pose_yaw: {result['baseline_gates']['vs_per_agent_pose_yaw']}", f"  vs_TunedTinyResidual: {result['baseline_gates']['vs_TunedTinyResidual']}", f"  vs_VirtualStructure: {result['baseline_gates']['vs_VirtualStructure']}", f"  gate: {result['baseline_superiority_gate']}", '',
        'Oracle trend:', f"  trend_vs_oracle: {result['trend_vs_oracle']}", f"  relative_effect_transfer_ratio: {result['relative_effect_transfer_ratio']:.6f}", f"  predicted_oracle_gap: {result['predicted_oracle_gap']:.6f}", f"  gate: {result['oracle_trend_gate']}", '',
        'Candidate robustness:', f"  candidate_pass_rate: {cand['candidate_pass_rate']:.6f}", f"  positive_candidate_rate: {cand['positive_candidate_rate']:.6f}", f"  num_candidates_pose_yaw_improved: {cand['num_candidates_pose_yaw_improved']}", f"  num_candidates_safety_pass: {cand['num_candidates_safety_pass']}", f"  worst_candidate_pose_yaw_delta: {cand['worst_candidate_pose_yaw_delta']:.6f}", f"  candidate_level_collapse_detected: {cand['candidate_level_collapse_detected']}", f"  gate: {result['candidate_gate']}", '',
        'Statistical consistency:', f"  bootstrap_ci_low: {_f(stat.get('bootstrap_ci_low')):.6f}", f"  bootstrap_ci_high: {_f(stat.get('bootstrap_ci_high')):.6f}", f"  positive_episode_rate: {_f(stat.get('positive_episode_rate')):.6f}", f"  positive_candidate_rate: {_f(stat.get('positive_candidate_rate')):.6f}", f"  gate: {result['stat_gate']}", '',
        'Force/smoothness tradeoff:', f"  terminal_force_rate_p95_delta: {_d(result, 'pred', 'terminal_force_rate_p95'):.6f}", f"  force_imbalance_p95_delta: {_d(result, 'pred', 'force_imbalance_p95'):.6f}", f"  gate: {result['force_gate']}", '',
        'Final classification:', f"  {result['classification']}", '', 'Next step:', f"  {result['next_step']}", '', 'MAPPO training next:', '  No-Go', '', 'ROS2 / real cmd_vel / wing real run:', '  No-Go'])


def write_main_benchmark_eval_outputs(output_dir: Path, result: dict[str, Any], exact_commands: str = '') -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / 'main_benchmark_baseline_comparison_summary.csv', [_comparison(result['pred'], result['lf'], 'PredictedSupportFrame vs LF'), _comparison(result['pred'], result['per_agent'], 'PredictedSupportFrame vs PerAgentPoseYaw'), _comparison(result['pred'], result['tr'], 'PredictedSupportFrame vs TunedTinyResidual'), _comparison(result['pred'], result['vs'], 'PredictedSupportFrame vs VirtualStructure'), _comparison(result['pred'], result['oracle'], 'PredictedSupportFrame vs OracleSupportFrame')])
    _write_csv(output_dir / 'main_benchmark_oracle_trend_summary.csv', [{'trend_vs_oracle': result['trend_vs_oracle'], 'relative_effect_transfer_ratio': result['relative_effect_transfer_ratio'], 'predicted_oracle_gap': result['predicted_oracle_gap'], 'gate': result['oracle_trend_gate']}])
    _write_csv(output_dir / 'main_benchmark_candidate_summary.csv', result['candidate_detail'] + [result['candidate_summary']])
    _write_csv(output_dir / 'main_benchmark_statistical_summary.csv', result['stat_summary'])
    gates = [{'gate': 'execution', 'result': result['execution_gate']}, {'gate': 'safety', 'result': result['safety_gate']}, {'gate': 'support_frame_effect', 'result': result['support_gate']}, {'gate': 'pose_yaw_effect', 'result': result['pose_gate']}, {'gate': 'baseline_superiority', 'result': result['baseline_superiority_gate']}, {'gate': 'baseline_vs_lf', 'result': result['baseline_gates']['vs_LF']}, {'gate': 'baseline_vs_per_agent_pose_yaw', 'result': result['baseline_gates']['vs_per_agent_pose_yaw']}, {'gate': 'baseline_vs_tuned_tiny_residual', 'result': result['baseline_gates']['vs_TunedTinyResidual']}, {'gate': 'baseline_vs_virtual_structure', 'result': result['baseline_gates']['vs_VirtualStructure']}, {'gate': 'oracle_trend', 'result': result['oracle_trend_gate']}, {'gate': 'candidate_robustness', 'result': result['candidate_gate']}, {'gate': 'statistical_consistency', 'result': result['stat_gate']}, {'gate': 'force_smoothness_tradeoff', 'result': result['force_gate']}, {'gate': 'final_classification', 'result': result['classification']}]
    _write_csv(output_dir / 'main_benchmark_gate_results.csv', gates)
    _write_csv(output_dir / 'main_benchmark_safety_summary.csv', [result['lf'], result['pred'], result['oracle'], result['tr'], result['vs']])
    _write_csv(output_dir / 'main_benchmark_support_frame_summary.csv', [result['lf'], result['pred'], result['oracle'], result['per_agent'], result['tr'], result['vs']])
    _write_csv(output_dir / 'main_benchmark_pose_yaw_summary.csv', [result['lf'], result['pred'], result['oracle'], result['per_agent'], result['tr'], result['vs']])
    (output_dir / 'main_benchmark_stdout_summary.txt').write_text(_summary(result, output_dir.parent) + '\n', encoding='utf-8')
    (output_dir / 'main_benchmark_exact_commands.txt').write_text(str(exact_commands).strip() + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    result = evaluate_main_benchmark(Path(args.benchmark_dir))
    write_main_benchmark_eval_outputs(Path(args.output_dir), result, exact_commands=' '.join(sys.argv))
    print((Path(args.output_dir) / 'main_benchmark_stdout_summary.txt').read_text(encoding='utf-8').rstrip())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
