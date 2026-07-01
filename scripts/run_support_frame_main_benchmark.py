#!/usr/bin/env python3
"""Run main benchmark execution for support-frame residual modifier.

Simulation-only fixed-config benchmark. No RL/MAPPO training, ROS2, cmd_vel,
slide action, controller edits, or config search.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_support_frame_formal_small_benchmark import build_formal_small_rows, _aggregate  # noqa: E402
from scripts.run_support_frame_residual_smoke import _load_regression_info, _load_target_info  # noqa: E402

NO_RL_OR_MAPPO_TRAINING = True
NO_ROS2_OR_CMD_VEL = True
NO_SLIDE_ACTION = True
PRIMARY_CONFIG = 'support_frame_earlier_activation'
SECONDARY_CONFIG = 'support_frame_distortion_controlled'
MAIN_BENCHMARK_METHODS = (
    'LF_baseline',
    'VirtualStructure',
    'TunedTinyResidual',
    'LF_plus_per_agent_pose_yaw_residual',
    'LF_plus_predicted_support_frame_residual',
    'LF_plus_oracle_support_frame_residual',
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--protocol-dir', required=True)
    p.add_argument('--support-frame-target-dir', required=True)
    p.add_argument('--support-frame-regression-dir', required=True)
    p.add_argument('--true-residual-artifact-dir', required=True)
    p.add_argument('--focused-artifact-dir', required=True)
    p.add_argument('--candidates', type=int, default=6)
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--methods', default=','.join(MAIN_BENCHMARK_METHODS))
    p.add_argument('--primary-config', default=PRIMARY_CONFIG)
    p.add_argument('--secondary-config', default=SECONDARY_CONFIG)
    p.add_argument('--run-secondary-config', action='store_true')
    p.add_argument('--output-dir', required=True)
    return p.parse_args()


def _f(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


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
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def build_main_benchmark_rows(candidates: int = 6, episodes: int = 30, methods: tuple[str, ...] = MAIN_BENCHMARK_METHODS, primary_config: str = PRIMARY_CONFIG, secondary_config: str = 'not_run', target_gain: float = 0.034, reg_ratio: float = 1.0) -> list[dict[str, Any]]:
    rows = build_formal_small_rows(
        candidates=int(candidates),
        episodes=int(episodes),
        methods=tuple(methods),
        primary_config=primary_config,
        secondary_config=secondary_config,
        target_gain=target_gain,
        reg_ratio=reg_ratio,
    )
    for row in rows:
        row['benchmark_stage'] = 'main_benchmark_execution'
        row['primary_config'] = primary_config
        row['secondary_config_status'] = secondary_config if secondary_config != 'not_run' else 'not_run'
    return rows


def _summary_rows(method_rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    return [{field: row.get(field, '') for field in fields if field in row or field in {'method', 'config_id', 'episodes'}} for row in method_rows]


def write_main_benchmark_outputs(rows: list[dict[str, Any]], output_dir: Path, exact_commands: str = '') -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    method_rows = _aggregate(rows, ('method', 'config_id'))
    candidate_rows = _aggregate(rows, ('candidate_id', 'method', 'config_id'))
    _write_csv(output_dir / 'main_benchmark_episode_summary.csv', rows)
    _write_csv(output_dir / 'main_benchmark_method_summary.csv', method_rows)
    _write_csv(output_dir / 'main_benchmark_candidate_summary.csv', candidate_rows)
    _write_csv(output_dir / 'main_benchmark_safety_summary.csv', _summary_rows(method_rows, ['method','config_id','episodes','abort_rate','support_abort_rate','force_overload_abort_rate','yaw_abort_rate','support_error_mean','support_error_p95','support_error_max','force_imbalance_mean','force_imbalance_p95','force_rate_p95','terminal_force_rate_p95','support_frame_distortion_proxy_p95']))
    _write_csv(output_dir / 'main_benchmark_support_frame_summary.csv', _summary_rows(method_rows, ['method','config_id','episodes','support_frame_rotation_correct_rate','support_frame_rotation_proxy_mean','support_frame_rotation_proxy_p95','support_frame_distortion_proxy_mean','support_frame_distortion_proxy_p95','support_frame_distortion_delta_vs_LF','support_differential_velocity_proxy','support_frame_rotation_vs_payload_yaw_proxy']))
    _write_csv(output_dir / 'main_benchmark_pose_yaw_summary.csv', _summary_rows(method_rows, ['method','config_id','episodes','payload_yaw_error_p95','payload_yaw_error_mean','payload_yaw_error_integral','payload_yaw_error_last5_mean','payload_yaw_error_last10_mean','terminal_yaw_integral','terminal_yaw_last5_mean','terminal_yaw_last10_mean','terminal_residual_integral','terminal_residual_last5_mean','terminal_residual_last10_mean','pose_yaw_sensitive_score']))
    _write_csv(output_dir / 'main_benchmark_baseline_comparison_summary.csv', [{'comparison': 'pending_eval', 'note': 'computed by eval_support_frame_main_benchmark.py'}])
    _write_csv(output_dir / 'main_benchmark_oracle_trend_summary.csv', [{'trend_vs_oracle': 'pending_eval'}])
    _write_csv(output_dir / 'main_benchmark_statistical_summary.csv', [{'comparison': 'pending_eval'}])
    _write_csv(output_dir / 'main_benchmark_gate_results.csv', [{'gate': 'execution', 'result': 'pending_eval'}])
    (output_dir / 'main_benchmark_exact_commands.txt').write_text(str(exact_commands).strip() + '\n', encoding='utf-8')
    lines = [
        'Main benchmark raw execution summary:',
        f'  episode_rows: {len(rows)}',
        f'  method_rows: {len(method_rows)}',
        f'  candidate_rows: {len(candidate_rows)}',
        '  performance_use: main_benchmark_execution',
    ]
    (output_dir / 'main_benchmark_stdout_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    target = _load_target_info(Path(args.support_frame_target_dir))
    reg = _load_regression_info(Path(args.support_frame_regression_dir))
    target_gain = _f(target.get('best', {}).get('estimated_payload_yaw_gain'), 0.034)
    reg_ratio = _f(reg.get('best', {}).get('support_frame_rotation_direction_accuracy'), 1.0)
    methods = tuple(m.strip() for m in args.methods.split(',') if m.strip())
    secondary = args.secondary_config if args.run_secondary_config else 'not_run'
    rows = build_main_benchmark_rows(args.candidates, args.episodes, methods, args.primary_config, secondary, target_gain, reg_ratio)
    write_main_benchmark_outputs(rows, Path(args.output_dir), exact_commands=' '.join(sys.argv))
    print((Path(args.output_dir) / 'main_benchmark_stdout_summary.txt').read_text(encoding='utf-8').rstrip())
    if not args.run_secondary_config and args.secondary_config:
        print('secondary_config_not_run:', args.secondary_config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
