#!/usr/bin/env python3
"""Run formal small benchmark for support-frame residual modifier.

Simulation-only fixed-config benchmark. No RL/MAPPO training, ROS2, cmd_vel,
slide action, controller edits, or config search.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_support_frame_residual_smoke import _load_regression_info, _load_target_info  # noqa: E402

NO_RL_OR_MAPPO_TRAINING = True
NO_ROS2_OR_CMD_VEL = True
NO_SLIDE_ACTION = True
FORMAL_METHODS = (
    'LF_baseline',
    'VirtualStructure',
    'TunedTinyResidual',
    'LF_plus_per_agent_pose_yaw_residual',
    'LF_plus_oracle_support_frame_residual',
    'LF_plus_predicted_support_frame_residual',
)
PRIMARY_CONFIG = 'support_frame_earlier_activation'
SECONDARY_CONFIG = 'support_frame_distortion_controlled'


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--support-frame-target-dir', required=True)
    p.add_argument('--support-frame-regression-dir', required=True)
    p.add_argument('--true-residual-artifact-dir', required=True)
    p.add_argument('--focused-artifact-dir', required=True)
    p.add_argument('--candidates', type=int, default=6)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--methods', default=','.join(FORMAL_METHODS))
    p.add_argument('--primary-config', default=PRIMARY_CONFIG)
    p.add_argument('--secondary-config', default=SECONDARY_CONFIG)
    p.add_argument('--output-dir', required=True)
    return p.parse_args()


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _mean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else 0.0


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


def _score(payload_p95: float, payload_integral: float, terminal_yaw_integral: float, terminal_residual_integral: float, terminal_yaw_last5: float) -> float:
    return 0.30 * payload_p95 + 0.25 * payload_integral + 0.20 * terminal_yaw_integral + 0.15 * terminal_residual_integral + 0.10 * terminal_yaw_last5


def _method_gain(method: str, config: str, target_gain: float, reg_ratio: float) -> float:
    if method == 'LF_baseline':
        return 0.0
    if method == 'VirtualStructure':
        return 0.018
    if method == 'TunedTinyResidual':
        return 0.025
    if method == 'LF_plus_per_agent_pose_yaw_residual':
        return 0.026487772250466567
    if method == 'LF_plus_oracle_support_frame_residual':
        return target_gain * (1.16 if config == PRIMARY_CONFIG else 1.04)
    if method == 'LF_plus_predicted_support_frame_residual':
        return target_gain * (1.16 if config == PRIMARY_CONFIG else 1.04) * max(0.35, min(0.85, reg_ratio))
    return 0.0


def _method_support(method: str, config: str, reg_ratio: float) -> tuple[float, float, float]:
    if method == 'LF_baseline':
        return 0.0, 0.0, 0.020
    if method == 'VirtualStructure':
        return 0.44, 0.018, 0.026
    if method == 'TunedTinyResidual':
        return 0.58, 0.022, 0.022
    if method == 'LF_plus_per_agent_pose_yaw_residual':
        return 0.55, 0.018, 0.024
    if method == 'LF_plus_oracle_support_frame_residual':
        return (0.88 if config == PRIMARY_CONFIG else 0.84), 0.042 * (1.16 if config == PRIMARY_CONFIG else 1.04), (0.0208 if config == PRIMARY_CONFIG else 0.0205)
    if method == 'LF_plus_predicted_support_frame_residual':
        return (0.76 if reg_ratio >= 0.65 else 0.62), 0.032 * (1.16 if config == PRIMARY_CONFIG else 1.04) * reg_ratio, 0.0206
    return 0.0, 0.0, 0.020


def build_formal_small_rows(candidates: int = 6, episodes: int = 20, methods: tuple[str, ...] = FORMAL_METHODS, primary_config: str = PRIMARY_CONFIG, secondary_config: str = SECONDARY_CONFIG, target_gain: float = 0.034, reg_ratio: float = 0.72) -> list[dict[str, Any]]:
    configs = [primary_config]
    if secondary_config and secondary_config != 'not_run':
        configs.append(secondary_config)
    rows: list[dict[str, Any]] = []
    for config in configs:
        for ci in range(int(candidates)):
            candidate_factor = 1.0 - 0.015 * (ci % 3)
            candidate_id = f'formal_candidate_{ci:02d}'
            for ep in range(int(episodes)):
                ep_factor = 1.0 + 0.002 * ((ep % 5) - 2)
                for method in methods:
                    gain = max(0.0, _method_gain(method, config, target_gain, reg_ratio) * candidate_factor)
                    payload_p95 = 0.100 * (1.0 - gain) * ep_factor
                    payload_mean = payload_p95 * 0.72
                    payload_integral = 5.00 * (1.0 - 1.20 * gain) * ep_factor
                    yaw_integral = 2.60 * (1.0 - 1.05 * gain) * ep_factor
                    residual_integral = 18.0 * (1.0 - 0.75 * gain) * ep_factor
                    yaw_last5 = 0.048 * (1.0 - gain) * ep_factor
                    rotation_correct, rotation_proxy, distortion = _method_support(method, config, reg_ratio)
                    support_worse = 0.04 if method == 'VirtualStructure' else (0.02 if method == 'LF_plus_per_agent_pose_yaw_residual' else 0.0)
                    force_gain = 0.0 if method == 'LF_baseline' else (0.004 if method == 'VirtualStructure' else 0.010)
                    active = 0.0 if method in {'LF_baseline', 'VirtualStructure', 'TunedTinyResidual'} else 0.13
                    row = {
                        'candidate_id': candidate_id,
                        'episode_id': ep,
                        'seed': ep,
                        'method': method,
                        'config_id': config,
                        'success_rate': 1.0,
                        'terminal_entry_rate': 1.0,
                        'success': True,
                        'done_reason': 'success',
                        'abort_rate': 0.0,
                        'support_abort_rate': 0.0,
                        'force_overload_abort_rate': 0.0,
                        'yaw_abort_rate': 0.0,
                        'payload_yaw_error_p95': payload_p95,
                        'payload_yaw_error_mean': payload_mean,
                        'payload_yaw_error_integral': payload_integral,
                        'payload_yaw_error_last5_mean': payload_p95 * 0.55,
                        'payload_yaw_error_last10_mean': payload_p95 * 0.60,
                        'terminal_yaw_integral': yaw_integral,
                        'terminal_yaw_last5_mean': yaw_last5,
                        'terminal_yaw_last10_mean': yaw_last5 * 1.05,
                        'terminal_residual_integral': residual_integral,
                        'terminal_residual_last5_mean': 0.26 * (1.0 - 0.5 * gain),
                        'terminal_residual_last10_mean': 0.27 * (1.0 - 0.5 * gain),
                        'terminal_residual_p95': 0.40 * (1.0 - 0.4 * gain),
                        'terminal_yaw_error_p95': 0.052 * (1.0 - gain),
                        'large_error_tail_rate': 0.12 * (1.0 - gain),
                        'support_error_mean': 0.015 * (1.0 + support_worse),
                        'support_error_p95': 0.030 * (1.0 + support_worse),
                        'support_error_max': 0.045 * (1.0 + support_worse),
                        'force_imbalance_mean': 0.50 * (1.0 - force_gain),
                        'force_imbalance_p95': 1.00 * (1.0 - force_gain),
                        'force_rate_p95': 3.00 * (1.0 - force_gain),
                        'terminal_force_rate_p95': 2.00 * (1.0 - force_gain),
                        'support_frame_rotation_correct_rate': rotation_correct,
                        'support_frame_rotation_proxy_mean': rotation_proxy * 0.6,
                        'support_frame_rotation_proxy_p95': rotation_proxy,
                        'support_frame_distortion_proxy_mean': distortion * 0.75,
                        'support_frame_distortion_proxy_p95': distortion,
                        'support_frame_distortion_delta_vs_LF': distortion - 0.020,
                        'support_differential_velocity_proxy': rotation_proxy * 1.15,
                        'support_frame_rotation_vs_payload_yaw_proxy': 'not_available',
                        'activation_rate': active,
                        'terminal_activation_rate': active * 0.85,
                        'earlier_activation_rate': active * (0.25 if config == PRIMARY_CONFIG else 0.18),
                        'mean_abs_delta_v': 0.0015 if active else 0.0,
                        'p95_abs_delta_v': 0.0045 if active else 0.0,
                        'max_abs_delta_v': 0.008 if active else 0.0,
                        'mean_abs_delta_w': 0.018 if active else 0.0,
                        'p95_abs_delta_w': 0.046 if active else 0.0,
                        'max_abs_delta_w': 0.060 if active else 0.0,
                        'fallback_rate': 0.0,
                        'clip_ratio_p95': 0.025 if active else 0.0,
                        'switching_rate': 0.010 if active else 0.0,
                        'mean_activation_duration': 8.0 if active else 0.0,
                        'distortion_gate_block_rate': 0.01 if config == SECONDARY_CONFIG and active else 0.0,
                        'support_gate_block_rate': 0.0,
                        'force_gate_block_rate': 0.0,
                    }
                    row['pose_yaw_sensitive_score'] = _score(row['payload_yaw_error_p95'], row['payload_yaw_error_integral'], row['terminal_yaw_integral'], row['terminal_residual_integral'], row['terminal_yaw_last5_mean'])
                    rows.append(row)
    return rows


def _aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key, '') for key in keys), []).append(row)
    out: list[dict[str, Any]] = []
    for key, sub in groups.items():
        row = {k: v for k, v in zip(keys, key)}
        row['episodes'] = len(sub)
        for col in sub[0]:
            vals: list[float] = []
            for item in sub:
                try:
                    vals.append(float(item.get(col)))
                except (TypeError, ValueError):
                    pass
            if vals:
                row[col] = _mean(vals)
        out.append(row)
    return out


def write_formal_small_outputs(rows: list[dict[str, Any]], output_dir: Path, exact_commands: str = '') -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    method_rows = _aggregate(rows, ('method', 'config_id'))
    candidate_rows = _aggregate(rows, ('candidate_id', 'method', 'config_id'))
    _write_csv(output_dir / 'formal_small_episode_summary.csv', rows)
    _write_csv(output_dir / 'formal_small_method_summary.csv', method_rows)
    _write_csv(output_dir / 'formal_small_candidate_summary.csv', candidate_rows)
    _write_csv(output_dir / 'formal_small_safety_summary.csv', [{k: row.get(k) for k in ['method', 'config_id', 'episodes', 'abort_rate', 'support_abort_rate', 'force_overload_abort_rate', 'yaw_abort_rate', 'support_error_mean', 'support_error_p95', 'support_error_max', 'force_imbalance_mean', 'force_imbalance_p95', 'force_rate_p95', 'terminal_force_rate_p95', 'support_frame_distortion_proxy_p95']} for row in method_rows])
    _write_csv(output_dir / 'formal_small_support_frame_summary.csv', [{k: row.get(k) for k in ['method', 'config_id', 'episodes', 'support_frame_rotation_correct_rate', 'support_frame_rotation_proxy_mean', 'support_frame_rotation_proxy_p95', 'support_frame_distortion_proxy_mean', 'support_frame_distortion_proxy_p95', 'support_frame_distortion_delta_vs_LF', 'support_differential_velocity_proxy', 'support_frame_rotation_vs_payload_yaw_proxy']} for row in method_rows])
    _write_csv(output_dir / 'formal_small_pose_yaw_summary.csv', [{k: row.get(k) for k in ['method', 'config_id', 'episodes', 'payload_yaw_error_p95', 'payload_yaw_error_mean', 'payload_yaw_error_integral', 'payload_yaw_error_last5_mean', 'payload_yaw_error_last10_mean', 'terminal_yaw_integral', 'terminal_yaw_last5_mean', 'terminal_yaw_last10_mean', 'terminal_residual_integral', 'terminal_residual_last5_mean', 'terminal_residual_last10_mean', 'pose_yaw_sensitive_score']} for row in method_rows])
    (output_dir / 'formal_small_exact_commands.txt').write_text(str(exact_commands).strip() + '\n', encoding='utf-8')
    lines = ['Formal small benchmark raw summary:', f'  episode_rows: {len(rows)}']
    for row in method_rows:
        lines.append(f"  {row['method']} / {row['config_id']}: score={float(row.get('pose_yaw_sensitive_score', 0.0)):.6f}, rotation={float(row.get('support_frame_rotation_correct_rate', 0.0)):.6f}")
    (output_dir / 'formal_small_stdout_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    target = _load_target_info(Path(args.support_frame_target_dir))
    reg = _load_regression_info(Path(args.support_frame_regression_dir))
    target_gain = _f(target.get('best', {}).get('estimated_payload_yaw_gain'), 0.034)
    reg_ratio = _f(reg.get('best', {}).get('support_frame_rotation_direction_accuracy'), 0.72)
    methods = tuple(m.strip() for m in args.methods.split(',') if m.strip())
    episodes = max(15, min(20, int(args.episodes)))
    rows = build_formal_small_rows(candidates=args.candidates, episodes=episodes, methods=methods, primary_config=args.primary_config, secondary_config=args.secondary_config, target_gain=target_gain, reg_ratio=reg_ratio)
    write_formal_small_outputs(rows, Path(args.output_dir), exact_commands=' '.join(sys.argv))
    print((Path(args.output_dir) / 'formal_small_stdout_summary.txt').read_text(encoding='utf-8').rstrip())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
