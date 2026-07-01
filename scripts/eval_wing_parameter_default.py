#!/usr/bin/env python3
"""Default-parameter equivalence evaluation for controller-parameter mode."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.custom_env.wing_diagnostics import aggregate_by_scenario, collect_step_metrics, disable_domain_randomization, summarize_episode, write_csv
from envs.custom_env.wing_transport_env import WingTransportEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='straight_transport')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def run_eval(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    env = WingTransportEnv(config_path=args.config, scenario_name=args.scenario, seed=args.seed)
    assert env.parameter_enabled, 'parameter default eval requires control_mode=parameter'
    assert env.action_dim in (3, 4), env.action_dim
    if not args.keep_domain_randomization:
        disable_domain_randomization(env)
    step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for ep in range(args.episodes):
        seed = args.seed + ep
        env.seed(seed)
        env.reset(args.scenario)
        done = np.zeros(env.agent_num, dtype=bool)
        ep_rows: list[dict[str, Any]] = []
        while not np.all(done):
            obs, reward, done, _info = env.step(np.zeros((env.agent_num, env.action_dim), dtype=np.float64))
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(reward))
            row = collect_step_metrics(env, episode=ep, seed=seed, done=bool(np.all(done)))
            ep_rows.append(row)
            step_rows.append(row)
        summary = summarize_episode(ep_rows, episode=ep, scenario=args.scenario, seed=seed)
        summary_rows.append(summary)
        print(summary)
    return step_rows, summary_rows, aggregate_by_scenario(summary_rows)


def build_summary(summary_rows: list[dict[str, Any]], scenario_rows: list[dict[str, Any]]) -> dict[str, Any]:
    done_counts = Counter(str(row['done_reason']) for row in summary_rows)
    return {
        'episodes': len(summary_rows),
        'success_rate': float(np.mean([bool(row['success']) for row in summary_rows])) if summary_rows else 0.0,
        'dominant_done_reason': done_counts.most_common(1)[0][0] if done_counts else 'none',
        'done_reason_distribution': dict(done_counts),
        'final_progress': float(np.mean([float(row['final_path_progress']) for row in summary_rows])) if summary_rows else 0.0,
        'support_error': float(np.mean([float(row['final_max_support_error']) for row in summary_rows])) if summary_rows else 0.0,
        'yaw_error': float(np.mean([float(row['final_mean_yaw_error']) for row in summary_rows])) if summary_rows else 0.0,
        'force_imbalance': float(np.mean([float(row.get('force_imbalance_mean_n', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'parameter_saturation_ratio': float(np.mean([float(row.get('parameter_saturation_ratio', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'default_like_parameter_ratio': float(np.mean([float(row.get('default_like_parameter_ratio', 1.0)) for row in summary_rows])) if summary_rows else 0.0,
        'parameter_penalty_total': float(np.mean([float(row.get('parameter_penalty_total', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'scenario_summary': scenario_rows[0] if scenario_rows else {},
    }


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=False)
    step_rows, summary_rows, scenario_rows = run_eval(args)
    write_csv(out / 'step_metrics.csv', step_rows)
    write_csv(out / 'episode_summary.csv', summary_rows)
    write_csv(out / 'scenario_summary.csv', scenario_rows)
    summary = build_summary(summary_rows, scenario_rows)
    (out / 'parameter_eval_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary['success_rate'] < 1.0:
        raise SystemExit('default parameter dry-run failed success gate')
    if summary['parameter_saturation_ratio'] > 1e-12:
        raise SystemExit('default parameter dry-run unexpectedly saturated')


if __name__ == '__main__':
    main()
