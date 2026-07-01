#!/usr/bin/env python3
"""Evaluate residual action safety for the wing transport environment."""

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
    parser.add_argument('--mode', choices=['random'], default='random')
    parser.add_argument('--residual-scale-factor', type=float, default=0.25)
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def action_for_mode(env: WingTransportEnv, rng: np.random.Generator, mode: str, scale: float) -> np.ndarray:
    if mode == 'zero':
        return np.zeros((env.agent_num, env.action_dim), dtype=np.float64)
    return rng.uniform(-float(scale), float(scale), size=(env.agent_num, env.action_dim)).astype(np.float64)


def run(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    env = WingTransportEnv(config_path=args.config, scenario_name=args.scenario, seed=args.seed)
    assert env.residual_enabled, 'residual dry-run requires residual_action.enabled'
    if not args.keep_domain_randomization:
        disable_domain_randomization(env)
    step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for ep in range(args.episodes):
        seed = args.seed + ep
        env.seed(seed)
        rng = np.random.default_rng(seed + 100000)
        env.reset(args.scenario)
        done = np.zeros(env.agent_num, dtype=bool)
        ep_rows: list[dict[str, Any]] = []
        while not np.all(done):
            obs, reward, done, _info = env.step(action_for_mode(env, rng, args.mode, args.residual_scale_factor))
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(reward))
            row = collect_step_metrics(env, episode=ep, seed=seed, done=bool(np.all(done)))
            ep_rows.append(row)
            step_rows.append(row)
        summary_rows.append(summarize_episode(ep_rows, episode=ep, scenario=args.scenario, seed=seed))
        print(summary_rows[-1])
    scenario_rows = aggregate_by_scenario(summary_rows)
    return step_rows, summary_rows, scenario_rows


def build_summary(summary_rows: list[dict[str, Any]], scenario_rows: list[dict[str, Any]]) -> dict[str, Any]:
    done_counts = Counter(str(row['done_reason']) for row in summary_rows)
    return {
        'episodes': len(summary_rows),
        'success_rate': float(np.mean([bool(row['success']) for row in summary_rows])) if summary_rows else 0.0,
        'dominant_done_reason': done_counts.most_common(1)[0][0] if done_counts else 'none',
        'done_reason_distribution': dict(done_counts),
        'final_progress': float(np.mean([float(row['final_path_progress']) for row in summary_rows])) if summary_rows else 0.0,
        'final_max_support_error': float(np.max([float(row['final_max_support_error']) for row in summary_rows])) if summary_rows else 0.0,
        'final_mean_yaw_error': float(np.mean([float(row['final_mean_yaw_error']) for row in summary_rows])) if summary_rows else 0.0,
        'residual_saturation_ratio': float(np.mean([float(row.get('residual_saturation_ratio', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'mean_residual_norm': float(np.mean([float(row.get('mean_residual_norm', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'mean_abs_delta_v': float(np.mean([float(row.get('mean_abs_delta_v', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'mean_abs_delta_w': float(np.mean([float(row.get('mean_abs_delta_w', 0.0)) for row in summary_rows])) if summary_rows else 0.0,
        'scenario_summary': scenario_rows[0] if scenario_rows else {},
    }


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=False)
    step_rows, summary_rows, scenario_rows = run(args)
    write_csv(out / 'step_metrics.csv', step_rows)
    write_csv(out / 'episode_summary.csv', summary_rows)
    write_csv(out / 'scenario_summary.csv', scenario_rows)
    summary = build_summary(summary_rows, scenario_rows)
    (out / 'residual_eval_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.mode == 'zero' and summary['success_rate'] < 1.0:
        raise SystemExit('zero residual dry-run failed success gate')


if __name__ == '__main__':
    main()
