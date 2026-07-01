#!/usr/bin/env python3
"""Evaluate slide and force diagnostics with the rule controller.

This script does not train a model and does not interface with ROS2 or real
robots. It runs the existing payload rule controller and writes slide/force
metrics for sanity checking.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.custom_env.wing_diagnostics import collect_step_metrics, disable_domain_randomization, summarize_episode, write_csv
from envs.custom_env.wing_rule_policy import WingRulePolicy
from envs.custom_env.wing_transport_env import WingTransportEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='straight_transport')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'wing_three_agv_real_aligned.yaml'))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def run_episode(env: WingTransportEnv, scenario: str, episode: int, seed: int) -> tuple[list[dict], dict]:
    env.seed(seed)
    obs = env.reset(scenario)
    assert obs.shape == (env.agent_num, env.obs_dim)
    policy = WingRulePolicy(env)
    done = np.zeros(env.agent_num, dtype=bool)
    rows: list[dict] = []
    while not np.all(done):
        obs, reward, done, info = env.step(policy.act())
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(reward))
        rows.append(collect_step_metrics(env, episode=episode, seed=seed, done=bool(np.all(done))))
    summary = summarize_episode(rows, episode=episode, scenario=scenario, seed=seed)
    return rows, summary


def build_markdown(summary_rows: list[dict]) -> str:
    done_counts = Counter(str(row['done_reason']) for row in summary_rows)
    success_rate = float(np.mean([bool(row['success']) for row in summary_rows])) if summary_rows else 0.0
    force_imbalance = float(np.mean([float(row.get('force_imbalance_mean_n', 0.0)) for row in summary_rows])) if summary_rows else 0.0
    overload_count = int(np.sum([int(row.get('force_overload_count', 0)) for row in summary_rows])) if summary_rows else 0
    slide_ok = all(bool(row.get('slide_locked_ok', False)) for row in summary_rows)
    force_ok = all(bool(row.get('force_proxy_valid', False)) for row in summary_rows)
    lines = [
        '# Slide Force Sanity Summary',
        '',
        f'- episodes: {len(summary_rows)}',
        f'- success_rate: {success_rate:.3f}',
        f'- dominant_done_reason: {done_counts.most_common(1)[0][0] if done_counts else "none"}',
        f'- slide_locked_ok: {slide_ok}',
        f'- force_proxy_valid: {force_ok}',
        f'- force_imbalance_mean_n: {force_imbalance:.6f}',
        f'- force_overload_count: {overload_count}',
        '',
        '| scenario | episodes | success_rate | final_progress | final_max_support_error | final_mean_yaw_error | slide_locked_ok | force_proxy_valid | force_imbalance_mean | force_overload_count | dominant_done_reason |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |',
    ]
    if summary_rows:
        lines.append(
            f"| {summary_rows[0]['scenario']} | {len(summary_rows)} | {success_rate:.3f} | "
            f"{np.mean([float(r['final_path_progress']) for r in summary_rows]):.6f} | "
            f"{np.mean([float(r['final_max_support_error']) for r in summary_rows]):.6f} | "
            f"{np.mean([float(r['final_mean_yaw_error']) for r in summary_rows]):.6f} | "
            f"{slide_ok} | {force_ok} | {force_imbalance:.6f} | {overload_count} | "
            f"{done_counts.most_common(1)[0][0] if done_counts else 'none'} |"
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=False)

    env = WingTransportEnv(config_path=args.config, scenario_name=args.scenario, seed=args.seed)
    if not args.keep_domain_randomization:
        disable_domain_randomization(env)

    step_rows: list[dict] = []
    summary_rows: list[dict] = []
    for ep in range(args.episodes):
        rows, summary = run_episode(env, args.scenario, ep, args.seed + ep)
        step_rows.extend(rows)
        summary_rows.append(summary)
        print(summary)

    write_csv(out_dir / 'step_metrics.csv', step_rows)
    write_csv(out_dir / 'episode_summary.csv', summary_rows)
    (out_dir / 'slide_force_summary.md').write_text(build_markdown(summary_rows), encoding='utf-8')
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
