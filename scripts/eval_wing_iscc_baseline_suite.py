#!/usr/bin/env python3
"""Evaluate the implemented ISCC-aligned baseline suite.

Only implemented model-based baselines are run. Learning-based baselines that do
not have a current implementation are recorded as not_run rather than faked.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.custom_env.baselines.baseline_registry import get_baseline_registry, write_registry_yaml  # noqa: E402
from envs.custom_env.baselines.leader_follower import LeaderFollowerBaseline  # noqa: E402
from envs.custom_env.baselines.virtual_structure import VirtualStructureBaseline  # noqa: E402
from envs.custom_env.wing_diagnostics import (  # noqa: E402
    collect_step_metrics,
    disable_domain_randomization,
    finite_mean,
    finite_max,
    print_table,
    summarize_episode,
    write_csv,
)
from envs.custom_env.wing_transport_env import WingTransportEnv  # noqa: E402


IMPLEMENTED_BASELINES = {
    'Virtual Structure': VirtualStructureBaseline,
    'Leader-Follower': LeaderFollowerBaseline,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenarios', default='straight_transport,support_offset_noise,force_imbalance_stress_mild,force_imbalance_stress_medium,terminal_approach')
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'wing_three_agv_real_aligned.yaml'))
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def selected_scenarios(raw: str) -> list[str]:
    scenarios = [item.strip() for item in raw.split(',') if item.strip()]
    if not scenarios:
        raise SystemExit('at least one scenario is required')
    return scenarios


def run_episode(env: WingTransportEnv, baseline: Any, scenario: str, episode: int, seed: int, baseline_name: str, category: str) -> tuple[list[dict], dict]:
    env.seed(seed)
    env.reset(scenario)
    if hasattr(baseline, 'reset'):
        baseline.reset()
    done = np.zeros(env.agent_num, dtype=bool)
    rows: list[dict] = []
    while not np.all(done):
        action = baseline.act()
        obs, reward, done, _ = env.step(action)
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(reward)):
            raise FloatingPointError(f'non-finite env output for {baseline_name}/{scenario}/episode {episode}')
        row = collect_step_metrics(env, episode=episode, seed=seed, done=bool(np.all(done)))
        row = {'baseline': baseline_name, 'baseline_category': category, **row}
        rows.append(row)
    summary = summarize_episode(rows, episode=episode, scenario=scenario, seed=seed)
    summary = {'baseline': baseline_name, 'baseline_category': category, **summary}
    return rows, summary


def _mean(rows: list[dict], key: str) -> float:
    return finite_mean(row.get(key, float('nan')) for row in rows)


def _max(rows: list[dict], key: str) -> float:
    return finite_max(row.get(key, float('nan')) for row in rows)


def build_method_summary(registry: list[dict], episode_rows: list[dict], step_rows: list[dict], scenarios: list[str]) -> list[dict]:
    rows_out: list[dict] = []
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    step_grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in episode_rows:
        grouped[(row['baseline'], row['scenario'])].append(row)
    for row in step_rows:
        step_grouped[(row['baseline'], row['scenario'])].append(row)

    registry_by_name = {entry['name']: entry for entry in registry}
    for entry in registry:
        if entry['name'] not in IMPLEMENTED_BASELINES:
            for scenario in scenarios:
                rows_out.append(
                    {
                        'baseline': entry['name'],
                        'category': entry['category'],
                        'scenario': scenario,
                        'episodes': 0,
                        'success_rate': '',
                        'support_error': '',
                        'yaw_error': '',
                        'force_imbalance': '',
                        'travel_time_or_steps': '',
                        'control_smoothness': '',
                        'status': 'prior_result_available' if entry['name'] == 'Traditional MAPPO' else 'not_run',
                        'notes': entry['notes'],
                    }
                )
            continue
        for scenario in scenarios:
            erows = grouped.get((entry['name'], scenario), [])
            srows = step_grouped.get((entry['name'], scenario), [])
            failures = [str(row['done_reason']) for row in erows if row['done_reason'] != 'success']
            rows_out.append(
                {
                    'baseline': entry['name'],
                    'category': entry['category'],
                    'scenario': scenario,
                    'episodes': len(erows),
                    'success_rate': float(np.mean([bool(row['success']) for row in erows])) if erows else 0.0,
                    'support_error': _mean(erows, 'final_max_support_error'),
                    'yaw_error': _mean(erows, 'final_mean_yaw_error'),
                    'force_imbalance': _mean(erows, 'force_imbalance_mean_n'),
                    'force_imbalance_max': _max(erows, 'force_imbalance_max_n'),
                    'force_overload_count': int(np.sum([int(row.get('force_overload_count', 0)) for row in erows])),
                    'travel_time_or_steps': _mean(erows, 'steps'),
                    'control_smoothness': _mean(srows, 'delta_action_norm'),
                    'mean_cmd_v': _mean(erows, 'mean_cmd_v'),
                    'mean_actual_v': _mean(erows, 'mean_actual_v'),
                    'rate_limit_ratio': _mean(erows, 'rate_limit_ratio'),
                    'deadband_active_ratio': _mean(erows, 'deadband_active_ratio'),
                    'main_failure_reason': 'none' if not failures else Counter(failures).most_common(1)[0][0],
                    'status': 'evaluated',
                    'notes': registry_by_name[entry['name']]['notes'],
                }
            )
    return rows_out


def write_markdown_report(path: Path, registry: list[dict], method_rows: list[dict], scenarios: list[str], episodes: int) -> None:
    lines = [
        '# ISCC-Aligned Baseline Evaluation Report',
        '',
        f'Scenarios: {", ".join(scenarios)}',
        f'Episodes per implemented baseline/scenario: {episodes}',
        '',
        '## Registry Status',
        '',
        '| baseline | category | implemented | reportable | status |',
        '| --- | --- | ---: | ---: | --- |',
    ]
    for entry in registry:
        lines.append(f"| {entry['name']} | {entry['category']} | {entry['implemented']} | {entry['reportable']} | {entry['status']} |")
    lines.extend(['', '## Method Summary', '', '| baseline | scenario | success_rate | support_error | yaw_error | force_imbalance | steps | status |', '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |'])
    for row in method_rows:
        def fmt(value: Any) -> str:
            if value == '':
                return 'n/a'
            if isinstance(value, float):
                return f'{value:.6g}'
            return str(value)
        lines.append(
            f"| {row['baseline']} | {row['scenario']} | {fmt(row['success_rate'])} | {fmt(row['support_error'])} | {fmt(row['yaw_error'])} | {fmt(row['force_imbalance'])} | {fmt(row['travel_time_or_steps'])} | {row['status']} |"
        )
    lines.extend(
        [
            '',
            '## Interpretation',
            '',
            '- Virtual Structure is the payload-rigid-body support-target baseline and maps the existing payload rule controller to an academic model-based name.',
            '- Leader-Follower uses tracer2 as a virtual leader and follower offsets as the control reference, so it is not just a renamed Virtual Structure controller.',
            '- Traditional MAPPO is recorded from existing direct-MAPPO diagnostics; MADDPG and COMA are not run because no valid implementation/adapter exists in this repository.',
            '- Communication overhead is marked not applicable at this stage because this simulator currently has no transmission-mode action baseline.',
        ]
    )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = selected_scenarios(args.scenarios)
    registry = get_baseline_registry()
    write_registry_yaml(out_dir / 'baseline_registry.yaml')

    step_rows: list[dict] = []
    episode_rows: list[dict] = []
    episode_index = 0
    for entry in registry:
        if entry['name'] not in IMPLEMENTED_BASELINES:
            continue
        cls = IMPLEMENTED_BASELINES[entry['name']]
        for scenario_idx, scenario in enumerate(scenarios):
            env = WingTransportEnv(config_path=args.config, scenario_name=scenario, seed=args.seed_start + scenario_idx * 1000)
            if not args.keep_domain_randomization:
                disable_domain_randomization(env)
            baseline = cls(env)
            for local_ep in range(args.episodes):
                seed = args.seed_start + scenario_idx * 1000 + local_ep
                rows, summary = run_episode(env, baseline, scenario, episode_index, seed, entry['name'], entry['category'])
                step_rows.extend(rows)
                episode_rows.append(summary)
                episode_index += 1
    method_rows = build_method_summary(registry, episode_rows, step_rows, scenarios)
    write_csv(out_dir / 'baseline_step_metrics.csv', step_rows)
    write_csv(out_dir / 'baseline_episode_summary.csv', episode_rows)
    write_csv(out_dir / 'baseline_method_summary.csv', method_rows)
    write_markdown_report(out_dir / 'iscc_aligned_baseline_report.md', registry, method_rows, scenarios, args.episodes)
    print_table(method_rows)
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
