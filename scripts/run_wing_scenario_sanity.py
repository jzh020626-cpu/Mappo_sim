#!/usr/bin/env python3
"""Run scenario-wise rule-based sanity diagnostics for wing transport."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.custom_env.wing_diagnostics import (
    SCENARIOS,
    aggregate_by_scenario,
    collect_step_metrics,
    disable_domain_randomization,
    print_table,
    summarize_episode,
    write_csv,
)
from envs.custom_env.wing_rule_policy import WingRulePolicy
from envs.custom_env.wing_transport_env import WingTransportEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='all', help='scenario name or all')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'wing_three_agv_real_aligned.yaml'))
    parser.add_argument('--artifacts-dir', default=str(PROJECT_ROOT / 'artifacts'))
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def selected_scenarios(name: str) -> list[str]:
    if name == 'all':
        return list(SCENARIOS)
    if name not in SCENARIOS:
        raise SystemExit(f'unknown scenario {name!r}; valid={SCENARIOS + ["all"]}')
    return [name]


def run_episode(env: WingTransportEnv, scenario: str, episode: int, seed: int) -> tuple[list[dict], dict]:
    env.seed(seed)
    obs = env.reset(scenario)
    assert obs.shape == (env.agent_num, env.obs_dim)
    policy = WingRulePolicy(env)
    done = np.zeros(env.agent_num, dtype=bool)
    rows = []
    while not np.all(done):
        actions = policy.act()
        obs, rewards, done, infos = env.step(actions)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rewards))
        row = collect_step_metrics(env, episode=episode, seed=seed, done=bool(np.all(done)))
        rows.append(row)
    return rows, summarize_episode(rows, episode=episode, scenario=scenario, seed=seed)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.artifacts_dir) / f'wing_speed_slide_feasibility_{timestamp}'
    out_dir.mkdir(parents=True, exist_ok=False)
    step_rows: list[dict] = []
    summary_rows: list[dict] = []
    scenarios = selected_scenarios(args.scenario)
    episode_index = 0
    for scenario_index, scenario in enumerate(scenarios):
        env = WingTransportEnv(config_path=args.config, scenario_name=scenario, seed=args.seed + scenario_index * 1000)
        if not args.keep_domain_randomization:
            disable_domain_randomization(env)
        for local_ep in range(args.episodes):
            episode_seed = args.seed + scenario_index * 1000 + local_ep
            rows, summary = run_episode(env, scenario, episode=episode_index, seed=episode_seed)
            step_rows.extend(rows)
            summary_rows.append(summary)
            episode_index += 1
            print(summary)
    write_csv(out_dir / 'step_metrics.csv', step_rows)
    write_csv(out_dir / 'episode_summary.csv', summary_rows)
    aggregate_rows = aggregate_by_scenario(summary_rows)
    write_csv(out_dir / 'scenario_summary.csv', aggregate_rows)
    print()
    print('Scenario summary:')
    print_table(aggregate_rows)
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
