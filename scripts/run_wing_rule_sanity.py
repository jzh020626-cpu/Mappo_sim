#!/usr/bin/env python3
"""Run rule-based sanity episodes for the wing transport simulator."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.custom_env.wing_rule_policy import WingRulePolicy
from envs.custom_env.wing_transport_env import WingTransportEnv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--scenario', type=str, default='straight_transport')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', type=str, default=str(PROJECT_ROOT / 'configs' / 'wing_three_agv_real_aligned.yaml'))
    parser.add_argument('--artifacts-dir', type=str, default=str(PROJECT_ROOT / 'artifacts'))
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.artifacts_dir) / f'wing_rule_sanity_{timestamp}'
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'metrics.csv'
    rows = []
    trajectories = []
    env = WingTransportEnv(config_path=args.config, scenario_name=args.scenario, seed=args.seed)
    if args.scenario in {'straight_transport', 'scenario_0_straight_transport'} and not args.keep_domain_randomization:
        env.cfg['domain_randomization']['init_pose_noise_xy'] = 0.0
        env.cfg['domain_randomization']['init_yaw_noise_rad'] = 0.0
    print(f'obs_dim={env.obs_dim} state_dim={env.state_dim} action_dim={env.action_dim} agents={env.robot_names}')
    for ep in range(args.episodes):
        env.seed(args.seed + ep)
        obs = env.reset(args.scenario)
        assert obs.shape == (env.agent_num, env.obs_dim)
        policy = WingRulePolicy(env)
        done = np.zeros(env.agent_num, dtype=bool)
        infos = None
        trace = []
        while not np.all(done):
            actions = policy.act()
            obs, rewards, done, infos = env.step(actions)
            assert np.all(np.isfinite(obs))
            trace.append(np.concatenate([env.robot_state.reshape(-1), env.wing_pose, [env.path_progress]]))
        final_infos = infos or []
        mean_support = float(np.mean([item['support_error'] for item in final_infos])) if final_infos else float('nan')
        max_support = float(np.max([item['support_error'] for item in final_infos])) if final_infos else float('nan')
        path_progress = float(final_infos[0]['path_progress']) if final_infos else 0.0
        success = bool(final_infos[0]['success']) if final_infos else False
        done_reason = str(final_infos[0]['done_reason']) if final_infos else 'unknown'
        aoi = final_infos[0]['aoi'] if final_infos else {}
        finite_aoi = [float(v) for v in aoi.values() if np.isfinite(v)]
        row = {
            'episode': ep,
            'scenario': args.scenario,
            'success': success,
            'done_reason': done_reason,
            'steps': env.step_count,
            'mean_support_error': mean_support,
            'max_support_error': max_support,
            'path_progress': path_progress,
            'aoi_mean': float(np.mean(finite_aoi)) if finite_aoi else float('nan'),
            'aoi_max': float(np.max(finite_aoi)) if finite_aoi else float('nan'),
        }
        rows.append(row)
        trajectories.append(np.asarray(trace, dtype=np.float32))
        print(row)
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out_dir / 'trajectories.npz', **{f'episode_{i}': tr for i, tr in enumerate(trajectories)})
    print(f'wrote {csv_path}')
    if args.scenario in {'straight_transport', 'scenario_0_straight_transport'} and not all(row['success'] for row in rows):
        raise SystemExit('rule-based straight_transport sanity failed; do not proceed to training')


if __name__ == '__main__':
    main()
