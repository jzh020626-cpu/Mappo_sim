#!/usr/bin/env python3
"""Evaluate a saved light_mappo actor checkpoint on wing-transport scenarios."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from gym import spaces

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.algorithm.r_actor_critic import R_Actor
from config import get_config
from envs.custom_env.wing_diagnostics import (
    aggregate_by_scenario,
    collect_step_metrics,
    disable_domain_randomization,
    print_table,
    summarize_episode,
    write_csv,
)
from envs.custom_env.wing_transport_env import WingTransportEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--scenario', default='straight_transport')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', default=str(PROJECT_ROOT / 'configs' / 'wing_three_agv_real_aligned.yaml'))
    parser.add_argument('--artifacts-dir', default=str(PROJECT_ROOT / 'artifacts'))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--keep-domain-randomization', action='store_true')
    return parser.parse_args()


def build_actor(env: WingTransportEnv, model_dir: Path) -> R_Actor:
    parser = get_config()
    model_args = parser.parse_args([
        '--algorithm_name', 'mappo',
        '--env_name', 'wing_three_agv',
        '--experiment_name', 'wing_eval',
        '--hidden_size', '64',
        '--layer_N', '1',
    ])
    model_args.num_agents = env.agent_num
    model_args.scenario_name = 'wing_three_agv_real_aligned'
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env.obs_dim,), dtype=np.float32)
    act_space = spaces.Box(low=-np.ones(env.action_dim, dtype=np.float32), high=np.ones(env.action_dim, dtype=np.float32), shape=(env.action_dim,), dtype=np.float32)
    actor = R_Actor(model_args, obs_space, act_space, device=torch.device('cpu'))
    actor_path = model_dir / 'actor.pt'
    state_dict = torch.load(actor_path, map_location='cpu')
    actor.load_state_dict(state_dict)
    actor.eval()
    actor._eval_args = model_args  # type: ignore[attr-defined]
    return actor


def actor_action(actor: R_Actor, obs: np.ndarray, deterministic: bool) -> np.ndarray:
    args = actor._eval_args  # type: ignore[attr-defined]
    rnn_states = np.zeros((obs.shape[0], args.recurrent_N, args.hidden_size), dtype=np.float32)
    masks = np.ones((obs.shape[0], 1), dtype=np.float32)
    with torch.no_grad():
        actions, _, _ = actor(obs.astype(np.float32), rnn_states, masks, deterministic=deterministic)
    return actions.cpu().numpy().astype(np.float32)


def policy_to_physical_action(env: WingTransportEnv, actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if getattr(env, 'residual_enabled', False) or getattr(env, 'parameter_enabled', False):
        return actions
    return np.tanh(actions) * env.action_high


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
    return float(np.mean(vals)) if vals else float('nan')


def _sum(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
    return float(np.sum(vals)) if vals else 0.0


def _max(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
    return float(np.max(vals)) if vals else float('nan')


def _min(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
    return float(np.min(vals)) if vals else float('nan')


def build_eval_summary(summary_rows: list[dict[str, Any]], step_rows: list[dict[str, Any]], scenario_rows: list[dict[str, Any]]) -> dict[str, Any]:
    done_counts = Counter(str(row['done_reason']) for row in summary_rows)
    robot_names = ['tracer1', 'tracer2', 'tracer3']
    abs_cmd_w = []
    abs_actual_w = []
    zero_v = []
    zero_w = []
    for row in step_rows:
        for name in robot_names:
            abs_cmd_w.append(abs(float(row[f'{name}_w_cmd'])))
            abs_actual_w.append(abs(float(row[f'{name}_w_actual'])))
            zero_v.append(abs(float(row[f'{name}_v_actual'])) <= 1e-12)
            zero_w.append(abs(float(row[f'{name}_w_actual'])) <= 1e-12)
    reward_sf = []
    for ep in summary_rows:
        ep_rows = [r for r in step_rows if int(r['episode']) == int(ep['episode'])]
        reward_sf.append({'reward_success_or_failure_sum': _sum(ep_rows, 'r_success_or_failure')})
    scenario = scenario_rows[0] if scenario_rows else {}
    return {
        'episodes': len(summary_rows),
        'success_rate': float(np.mean([bool(row['success']) for row in summary_rows])) if summary_rows else 0.0,
        'done_reason_distribution': dict(done_counts),
        'dominant_done_reason': done_counts.most_common(1)[0][0] if done_counts else 'none',
        'final_progress': _mean(summary_rows, 'final_path_progress'),
        'path_finished_ratio': float(np.mean([bool(row['path_finished']) for row in summary_rows])) if summary_rows else 0.0,
        'mean_episode_return': _mean(summary_rows, 'episode_return'),
        'mean_support_error': _mean(summary_rows, 'mean_support_error'),
        'final_mean_support_error': _mean(summary_rows, 'final_mean_support_error'),
        'final_max_support_error': _max(summary_rows, 'final_max_support_error'),
        'mean_yaw_error': _mean(summary_rows, 'mean_yaw_error'),
        'final_mean_yaw_error': _mean(summary_rows, 'final_mean_yaw_error'),
        'final_max_yaw_error': _max(summary_rows, 'final_max_yaw_error'),
        'rel_formation_error_mean': _mean(summary_rows, 'rel_formation_error_mean'),
        'rel_formation_error_max': _max(summary_rows, 'rel_formation_error_max'),
        'mean_cmd_v': _mean(summary_rows, 'mean_cmd_v'),
        'mean_actual_v': _mean(summary_rows, 'mean_actual_v'),
        'mean_cmd_w': float(np.mean(abs_cmd_w)) if abs_cmd_w else float('nan'),
        'mean_actual_w': float(np.mean(abs_actual_w)) if abs_actual_w else float('nan'),
        'action_norm_mean': _mean(step_rows, 'action_norm'),
        'action_norm_max': _max(step_rows, 'action_norm'),
        'mean_residual_norm': _mean(summary_rows, 'mean_residual_norm'),
        'max_residual_norm': _max(summary_rows, 'max_residual_norm'),
        'residual_saturation_ratio': _mean(summary_rows, 'residual_saturation_ratio'),
        'mean_residual_rate': _mean(summary_rows, 'mean_residual_rate'),
        'residual_penalty_total': _mean(summary_rows, 'residual_penalty_total'),
        'residual_penalty_mean': _mean(summary_rows, 'residual_penalty_mean'),
        'residual_rate_penalty_total': _mean(summary_rows, 'residual_rate_penalty_total'),
        'residual_saturation_penalty_total': _mean(summary_rows, 'residual_saturation_penalty_total'),
        'mean_delta_v': _mean(summary_rows, 'mean_delta_v'),
        'mean_delta_w': _mean(summary_rows, 'mean_delta_w'),
        'mean_abs_delta_v': _mean(summary_rows, 'mean_abs_delta_v'),
        'mean_abs_delta_w': _mean(summary_rows, 'mean_abs_delta_w'),
        'mean_base_cmd_v': _mean(summary_rows, 'mean_base_cmd_v'),
        'mean_base_cmd_w': _mean(summary_rows, 'mean_base_cmd_w'),
        'mean_final_cmd_v': _mean(summary_rows, 'mean_final_cmd_v'),
        'mean_final_cmd_w': _mean(summary_rows, 'mean_final_cmd_w'),
        'mean_speed_scale': _mean(summary_rows, 'mean_speed_scale'),
        'p95_speed_scale': _mean(summary_rows, 'p95_speed_scale'),
        'mean_yaw_gain_scale': _mean(summary_rows, 'mean_yaw_gain_scale'),
        'p95_yaw_gain_scale': _mean(summary_rows, 'p95_yaw_gain_scale'),
        'mean_support_gain_scale': _mean(summary_rows, 'mean_support_gain_scale'),
        'p95_support_gain_scale': _mean(summary_rows, 'p95_support_gain_scale'),
        'mean_force_balance_gain': _mean(summary_rows, 'mean_force_balance_gain'),
        'p95_force_balance_gain': _mean(summary_rows, 'p95_force_balance_gain'),
        'parameter_saturation_ratio': _mean(summary_rows, 'parameter_saturation_ratio'),
        'parameter_rate_mean': _mean(summary_rows, 'parameter_rate_mean'),
        'parameter_penalty_total': _mean(summary_rows, 'parameter_penalty_total'),
        'default_like_parameter_ratio': _mean(summary_rows, 'default_like_parameter_ratio'),
        'clamp_ratio': _mean(summary_rows, 'clamp_ratio'),
        'rate_limit_ratio': _mean(summary_rows, 'rate_limit_ratio'),
        'deadband_active_ratio': _mean(summary_rows, 'deadband_active_ratio'),
        'low_speed_region_ratio': _mean(summary_rows, 'low_speed_region_ratio'),
        'v_actual_zero_ratio': float(np.mean(zero_v)) if zero_v else float('nan'),
        'w_actual_zero_ratio': float(np.mean(zero_w)) if zero_w else float('nan'),
        'reward_progress_sum': _mean(summary_rows, 'reward_progress_sum'),
        'reward_support_sum': _mean(summary_rows, 'reward_support_sum'),
        'reward_rel_sum': _mean(summary_rows, 'reward_rel_sum'),
        'reward_yaw_sum': _mean(summary_rows, 'reward_yaw_sum'),
        'reward_smooth_sum': _mean(summary_rows, 'reward_smooth_sum'),
        'reward_terminal_sum': _mean(summary_rows, 'reward_terminal_sum'),
        'reward_stale_sum': _mean(summary_rows, 'reward_stale_sum'),
        'reward_success_or_failure_sum': _mean(reward_sf, 'reward_success_or_failure_sum'),
        'force_imbalance_mean': _mean(summary_rows, 'force_imbalance_mean_n'),
        'force_imbalance_max': _max(summary_rows, 'force_imbalance_max_n'),
        'force_overload_count': _sum(summary_rows, 'force_overload_count'),
        'force_overload_any_rate': float(np.mean([bool(row.get('force_overload_any', False)) for row in summary_rows])) if summary_rows else 0.0,
        'force_max_n': _max(step_rows, 'force_max_n'),
        'force_min_n': _min(step_rows, 'force_min_n'),
        'mean_front_pair_force_balance': _mean(summary_rows, 'mean_front_pair_force_balance'),
        'mean_front_pair_support_balance': _mean(summary_rows, 'mean_front_pair_support_balance'),
        'mean_rear_yaw_force_coupling': _mean(summary_rows, 'mean_rear_yaw_force_coupling'),
        'mean_reward_team': _mean(summary_rows, 'mean_reward_team'),
        'mean_reward_local_tracer1': _mean(summary_rows, 'mean_reward_local_tracer1'),
        'mean_reward_local_tracer2': _mean(summary_rows, 'mean_reward_local_tracer2'),
        'mean_reward_local_tracer3': _mean(summary_rows, 'mean_reward_local_tracer3'),
        'mean_reward_role_tracer1': _mean(summary_rows, 'mean_reward_role_tracer1'),
        'mean_reward_role_tracer2': _mean(summary_rows, 'mean_reward_role_tracer2'),
        'mean_reward_role_tracer3': _mean(summary_rows, 'mean_reward_role_tracer3'),
        'mean_reward_total_tracer1': _mean(summary_rows, 'mean_reward_total_tracer1'),
        'mean_reward_total_tracer2': _mean(summary_rows, 'mean_reward_total_tracer2'),
        'mean_reward_total_tracer3': _mean(summary_rows, 'mean_reward_total_tracer3'),
        'reward_component_scale_ratio': _mean(summary_rows, 'reward_component_scale_ratio'),
        'dominant_reward_penalty_component': Counter(str(row.get('dominant_reward_penalty_component', 'none')) for row in summary_rows).most_common(1)[0][0] if summary_rows else 'none',
        'stale_exposure_ratio': _mean(summary_rows, 'stale_exposure_ratio'),
        'watchdog_stop_count': _mean(summary_rows, 'watchdog_stop_count'),
        'cmd_aoi_mean': _mean(step_rows, 'cmd_aoi_mean'),
        'pose_aoi_mean': float(np.mean([_mean(step_rows, f'{name}_pose_aoi') for name in robot_names])),
        'wing_aoi_mean': _mean(step_rows, 'wing_aoi'),
        'scenario_summary': scenario,
    }


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.artifacts_dir) / f'wing_short_mappo_{timestamp}'
    out_dir.mkdir(parents=True, exist_ok=bool(args.output_dir))
    env = WingTransportEnv(config_path=args.config, scenario_name=args.scenario, seed=args.seed)
    if not args.keep_domain_randomization:
        disable_domain_randomization(env)
    actor = build_actor(env, Path(args.model_dir))
    step_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for ep in range(args.episodes):
        seed = args.seed + ep
        env.seed(seed)
        obs = env.reset(args.scenario)
        done = np.zeros(env.agent_num, dtype=bool)
        episode_rows = []
        while not np.all(done):
            policy_actions = actor_action(actor, obs, deterministic=args.deterministic)
            actions = policy_to_physical_action(env, policy_actions)
            obs, rewards, done, infos = env.step(actions)
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(rewards))
            row = collect_step_metrics(env, episode=ep, seed=seed, done=bool(np.all(done)))
            episode_rows.append(row)
            step_rows.append(row)
        summary = summarize_episode(episode_rows, episode=ep, scenario=args.scenario, seed=seed)
        summary_rows.append(summary)
        print(summary)
    scenario_rows = aggregate_by_scenario(summary_rows)
    write_csv(out_dir / 'eval_step_metrics.csv', step_rows)
    write_csv(out_dir / 'eval_episode_summary.csv', summary_rows)
    write_csv(out_dir / 'eval_scenario_summary.csv', scenario_rows)
    eval_summary = build_eval_summary(summary_rows, step_rows, scenario_rows)
    (out_dir / 'eval_summary.json').write_text(json.dumps(eval_summary, indent=2, sort_keys=True), encoding='utf-8')
    print()
    print('Scenario summary:')
    print_table(scenario_rows)
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    main()
