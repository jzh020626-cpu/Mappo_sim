"""Role-specific force-aware reward diagnostics for wing transport.

This module computes diagnostic per-agent rewards using a team/local/role
factorization. It is designed for reward audit and future residual MAPPO work.
By default it does not replace the environment training reward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RoleRewardResult:
    """Role reward diagnostic result."""

    team: float
    local: np.ndarray
    role: np.ndarray
    total: np.ndarray
    components: dict[str, float]
    include_in_training_reward: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            'team': float(self.team),
            'local': self.local.astype(float).tolist(),
            'role': self.role.astype(float).tolist(),
            'total': self.total.astype(float).tolist(),
            'components': dict(self.components),
            'include_in_training_reward': bool(self.include_in_training_reward),
        }


def compute_role_rewards(metrics: dict[str, Any], cfg: dict[str, Any] | None, robot_names: list[str]) -> RoleRewardResult:
    """Compute team/local/role reward diagnostics for three support roles."""
    cfg = dict(cfg or {})
    weights = dict(cfg.get('weights', {}))
    n_agents = len(robot_names)
    if n_agents != 3:
        raise ValueError(f'role reward currently expects three agents, got {n_agents}')

    support_errors = _array(metrics.get('support_errors', np.zeros(n_agents)), n_agents)
    yaw_errors = np.abs(_array(metrics.get('yaw_errors', np.zeros(n_agents)), n_agents))
    smoothness = _array(metrics.get('smoothness_per_agent', np.zeros(n_agents)), n_agents)
    force_proxy, force_rate, force_overload = _force_arrays(metrics, n_agents)
    slide_limit = _slide_limit_array(metrics, n_agents)

    progress = float(metrics.get('progress_delta', 0.0))
    global_support = float(metrics.get('mean_support_error', np.mean(support_errors)))
    payload_yaw = float(metrics.get('role_payload_yaw_error', metrics.get('mean_abs_yaw_error', np.mean(yaw_errors))))
    geometry = float(metrics.get('relative_formation_error', 0.0))
    terminal = float(metrics.get('terminal_residual', 0.0))
    failure = bool(metrics.get('failure', False))

    global_force = metrics.get('force_proxy', {}).get('global_metrics', {}) if isinstance(metrics.get('force_proxy', {}), dict) else {}
    force_imbalance = float(global_force.get('force_imbalance_n', 0.0))
    force_overload_any = bool(global_force.get('force_overload_any', False))

    norm_cfg = dict(cfg.get('component_normalization', {}) or {})
    norm_enabled = bool(norm_cfg.get('enabled', False))
    progress_reward = _norm_scalar(progress, norm_cfg, 'progress') if norm_enabled else progress
    global_support_reward = _norm_scalar(global_support, norm_cfg, 'support tracking') if norm_enabled else global_support
    support_errors_reward = _norm_array(support_errors, norm_cfg, 'support tracking') if norm_enabled else support_errors
    payload_yaw_reward = _norm_scalar(payload_yaw, norm_cfg, 'yaw tracking') if norm_enabled else payload_yaw
    yaw_errors_reward = _norm_array(yaw_errors, norm_cfg, 'yaw tracking') if norm_enabled else yaw_errors
    geometry_reward = _norm_scalar(geometry, norm_cfg, 'support tracking') if norm_enabled else geometry
    terminal_reward = _norm_scalar(terminal, norm_cfg, 'terminal residual') if norm_enabled else terminal
    force_imbalance_reward = _norm_scalar(force_imbalance, norm_cfg, 'force imbalance') if norm_enabled else force_imbalance
    force_proxy_reward = _norm_array(force_proxy, norm_cfg, 'force imbalance') if norm_enabled else force_proxy
    force_rate_reward = _norm_array(force_rate, norm_cfg, 'force rate') if norm_enabled else force_rate

    team = (
        _w(weights, 'progress') * progress_reward
        - _w(weights, 'support_global') * global_support_reward
        - _w(weights, 'yaw_global') * payload_yaw_reward
        - _w(weights, 'geometry') * geometry_reward
        - _w(weights, 'force_imbalance') * force_imbalance_reward
        - _w(weights, 'force_overload') * float(force_overload_any)
        - _w(weights, 'terminal') * terminal_reward
        - _w(weights, 'failure_penalty') * float(failure)
    )

    local = (
        -_w(weights, 'support_local') * support_errors_reward
        - _w(weights, 'yaw_local') * yaw_errors_reward
        - _w(weights, 'force_local') * force_proxy_reward
        - _w(weights, 'overload_local') * force_overload.astype(float)
        - _w(weights, 'force_rate') * force_rate_reward
        - _w(weights, 'slide_limit') * slide_limit.astype(float)
        - _w(weights, 'action_smooth') * smoothness
    )

    front_pair_support_balance = abs(float(support_errors_reward[0] - support_errors_reward[1]))
    front_pair_force_balance = abs(float(force_proxy_reward[0] - force_proxy_reward[1]))
    rear_yaw_force_coupling = payload_yaw_reward * float(force_proxy_reward[2])

    role = np.zeros(n_agents, dtype=np.float64)
    front_role = (
        -_w(weights, 'front_support_balance') * front_pair_support_balance
        - _w(weights, 'front_force_balance') * front_pair_force_balance
    )
    role[0] = front_role
    role[1] = front_role
    role[2] = (
        -_w(weights, 'rear_support') * support_errors[2]
        - _w(weights, 'rear_yaw') * payload_yaw
        - _w(weights, 'rear_force') * force_proxy[2]
        - _w(weights, 'rear_yaw_force') * rear_yaw_force_coupling
    )

    team_weight = float(cfg.get('team_weight', 0.60))
    local_weight = float(cfg.get('local_weight', 0.25))
    role_weight = float(cfg.get('role_weight', 0.15))
    total = team_weight * team + local_weight * local + role_weight * role

    components: dict[str, float] = {
        'reward_team': float(team),
        'front_pair_support_balance': float(front_pair_support_balance),
        'front_pair_force_balance': float(front_pair_force_balance),
        'rear_yaw_force_coupling': float(rear_yaw_force_coupling),
        'role_team_weight': team_weight,
        'role_local_weight': local_weight,
        'role_role_weight': role_weight,
        'role_reward_enabled': 1.0 if cfg.get('enabled', True) else 0.0,
        'role_reward_diagnostic_only': 1.0 if cfg.get('diagnostic_only', True) else 0.0,
        'role_reward_include_in_training_reward': 1.0 if cfg.get('include_in_training_reward', False) else 0.0,
        'role_penalty_support_global': -_w(weights, 'support_global') * global_support,
        'role_penalty_yaw_global': -_w(weights, 'yaw_global') * payload_yaw,
        'role_penalty_geometry': -_w(weights, 'geometry') * geometry,
        'role_penalty_force_imbalance': -_w(weights, 'force_imbalance') * force_imbalance,
        'role_penalty_force_overload': -_w(weights, 'force_overload') * float(force_overload_any),
        'component_normalization_enabled': 1.0 if norm_enabled else 0.0,
        'raw_support_component': float(global_support),
        'raw_yaw_component': float(payload_yaw),
        'raw_terminal_component': float(terminal),
        'raw_progress_component': float(progress),
        'raw_force_imbalance_component': float(force_imbalance),
        'raw_force_overload_component': float(force_overload_any),
        'raw_force_rate_component': float(np.mean(force_rate)) if force_rate.size else 0.0,
        'normalized_support_component': float(global_support_reward),
        'normalized_yaw_component': float(payload_yaw_reward),
        'normalized_terminal_component': float(terminal_reward),
        'normalized_progress_component': float(progress_reward),
        'normalized_force_imbalance_component': float(force_imbalance_reward),
        'normalized_force_overload_component': float(force_overload_any),
        'normalized_force_rate_component': float(np.mean(force_rate_reward)) if force_rate_reward.size else 0.0,
    }
    for idx, name in enumerate(robot_names):
        components[f'reward_local_{name}'] = float(local[idx])
        components[f'reward_role_{name}'] = float(role[idx])
        components[f'reward_total_{name}'] = float(total[idx])
        components[f'{name}_role_support_error'] = float(support_errors[idx])
        components[f'{name}_role_force_proxy_n'] = float(force_proxy[idx])
        components[f'{name}_role_force_rate_nps'] = float(force_rate[idx])
        components[f'{name}_role_slide_limit_flag'] = float(slide_limit[idx])

    if not np.all(np.isfinite(total)):
        raise FloatingPointError(f'role reward contains NaN/Inf: {total}')
    return RoleRewardResult(
        team=float(team),
        local=local.astype(np.float64),
        role=role.astype(np.float64),
        total=total.astype(np.float64),
        components=components,
        include_in_training_reward=bool(cfg.get('include_in_training_reward', False)),
    )


def flatten_role_reward_metrics(robot_names: list[str], result: RoleRewardResult) -> dict[str, float]:
    """Return a flat dictionary for CSV diagnostics."""
    return dict(result.components)


def _normalizer_scale(cfg: dict[str, Any], component_name: str) -> float:
    stats = cfg.get('component_stats', {}) if isinstance(cfg, dict) else {}
    item = stats.get(component_name, {}) if isinstance(stats, dict) else {}
    mode = str(cfg.get('mode', 'zscore')) if isinstance(cfg, dict) else 'zscore'
    key = 'robust_scale' if mode == 'zscore' else 'absmean_scale'
    try:
        scale = float(item.get(key, item.get('absmean_scale', item.get('robust_scale', 1.0))))
    except Exception:
        scale = 1.0
    if not np.isfinite(scale) or abs(scale) < 1e-9:
        return 1.0
    return abs(scale)


def _norm_scalar(value: Any, cfg: dict[str, Any], component_name: str) -> float:
    return float(value) / _normalizer_scale(cfg, component_name)


def _norm_array(values: np.ndarray, cfg: dict[str, Any], component_name: str) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) / _normalizer_scale(cfg, component_name)


def _w(weights: dict[str, Any], name: str) -> float:
    defaults = {
        'progress': 1.0,
        'support_global': 1.0,
        'yaw_global': 0.5,
        'geometry': 0.5,
        'force_imbalance': 0.05,
        'force_overload': 1.0,
        'terminal': 1.0,
        'failure_penalty': 1.0,
        'support_local': 1.0,
        'yaw_local': 0.3,
        'force_local': 0.01,
        'overload_local': 1.0,
        'force_rate': 0.01,
        'slide_limit': 1.0,
        'action_smooth': 0.01,
        'front_support_balance': 0.5,
        'front_force_balance': 0.05,
        'rear_support': 0.5,
        'rear_yaw': 0.5,
        'rear_force': 0.01,
        'rear_yaw_force': 0.001,
    }
    return float(weights.get(name, defaults[name]))


def _array(values: Any, n_agents: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return np.zeros(n_agents, dtype=np.float64)
    if arr.size != n_agents:
        raise ValueError(f'expected {n_agents} values, got {arr.size}')
    return arr


def _force_arrays(metrics: dict[str, Any], n_agents: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    force = metrics.get('force_proxy', {})
    per_agent = force.get('per_agent', {}) if isinstance(force, dict) else {}
    force_proxy = _array(per_agent.get('force_proxy_n', np.zeros(n_agents)), n_agents)
    force_rate = _array(per_agent.get('force_rate_nps', np.zeros(n_agents)), n_agents)
    overload = np.asarray(per_agent.get('force_overload_flag', np.zeros(n_agents, dtype=bool)), dtype=bool).reshape(-1)
    if overload.size == 0:
        overload = np.zeros(n_agents, dtype=bool)
    if overload.size != n_agents:
        raise ValueError(f'expected {n_agents} overload flags, got {overload.size}')
    return force_proxy, force_rate, overload


def _slide_limit_array(metrics: dict[str, Any], n_agents: int) -> np.ndarray:
    slides = metrics.get('slide_metrics', [])
    flags = np.zeros(n_agents, dtype=bool)
    if not isinstance(slides, list):
        return flags
    for idx in range(min(n_agents, len(slides))):
        item = slides[idx]
        if isinstance(item, dict):
            flags[idx] = bool(item.get('limit_flag', item.get('slide_limit_flag', False)))
    return flags
