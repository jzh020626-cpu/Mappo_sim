"""Task-level reward and termination helpers for wing transport MAPPO."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardResult:
    reward: float
    components: dict[str, float]


def phase_stale_tau(phase: str) -> dict[str, float]:
    """Phase-dependent AoI thresholds in seconds for risk-weighted stale penalty."""
    if phase in {'slide_align', 'approach'}:
        return {'pose': 0.10, 'wing': 0.10, 'cmd': 0.15, 'terminal': 0.12}
    if phase == 'transport':
        return {'pose': 0.18, 'wing': 0.18, 'cmd': 0.22, 'terminal': 0.25}
    if phase == 'level_recenter':
        return {'pose': 0.14, 'wing': 0.14, 'cmd': 0.18, 'terminal': 0.18}
    return {'pose': 0.20, 'wing': 0.20, 'cmd': 0.25, 'terminal': 0.25}


def compute_reward(metrics: dict, weights: dict) -> RewardResult:
    """Compute a cooperative team reward from task-level components."""
    progress = float(metrics['progress_delta'])
    support = float(metrics['mean_support_error'])
    rel = float(metrics['relative_formation_error'])
    yaw = float(metrics['mean_abs_yaw_error'])
    smooth = float(metrics['smoothness'])
    terminal = float(metrics['terminal_residual'])
    terminal_enabled = bool(metrics.get('terminal_reward_enabled', False))
    terminal_weight_effective = float(weights.get('w_terminal', 1.0)) if terminal_enabled else 0.0
    force_enabled = bool(metrics.get('force_reward_enabled', False))
    force_metrics = metrics.get('force_proxy', {}).get('global_metrics', {}) if isinstance(metrics.get('force_proxy', {}), dict) else {}
    force_soft_overload = float(force_metrics.get('force_soft_overload_count', 0.0))
    force_imbalance = float(force_metrics.get('force_imbalance_n', 0.0))

    tau = phase_stale_tau(str(metrics['phase']))
    stale_penalty = 0.0
    for key, value in metrics['aoi'].items():
        family = key.split('_')[0]
        threshold = tau.get(family, 0.20)
        stale_penalty += max(0.0, float(value) - threshold)

    components = {
        'progress': progress,
        'support': -support,
        'relative': -rel,
        'yaw': -yaw,
        'smooth': -smooth,
        'terminal': -terminal if terminal_enabled else 0.0,
        'stale': -stale_penalty,
        'force': -(force_soft_overload + 0.01 * force_imbalance) if force_enabled else 0.0,
        'force_reward_enabled': 1.0 if force_enabled else 0.0,
        'success_or_failure': 0.0,
        'terminal_reward_enabled': 1.0 if terminal_enabled else 0.0,
        'terminal_residual': terminal,
        'terminal_weight_effective': terminal_weight_effective,
    }
    reward = (
        float(weights.get('w_progress', 1.0)) * components['progress']
        + float(weights.get('w_support', 1.0)) * components['support']
        + float(weights.get('w_rel', 1.0)) * components['relative']
        + float(weights.get('w_yaw', 1.0)) * components['yaw']
        + float(weights.get('w_smooth', 1.0)) * components['smooth']
        + terminal_weight_effective * components['terminal']
        + float(weights.get('w_stale', 1.0)) * components['stale']
        + float(weights.get('w_force', 1.0)) * components['force']
    )
    if metrics.get('success', False):
        components['success_or_failure'] = float(weights.get('success_bonus', 0.0))
        reward += components['success_or_failure']
    elif metrics.get('failure', False):
        components['success_or_failure'] = float(weights.get('failure_penalty', 0.0))
        reward += components['success_or_failure']
    components['total'] = float(reward)
    return RewardResult(float(reward), components)
