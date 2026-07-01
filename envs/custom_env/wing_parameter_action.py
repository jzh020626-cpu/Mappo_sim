"""Controller-parameter action mapping and penalties for wing transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PARAMETER_NAMES = (
    'speed_scale',
    'yaw_gain_scale',
    'support_gain_scale',
    'force_balance_gain',
)


@dataclass
class ParameterActionResult:
    """Mapped parameter action result."""

    values: np.ndarray
    bounded_raw: np.ndarray
    saturation_flags: np.ndarray


def _action_dim_from_cfg(cfg: dict[str, Any]) -> int:
    dim = int(cfg.get('action_dim', 4))
    if dim not in (3, 4):
        raise ValueError(f'parameter action_dim must be 3 or 4, got {dim}')
    return dim


def map_parameter_action(raw_action: Any, cfg: dict[str, Any]) -> ParameterActionResult:
    """Map policy outputs to bounded controller parameters.

    `action_dim=4` maps all parameters. `action_dim=3` freezes
    force_balance_gain at the configured default, used by slow bounded parameter
    adaptation.
    """
    raw = np.asarray(raw_action, dtype=np.float64)
    action_dim = _action_dim_from_cfg(cfg)
    if raw.ndim != 2 or raw.shape[1] != action_dim:
        raise ValueError(f'parameter action must have shape [n_agents, {action_dim}], got {raw.shape}')
    bounded = np.tanh(raw)
    mins4 = np.asarray([
        float(cfg.get('speed_scale_min', 0.85)),
        float(cfg.get('yaw_gain_min', 0.70)),
        float(cfg.get('support_gain_min', 0.80)),
        float(cfg.get('force_balance_gain_min', 0.0)),
    ], dtype=np.float64)
    maxs4 = np.asarray([
        float(cfg.get('speed_scale_max', 1.10)),
        float(cfg.get('yaw_gain_max', 1.30)),
        float(cfg.get('support_gain_max', 1.20)),
        float(cfg.get('force_balance_gain_max', 1.0)),
    ], dtype=np.float64)
    defaults4 = default_parameter_vector(cfg)
    values = np.tile(defaults4, (raw.shape[0], 1))
    bounded4 = np.zeros((raw.shape[0], 4), dtype=np.float64)
    bounded4[:, :action_dim] = bounded
    if action_dim == 4 and not bool(cfg.get('force_balance_gain_enabled', True)):
        bounded4[:, 3] = 0.0
    for j in range(action_dim):
        if j == 3 and not bool(cfg.get('force_balance_gain_enabled', True)):
            values[:, j] = defaults4[j]
            continue
        pos = bounded[:, j] >= 0.0
        values[pos, j] = defaults4[j] + bounded[pos, j] * (maxs4[j] - defaults4[j])
        values[~pos, j] = defaults4[j] + bounded[~pos, j] * (defaults4[j] - mins4[j])
    if action_dim == 3:
        values[:, 3] = defaults4[3]
    values = np.clip(values, mins4, maxs4)
    saturation_threshold = float(cfg.get('saturation_threshold', 0.98))
    saturation_flags = np.any(np.abs(bounded) >= saturation_threshold, axis=1)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f'parameter action contains NaN/Inf: {values}')
    return ParameterActionResult(values=values.astype(np.float64), bounded_raw=bounded4, saturation_flags=saturation_flags)


def default_parameter_vector(cfg: dict[str, Any]) -> np.ndarray:
    """Return default parameter vector for the rule-equivalent controller."""
    return np.asarray([
        float(cfg.get('default_speed_scale', 1.0)),
        float(cfg.get('default_yaw_gain_scale', 1.0)),
        float(cfg.get('default_support_gain_scale', 1.0)),
        float(cfg.get('default_force_balance_gain', 0.0)),
    ], dtype=np.float64)


def default_parameter_values(n_agents: int, cfg: dict[str, Any]) -> np.ndarray:
    """Return default parameters for all agents."""
    return np.tile(default_parameter_vector(cfg), (int(n_agents), 1)).astype(np.float64)


def compute_parameter_penalty(
    values: Any,
    previous_values: Any,
    saturation_flags: Any,
    cfg: dict[str, Any] | None,
    action_cfg: dict[str, Any] | None,
    dt: float,
) -> dict[str, Any]:
    """Compute per-agent parameter deviation, rate, and saturation penalty."""
    cfg = dict(cfg or {})
    action_cfg = dict(action_cfg or {})
    values = np.asarray(values, dtype=np.float64)
    previous = np.asarray(previous_values, dtype=np.float64)
    saturation = np.asarray(saturation_flags, dtype=bool).reshape(-1)
    n_agents = values.shape[0]
    if values.shape != (n_agents, 4) or previous.shape != values.shape:
        raise ValueError(f'invalid parameter value shapes: values={values.shape}, previous={previous.shape}')
    defaults = default_parameter_values(n_agents, action_cfg)
    enabled = bool(cfg.get('enabled', False))
    rate = (values - previous) / max(1e-9, float(dt))
    if not enabled:
        return _zero_penalty(n_agents, values, defaults, rate, saturation, action_cfg)
    speed = float(cfg.get('speed_scale_l2', 0.0)) * (values[:, 0] - defaults[:, 0]) ** 2
    yaw = float(cfg.get('yaw_gain_l2', 0.0)) * (values[:, 1] - defaults[:, 1]) ** 2
    support = float(cfg.get('support_gain_l2', 0.0)) * (values[:, 2] - defaults[:, 2]) ** 2
    force = float(cfg.get('force_gain_l2', 0.0)) * (values[:, 3] - defaults[:, 3]) ** 2
    rate_penalty = float(cfg.get('parameter_rate_l2', 0.0)) * np.sum(rate ** 2, axis=1)
    saturation_penalty = float(cfg.get('parameter_saturation_penalty', 0.0)) * saturation.astype(np.float64)
    per_agent = speed + yaw + support + force + rate_penalty + saturation_penalty
    if not np.all(np.isfinite(per_agent)):
        raise FloatingPointError(f'parameter penalty contains NaN/Inf: {per_agent}')
    return _pack_penalty(True, per_agent, values, defaults, rate, saturation, speed, yaw, support, force, rate_penalty, saturation_penalty, action_cfg)


def default_like_ratio(values: Any, cfg: dict[str, Any]) -> float:
    """Ratio of agents whose parameters are close to the default controller."""
    values = np.asarray(values, dtype=np.float64)
    defaults = default_parameter_values(values.shape[0], cfg)
    checks = (
        (np.abs(values[:, 0] - defaults[:, 0]) < 0.01)
        & (np.abs(values[:, 1] - defaults[:, 1]) < 0.02)
        & (np.abs(values[:, 2] - defaults[:, 2]) < 0.02)
    )
    if bool(cfg.get('force_balance_gain_enabled', _action_dim_from_cfg(cfg) == 4)):
        checks = checks & (np.abs(values[:, 3] - defaults[:, 3]) < 0.02)
    return float(np.mean(checks)) if checks.size else 0.0


def _zero_penalty(n_agents: int, values: np.ndarray, defaults: np.ndarray, rate: np.ndarray, saturation: np.ndarray, action_cfg: dict[str, Any]) -> dict[str, Any]:
    zeros = np.zeros(n_agents, dtype=np.float64)
    return _pack_penalty(False, zeros, values, defaults, rate, saturation, zeros, zeros, zeros, zeros, zeros, zeros, action_cfg)


def _pack_penalty(
    enabled: bool,
    per_agent: np.ndarray,
    values: np.ndarray,
    defaults: np.ndarray,
    rate: np.ndarray,
    saturation: np.ndarray,
    speed: np.ndarray,
    yaw: np.ndarray,
    support: np.ndarray,
    force: np.ndarray,
    rate_penalty: np.ndarray,
    saturation_penalty: np.ndarray,
    action_cfg: dict[str, Any],
) -> dict[str, Any]:
    return {
        'parameter_penalty_enabled': bool(enabled),
        'parameter_penalty_per_agent': per_agent.astype(np.float64),
        'parameter_penalty_total': float(np.sum(per_agent)),
        'parameter_penalty_mean': float(np.mean(per_agent)) if per_agent.size else 0.0,
        'parameter_speed_scale_l2_total': float(np.sum(speed)),
        'parameter_yaw_gain_l2_total': float(np.sum(yaw)),
        'parameter_support_gain_l2_total': float(np.sum(support)),
        'parameter_force_gain_l2_total': float(np.sum(force)),
        'parameter_rate_penalty_total': float(np.sum(rate_penalty)),
        'parameter_saturation_penalty_total': float(np.sum(saturation_penalty)),
        'parameter_rate_mean': float(np.mean(np.linalg.norm(rate, axis=1))) if rate.size else 0.0,
        'parameter_saturation_ratio': float(np.mean(saturation)) if saturation.size else 0.0,
        'default_like_parameter_ratio': default_like_ratio(values, action_cfg) if values.size else 0.0,
    }
