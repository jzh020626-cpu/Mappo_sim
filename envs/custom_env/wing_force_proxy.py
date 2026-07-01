"""Support-force proxy diagnostics for payload-centric wing transport.

This module provides a transparent proxy, not a high-fidelity contact or finite
-element model. It turns support tracking error, support error rate, and slide-z
offset into monitorable force-like quantities for diagnostics and future reward
ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.custom_env.wing_slide_model import SlideState


@dataclass
class ForceProxyResult:
    """Per-agent and global force proxy outputs."""

    per_agent: dict[str, np.ndarray]
    global_metrics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            'per_agent': {key: value.tolist() for key, value in self.per_agent.items()},
            'global_metrics': dict(self.global_metrics),
        }


def compute_force_proxy(
    support_errors_m: np.ndarray,
    prev_support_errors_m: np.ndarray,
    dt: float,
    slide_states: list[SlideState],
    cfg: dict[str, Any] | None = None,
) -> ForceProxyResult:
    """Compute a diagnostic force proxy from support error and slide-z offset."""
    cfg = dict(cfg or {})
    support_errors = np.asarray(support_errors_m, dtype=np.float64)
    prev_errors = np.asarray(prev_support_errors_m, dtype=np.float64)
    if support_errors.shape != prev_errors.shape:
        raise ValueError(f'support error shape mismatch: {support_errors.shape} vs {prev_errors.shape}')
    if len(slide_states) != support_errors.shape[0]:
        raise ValueError('slide state count must match support error count')
    dt = max(1e-9, float(dt))

    nominal = float(cfg.get('nominal_force_n', 20.0))
    k_support = float(cfg.get('k_support_n_per_m', 200.0))
    d_support = float(cfg.get('d_support_n_per_mps', 20.0))
    k_slide_z = float(cfg.get('k_slide_z_n_per_mm', 0.05))
    force_limit = float(cfg.get('force_limit_n', 65.0))
    soft_limit = float(cfg.get('force_soft_limit_n', 45.0))
    imbalance_limit = float(cfg.get('imbalance_limit_n', 20.0))
    rate_limit = float(cfg.get('force_rate_limit_nps', 100.0))
    force_bias = _vector_cfg(cfg.get('diagnostic_force_bias_n', cfg.get('force_bias_n', 0.0)), support_errors.shape[0])

    support_rate = (support_errors - prev_errors) / dt
    z_offsets = np.asarray([state.z_mm - 100.0 for state in slide_states], dtype=np.float64)
    if cfg.get('z_nominal_mm') is not None:
        z_offsets = np.asarray([state.z_mm - float(cfg['z_nominal_mm']) for state in slide_states], dtype=np.float64)

    force_lateral = k_support * support_errors + d_support * np.abs(support_rate)
    force_vertical = nominal + k_slide_z * np.abs(z_offsets)
    force_proxy = force_vertical + force_lateral + force_bias
    force_rate = np.abs(k_support * support_rate)

    if not np.all(np.isfinite(force_proxy)):
        raise FloatingPointError(f'force proxy contains NaN/Inf: {force_proxy}')

    force_max = float(np.max(force_proxy)) if force_proxy.size else 0.0
    force_min = float(np.min(force_proxy)) if force_proxy.size else 0.0
    force_mean = float(np.mean(force_proxy)) if force_proxy.size else 0.0
    imbalance = force_max - force_min
    overload = force_proxy > force_limit
    soft_overload = force_proxy > soft_limit

    per_agent = {
        'force_proxy_n': force_proxy.astype(np.float64),
        'force_lateral_proxy_n': force_lateral.astype(np.float64),
        'force_vertical_proxy_n': force_vertical.astype(np.float64),
        'force_rate_nps': force_rate.astype(np.float64),
        'force_overload_flag': overload.astype(bool),
        'force_soft_overload_flag': soft_overload.astype(bool),
        'support_error_rate_mps': support_rate.astype(np.float64),
        'slide_z_offset_mm': z_offsets.astype(np.float64),
        'diagnostic_force_bias_n': force_bias.astype(np.float64),
    }
    global_metrics = {
        'force_mean_n': force_mean,
        'force_max_n': force_max,
        'force_min_n': force_min,
        'force_imbalance_n': float(imbalance),
        'force_imbalance_ratio': float(imbalance / max(1e-9, force_mean)),
        'force_overload_any': bool(np.any(overload)),
        'force_overload_count': int(np.sum(overload)),
        'force_soft_overload_any': bool(np.any(soft_overload)),
        'force_soft_overload_count': int(np.sum(soft_overload)),
        'force_rate_max_nps': float(np.max(force_rate)) if force_rate.size else 0.0,
        'force_rate_limit_exceeded': bool(np.any(force_rate > rate_limit)),
        'force_imbalance_limit_exceeded': bool(imbalance > imbalance_limit),
    }
    return ForceProxyResult(per_agent=per_agent, global_metrics=global_metrics)


def flatten_force_metrics(robot_names: list[str], result: ForceProxyResult) -> dict[str, Any]:
    """Flatten force proxy outputs for CSV diagnostics."""
    flat: dict[str, Any] = dict(result.global_metrics)
    per_agent = result.per_agent
    for idx, name in enumerate(robot_names):
        flat.update(
            {
                f'{name}_force_proxy_n': float(per_agent['force_proxy_n'][idx]),
                f'{name}_force_lateral_proxy_n': float(per_agent['force_lateral_proxy_n'][idx]),
                f'{name}_force_vertical_proxy_n': float(per_agent['force_vertical_proxy_n'][idx]),
                f'{name}_force_rate_nps': float(per_agent['force_rate_nps'][idx]),
                f'{name}_force_overload_flag': bool(per_agent['force_overload_flag'][idx]),
                f'{name}_force_soft_overload_flag': bool(per_agent['force_soft_overload_flag'][idx]),
                f'{name}_support_error_rate_mps': float(per_agent['support_error_rate_mps'][idx]),
                f'{name}_slide_z_offset_mm': float(per_agent['slide_z_offset_mm'][idx]),
                f'{name}_diagnostic_force_bias_n': float(per_agent['diagnostic_force_bias_n'][idx]),
            }
        )
    return flat


def _vector_cfg(value: Any, n_agents: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(n_agents, float(arr[0]), dtype=np.float64)
    if arr.size != n_agents:
        raise ValueError(f'expected {n_agents} force bias values, got {arr.size}')
    return arr.astype(np.float64)
