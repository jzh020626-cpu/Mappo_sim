"""Actuator response helpers for task-level AGV velocity commands."""

from __future__ import annotations

from typing import Any

import numpy as np


def default_deadband_flags(agent_num: int) -> dict[str, np.ndarray]:
    """Return all-false actuator-region flags for agent_num robots."""
    return {
        'v_deadband_active': np.zeros(agent_num, dtype=bool),
        'w_deadband_active': np.zeros(agent_num, dtype=bool),
        'v_low_speed_region_active': np.zeros(agent_num, dtype=bool),
        'w_low_speed_region_active': np.zeros(agent_num, dtype=bool),
        'low_speed_region_active': np.zeros(agent_num, dtype=bool),
    }


def apply_deadband(commands: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Map commanded [v, omega] into actual chassis response.

    The deadband model is intentionally simple and deterministic. It represents
    a task-level low-speed actuator proxy, not a calibrated motor model.
    """
    cmd = np.asarray(commands, dtype=np.float64)
    if cmd.ndim != 2 or cmd.shape[1] != 2:
        raise ValueError(f'commands must have shape [n_agents, 2], got {cmd.shape}')
    flags = default_deadband_flags(cmd.shape[0])
    if not bool(cfg.get('enable_deadband', False)):
        return cmd.copy(), flags

    actual = cmd.copy()
    low_speed_gain = float(cfg.get('low_speed_gain', 1.0))
    v_actual, v_dead, v_low = _axis_deadband(
        cmd[:, 0], float(cfg['v_deadband']), float(cfg['v_min_effective']), low_speed_gain
    )
    w_actual, w_dead, w_low = _axis_deadband(
        cmd[:, 1], float(cfg['w_deadband']), float(cfg['w_min_effective']), low_speed_gain
    )
    actual[:, 0] = v_actual
    actual[:, 1] = w_actual
    flags['v_deadband_active'] = v_dead
    flags['w_deadband_active'] = w_dead
    flags['v_low_speed_region_active'] = v_low
    flags['w_low_speed_region_active'] = w_low
    flags['low_speed_region_active'] = np.logical_or(v_low, w_low)
    return actual, flags


def _axis_deadband(values: np.ndarray, deadband: float, min_effective: float, gain: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    abs_values = np.abs(values)
    nonzero = abs_values > 1e-12
    deadband_active = np.logical_and(nonzero, abs_values < deadband)
    low_speed_active = np.logical_and(abs_values >= deadband, abs_values < min_effective)
    actual = values.copy()
    actual[deadband_active] = 0.0
    actual[low_speed_active] = gain * actual[low_speed_active]
    return actual, deadband_active, low_speed_active
