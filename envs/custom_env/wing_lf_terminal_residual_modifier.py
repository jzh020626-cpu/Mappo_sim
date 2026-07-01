"""LF-centered terminal-risk residual modifier.

Simulation-only wrapper. This module does not modify the LeaderFollower,
VirtualStructure, or TunedTinyResidual controller implementations. The modifier
is disabled by default and only adds a bounded residual to an LF backbone command
when explicitly enabled and terminal-risk gates pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ALLOWED_RESIDUAL_MODES = {'disabled', 'oracle_true_residual', 'predicted_true_residual'}
TERMINAL_SUBPHASES = {'terminal_entry', 'terminal_correction', 'terminal_dwell'}


@dataclass
class LFResidualModifierConfig:
    mode: str = 'disabled'
    delta_v_max: float = 0.005
    delta_w_max: float = 0.03
    residual_update_period_steps: int = 5
    residual_alpha_smoothing: float = 0.5
    minimum_activation_decisions: int = 2
    support_safety_threshold: float = 0.25
    force_safety_threshold: float = 5.0
    confidence_threshold: float = 0.0
    fallback_to_lf_on_safety_gate: bool = True
    v_limit: float | None = None
    w_limit: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ALLOWED_RESIDUAL_MODES:
            raise ValueError(f'unknown residual mode: {self.mode}')
        self.delta_v_max = float(self.delta_v_max)
        self.delta_w_max = float(self.delta_w_max)
        self.residual_update_period_steps = max(1, int(self.residual_update_period_steps))
        self.residual_alpha_smoothing = float(np.clip(self.residual_alpha_smoothing, 0.0, 1.0))
        self.minimum_activation_decisions = max(1, int(self.minimum_activation_decisions))
        self.support_safety_threshold = float(self.support_safety_threshold)
        self.force_safety_threshold = float(self.force_safety_threshold)
        self.confidence_threshold = float(self.confidence_threshold)


def _as_action(action: Any, *, agents: int = 3) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (agents, 2):
        raise ValueError(f'action shape {arr.shape} != ({agents}, 2)')
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f'action contains NaN/Inf: {arr}')
    return arr


def _bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


class LFTerminalResidualModifier:
    """Low-authority residual modifier around an LF backbone command."""

    def __init__(self, config: LFResidualModifierConfig | None = None, *, agents: int = 3):
        self.config = config if config is not None else LFResidualModifierConfig()
        self.agents = int(agents)
        self.reset()

    def reset(self) -> None:
        self._smoothed_residual = np.zeros((self.agents, 2), dtype=np.float64)
        self._pending_activation_count = 0
        self._active = False
        self._last_active = False
        self._active_duration_steps = 0
        self._last_update_step = -10**9

    def terminal_gate(self, context: dict[str, Any]) -> bool:
        if self.config.mode == 'disabled':
            return False
        if not _bool(context.get('is_terminal_zone', False)):
            return False
        subphase = str(context.get('terminal_subphase', 'terminal_correction'))
        if subphase not in TERMINAL_SUBPHASES:
            return False
        if _float(context.get('residual_confidence', 1.0), 1.0) < self.config.confidence_threshold:
            return False
        return True

    def safety_gate(self, context: dict[str, Any]) -> bool:
        support = _float(context.get('support_error_max', context.get('max_support_error', 0.0)), 0.0)
        force = _float(context.get('force_imbalance', context.get('force_imbalance_mean', 0.0)), 0.0)
        return bool(support <= self.config.support_safety_threshold and force <= self.config.force_safety_threshold)

    def clip_residual(self, residual: Any) -> tuple[np.ndarray, float]:
        raw = _as_action(residual, agents=self.agents)
        clipped = raw.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], -self.config.delta_v_max, self.config.delta_v_max)
        clipped[:, 1] = np.clip(clipped[:, 1], -self.config.delta_w_max, self.config.delta_w_max)
        denom = np.maximum(np.abs(raw), 1e-12)
        clip_ratio = float(np.mean(np.abs(clipped - raw) / denom)) if raw.size else 0.0
        return clipped, clip_ratio

    def _maybe_update_residual(self, residual: np.ndarray, step: int) -> bool:
        if int(step) - self._last_update_step < self.config.residual_update_period_steps:
            return False
        alpha = self.config.residual_alpha_smoothing
        previous = self._smoothed_residual.copy()
        self._smoothed_residual = alpha * residual + (1.0 - alpha) * self._smoothed_residual
        self._last_update_step = int(step)
        return bool(np.linalg.norm(self._smoothed_residual - previous) > 1e-9)

    def apply(self, lf_action: Any, residual: Any, *, context: dict[str, Any] | None = None, step: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        lf = _as_action(lf_action, agents=self.agents)
        ctx = dict(context or {})
        zero = np.zeros_like(lf)
        if self.config.mode == 'disabled':
            metrics = self._metrics(zero, zero, clip_ratio=0.0, active=False, fallback=False, safety_block=False, switch=False)
            metrics['hysteresis_pending_count'] = self._pending_activation_count
            metrics['residual_update_event'] = False
            metrics['terminal_gate_pass'] = False
            metrics['safety_gate_pass'] = True
            metrics['active_duration_steps'] = 0
            return lf.copy(), metrics

        terminal_ok = self.terminal_gate(ctx)
        safety_ok = self.safety_gate(ctx)
        safety_block = terminal_ok and not safety_ok
        gate_ok = terminal_ok and safety_ok
        if gate_ok:
            self._pending_activation_count += 1
        else:
            self._pending_activation_count = 0
            self._active_duration_steps = 0
            self._active = False
            if self.config.fallback_to_lf_on_safety_gate:
                self._smoothed_residual[:] = 0.0

        clipped, clip_ratio = self.clip_residual(residual)
        updated = False
        if gate_ok and self._pending_activation_count >= self.config.minimum_activation_decisions:
            self._active = True
            updated = self._maybe_update_residual(clipped, int(step))
            self._active_duration_steps += 1
        else:
            self._active = False
            if not gate_ok:
                self._smoothed_residual[:] = 0.0

        applied_residual = self._smoothed_residual.copy() if self._active else zero.copy()
        out = lf + applied_residual
        if self.config.v_limit is not None:
            out[:, 0] = np.clip(out[:, 0], -float(self.config.v_limit), float(self.config.v_limit))
        if self.config.w_limit is not None:
            out[:, 1] = np.clip(out[:, 1], -float(self.config.w_limit), float(self.config.w_limit))
        if not np.all(np.isfinite(out)):
            raise FloatingPointError(f'modified action contains NaN/Inf: {out}')
        switch = bool(self._active != self._last_active)
        self._last_active = bool(self._active)
        metrics = self._metrics(clipped, applied_residual, clip_ratio=clip_ratio, active=bool(self._active), fallback=bool(safety_block), safety_block=bool(safety_block), switch=switch)
        metrics['hysteresis_pending_count'] = int(self._pending_activation_count)
        metrics['residual_update_event'] = bool(updated)
        metrics['terminal_gate_pass'] = bool(terminal_ok)
        metrics['safety_gate_pass'] = bool(safety_ok)
        metrics['active_duration_steps'] = int(self._active_duration_steps)
        return out.astype(np.float64), metrics

    def _metrics(self, clipped: np.ndarray, applied: np.ndarray, *, clip_ratio: float, active: bool, fallback: bool, safety_block: bool, switch: bool) -> dict[str, Any]:
        return {
            'mode': self.config.mode,
            'residual_activation_active': bool(active),
            'fallback_to_lf': bool(fallback),
            'safety_gate_blocked': bool(safety_block),
            'applied_residual': np.asarray(applied, dtype=np.float64).copy(),
            'clipped_residual': np.asarray(clipped, dtype=np.float64).copy(),
            'mean_abs_delta_v': float(np.mean(np.abs(applied[:, 0]))) if applied.size else 0.0,
            'mean_abs_delta_w': float(np.mean(np.abs(applied[:, 1]))) if applied.size else 0.0,
            'max_abs_delta_v': float(np.max(np.abs(applied[:, 0]))) if applied.size else 0.0,
            'max_abs_delta_w': float(np.max(np.abs(applied[:, 1]))) if applied.size else 0.0,
            'clip_ratio': float(clip_ratio),
            'residual_switch_event': bool(switch),
            'cmd_vel_published': False,
            'slide_action_enabled': False,
            'learned_closed_loop_policy': False,
        }
