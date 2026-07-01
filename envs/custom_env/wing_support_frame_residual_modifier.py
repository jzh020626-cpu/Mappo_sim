"""Support-frame rotation residual modifier.

Simulation-only wrapper. It does not modify LF/VS/TR controller logic and is
explicitly disabled by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

ALLOWED_SUPPORT_FRAME_RESIDUAL_MODES = {'disabled', 'oracle_support_frame_residual', 'predicted_support_frame_residual'}
TERMINAL_SUBPHASES = {'pre_terminal', 'terminal_entry', 'terminal_correction', 'terminal_dwell', 'post_quality'}


@dataclass
class SupportFrameResidualModifierConfig:
    mode: str = 'disabled'
    delta_v_max: float = 0.005
    delta_w_max: float = 0.050
    smoothing_alpha: float = 0.5
    update_period_steps: int = 5
    minimum_activation_decisions: int = 3
    allow_earlier_activation: bool = False
    support_safety_threshold: float = 0.30
    force_safety_threshold: float = 8.0
    distortion_safety_threshold: float = 0.08
    fallback_to_lf: bool = True
    v_limit: float | None = None
    w_limit: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ALLOWED_SUPPORT_FRAME_RESIDUAL_MODES:
            raise ValueError(f'unknown support-frame residual mode: {self.mode}')
        self.delta_v_max = float(self.delta_v_max)
        self.delta_w_max = float(self.delta_w_max)
        self.smoothing_alpha = float(np.clip(self.smoothing_alpha, 0.0, 1.0))
        self.update_period_steps = max(1, int(self.update_period_steps))
        self.minimum_activation_decisions = max(1, int(self.minimum_activation_decisions))
        self.support_safety_threshold = float(self.support_safety_threshold)
        self.force_safety_threshold = float(self.force_safety_threshold)
        self.distortion_safety_threshold = float(self.distortion_safety_threshold)


def _f(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def _b(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y'}
    return bool(value)


def _as_action(action: Any, agents: int = 3) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (agents, 2):
        raise ValueError(f'action shape {arr.shape} != ({agents}, 2)')
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError('support-frame residual action contains NaN/Inf')
    return arr


class SupportFrameResidualModifier:
    """Low-authority residual wrapper for support-frame rotation targets."""

    def __init__(self, config: SupportFrameResidualModifierConfig | None = None, *, agents: int = 3):
        self.config = config if config is not None else SupportFrameResidualModifierConfig()
        self.agents = int(agents)
        self.reset()

    def reset(self) -> None:
        self._smoothed = np.zeros((self.agents, 2), dtype=np.float64)
        self._pending = 0
        self._active = False
        self._last_active = False
        self._last_update_step = -10**9
        self._active_duration = 0

    def activation_gate(self, context: dict[str, Any]) -> bool:
        if self.config.mode == 'disabled':
            return False
        terminal = _b(context.get('is_terminal_zone', False))
        earlier = _b(context.get('approaching_terminal', False)) and self.config.allow_earlier_activation
        if not (terminal or earlier):
            return False
        subphase = str(context.get('terminal_subphase', 'terminal_correction'))
        return subphase in TERMINAL_SUBPHASES

    def safety_gate(self, context: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
        support = _f(context.get('support_error_max', context.get('max_support_error', 0.0)))
        force = _f(context.get('force_imbalance', context.get('force_imbalance_mean', 0.0)))
        distortion = _f(context.get('support_frame_distortion_proxy', 0.0))
        blocks = {
            'support_gate_blocked': bool(support > self.config.support_safety_threshold),
            'force_gate_blocked': bool(force > self.config.force_safety_threshold),
            'distortion_gate_blocked': bool(distortion > self.config.distortion_safety_threshold),
        }
        return not any(blocks.values()), blocks

    def clip_residual(self, residual: Any) -> tuple[np.ndarray, float]:
        raw = _as_action(residual, self.agents)
        clipped = raw.copy()
        clipped[:, 0] = np.clip(clipped[:, 0], -self.config.delta_v_max, self.config.delta_v_max)
        clipped[:, 1] = np.clip(clipped[:, 1], -self.config.delta_w_max, self.config.delta_w_max)
        denom = np.maximum(np.abs(raw), 1e-12)
        return clipped, float(np.mean(np.abs(clipped - raw) / denom)) if raw.size else 0.0

    def _update(self, clipped: np.ndarray, step: int) -> bool:
        if int(step) - self._last_update_step < self.config.update_period_steps:
            return False
        old = self._smoothed.copy()
        alpha = self.config.smoothing_alpha
        self._smoothed = alpha * clipped + (1.0 - alpha) * self._smoothed
        self._last_update_step = int(step)
        return bool(np.linalg.norm(self._smoothed - old) > 1e-12)

    def apply(self, lf_action: Any, residual: Any, *, context: dict[str, Any] | None = None, step: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        lf = _as_action(lf_action, self.agents)
        zero = np.zeros_like(lf)
        ctx = dict(context or {})
        if self.config.mode == 'disabled':
            return lf.copy(), self._metrics(zero, zero, 0.0, False, False, {'support_gate_blocked': False, 'force_gate_blocked': False, 'distortion_gate_blocked': False}, False)

        activation_ok = self.activation_gate(ctx)
        safety_ok, blocks = self.safety_gate(ctx)
        gate_ok = bool(activation_ok and safety_ok)
        clipped, clip_ratio = self.clip_residual(residual)
        fallback = bool(activation_ok and not safety_ok and self.config.fallback_to_lf)
        if gate_ok:
            self._pending += 1
        else:
            self._pending = 0
            self._active_duration = 0
            self._active = False
            if self.config.fallback_to_lf:
                self._smoothed[:] = 0.0

        updated = False
        if gate_ok and self._pending >= self.config.minimum_activation_decisions:
            self._active = True
            updated = self._update(clipped, int(step))
            self._active_duration += 1
        else:
            self._active = False

        applied = self._smoothed.copy() if self._active else zero.copy()
        out = lf + applied
        if self.config.v_limit is not None:
            out[:, 0] = np.clip(out[:, 0], -float(self.config.v_limit), float(self.config.v_limit))
        if self.config.w_limit is not None:
            out[:, 1] = np.clip(out[:, 1], -float(self.config.w_limit), float(self.config.w_limit))
        if not np.all(np.isfinite(out)):
            raise FloatingPointError('support-frame modified action contains NaN/Inf')
        switch = bool(self._active != self._last_active)
        self._last_active = bool(self._active)
        metrics = self._metrics(clipped, applied, clip_ratio, bool(self._active), fallback, blocks, switch)
        metrics.update({
            'activation_gate_pass': bool(activation_ok),
            'safety_gate_pass': bool(safety_ok),
            'hysteresis_pending_count': int(self._pending),
            'residual_update_event': bool(updated),
            'active_duration_steps': int(self._active_duration),
        })
        return out.astype(np.float64), metrics

    def _metrics(self, clipped: np.ndarray, applied: np.ndarray, clip_ratio: float, active: bool, fallback: bool, blocks: dict[str, bool], switch: bool) -> dict[str, Any]:
        return {
            'mode': self.config.mode,
            'support_frame_residual_active': bool(active),
            'fallback_to_lf': bool(fallback),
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
            **blocks,
        }
