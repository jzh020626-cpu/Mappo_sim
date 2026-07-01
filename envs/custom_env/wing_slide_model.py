"""Three-axis slide-table diagnostic model for wing transport.

The model mirrors only the task-level semantics needed by the Python simulator:
three-axis position and velocity state, position limits, compensation velocity
limits, locked mode, and a command watchdog. It does not call ROS2 or hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


MODES = {'LOCKED', 'IDLE', 'POSITION', 'SPEED', 'COMPENSATION', 'WATCHDOG_STOP', 'LIMIT_STOP'}


@dataclass
class SlideState:
    """Three-axis slide state in millimeters and millimeters per second."""

    x_mm: float
    y_mm: float
    z_mm: float
    vx_mmps: float
    vy_mmps: float
    vz_mmps: float
    mode: str
    reached_target: bool
    can_online: bool
    limit_flag: bool
    watchdog_flag: bool
    cmd_age_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlideModel:
    """Task-level abstraction of one three-axis slide table."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = dict(cfg or {})
        self.enabled = bool(self.cfg.get('model_enabled', True))
        self.x_min = float(self.cfg.get('x_min_mm', 0.0))
        self.x_max = float(self.cfg.get('x_max_mm', 278.0))
        self.y_min = float(self.cfg.get('y_min_mm', 0.0))
        self.y_max = float(self.cfg.get('y_max_mm', 277.0))
        self.z_min = float(self.cfg.get('z_min_mm', 0.0))
        self.z_max = float(self.cfg.get('z_max_mm', 200.0))
        self.x_nominal = float(self.cfg.get('x_nominal_mm', 139.0))
        self.y_nominal = float(self.cfg.get('y_nominal_mm', 138.5))
        self.z_nominal = float(self.cfg.get('z_nominal_mm', 100.0))
        self.vx_limit = float(self.cfg.get('compensation_vx_limit_mmps', 30.0))
        self.vy_limit = float(self.cfg.get('compensation_vy_limit_mmps', 30.0))
        self.vz_limit = float(self.cfg.get('compensation_vz_limit_mmps', 15.0))
        self.deadband = float(self.cfg.get('compensation_deadband_mmps', 0.1))
        self.watchdog_ms = float(self.cfg.get('watchdog_ms', self.cfg.get('compensation_watchdog_ms', 500.0)))
        self.mode_default = _normalize_mode(self.cfg.get('mode_default', self.cfg.get('mode', 'locked')))
        self.state = self._make_state(self.mode_default)

    def reset(self) -> SlideState:
        """Reset to nominal position with zero velocity."""
        self.state = self._make_state(self.mode_default)
        self.clamp_position()
        return self.get_state()

    def step(self, dt: float, command: dict[str, Any] | None = None) -> SlideState:
        """Advance the slide state by ``dt`` seconds.

        Commands are optional and only affect slide modes supported by this
        diagnostic model. In LOCKED mode, commands are ignored and velocity is
        zero. For SPEED/COMPENSATION modes, missing commands age until the
        watchdog forces velocity to zero.
        """
        if dt < 0.0:
            raise ValueError('dt must be non-negative')
        if command is not None:
            self._apply_command(command)
        else:
            self.state.cmd_age_ms += 1000.0 * float(dt)

        if self.state.mode == 'LOCKED' or not self.enabled:
            self.apply_locked_mode(reset_age=False)
            return self.get_state()

        if self.state.mode in {'SPEED', 'COMPENSATION'} and self.state.cmd_age_ms > self.watchdog_ms:
            self._set_velocity(0.0, 0.0, 0.0)
            self.state.mode = 'WATCHDOG_STOP'
            self.state.watchdog_flag = True
            self.state.reached_target = False
            return self.get_state()

        if self.state.mode in {'SPEED', 'COMPENSATION', 'POSITION'}:
            self.state.x_mm += self.state.vx_mmps * float(dt)
            self.state.y_mm += self.state.vy_mmps * float(dt)
            self.state.z_mm += self.state.vz_mmps * float(dt)
            self.clamp_position()
        self._assert_finite()
        return self.get_state()

    def apply_locked_mode(self, reset_age: bool = True) -> SlideState:
        """Hold position and force zero velocity."""
        self.state.mode = 'LOCKED'
        self._set_velocity(0.0, 0.0, 0.0)
        self.state.reached_target = True
        if reset_age:
            self.state.cmd_age_ms = 0.0
        self._assert_finite()
        return self.get_state()

    def apply_compensation_velocity(self, vx: float, vy: float, vz: float) -> SlideState:
        """Enter compensation mode with velocity clipping and deadband."""
        self.state.mode = 'COMPENSATION'
        self.state.watchdog_flag = False
        self.state.cmd_age_ms = 0.0
        self.state.reached_target = False
        self._set_velocity(vx, vy, vz)
        self._assert_finite()
        return self.get_state()

    def clamp_position(self) -> None:
        """Clamp position to configured travel limits and stop on limit hit."""
        before = (self.state.x_mm, self.state.y_mm, self.state.z_mm)
        self.state.x_mm = float(np.clip(self.state.x_mm, self.x_min, self.x_max))
        self.state.y_mm = float(np.clip(self.state.y_mm, self.y_min, self.y_max))
        self.state.z_mm = float(np.clip(self.state.z_mm, self.z_min, self.z_max))
        after = (self.state.x_mm, self.state.y_mm, self.state.z_mm)
        if any(abs(a - b) > 1e-12 for a, b in zip(before, after)):
            self.state.limit_flag = True
            self._set_velocity(0.0, 0.0, 0.0)
            self.state.mode = 'LIMIT_STOP'
            self.state.reached_target = False

    def clamp_velocity(self) -> None:
        """Clamp current velocity to compensation speed limits."""
        self._set_velocity(self.state.vx_mmps, self.state.vy_mmps, self.state.vz_mmps)

    def update_watchdog(self, dt: float) -> None:
        """Update watchdog age and stop stale speed/compensation commands."""
        self.state.cmd_age_ms += 1000.0 * float(dt)
        if self.state.mode in {'SPEED', 'COMPENSATION'} and self.state.cmd_age_ms > self.watchdog_ms:
            self._set_velocity(0.0, 0.0, 0.0)
            self.state.mode = 'WATCHDOG_STOP'
            self.state.watchdog_flag = True

    def get_state(self) -> SlideState:
        return SlideState(**self.state.as_dict())

    def get_metrics(self) -> dict[str, Any]:
        state = self.state
        return {
            'slide_x_mm': float(state.x_mm),
            'slide_y_mm': float(state.y_mm),
            'slide_z_mm': float(state.z_mm),
            'slide_vx_mmps': float(state.vx_mmps),
            'slide_vy_mmps': float(state.vy_mmps),
            'slide_vz_mmps': float(state.vz_mmps),
            'slide_mode': state.mode,
            'slide_reached_target': bool(state.reached_target),
            'slide_can_online': bool(state.can_online),
            'slide_limit_flag': bool(state.limit_flag),
            'slide_watchdog_flag': bool(state.watchdog_flag),
            'slide_cmd_age_ms': float(state.cmd_age_ms),
        }

    def _apply_command(self, command: dict[str, Any]) -> None:
        mode = _normalize_mode(command.get('mode', 'compensation'))
        if mode == 'LOCKED':
            self.apply_locked_mode()
            return
        if mode in {'SPEED', 'COMPENSATION'}:
            vx, vy, vz = command.get('velocity_mmps', command.get('velocity', (0.0, 0.0, 0.0)))
            self.state.mode = mode
            self.state.watchdog_flag = False
            self.state.cmd_age_ms = 0.0
            self.state.reached_target = False
            self._set_velocity(float(vx), float(vy), float(vz))
            return
        if mode == 'IDLE':
            self.state.mode = 'IDLE'
            self._set_velocity(0.0, 0.0, 0.0)
            self.state.cmd_age_ms = 0.0
            return
        raise ValueError(f'unsupported slide command mode {mode!r}')

    def _make_state(self, mode: str) -> SlideState:
        mode = mode if mode in MODES else 'LOCKED'
        return SlideState(
            x_mm=self.x_nominal,
            y_mm=self.y_nominal,
            z_mm=self.z_nominal,
            vx_mmps=0.0,
            vy_mmps=0.0,
            vz_mmps=0.0,
            mode=mode,
            reached_target=True,
            can_online=True,
            limit_flag=False,
            watchdog_flag=False,
            cmd_age_ms=0.0,
        )

    def _set_velocity(self, vx: float, vy: float, vz: float) -> None:
        vx = 0.0 if abs(float(vx)) < self.deadband else float(vx)
        vy = 0.0 if abs(float(vy)) < self.deadband else float(vy)
        vz = 0.0 if abs(float(vz)) < self.deadband else float(vz)
        self.state.vx_mmps = float(np.clip(vx, -self.vx_limit, self.vx_limit))
        self.state.vy_mmps = float(np.clip(vy, -self.vy_limit, self.vy_limit))
        self.state.vz_mmps = float(np.clip(vz, -self.vz_limit, self.vz_limit))

    def _assert_finite(self) -> None:
        values = [self.state.x_mm, self.state.y_mm, self.state.z_mm, self.state.vx_mmps, self.state.vy_mmps, self.state.vz_mmps, self.state.cmd_age_ms]
        if not all(math.isfinite(float(value)) for value in values):
            raise FloatingPointError(f'slide state contains NaN/Inf: {self.state}')


def _normalize_mode(mode: Any) -> str:
    text = str(mode).strip().upper()
    aliases = {
        'LOCKED_DURING_TRANSPORT': 'LOCKED',
        'LOCKED': 'LOCKED',
        'LOCK': 'LOCKED',
        'IDLE': 'IDLE',
        'POSITION': 'POSITION',
        'SPEED': 'SPEED',
        'COMPENSATION': 'COMPENSATION',
        'WATCHDOG_STOP': 'WATCHDOG_STOP',
        'LIMIT_STOP': 'LIMIT_STOP',
    }
    return aliases.get(text, 'LOCKED')


def flatten_slide_metrics(robot_names: list[str], slide_states: list[SlideState]) -> dict[str, Any]:
    """Flatten per-robot slide states for CSV diagnostics."""
    flat: dict[str, Any] = {}
    for name, state in zip(robot_names, slide_states):
        flat.update(
            {
                f'{name}_slide_x_mm': float(state.x_mm),
                f'{name}_slide_y_mm': float(state.y_mm),
                f'{name}_slide_z_mm': float(state.z_mm),
                f'{name}_slide_vx_mmps': float(state.vx_mmps),
                f'{name}_slide_vy_mmps': float(state.vy_mmps),
                f'{name}_slide_vz_mmps': float(state.vz_mmps),
                f'{name}_slide_mode': state.mode,
                f'{name}_slide_reached_target': bool(state.reached_target),
                f'{name}_slide_can_online': bool(state.can_online),
                f'{name}_slide_limit_flag': bool(state.limit_flag),
                f'{name}_slide_watchdog_flag': bool(state.watchdog_flag),
                f'{name}_slide_cmd_age_ms': float(state.cmd_age_ms),
            }
        )
    return flat
