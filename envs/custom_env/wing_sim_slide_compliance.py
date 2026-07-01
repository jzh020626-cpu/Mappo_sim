"""Simulation-only scripted slide compliance proxy for Track B.

SIM_SLIDE_v1 is an admittance-inspired proxy for offline simulator studies. It
updates only an in-memory simulated slide state and does not expose, publish, or
claim a real slide command path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

import numpy as np


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _clip01(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))


def _arr(value: Any, n: int, default: float = 0.0) -> np.ndarray:
    try:
        out = np.asarray(value, dtype=np.float64).reshape(-1)
    except Exception:
        out = np.asarray([], dtype=np.float64)
    if out.size == n:
        return out.astype(np.float64)
    if out.size == 1:
        return np.full(n, float(out[0]), dtype=np.float64)
    return np.full(n, float(default), dtype=np.float64)


@dataclass
class SimSlideV1Config:
    name: str = "SIM_SLIDE_v1_scripted_admittance_proxy"
    slide_pos_abs_max_sim_mm: float = 20.0
    slide_vel_abs_max_sim_mmps: float = 8.0
    slide_acc_abs_max_sim_mmps2: float = 50.0
    slide_return_rate_mmps: float = 3.0
    k_force_overload_vel_mmps: float = 8.0
    k_force_rate_vel_mmps: float = 5.0
    terminal_phase_gain: float = 1.15
    high_stress_gain: float = 1.35
    support_threshold: float = 0.005
    yaw_threshold: float = 0.008
    terminal_threshold: float = 0.010
    support_geometry_scale: float = 0.050
    yaw_geometry_scale: float = 0.040
    terminal_geometry_scale: float = 0.200
    slide_energy_budget_max: float = 1.0
    slide_energy_budget_min: float = 0.0
    slide_energy_budget_init: float = 0.85
    slide_energy_recover_rate: float = 0.040
    slide_energy_cost_motion: float = 0.025
    slide_energy_cost_force: float = 0.050
    return_risk_release_threshold: float = 0.050
    return_hysteresis_steps: int = 3
    neutral_deadband_mm: float = 0.25
    neutral_velocity_ok_mmps: float = 0.35
    return_to_neutral_ok_mm: float = 0.50
    return_damping_gain: float = 3.0
    recovery_return_rate_multiplier: float = 1.0
    recovery_energy_recover_multiplier: float = 1.0
    z_nominal_mm: float = 100.0
    hardware_z_min_mm: float = 0.0
    hardware_z_max_mm: float = 200.0
    force_imbalance_reward_weight: float = 0.0
    real_slide_used: bool = False
    ros2_used: bool = False
    real_cmd_vel_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SimSlideV1Config":
        raw = dict(data or {})
        allowed = {field.name for field in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{key: raw[key] for key in raw if key in allowed})


@dataclass
class SimSlideV1State:
    slide_pos_sim: np.ndarray
    slide_vel_sim: np.ndarray
    slide_energy_budget: float
    low_risk_steps: int = 0
    recovery_mode_active: bool = False
    return_mode_entry_count: int = 0
    step_index: int = 0
    force_risk_release_time: float = -1.0
    neutral_settling_time: float = -1.0


@dataclass
class SimSlideV1StepResult:
    slide_pos_sim: np.ndarray
    slide_vel_sim: np.ndarray
    slide_cmd_sim: np.ndarray
    slide_energy_budget: float
    slide_energy_proxy: float
    slide_limit_violation: bool
    slide_saturation_ratio: float
    slide_rate_limit_ratio: float
    slide_active_ratio: float
    support_margin: float
    yaw_margin: float
    terminal_margin: float
    geometry_margin: float
    force_overload_risk: float
    force_rate_risk: float
    terminal_phase: bool
    high_stress: bool
    geometry_suppression: float
    return_to_neutral_error: float
    slide_recovery_mode_active: bool
    return_mode_entry_count: int
    force_risk_release_time: float
    neutral_settling_time: float

    def diagnostics(self) -> dict[str, Any]:
        return {
            "slide_active_ratio": float(self.slide_active_ratio),
            "slide_pos_mean": float(np.mean(self.slide_pos_sim)) if self.slide_pos_sim.size else 0.0,
            "slide_pos_p95": float(np.percentile(np.abs(self.slide_pos_sim), 95)) if self.slide_pos_sim.size else 0.0,
            "slide_pos_abs_max": float(np.max(np.abs(self.slide_pos_sim))) if self.slide_pos_sim.size else 0.0,
            "slide_vel_mean": float(np.mean(np.abs(self.slide_vel_sim))) if self.slide_vel_sim.size else 0.0,
            "slide_vel_p95": float(np.percentile(np.abs(self.slide_vel_sim), 95)) if self.slide_vel_sim.size else 0.0,
            "slide_vel_abs_max": float(np.max(np.abs(self.slide_vel_sim))) if self.slide_vel_sim.size else 0.0,
            "slide_energy_budget": float(self.slide_energy_budget),
            "slide_energy_proxy": float(self.slide_energy_proxy),
            "slide_limit_violation": bool(self.slide_limit_violation),
            "slide_saturation_ratio": float(self.slide_saturation_ratio),
            "slide_rate_limit_ratio": float(self.slide_rate_limit_ratio),
            "geometry_margin": float(self.geometry_margin),
            "support_margin": float(self.support_margin),
            "yaw_margin": float(self.yaw_margin),
            "terminal_margin": float(self.terminal_margin),
            "terminal_phase_slide_active": bool(self.terminal_phase and self.slide_active_ratio > 0.0),
            "high_stress_slide_active": bool(self.high_stress and self.slide_active_ratio > 0.0),
            "slide_force_risk": float(max(self.force_overload_risk, self.force_rate_risk)),
            "slide_geometry_suppressed": bool(self.geometry_suppression > 0.5),
            "slide_return_to_neutral_error": float(self.return_to_neutral_error),
            "slide_recovery_mode_active": bool(self.slide_recovery_mode_active),
            "return_mode_entry_count": int(self.return_mode_entry_count),
            "force_risk_release_time": float(self.force_risk_release_time),
            "neutral_settling_time": float(self.neutral_settling_time),
        }


class SimSlideV1ScriptedCompliance:
    """Bounded simulation-only slide state driven by force-risk proxies."""

    def __init__(self, config: SimSlideV1Config | Mapping[str, Any] | None = None, n_supports: int = 3):
        self.config = config if isinstance(config, SimSlideV1Config) else SimSlideV1Config.from_dict(config)
        self.n_supports = int(n_supports)
        self.state = SimSlideV1State(
            slide_pos_sim=np.zeros(self.n_supports, dtype=np.float64),
            slide_vel_sim=np.zeros(self.n_supports, dtype=np.float64),
            slide_energy_budget=float(np.clip(self.config.slide_energy_budget_init, self.config.slide_energy_budget_min, self.config.slide_energy_budget_max)),
        )
        self.baseline_z_mm: np.ndarray | None = None

    def reset(self, baseline_z_mm: Any | None = None) -> None:
        self.state = SimSlideV1State(
            slide_pos_sim=np.zeros(self.n_supports, dtype=np.float64),
            slide_vel_sim=np.zeros(self.n_supports, dtype=np.float64),
            slide_energy_budget=float(np.clip(self.config.slide_energy_budget_init, self.config.slide_energy_budget_min, self.config.slide_energy_budget_max)),
        )
        self.baseline_z_mm = None if baseline_z_mm is None else _arr(baseline_z_mm, self.n_supports, self.config.z_nominal_mm)

    def _margins(self, signals: Mapping[str, Any]) -> dict[str, float]:
        support_error = abs(_safe_float(signals.get("support_error"), 0.0))
        yaw_error = abs(_safe_float(signals.get("yaw_error"), 0.0))
        terminal_residual = abs(_safe_float(signals.get("terminal_residual"), 0.0))
        support_margin = self.config.support_threshold - support_error
        yaw_margin = self.config.yaw_threshold - yaw_error
        terminal_margin = self.config.terminal_threshold - terminal_residual
        phase = str(signals.get("phase", "transport"))
        terminal_relevant = bool(
            bool(signals.get("terminal_entry_active", False))
            or bool(signals.get("scenario_terminal", False))
            or phase in {"slide_align", "terminal", "terminal_approach"}
        )
        risk = max(
            _clip01(max(0.0, -support_margin) / max(1e-9, self.config.support_geometry_scale)),
            _clip01(max(0.0, -yaw_margin) / max(1e-9, self.config.yaw_geometry_scale)),
            _clip01(max(0.0, -terminal_margin) / max(1e-9, self.config.terminal_geometry_scale)) if terminal_relevant else 0.0,
        )
        return {
            "support_margin": support_margin,
            "yaw_margin": yaw_margin,
            "terminal_margin": terminal_margin,
            "geometry_margin": min(support_margin, yaw_margin, terminal_margin),
            "geometry_suppression": risk,
        }

    def _risk(self, signals: Mapping[str, Any]) -> dict[str, Any]:
        overload = _clip01(_safe_float(signals.get("force_overload_proxy"), 0.0))
        soft = 0.5 * _clip01(_safe_float(signals.get("force_soft_overload_proxy"), 0.0))
        imbalance = 0.5 * _clip01(_safe_float(signals.get("force_imbalance_ratio"), 0.0))
        rate_raw = _safe_float(signals.get("force_rate_proxy"), 0.0)
        rate = _clip01(rate_raw / 100.0) if rate_raw > 1.0 else _clip01(rate_raw)
        phase = str(signals.get("phase", "transport"))
        stress = str(signals.get("force_stress_level", "none")).lower()
        terminal = bool(signals.get("terminal_entry_active", False)) or bool(signals.get("scenario_terminal", False)) or phase in {"slide_align", "terminal", "terminal_approach"}
        high = stress == "high" or bool(signals.get("high_stress", False))
        return {
            "force_overload_risk": max(overload, soft, imbalance),
            "force_rate_risk": rate,
            "terminal_phase": terminal,
            "high_stress": high,
        }

    def step(self, signals: Mapping[str, Any] | None = None, dt: float = 0.1) -> SimSlideV1StepResult:
        signals = dict(signals or {})
        dt = max(1e-9, float(dt))
        baseline_offsets = _arr(signals.get("baseline_z_offsets_mm", np.zeros(self.n_supports)), self.n_supports)
        margins = self._margins(signals)
        risks = self._risk(signals)
        risk_level = max(risks["force_overload_risk"], risks["force_rate_risk"])
        low_risk = bool(risk_level <= self.config.return_risk_release_threshold)
        low_risk_steps = self.state.low_risk_steps + 1 if low_risk else 0
        return_error_before = float(np.mean(np.abs(self.state.slide_pos_sim)))
        recovery_mode = bool(low_risk_steps >= int(self.config.return_hysteresis_steps) and return_error_before > self.config.neutral_deadband_mm)
        entry_count = int(self.state.return_mode_entry_count)
        release_time = float(self.state.force_risk_release_time)
        settling_time = float(self.state.neutral_settling_time)
        if recovery_mode and not self.state.recovery_mode_active:
            entry_count += 1
            if release_time < 0.0:
                release_time = float(self.state.step_index) * dt
        phase_gain = 1.0
        if risks["terminal_phase"]:
            phase_gain *= self.config.terminal_phase_gain
        if risks["high_stress"]:
            phase_gain *= self.config.high_stress_gain
        geometry_scale = float(np.clip(1.0 - margins["geometry_suppression"], 0.0, 1.0))
        if risks["high_stress"]:
            geometry_scale = max(geometry_scale, 0.35)
        energy_span = max(1e-9, self.config.slide_energy_budget_max - self.config.slide_energy_budget_min)
        energy_scale = float(np.clip((self.state.slide_energy_budget - self.config.slide_energy_budget_min) / energy_span, 0.0, 1.0))
        direction = -np.sign(baseline_offsets)
        desired_speed = (
            self.config.k_force_overload_vel_mmps * risks["force_overload_risk"]
            + self.config.k_force_rate_vel_mmps * risks["force_rate_risk"]
        ) * phase_gain * geometry_scale * max(0.15, energy_scale)
        if not low_risk:
            raw_cmd = direction * desired_speed
        else:
            max_return_speed = self.config.slide_return_rate_mmps * self.config.recovery_return_rate_multiplier
            damped_return = -self.config.return_damping_gain * self.state.slide_pos_sim
            hard_return = -np.sign(self.state.slide_pos_sim) * np.minimum(np.abs(self.state.slide_pos_sim) / dt, max_return_speed)
            raw_cmd = np.where(np.abs(self.state.slide_pos_sim) <= self.config.neutral_deadband_mm, 0.0, damped_return)
            raw_cmd = np.clip(raw_cmd, -np.abs(hard_return), np.abs(hard_return))
        raw_cmd = np.asarray(raw_cmd, dtype=np.float64)
        raw_cmd = np.clip(raw_cmd, -self.config.slide_vel_abs_max_sim_mmps, self.config.slide_vel_abs_max_sim_mmps)
        dv_limit = self.config.slide_acc_abs_max_sim_mmps2 * dt
        dv = np.clip(raw_cmd - self.state.slide_vel_sim, -dv_limit, dv_limit)
        rate_limited = np.abs(dv - (raw_cmd - self.state.slide_vel_sim)) > 1e-9
        vel = np.clip(self.state.slide_vel_sim + dv, -self.config.slide_vel_abs_max_sim_mmps, self.config.slide_vel_abs_max_sim_mmps)
        unclipped_pos = self.state.slide_pos_sim + vel * dt
        pos = np.clip(unclipped_pos, -self.config.slide_pos_abs_max_sim_mm, self.config.slide_pos_abs_max_sim_mm)
        near_neutral = np.abs(pos) <= self.config.neutral_deadband_mm
        if low_risk and np.any(near_neutral):
            pos = pos.copy()
            vel = vel.copy()
            pos[near_neutral] = 0.0
            vel[near_neutral] = 0.0
        saturated = np.abs(pos - unclipped_pos) > 1e-9
        projected_full = self.config.z_nominal_mm + baseline_offsets + direction * self.config.slide_pos_abs_max_sim_mm
        actual_z = self.config.z_nominal_mm + baseline_offsets + pos
        limit_violation = bool(
            np.any(projected_full < self.config.hardware_z_min_mm)
            or np.any(projected_full > self.config.hardware_z_max_mm)
            or np.any(actual_z < self.config.hardware_z_min_mm)
            or np.any(actual_z > self.config.hardware_z_max_mm)
        )
        energy_cost = (
            self.config.slide_energy_cost_motion * float(np.mean(np.abs(vel)) / max(1e-9, self.config.slide_vel_abs_max_sim_mmps))
            + self.config.slide_energy_cost_force * risk_level
        )
        recover_multiplier = self.config.recovery_energy_recover_multiplier if recovery_mode else 1.0
        recover = recover_multiplier * self.config.slide_energy_recover_rate * (1.0 - risk_level) * (1.0 - float(np.mean(np.abs(pos))) / max(1e-9, self.config.slide_pos_abs_max_sim_mm))
        energy = float(np.clip(self.state.slide_energy_budget + recover - energy_cost, self.config.slide_energy_budget_min, self.config.slide_energy_budget_max))
        return_error = float(np.mean(np.abs(pos)))
        if (
            settling_time < 0.0
            and entry_count > 0
            and low_risk
            and return_error <= self.config.return_to_neutral_ok_mm
            and float(np.max(np.abs(vel))) <= self.config.neutral_velocity_ok_mmps
        ):
            settling_time = float(self.state.step_index + 1) * dt
        self.state = SimSlideV1State(
            slide_pos_sim=pos.copy(),
            slide_vel_sim=vel.copy(),
            slide_energy_budget=energy,
            low_risk_steps=int(low_risk_steps),
            recovery_mode_active=bool(recovery_mode),
            return_mode_entry_count=int(entry_count),
            step_index=int(self.state.step_index + 1),
            force_risk_release_time=float(release_time),
            neutral_settling_time=float(settling_time),
        )
        energy_proxy = float(
            np.mean((pos / max(1e-9, self.config.slide_pos_abs_max_sim_mm)) ** 2)
            + np.mean((vel / max(1e-9, self.config.slide_vel_abs_max_sim_mmps)) ** 2)
        )
        return SimSlideV1StepResult(
            slide_pos_sim=pos.copy(),
            slide_vel_sim=vel.copy(),
            slide_cmd_sim=raw_cmd.copy(),
            slide_energy_budget=energy,
            slide_energy_proxy=energy_proxy,
            slide_limit_violation=limit_violation,
            slide_saturation_ratio=float(np.mean(saturated.astype(float))),
            slide_rate_limit_ratio=float(np.mean(rate_limited.astype(float))),
            slide_active_ratio=float(np.mean((np.abs(vel) > 1e-6).astype(float))),
            return_to_neutral_error=return_error,
            slide_recovery_mode_active=bool(recovery_mode),
            return_mode_entry_count=int(entry_count),
            force_risk_release_time=float(release_time),
            neutral_settling_time=float(settling_time),
            **margins,
            **risks,
        )

    def apply_to_env(self, env: Any, signals: Mapping[str, Any] | None = None) -> SimSlideV1StepResult:
        if self.baseline_z_mm is None:
            self.baseline_z_mm = np.asarray([slide.state.z_mm for slide in env.slide_models], dtype=np.float64)
        base_offsets = self.baseline_z_mm - self.config.z_nominal_mm
        enriched = dict(signals or {})
        enriched["baseline_z_offsets_mm"] = base_offsets
        result = self.step(enriched, dt=float(getattr(env, "dt", 0.1)))
        for idx, slide in enumerate(env.slide_models):
            slide.state.z_mm = float(np.clip(self.baseline_z_mm[idx] + result.slide_pos_sim[idx], slide.z_min, slide.z_max))
            slide.state.vz_mmps = 0.0
            slide.state.mode = "LOCKED"
            slide.state.limit_flag = bool(slide.state.limit_flag or result.slide_limit_violation)
        return result


RETURN_TUNING_CANDIDATES: tuple[str, ...] = (
    "SIM_SLIDE_v1b_return_rate_boost",
    "SIM_SLIDE_v1c_neutral_deadband_tight",
    "SIM_SLIDE_v1d_energy_recovery_boost",
    "SIM_SLIDE_v1e_risk_release_hysteresis",
    "SIM_SLIDE_v1f_damped_return",
)


def make_return_tuned_slide_config(candidate_name: str = "SIM_SLIDE_v1f_damped_return") -> SimSlideV1Config:
    """Return a simulation-only SIM_SLIDE_v1 tuning candidate.

    These candidates only alter the scripted simulator proxy. They do not enable
    real slide motion, ROS2, or any hardware command path.
    """
    cfg = SimSlideV1Config()
    cfg.name = str(candidate_name)
    if candidate_name == "SIM_SLIDE_v1b_return_rate_boost":
        cfg.slide_return_rate_mmps = 6.0
        cfg.recovery_return_rate_multiplier = 1.25
        cfg.neutral_deadband_mm = 0.20
    elif candidate_name == "SIM_SLIDE_v1c_neutral_deadband_tight":
        cfg.neutral_deadband_mm = 0.10
        cfg.return_to_neutral_ok_mm = 0.25
        cfg.neutral_velocity_ok_mmps = 0.25
    elif candidate_name == "SIM_SLIDE_v1d_energy_recovery_boost":
        cfg.slide_energy_recover_rate = 0.10
        cfg.recovery_energy_recover_multiplier = 2.0
        cfg.slide_energy_cost_force = 0.035
    elif candidate_name == "SIM_SLIDE_v1e_risk_release_hysteresis":
        cfg.return_risk_release_threshold = 0.08
        cfg.return_hysteresis_steps = 2
        cfg.slide_return_rate_mmps = 5.0
        cfg.neutral_deadband_mm = 0.15
    elif candidate_name == "SIM_SLIDE_v1f_damped_return":
        cfg.return_risk_release_threshold = 0.07
        cfg.return_hysteresis_steps = 2
        cfg.slide_return_rate_mmps = 5.0
        cfg.recovery_return_rate_multiplier = 1.20
        cfg.return_damping_gain = 4.0
        cfg.neutral_deadband_mm = 0.15
        cfg.return_to_neutral_ok_mm = 0.30
        cfg.neutral_velocity_ok_mmps = 0.25
        cfg.slide_energy_recover_rate = 0.08
        cfg.recovery_energy_recover_multiplier = 1.75
    else:
        raise ValueError(f"unknown SIM_SLIDE return tuning candidate: {candidate_name}")
    cfg.force_imbalance_reward_weight = 0.0
    cfg.real_slide_used = False
    cfg.ros2_used = False
    cfg.real_cmd_vel_used = False
    return cfg
