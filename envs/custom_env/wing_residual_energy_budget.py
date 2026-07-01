"""Simulation-only SIM_EB_v2 residual energy-budget safety layer.

The layer is a post-policy residual attenuator. It consumes an energy-like
budget from residual magnitude/rate and force-risk proxies, then scales the
already-clamped chassis residual. It is not a passivity proof and has no real
slide or ROS2 dependency.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

import numpy as np


def _clip01(value: float) -> float:
    return float(np.clip(float(value), 0.0, 1.0))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


@dataclass
class SimEBV2Config:
    E_max: float = 1.0
    E_min: float = 0.0
    E_init: float = 0.8
    E_recover_rate: float = 0.050
    E_cost_residual_norm: float = 0.030
    E_cost_residual_rate: float = 0.018
    E_cost_force_overload: float = 0.090
    E_cost_force_rate: float = 0.060
    E_cost_terminal_phase: float = 0.006
    E_cost_high_stress: float = 0.006
    support_threshold: float = 0.005
    yaw_threshold: float = 0.008
    terminal_threshold: float = 0.010
    support_geometry_scale: float = 0.050
    yaw_geometry_scale: float = 0.040
    terminal_geometry_scale: float = 0.500
    force_rate_reference: float = 80.0
    residual_rate_reference: float = 1.0
    alpha_min: float = 0.20
    alpha_energy_floor: float = 0.20
    overload_alpha_weight: float = 0.55
    force_rate_alpha_weight: float = 0.45
    terminal_alpha_weight: float = 0.05
    high_stress_alpha_weight: float = 0.03
    geometry_alpha_weight: float = 0.45
    delta_v_max: float = 0.03
    delta_w_max: float = 0.08
    force_imbalance_reward_weight: float = 0.0
    real_slide_used: bool = False
    ros2_used: bool = False
    real_cmd_vel_used: bool = False
    name: str = "SIM_EB_v2_energy_tank_residual_budget"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "SimEBV2Config":
        raw = dict(data or {})
        allowed = {field.name for field in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {key: raw[key] for key in raw if key in allowed}
        return cls(**kwargs)


@dataclass
class SimEBV2State:
    energy_budget: float
    prev_residual_rl: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    prev_residual_safe: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))


@dataclass
class SimEBV2StepResult:
    delta_u_safe: np.ndarray
    alpha_res: float
    energy_budget: float
    energy_budget_before: float
    energy_cost_total: float
    support_margin: float
    yaw_margin: float
    terminal_margin: float
    geometry_margin: float
    geometry_risk: float
    force_overload_risk: float
    force_rate_risk: float
    terminal_phase_risk: float
    high_stress_risk: float
    residual_norm_before: float
    residual_norm_after: float
    residual_delta_norm_before: float
    residual_delta_norm_after: float
    attenuation_active: bool
    terminal_phase_attenuation: bool
    high_stress_attenuation: bool
    safety_zero_residual: bool

    def diagnostics(self) -> dict[str, Any]:
        return {
            "alpha_res": float(self.alpha_res),
            "energy_budget": float(self.energy_budget),
            "energy_budget_before": float(self.energy_budget_before),
            "energy_cost_total": float(self.energy_cost_total),
            "support_margin": float(self.support_margin),
            "yaw_margin": float(self.yaw_margin),
            "terminal_margin": float(self.terminal_margin),
            "geometry_margin": float(self.geometry_margin),
            "geometry_risk": float(self.geometry_risk),
            "force_overload_risk": float(self.force_overload_risk),
            "force_rate_risk": float(self.force_rate_risk),
            "terminal_phase_risk": float(self.terminal_phase_risk),
            "high_stress_risk": float(self.high_stress_risk),
            "residual_norm_before": float(self.residual_norm_before),
            "residual_norm_after": float(self.residual_norm_after),
            "residual_delta_norm_before": float(self.residual_delta_norm_before),
            "residual_delta_norm_after": float(self.residual_delta_norm_after),
            "attenuation_active": bool(self.attenuation_active),
            "terminal_phase_attenuation": bool(self.terminal_phase_attenuation),
            "high_stress_attenuation": bool(self.high_stress_attenuation),
            "safety_zero_residual": bool(self.safety_zero_residual),
        }


class SimEBV2ResidualEnergyBudgetLayer:
    """Energy-budget-inspired residual attenuation for simulation eval."""

    def __init__(self, config: SimEBV2Config | Mapping[str, Any] | None = None):
        self.config = config if isinstance(config, SimEBV2Config) else SimEBV2Config.from_dict(config)
        self.state = SimEBV2State(
            energy_budget=float(np.clip(self.config.E_init, self.config.E_min, self.config.E_max))
        )

    def reset(self) -> None:
        self.state = SimEBV2State(
            energy_budget=float(np.clip(self.config.E_init, self.config.E_min, self.config.E_max))
        )

    @property
    def residual_limits(self) -> np.ndarray:
        return np.asarray([self.config.delta_v_max, self.config.delta_w_max], dtype=np.float64)

    def _normalized_norm(self, residual: np.ndarray) -> float:
        arr = np.asarray(residual, dtype=np.float64).reshape(-1, 2)
        denom = np.maximum(self.residual_limits, 1e-9)
        norms = np.linalg.norm(arr / denom, axis=1)
        return float(np.max(norms)) if norms.size else 0.0

    def _margins_and_risks(self, signals: Mapping[str, Any]) -> dict[str, float]:
        support_error = abs(_safe_float(signals.get("support_error"), 0.0))
        yaw_error = abs(_safe_float(signals.get("yaw_error"), 0.0))
        terminal_residual = abs(_safe_float(signals.get("terminal_residual"), 0.0))
        support_margin = self.config.support_threshold - support_error
        yaw_margin = self.config.yaw_threshold - yaw_error
        terminal_margin = self.config.terminal_threshold - terminal_residual
        support_risk = _clip01(max(0.0, -support_margin) / max(1e-9, self.config.support_geometry_scale))
        yaw_risk = _clip01(max(0.0, -yaw_margin) / max(1e-9, self.config.yaw_geometry_scale))
        terminal_geom_risk = _clip01(max(0.0, -terminal_margin) / max(1e-9, self.config.terminal_geometry_scale))
        geometry_risk = max(support_risk, yaw_risk, terminal_geom_risk)
        phase = str(signals.get("phase", "transport"))
        terminal_phase_risk = float(
            bool(signals.get("terminal_entry_active", False))
            or phase in {"slide_align", "terminal", "terminal_approach"}
            or bool(signals.get("scenario_terminal", False))
        )
        stress = str(signals.get("force_stress_level", "none")).lower()
        high_stress_risk = float(stress == "high" or bool(signals.get("high_stress", False)))
        return {
            "support_margin": float(support_margin),
            "yaw_margin": float(yaw_margin),
            "terminal_margin": float(terminal_margin),
            "geometry_margin": float(min(support_margin, yaw_margin, terminal_margin)),
            "geometry_risk": float(geometry_risk),
            "terminal_phase_risk": float(terminal_phase_risk),
            "high_stress_risk": float(high_stress_risk),
        }

    def _force_risks(self, signals: Mapping[str, Any]) -> dict[str, float]:
        overload = _clip01(_safe_float(signals.get("force_overload_proxy"), 0.0))
        soft_overload = 0.5 * _clip01(_safe_float(signals.get("force_soft_overload_proxy"), 0.0))
        imbalance_ratio = 0.5 * _clip01(_safe_float(signals.get("force_imbalance_ratio"), 0.0))
        force_overload_risk = max(overload, soft_overload, imbalance_ratio)
        force_rate_raw = _safe_float(signals.get("force_rate_proxy"), 0.0)
        if force_rate_raw > 1.0:
            force_rate_risk = _clip01(force_rate_raw / max(1e-9, self.config.force_rate_reference))
        else:
            force_rate_risk = _clip01(force_rate_raw)
        return {
            "force_overload_risk": float(force_overload_risk),
            "force_rate_risk": float(force_rate_risk),
        }

    def apply(self, delta_u_rl: np.ndarray, signals: Mapping[str, Any] | None = None) -> SimEBV2StepResult:
        signals = dict(signals or {})
        residual = np.asarray(delta_u_rl, dtype=np.float64).reshape(-1, 2)
        if self.state.prev_residual_rl.shape != residual.shape:
            self.state.prev_residual_rl = np.zeros_like(residual)
            self.state.prev_residual_safe = np.zeros_like(residual)
        margins = self._margins_and_risks(signals)
        risks = self._force_risks(signals)
        residual_norm = self._normalized_norm(residual)
        residual_delta_norm = self._normalized_norm(residual - self.state.prev_residual_rl)
        e_before = float(self.state.energy_budget)
        terminal_risk = margins["terminal_phase_risk"]
        high_risk = margins["high_stress_risk"]
        cost = (
            self.config.E_cost_residual_norm * residual_norm
            + self.config.E_cost_residual_rate * residual_delta_norm
            + self.config.E_cost_force_overload * risks["force_overload_risk"]
            + self.config.E_cost_force_rate * risks["force_rate_risk"]
            + self.config.E_cost_terminal_phase * terminal_risk
            + self.config.E_cost_high_stress * high_risk
        )
        aggregate_risk = _clip01(
            0.45 * risks["force_overload_risk"]
            + 0.35 * risks["force_rate_risk"]
            + 0.15 * margins["geometry_risk"]
            + 0.10 * terminal_risk
            + 0.15 * high_risk
        )
        recovery = self.config.E_recover_rate * (1.0 - aggregate_risk)
        e_after = float(np.clip(e_before + recovery - cost, self.config.E_min, self.config.E_max))
        self.state.energy_budget = e_after
        e_span = max(1e-9, self.config.E_max - self.config.E_min)
        e_norm = _clip01((e_after - self.config.E_min) / e_span)
        energy_alpha = self.config.alpha_energy_floor + (1.0 - self.config.alpha_energy_floor) * e_norm
        risk_cut = _clip01(
            self.config.overload_alpha_weight * risks["force_overload_risk"]
            + self.config.force_rate_alpha_weight * risks["force_rate_risk"]
            + self.config.terminal_alpha_weight * terminal_risk
            + self.config.high_stress_alpha_weight * high_risk
            + self.config.geometry_alpha_weight * margins["geometry_risk"]
        )
        alpha = float(np.clip(max(self.config.alpha_min, energy_alpha * (1.0 - risk_cut)), 0.0, 1.0))
        safe = residual * alpha
        safe = np.clip(safe, -self.residual_limits, self.residual_limits)
        residual_delta_after = self._normalized_norm(safe - self.state.prev_residual_safe)
        result = SimEBV2StepResult(
            delta_u_safe=safe.copy(),
            alpha_res=alpha,
            energy_budget=e_after,
            energy_budget_before=e_before,
            energy_cost_total=float(cost),
            residual_norm_before=float(residual_norm),
            residual_norm_after=self._normalized_norm(safe),
            residual_delta_norm_before=float(residual_delta_norm),
            residual_delta_norm_after=float(residual_delta_after),
            attenuation_active=bool(alpha < 0.999),
            terminal_phase_attenuation=bool(terminal_risk > 0.0 and alpha < 0.999),
            high_stress_attenuation=bool(high_risk > 0.0 and alpha < 0.999),
            safety_zero_residual=bool(alpha <= 1e-6 and residual_norm > 1e-9),
            **margins,
            **risks,
        )
        self.state.prev_residual_rl = residual.copy()
        self.state.prev_residual_safe = safe.copy()
        return result

    def safe_raw_action(self, raw_action: np.ndarray, signals: Mapping[str, Any] | None = None) -> tuple[np.ndarray, SimEBV2StepResult]:
        raw = np.asarray(raw_action, dtype=np.float64).reshape(-1, 2)
        bounded = np.tanh(raw)
        residual = bounded * self.residual_limits
        result = self.apply(residual, signals)
        safe_bounded = np.clip(result.delta_u_safe / self.residual_limits, -0.999999, 0.999999)
        safe_raw = np.arctanh(safe_bounded)
        return safe_raw.astype(np.float64), result


def signals_from_env_metrics(metrics: Mapping[str, Any] | None, scenario: Any | None = None) -> dict[str, Any]:
    metrics = dict(metrics or {})
    force_global = dict(metrics.get("force_proxy", {}).get("global_metrics", {}) or {})
    scenario_name = str(getattr(scenario, "name", metrics.get("scenario", "")))
    force_stress_level = str(metrics.get("force_stress_level", getattr(scenario, "force_stress_level", "none")))
    agent_count = max(1.0, _safe_float(getattr(scenario, "agent_num", 3), 3.0))
    overload_count = _safe_float(force_global.get("force_overload_count"), 0.0)
    soft_count = _safe_float(force_global.get("force_soft_overload_count"), 0.0)
    return {
        "scenario": scenario_name,
        "support_error": _safe_float(metrics.get("max_support_error"), 0.0),
        "yaw_error": _safe_float(metrics.get("mean_abs_yaw_error"), 0.0),
        "terminal_residual": _safe_float(metrics.get("terminal_residual"), 0.0),
        "phase": str(metrics.get("phase", "terminal_approach" if getattr(scenario, "terminal", False) else "transport")),
        "terminal_entry_active": bool(metrics.get("terminal_entry_active", False)),
        "scenario_terminal": bool(getattr(scenario, "terminal", False) or scenario_name == "terminal_approach"),
        "force_stress_level": force_stress_level,
        "high_stress": force_stress_level.lower() == "high" or scenario_name.endswith("_high"),
        "force_overload_proxy": _clip01(overload_count / agent_count),
        "force_soft_overload_proxy": _clip01(soft_count / agent_count),
        "force_imbalance_ratio": _safe_float(force_global.get("force_imbalance_ratio"), 0.0),
        "force_rate_proxy": _safe_float(force_global.get("force_rate_max_nps"), 0.0),
    }
