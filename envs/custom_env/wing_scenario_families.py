"""Parameterized scenario families for feasibility-boundary calibration.

These families are diagnostic/evaluation-only. They deliberately do not alter the
default training config and do not enable slide action. Candidates are registered
process-locally when a sweep needs to instantiate them through WingTransportEnv.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math
from typing import Any

import numpy as np

from envs.custom_env.wing_scenarios import Scenario, register_scenario, register_scenarios

FAMILY_NAMES = (
    'mild_curve_terminal_family',
    'moderate_turn_terminal_family',
    'curvature_force_coupling_family',
)

RADIUS_LEVELS = {
    'large': 1.25,
    'medium': 0.85,
}

MODERATE_RADIUS_LEVELS = {
    'large': 1.30,
    'medium': 0.90,
}

LENGTH_LEVELS = {
    'medium': 0.65,
    'long': 0.90,
}

MODERATE_LENGTH_LEVELS = {
    'medium': 0.90,
    'long': 1.20,
}

TERMINAL_LEVELS = {
    'loose': {'lateral': 0.10, 'yaw': 0.20, 'speed_scale': 0.90},
    'medium': {'lateral': 0.07, 'yaw': 0.14, 'speed_scale': 0.82},
}

BASE_FORCE_GAINS = {
    'curvature': 5.0,
    'terminal': 12.0,
    'support_lag': 12.0,
    'yaw': 4.0,
}


@dataclass(frozen=True)
class ScenarioCandidate:
    """A concrete scenario candidate generated from a parameter family."""

    candidate_id: str
    family: str
    params: dict[str, Any]
    scenario: Scenario

    def to_yaml_dict(self) -> dict[str, Any]:
        data = {
            'candidate_id': self.candidate_id,
            'family': self.family,
            'params': dict(self.params),
            'scenario': asdict(self.scenario),
        }
        return data


def _safe_id(text: str) -> str:
    return text.replace('.', 'p').replace('-', 'm').replace(' ', '_')


def _scenario_from_turn(
    *,
    candidate_id: str,
    family: str,
    turn_angle_deg: float,
    radius_m: float,
    straight_len_m: float,
    post_len_m: float,
    terminal: bool,
    terminal_level: str,
    dwell_steps: int,
    force_scale: float,
    force_activation_progress: float,
    terminal_force_scale: float | None = None,
    force_component_cap_n: float = 0.0,
) -> Scenario:
    angle = math.radians(float(turn_angle_deg))
    start = (0.0, 0.0)
    corner = (float(straight_len_m), 0.0)
    end = (corner[0] + float(post_len_m) * math.cos(angle), float(post_len_m) * math.sin(angle))
    terminal_cfg = TERMINAL_LEVELS[terminal_level]
    # Estimate enough steps from path length after Scenario construction.
    temp = Scenario(
        name=candidate_id,
        waypoints=(start, corner, end),
        speed_mps=0.060,
        terminal=terminal,
        path_type='l_turn_arc',
        turn_radius_m=float(radius_m),
    )
    theoretical_steps = temp.total_length / max(1e-9, temp.speed_mps) / 0.05
    settle = 80 if terminal else 60
    max_steps = int(math.ceil(theoretical_steps + settle + 80))
    terminal_force = force_scale if terminal_force_scale is None else terminal_force_scale
    return Scenario(
        name=candidate_id,
        waypoints=(start, corner, end),
        speed_mps=0.060,
        terminal=terminal,
        path_type='l_turn_arc',
        turn_radius_m=float(radius_m),
        init_backoff_m=0.10,
        terminal_precision_start=0.74 if terminal else 0.85,
        terminal_entry_progress=0.70 if terminal else float(force_activation_progress),
        terminal_speed_scale=float(terminal_cfg['speed_scale']),
        terminal_lateral_tolerance_m=float(terminal_cfg['lateral']),
        terminal_yaw_tolerance_rad=float(terminal_cfg['yaw']),
        terminal_dwell_steps=int(dwell_steps),
        max_steps=max_steps,
        settle_steps_after_path_finished=settle,
        diagnostic_only=True,
        diagnostic_force_coupling=True,
        curvature_force_gain_n=BASE_FORCE_GAINS['curvature'] * float(force_scale),
        terminal_force_gain_n=BASE_FORCE_GAINS['terminal'] * float(terminal_force),
        support_lag_force_gain_n=BASE_FORCE_GAINS['support_lag'] * float(force_scale),
        yaw_correction_force_gain_n=BASE_FORCE_GAINS['yaw'] * float(force_scale),
        force_activation_progress=float(force_activation_progress),
        force_component_cap_n=float(force_component_cap_n),
    )


def _select_representative(combos: list[dict[str, Any]], max_candidates: int | None) -> list[dict[str, Any]]:
    if max_candidates is None or max_candidates <= 0 or len(combos) <= max_candidates:
        return combos
    idxs = np.linspace(0, len(combos) - 1, max_candidates, dtype=int)
    seen = set()
    selected = []
    for idx in idxs:
        if int(idx) in seen:
            continue
        seen.add(int(idx))
        selected.append(combos[int(idx)])
    return selected


def _mild_curve_combos() -> list[dict[str, Any]]:
    combos = []
    for angle, radius_level, transition_level, terminal_level, dwell, force_scale in product(
        [3, 5, 8, 10, 15, 20, 30],
        ['large', 'medium'],
        ['medium', 'long'],
        ['loose', 'medium'],
        [0, 5],
        [0.0, 0.25, 0.50],
    ):
        combos.append({
            'turn_angle_deg': angle,
            'curve_radius_level': radius_level,
            'transition_length_level': transition_level,
            'terminal_yaw_tolerance_level': terminal_level,
            'terminal_lateral_tolerance_level': terminal_level,
            'terminal_speed_limit_level': terminal_level,
            'dwell_steps': dwell,
            'force_coupling_scale': force_scale,
        })
    return combos


def _moderate_turn_combos() -> list[dict[str, Any]]:
    combos = []
    for angle, radius_level, post_level, terminal_level, dwell, force_scale in product(
        [5, 10, 15, 30, 45, 60],
        ['large', 'medium'],
        ['medium', 'long'],
        ['loose', 'medium'],
        [0, 5],
        [0.0, 0.25],
    ):
        combos.append({
            'turn_angle_deg': angle,
            'turn_radius_level': radius_level,
            'post_turn_stabilization_length': post_level,
            'terminal_yaw_tolerance_level': terminal_level,
            'terminal_lateral_tolerance_level': terminal_level,
            'terminal_speed_limit_level': terminal_level,
            'dwell_steps': dwell,
            'force_coupling_scale': force_scale,
        })
    return combos


def _curvature_force_combos() -> list[dict[str, Any]]:
    combos = []
    for angle, radius_level, activation, curvature_scale, support_scale, yaw_scale, terminal_scale, cap in product(
        [3, 5, 8, 10, 15, 20, 30],
        ['large', 'medium'],
        [0.15, 0.20, 0.30],
        [0.25, 0.50, 0.75],
        [0.25, 0.50],
        [0.25, 0.50],
        [0.0, 0.25],
        [2.0, 3.0, 4.0],
    ):
        combos.append({
            'turn_angle_deg': angle,
            'curve_radius_level': radius_level,
            'force_activation_progress': activation,
            'curvature_force_scale': curvature_scale,
            'support_lag_force_scale': support_scale,
            'yaw_correction_force_scale': yaw_scale,
            'terminal_force_scale': terminal_scale,
            'force_component_cap_n': cap,
        })
    return combos


def generate_family_candidates(family: str, max_candidates: int | None = 12) -> list[ScenarioCandidate]:
    """Generate a bounded representative grid for one scenario family."""
    if family not in FAMILY_NAMES:
        raise KeyError(f'unknown scenario family {family!r}; valid={FAMILY_NAMES}')
    if family == 'mild_curve_terminal_family':
        combos = _select_representative(_mild_curve_combos(), max_candidates)
        candidates = []
        for idx, params in enumerate(combos):
            length = LENGTH_LEVELS[str(params['transition_length_level'])]
            radius = RADIUS_LEVELS[str(params['curve_radius_level'])]
            cid = _safe_id(
                f"mild_curve_t{params['turn_angle_deg']}_r{params['curve_radius_level']}_l{params['transition_length_level']}_g{params['terminal_yaw_tolerance_level']}_f{params['force_coupling_scale']}_d{params['dwell_steps']}_{idx:03d}"
            )
            scenario = _scenario_from_turn(
                candidate_id=cid,
                family=family,
                turn_angle_deg=float(params['turn_angle_deg']),
                radius_m=radius,
                straight_len_m=length,
                post_len_m=length,
                terminal=True,
                terminal_level=str(params['terminal_yaw_tolerance_level']),
                dwell_steps=int(params['dwell_steps']),
                force_scale=float(params['force_coupling_scale']),
                force_activation_progress=0.18,
                force_component_cap_n=3.0,
            )
            candidates.append(ScenarioCandidate(cid, family, dict(params), scenario))
        return candidates
    if family == 'moderate_turn_terminal_family':
        combos = _select_representative(_moderate_turn_combos(), max_candidates)
        candidates = []
        for idx, params in enumerate(combos):
            length = MODERATE_LENGTH_LEVELS[str(params['post_turn_stabilization_length'])]
            radius = MODERATE_RADIUS_LEVELS[str(params['turn_radius_level'])]
            cid = _safe_id(
                f"moderate_turn_t{params['turn_angle_deg']}_r{params['turn_radius_level']}_p{params['post_turn_stabilization_length']}_g{params['terminal_yaw_tolerance_level']}_f{params['force_coupling_scale']}_d{params['dwell_steps']}_{idx:03d}"
            )
            scenario = _scenario_from_turn(
                candidate_id=cid,
                family=family,
                turn_angle_deg=float(params['turn_angle_deg']),
                radius_m=radius,
                straight_len_m=length,
                post_len_m=length,
                terminal=True,
                terminal_level=str(params['terminal_yaw_tolerance_level']),
                dwell_steps=int(params['dwell_steps']),
                force_scale=float(params['force_coupling_scale']),
                force_activation_progress=0.18,
                force_component_cap_n=3.5,
            )
            candidates.append(ScenarioCandidate(cid, family, dict(params), scenario))
        return candidates
    combos = _select_representative(_curvature_force_combos(), max_candidates)
    candidates = []
    for idx, params in enumerate(combos):
        radius = RADIUS_LEVELS[str(params['curve_radius_level'])]
        cid = _safe_id(
            f"curvature_force_t{params['turn_angle_deg']}_r{params['curve_radius_level']}_a{params['force_activation_progress']}_c{params['curvature_force_scale']}_s{params['support_lag_force_scale']}_y{params['yaw_correction_force_scale']}_cap{params['force_component_cap_n']}_{idx:03d}"
        )
        # Use terminal diagnostics with loose gate so terminal_entry_rate is measurable,
        # but keep force terms as the main discriminative mechanism.
        scenario = _scenario_from_turn(
            candidate_id=cid,
            family=family,
            turn_angle_deg=float(params['turn_angle_deg']),
            radius_m=radius,
            straight_len_m=0.72,
            post_len_m=0.72,
            terminal=True,
            terminal_level='loose',
            dwell_steps=0,
            force_scale=1.0,
            force_activation_progress=float(params['force_activation_progress']),
            terminal_force_scale=float(params['terminal_force_scale']),
            force_component_cap_n=float(params['force_component_cap_n']),
        )
        # Replace gains with per-component requested scales.
        scenario = Scenario(
            **{
                **asdict(scenario),
                'curvature_force_gain_n': BASE_FORCE_GAINS['curvature'] * float(params['curvature_force_scale']),
                'support_lag_force_gain_n': BASE_FORCE_GAINS['support_lag'] * float(params['support_lag_force_scale']),
                'yaw_correction_force_gain_n': BASE_FORCE_GAINS['yaw'] * float(params['yaw_correction_force_scale']),
                'terminal_force_gain_n': BASE_FORCE_GAINS['terminal'] * float(params['terminal_force_scale']),
            }
        )
        candidates.append(ScenarioCandidate(cid, family, dict(params), scenario))
    return candidates


def generate_candidates(families: list[str] | tuple[str, ...], max_candidates_per_family: int | None = 12) -> list[ScenarioCandidate]:
    candidates: list[ScenarioCandidate] = []
    for family in families:
        candidates.extend(generate_family_candidates(family, max_candidates=max_candidates_per_family))
    return candidates


def register_candidate_scenarios(candidates: list[ScenarioCandidate] | tuple[ScenarioCandidate, ...]) -> None:
    register_scenarios(tuple(candidate.scenario for candidate in candidates))


def candidate_from_yaml_dict(data: dict[str, Any]) -> ScenarioCandidate:
    scenario_data = dict(data['scenario'])
    scenario_data['waypoints'] = tuple(tuple(float(v) for v in point) for point in scenario_data['waypoints'])
    for key in ('support_offset_bias_m',):
        if key in scenario_data:
            scenario_data[key] = tuple(tuple(float(v) for v in point) for point in scenario_data[key])
    for key in ('yaw_offset_bias_rad', 'slide_z_offsets_mm', 'diagnostic_force_bias_n'):
        if key in scenario_data:
            scenario_data[key] = tuple(float(v) for v in scenario_data[key])
    scenario = Scenario(**scenario_data)
    return ScenarioCandidate(str(data['candidate_id']), str(data['family']), dict(data.get('params', {})), scenario)


def path_diagnostics(scenario: Scenario, samples: int = 240) -> dict[str, Any]:
    s_values = np.linspace(0.0, scenario.total_length, int(samples))
    poses = np.asarray([scenario.pose_at(float(s)) for s in s_values], dtype=np.float64)
    xy_jump = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) if len(poses) > 1 else np.zeros(1)
    yaw_unwrapped = np.unwrap(poses[:, 2])
    yaw_jump = np.abs(np.diff(yaw_unwrapped)) if len(poses) > 1 else np.zeros(1)
    curvatures = np.asarray([abs(float(scenario.curvature_at(float(s)))) for s in s_values], dtype=np.float64)
    return {
        'path_length': float(scenario.total_length),
        'max_position_jump': float(np.max(xy_jump)) if xy_jump.size else 0.0,
        'max_heading_jump': float(np.max(yaw_jump)) if yaw_jump.size else 0.0,
        'max_curvature': float(np.max(curvatures)) if curvatures.size else 0.0,
        'mean_curvature': float(np.mean(curvatures)) if curvatures.size else 0.0,
        'terminal_entry_progress': float(scenario.terminal_entry_ratio()),
        'path_continuous': bool(np.all(np.isfinite(poses)) and (not xy_jump.size or float(np.max(xy_jump)) < 0.08)),
        'heading_continuous': bool(np.all(np.isfinite(poses)) and (not yaw_jump.size or float(np.max(yaw_jump)) < 0.08)),
        'progress_monotonic': bool(np.all(np.diff(s_values) >= -1e-12)),
        'bounded_curvature': bool(np.all(np.isfinite(curvatures)) and (not curvatures.size or float(np.max(curvatures)) < 5.0)),
    }
