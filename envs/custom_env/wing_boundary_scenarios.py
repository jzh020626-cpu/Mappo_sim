"""Boundary-focused terminal/force scenario families.

These diagnostic families are evaluation-only. They keep geometry in the mild
3-6 degree range found by the feasibility-boundary sweep and vary terminal entry
and force activation without changing the default training config.
"""

from __future__ import annotations

from dataclasses import asdict
from itertools import product
import math
from typing import Any

import numpy as np

from envs.custom_env.wing_scenario_families import ScenarioCandidate, path_diagnostics
from envs.custom_env.wing_scenarios import Scenario, register_scenarios

BOUNDARY_FAMILY_NAMES = (
    'boundary_mild_curve_terminal_family',
    'boundary_curvature_force_terminal_family',
)

RADIUS_LEVELS = {'large': 1.35}
TRANSITION_LENGTHS = {'medium': 0.75, 'long': 0.95}
STABILIZATION_LENGTHS = {'medium': 0.75, 'long': 0.95, 'extra_long': 1.15}
TERMINAL_ENTRY_LEVELS = {
    'loose': {'entry_progress': 0.50, 'speed_scale': 0.92, 'lateral': 0.11, 'yaw': 0.22},
    'medium': {'entry_progress': 0.58, 'speed_scale': 0.86, 'lateral': 0.09, 'yaw': 0.18},
}
TERMINAL_QUALITY_LEVELS = {
    'medium': {'lateral': 0.07, 'yaw': 0.14},
    'strict': {'lateral': 0.045, 'yaw': 0.09},
}
BASE_FORCE_GAINS = {
    'curvature': 5.0,
    'terminal': 12.0,
    'support_lag': 12.0,
    'yaw': 4.0,
}


def _safe_id(text: str) -> str:
    return text.replace('.', 'p').replace('-', 'm').replace(' ', '_')


def _select_representative(combos: list[dict[str, Any]], max_candidates: int | None) -> list[dict[str, Any]]:
    if max_candidates is None or max_candidates <= 0 or len(combos) <= max_candidates:
        return combos
    # Keep the easiest boundary cases first, then spread over the remaining grid.
    priority = [c for c in combos if c.get('turn_angle_deg') in (3, 4) and c.get('terminal_entry_gate_level') == 'loose']
    remaining = [c for c in combos if c not in priority]
    selected = priority[: max_candidates // 2]
    need = max_candidates - len(selected)
    if need <= 0:
        return selected[:max_candidates]
    if remaining:
        idxs = np.linspace(0, len(remaining) - 1, need, dtype=int)
        seen = set()
        for idx in idxs:
            idx = int(idx)
            if idx in seen:
                continue
            seen.add(idx)
            selected.append(remaining[idx])
    return selected[:max_candidates]


def _build_scenario(
    *,
    candidate_id: str,
    turn_angle_deg: float,
    radius_level: str,
    transition_length_level: str,
    stabilization_length: str,
    terminal_entry_gate_level: str,
    terminal_quality_level: str,
    terminal_yaw_target_mode: str,
    terminal_lateral_tolerance_level: str,
    terminal_speed_limit_level: str,
    terminal_dwell_steps: int,
    force_activation_progress: float,
    curvature_force_scale: float,
    support_lag_force_scale: float,
    yaw_correction_force_scale: float,
    terminal_force_scale: float,
    force_component_cap_n: float,
) -> Scenario:
    angle = math.radians(float(turn_angle_deg))
    straight = TRANSITION_LENGTHS[str(transition_length_level)]
    post = STABILIZATION_LENGTHS[str(stabilization_length)]
    start = (0.0, 0.0)
    corner = (straight, 0.0)
    end = (corner[0] + post * math.cos(angle), corner[1] + post * math.sin(angle))
    entry_cfg = TERMINAL_ENTRY_LEVELS[str(terminal_entry_gate_level)]
    quality_cfg = TERMINAL_QUALITY_LEVELS[str(terminal_quality_level)]
    # Gate stays intentionally loose enough for terminal entry; quality is recorded
    # as residual/variance in the sweep instead of tightening global abort gates.
    lateral_gate = max(float(entry_cfg['lateral']), float(quality_cfg['lateral']))
    yaw_gate = max(float(entry_cfg['yaw']), float(quality_cfg['yaw']))
    temp = Scenario(
        name=candidate_id,
        waypoints=(start, corner, end),
        speed_mps=0.060,
        terminal=True,
        path_type='l_turn_arc',
        turn_radius_m=RADIUS_LEVELS[str(radius_level)],
    )
    theoretical_steps = temp.total_length / max(1e-9, temp.speed_mps) / 0.05
    settle = 90 + int(terminal_dwell_steps)
    max_steps = int(math.ceil(theoretical_steps + settle + 100))
    # A staged target enters terminal a little later; gradual target starts the zone
    # earlier and is the default for boundary repair.
    entry_progress = float(entry_cfg['entry_progress'])
    if terminal_yaw_target_mode == 'staged':
        entry_progress = min(0.68, entry_progress + 0.08)
    return Scenario(
        name=candidate_id,
        waypoints=(start, corner, end),
        speed_mps=0.060,
        terminal=True,
        path_type='l_turn_arc',
        turn_radius_m=RADIUS_LEVELS[str(radius_level)],
        init_backoff_m=0.10,
        terminal_precision_start=max(0.58, entry_progress),
        terminal_entry_progress=entry_progress,
        terminal_speed_scale=float(entry_cfg['speed_scale']),
        terminal_lateral_tolerance_m=lateral_gate,
        terminal_yaw_tolerance_rad=yaw_gate,
        terminal_dwell_steps=int(terminal_dwell_steps),
        terminal_quality_lateral_threshold_m=float(quality_cfg['lateral']),
        terminal_quality_yaw_threshold_rad=float(quality_cfg['yaw']),
        terminal_quality_speed_threshold_mps=0.080 if terminal_speed_limit_level == 'loose' else 0.065,
        max_steps=max_steps,
        settle_steps_after_path_finished=settle,
        diagnostic_only=True,
        diagnostic_force_coupling=True,
        curvature_force_gain_n=BASE_FORCE_GAINS['curvature'] * float(curvature_force_scale),
        terminal_force_gain_n=BASE_FORCE_GAINS['terminal'] * float(terminal_force_scale),
        support_lag_force_gain_n=BASE_FORCE_GAINS['support_lag'] * float(support_lag_force_scale),
        yaw_correction_force_gain_n=BASE_FORCE_GAINS['yaw'] * float(yaw_correction_force_scale),
        force_activation_progress=float(force_activation_progress),
        force_component_cap_n=float(force_component_cap_n),
    )


def _mild_curve_combos() -> list[dict[str, Any]]:
    combos = []
    for angle, transition, stabilization, entry, quality, yaw_mode, lateral_level, speed_level, dwell, force_scale in product(
        [3, 4, 5, 6],
        ['medium', 'long'],
        ['medium', 'long', 'extra_long'],
        ['loose', 'medium'],
        ['medium', 'strict'],
        ['gradual', 'staged'],
        ['loose', 'medium'],
        ['loose', 'medium'],
        [0, 5, 10],
        [0.0, 0.25, 0.50],
    ):
        combos.append({
            'turn_angle_deg': angle,
            'curve_radius_level': 'large',
            'transition_length_level': transition,
            'pre_terminal_stabilization_length': stabilization,
            'terminal_entry_gate_level': entry,
            'terminal_quality_level': quality,
            'terminal_yaw_target_mode': yaw_mode,
            'terminal_lateral_tolerance_level': lateral_level,
            'terminal_speed_limit_level': speed_level,
            'terminal_dwell_steps': dwell,
            'force_coupling_scale': force_scale,
        })
    return combos


def _curvature_force_combos() -> list[dict[str, Any]]:
    combos = []
    for angle, transition, stabilization, activation, curv, support, yaw, terminal_force, cap, entry, quality in product(
        [3, 4, 5, 6],
        ['medium', 'long'],
        ['medium', 'long'],
        [0.20, 0.30, 0.40],
        [0.25, 0.50, 0.75],
        [0.25, 0.50, 0.75],
        [0.25, 0.50],
        [0.0, 0.25, 0.50],
        [2.0, 3.0, 4.0],
        ['loose', 'medium'],
        ['medium'],
    ):
        combos.append({
            'turn_angle_deg': angle,
            'curve_radius_level': 'large',
            'transition_length_level': transition,
            'pre_terminal_stabilization_length': stabilization,
            'force_activation_progress': activation,
            'curvature_force_scale': curv,
            'support_lag_force_scale': support,
            'yaw_correction_force_scale': yaw,
            'terminal_force_scale': terminal_force,
            'force_component_cap_n': cap,
            'terminal_entry_gate_level': entry,
            'terminal_quality_level': quality,
            'terminal_yaw_target_mode': 'gradual',
            'terminal_lateral_tolerance_level': entry,
            'terminal_speed_limit_level': entry,
            'terminal_dwell_steps': 5,
        })
    return combos


def generate_boundary_family_candidates(family: str, max_candidates: int | None = 24) -> list[ScenarioCandidate]:
    if family not in BOUNDARY_FAMILY_NAMES:
        raise KeyError(f'unknown boundary family {family!r}; valid={BOUNDARY_FAMILY_NAMES}')
    if family == 'boundary_mild_curve_terminal_family':
        combos = _select_representative(_mild_curve_combos(), max_candidates)
    else:
        combos = _select_representative(_curvature_force_combos(), max_candidates)
    candidates: list[ScenarioCandidate] = []
    for idx, params in enumerate(combos):
        if family == 'boundary_mild_curve_terminal_family':
            force_scale = float(params['force_coupling_scale'])
            curv = support = yaw = force_scale
            terminal_force = force_scale
            cap = 3.0
            activation = 0.20
        else:
            curv = float(params['curvature_force_scale'])
            support = float(params['support_lag_force_scale'])
            yaw = float(params['yaw_correction_force_scale'])
            terminal_force = float(params['terminal_force_scale'])
            cap = float(params['force_component_cap_n'])
            activation = float(params['force_activation_progress'])
        cid = _safe_id(
            f"boundary_{'mild' if family.startswith('boundary_mild') else 'force'}_t{params['turn_angle_deg']}_l{params['transition_length_level']}_s{params['pre_terminal_stabilization_length']}_entry{params['terminal_entry_gate_level']}_q{params['terminal_quality_level']}_f{curv}_a{activation}_d{params['terminal_dwell_steps']}_{idx:03d}"
        )
        scenario = _build_scenario(
            candidate_id=cid,
            turn_angle_deg=float(params['turn_angle_deg']),
            radius_level=str(params['curve_radius_level']),
            transition_length_level=str(params['transition_length_level']),
            stabilization_length=str(params['pre_terminal_stabilization_length']),
            terminal_entry_gate_level=str(params['terminal_entry_gate_level']),
            terminal_quality_level=str(params['terminal_quality_level']),
            terminal_yaw_target_mode=str(params['terminal_yaw_target_mode']),
            terminal_lateral_tolerance_level=str(params['terminal_lateral_tolerance_level']),
            terminal_speed_limit_level=str(params['terminal_speed_limit_level']),
            terminal_dwell_steps=int(params['terminal_dwell_steps']),
            force_activation_progress=activation,
            curvature_force_scale=curv,
            support_lag_force_scale=support,
            yaw_correction_force_scale=yaw,
            terminal_force_scale=terminal_force,
            force_component_cap_n=cap,
        )
        candidates.append(ScenarioCandidate(cid, family, dict(params), scenario))
    return candidates


def generate_boundary_candidates(families: list[str] | tuple[str, ...], max_candidates_per_family: int | None = 24) -> list[ScenarioCandidate]:
    out: list[ScenarioCandidate] = []
    for family in families:
        out.extend(generate_boundary_family_candidates(str(family), max_candidates=max_candidates_per_family))
    return out


def register_boundary_candidate_scenarios(candidates: list[ScenarioCandidate]) -> None:
    register_scenarios([candidate.scenario for candidate in candidates])


def boundary_candidate_from_yaml_dict(data: dict[str, Any]) -> ScenarioCandidate:
    scenario_data = dict(data['scenario'])
    if isinstance(scenario_data.get('waypoints'), list):
        scenario_data['waypoints'] = tuple(tuple(float(v) for v in point) for point in scenario_data['waypoints'])
    for key in ['support_offset_bias_m']:
        if isinstance(scenario_data.get(key), list):
            scenario_data[key] = tuple(tuple(float(v) for v in point) for point in scenario_data[key])
    for key in ['yaw_offset_bias_rad', 'slide_z_offsets_mm', 'diagnostic_force_bias_n']:
        if isinstance(scenario_data.get(key), list):
            scenario_data[key] = tuple(float(v) for v in scenario_data[key])
    scenario = Scenario(**scenario_data)
    return ScenarioCandidate(
        candidate_id=str(data['candidate_id']),
        family=str(data['family']),
        params=dict(data.get('params', {})),
        scenario=scenario,
    )


__all__ = [
    'BOUNDARY_FAMILY_NAMES',
    'generate_boundary_family_candidates',
    'generate_boundary_candidates',
    'register_boundary_candidate_scenarios',
    'boundary_candidate_from_yaml_dict',
    'path_diagnostics',
]
