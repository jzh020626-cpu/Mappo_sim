"""Reference paths and scenario definitions for the wing transport simulator."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from envs.custom_env.wing_geometry import wrap_angle


_DYNAMIC_SCENARIOS: dict[str, 'Scenario'] = {}


def register_scenario(scenario: 'Scenario') -> None:
    """Register a process-local diagnostic scenario without touching defaults."""
    _DYNAMIC_SCENARIOS[scenario.name] = scenario


def register_scenarios(scenarios: list['Scenario'] | tuple['Scenario', ...]) -> None:
    """Register multiple process-local diagnostic scenarios."""
    for scenario in scenarios:
        register_scenario(scenario)


def clear_dynamic_scenarios(prefix: str | None = None) -> None:
    """Clear dynamic scenarios, optionally by name prefix."""
    if prefix is None:
        _DYNAMIC_SCENARIOS.clear()
        return
    for name in list(_DYNAMIC_SCENARIOS):
        if name.startswith(prefix):
            del _DYNAMIC_SCENARIOS[name]


@dataclass(frozen=True)
class Scenario:
    """Task-level wing-center reference path.

    The reference is always the wing/payload center path. Robot targets are
    generated elsewhere from this pose and the q_i support offsets.
    """

    name: str
    waypoints: tuple[tuple[float, float], ...]
    speed_mps: float
    terminal: bool = False
    delay_scale: float = 1.0
    drop_scale: float = 1.0
    init_backoff_m: float = 0.12
    support_offset_noise_m: float = 0.0
    path_type: str = 'polyline'
    turn_radius_m: float = 0.0
    terminal_precision_start: float = 0.75
    terminal_speed_scale: float = 1.0
    max_steps: int | None = None
    settle_steps_after_path_finished: int = 50
    diagnostic_only: bool = False
    force_stress_level: str = 'none'
    support_offset_bias_m: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
    yaw_offset_bias_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    slide_z_offsets_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diagnostic_force_bias_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    diagnostic_payload_yaw_error_rad: float = 0.0
    terminal_entry_progress: float = -1.0
    terminal_lateral_tolerance_m: float = 0.05
    terminal_yaw_tolerance_rad: float = 0.10
    terminal_dwell_steps: int = 10
    terminal_quality_lateral_threshold_m: float = 0.045
    terminal_quality_yaw_threshold_rad: float = 0.09
    terminal_quality_speed_threshold_mps: float = 0.08
    diagnostic_force_coupling: bool = False
    curvature_force_gain_n: float = 0.0
    terminal_force_gain_n: float = 0.0
    support_lag_force_gain_n: float = 0.0
    yaw_correction_force_gain_n: float = 0.0
    force_activation_progress: float = 0.0
    force_component_cap_n: float = 0.0

    @property
    def segment_lengths(self) -> np.ndarray:
        if self.path_type == 'l_turn_arc':
            return self._l_turn_lengths()
        pts = np.asarray(self.waypoints, dtype=np.float64)
        return np.linalg.norm(pts[1:] - pts[:-1], axis=1)

    @property
    def total_length(self) -> float:
        return float(np.sum(self.segment_lengths))

    def pose_at(self, progress_m: float) -> np.ndarray:
        if self.path_type == 'l_turn_arc':
            return self._pose_at_l_turn_arc(progress_m)
        pts = np.asarray(self.waypoints, dtype=np.float64)
        lengths = self.segment_lengths
        if len(pts) < 2:
            return np.array([pts[0, 0], pts[0, 1], 0.0], dtype=np.float64)
        remaining = float(np.clip(progress_m, 0.0, self.total_length))
        for idx, seg_len in enumerate(lengths):
            start = pts[idx]
            end = pts[idx + 1]
            vec = end - start
            yaw = math.atan2(vec[1], vec[0]) if seg_len > 1e-9 else 0.0
            if remaining <= seg_len or idx == len(lengths) - 1:
                ratio = 0.0 if seg_len <= 1e-9 else remaining / seg_len
                xy = start + ratio * vec
                return np.array([xy[0], xy[1], wrap_angle(yaw)], dtype=np.float64)
            remaining -= seg_len
        vec = pts[-1] - pts[-2]
        return np.array([pts[-1, 0], pts[-1, 1], wrap_angle(math.atan2(vec[1], vec[0]))], dtype=np.float64)

    def advance(self, progress_m: float, dt: float) -> float:
        speed = self.speed_mps
        if self.terminal and self.total_length > 1e-9:
            ratio = progress_m / self.total_length
            if ratio >= self.terminal_precision_start:
                speed *= self.terminal_speed_scale
        return float(min(self.total_length, progress_m + speed * dt))

    def curvature_at(self, progress_m: float) -> float:
        """Return path curvature proxy at progress_m in 1/m."""
        if self.path_type != 'l_turn_arc':
            return 0.0
        geom = self._l_turn_geometry()
        line1_len = float(geom['line1_len'])
        arc_len = float(geom['arc_len'])
        s = float(np.clip(progress_m, 0.0, self.total_length))
        if line1_len < s < line1_len + arc_len:
            return float(np.sign(float(geom['turn_sign'])) / max(1e-9, float(geom['radius'])))
        return 0.0

    def terminal_entry_ratio(self) -> float:
        """Return terminal-entry progress ratio, falling back to precision start."""
        if self.terminal_entry_progress >= 0.0:
            return float(self.terminal_entry_progress)
        return float(self.terminal_precision_start)

    def _l_turn_geometry(self) -> dict[str, np.ndarray | float]:
        pts = np.asarray(self.waypoints, dtype=np.float64)
        if pts.shape != (3, 2):
            raise ValueError('l_turn_arc requires exactly three 2D waypoints')
        start, corner, end = pts
        v_in = corner - start
        v_out = end - corner
        len_in = float(np.linalg.norm(v_in))
        len_out = float(np.linalg.norm(v_out))
        if len_in <= 1e-9 or len_out <= 1e-9:
            raise ValueError('l_turn_arc segments must have nonzero length')
        u_in = v_in / len_in
        u_out = v_out / len_out
        dot = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
        turn_angle = math.acos(dot)
        if turn_angle <= 1e-6:
            raise ValueError('l_turn_arc requires a nonzero heading change')
        tangent_scale = math.tan(0.5 * turn_angle)
        max_radius = min(float(self.turn_radius_m), 0.98 * len_in / max(1e-9, tangent_scale), 0.98 * len_out / max(1e-9, tangent_scale))
        radius = max_radius
        if radius <= 1e-9:
            raise ValueError('l_turn_arc turn_radius_m must be positive')
        tangent_dist = radius * tangent_scale
        turn_sign = 1.0 if np.cross(u_in, u_out) >= 0.0 else -1.0
        t1 = corner - u_in * tangent_dist
        t2 = corner + u_out * tangent_dist
        left_normal = np.array([-u_in[1], u_in[0]], dtype=np.float64)
        center = t1 + turn_sign * radius * left_normal
        start_angle = math.atan2(t1[1] - center[1], t1[0] - center[0])
        end_angle = math.atan2(t2[1] - center[1], t2[0] - center[0])
        if turn_sign > 0.0:
            delta = (end_angle - start_angle) % (2.0 * math.pi)
        else:
            delta = -((start_angle - end_angle) % (2.0 * math.pi))
        return {
            'start': start,
            'end': end,
            'u_in': u_in,
            'u_out': u_out,
            'radius': radius,
            'turn_sign': turn_sign,
            't1': t1,
            't2': t2,
            'center': center,
            'start_angle': start_angle,
            'delta': delta,
            'line1_len': float(np.linalg.norm(t1 - start)),
            'arc_len': abs(delta) * radius,
            'line2_len': float(np.linalg.norm(end - t2)),
        }

    def _l_turn_lengths(self) -> np.ndarray:
        geom = self._l_turn_geometry()
        return np.array([geom['line1_len'], geom['arc_len'], geom['line2_len']], dtype=np.float64)

    def _pose_at_l_turn_arc(self, progress_m: float) -> np.ndarray:
        geom = self._l_turn_geometry()
        line1_len = float(geom['line1_len'])
        arc_len = float(geom['arc_len'])
        line2_len = float(geom['line2_len'])
        remaining = float(np.clip(progress_m, 0.0, line1_len + arc_len + line2_len))
        u_in = np.asarray(geom['u_in'], dtype=np.float64)
        u_out = np.asarray(geom['u_out'], dtype=np.float64)
        if remaining <= line1_len:
            xy = np.asarray(geom['start'], dtype=np.float64) + u_in * remaining
            yaw = math.atan2(u_in[1], u_in[0])
            return np.array([xy[0], xy[1], wrap_angle(yaw)], dtype=np.float64)
        remaining -= line1_len
        if remaining <= arc_len:
            radius = float(geom['radius'])
            turn_sign = float(geom['turn_sign'])
            phi = float(geom['start_angle']) + turn_sign * (remaining / radius)
            center = np.asarray(geom['center'], dtype=np.float64)
            xy = center + radius * np.array([math.cos(phi), math.sin(phi)], dtype=np.float64)
            yaw = phi + turn_sign * math.pi / 2.0
            return np.array([xy[0], xy[1], wrap_angle(yaw)], dtype=np.float64)
        remaining -= arc_len
        xy = np.asarray(geom['t2'], dtype=np.float64) + u_out * remaining
        yaw = math.atan2(u_out[1], u_out[0])
        return np.array([xy[0], xy[1], wrap_angle(yaw)], dtype=np.float64)


def scenario_catalog() -> dict[str, Scenario]:
    catalog = {
        'straight_transport': Scenario(
            name='straight_transport',
            waypoints=((0.0, 0.0), (0.25, 0.0)),
            speed_mps=0.060,
            terminal=False,
            delay_scale=0.4,
            drop_scale=0.0,
            max_steps=160,
            settle_steps_after_path_finished=50,
        ),
        'l_turn_transport': Scenario(
            name='l_turn_transport',
            waypoints=((-1.9, -2.0), (1.3, -2.0), (1.3, 1.3)),
            speed_mps=0.060,
            terminal=False,
            path_type='l_turn_arc',
            turn_radius_m=3.00,
            max_steps=2200,
            settle_steps_after_path_finished=300,
        ),
        'terminal_approach': Scenario(
            name='terminal_approach',
            waypoints=((0.0, 0.0), (0.25, 0.0)),
            speed_mps=0.060,
            terminal=True,
            delay_scale=0.8,
            drop_scale=0.5,
            init_backoff_m=0.10,
            terminal_precision_start=0.75,
            terminal_speed_scale=0.75,
            max_steps=180,
            settle_steps_after_path_finished=60,
        ),
        'stale_pose_delay': Scenario(
            name='stale_pose_delay',
            waypoints=((0.0, 0.0), (0.40, 0.0)),
            speed_mps=0.060,
            terminal=False,
            delay_scale=4.0,
            drop_scale=5.0,
            max_steps=220,
            settle_steps_after_path_finished=60,
        ),
        'support_offset_noise': Scenario(
            name='support_offset_noise',
            waypoints=((0.0, 0.0), (0.45, 0.0)),
            speed_mps=0.060,
            terminal=False,
            support_offset_noise_m=0.005,
            max_steps=240,
            settle_steps_after_path_finished=70,
        ),
        'curved_transition_terminal': Scenario(
            name='curved_transition_terminal',
            waypoints=((0.0, 0.0), (1.05, 0.0), (1.05, 0.85)),
            speed_mps=0.060,
            terminal=True,
            path_type='l_turn_arc',
            turn_radius_m=0.45,
            init_backoff_m=0.11,
            terminal_precision_start=0.72,
            terminal_entry_progress=0.72,
            terminal_speed_scale=0.72,
            terminal_lateral_tolerance_m=0.04,
            terminal_yaw_tolerance_rad=0.08,
            terminal_dwell_steps=20,
            max_steps=520,
            settle_steps_after_path_finished=120,
            diagnostic_only=True,
            diagnostic_force_coupling=True,
            curvature_force_gain_n=5.0,
            terminal_force_gain_n=18.0,
            support_lag_force_gain_n=18.0,
            yaw_correction_force_gain_n=5.0,
        ),
        'l_turn_terminal_alignment_eval': Scenario(
            name='l_turn_terminal_alignment_eval',
            waypoints=((-1.2, -1.0), (0.9, -1.0), (0.9, 1.0)),
            speed_mps=0.060,
            terminal=True,
            path_type='l_turn_arc',
            turn_radius_m=1.35,
            init_backoff_m=0.12,
            terminal_precision_start=0.78,
            terminal_entry_progress=0.78,
            terminal_speed_scale=0.75,
            terminal_lateral_tolerance_m=0.04,
            terminal_yaw_tolerance_rad=0.08,
            terminal_dwell_steps=25,
            max_steps=1450,
            settle_steps_after_path_finished=180,
            diagnostic_only=True,
            diagnostic_force_coupling=True,
            curvature_force_gain_n=6.0,
            terminal_force_gain_n=20.0,
            support_lag_force_gain_n=20.0,
            yaw_correction_force_gain_n=6.0,
        ),
        'force_coupled_curve_transport': Scenario(
            name='force_coupled_curve_transport',
            waypoints=((0.0, 0.0), (1.10, 0.0), (1.10, 0.90)),
            speed_mps=0.060,
            terminal=False,
            path_type='l_turn_arc',
            turn_radius_m=0.55,
            init_backoff_m=0.12,
            terminal_entry_progress=0.75,
            max_steps=560,
            settle_steps_after_path_finished=110,
            diagnostic_only=True,
            diagnostic_force_coupling=True,
            curvature_force_gain_n=7.5,
            terminal_force_gain_n=0.0,
            support_lag_force_gain_n=24.0,
            yaw_correction_force_gain_n=7.0,
            diagnostic_payload_yaw_error_rad=0.03,
        ),
    }
    stress_by_level = {level: _force_imbalance_stress_scenario(level) for level in ('mild', 'medium', 'high')}
    catalog.update({scenario.name: scenario for scenario in stress_by_level.values()})
    catalog['force_imbalance_stress'] = stress_by_level['medium']
    aliases = {
        'scenario_0_straight_transport': catalog['straight_transport'],
        'scenario_1_l_turn_transport': catalog['l_turn_transport'],
        'scenario_2_terminal_approach': catalog['terminal_approach'],
        'scenario_3_stale_pose_delay': catalog['stale_pose_delay'],
        'scenario_4_support_offset_noise': catalog['support_offset_noise'],
    }
    catalog.update(aliases)
    catalog.update(_DYNAMIC_SCENARIOS)
    return catalog


def _force_imbalance_stress_scenario(level: str) -> Scenario:
    """Create a diagnostic-only force stress scenario.

    The path remains a normal wing-center straight transport path. Stress is
    injected only through support-offset/yaw diagnostics, slide-z offsets, and
    force proxy bias so it can audit reward scale without becoming a training
    benchmark.
    """
    specs = {
        'mild': {
            'support_offset_m': 0.02,
            'slide_z_offset_mm': 5.0,
            'yaw_perturb_rad': 0.02,
            'force_bias_n': (3.0, -3.0, 2.0),
        },
        'medium': {
            'support_offset_m': 0.05,
            'slide_z_offset_mm': 15.0,
            'yaw_perturb_rad': 0.05,
            'force_bias_n': (8.0, -8.0, 5.0),
        },
        'high': {
            'support_offset_m': 0.10,
            'slide_z_offset_mm': 30.0,
            'yaw_perturb_rad': 0.08,
            'force_bias_n': (22.0, -15.0, 14.0),
        },
    }
    if level not in specs:
        raise KeyError(f'unsupported force stress level {level!r}')
    spec = specs[level]
    support = float(spec['support_offset_m'])
    slide_z = float(spec['slide_z_offset_mm'])
    yaw = float(spec['yaw_perturb_rad'])
    return Scenario(
        name=f'force_imbalance_stress_{level}',
        waypoints=((0.0, 0.0), (0.25, 0.0)),
        speed_mps=0.060,
        terminal=False,
        delay_scale=0.4,
        drop_scale=0.0,
        max_steps=160,
        settle_steps_after_path_finished=50,
        diagnostic_only=True,
        force_stress_level=level,
        support_offset_bias_m=((0.0, support), (0.0, -support), (0.5 * support, 0.0)),
        yaw_offset_bias_rad=(0.0, 0.0, yaw),
        slide_z_offsets_mm=(slide_z, -slide_z, slide_z),
        diagnostic_force_bias_n=tuple(float(v) for v in spec['force_bias_n']),
        diagnostic_payload_yaw_error_rad=yaw,
    )


def get_scenario(name: str | None) -> Scenario:
    catalog = scenario_catalog()
    key = name or 'straight_transport'
    if key not in catalog:
        raise KeyError(f'Unknown wing transport scenario {key!r}; valid={sorted(catalog)}')
    return catalog[key]


def sample_scenario(rng: np.random.Generator) -> Scenario:
    names = ['straight_transport', 'l_turn_transport', 'terminal_approach', 'stale_pose_delay', 'support_offset_noise']
    return get_scenario(str(rng.choice(names)))
