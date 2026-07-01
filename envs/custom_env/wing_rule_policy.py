#!/usr/bin/env python3
"""Rule-based controller for simulator sanity checks.

The controller tracks support-point targets generated from the wing-center
reference. It uses the target support-point velocity as feedforward and adds
small body-frame/yaw feedback; this is still a diagnostic baseline, not a
real-machine controller.
"""

from __future__ import annotations

import numpy as np

from envs.custom_env.wing_geometry import body_frame_error, target_support_points, wrap_angle


class WingRulePolicy:
    """Track support targets with target-velocity feedforward."""

    def __init__(
        self,
        env,
        k_x: float = 3.0,
        k_y: float = 15.0,
        k_yaw: float = 2.0,
        yaw_guard_rad: float = 0.33,
        min_lateral_gain_scale: float = 0.60,
    ):
        self.env = env
        self.k_x = float(k_x)
        self.k_y = float(k_y)
        self.k_yaw = float(k_yaw)
        self.yaw_guard_rad = float(yaw_guard_rad)
        self.min_lateral_gain_scale = float(min_lateral_gain_scale)

    def act(self, parameter_values: np.ndarray | None = None) -> np.ndarray:
        """Return chassis commands, optionally modulated by controller parameters.

        The rule controller always outputs chassis [v, omega]. In parameter-action
        mode, MAPPO changes bounded gains around this controller instead of
        changing the action dimensionality of the controller itself.
        """
        targets, target_yaws = self.env.current_targets()
        next_progress = self.env.scenario.advance(self.env.path_progress, self.env.dt)
        next_wing_pose = self.env.scenario.pose_at(next_progress)
        next_targets, next_target_yaws = target_support_points(
            next_wing_pose, self.env.support_offsets, self.env.yaw_offsets_rad
        )
        if parameter_values is None:
            params = np.tile(np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64), (self.env.agent_num, 1))
        else:
            params = np.asarray(parameter_values, dtype=np.float64)
            if params.shape != (self.env.agent_num, 4):
                raise ValueError(f'parameter_values shape {params.shape} != ({self.env.agent_num}, 4)')
        actions = np.zeros((self.env.agent_num, 2), dtype=np.float64)
        for i in range(self.env.agent_num):
            speed_scale, yaw_gain_scale, support_gain_scale, _force_balance_gain = params[i]
            pose = self.env.robot_state[i, :3]
            err_body = body_frame_error(pose, targets[i])
            heading = np.array([np.cos(pose[2]), np.sin(pose[2])], dtype=np.float64)
            target_velocity = (next_targets[i] - targets[i]) / max(1e-9, self.env.dt)
            v_ff = float(np.dot(target_velocity, heading))
            w_ff = float(wrap_angle(next_target_yaws[i] - target_yaws[i]) / max(1e-9, self.env.dt))
            yaw_error = float(wrap_angle(target_yaws[i] - pose[2]))

            yaw_margin = max(0.0, 1.0 - abs(yaw_error) / max(1e-9, self.yaw_guard_rad))
            lateral_gain = self.k_y * (self.min_lateral_gain_scale + (1.0 - self.min_lateral_gain_scale) * yaw_margin)
            v = speed_scale * (v_ff + support_gain_scale * self.k_x * float(err_body[0]))
            w = w_ff + support_gain_scale * lateral_gain * float(err_body[1]) + yaw_gain_scale * self.k_yaw * yaw_error
            actions[i, 0] = np.clip(v, -self.env.v_max, self.env.v_max)
            actions[i, 1] = np.clip(w, -self.env.w_max, self.env.w_max)
        return actions.astype(np.float32)
