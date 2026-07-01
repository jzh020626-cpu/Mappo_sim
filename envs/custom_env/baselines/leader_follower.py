"""Payload Leader-Follower baseline.

Tracer2 is used as a virtual leader. The leader tracks its payload support path;
followers track fixed offsets relative to the leader reference. This keeps the
baseline model-based and distinct from the Virtual Structure controller while
preserving the same chassis-only interface.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from envs.custom_env.wing_geometry import body_frame_error, rot2, target_support_points, wrap_angle


class LeaderFollowerBaseline:
    """Leader-follower kinematic formation controller for wing transport."""

    metadata = {
        'name': 'Leader-Follower',
        'category': 'model_based_formation',
        'uses_training': False,
        'uses_force_reward': False,
        'uses_slide_action': False,
        'uses_force_proxy': 'diagnostic_only',
        'action_space': 'continuous chassis velocity [v, omega]',
    }

    def __init__(
        self,
        env: Any,
        leader_index: int = 1,
        leader_k_x: float = 3.0,
        leader_k_y: float = 15.0,
        leader_k_yaw: float = 2.0,
        follower_k_x: float = 2.7,
        follower_k_y: float = 11.0,
        follower_k_yaw: float = 1.6,
    ):
        self.env = env
        self.leader_index = int(leader_index)
        self.leader_k_x = float(leader_k_x)
        self.leader_k_y = float(leader_k_y)
        self.leader_k_yaw = float(leader_k_yaw)
        self.follower_k_x = float(follower_k_x)
        self.follower_k_y = float(follower_k_y)
        self.follower_k_yaw = float(follower_k_yaw)

    def reset(self) -> None:
        """Stateless baseline hook for evaluator symmetry."""
        return None

    def _leader_relative_targets(self, progress: float) -> tuple[np.ndarray, np.ndarray]:
        wing_pose = self.env.scenario.pose_at(progress)
        payload_targets, payload_yaws = target_support_points(wing_pose, self.env.support_offsets, self.env.yaw_offsets_rad)
        leader_xy = payload_targets[self.leader_index]
        leader_frame_yaw = float(wing_pose[2])
        rotation = rot2(leader_frame_yaw)
        relative_offsets = self.env.support_offsets - self.env.support_offsets[self.leader_index]
        targets = np.zeros_like(payload_targets)
        target_yaws = np.zeros_like(payload_yaws)
        targets[self.leader_index] = leader_xy
        target_yaws[self.leader_index] = payload_yaws[self.leader_index]
        for idx in range(self.env.agent_num):
            if idx == self.leader_index:
                continue
            targets[idx] = leader_xy + rotation @ relative_offsets[idx]
            target_yaws[idx] = wrap_angle(leader_frame_yaw + self.env.yaw_offsets_rad[idx])
        return targets, wrap_angle(target_yaws)

    def act(self) -> np.ndarray:
        """Return leader-follower [v, omega] actions."""
        targets, target_yaws = self._leader_relative_targets(self.env.path_progress)
        next_progress = self.env.scenario.advance(self.env.path_progress, self.env.dt)
        next_targets, next_target_yaws = self._leader_relative_targets(next_progress)
        actions = np.zeros((self.env.agent_num, 2), dtype=np.float64)
        for idx in range(self.env.agent_num):
            pose = self.env.robot_state[idx, :3]
            err_body = body_frame_error(pose, targets[idx])
            heading = np.array([np.cos(pose[2]), np.sin(pose[2])], dtype=np.float64)
            target_velocity = (next_targets[idx] - targets[idx]) / max(1e-9, self.env.dt)
            v_ff = float(np.dot(target_velocity, heading))
            w_ff = float(wrap_angle(next_target_yaws[idx] - target_yaws[idx]) / max(1e-9, self.env.dt))
            yaw_error = float(wrap_angle(target_yaws[idx] - pose[2]))
            if idx == self.leader_index:
                k_x, k_y, k_yaw = self.leader_k_x, self.leader_k_y, self.leader_k_yaw
            else:
                k_x, k_y, k_yaw = self.follower_k_x, self.follower_k_y, self.follower_k_yaw
            v = v_ff + k_x * float(err_body[0])
            w = w_ff + k_y * float(err_body[1]) + k_yaw * yaw_error
            actions[idx, 0] = np.clip(v, -self.env.v_max, self.env.v_max)
            actions[idx, 1] = np.clip(w, -self.env.w_max, self.env.w_max)
        return actions.astype(np.float32)
