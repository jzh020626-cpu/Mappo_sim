"""Geometry helpers for the task-level three-AGV wing transport simulator."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle or angle array to [-pi, pi]."""
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def rot2(theta: float) -> np.ndarray:
    """Return a 2D rotation matrix for theta radians."""
    c = math.cos(float(theta))
    s = math.sin(float(theta))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def world_from_local(origin_xy: Sequence[float], theta: float, local_xy: Sequence[float]) -> np.ndarray:
    """Transform a 2D local point into world coordinates."""
    return np.asarray(origin_xy, dtype=np.float64) + rot2(theta) @ np.asarray(local_xy, dtype=np.float64)


def body_frame_error(robot_pose: Sequence[float], target_xy: Sequence[float]) -> np.ndarray:
    """Express target_xy - robot_xy in the robot body frame."""
    x, y, theta = [float(v) for v in robot_pose[:3]]
    delta = np.asarray(target_xy, dtype=np.float64) - np.array([x, y], dtype=np.float64)
    return rot2(-theta) @ delta


def target_support_points(
    wing_pose: Sequence[float], support_offsets: np.ndarray, yaw_offsets_rad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute support-point world targets and robot yaw targets.

    support_offsets are q_i in the wing/payload local frame. Their physical axis
    direction is inherited from the real-machine task code and remains uncertain
    until real-machine calibration confirms it.
    """
    x_w, y_w, theta_w = [float(v) for v in wing_pose[:3]]
    r = rot2(theta_w)
    points = np.asarray([np.array([x_w, y_w]) + r @ q for q in support_offsets], dtype=np.float64)
    yaws = wrap_angle(theta_w + np.asarray(yaw_offsets_rad, dtype=np.float64))
    return points, yaws


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Return upper-triangular pairwise distances for Nx2 points."""
    pts = np.asarray(points, dtype=np.float64)
    out = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            out.append(float(np.linalg.norm(pts[i] - pts[j])))
    return np.asarray(out, dtype=np.float64)


def formation_error(points: np.ndarray, support_offsets: np.ndarray) -> float:
    """Compare current pairwise robot distances to desired q_i pair distances."""
    current = pairwise_distances(points)
    desired = pairwise_distances(np.asarray(support_offsets, dtype=np.float64))
    return float(np.sum(np.abs(current - desired)))


def finite_array(values: Iterable[float], name: str) -> np.ndarray:
    """Create a float32 array and fail early on NaN/Inf."""
    arr = np.asarray(list(values), dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise FloatingPointError(f'{name} contains NaN or Inf: {arr}')
    return arr
