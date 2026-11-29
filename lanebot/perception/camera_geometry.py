"""Flat-ground pinhole camera model used for the bird's-eye view (BEV).

CARLA's camera is an ideal pinhole camera, so the homography between the
image and the road surface can be computed exactly from the mount height,
pitch and field of view - no manual calibration points needed.

Ground coordinates here are relative to the point on the ground directly
below the camera: X forward, Y right (metres).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    width: int
    height: int
    fov_deg: float          # horizontal field of view (CARLA "fov")
    height_m: float         # camera height above the road
    pitch_deg: float        # negative = tilted down (CARLA convention)

    @property
    def focal_px(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))

    def ground_to_pixel(self, X: np.ndarray, Y: np.ndarray):
        """Project ground points (X fwd, Y right, Z = -height) into pixel coordinates."""
        phi = math.radians(-self.pitch_deg)          # down-tilt, positive
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        depth = X * math.cos(phi) + self.height_m * math.sin(phi)
        up = X * math.sin(phi) - self.height_m * math.cos(phi)
        f = self.focal_px
        u = self.width / 2.0 + f * Y / depth
        v = self.height / 2.0 - f * up / depth
        return u, v, depth


@dataclass
class BEVSpec:
    x_near_m: float
    x_far_m: float
    half_width_m: float
    px_per_m_lateral: float
    px_per_m_forward: float

    @property
    def size(self):
        w = int(round(2 * self.half_width_m * self.px_per_m_lateral))
        h = int(round((self.x_far_m - self.x_near_m) * self.px_per_m_forward))
        return w, h

    # BEV pixel <-> ground metres (relative to the camera ground point)
    def ground_to_bev(self, X, Y):
        col = (np.asarray(Y) + self.half_width_m) * self.px_per_m_lateral
        row = (self.x_far_m - np.asarray(X)) * self.px_per_m_forward
        return col, row

    def bev_to_ground(self, col, row):
        X = self.x_far_m - np.asarray(row, dtype=float) / self.px_per_m_forward
        Y = np.asarray(col, dtype=float) / self.px_per_m_lateral - self.half_width_m
        return X, Y


def bev_homography(cam: CameraModel, bev: BEVSpec):
    """Return (M, M_inv): image -> BEV and BEV -> image perspective matrices."""
    Xs = np.array([bev.x_near_m, bev.x_near_m, bev.x_far_m, bev.x_far_m])
    Ys = np.array([-bev.half_width_m, bev.half_width_m, -bev.half_width_m, bev.half_width_m])
    u, v, depth = cam.ground_to_pixel(Xs, Ys)
    if np.any(depth <= 0):
        raise ValueError("BEV window is behind the camera; check pitch / x_near_m")
    src = np.float32(np.stack([u, v], axis=1))
    col, row = bev.ground_to_bev(Xs, Ys)
    dst = np.float32(np.stack([col, row], axis=1))
    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    return M, M_inv
