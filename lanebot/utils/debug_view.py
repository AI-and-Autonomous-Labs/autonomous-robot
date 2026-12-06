"""Debug overlay (SCRUM-29): lane lines and centre drawn on the camera image,
BEV mask inset, and a text panel with offset, heading, state and obstacle."""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from lanebot.interfaces import LaneEstimate, ObstacleInfo, PlannerOutput

STATE_COLOURS = {
    "FOLLOW_LANE": (80, 200, 80), "BRAKING": (0, 165, 255), "STOPPED": (0, 0, 255),
    "AVOIDING": (255, 160, 0), "SAFE_STOP": (180, 0, 180),
    "FOLLOW_VEHICLE": (255, 255, 0), "STOP_AT_LIGHT": (0, 0, 200),
}


def draw_overlay(image: np.ndarray, lane: LaneEstimate, detector=None,
                 obstacle: Optional[ObstacleInfo] = None, plan: Optional[PlannerOutput] = None,
                 speed_mps: float = 0.0, steer: float = 0.0, gt: Optional[LaneEstimate] = None,
                 light=None) -> np.ndarray:
    out = image.copy()
    if detector is not None and lane.valid:
        xs = np.linspace(detector.bev.x_near_m + detector.cam_x, detector.bev.x_far_m + detector.cam_x, 30)
        yc = lane.centre_y(xs)
        half = lane.lane_width_m / 2
        left = detector.vehicle_points_to_image(xs, yc - half)
        right = detector.vehicle_points_to_image(xs, yc + half)
        poly = np.vstack([left, right[::-1]]).astype(np.int32)
        fill = out.copy()
        cv2.fillPoly(fill, [poly], (0, 160, 0))
        out = cv2.addWeighted(fill, 0.25, out, 0.75, 0)
        cv2.polylines(out, [left.astype(np.int32)], False, (0, 255, 255), 2)
        cv2.polylines(out, [right.astype(np.int32)], False, (0, 255, 255), 2)
        cv2.polylines(out, [detector.vehicle_points_to_image(xs, yc).astype(np.int32)], False, (255, 0, 255), 2)
        if obstacle is not None and obstacle.detected and math.isfinite(obstacle.distance_m):
            ox = obstacle.distance_m + detector.cam_x + 1.0
            if detector.bev.x_near_m + detector.cam_x < ox < detector.bev.x_far_m + detector.cam_x:
                p = detector.vehicle_points_to_image(np.array([ox, ox]), np.array([lane.centre_y(ox) - half, lane.centre_y(ox) + half]))
                cv2.line(out, tuple(p[0].astype(int)), tuple(p[1].astype(int)), (0, 0, 255), 4)

        mask = lane.debug.get("mask")
        if mask is not None:
            inset = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            h = out.shape[0] // 3
            w = int(inset.shape[1] * h / inset.shape[0])
            inset = cv2.resize(inset, (w, h))
            out[0:h, out.shape[1] - w:] = inset

    lines = [
        f"lane: {'OK' if lane.valid else 'LOST'} conf {lane.confidence:.2f} ({lane.source})",
        f"offset {lane.offset_m:+.2f} m  heading {math.degrees(lane.heading_err_rad):+.1f} deg",
        f"curv {lane.curvature_1pm:+.4f} 1/m  width {lane.lane_width_m:.2f} m",
        f"speed {speed_mps * 3.6:5.1f} km/h  steer {steer:+.2f}",
    ]
    if gt is not None and gt.valid:
        lines.append(f"true offset {gt.offset_m:+.2f} m")
    if obstacle is not None:
        if obstacle.detected:
            v = "" if obstacle.speed_mps is None else f", moving {obstacle.speed_mps * 3.6:.0f} km/h"
            lines.append(f"obstacle: {obstacle.distance_m:.1f} m{v}")
        else:
            lines.append("obstacle: none")
    if light is not None and light.present:
        lines.append(f"light: {light.state} in {light.distance_m:.1f} m")
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (390, 12 + 24 * len(lines)), (0, 0, 0), -1)
    out = cv2.addWeighted(panel, 0.55, out, 0.45, 0)
    y = 24
    for t in lines:
        cv2.putText(out, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24
    if plan is not None:
        col = STATE_COLOURS.get(plan.state.value, (255, 255, 255))
        cv2.putText(out, plan.state.value + (" EMERGENCY" if plan.emergency_brake else ""),
                    (10, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    return out
