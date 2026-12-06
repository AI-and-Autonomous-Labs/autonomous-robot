"""Lateral (steering) control: PID lane keeping (SCRUM-30) with steering
limits (SCRUM-31).

Error fed to the PID = predicted lateral error a short distance ahead:
    e = (offset - target_offset) + L * sin(heading_err),  L = max(L_min, t_look * v)
While avoiding, the planned path's slope is subtracted from the heading term
(preview) and its curvature is added to the feed-forward, so the car follows
the sideways path without lagging behind it.
Positive e means the car is (or soon will be) right of where it should be,
so it must steer left: steer = -PID(e) + curvature feed-forward.
Limits: |steer| shrinks linearly with speed and the steering rate is capped.
"""
from __future__ import annotations

import math

from lanebot.control.pid import PID
from lanebot.interfaces import LaneEstimate


class LateralController:
    def __init__(self, cfg: dict, max_wheel_angle_deg: float = 70.0):
        self.cfg = cfg
        self.pid = PID(cfg["kp"], cfg["ki"], cfg["kd"], i_limit=cfg["i_limit"],
                       out_min=-1.0, out_max=1.0)
        self.max_wheel_angle = math.radians(max_wheel_angle_deg)
        self.prev_steer = 0.0
        self.last_error = 0.0

    def reset(self):
        self.pid.reset()
        self.prev_steer = 0.0

    def steer_limit(self, speed_mps: float) -> float:
        c = self.cfg
        frac = min(max(speed_mps / c["high_speed_mps"], 0.0), 1.0)
        return c["max_steer"] + frac * (c["max_steer_high_speed"] - c["max_steer"])

    def update(self, lane: LaneEstimate, target_offset_m: float, speed_mps: float, dt: float,
               target_slope: float = 0.0, target_curvature: float = 0.0) -> float:
        """target_slope / target_curvature describe a planned sideways path (avoidance);
        they are 0 for normal lane keeping."""
        c = self.cfg
        if not lane.valid:
            # no lane: hold the wheel straight-ish, decay towards zero
            steer = self._rate_limit(0.5 * self.prev_steer, dt)
            self.prev_steer = steer
            return steer
        look = max(c["lookahead_min_m"], c["lookahead_time_s"] * speed_mps)
        desired_heading = math.atan(target_slope)
        error = (lane.offset_m - target_offset_m) + look * (math.sin(lane.heading_err_rad) - math.sin(desired_heading))
        self.last_error = error
        fb = -self.pid.update(error, dt)
        kappa = lane.curvature_1pm + target_curvature
        gain = c.get("steer_gain_1pm")
        if gain:        # measured: path curvature per unit of steer (includes CARLA's speed-dependent steering curve)
            ff = c["feedforward_gain"] * kappa / float(gain)
        else:           # geometry: bicycle model with the wheel angle the vehicle physics reports
            ff = c["feedforward_gain"] * math.atan(c["wheelbase_m"] * kappa) / self.max_wheel_angle
        lim = self.steer_limit(speed_mps)
        steer = max(-lim, min(lim, fb + ff))
        steer = self._rate_limit(steer, dt)
        self.prev_steer = steer
        return steer

    def _rate_limit(self, steer: float, dt: float) -> float:
        step = self.cfg["max_steer_rate_per_s"] * dt
        return max(self.prev_steer - step, min(self.prev_steer + step, steer))
