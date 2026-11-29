"""Speed planning and longitudinal control.

SpeedPlanner (SCRUM-31): target speed = min(behaviour cap, curve limit), where
the curve limit is v = sqrt(a_lat_max / |curvature|), and the target may only
rise at max_accel (it may drop instantly).

LongitudinalController: speed PID -> throttle / brake, with a holding brake
when the car should stand still.
"""
from __future__ import annotations

import math

from lanebot.control.pid import PID


def kmh(v_kmh: float) -> float:
    return v_kmh / 3.6


def curve_speed_limit(curvature_1pm: float, a_lat_max: float, v_min: float, v_max: float) -> float:
    k = abs(curvature_1pm)
    if k < 1e-6:
        return v_max
    return max(v_min, min(v_max, math.sqrt(a_lat_max / k)))


class SpeedPlanner:
    def __init__(self, speed_cfg: dict, lon_cfg: dict):
        self.cruise = kmh(speed_cfg["cruise_kmh"])
        self.a_lat = speed_cfg["max_lateral_accel_mps2"]
        self.v_min_curve = kmh(speed_cfg["min_curve_speed_kmh"])
        self.max_accel = lon_cfg["max_accel_mps2"]
        self.target = 0.0

    def update(self, speed_cap: float, curvature_1pm: float, dt: float, current_speed: float) -> float:
        curve = curve_speed_limit(curvature_1pm, self.a_lat, self.v_min_curve, self.cruise)
        desired = max(0.0, min(speed_cap, curve, self.cruise))
        if desired > self.target:
            base = max(self.target, min(current_speed, desired))
            self.target = min(desired, base + self.max_accel * dt)
        else:
            self.target = desired
        return self.target


class LongitudinalController:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.pid = PID(cfg["kp"], cfg["ki"], cfg["kd"], i_limit=cfg["i_limit"], out_min=-1.0, out_max=1.0)

    def reset(self):
        self.pid.reset()

    def update(self, target_mps: float, speed_mps: float, dt: float,
               emergency: bool = False, stopped_speed: float = 0.15):
        """Return (throttle, brake)."""
        c = self.cfg
        if emergency:
            self.pid.reset()
            return 0.0, 1.0
        if target_mps < 0.05 and speed_mps < max(stopped_speed, 0.5):
            self.pid.reset()
            return 0.0, c["hold_brake"]
        u = self.pid.update(target_mps - speed_mps, dt)
        if u >= 0:
            return min(u, 1.0), 0.0
        brake = -u * c["brake_gain"]
        return 0.0, (0.0 if brake < c["brake_deadband"] else min(brake, 1.0))
