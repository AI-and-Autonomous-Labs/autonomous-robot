"""Following a moving vehicle (adaptive cruise control) in city traffic.

LeadTracker: the LiDAR detector gives only the distance to the nearest object in the
lane. The speed of that object along our lane is estimated from how the distance
changes over the last `window_s` seconds (least-squares slope of distance over time):

    v_lead = v_ego + d(distance)/dt

A jump in distance larger than `jump_m` means a different object (a car cut in, or
the car ahead turned off), so the history restarts.

FollowingModel: the speed cap while following
    desired gap     g(v)  = standstill_gap + time_gap * v_ego
    gap control     v_cmd = v_lead + k_gap * (distance - g(v))
    safety bound    v_safe: our stopping distance (reaction + comfortable braking) must fit into
                    distance - standstill_gap + the lead's own braking distance (assumed at lead_decel)
    cap = clamp(min(v_cmd, v_safe), 0, cruise)

Pure Python: no CARLA calls, so it is unit-tested in tests/.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Optional

from lanebot.interfaces import ObstacleInfo


class LeadTracker:
    def __init__(self, cfg: dict):
        self.window_s = float(cfg.get("window_s", 0.6))
        self.min_samples = int(cfg.get("min_samples", 6))
        self.jump_m = float(cfg.get("jump_m", 3.0))
        self.hist: deque = deque()                 # (t, distance, ego_speed)
        self.speed: Optional[float] = None
        self.t = 0.0

    def reset(self):
        self.hist.clear()
        self.speed = None

    def update(self, obstacle: ObstacleInfo, ego_speed_mps: float, dt: float) -> ObstacleInfo:
        """Fill obstacle.speed_mps (in place) and return the obstacle."""
        self.t += dt
        if not obstacle.detected:
            self.reset()
            obstacle.speed_mps = None
            return obstacle
        if obstacle.raw_detected and math.isfinite(obstacle.distance_m):
            if self.hist and abs(obstacle.distance_m - self._predict()) > self.jump_m:
                self.reset()                        # a different object
            self.hist.append((self.t, obstacle.distance_m, ego_speed_mps))
        while self.hist and self.t - self.hist[0][0] > self.window_s:
            self.hist.popleft()
        if len(self.hist) >= self.min_samples:
            rate = self._slope()
            v_ego = sum(h[2] for h in self.hist) / len(self.hist)
            self.speed = v_ego + rate
        obstacle.speed_mps = self.speed
        return obstacle

    def _slope(self) -> float:
        n = len(self.hist)
        ts = [h[0] for h in self.hist]
        ds = [h[1] for h in self.hist]
        tm, dm = sum(ts) / n, sum(ds) / n
        var = sum((t - tm) ** 2 for t in ts)
        if var < 1e-9:
            return 0.0
        return sum((t - tm) * (d - dm) for t, d in zip(ts, ds)) / var

    def _predict(self) -> float:
        t0, d0, _ = self.hist[-1]
        if len(self.hist) >= self.min_samples:
            return d0 + self._slope() * (self.t - t0)
        return d0


class FollowingModel:
    def __init__(self, cfg: dict, safety_cfg: dict):
        self.standstill_gap = float(cfg.get("standstill_gap_m", 4.0))
        self.time_gap = float(cfg.get("time_gap_s", 1.5))
        self.k_gap = float(cfg.get("k_gap", 0.3))
        self.lead_decel = float(cfg.get("lead_decel_mps2", 6.0))
        self.moving_on = float(cfg.get("moving_speed_mps", 1.5))
        self.moving_off = float(cfg.get("stopped_speed_mps", 0.7))
        self.engage_margin = float(cfg.get("engage_margin_m", 15.0))
        self.drive_off_m = float(cfg.get("drive_off_m", 1.0))      # stopped behind a lead: resume once it is
                                                                   # this much further away and moving
        self.t_react = float(safety_cfg["reaction_time_s"])
        self.a_comf = float(safety_cfg["comfort_decel_mps2"])

    def desired_gap(self, v_ego: float) -> float:
        return self.standstill_gap + self.time_gap * max(v_ego, 0.0)

    def engage_distance(self, v_ego: float) -> float:
        """Start following once the lead is this close."""
        return self.desired_gap(v_ego) + self.engage_margin

    def safe_speed(self, distance: float, v_lead: float) -> float:
        room = distance - self.standstill_gap + max(v_lead, 0.0) ** 2 / (2 * self.lead_decel)
        if room <= 0:
            return 0.0
        a, t = self.a_comf, self.t_react
        return max(0.0, -a * t + math.sqrt((a * t) ** 2 + 2 * a * room))

    def speed_cap(self, distance: float, v_lead: float, v_ego: float, cruise: float) -> float:
        v_cmd = v_lead + self.k_gap * (distance - self.desired_gap(v_ego))
        return max(0.0, min(v_cmd, self.safe_speed(distance, v_lead), cruise))

    def is_moving(self, obstacle: ObstacleInfo, was_moving: bool) -> bool:
        """Hysteresis on the lead's estimated speed; unknown speed counts as standing still."""
        if not obstacle.detected or obstacle.speed_mps is None:
            return False
        return obstacle.speed_mps > (self.moving_off if was_moving else self.moving_on)
