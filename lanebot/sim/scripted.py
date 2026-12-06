"""Scripted actors for repeatable city tests: a lead car with a speed profile, and a pedestrian
who crosses the road in front of the ego. Both are moved kinematically (physics off, a new
pose every tick), so a scenario plays out the same way every time.

    scripted_actors:
      - kind: lead                       # drives ahead of the ego along the ego's lane / route
        blueprint: vehicle.mini.cooper
        distance_m: 30                   # start, along the lane from the ego spawn point
        profile: [[0, 0], [2, 5.5], [20, 5.5], [23, 0], [30, 0], [33, 5.5]]   # [t s, speed m/s], linear
      - kind: crossing                   # walks across the ego lane
        blueprint: walker.pedestrian.0015      # CARLA 1.0 ids start at 0015
        distance_m: 50                   # where it crosses, along the lane from the ego spawn point
        start_offset_m: -6.0             # start this far from the lane centre (- = left, + = right)
        end_offset_m: 6.0
        speed_mps: 1.4
        trigger_distance_m: 30           # starts walking when the ego's bumper is this close
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional

import numpy as np

from lanebot.sim.world import find_blueprint

log = logging.getLogger(__name__)


def interp_profile(profile, t: float) -> float:
    ts = [p[0] for p in profile]
    vs = [p[1] for p in profile]
    return float(np.interp(t, ts, vs))


def pose_on_route(route, s: float):
    """(x, y, z, yaw_deg) at arc length s along the route (linear between points)."""
    s = min(max(s, 0.0), route.length)
    i = int(np.searchsorted(route.s, s, side="right")) - 1
    i = min(max(i, 0), len(route.wps) - 2)
    seg = route.s[i + 1] - route.s[i]
    f = 0.0 if seg <= 1e-6 else (s - route.s[i]) / seg
    a, b = route.wps[i].transform, route.wps[i + 1].transform
    x = a.location.x + f * (b.location.x - a.location.x)
    y = a.location.y + f * (b.location.y - a.location.y)
    z = a.location.z + f * (b.location.z - a.location.z)
    dyaw = (b.rotation.yaw - a.rotation.yaw + 180) % 360 - 180
    return x, y, z, a.rotation.yaw + f * dyaw


class ScriptedActor:
    def __init__(self, sim, spec: dict, route):
        import carla
        self.carla = carla
        self.sim = sim
        self.spec = spec
        self.kind = spec.get("kind", "lead")
        self.route = route
        self.t = 0.0
        self.started = self.kind == "lead"
        self.finished = False
        self.s = float(spec.get("distance_m", 30.0))
        self.offset = float(spec.get("start_offset_m", -6.0))
        bp = find_blueprint(sim.world, spec["blueprint"])
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "scripted")
        self.actor = sim.world.try_spawn_actor(bp, self._transform())
        if self.actor is None:
            raise RuntimeError(f"could not spawn scripted {self.kind} {spec['blueprint']} at {self.s:.0f} m")
        self.actor.set_simulate_physics(False)
        sim.actors.append(self.actor)
        log.info("scripted %s %s at %.0f m", self.kind, bp.id, self.s)

    def _transform(self):
        x, y, z, yaw = pose_on_route(self.route, self.s)
        if self.kind == "crossing":
            r = math.radians(yaw)
            x, y = x - self.offset * math.sin(r), y + self.offset * math.cos(r)   # right vector (-sin, cos)
            yaw = yaw + (90.0 if self.spec.get("end_offset_m", 6.0) > self.offset else -90.0)
            z += 1.0                                                          # walker origin is at its centre
        else:
            z += 0.05
        return self.carla.Transform(self.carla.Location(x, y, z), self.carla.Rotation(yaw=yaw))

    def update(self, dt: float, ego_s: float, ego_bumper_m: float):
        if self.finished:
            return
        if self.kind == "lead":
            self.t += dt
            self.s += interp_profile(self.spec["profile"], self.t) * dt
            if self.s >= self.route.length - 1.0:
                self.finished = True
        else:
            if not self.started and self.s - (ego_s + ego_bumper_m) <= float(self.spec.get("trigger_distance_m", 30.0)):
                self.started = True
                log.info("scripted pedestrian starts crossing")
            if not self.started:
                return
            end = float(self.spec.get("end_offset_m", 6.0))
            step = float(self.spec.get("speed_mps", 1.4)) * dt
            if abs(end - self.offset) <= step:
                self.offset, self.finished = end, True
            else:
                self.offset += math.copysign(step, end - self.offset)
        self.actor.set_transform(self._transform())

    def speed(self) -> float:
        if self.kind == "lead":
            return interp_profile(self.spec["profile"], self.t)
        return float(self.spec.get("speed_mps", 1.4)) if self.started and not self.finished else 0.0


class ScriptedActors:
    def __init__(self, sim, specs: Optional[list], route):
        self.items: List[ScriptedActor] = [ScriptedActor(sim, s, route) for s in (specs or [])]
        self.route = route

    def update(self, dt: float, ego_tf, ego_bumper_m: float):
        if not self.items:
            return
        loc = ego_tf.location
        i = self.route.localize(loc.x, loc.y)
        for a in self.items:
            a.update(dt, float(self.route.s[i]), ego_bumper_m)

    def actors(self) -> List:
        return [a.actor for a in self.items]
