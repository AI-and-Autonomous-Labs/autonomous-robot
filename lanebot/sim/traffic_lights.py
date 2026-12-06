"""Which traffic light controls the ego lane next, and how far away its stop line is.

Every CARLA traffic light knows the waypoints of its stop lines (`get_stop_waypoints()`,
one per lane it controls). At start-up they are indexed by (road id, lane id). Each tick,
the path ahead of the car (the planned route, or the straightest road without a route)
is checked against that index: the first stop line on the path is the light that
applies, and its distance along the path minus the front-bumper offset is the distance
to stop at. The light's state is read from the simulator (as if the light broadcast it
to the car, V2I); recognising lights in the camera image is not part of this.

Red-light violations are counted here too: the front bumper passing a stop line by more
than `violation_m` while that light is red.
"""
from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

from lanebot.interfaces import TrafficLightInfo
from lanebot.sim.map_lane import next_straightest

log = logging.getLogger(__name__)


def state_name(state) -> str:
    name = getattr(state, "name", None) or str(state).split(".")[-1]
    return name if name in ("Red", "Yellow", "Green", "Off") else "Unknown"


class TrafficLightMonitor:
    def __init__(self, world, carla_map, cfg: dict, bumper_x_m: float):
        import carla
        self._carla = carla
        self.map = carla_map
        self.lookahead = float(cfg.get("lookahead_m", 60.0))
        self.violation_m = float(cfg.get("violation_m", 1.5))
        self.match_m = float(cfg.get("match_m", 1.6))
        self.bumper_x = float(bumper_x_m)
        self.lights = {}
        self.stops = {}                    # (road, lane) -> [(x, y, light)]
        try:
            actors = world.get_actors().filter("traffic.traffic_light")
        except Exception as e:             # older servers / fake world without lights
            log.warning("no traffic lights: %s", e)
            actors = []
        for tl in actors:
            self.lights[tl.id] = tl
            for wp in tl.get_stop_waypoints():
                loc = wp.transform.location
                self.stops.setdefault((wp.road_id, wp.lane_id), []).append((loc.x, loc.y, tl))
        log.info("%d traffic lights, %d stop lines", len(self.lights),
                 sum(len(v) for v in self.stops.values()))
        self.crossings: List[Tuple[int, str]] = []    # (light id, state when the bumper crossed the line)
        self.violations = 0
        self._last = {}                    # light id -> last bumper distance

    # ---------------------------------------------------------------- query
    def update(self, ego_tf, route=None) -> TrafficLightInfo:
        if not self.stops:
            return TrafficLightInfo.none()
        found = self._stop_lines_on_path(ego_tf, route)
        seen = {}
        ahead = TrafficLightInfo.none()
        for d_ref, tl in found:
            if tl.id in seen:
                continue
            d = float(d_ref - self.bumper_x)
            seen[tl.id] = d
            if not ahead.present and d > -self.violation_m:
                ahead = TrafficLightInfo(True, state_name(tl.get_state()), d, tl.id)
        # crossing / red-light violation bookkeeping
        for lid, d in seen.items():
            prev = self._last.get(lid)
            if prev is not None and prev > -self.violation_m >= d:
                st = state_name(self.lights[lid].get_state())
                self.crossings.append((lid, st))
                if st == "Red":
                    self.violations += 1
                    log.warning("RED LIGHT VIOLATION at light %d", lid)
        self._last = seen
        return ahead

    def _stop_lines_on_path(self, ego_tf, route) -> List[Tuple[float, object]]:
        """(distance from the car's reference point along the path, light) for stop lines ahead,
        including the ones up to violation_m + bumper behind it, nearest first."""
        loc = ego_tf.location
        yaw = math.radians(ego_tf.rotation.yaw)
        fx, fy = math.cos(yaw), math.sin(yaw)
        back = self.bumper_x + self.violation_m + 2.0
        path = []                          # (waypoint, s relative to the car)
        if route is not None:
            i = route.localize(loc.x, loc.y)
            ryaw = route.yaw[i]                           # project the car onto the route direction
            s_car = route.s[i] + (loc.x - route.xy[i, 0]) * math.cos(ryaw) + (loc.y - route.xy[i, 1]) * math.sin(ryaw)
            for j in route.indices_between(s_car - back, s_car + self.lookahead):
                path.append((route.wps[j], route.s[j] - s_car))
        else:
            wp = self.map.get_waypoint(loc, project_to_road=True, lane_type=self._carla.LaneType.Driving)
            if wp is None:
                return []
            w = wp.transform.location
            s = (w.x - loc.x) * fx + (w.y - loc.y) * fy
            prev = wp.previous(back)
            if prev:
                path.append((prev[0], s - back))
            cur = wp
            while s < self.lookahead and cur is not None:
                path.append((cur, s))
                cur = next_straightest(cur, 2.0)
                s += 2.0
        out = []
        for wp, s in path:
            for x, y, tl in self.stops.get((wp.road_id, wp.lane_id), ()):
                w = wp.transform.location
                if math.hypot(x - w.x, y - w.y) <= self.match_m:
                    wyaw = math.radians(wp.transform.rotation.yaw)
                    along = (x - w.x) * math.cos(wyaw) + (y - w.y) * math.sin(wyaw)
                    out.append((s + along, tl))
        out.sort(key=lambda t: t[0])
        return out


# -------------------------------------------------------------- scenario control
class LightOverride:
    """Scenario helper: hold the first light on the route in a fixed state, then release it.

        traffic_lights:
          override: {state: Red, hold_s: 12, then: Green}   # hold_s counted from the start of the run
          override: {state: Red, hold_s: 20, then: Green, from: seen}   # ... or from when the light is seen
    """

    def __init__(self, cfg: Optional[dict]):
        self.cfg = cfg or {}
        self.light = None
        self.done = False
        self.t = 0.0

    def update(self, monitor: TrafficLightMonitor, info: TrafficLightInfo, dt: float):
        if not self.cfg or self.done:
            return
        import carla
        if self.light is not None or self.cfg.get("from", "run") != "seen":
            self.t += dt
        if self.light is None and info.present:
            self.light = monitor.lights[info.light_id]
            self.light.set_state(getattr(carla.TrafficLightState, self.cfg.get("state", "Red")))
            self.light.freeze(True)
            log.info("light %d held %s for %.0f s", info.light_id, self.cfg.get("state", "Red"),
                     float(self.cfg.get("hold_s", 10.0)))
        if self.light is not None and self.t >= float(self.cfg.get("hold_s", 10.0)):
            # stays frozen in the new state until the end of the run (release() in cleanup)
            self.light.set_state(getattr(carla.TrafficLightState, self.cfg.get("then", "Green")))
            self.done = True
            log.info("light %d -> %s", self.light.id, self.cfg.get("then", "Green"))

    def release(self):
        if self.light is not None:
            try:
                self.light.freeze(False)
            except Exception:
                pass
