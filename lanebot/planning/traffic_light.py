"""When to stop for a traffic light.

    Red     -> stop at the stop line, unless the car can no longer stop in front of it even with
               full braking (it is then already committed), or it decided to go on yellow and is
               closer than its comfortable stopping distance (the light turned red while it crossed).
    Yellow  -> decided once per light, when it first turns yellow: stop if a comfortable stop still
               ends `stop_margin_m` before the line, otherwise go through. The decision is kept
               until the light changes again, so the car does not dither.
    Green / Off / Unknown / none -> go.

The speed cap while stopping is the safety model's approach speed towards the stop line.
Pure Python: no CARLA calls, so it is unit-tested in tests/.
"""
from __future__ import annotations

from lanebot.interfaces import TrafficLightInfo
from lanebot.planning.safety import SafetyModel

STOP_STATES = ("Red",)


class TrafficLightPolicy:
    def __init__(self, cfg: dict, safety: SafetyModel):
        self.enabled = bool(cfg.get("enabled", True))
        self.stop_margin = float(cfg.get("stop_margin_m", 1.0))       # bumper -> stop line when stopped
        self.passed_m = float(cfg.get("passed_m", 1.5))               # line this far behind the bumper = passed
        self.safety = safety
        self.yellow_go: dict = {}                                     # light id -> True (go) / False (stop)

    def must_stop(self, light: TrafficLightInfo, speed_mps: float) -> bool:
        if not self.enabled or light is None or not light.present or light.distance_m < -self.passed_m:
            return False
        s, d, v = self.safety, light.distance_m, max(speed_mps, 0.0)
        room = d - self.stop_margin
        if light.state == "Yellow":
            if light.light_id not in self.yellow_go:
                self.yellow_go[light.light_id] = room < s.stopping_distance(v, s.a_comf)
            return not self.yellow_go[light.light_id]
        if light.state in STOP_STATES:
            if self.yellow_go.get(light.light_id) and room < s.stopping_distance(v, s.a_comf):
                return False                       # went on yellow, now in the junction: clear it
            if v > 1.0 and room < s.stopping_distance(v, s.a_max) - self.stop_margin:
                return False                       # cannot stop any more
            return True
        self.yellow_go.pop(light.light_id, None)   # green / off: forget the yellow decision
        return False

    def speed_cap(self, light: TrafficLightInfo) -> float:
        return self.safety.approach_speed(light.distance_m, margin=self.stop_margin)

    def engage_distance(self, speed_mps: float) -> float:
        """Switch to STOP_AT_LIGHT this far before the line (the cap itself starts at the brake point)."""
        return self.safety.stopping_distance(max(speed_mps, 0.0), self.safety.a_comf) + self.stop_margin + 10.0
