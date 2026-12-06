"""Bridge short vision dropouts with the map lane.

When the camera loses the lane (faded paint, glare, shadow), the map lane is
used for at most `max_distance_m` of travel. After that the lane counts as lost
and the state machine makes its normal SAFE_STOP. The budget refills only once
vision has seen the lane again for `recover_frames` frames in a row, so a
flickering detector cannot extend the bridge indefinitely.

The bridge is limited on purpose: over longer distances the map route can pick
a different branch at a junction than the road the car is really on.

Pure Python: no CARLA calls, so it is unit-tested in tests/.
"""
from __future__ import annotations

import logging
import math
from dataclasses import replace

from lanebot.interfaces import LaneEstimate

log = logging.getLogger(__name__)


class MapLaneBridge:
    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", False))
        self.max_distance_m = float(cfg.get("max_distance_m", 40.0))
        self.confidence = float(cfg.get("confidence", 0.5))
        self.recover_frames = int(cfg.get("recover_frames", 5))
        self.used_m = 0.0
        self.vision_ok_frames = 0
        self.active = False

    def select(self, vision: LaneEstimate, map_lane: LaneEstimate, travelled_m: float) -> LaneEstimate:
        """Lane to drive on this frame. `travelled_m` is the distance since the last frame."""
        if vision.valid:
            self.vision_ok_frames += 1
            if self.vision_ok_frames >= self.recover_frames:
                self.used_m = 0.0
            self.active = False
            return vision
        self.vision_ok_frames = 0
        if not self.enabled or not map_lane.valid or self.used_m >= self.max_distance_m:
            self.active = False
            return vision
        self.used_m += max(travelled_m, 0.0)
        self.active = True
        return replace(map_lane, confidence=self.confidence, source="map_bridge", debug={})


class JunctionHandover:
    """Steer on the planned route through junctions (city driving with vision lanes).

    Junctions have no lane markings and the camera cannot know which way the route turns,
    so from `before_m` ahead of a junction until `after_m` behind it the route lane is used.
    After that the route stays in charge until vision has found the lane again AND agrees
    with the route lane (offset within `agree_m`, heading within `agree_deg`) for
    `recover_frames` frames in a row. Right after a junction the detector restarts from
    scratch and can lock onto the wrong pair of lines (crosswalks, the next lane), which
    would steer the car a metre off. After `max_extra_m` without agreement vision takes
    over anyway (logged), so a wrong map cannot hold the car forever.

    Outside junctions the same check guards the camera everywhere on the route: if vision
    is lost, or disagrees with the route lane by more than `disagree_m` for
    `disagree_frames` frames, the route lane takes over until they agree again. The route
    comes from the HD map and the car's localisation, so this is a map cross-check of the
    camera, not a replacement: the share of the drive on each source is in the summary.
    """

    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", True))
        self.before_m = float(cfg.get("before_m", 12.0))
        self.after_m = float(cfg.get("after_m", 4.0))
        self.recover_frames = int(cfg.get("recover_frames", 3))
        self.max_extra_m = float(cfg.get("max_extra_m", 80.0))
        self.agree_m = float(cfg.get("agree_m", 0.35))
        self.agree_rad = math.radians(float(cfg.get("agree_deg", 5.0)))
        self.disagree_m = cfg.get("disagree_m", 0.6)        # None / 0 = no cross-check outside junctions
        self.disagree_frames = int(cfg.get("disagree_frames", 3))
        self.disagree_rad = math.radians(float(cfg.get("disagree_deg", 5.0)))
        # the camera only gets the lane back where the map shows no real bend ahead: in bends it lags
        self.handback_max_curv = cfg.get("handback_max_curvature", 0.02)
        self.bad_frames = 0
        self.reason = ""
        self.active = False
        self.in_zone = False
        self.just_left_zone = False
        self.need_reset = False
        self.ok_frames = 0
        self.extra_m = 0.0

    def select(self, vision: LaneEstimate, route_lane: LaneEstimate, in_zone: bool,
               travelled_m: float, cross_check: bool = True) -> LaneEstimate:
        """`in_zone`: the car is within before_m of a junction ahead or after_m behind one.
        `route_lane`: the planned route's lane, or without a route the map's straightest lane.
        `cross_check`: also take over outside junctions when vision disagrees (route mode only).
        Returns the lane to drive on; `just_left_zone` tells the caller to reset the vision detector."""
        self.just_left_zone = self.in_zone and not in_zone
        self.in_zone = in_zone
        self.need_reset = False
        if not self.enabled or not route_lane.valid:
            self.active = False
            return vision
        if in_zone:
            self.active, self.ok_frames, self.extra_m, self.reason = True, 0, 0.0, "junction"
            return replace(route_lane, source="route")
        if not self.active and self.disagree_m and cross_check:
            bad = ((not vision.valid) or abs(vision.offset_m - route_lane.offset_m) > float(self.disagree_m)
                   or abs(vision.heading_err_rad - route_lane.heading_err_rad) > self.disagree_rad)
            self.bad_frames = self.bad_frames + 1 if bad else 0
            if self.bad_frames >= self.disagree_frames:
                self.active, self.ok_frames, self.extra_m = True, 0, 0.0
                self.reason = "vision lost" if not vision.valid else "vision disagrees with map"
                self.bad_frames = 0
        if self.active:
            agree = (vision.valid and abs(vision.offset_m - route_lane.offset_m) <= self.agree_m
                     and abs(vision.heading_err_rad - route_lane.heading_err_rad) <= self.agree_rad)
            bend = route_lane.curvature_ahead_1pm
            if agree and self.handback_max_curv and bend is not None and abs(bend) > float(self.handback_max_curv):
                agree = False                   # wait for the straight: vision is weakest in bends
            self.ok_frames = self.ok_frames + 1 if agree else 0
            self.extra_m += max(travelled_m, 0.0)
            if self.ok_frames >= self.recover_frames:
                self.active = False
            elif self.extra_m > self.max_extra_m:
                log.warning("vision lane still disagrees with the route %.0f m after the junction - using it anyway",
                            self.extra_m)
                self.active = False
            else:
                self.need_reset = vision.valid and not agree and self.ok_frames == 0
                return replace(route_lane, source="route")
        return vision
