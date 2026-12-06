"""A route through the town, and the lane reference along it (city driving).

RoutePlanner.build() walks the CARLA road graph from the ego spawn point in fixed steps.
Where the road branches (junctions), it picks a branch by turn direction:

    route:
      turns: [right, left, straight]   # used at the junctions in this order ...
      then: random                     # ... and afterwards: random | straight | right | left

A branch's direction is the heading change from the junction entry to its exit
(> +30 deg = right in CARLA's left-handed frame, < -30 deg = left). If the wanted
direction does not exist at a junction, a random available branch is taken.
The route never changes lanes, so the turns on offer depend on the start lane: in
Town10HD the rightmost lane turns right or goes straight, left turns start from the
left lane (vehicle.spawn.lane_shift: 1).

RouteLaneReference gives the same LaneEstimate as MapLaneReference, but from the
route points, so the controller turns at junctions instead of going straight on. The
lane polynomial is fitted only over a short window (a 90 deg turn does not fit a
parabola over 30 m) and gives the offset and heading error. The curvature (steering
feed-forward) is the route's own curvature at the car, a little ahead: a parabola fitted
across the start or end of a turn averages it and lags behind, so the car would drift
wide in the turn and overshoot after it. `curvature_ahead_1pm` holds the sharpest
curvature of the next `preview_m`, so the speed planner slows down before a turn, and
debug["path_xy"] holds the route ahead in the vehicle frame for the obstacle corridor.
"""
from __future__ import annotations

import logging
import math
import random
from typing import List, Optional

import numpy as np

from lanebot.interfaces import LaneEstimate
from lanebot.sim.map_lane import fit_lane, world_to_vehicle

log = logging.getLogger(__name__)

TURN_THRESHOLD_DEG = 30.0


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def branch_direction(wp, max_m: float = 80.0, step: float = 2.0) -> str:
    """'left' / 'right' / 'straight' for the branch that starts at waypoint wp (junction entry)."""
    yaw0 = wp.transform.rotation.yaw
    cur, travelled = wp, 0.0
    while travelled < max_m:
        nxt = cur.next(step)
        if not nxt:
            break
        cur = nxt[0]
        travelled += step
        if not cur.is_junction:
            break
    turn = _wrap_deg(cur.transform.rotation.yaw - yaw0)
    if turn > TURN_THRESHOLD_DEG:
        return "right"
    if turn < -TURN_THRESHOLD_DEG:
        return "left"
    return "straight"


def _same_dir_neighbour(wp, side: str):
    """The neighbouring driving lane on `side` ('left' / 'right') with the same direction, or None."""
    try:
        n = wp.get_left_lane() if side == "left" else wp.get_right_lane()
    except AttributeError:
        return None
    if n is None or n.lane_id * wp.lane_id <= 0:
        return None
    if "Driving" not in str(getattr(n, "lane_type", "Driving")):
        return None
    return n


def _change_allowed(wp, side: str) -> bool:
    """Lane markings allow a change to `side` here (CARLA waypoint.lane_change: NONE / Left / Right / Both)."""
    lc = str(getattr(wp, "lane_change", "Both"))
    return "Both" in lc or side.capitalize() in lc


def _right_vec(yaw_deg: float):
    r = math.radians(yaw_deg)
    return -math.sin(r), math.cos(r)            # CARLA is left-handed: +y is to the right of +x


def _branch_ahead(wp, step: float, max_m: float):
    """Walk the lane until it branches. Returns (distance, waypoints walked, {direction: first branch wp})
    or None if it does not branch within max_m."""
    cur, d, path = wp, 0.0, []
    while d < max_m:
        nxt = cur.next(step)
        if not nxt:
            return None
        if len(nxt) > 1:
            opts = {}
            for cand in nxt:
                opts.setdefault(branch_direction(cand), cand)
            return d, path, opts
        cur = nxt[0]
        path.append(cur)
        d += step
    return None


class LaneChange:
    """A planned change to the neighbouring lane before a junction (indices into the route points).

    The route points of the whole section [i0, i_end] already lie on the target lane; `lat[i]` is where
    the source lane is relative to them (+ = right). Until the change starts the car drives at that offset,
    i.e. in its own lane; the change itself blends the offset to 0 over `length_m`."""

    def __init__(self, i0, i_latest, i_end, length_m, side, ok):
        self.i0, self.i_latest, self.i_end = i0, i_latest, i_end
        self.length_m, self.side = float(length_m), side
        self.ok = ok                      # per section point: markings allow the change
        self.state = "pending"            # pending -> active -> done
        self.i_start = i_latest           # planned start; moved earlier when the target lane is clear


class RoutePlanner:
    """Plans the route through the road graph. About `lookahead_m` before each junction it chooses the turn
    from what the car's lane AND the neighbouring same-direction lanes offer; if the turn needs another lane,
    the route changes lanes before the junction (`lane_change_m` long, ending at least `junction_margin_m`
    before it, only where the markings allow it)."""

    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.step = float(cfg.get("step_m", 1.0))
        self.length = float(cfg.get("length_m", 1500.0))
        self.turns = [str(t).lower() for t in (cfg.get("turns") or [])]
        self.then = str(cfg.get("then", "random")).lower()
        # route.seed: a number = the same route every run; null = a new random route every run (the seed
        # is logged so a run can be replayed); missing = the seed passed in (carla.seed)
        if "seed" in cfg:
            seed = cfg["seed"] if cfg["seed"] is not None else random.SystemRandom().randrange(1_000_000)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.lane_changes = bool(cfg.get("lane_changes", True))
        self.lookahead = float(cfg.get("lookahead_m", 100.0))
        self.lc_len = float(cfg.get("lane_change_m", 20.0))
        self.settle = float(cfg.get("lane_change_settle_m", 4.0))     # no start right at the section start
        self.margin = float(cfg.get("junction_margin_m", 10.0))

    # ------------------------------------------------------------ decision
    def _decide(self, cur, turns):
        """Choose the next junction's turn: (choice, side to change to or None, branch info), or None."""
        here = _branch_ahead(cur, self.step, self.lookahead) or self._through_lane(cur)
        if here is None:
            return None
        dist, _, opts = here
        lanes = {None: here}
        if self.lane_changes and dist >= self.lc_len + self.margin + 2 * self.step:
            for side in ("left", "right"):
                n = _same_dir_neighbour(cur, side)
                if n is not None:
                    b = _branch_ahead(n, self.step, self.lookahead + 20.0)
                    if b is not None and abs(b[0] - dist) <= 10.0:      # the same junction, not another one
                        lanes[side] = b
        union = sorted({d for b in lanes.values() for d in b[2]})
        wanted = turns[0] if turns else self.then
        if wanted == "random":
            choice = self.rng.choice(union)
        elif wanted == "turn":                      # left or right at random; straight only if neither exists
            sides = [d for d in union if d in ("left", "right")] or union
            # prefer a turn not yet taken at this junction, so the route does not circle the same block
            exits = {}
            for b in lanes.values():
                for d, w in b[2].items():
                    exits.setdefault(d, (w.road_id, w.lane_id))
            fresh = [d for d in sides if exits[d] not in self._taken]
            choice = self.rng.choice(fresh or sides)
        elif wanted in union:
            choice = wanted
            if turns:
                turns.pop(0)
        else:
            # keep the wanted turn for a later junction; go straight on here if possible
            choice = "straight" if "straight" in opts else self.rng.choice(sorted(opts))
            log.info("route: no %s turn at the next junction (lanes offer %s) - %s, %s kept for later",
                     wanted, union, choice, wanted)
            return choice, None, here
        if choice in opts:
            return choice, None, here
        side = next(k for k in ("left", "right") if k in lanes and choice in lanes[k][2])
        return choice, side, here

    def _through_lane(self, cur):
        """The lane only goes straight on, but a same-direction neighbour branches within lookahead_m:
        treat its junction as a decision point (its turns need a lane change). Returns the own lane as
        (distance, waypoints walked, {"straight": last wp}), or None."""
        if not self.lane_changes:
            return None
        best = None
        for side in ("left", "right"):
            n = _same_dir_neighbour(cur, side)
            b = _branch_ahead(n, self.step, self.lookahead) if n is not None else None
            if b is not None and b[0] >= self.lc_len + self.margin + 2 * self.step and (best is None or b[0] < best):
                best = b[0]
        if best is None:
            return None
        path, w = [], cur
        for _ in range(int(best / self.step)):
            nxt = w.next(self.step)
            if len(nxt) != 1:
                return None
            w = nxt[0]
            path.append(w)
        return best, path, {"straight": w}

    # --------------------------------------------------------------- build
    def build(self, start_wp) -> "Route":
        wps, lat = [start_wp], [0.0]
        changes: List[LaneChange] = []
        cur, travelled = start_wp, 0.0
        turns = list(self.turns)
        decisions = []
        self._taken = set()                # junction connectors already driven (road, lane)
        planned = None                     # turn chosen for the next junction
        planned_until = 0.0                # ... forgotten once the car is past that junction
        while travelled < self.length:
            if planned is not None and travelled > planned_until:
                planned = None             # decided for a junction this lane drove straight through
            if planned is None and not cur.is_junction:
                dec = self._decide(cur, turns)
                if dec is not None:
                    planned, side, (dist, src_path, opts) = dec
                    planned_until = travelled + dist + 10.0
                    if side is not None:
                        lc = self._lane_change(side, src_path, dist, len(wps))
                        if lc is None:              # no room / markings forbid it: take what this lane offers
                            log.info("route: cannot change lanes for the %s turn at %.0f m - staying in lane",
                                     planned, travelled + dist)
                            planned = "straight" if "straight" in opts else self.rng.choice(sorted(opts))
                        else:
                            change, sec_wps, sec_lat = lc
                            changes.append(change)
                            wps.extend(sec_wps)
                            lat.extend(sec_lat)
                            travelled += self.step * len(sec_wps)
                            cur = sec_wps[-1]
                            continue
            nxt = cur.next(self.step)
            if not nxt:
                log.info("route ends after %.0f m (road ends)", travelled)
                break
            if len(nxt) > 1:
                options = {}
                for cand in nxt:
                    options.setdefault(branch_direction(cand), cand)
                if planned is not None and planned not in options:
                    log.info("route: planned %s not offered at %.0f m (%s)", planned, travelled, sorted(options))
                choice = planned if planned in options else self.rng.choice(sorted(options))
                cur = options[choice]
                self._taken.add((cur.road_id, cur.lane_id))
                decisions.append((round(travelled), choice, sorted(options)))
                planned = None
            else:
                cur = nxt[0]
            wps.append(cur)
            lat.append(0.0)
            travelled += self.step
        route = Route(wps, lat, changes)
        log.info("route: %.0f m, %d junction decisions %s, %d lane change(s), seed %d "
                 "(replay with --set route.seed=%d)", route.length, len(decisions),
                 [d[1] for d in decisions], len(changes), self.seed, self.seed)
        route.decisions = decisions
        route.seed = self.seed
        return route

    def _lane_change(self, side, src_path, dist, i_base):
        """Route section on the `side` lane from here to `junction_margin_m` before the junction."""
        n = int((dist - self.margin) / self.step)
        sec_wps, sec_lat, ok = [], [], []
        for src in src_path[:n]:
            tgt = _same_dir_neighbour(src, side)
            if tgt is None:
                return None
            sx, sy = src.transform.location.x, src.transform.location.y
            tx, ty = tgt.transform.location.x, tgt.transform.location.y
            rx, ry = _right_vec(tgt.transform.rotation.yaw)
            sec_wps.append(tgt)
            sec_lat.append((sx - tx) * rx + (sy - ty) * ry)
            ok.append(_change_allowed(src, side) and len(ok) * self.step >= self.settle)
        k = int(math.ceil(self.lc_len / self.step))
        starts = [i for i in range(len(sec_wps) - k) if ok[i]]
        if not starts:
            return None
        change = LaneChange(i_base, i_base + starts[-1], i_base + len(sec_wps) - 1, self.lc_len, side, ok)
        return change, sec_wps, sec_lat


class Route:
    def __init__(self, waypoints: List, lat=None, changes=None):
        self.wps = waypoints
        n = len(waypoints)
        self.base_xy = np.array([[w.transform.location.x, w.transform.location.y] for w in waypoints],
                                dtype=float).reshape(-1, 2)
        self.base_yaw = np.radians([w.transform.rotation.yaw for w in waypoints])
        self.right = np.stack([-np.sin(self.base_yaw), np.cos(self.base_yaw)], axis=1) if n else np.zeros((0, 2))
        self.lat = np.zeros(n) if lat is None else np.asarray(lat, dtype=float)
        # arc length along the lane that is continuous at each step: a lane-change section's points jump
        # sideways onto the target lane where it starts, its source-lane points (+ lat) where it ends
        if n > 1:
            src_xy = self.base_xy + self.lat[:, None] * self.right
            self.seg = np.minimum(np.hypot(*np.diff(self.base_xy, axis=0).T), np.hypot(*np.diff(src_xy, axis=0).T))
        else:
            self.seg = np.zeros(0)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.junction = np.array([bool(w.is_junction) for w in waypoints])
        self.changes: List[LaneChange] = list(changes or [])
        self.offset = np.zeros(n)          # applied lateral offset (+ = right): lane-change sections
        self._update_geometry()
        for c in self.changes:
            self.plan_change(c, c.i_latest)
        self.idx = 0
        self.decisions = []

    def plan_change(self, c: "LaneChange", i_start: int):
        """Drive in the source lane until i_start, then blend into the target lane over c.length_m."""
        c.i_start = i_start
        s0 = self.s[i_start]
        for i in range(c.i0, c.i_end + 1):
            if i < i_start:
                self.offset[i] = self.lat[i]
            else:
                f = min(max((self.s[i] - s0) / c.length_m, 0.0), 1.0)
                self.offset[i] = self.lat[i] * (1.0 - (3 * f * f - 2 * f * f * f))     # smoothstep
        self._update_geometry()

    def _update_geometry(self):
        """Driven path = map points + lateral offset; heading and curvature follow from it."""
        self.xy = self.base_xy + self.offset[:, None] * self.right
        yaw = self.base_yaw.copy()
        for c in self.changes:
            # in a lane-change section the map points jump to the target lane at its start: take the
            # heading from the driven path itself, which is continuous
            a, b = max(c.i0 - 2, 0), min(c.i_end + 3, len(yaw))
            if b - a >= 3:
                d = np.gradient(self.xy[a:b], axis=0)
                yaw[a:b] = np.arctan2(d[:, 1], d[:, 0])
        self.yaw = yaw
        kappa = np.zeros(len(self.wps))
        if len(self.seg):
            dyaw = np.array([math.radians(_wrap_deg(math.degrees(b - a))) for a, b in zip(yaw[:-1], yaw[1:])])
            kappa[1:] = dyaw / np.maximum(self.seg, 1e-3)
            kappa = np.convolve(kappa, np.ones(3) / 3.0, mode="same")      # smooth over ~3 points
        self.kappa = kappa

    def lane_change_active(self, s: float) -> bool:
        """The car is inside a started lane change (for lane-invasion bookkeeping and the vision handover)."""
        return any(c.state == "active" and self.s[c.i_start] - 1.0 <= s <= self.s[c.i_start] + c.length_m + 3.0
                   for c in self.changes)

    @property
    def length(self) -> float:
        return float(self.s[-1]) if len(self.s) else 0.0

    def localize(self, x: float, y: float, yaw_deg: Optional[float] = None) -> int:
        """Nearest route point near the last one (the route may cross itself, so never search globally)."""
        lo = max(0, self.idx - 10)
        hi = min(len(self.wps), self.idx + 60)
        d2 = (self.xy[lo:hi, 0] - x) ** 2 + (self.xy[lo:hi, 1] - y) ** 2
        self.idx = lo + int(np.argmin(d2))
        return self.idx

    def progress_m(self) -> float:
        return float(self.s[self.idx])

    def remaining_m(self) -> float:
        return self.length - self.progress_m()

    def indices_between(self, s_from: float, s_to: float) -> range:
        a = int(np.searchsorted(self.s, s_from, side="left"))
        b = int(np.searchsorted(self.s, s_to, side="right"))
        return range(max(a, 0), min(b, len(self.wps)))

    def junction_within(self, behind_m: float, ahead_m: float) -> bool:
        s0 = self.progress_m()
        r = self.indices_between(s0 - behind_m, s0 + ahead_m)
        return bool(self.junction[r.start:r.stop].any()) if len(r) else False

    def max_curvature(self, ahead_m: float) -> float:
        s0 = self.progress_m()
        r = self.indices_between(s0, s0 + ahead_m)
        return float(np.abs(self.kappa[r.start:r.stop]).max()) if len(r) else 0.0


class LaneChangeExecutor:
    """Runs the route's planned lane changes. Each tick `update(s, clear)` gets the car's route position and
    whether the target lane is free. A change starts as soon as the car is in its section, the markings
    allow it and the lane is clear. Until then the car stays in its lane; if the lane is still not clear at
    the latest start point, a speed cap makes the car wait there.

    Pure Python (no CARLA): unit-tested in tests/test_city.py."""

    def __init__(self, route: Route, safety=None):
        self.route = route
        self.safety = safety
        self.current: Optional[LaneChange] = None
        self.started = 0
        self.waited_s = 0.0

    def pending(self, s: float) -> Optional[LaneChange]:
        """The change whose section the car is in, if it is not done yet."""
        r = self.route
        for c in r.changes:
            if c.state != "done" and r.s[c.i0] - 1.0 <= s <= r.s[c.i_end] + 1.0:
                return c
        return None

    def update(self, s: float, clear: bool, dt: float = 0.05):
        """Returns (status, speed_cap or None). status: '' | 'wait' | 'active'."""
        r = self.route
        for c in r.changes:                               # finish the changes the car has driven through
            if c.state == "active" and s > r.s[c.i_start] + c.length_m:
                c.state = "done"
                log.info("lane change to the %s done", c.side)
        c = self.pending(s)
        self.current = c
        if c is None:
            return "", None
        if c.state == "active":
            return "active", None
        i = min(max(int(np.searchsorted(r.s, s)), c.i0), c.i_end)
        if i <= c.i_latest and c.ok[i - c.i0] and clear:
            r.plan_change(c, i)
            c.state = "active"
            self.started += 1
            log.info("lane change to the %s starts, %.0f m before the latest start point", c.side,
                     r.s[c.i_latest] - s)
            return "active", None
        self.waited_s += dt
        if self.safety is None:
            return "wait", None
        return "wait", self.safety.approach_speed(max(r.s[c.i_latest] - s, 0.0), margin=0.5)


class RouteLaneReference:
    """Lane geometry along the planned route (drop-in for MapLaneReference.estimate)."""

    def __init__(self, route: Route, cfg: dict):
        self.route = route
        self.behind = float(cfg.get("fit_behind_m", 3.0))
        self.ahead_min = float(cfg.get("fit_ahead_min_m", 8.0))
        self.ahead_time = float(cfg.get("fit_ahead_time_s", 1.5))
        self.preview = float(cfg.get("curvature_preview_m", 20.0))
        self.ff_preview_s = float(cfg.get("feedforward_preview_s", 0.3))
        self.corridor_m = float(cfg.get("corridor_length_m", 60.0))

    def estimate(self, vehicle_transform, speed_mps: float = 0.0) -> LaneEstimate:
        loc = vehicle_transform.location
        r = self.route
        i = r.localize(loc.x, loc.y)
        if r.remaining_m() < 1.0:
            return LaneEstimate.invalid("route")
        s0 = r.s[i]
        ahead = max(self.ahead_min, self.ahead_time * max(speed_mps, 0.0))
        idx = r.indices_between(s0 - self.behind, s0 + ahead)
        if len(idx) < 3:
            return LaneEstimate.invalid("route")
        px, py = r.xy[idx.start:idx.stop, 0], r.xy[idx.start:idx.stop, 1]
        xs, ys = world_to_vehicle(px, py, loc.x, loc.y, vehicle_transform.rotation.yaw)
        wp = r.wps[i]
        est = fit_lane(np.asarray(xs), np.asarray(ys), wp.lane_width, "route")
        if not est.valid:
            return est
        k_idx = r.indices_between(s0, s0 + max(2.0, self.ff_preview_s * max(speed_mps, 0.0)))
        if len(k_idx):
            est.curvature_1pm = float(np.mean(r.kappa[k_idx.start:k_idx.stop]))
        est.curvature_ahead_1pm = r.max_curvature(self.preview)
        c_idx = r.indices_between(s0 - 2.0, s0 + self.corridor_m)
        cx, cy = world_to_vehicle(r.xy[c_idx.start:c_idx.stop, 0], r.xy[c_idx.start:c_idx.stop, 1],
                                  loc.x, loc.y, vehicle_transform.rotation.yaw)
        est.debug["path_xy"] = np.stack([np.asarray(cx), np.asarray(cy)], axis=1)
        est.debug["waypoint"] = wp
        return est
