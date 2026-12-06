"""City driving: lead tracking, adaptive cruise, traffic-light policy, junction handover, route planning."""
import math
import sys

import numpy as np
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lanebot.config import load_config  # noqa: E402
from lanebot.interfaces import DriveState, LaneEstimate, ObstacleInfo, TrafficLightInfo  # noqa: E402
from lanebot.planning.following import FollowingModel, LeadTracker  # noqa: E402
from lanebot.planning.lane_bridge import JunctionHandover  # noqa: E402
from lanebot.planning.safety import SafetyModel  # noqa: E402
from lanebot.planning.state_machine import BehaviourStateMachine  # noqa: E402
from lanebot.planning.traffic_light import TrafficLightPolicy  # noqa: E402
from lanebot.sim.route import LaneChangeExecutor, Route, RoutePlanner, branch_direction  # noqa: E402

CFG = load_config()
DT = CFG["carla"]["fixed_delta_s"]
LANE = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "test")
NO_OBS = ObstacleInfo(detected=False)


def obs(d, speed=None):
    return ObstacleInfo(detected=True, distance_m=d, raw_detected=True, confidence=1.0, speed_mps=speed)


def light(state, d, lid=1):
    return TrafficLightInfo(True, state, d, lid)


def fsm():
    return BehaviourStateMachine(CFG["safety"], CFG["control"]["speed"], CFG["avoidance"],
                                 CFG["following"], CFG["traffic_lights"])


class TestLeadTracker(unittest.TestCase):
    def test_estimates_lead_speed(self):
        tr = LeadTracker(CFG["following"])
        ego, lead, d = 8.0, 5.0, 30.0
        for _ in range(40):
            d += (lead - ego) * DT
            o = tr.update(obs(d), ego, DT)
        self.assertAlmostEqual(o.speed_mps, lead, delta=0.2)

    def test_static_obstacle_reads_zero(self):
        tr = LeadTracker(CFG["following"])
        d, v = 40.0, 8.0
        for _ in range(40):
            d -= v * DT
            v = max(0.0, v - 2.0 * DT)             # braking towards it
            o = tr.update(obs(d), v, DT)
        self.assertLess(abs(o.speed_mps), 0.3)

    def test_unknown_until_enough_samples_and_reset_on_jump(self):
        tr = LeadTracker(CFG["following"])
        self.assertIsNone(tr.update(obs(20.0), 5.0, DT).speed_mps)
        for _ in range(10):
            tr.update(obs(20.0), 5.0, DT)
        self.assertIsNotNone(tr.speed)
        self.assertIsNone(tr.update(obs(8.0), 5.0, DT).speed_mps)   # a different object cut in
        self.assertIsNone(tr.update(NO_OBS, 5.0, DT).speed_mps)


class TestFollowingModel(unittest.TestCase):
    def setUp(self):
        self.f = FollowingModel(CFG["following"], CFG["safety"])

    def test_holds_gap(self):
        v = 6.0
        gap = self.f.desired_gap(v)
        self.assertAlmostEqual(self.f.speed_cap(gap, v, v, 20.0), v, delta=0.01)   # at the gap: match speed
        self.assertLess(self.f.speed_cap(gap - 3, v, v, 20.0), v)                   # too close: slower
        self.assertGreater(self.f.speed_cap(gap + 3, v, v, 20.0), v)                # too far: catch up

    def test_stops_at_standstill_gap(self):
        self.assertEqual(self.f.speed_cap(self.f.standstill_gap, 0.0, 0.0, 10.0), 0.0)

    def test_never_above_cruise(self):
        self.assertLessEqual(self.f.speed_cap(100.0, 30.0, 8.0, 8.33), 8.33)


class TestTrafficLightPolicy(unittest.TestCase):
    def setUp(self):
        self.p = TrafficLightPolicy(CFG["traffic_lights"], SafetyModel(CFG["safety"]))

    def test_red_and_green(self):
        self.assertTrue(self.p.must_stop(light("Red", 30.0), 8.3))
        self.assertFalse(self.p.must_stop(light("Green", 30.0), 8.3))
        self.assertFalse(self.p.must_stop(TrafficLightInfo.none(), 8.3))
        self.assertFalse(self.p.must_stop(light("Red", -3.0), 8.3))        # already passed

    def test_yellow_decision_is_latched(self):
        self.assertTrue(self.p.must_stop(light("Yellow", 40.0, lid=7), 8.3))     # room to stop
        self.assertTrue(self.p.must_stop(light("Yellow", 5.0, lid=7), 3.0))      # keeps the decision
        self.assertFalse(self.p.must_stop(light("Yellow", 6.0, lid=8), 8.3))     # too late: go
        self.assertFalse(self.p.must_stop(light("Red", 2.0, lid=8), 8.3))        # ...and clear the junction

    def test_red_too_close_to_stop(self):
        self.assertFalse(self.p.must_stop(light("Red", 3.0), 12.0))

    def test_cap_reaches_zero_at_margin(self):
        self.assertEqual(self.p.speed_cap(light("Red", self.p.stop_margin)), 0.0)
        self.assertGreater(self.p.speed_cap(light("Red", 30.0)), 5.0)


class TestStateMachineCity(unittest.TestCase):
    def test_follow_then_lead_gone(self):
        m = fsm()
        out = m.update(LANE, obs(20.0, 5.0), 8.0, DT)
        self.assertEqual(out.state, DriveState.FOLLOW_VEHICLE)
        self.assertLess(out.speed_cap_mps, 8.0)
        self.assertFalse(out.emergency_brake)
        for _ in range(int(CFG["safety"]["clear_time_s"] / DT) + 2):
            out = m.update(LANE, NO_OBS, 6.0, DT)
        self.assertEqual(out.state, DriveState.FOLLOW_LANE)

    def test_stop_behind_lead_and_drive_off(self):
        m = fsm()
        m.update(LANE, obs(15.0, 5.0), 6.0, DT)
        self.assertEqual(m.state, DriveState.FOLLOW_VEHICLE)
        m.update(LANE, obs(4.5, 0.0), 0.0, DT)
        self.assertEqual(m.state, DriveState.STOPPED)
        out = m.update(LANE, obs(4.8, 0.3), 0.0, DT)             # creeping, not yet away
        self.assertEqual(out.state, DriveState.STOPPED)
        out = m.update(LANE, obs(6.0, 2.5), 0.0, DT)
        self.assertEqual(out.state, DriveState.FOLLOW_VEHICLE)

    def test_static_obstacle_still_brakes_and_stops(self):
        m = fsm()
        m.update(LANE, obs(15.0, 0.0), 8.0, DT)
        self.assertEqual(m.state, DriveState.BRAKING)
        m.update(LANE, obs(3.0, 0.0), 0.0, DT)
        self.assertEqual(m.state, DriveState.STOPPED)
        for _ in range(100):                                    # a parked car never "drives off"
            out = m.update(LANE, obs(3.0, 0.0), 0.0, DT)
        self.assertEqual(out.state, DriveState.STOPPED)

    def test_red_light_stop_and_go(self):
        m = fsm()
        out = m.update(LANE, NO_OBS, 8.3, DT, light=light("Red", 22.0))     # engages ~25 m before
        self.assertEqual(out.state, DriveState.STOP_AT_LIGHT)
        out = m.update(LANE, NO_OBS, 8.3, DT, light=light("Red", 12.0))     # inside the brake distance
        self.assertLess(out.speed_cap_mps, 8.3)
        out = m.update(LANE, NO_OBS, 0.0, DT, light=light("Red", 1.0))
        self.assertEqual(out.speed_cap_mps, 0.0)
        out = m.update(LANE, NO_OBS, 0.0, DT, light=light("Green", 1.0))
        self.assertEqual(out.state, DriveState.FOLLOW_LANE)
        self.assertGreater(out.speed_cap_mps, 5.0)

    def test_red_light_far_away_does_not_engage(self):
        out = fsm().update(LANE, NO_OBS, 8.3, DT, light=light("Red", 55.0))
        self.assertEqual(out.state, DriveState.FOLLOW_LANE)

    def test_lane_loss_at_red_light_is_not_safe_stop(self):
        m = fsm()
        m.update(LANE, NO_OBS, 0.0, DT, light=light("Red", 1.0))
        bad = LaneEstimate.invalid()
        for _ in range(int(3.0 / DT)):
            out = m.update(bad, NO_OBS, 0.0, DT, light=light("Red", 1.0))
        self.assertEqual(out.state, DriveState.STOP_AT_LIGHT)

    def test_queue_at_light_obstacle_and_light_caps_combine(self):
        m = fsm()
        out = m.update(LANE, obs(10.0, 0.0), 6.0, DT, light=light("Red", 20.0))
        self.assertLessEqual(out.speed_cap_mps, SafetyModel(CFG["safety"]).approach_speed(10.0) + 1e-9)

    def test_no_avoidance_behind_moving_or_light_queue(self):
        avoid = dict(CFG["avoidance"], enabled=True)
        m = BehaviourStateMachine(CFG["safety"], CFG["control"]["speed"], avoid, CFG["following"],
                                  CFG["traffic_lights"])
        m.update(LANE, obs(10.0, 0.0), 0.0, DT, light=light("Red", 15.0))
        for _ in range(int(5.0 / DT)):
            out = m.update(LANE, obs(10.0, 0.0), 0.0, DT, left_lane_free=True, light=light("Red", 15.0))
        self.assertNotEqual(out.state, DriveState.AVOIDING)


class TestRouteCorridor(unittest.TestCase):
    def test_lateral_to_path_follows_a_turn(self):
        import numpy as np
        from lanebot.perception.obstacle_detector import lateral_to_path
        # straight for 10 m, then a right turn with radius 5 m (vehicle frame: x forward, y right)
        arc = [[10 + 5 * math.sin(a), 5 - 5 * math.cos(a)] for a in np.linspace(0.1, math.pi / 2, 8)]
        path = np.array([[x, 0.0] for x in range(10)] + arc)
        pts = np.array([[5.0, 0.5], [5.0, -1.0], [14.0, 4.0], [16.5, 4.0], [-3.0, 0.0], [40.0, 0.0]])
        lat = lateral_to_path(pts, path)
        self.assertAlmostEqual(lat[0], 0.5, places=6)            # right of the path
        self.assertAlmostEqual(lat[1], -1.0, places=6)           # left of it
        self.assertGreater(lat[2], 0.5)                          # inside of the right turn = right
        self.assertLess(lat[3], -1.0)                            # outside of the turn = left
        self.assertTrue(np.isinf(lat[4]))                        # behind the start of the path
        # straight ahead of the turn: far from the path, so outside any corridor
        self.assertGreater(abs(lat[5]), 5.0)


class TestJunctionHandoverAgreement(unittest.TestCase):
    def test_vision_must_agree_with_route(self):
        h = JunctionHandover({"recover_frames": 3, "agree_m": 0.35, "max_extra_m": 20.0})
        route = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        wrong = LaneEstimate.from_coeffs((0.9, 0.0, 0.0), 3.5, 0.9, "vision")     # locked 0.9 m off
        right = LaneEstimate.from_coeffs((0.1, 0.0, 0.0), 3.5, 0.9, "vision")
        h.select(right, route, True, 0.4)
        for _ in range(10):
            self.assertEqual(h.select(wrong, route, False, 0.4).source, "route")
        self.assertTrue(h.need_reset)
        for _ in range(2):
            self.assertEqual(h.select(right, route, False, 0.4).source, "route")
        self.assertEqual(h.select(right, route, False, 0.4).source, "vision")

    def test_gives_up_after_max_extra(self):
        h = JunctionHandover({"recover_frames": 3, "max_extra_m": 5.0})
        route = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        wrong = LaneEstimate.from_coeffs((0.9, 0.0, 0.0), 3.5, 0.9, "vision")
        h.select(wrong, route, True, 1.0)
        out = [h.select(wrong, route, False, 1.0).source for _ in range(8)]
        self.assertEqual(out[-1], "vision")


class TestMapCrossCheck(unittest.TestCase):
    def test_route_takes_over_when_vision_disagrees(self):
        h = JunctionHandover({"recover_frames": 3, "disagree_m": 0.6, "disagree_frames": 3})
        route = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        good = LaneEstimate.from_coeffs((0.1, 0.0, 0.0), 3.5, 0.9, "vision")
        bad = LaneEstimate.from_coeffs((-1.2, 0.0, 0.0), 3.5, 0.9, "vision")
        self.assertEqual(h.select(good, route, False, 0.4).source, "vision")
        out = [h.select(bad, route, False, 0.4).source for _ in range(3)]
        self.assertEqual(out, ["vision", "vision", "route"])           # needs 3 bad frames
        self.assertEqual(h.reason, "vision disagrees with map")
        out = [h.select(good, route, False, 0.4).source for _ in range(3)]
        self.assertEqual(out[-1], "vision")

    def test_heading_disagreement_and_no_handback_in_bends(self):
        h = JunctionHandover({"recover_frames": 2, "disagree_m": 0.6, "disagree_frames": 2, "disagree_deg": 5})
        route = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        skewed = LaneEstimate.from_coeffs((0.1, 0.15, 0.0), 3.5, 0.9, "vision")     # ~8.5 deg off, offset fine
        out = [h.select(skewed, route, False, 0.4).source for _ in range(2)]
        self.assertEqual(out, ["vision", "route"])
        good = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 0.9, "vision")
        bend = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        bend.curvature_ahead_1pm = 0.05
        self.assertTrue(all(h.select(good, bend, False, 0.4).source == "route" for _ in range(5)))
        out = [h.select(good, route, False, 0.4).source for _ in range(2)]
        self.assertEqual(out[-1], "vision")                                      # back on the straight

    def test_off_when_disagree_is_none(self):
        h = JunctionHandover({"disagree_m": None})
        route = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 1.0, "route")
        bad = LaneEstimate.from_coeffs((-1.2, 0.0, 0.0), 3.5, 0.9, "vision")
        self.assertTrue(all(h.select(bad, route, False, 0.4).source == "vision" for _ in range(10)))


class TestJunctionHandover(unittest.TestCase):
    def test_route_in_zone_then_back_to_vision(self):
        h = JunctionHandover({"recover_frames": 3})
        vision = LaneEstimate.from_coeffs((0.0, 0.0, 0.0), 3.5, 0.9, "vision")
        route = LaneEstimate.from_coeffs((0.1, 0.0, 0.0), 3.5, 1.0, "route")
        self.assertEqual(h.select(vision, route, True, 0.4).source, "route")
        self.assertEqual(h.select(LaneEstimate.invalid(), route, False, 0.4).source, "route")
        self.assertTrue(h.just_left_zone)                       # caller resets the vision detector
        for _ in range(2):
            self.assertEqual(h.select(vision, route, False, 0.4).source, "route")
        self.assertEqual(h.select(vision, route, False, 0.4).source, "vision")


# ------------------------------------------------------------------ route planner on a fake graph
class _WP:
    """Waypoint on a tiny graph: a straight approach, then a junction with left / straight / right exits."""

    def __init__(self, x, y, yaw, kind="approach", junction=False):
        self.x, self.y, self.kind = x, y, kind
        self.is_junction = junction
        self.lane_width, self.road_id, self.lane_id = 3.5, 1, -1
        self.transform = types.SimpleNamespace(location=types.SimpleNamespace(x=x, y=y, z=0.0),
                                               rotation=types.SimpleNamespace(yaw=yaw))

    def next(self, d):
        yaw = math.radians(self.transform.rotation.yaw)
        if self.kind == "approach":
            nx = self.x + d
            if nx < 50:
                return [_WP(nx, self.y, 0.0)]
            # junction entry: three branches
            return [_WP(nx, self.y, 0.0, "j_straight", True), _WP(nx, self.y, -10.0, "j_left", True),
                    _WP(nx, self.y, 10.0, "j_right", True)]
        if self.kind.startswith("j_"):
            turn = {"j_straight": 0.0, "j_left": -90.0, "j_right": 90.0}[self.kind]
            target = turn
            cur = self.transform.rotation.yaw
            new_yaw = cur + max(-15.0, min(15.0, target - cur))
            nx, ny = self.x + d * math.cos(yaw), self.y + d * math.sin(yaw)
            done = abs(new_yaw - target) < 1e-6 and abs(cur - target) < 1e-6
            return [_WP(nx, ny, new_yaw, "exit" if done else self.kind, not done)]
        return [_WP(self.x + d * math.cos(yaw), self.y + d * math.sin(yaw), self.transform.rotation.yaw, "exit")]


class TestRoutePlanner(unittest.TestCase):
    def test_branch_direction(self):
        entry = _WP(0, 0, 0.0).next(50)
        self.assertEqual(sorted(branch_direction(w) for w in entry), ["left", "right", "straight"])

    def test_turns_follow_config(self):
        for turn, sign in (("right", 1), ("left", -1), ("straight", 0)):
            route = RoutePlanner({"length_m": 120, "step_m": 2.0, "turns": [turn]}).build(_WP(0, 0, 0.0))
            self.assertEqual(route.decisions[0][1], turn)
            end_y = route.xy[-1, 1]
            if sign == 0:
                self.assertLess(abs(end_y), 1.0)
            else:
                self.assertGreater(sign * end_y, 20.0)            # CARLA: +y is to the right

    def test_route_geometry(self):
        route = RoutePlanner({"length_m": 120, "step_m": 2.0, "turns": ["right"]}).build(_WP(0, 0, 0.0))
        self.assertAlmostEqual(route.length, 120, delta=3)
        self.assertTrue(route.junction_within(0, 60))            # junction ~50 m ahead of the start
        self.assertGreater(route.max_curvature(80), 0.05)        # the turn is visible as curvature
        route.localize(30.0, 0.2)
        self.assertAlmostEqual(route.progress_m(), 30, delta=2.1)


class _LWP:
    """Two lanes in the driving direction along +x: lane -1 at y=0 (left), lane -2 at y=3.5 (right).
    At x=100 the left lane offers left / straight, the right lane right / straight (like Town10HD)."""

    def __init__(self, x, lane_id=-2, change="Both"):
        self.x, self.lane_id, self.change = x, lane_id, change
        self.y = 0.0 if lane_id == -1 else (3.5 if lane_id == -2 else -3.5)
        self.is_junction, self.lane_width, self.road_id = False, 3.5, 1
        self.lane_type, self.lane_change = "Driving", change
        yaw = 180.0 if lane_id > 0 else 0.0
        self.transform = types.SimpleNamespace(location=types.SimpleNamespace(x=x, y=self.y, z=0.0),
                                               rotation=types.SimpleNamespace(yaw=yaw))

    def next(self, d):
        nx = self.x + d
        if nx < 100:
            return [_LWP(nx, self.lane_id, self.change)]
        turn = ("j_left", -10.0) if self.lane_id == -1 else ("j_right", 10.0)
        return [_WP(nx, self.y, 0.0, "j_straight", True), _WP(nx, self.y, turn[1], turn[0], True)]

    def get_left_lane(self):
        return _LWP(self.x, -1, self.change) if self.lane_id == -2 else _LWP(self.x, 1, self.change)

    def get_right_lane(self):
        return _LWP(self.x, -2, self.change) if self.lane_id == -1 else None


class _ThroughLWP(_LWP):
    """As _LWP, but the right lane only goes straight on through the junction at x=100."""

    def next(self, d):
        nx = self.x + d
        if nx < 100:
            return [_ThroughLWP(nx, self.lane_id, self.change)]
        return [_WP(nx, self.y, 0.0, "j_straight", True)]


class _Safety:
    def approach_speed(self, d, margin=None):
        return math.sqrt(2 * 2.0 * max(d - (margin or 0.0), 0.0))


class TestLaneChangePlanning(unittest.TestCase):
    def plan(self, turns, change="Both", **kw):
        cfg = {"length_m": 160, "step_m": 1.0, "turns": turns, "then": "straight"}
        cfg.update(kw)
        return RoutePlanner(cfg).build(_LWP(0.0, -2, change))

    def test_left_turn_from_right_lane_changes_lanes(self):
        r = self.plan(["left"])
        self.assertEqual(r.decisions[0][1], "left")
        self.assertEqual(len(r.changes), 1)
        c = r.changes[0]
        self.assertEqual(c.side, "left")
        self.assertAlmostEqual(r.lat[c.i0], 3.5, places=3)          # source lane is 3.5 m to the right
        self.assertLessEqual(r.s[c.i_latest] + 20.0, 100.0 - 10.0 + 1.0)   # done 10 m before the junction
        self.assertLess(float(np.abs(r.kappa[max(c.i0 - 3, 0):c.i_end]).max()), 0.06)   # no heading spike at the section start
        self.assertAlmostEqual(r.xy[c.i0, 1], 3.5, places=3)         # drives in its own lane until it starts
        self.assertLess(r.xy[-1, 1], -20.0)                          # then turns left

    def test_turn_mode_never_goes_straight_and_changes_lanes_for_left(self):
        seen = set()
        for seed in range(12):
            r = RoutePlanner({"length_m": 160, "step_m": 1.0, "then": "turn", "seed": seed}).build(_LWP(0.0, -2, "Both"))
            choice = r.decisions[0][1]
            self.assertIn(choice, ("left", "right"))
            self.assertEqual(len(r.changes), 1 if choice == "left" else 0)
            seen.add(choice)
        self.assertEqual(seen, {"left", "right"})

    def test_turn_mode_leaves_a_straight_only_lane(self):
        for seed in range(4):
            r = RoutePlanner({"length_m": 160, "step_m": 1.0, "then": "turn", "seed": seed}).build(_ThroughLWP(0.0, -2))
            self.assertEqual([d[1] for d in r.decisions], ["left"])         # the neighbour's turn, via a change
            self.assertEqual(len(r.changes), 1)
            self.assertEqual(r.changes[0].side, "left")
        r = RoutePlanner({"length_m": 160, "step_m": 1.0, "then": "turn", "lane_changes": False}).build(_ThroughLWP(0.0, -2))
        self.assertEqual((r.decisions, r.changes), ([], []))                  # no changes: straight through

    def test_route_seed_null_draws_a_new_seed(self):
        seeds = {RoutePlanner({"seed": None}).seed for _ in range(5)}
        self.assertGreater(len(seeds), 1)
        self.assertEqual(RoutePlanner({"seed": 7}, seed=42).seed, 7)
        self.assertEqual(RoutePlanner({}, seed=42).seed, 42)

    def test_right_turn_needs_no_change(self):
        r = self.plan(["right"])
        self.assertEqual(r.decisions[0][1], "right")
        self.assertEqual(r.changes, [])

    def test_markings_forbid_change(self):
        r = self.plan(["left"], change="NONE")
        self.assertEqual(r.changes, [])
        self.assertEqual(r.decisions[0][1], "straight")              # left kept for a later junction

    def test_lane_changes_off(self):
        r = self.plan(["left"], lane_changes=False)
        self.assertEqual(r.changes, [])

    def test_executor_waits_then_changes(self):
        r = self.plan(["left"])
        c = r.changes[0]
        ex = LaneChangeExecutor(r, _Safety())
        s0 = r.s[c.i0] + 2.0
        status, cap = ex.update(s0, clear=False)
        self.assertEqual(status, "wait")
        self.assertGreater(cap, 3.0)                                 # far from the latest point: no real limit
        status, cap = ex.update(r.s[c.i_latest] - 0.2, clear=False)
        self.assertEqual(status, "wait")
        self.assertLess(cap, 0.5)                                    # waits at the latest start point
        status, cap = ex.update(s0 + 3.0, clear=True)
        self.assertEqual((status, cap), ("active", None))
        i = c.i_start
        self.assertAlmostEqual(r.offset[i], 3.5, places=2)           # starts in the source lane ...
        j = int(np.searchsorted(r.s, r.s[i] + 20.0))
        self.assertLess(abs(r.offset[j]), 0.05)                      # ... in the target lane 20 m later
        self.assertTrue(r.lane_change_active(r.s[i] + 10.0))
        status, _ = ex.update(r.s[i] + 26.0, clear=False)
        self.assertEqual(c.state, "done")
        self.assertEqual(ex.started, 1)


if __name__ == "__main__":
    unittest.main()
