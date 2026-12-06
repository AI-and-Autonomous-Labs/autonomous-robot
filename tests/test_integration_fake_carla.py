"""Full main loop against a fake CARLA world (SCRUM-17/39): every module wired
together exactly as in scripts/run.py, including the CARLA-facing sim/ code."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fake_carla  # noqa: E402
from lanebot.config import load_config  # noqa: E402


def run(overrides=None, time_s=40.0, spawn_y=0.0, spawn_yaw=0.0, obstacles=None, lights=None):
    fake_carla.install(spawn_y=spawn_y, spawn_yaw=spawn_yaw, lights=lights)
    from lanebot.app import LaneBotApp
    tmp = tempfile.mkdtemp()
    cfg = load_config(overrides=dict({"display": {"enabled": False}, "logging": {"dir": tmp}}, **(overrides or {})))
    if obstacles is not None:
        cfg["obstacles"] = obstacles
    with LaneBotApp(cfg, run_name="test") as app:
        summary = app.run(max_time_s=time_s)
        world = app.sim.world
    summary["leftover_actors"] = len(world.actors)
    with open(Path(tmp) / "test" / "log.csv") as f:
        summary["log_rows"] = sum(1 for _ in f) - 1
    return summary


class TestFullLoop(unittest.TestCase):
    def test_lane_keeping_from_offset(self):
        s = run(time_s=30, spawn_y=0.8, spawn_yaw=3.0, obstacles=[])
        self.assertEqual(s["collisions"], 0)
        self.assertEqual(s["final_state"], "FOLLOW_LANE")
        self.assertGreater(s["distance_m"], 180)
        self.assertLess(s["max_lane_error_m"], 1.0)          # starts 0.8 m off
        self.assertEqual(s["leftover_actors"], 0)
        self.assertEqual(s["log_rows"], s["ticks"])

    def test_stops_before_parked_car(self):
        s = run(time_s=40, obstacles=[{"blueprint": "vehicle.audi.a2", "distance_m": 70, "lane": "ego"}])
        self.assertEqual(s["collisions"], 0)
        self.assertEqual(s["final_state"], "STOPPED")
        self.assertIsNotNone(s["stop_gap_m"])
        self.assertTrue(1.0 <= s["stop_gap_m"] <= 6.0, s["stop_gap_m"])

    def test_ignores_car_in_left_lane(self):
        s = run(time_s=30, obstacles=[{"blueprint": "vehicle.audi.a2", "distance_m": 60, "lane": "left"}])
        self.assertEqual(s["collisions"], 0)
        self.assertNotIn("STOPPED", {t[2] for t in s["transitions"]})
        self.assertGreater(s["distance_m"], 150)

    def test_map_lane_source(self):
        s = run({"lane_detection": {"source": "map"}}, time_s=20, spawn_y=-0.6, obstacles=[])
        self.assertEqual(s["collisions"], 0)
        self.assertLess(s["max_lane_error_m"], 0.7)

    def test_avoidance(self):
        s = run({"avoidance": {"enabled": True}}, time_s=70,
                obstacles=[{"blueprint": "vehicle.audi.a2", "distance_m": 60, "lane": "ego"}])
        states = [t[2] for t in s["transitions"]]
        self.assertEqual(s["collisions"], 0)
        self.assertIn("AVOIDING", states)
        self.assertEqual(s["final_state"], "FOLLOW_LANE")
        self.assertGreater(s["distance_m"], 120)



def states(summary):
    return [t[2] for t in summary["transitions"]]


class TestCityBehaviour(unittest.TestCase):
    """Lead car, pedestrian and traffic lights on the fake road (scripted, so repeatable)."""

    def test_follows_slower_lead_car(self):
        lead = {"kind": "lead", "blueprint": "vehicle.mini.cooper", "distance_m": 35,
                "profile": [[0, 5.0], [100, 5.0]]}
        s = run({"scripted_actors": [lead]}, time_s=40, obstacles=[])
        self.assertEqual(s["collisions"], 0)
        self.assertIn("FOLLOW_VEHICLE", states(s))
        self.assertNotIn("STOPPED", states(s))
        self.assertGreater(s["follow_time_s"], 20)
        self.assertGreater(s["min_lead_gap_m"], 4.0)          # never closer than the standstill gap

    def test_stops_behind_lead_and_drives_on(self):
        lead = {"kind": "lead", "blueprint": "vehicle.mini.cooper", "distance_m": 35,
                "profile": [[0, 5.0], [15, 5.0], [17.5, 0.0], [27, 0.0], [30, 5.0], [100, 5.0]]}
        s = run({"scripted_actors": [lead]}, time_s=50, obstacles=[])
        st = states(s)
        self.assertEqual(s["collisions"], 0)
        self.assertIn("STOPPED", st)
        self.assertIn("FOLLOW_VEHICLE", st[st.index("STOPPED"):])   # went on behind it
        self.assertGreater(s["min_lead_gap_m"], 2.0)
        self.assertGreater(s["distance_m"], 200)

    def test_waits_for_crossing_pedestrian(self):
        ped = {"kind": "crossing", "blueprint": "walker.pedestrian.0001", "distance_m": 70,
               "start_offset_m": -6.0, "end_offset_m": 6.0, "speed_mps": 1.4, "trigger_distance_m": 50}
        # it reaches the lane corridor ~3.4 s after it starts: the car is then ~22 m away, beyond its
        # 17 m brake point (the detector only sees what is inside the lane corridor)
        s = run({"scripted_actors": [ped]}, time_s=45, obstacles=[])
        st = states(s)
        self.assertEqual(s["collisions"], 0)
        self.assertIn("BRAKING", st)
        self.assertEqual(s["final_state"], "FOLLOW_LANE")
        self.assertGreater(s["distance_m"], 150)

    def test_red_light_stop_then_go(self):
        s = run(time_s=45, obstacles=[], lights=[(90.0, [(0, "Red"), (25, "Green")])])
        st = states(s)
        self.assertEqual(s["collisions"], 0)
        self.assertIn("STOP_AT_LIGHT", st)
        self.assertEqual(s["red_light_violations"], 0)
        self.assertEqual(s["light_stops"], 1)
        self.assertTrue(0.0 <= s["light_stop_gap_m"] <= 3.0, s["light_stop_gap_m"])
        self.assertEqual(s["final_state"], "FOLLOW_LANE")
        self.assertGreater(s["distance_m"], 150)                    # crossed on green
        self.assertEqual([c[1] for c in s["light_crossings"]], ["Green"])

    def test_green_light_no_stop(self):
        s = run(time_s=25, obstacles=[], lights=[(90.0, [(0, "Green")])])
        self.assertNotIn("STOP_AT_LIGHT", states(s))
        self.assertEqual(s["red_light_violations"], 0)
        self.assertGreater(s["distance_m"], 150)

    def test_late_yellow_drives_through(self):
        # yellow when the bumper is ~9 m before the line at 30 km/h (comfortable stop needs 15 m): go through
        s = run(time_s=25, obstacles=[], lights=[(90.0, [(0, "Green"), (12.8, "Yellow"), (15.8, "Red")])])
        self.assertNotIn("STOP_AT_LIGHT", states(s))
        self.assertEqual(s["red_light_violations"], 0)
        self.assertEqual(s["collisions"], 0)

    def test_light_override_holds_red(self):
        s = run({"traffic_lights": {"override": {"state": "Red", "hold_s": 20, "then": "Green"}}},
                time_s=40, obstacles=[], lights=[(90.0, [(0, "Green")])])
        self.assertIn("STOP_AT_LIGHT", states(s))
        self.assertEqual(s["red_light_violations"], 0)
        self.assertGreater(s["distance_m"], 120)

    def test_light_override_from_seen(self):
        # the light is reached long after hold_s: counting from the start it would already be green again
        s = run({"traffic_lights": {"override": {"state": "Red", "hold_s": 12, "then": "Green", "from": "seen"}}},
                time_s=70, obstacles=[], lights=[(300.0, [(0, "Green")])])
        self.assertIn("STOP_AT_LIGHT", states(s))
        self.assertEqual(s["red_light_violations"], 0)
        self.assertGreater(s["distance_m"], 310)

    def test_route_lane_source(self):
        s = run({"route": {"enabled": True, "length_m": 400}, "lane_detection": {"source": "map"}},
                time_s=80, spawn_y=0.4, obstacles=[])
        self.assertEqual(s["collisions"], 0)
        self.assertTrue(s["route_completed"])
        self.assertLess(s["max_lane_error_m"], 0.6)
        self.assertEqual(s["leftover_actors"], 0)

    def test_route_with_vision(self):
        s = run({"route": {"enabled": True, "length_m": 300}}, time_s=60, obstacles=[])
        self.assertEqual(s["collisions"], 0)
        self.assertTrue(s["route_completed"])
        self.assertLess(s["max_lane_error_m"], 0.6)


if __name__ == "__main__":
    unittest.main()
