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


def run(overrides=None, time_s=40.0, spawn_y=0.0, spawn_yaw=0.0, obstacles=None):
    fake_carla.install(spawn_y=spawn_y, spawn_yaw=spawn_yaw)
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


if __name__ == "__main__":
    unittest.main()
