"""Lane detector and obstacle detector on synthetic data (SCRUM-28/29/33/34)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lanebot.config import load_config  # noqa: E402
from lanebot.interfaces import LaneEstimate  # noqa: E402
from lanebot.perception.lane_detector import VisionLaneDetector  # noqa: E402
from lanebot.perception.obstacle_detector import LidarObstacleDetector  # noqa: E402
from synthetic import RoadRenderer, lane_lines, lidar_cloud  # noqa: E402

CFG = load_config()
CAM = CFG["sensors"]["camera"]


def make_detector():
    return VisionLaneDetector(CFG["lane_detection"], CAM)


def scene(offset, heading_deg, curvature, dashed=False, drop=None, seed=0):
    """Camera image for a vehicle `offset` m right of centre, pointing heading_deg right of the lane."""
    det = make_detector()
    r = RoadRenderer(det.cam, seed)
    # lane centre in the camera-ground frame (camera is cam_x ahead of the vehicle origin)
    h = -math.radians(heading_deg)          # lane direction relative to the car
    cx = det.cam_x
    # vehicle frame: y_c(x) = -offset + tan(h) x + (k/2) x^2  -> shift to camera frame x = X + cx
    a0, a1, a2 = -offset, math.tan(h), curvature / 2
    c0 = a0 + a1 * cx + a2 * cx * cx
    c1 = a1 + 2 * a2 * cx
    fn = lane_lines(c0, c1, a2)
    dash = None
    if dashed:
        dash = lambda k, X: (k != 0) | ((X % 12) < 6)          # left line dashed
    if drop is not None:
        base = fn
        fn = lambda X, Y: [d if k != drop else np.full_like(d, 99.0) for k, d in enumerate(base(X, Y))]
    return det, r.render(fn, dash)


class TestLaneDetector(unittest.TestCase):
    def check(self, offset, heading, curv, tol_off=0.12, tol_head=1.2, **kw):
        det, img = scene(offset, heading, curv, **kw)
        for _ in range(3):                          # a few frames: smoothing converges
            est = det.process(img)
        self.assertTrue(est.valid, "lane not found")
        self.assertAlmostEqual(est.offset_m, offset, delta=tol_off)
        self.assertAlmostEqual(math.degrees(est.heading_err_rad), heading, delta=tol_head)
        return est

    def test_centred_straight(self):
        est = self.check(0.0, 0.0, 0.0)
        self.assertGreater(est.confidence, 0.9)
        self.assertAlmostEqual(est.lane_width_m, 3.5, delta=0.2)

    def test_offset_right(self):
        self.check(0.6, 0.0, 0.0)

    def test_offset_left_and_heading(self):
        self.check(-0.5, 3.0, 0.0)

    def test_heading_left(self):
        self.check(0.2, -4.0, 0.0)

    def test_curve_right(self):
        est = self.check(0.0, 0.0, 1 / 150.0, tol_off=0.15, tol_head=1.5)
        self.assertGreater(est.curvature_1pm, 0.002)

    def test_curve_left(self):
        est = self.check(0.3, 0.0, -1 / 120.0, tol_off=0.15, tol_head=1.5)
        self.assertLess(est.curvature_1pm, -0.002)

    def test_dashed_line(self):
        self.check(0.3, 1.0, 0.0, dashed=True)

    def test_one_line_missing(self):
        est = self.check(0.4, 0.0, 0.0, drop=1, tol_off=0.2)
        self.assertLess(est.confidence, 1.0)

    def test_bright_guard_rail_does_not_hide_lines(self):
        # Town04 right-hand bend: a bright rail at the BEV edge raised the adaptive threshold
        # above the paint and erased both lane lines.
        det, img = scene(0.0, 0.0, 0.0)
        r = RoadRenderer(det.cam)
        rail = r.ground & (r.Y > 4.3) & (r.Y < 6.5) & (r.X < 80)
        img[rail] = 250
        for _ in range(3):
            est = det.process(img)
        self.assertTrue(est.valid, "lane not found next to a bright guard rail")
        self.assertAlmostEqual(est.offset_m, 0.0, delta=0.12)
        self.assertGreater(est.confidence, 0.9)

    def test_lines_in_shadow(self):
        # underpass: everything is far darker than l_min, paint only by local contrast
        det, img = scene(0.3, 0.0, 0.0)
        img = (img.astype(np.float32) * 0.4).astype(np.uint8)
        for _ in range(3):
            est = det.process(img)
        self.assertTrue(est.valid, "lane not found in shadow")
        self.assertAlmostEqual(est.offset_m, 0.3, delta=0.15)

    @staticmethod
    def mask_pixels(det, img, region, **kw):
        """Mask pixels of one processed frame that fall inside `region` (a camera-image boolean array)."""
        mask = det.process(img, want_debug=True, **kw).debug["mask"]
        bev_region = cv2.warpPerspective(region.astype(np.uint8) * 255, det.M, (det.bev_w, det.bev_h)) > 0
        return int(((mask > 0) & bev_region).sum())

    def test_guard_rail_posts_are_not_shadow_paint(self):
        # S11: after the lane change back the car points at the rail; the gaps between the dark posts
        # are grey stripes with the local contrast of shadowed paint and bent the lane fit 13 deg.
        det, img = scene(0.0, 0.0, 0.0)
        r = RoadRenderer(det.cam)
        rail = r.ground & (r.X > 5) & (r.X < 30) & (r.Y > 2.2) & (r.Y < 3.0)
        img[rail] = 40                                                      # dark posts / grass
        img[rail & ((np.abs(r.Y - 2.4) < 0.06) | (np.abs(r.Y - 2.8) < 0.06))] = 75   # grey gaps
        self.assertEqual(self.mask_pixels(det, img, rail), 0)
        loose = load_config(None, ["lane_detection.threshold.tophat_bg_tol=255"])
        ungated = VisionLaneDetector(loose["lane_detection"], CAM)
        self.assertGreater(self.mask_pixels(ungated, img, rail), 50)      # the gate is what removes them

    def test_obstacle_cut_keeps_the_lane(self):
        # S11: a false obstacle 8-12 m ahead blanked the camera beyond it, the lane was lost, the obstacle
        # corridor fell back to straight ahead (into the guard rail) and the car never drove on.
        # The cut may only limit the shadow-paint search; ordinary paint beyond it still counts.
        det, img = scene(0.3, 0.0, 0.0)
        est = None
        for _ in range(CFG["lane_detection"]["hold_frames"] + 2):
            est = det.process(img, max_x_m=8.0 + det.cam_x)
        self.assertTrue(est.valid, "lane lost behind the obstacle cut")
        self.assertAlmostEqual(est.offset_m, 0.3, delta=0.12)

    def test_no_shadow_paint_beyond_obstacle(self):
        # a parked car's body/shadow beyond the obstacle distance looks like dim paint: ignored
        det, img = scene(0.0, 0.0, 0.0)
        img = (img.astype(np.float32) * 0.5).astype(np.uint8)              # shadow: asphalt ~42
        r = RoadRenderer(det.cam)
        fake = r.ground & (r.X > 14.0) & (r.X < 30.0) & (np.abs(r.Y - 0.8) < 0.08)
        img[fake] = 80                                                      # only the top-hat sees it
        self.assertGreater(self.mask_pixels(make_detector(), img, fake), 50)
        self.assertEqual(self.mask_pixels(make_detector(), img, fake, max_x_m=14.0 + det.cam_x), 0)

    # ---- S02 (Town04 south-east interchange): tight bend, both lines dashed
    @staticmethod
    def drive_dashed_bend(det, radius, n=90, ds=0.42):
        """Drive along the lane centre into a right bend with sparse dashes; returns the estimates."""
        r = RoadRenderer(det.cam)
        cx = det.cam_x
        out = []
        for i in range(n):
            s = i * ds
            k = min(max(s - 8.0, 0.0) / 20.0, 1.0) / radius           # curvature grows over 20 m
            c0, c1, c2 = k / 2 * cx * cx, k * cx, k / 2               # centred, heading along the lane

            def fn(X, Y):
                # distance across the lane, so the lines are truly parallel
                stretch = np.sqrt(1 + (c1 + 2 * c2 * X) ** 2)
                yc = c0 + c1 * X + c2 * X * X
                far = X > (40.0 if i < 15 else 17.0)                  # distant dashes are too faint on Town04
                return [np.where(far, 99.0, (Y - yc) / stretch + o) for o in (1.75, -1.75)]
            dash = (lambda off: lambda line, X: ((X + s + off * line) % 12) < 3)(5.0)
            if i < 15:
                dash = None                                           # solid lines first: clean acquisition
            est = det.process(r.render(fn, dash), motion=(ds, k * ds) if i else None)
            out.append((est, k))
        return out

    def test_dashed_tight_bend(self):
        for est, k in self.drive_dashed_bend(make_detector(), 36.0)[20:]:
            self.assertTrue(est.valid, "lane lost in the dashed bend")
            self.assertAlmostEqual(est.offset_m, 0.0, delta=0.35)
            self.assertAlmostEqual(est.centre_y(10.0), k / 2 * 100, delta=0.5)

    def test_dashed_tight_bend_needs_joint_fit(self):
        cfg = load_config(None, ["lane_detection.joint_fit.enabled=false", "lane_detection.hold_distance_m=0"])
        old = VisionLaneDetector(cfg["lane_detection"], CAM)
        bad = sum(not e.valid or abs(e.centre_y(10.0) - k / 2 * 100) > 0.5
                  for e, k in self.drive_dashed_bend(old, 36.0)[20:])
        self.assertGreater(bad, 10)                                   # the joint fit is what fixes it

    def test_stop_bar_is_not_a_lane_line(self):
        det, img = scene(0.0, 0.0, 0.0)
        r = RoadRenderer(det.cam)
        bar = r.ground & (r.X > 11.0) & (r.X < 11.5) & (np.abs(r.Y) < 5.0)
        img[bar] = 225
        mask = det.process(img, want_debug=True).debug["mask"]
        lane = r.ground & (r.X > 11.0) & (r.X < 11.5) & (np.abs(r.Y) < 1.3)      # between the two lines
        bev_lane = cv2.warpPerspective(lane.astype(np.uint8) * 255, det.M, (det.bev_w, det.bev_h)) > 0
        self.assertEqual(int(((mask > 0) & bev_lane).sum()), 0)

    def test_unmarked_gap_is_bridged_with_odometry_only(self):
        blank = lambda X, Y: [np.full_like(X, 99.0)]
        for motion, held_frames in (((0.42, 0.0), 40), (None, CFG["lane_detection"]["hold_frames"])):
            det, img = scene(0.2, 0.0, 0.0)
            for _ in range(4):
                det.process(img, motion=(0.42, 0.0) if motion else None)
            gap = RoadRenderer(det.cam).render(blank)
            valid = [det.process(gap, motion=motion) for _ in range(80)]
            n = sum(e.valid for e in valid)
            self.assertAlmostEqual(n, held_frames, delta=10 if motion else 0)
            self.assertFalse(valid[-1].valid)                         # the hold is limited
            self.assertAlmostEqual(valid[n - 1].offset_m, 0.2, delta=0.12)

    def test_held_lane_turns_with_the_car(self):
        det, img = scene(0.0, 0.0, 0.0)
        for _ in range(4):
            det.process(img, motion=(0.0, 0.0))
        gap = RoadRenderer(det.cam).render(lambda X, Y: [np.full_like(X, 99.0)])
        for _ in range(10):
            est = det.process(gap, motion=(0.4, math.radians(0.5)))   # car turns 5 deg right
        self.assertAlmostEqual(math.degrees(est.heading_err_rad), 5.0, delta=1.0)
        self.assertGreater(est.offset_m, 0.1)                         # and drifts right of the lane

    def test_no_lines_is_invalid_after_hold(self):
        det = make_detector()
        r = RoadRenderer(det.cam)
        img = r.render(lambda X, Y: [])
        est = None
        for _ in range(CFG["lane_detection"]["hold_frames"] + 2):
            est = det.process(img)
        self.assertFalse(est.valid)


class TestObstacleDetector(unittest.TestCase):
    def setUp(self):
        self.lane = LaneEstimate.from_coeffs((0, 0, 0), 3.5, 1.0, "test")

    def run_frames(self, det, cloud, lane=None, n=4, **kw):
        info = None
        for _ in range(n):
            info = det.detect(cloud, lane or self.lane, **kw)
        return info

    def test_obstacle_in_lane(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        info = self.run_frames(det, lidar_cloud(obstacle_x=30.0))
        self.assertTrue(info.detected)
        self.assertAlmostEqual(info.distance_m, 30.0 - 2.4, delta=0.3)

    def test_empty_road_and_slope(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        info = self.run_frames(det, lidar_cloud(ground_slope=0.05), n=6)
        self.assertFalse(info.detected)

    def test_obstacle_on_slope(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        info = self.run_frames(det, lidar_cloud(obstacle_x=25, ground_slope=0.04))
        self.assertTrue(info.detected)
        self.assertAlmostEqual(info.distance_m, 22.6, delta=0.4)

    def test_ignores_other_lanes_and_noise(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        cloud = lidar_cloud(side_objects=[(20, -3.5), (15, 3.6), (35, -7)], noise_points=4)
        info = self.run_frames(det, cloud, n=6)
        self.assertFalse(info.detected)

    def test_follows_curved_corridor(self):
        # lane bends right (y = 0.004 x^2): a car at x=30, y=3.6 is IN the lane, one at y=0 is not
        curved = LaneEstimate.from_coeffs((0, 0, 0.004), 3.5, 1.0, "test")
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        self.assertTrue(self.run_frames(det, lidar_cloud(obstacle_x=30, obstacle_y=3.6), lane=curved).detected)
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        self.assertFalse(self.run_frames(det, lidar_cloud(obstacle_x=30, obstacle_y=-0.6), lane=curved, n=6).detected)

    def test_left_lane_check_with_shift(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        info = self.run_frames(det, lidar_cloud(obstacle_x=20, obstacle_y=-3.5), lateral_shift_m=-3.5)
        self.assertTrue(info.detected)

    def test_debounce(self):
        det = LidarObstacleDetector(CFG["obstacle_detection"], bumper_x_m=2.4)
        with_obs, without = lidar_cloud(obstacle_x=20), lidar_cloud()
        self.assertFalse(det.detect(with_obs, self.lane).detected)       # 1 hit: not yet
        self.assertTrue(det.detect(with_obs, self.lane).detected)        # 2 hits: on
        self.assertTrue(det.detect(without, self.lane).detected)         # brief dropout ignored
        for _ in range(CFG["obstacle_detection"]["debounce_off"]):
            info = det.detect(without, self.lane)
        self.assertFalse(info.detected)


if __name__ == "__main__":
    unittest.main()
