"""Vision lane detection (SCRUM-28) and lane offset / heading error (SCRUM-29).

Pipeline per camera frame:
  1. warp the image to a bird's-eye view (BEV) of the road using the exact
     CARLA camera geometry (region of interest = the BEV window),
  2. threshold lane paint: bright white (HLS lightness), yellow (hue/saturation)
     and strong horizontal gradients (Sobel x),
  3. find the left and right lane lines with sliding windows (or by searching
     around last frame's lines),
  4. convert line pixels to metres in the vehicle frame and fit
     y = c0 + c1 x + c2 x^2 for each line,
  5. lane centre = average of both lines (or one line +/- half the lane width),
  6. output a LaneEstimate: offset, heading error, curvature, confidence.

Step 3 needs a long piece of each line. In a tight bend with dashed lines only one
dash per side is in view, so when the two lines are not both found, one lane shape
is fitted to the dashes of both lines together, starting from last frame (_joint_fit).
"""
from __future__ import annotations

import warnings
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

from lanebot.interfaces import LaneEstimate
from lanebot.perception.camera_geometry import BEVSpec, CameraModel, bev_homography


class VisionLaneDetector:
    def __init__(self, cfg: dict, camera_cfg: dict):
        self.cfg = cfg
        self.cam = CameraModel(
            width=int(camera_cfg["image_w"]), height=int(camera_cfg["image_h"]),
            fov_deg=float(camera_cfg["fov_deg"]), height_m=float(camera_cfg["z"]),
            pitch_deg=float(camera_cfg["pitch_deg"]))
        self.cam_x = float(camera_cfg.get("x", 0.0))        # camera position in the vehicle frame
        self.cam_y = float(camera_cfg.get("y", 0.0))
        b = cfg["bev"]
        self.bev = BEVSpec(b["x_near_m"], b["x_far_m"], b["half_width_m"],
                           b["px_per_m_lateral"], b["px_per_m_forward"])
        self.M, self.M_inv = bev_homography(self.cam, self.bev)
        self.bev_w, self.bev_h = self.bev.size
        self.lane_width = float(cfg["default_lane_width_m"])
        self.prev_lines: dict = {"left": None, "right": None}    # coeffs in camera-ground frame
        self.prev_coeffs: Optional[np.ndarray] = None            # smoothed lane-centre coeffs (vehicle frame)
        self.missed = 0
        self.held_m = 0.0                                        # driven since the lane was last seen
        self.motion_known = False
        self.width_hist = deque(maxlen=30)

    # ------------------------------------------------------------------ public
    def process(self, image_bgr: np.ndarray, want_debug: bool = False,
                max_x_m: Optional[float] = None,
                motion: Optional[Tuple[float, float]] = None) -> LaneEstimate:
        """max_x_m: no shadow-paint search beyond this distance (vehicle frame), e.g. where an obstacle
        starts - its body and shadow have the local contrast of paint. The normal paint thresholds still
        see the whole road, so the lane (and the obstacle corridor built on it) is never lost to the cut.
        motion: (metres driven, yaw change in rad, + = right) since the last frame. With it, last frame's
        lane is moved along with the car, and may be held through a gap in the markings (junctions)."""
        if motion is not None:
            self._move_lane(*motion)
        self.motion_known = motion is not None
        bev_img = cv2.warpPerspective(image_bgr, self.M, (self.bev_w, self.bev_h),
                                      flags=cv2.INTER_LINEAR)
        first_row = 0
        if max_x_m is not None and np.isfinite(max_x_m):
            _, row = self.bev.ground_to_bev(max_x_m - self.cam_x, 0.0)
            first_row = int(np.clip(np.ceil(row), 0, self.bev_h))
        mask = self.threshold(bev_img, shadow_first_row=first_row)
        lines = self.find_lines(mask)
        est = self._estimate_from_lines(lines, mask)
        if want_debug:
            est.debug.update({"bev": bev_img, "mask": mask, "lines": lines,
                              "M_inv": self.M_inv, "detector": self})
        return est

    def reset(self):
        self.prev_lines = {"left": None, "right": None}
        self.prev_coeffs = None
        self.missed = 0
        self.held_m = 0.0

    def _move_lane(self, ds: float, dyaw: float):
        """Move last frame's lane into the vehicle frame of this frame."""
        self.held_m += abs(ds)
        if self.prev_coeffs is None:
            return
        v0, v1, v2 = self.prev_coeffs
        slope = v1 + 2 * v2 * ds
        self.prev_coeffs = np.array([v0 + v1 * ds + v2 * ds * ds, slope - dyaw * (1 + slope * slope), v2])

    # ------------------------------------------------------------ thresholding
    def threshold(self, bev_bgr: np.ndarray, shadow_first_row: int = 0) -> np.ndarray:
        t = self.cfg["threshold"]
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        H, L, S = hls[..., 0], hls[..., 1], hls[..., 2]
        valid = bev_bgr.any(axis=2)                     # ignore black area outside the camera view
        # The adaptive threshold only looks at a corridor around the ego lane: a bright guard rail or
        # kerb at the edge of the BEV (right-hand bends) would otherwise push the percentile above the
        # brightness of the lane paint itself and erase the lane lines from the mask.
        cols = np.arange(L.shape[1])
        centre_col = (self.bev.half_width_m - self.cam_y) * self.bev.px_per_m_lateral
        half_w_px = float(t.get("percentile_half_width_m", self.bev.half_width_m)) * self.bev.px_per_m_lateral
        ref = valid & (np.abs(cols - centre_col) <= half_w_px)[None, :]
        if not ref.any():
            ref = valid
        if ref.any():
            l_thr = max(float(t["l_min"]), float(np.percentile(L[ref], t["l_percentile"])))
        else:
            l_thr = float(t["l_min"])
        white = L >= l_thr
        h_lo, h_hi = t["yellow_h"]
        yellow = (H >= h_lo / 2) & (H <= h_hi / 2) & (S >= t["yellow_s_min"]) & (L > 60)  # OpenCV hue = deg/2
        sobel = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3))
        sobel = (255.0 * sobel / max(sobel.max(), 1e-6)).astype(np.uint8)
        grad = (sobel >= t["sobel_min"]) & (L >= 0.8 * l_thr)
        mask = ((white | yellow | grad) & valid).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # In shadow (underpasses, bridges) the paint is far darker than l_min, but it is still a narrow
        # stripe brighter than the asphalt beside it: a horizontal top-hat finds it by local contrast.
        # Only grey (unsaturated) pixels near the ego lane count - grass between guard-rail posts
        # has the same stripe pattern. Added after the opening: in shadow only the 1-2 px core of
        # the line passes, and the 3x3 opening would erase it.
        # Paint lies on asphalt, so the local background must match the row's asphalt (median of the
        # corridor): the gaps between guard-rail posts are also bright stripes, but on dark posts/grass.
        if t.get("tophat_min", 0) > 0 and shadow_first_row < L.shape[0]:
            k_w = max(3, int(round(float(t["tophat_width_m"]) * self.bev.px_per_m_lateral)) | 1)
            tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)))
            near = (np.abs(cols - centre_col) <= half_w_px)[None, :]
            shadow_paint = (tophat >= t["tophat_min"]) & (L < l_thr) & (S <= t["tophat_s_max"]) & near & valid
            shadow_paint[:shadow_first_row] = False
            bg_tol = float(t.get("tophat_bg_tol", 255))
            if bg_tol < 255 and shadow_paint.any():
                Lr = np.where(ref, L, np.nan).astype(np.float32)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows (outside view)
                    asphalt = np.nanmedian(Lr, axis=1)[:, None]              # per BEV row
                bg = L.astype(np.float32) - tophat
                shadow_paint &= np.abs(bg - asphalt) <= bg_tol
            mask[shadow_paint] = 255

        # Stop bars and other paint across the road: a lane line is never this wide from side to side.
        max_w = float(t.get("max_paint_width_m", 0))
        if max_w > 0:
            k_w = int(round(max_w * self.bev.px_per_m_lateral)) | 1
            across = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1)))
            mask[cv2.dilate(across, np.ones((5, 5), np.uint8)) > 0] = 0
        return mask

    # ----------------------------------------------------------- line finding
    def find_lines(self, mask: np.ndarray) -> dict:
        """Return {"left": (coeffs, n_points) or None, "right": ...} in camera-ground metres."""
        ys, xs = np.nonzero(mask)
        result = {"left": None, "right": None, "pixels": {}}
        if len(xs) == 0:
            return result
        centre_col = self.bev.half_width_m * self.bev.px_per_m_lateral - self.cam_y * self.bev.px_per_m_lateral
        margin = self.cfg["window_margin_m"] * self.bev.px_per_m_lateral

        for side in ("left", "right"):
            prev = self.prev_lines[side]
            if prev is not None:
                idx = self._search_around(xs, ys, prev, margin)
            else:
                idx = self._sliding_window(mask, xs, ys, side, centre_col, margin)
            if idx is None or len(idx) < self.cfg["min_points_line"]:
                continue
            X, Y = self.bev.bev_to_ground(xs[idx], ys[idx])
            if X.max() - X.min() < self.cfg["min_span_m"]:
                continue
            coeffs = np.polyfit(X, Y, 2)[::-1]            # (c0, c1, c2): y = c0 + c1 X + c2 X^2
            # reject physically implausible fits (too curved / too far from the car)
            if abs(coeffs[2]) > 0.02 or abs(coeffs[0]) > 0.9 * self.cfg["default_lane_width_m"] * 1.5:
                continue
            if side == "left" and coeffs[0] > self.cam_y or side == "right" and coeffs[0] < self.cam_y:
                continue
            result[side] = (coeffs, len(idx))
            result["pixels"][side] = (xs[idx], ys[idx])
        return result

    def _sliding_window(self, mask, xs, ys, side, centre_col, margin):
        h = mask.shape[0]
        lane_px = self.lane_width * self.bev.px_per_m_lateral
        hist = mask[h // 2:, :].sum(axis=0).astype(float)
        if side == "left":
            lo, hi = int(max(0, centre_col - 1.1 * lane_px)), int(centre_col)
        else:
            lo, hi = int(centre_col), int(min(mask.shape[1], centre_col + 1.1 * lane_px))
        if hi <= lo or hist[lo:hi].max() <= 0:
            return None
        # prefer the peak nearest the expected line position (half a lane from the car)
        expected = centre_col + (-0.5 if side == "left" else 0.5) * lane_px
        cols = np.arange(lo, hi)
        score = hist[lo:hi] / hist[lo:hi].max() - 0.3 * np.abs(cols - expected) / lane_px
        x_cur = int(cols[np.argmax(score)])

        n_win = int(self.cfg["windows"])
        win_h = h // n_win
        keep = []
        for w in range(n_win):
            y_hi = h - w * win_h
            y_lo = y_hi - win_h
            in_win = np.nonzero((ys >= y_lo) & (ys < y_hi) & (xs >= x_cur - margin) & (xs < x_cur + margin))[0]
            keep.append(in_win)
            if len(in_win) >= self.cfg["min_pixels_window"]:
                x_cur = int(np.mean(xs[in_win]))
        return np.concatenate(keep) if keep else None

    def _search_around(self, xs, ys, coeffs, margin):
        X, _ = self.bev.bev_to_ground(xs, ys)
        Y_pred = coeffs[0] + coeffs[1] * X + coeffs[2] * X * X
        col_pred, _ = self.bev.ground_to_bev(X, Y_pred)
        return np.nonzero(np.abs(xs - col_pred) < margin)[0]

    # -------------------------------------------------------------- estimate
    def _estimate_from_lines(self, lines: dict, mask: Optional[np.ndarray] = None) -> LaneEstimate:
        left = lines["left"][0] if lines["left"] else None
        right = lines["right"][0] if lines["right"] else None
        lo, hi = self.cfg["width_range_m"]
        x_ref = self.bev.x_near_m

        if left is not None and right is not None:
            width = np.polyval(right[::-1], x_ref) - np.polyval(left[::-1], x_ref)
            parallel = abs(left[1] - right[1]) < 0.15
            if lo <= width <= hi and parallel:
                self.width_hist.append(width)
                self.lane_width = float(np.median(self.width_hist))
                centre = (left + right) / 2.0
                conf = 1.0
            else:   # keep the line that agrees with last frame best
                left, right = self._pick_consistent(left, right)
                centre, conf = self._single_line_centre(left, right)
        elif left is not None or right is not None:
            centre, conf = self._single_line_centre(left, right)
        else:
            centre, conf = None, 0.0

        if conf < 1.0 and mask is not None:
            joint = self._joint_fit(mask)
            if joint is not None:
                centre, conf = joint, float(self.cfg["joint_fit"]["confidence"])
                half = np.array([self.lane_width / 2.0, 0, 0])
                left, right = centre - half, centre + half      # track both lines from here

        self.prev_lines = {"left": left, "right": right}

        if centre is None:
            self.missed += 1
            hold = self.cfg["hold_frames"]
            if self.motion_known and self.held_m <= self.cfg.get("hold_distance_m", 0.0):
                hold = max(hold, int(self.cfg.get("hold_max_frames", hold)))
            if self.prev_coeffs is not None and self.missed <= hold:
                decay = 1.0 - self.missed / (hold + 1)
                return LaneEstimate.from_coeffs(self.prev_coeffs, self.lane_width, 0.4 * decay, "vision")
            self.prev_coeffs = None
            return LaneEstimate.invalid("vision")

        self.missed = 0
        self.held_m = 0.0
        # camera-ground frame -> vehicle frame: x_v = X + cam_x, y_v = Y + cam_y
        c0, c1, c2 = centre
        cx, cy = self.cam_x, self.cam_y
        veh = np.array([c0 - c1 * cx + c2 * cx * cx + cy, c1 - 2 * c2 * cx, c2])
        a = float(self.cfg["smoothing_alpha"])
        if self.prev_coeffs is not None:
            veh = a * veh + (1 - a) * self.prev_coeffs
        self.prev_coeffs = veh
        return LaneEstimate.from_coeffs(veh, self.lane_width, conf, "vision")

    def _joint_fit(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """Fit one lane centre (camera-ground frame) to the paint of both lane lines at once.

        The lines are parallel curves, so a pixel of line k (-0.5, +0.5) lies k * lane_width from the centre,
        measured across the lane. Pixels are matched to the lines predicted from the last frame, and
        last frame's shape is a weak prior for whatever the few visible dashes do not determine.
        Returns None without a last frame or without enough paint."""
        j = self.cfg.get("joint_fit") or {}
        if not j.get("enabled", False) or self.prev_coeffs is None:
            return None
        # only pieces long enough to be a dash: cracks, patches and stop-bar remains would bend the fit
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_HEIGHT] >= float(j["min_dash_m"]) * self.bev.px_per_m_forward
        keep[0] = False                                          # background
        ys, xs = np.nonzero(keep[labels])
        if len(xs) < j["min_points"]:
            return None
        X, Y = self.bev.bev_to_ground(xs, ys)
        # vehicle frame -> camera-ground frame
        v0, v1, v2 = self.prev_coeffs
        cx = self.cam_x
        prior = np.array([v0 + v1 * cx + v2 * cx * cx - self.cam_y, v1 + 2 * v2 * cx, v2])
        # prior as pseudo-measurements: its sigma on offset [m], slope and c2
        prior_w = 1.0 / np.square(np.array(j["prior_sigma"], dtype=float))
        c = prior.copy()
        gate = float(j["gate_m"])
        use = np.zeros(len(X), bool)
        for it in range(int(j["iterations"])):
            slope = c[1] + 2 * c[2] * X
            stretch = np.sqrt(1.0 + slope * slope)              # across the lane -> along Y
            d = (Y - (c[0] + c[1] * X + c[2] * X * X)) / stretch
            k = np.where(d < 0, -0.5, 0.5)
            res = d - k * self.lane_width
            g = gate if it == 0 else 0.6 * gate
            use = np.abs(res) < g
            if use.sum() < j["min_points"]:
                return None
            w = np.square(1.0 - np.square(res[use] / g))        # Tukey weights
            # neighbouring pixels of one dash are not independent measurements
            w = w / (float(j["paint_sigma_m"]) ** 2 * float(j["pixels_per_sample"]))
            A = np.stack([np.ones(use.sum()), X[use], X[use] ** 2], axis=1)
            b = Y[use] - k[use] * self.lane_width * stretch[use]
            c = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag(prior_w), A.T @ (w * b) + prior_w * prior)
        if not (np.isfinite(c).all() and abs(c[2]) <= 0.02):
            return None
        return c

    def _single_line_centre(self, left, right) -> Tuple[Optional[np.ndarray], float]:
        half = self.lane_width / 2.0
        if left is not None:
            return left + np.array([half, 0, 0]), 0.6
        if right is not None:
            return right - np.array([half, 0, 0]), 0.6
        return None, 0.0

    def _pick_consistent(self, left, right):
        if self.prev_coeffs is None:
            return (left, None) if abs(left[0]) < abs(right[0]) else (None, right)
        exp_l = self.prev_coeffs[0] - self.lane_width / 2 - self.cam_y
        exp_r = self.prev_coeffs[0] + self.lane_width / 2 - self.cam_y
        return (left, None) if abs(left[0] - exp_l) < abs(right[0] - exp_r) else (None, right)

    # ---------------------------------------------------- helpers for overlay
    def vehicle_points_to_image(self, x_v: np.ndarray, y_v: np.ndarray) -> np.ndarray:
        """Project vehicle-frame ground points into camera pixels (for drawing)."""
        col, row = self.bev.ground_to_bev(np.asarray(x_v) - self.cam_x, np.asarray(y_v) - self.cam_y)
        pts = np.float32(np.stack([col, row], axis=1)).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.M_inv).reshape(-1, 2)
