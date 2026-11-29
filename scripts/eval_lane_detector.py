"""Evaluate the vision lane detector offline on recorded frames (SCRUM-28/29).

No CARLA needed. Compares the detector's offset / heading with the
ground-truth labels from scripts/record_samples.py and writes overlay images.

    python scripts/eval_lane_detector.py runs/town04_clear
    python scripts/eval_lane_detector.py runs/town04_clear --set lane_detection.threshold.l_min=150
"""
from _common import base_parser, config_from_args

import csv
import math
from pathlib import Path

import cv2
import numpy as np

from lanebot.interfaces import LaneEstimate
from lanebot.perception.lane_detector import VisionLaneDetector
from lanebot.utils.debug_view import draw_overlay


def main():
    p = base_parser(__doc__)
    p.add_argument("folder")
    p.add_argument("--save-overlays", type=int, default=30, help="how many overlay images to write")
    args = p.parse_args()
    cfg = config_from_args(args)
    folder = Path(args.folder)
    det = VisionLaneDetector(cfg["lane_detection"], cfg["sensors"]["camera"])
    ov_dir = folder / "overlays"
    ov_dir.mkdir(exist_ok=True)

    rows = list(csv.DictReader(open(folder / "labels.csv")))
    off_err, head_err, valid = [], [], 0
    for i, r in enumerate(rows):
        img = cv2.imread(str(folder / "images" / f"{r['file']}.png"))
        if img is None:
            continue
        est = det.process(img, want_debug=True)
        if est.valid:
            valid += 1
            off_err.append(est.offset_m - float(r["gt_offset_m"]))
            head_err.append(math.degrees(est.heading_err_rad) - float(r["gt_heading_deg"]))
        if i < args.save_overlays:
            gt = LaneEstimate.from_coeffs((float(r["c0"]), float(r["c1"]), float(r["c2"])),
                                          float(r["lane_width_m"]), 1.0, "map")
            cv2.imwrite(str(ov_dir / f"{r['file']}.jpg"), draw_overlay(img, est, det, gt=gt))

    n = len(rows)
    print(f"frames {n}, lane found in {valid} ({100 * valid / max(n, 1):.0f} %)")
    if off_err:
        oe, he = np.abs(off_err), np.abs(head_err)
        print(f"offset error  mean {oe.mean():.3f} m   95% {np.percentile(oe, 95):.3f} m   max {oe.max():.3f} m")
        print(f"heading error mean {he.mean():.2f} deg 95% {np.percentile(he, 95):.2f} deg")
    print(f"overlays in {ov_dir}")


if __name__ == "__main__":
    main()
