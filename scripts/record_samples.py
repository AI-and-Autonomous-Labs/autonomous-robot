"""SCRUM-27: record camera frames, LiDAR sweeps and ground-truth lane labels.

The car drives itself with the map-based lane follower (no obstacles), and
every N-th tick saves:
    runs/<name>/images/000123.png       camera image
    runs/<name>/lidar/000123.npy        LiDAR points, vehicle frame (Nx3)
    runs/<name>/labels.csv              true offset, heading, curvature, speed
Use the result to develop the lane detector offline (scripts/eval_lane_detector.py).

    python scripts/record_samples.py --time 120 --every 5 --name town04_clear
    python scripts/record_samples.py --set carla.weather=WetCloudySunset --name town04_wet
"""
from _common import base_parser, config_from_args

import csv
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from lanebot.app import LaneBotApp

log = logging.getLogger("record")


def main():
    p = base_parser(__doc__)
    p.add_argument("--time", type=float, default=120)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--name", default="samples")
    p.add_argument("--with-obstacles", action="store_true", help="keep the config obstacles (for LiDAR data)")
    args = p.parse_args()
    args.set += ["lane_detection.source=map", "display.enabled=false"]
    cfg = config_from_args(args)
    if not args.with_obstacles:
        cfg["obstacles"] = []
    out = Path(cfg["logging"]["dir"]) / args.name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "lidar").mkdir(parents=True, exist_ok=True)

    with LaneBotApp(cfg, run_name=args.name) as app, open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "frame", "t", "speed_mps", "gt_offset_m", "gt_heading_deg", "gt_curvature",
                    "lane_width_m", "c0", "c1", "c2", "gt_gap_m"])
        saved = 0
        for i in range(int(args.time / app.dt)):
            app.step()
            if i % args.every:
                continue
            fr, gt = app.last["frame"], app.last["gt"]
            name = f"{fr.frame:06d}"
            if fr.image_bgr is not None:
                cv2.imwrite(str(out / "images" / f"{name}.png"), fr.image_bgr)
            if fr.lidar_xyz is not None:
                np.save(out / "lidar" / f"{name}.npy", fr.lidar_xyz.astype(np.float32))
            w.writerow([name, fr.frame, round(fr.vehicle.timestamp, 3), round(fr.vehicle.speed_mps, 3),
                        round(gt.offset_m, 4), round(math.degrees(gt.heading_err_rad), 3),
                        round(gt.curvature_1pm, 6), round(gt.lane_width_m, 3), *[round(c, 6) for c in gt.coeffs],
                        app.last["gap"]])
            saved += 1
        log.info("saved %d samples to %s", saved, out)


if __name__ == "__main__":
    main()
