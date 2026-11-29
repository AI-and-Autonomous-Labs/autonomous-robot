"""Run the full system: lane following + obstacle stop (SCRUM-17/39).

Examples
    python scripts/run.py                                  # defaults: Town04, vision lanes, parked car at 70 m
    python scripts/run.py --lane-source map                # ground-truth lanes (debug the controller alone)
    python scripts/run.py --no-obstacles --lap --time 600  # lane-keeping lap (SCRUM-32)
    python scripts/run.py --avoid                          # stretch: pass the obstacle on the left
"""
from _common import base_parser, config_from_args

import yaml

from lanebot.app import LaneBotApp


def main():
    p = base_parser(__doc__)
    p.add_argument("--lane-source", choices=["vision", "map"])
    p.add_argument("--time", type=float, help="max run time [s]")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-obstacles", action="store_true")
    p.add_argument("--avoid", action="store_true", help="enable the avoidance manoeuvre")
    p.add_argument("--lap", action="store_true", help="stop after one lap")
    p.add_argument("--name", help="run folder name under runs/")
    args = p.parse_args()
    if args.lane_source:
        args.set.append(f"lane_detection.source={args.lane_source}")
    if args.no_display:
        args.set.append("display.enabled=false")
    if args.avoid:
        args.set.append("avoidance.enabled=true")
    cfg = config_from_args(args)
    if args.no_obstacles:
        cfg["obstacles"] = []

    with LaneBotApp(cfg, run_name=args.name) as app:
        summary = app.run(max_time_s=args.time, stop_after_lap=args.lap or None)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
