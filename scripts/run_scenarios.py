"""SCRUM-42: run all test scenarios, check pass criteria, record results.

    python scripts/run_scenarios.py                       # all scenarios
    python scripts/run_scenarios.py --only S03 S07        # name prefixes
    python scripts/run_scenarios.py --repeat 3            # repeat each (flakiness check)

Results: runs/scenarios-<time>/results.csv and results.md (paste the table
into the report / Jira), plus a full log folder per run.
"""
from _common import ROOT, base_parser, config_from_args

import csv
import logging
import time
from pathlib import Path

import yaml

from lanebot.app import LaneBotApp
from lanebot.config import deep_merge

log = logging.getLogger("scenarios")


def evaluate(summary: dict, criteria: dict):
    """Return (passed, list of failure reasons)."""
    fails = []
    c = criteria or {}
    if c.get("no_collision") and summary["collisions"] > 0:
        fails.append(f"{summary['collisions']} collision(s)")
    if "max_lane_error_m" in c and summary["max_lane_error_m"] is not None \
            and summary["max_lane_error_m"] > c["max_lane_error_m"]:
        fails.append(f"lane error {summary['max_lane_error_m']} m > {c['max_lane_error_m']} m")
    if "max_lane_invasions" in c and summary["lane_invasions"] > c["max_lane_invasions"]:
        fails.append(f"{summary['lane_invasions']} lane invasion(s)")
    if "final_state" in c and summary["final_state"] != c["final_state"]:
        fails.append(f"final state {summary['final_state']}, expected {c['final_state']}")
    if "stop_gap_range_m" in c:
        lo, hi = c["stop_gap_range_m"]
        g = summary["stop_gap_m"]
        if g is None:
            fails.append("never stopped")
        elif not lo <= g <= hi:
            fails.append(f"stopped {g} m from the obstacle, expected {lo}-{hi} m")
    states_seen = {t[2] for t in summary["transitions"]}
    if c.get("must_not_stop") and "STOPPED" in states_seen:
        fails.append("stopped for an obstacle that is not in the lane")
    if "must_visit_state" in c and c["must_visit_state"] not in states_seen:
        fails.append(f"never entered {c['must_visit_state']}")
    if c.get("lap_completed") and not summary["lap_completed"]:
        fails.append("lap not completed")
    if "min_distance_m" in c and summary["distance_m"] < c["min_distance_m"]:
        fails.append(f"drove {summary['distance_m']} m < {c['min_distance_m']} m")
    return not fails, fails


def main():
    p = base_parser(__doc__)
    p.add_argument("--scenarios", default=str(ROOT / "config" / "scenarios.yaml"))
    p.add_argument("--only", nargs="*", help="run only scenarios whose name starts with these")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--display", action="store_true", help="show the debug window")
    args = p.parse_args()
    if not args.display:
        args.set.append("display.enabled=false")
    base = config_from_args(args)
    scenarios = yaml.safe_load(open(args.scenarios))["scenarios"]
    if args.only:
        scenarios = [s for s in scenarios if any(s["name"].startswith(o) for o in args.only)]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(base["logging"]["dir"]) / f"scenarios-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for sc in scenarios:
        for rep in range(args.repeat):
            cfg = deep_merge(base, sc.get("overrides", {}))
            cfg["logging"]["dir"] = str(out_dir)
            name = sc["name"] + (f"_r{rep + 1}" if args.repeat > 1 else "")
            log.info("=== %s: %s", name, sc.get("description", ""))
            try:
                with LaneBotApp(cfg, run_name=name) as app:
                    summary = app.run(max_time_s=sc.get("max_time_s"), stop_after_lap=sc.get("stop_after_lap", False))
                passed, fails = evaluate(summary, sc.get("criteria"))
            except Exception as e:                       # a crash is a failed test, keep going
                log.exception("scenario crashed")
                summary, passed, fails = {}, False, [f"crashed: {e}"]
            log.info("%s: %s %s", name, "PASS" if passed else "FAIL", "; ".join(fails))
            results.append({
                "scenario": name, "result": "PASS" if passed else "FAIL", "reasons": "; ".join(fails),
                "distance_m": summary.get("distance_m"), "final_state": summary.get("final_state"),
                "stop_gap_m": summary.get("stop_gap_m"), "first_detection_gap_m": summary.get("first_detection_gap_m"),
                "max_lane_error_m": summary.get("max_lane_error_m"), "rms_lane_error_m": summary.get("rms_lane_error_m"),
                "collisions": summary.get("collisions"), "lane_invasions": summary.get("lane_invasions"),
            })

    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    cols = ["scenario", "result", "stop_gap_m", "max_lane_error_m", "collisions", "reasons"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in results]
    n_pass = sum(r["result"] == "PASS" for r in results)
    md.append(f"\n**{n_pass}/{len(results)} passed** ({stamp})")
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nresults in", out_dir)


if __name__ == "__main__":
    main()
