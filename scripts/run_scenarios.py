"""SCRUM-42: run all test scenarios, check pass criteria, record results.

    python scripts/run_scenarios.py                       # all scenarios
    python scripts/run_scenarios.py --only S17            # name prefixes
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
    # ---- city driving
    for st in c.get("must_visit_states", []):
        if st not in states_seen:
            fails.append(f"never entered {st}")
    for st in c.get("must_not_visit_states", []):
        if st in states_seen:
            fails.append(f"entered {st}")
    if "max_red_light_violations" in c and summary.get("red_light_violations", 0) > c["max_red_light_violations"]:
        fails.append(f"{summary['red_light_violations']} red-light violation(s)")
    if "min_light_stops" in c and summary.get("light_stops", 0) < c["min_light_stops"]:
        fails.append(f"stopped at {summary.get('light_stops', 0)} red light(s), expected >= {c['min_light_stops']}")
    if "light_stop_gap_range_m" in c:
        lo, hi = c["light_stop_gap_range_m"]
        g = summary.get("light_stop_gap_m")
        if g is None:
            fails.append("never stood at a light")
        elif not lo <= g <= hi:
            fails.append(f"stopped {g} m before the stop line, expected {lo}-{hi} m")
    if "min_follow_time_s" in c and summary.get("follow_time_s", 0) < c["min_follow_time_s"]:
        fails.append(f"followed a vehicle for {summary.get('follow_time_s', 0)} s < {c['min_follow_time_s']} s")
    if "min_lead_gap_m" in c and summary.get("min_lead_gap_m") is not None             and summary["min_lead_gap_m"] < c["min_lead_gap_m"]:
        fails.append(f"came within {summary['min_lead_gap_m']} m of a road user (min {c['min_lead_gap_m']} m)")
    if "min_lane_changes" in c and summary.get("lane_changes_done", 0) < c["min_lane_changes"]:
        fails.append(f"{summary.get('lane_changes_done', 0)} lane change(s), expected >= {c['min_lane_changes']}")
    for turn in c.get("route_turns_include", []):
        if turn not in (summary.get("route_turns") or []):
            fails.append(f"route has no {turn} turn")
    if c.get("route_completed") and not summary.get("route_completed"):
        fails.append("route not completed")
    if "final_state_in" in c and summary["final_state"] not in c["final_state_in"]:
        fails.append(f"final state {summary['final_state']}, expected one of {c['final_state_in']}")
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
            cfg = base
            if sc.get("config"):                         # e.g. config/city.yaml, merged before the overrides
                with open(ROOT / sc["config"], encoding="utf-8") as f:
                    cfg = deep_merge(cfg, yaml.safe_load(f) or {})
            cfg = deep_merge(cfg, sc.get("overrides", {}))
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
                "red_light_violations": summary.get("red_light_violations"), "light_stops": summary.get("light_stops"),
                "light_stop_gap_m": summary.get("light_stop_gap_m"), "follow_time_s": summary.get("follow_time_s"),
                "min_lead_gap_m": summary.get("min_lead_gap_m"), "route_completed": summary.get("route_completed"),
                "lane_changes": summary.get("lane_changes_done"), "route_turns": summary.get("route_turns"),
                "collision_with": "; ".join(summary.get("collision_with") or []),
                "lane_source_share": summary.get("lane_source_share"),
            })

    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    cols = ["scenario", "result", "distance_m", "stop_gap_m", "max_lane_error_m", "collisions",
            "red_light_violations", "light_stops", "min_lead_gap_m", "reasons"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |" for r in results]
    n_pass = sum(r["result"] == "PASS" for r in results)
    md.append(f"\n**{n_pass}/{len(results)} passed** ({stamp})")
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nresults in", out_dir)


if __name__ == "__main__":
    main()
