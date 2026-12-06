"""SCRUM-32/40: plot a run log - lane error, speed, obstacle distance, state.

    python scripts/plot_run.py runs/20261114-201500
    python scripts/plot_run.py runs/lap_test --show

Writes <run>/plot.png and prints lane-keeping statistics (RMS / max true
offset, share of time within 0.3 m / 0.5 m of the lane centre).
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
import numpy as np


def load(folder: Path):
    rows = list(csv.DictReader(open(folder / "log.csv")))
    def col(name, default=np.nan):
        out = []
        for r in rows:
            v = r.get(name, "")
            try:
                out.append(float(v))
            except ValueError:
                out.append(default)
        return np.array(out)
    return rows, col


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(args.run)
    rows, col = load(folder)
    t = col("t")
    t = t - t[0]
    states = [r["state"] for r in rows]
    gt = col("gt_offset_m")
    est = col("offset_m")
    est[col("lane_valid") == 0] = np.nan

    fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    ax[0].plot(t, gt, label="true offset (map)", lw=1.5)
    ax[0].plot(t, est, label="estimated offset (detector)", lw=1, alpha=0.8)
    ax[0].plot(t, col("target_offset_m"), "--", label="target offset", lw=1)
    ax[0].axhline(0, color="k", lw=0.5)
    for y in (-0.5, 0.5):
        ax[0].axhline(y, color="r", lw=0.5, ls=":")
    ax[0].set_ylabel("lateral offset [m]\n(+ = right)")
    ax[0].legend(loc="upper right")
    ax[0].set_title(f"Run {folder.name}")

    ax[1].plot(t, col("speed_mps") * 3.6, label="speed")
    ax[1].plot(t, col("target_speed_mps") * 3.6, "--", label="target")
    ax[1].set_ylabel("km/h")
    ax[1].legend(loc="upper right")

    ax[2].plot(t, col("obstacle_dist_m", np.inf), label="detected distance")
    ax[2].plot(t, col("gt_gap_m", np.inf), "--", label="true gap")
    ax[2].set_ylim(0, 60)
    ax[2].set_ylabel("obstacle [m]")
    ax[2].legend(loc="upper right")

    ax[3].plot(t, col("steer"), label="steer")
    ax[3].plot(t, col("throttle"), label="throttle")
    ax[3].plot(t, -col("brake"), label="-brake")
    ax[3].set_ylabel("command")
    ax[3].set_xlabel("time [s]")
    ax[3].legend(loc="upper right")
    # shade the state
    colours = {"BRAKING": "orange", "STOPPED": "red", "AVOIDING": "cyan", "SAFE_STOP": "purple",
               "FOLLOW_VEHICLE": "yellow", "STOP_AT_LIGHT": "darkred"}
    start = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            c = colours.get(states[start])
            if c:
                for a in ax:
                    a.axvspan(t[start], t[min(i, len(t) - 1)], color=c, alpha=0.12)
            start = i
    fig.tight_layout()
    out = folder / "plot.png"
    fig.savefig(out, dpi=110)

    g = gt[np.isfinite(gt)]
    follow = np.array([s == "FOLLOW_LANE" for s in states]) & np.isfinite(gt)
    print(f"samples {len(rows)}, duration {t[-1]:.1f} s, distance {col('distance_m')[-1]:.0f} m")
    if g.size:
        gf = np.abs(gt[follow]) if follow.any() else np.abs(g)
        print(f"true lane offset while following: RMS {math.sqrt(np.mean(gf ** 2)):.3f} m, max {gf.max():.3f} m, "
              f"within 0.3 m {100 * np.mean(gf < 0.3):.0f} %, within 0.5 m {100 * np.mean(gf < 0.5):.0f} %")
    e = col("lane_error_m")
    e = e[np.isfinite(e)]
    if e.size:
        print(f"detector error vs map: mean |e| {np.mean(np.abs(e)):.3f} m, 95 % {np.percentile(np.abs(e), 95):.3f} m")
    print(f"collisions {int(np.nansum(col('collisions')))}, lane invasions {int(np.nansum(col('lane_invasions')))}")
    print("plot saved to", out)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
