#!/usr/bin/env python3
"""Report-ready error-vs-rotation-rate figure.

Reads the paired_error CSVs, bins mean raw/warped error by rotation rate,
drops bins with too few rows to trust, and plots one panel per file with a
shared y-axis. Usage: python3 plot_report.py walk_off.csv walk_on.csv
Writes: error_vs_rot_report.png
"""
import csv
import sys

BINS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, float("inf"))]
MIN_N = 20  # bins with fewer rows than this are not plotted

def load(path):
    per_bin = {b: [] for b in BINS}
    seen = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tid = r["track_id"]
            if tid in seen:  # drop each track's first row (creation frame)
                rate = float(r["rot_rate_deg_s"])
                for b in BINS:
                    if b[0] <= rate < b[1]:
                        per_bin[b].append((float(r["raw_err_px"]), float(r["warped_err_px"])))
                        break
            seen.add(tid)
    return per_bin

def main(paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(paths), figsize=(6 * len(paths), 4), sharey=True)
    if len(paths) == 1:
        axes = [axes]
    for ax, path in zip(axes, paths):
        per_bin = load(path)
        xs, raw, warped = [], [], []
        for (lo, hi), vals in per_bin.items():
            if len(vals) >= MIN_N:
                xs.append((lo + min(hi, 80)) / 2 if hi != float("inf") else 90)
                raw.append(sum(v[0] for v in vals) / len(vals))
                warped.append(sum(v[1] for v in vals) / len(vals))
        ax.plot(xs, raw, "o-", label="raw (Kalman only)")
        ax.plot(xs, warped, "s-", label="warped (IMU comp)")
        ax.set_title(path)
        ax.set_xlabel("rotation rate (deg/s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean prediction error (px)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("error_vs_rot_report.png", dpi=150)
    print("Saved error_vs_rot_report.png")

if __name__ == "__main__":
    main(sys.argv[1:])