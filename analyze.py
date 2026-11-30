#!/usr/bin/env python3
"""analyze.py — paired-error analysis for the IMU ego-motion compensation runs.

Usage:
    python3 analyze.py walk_off.csv [walk_on.csv]
    python3 analyze.py paired_error.csv        (single run)

Reads the paired_error.csv files written by tool_tracker_onnx.cpp (6d) and:
  * drops each track's first row (creation frame: raw == warped == det,
    so both errors are 0 and would drag the means down)
  * bins mean raw / warped error by camera rotation rate
  * counts confirmed tracks (seen in >= 10 rows, i.e. reached the 10/10
    confirmations in the tracker) — class-agnostic, since the CSV has no
    class column and IDs are counted per track_id
  * prints a summary table and saves error_vs_rot.png (raw vs warped curves)

The latency sweep (finding the time offset where warped error is lowest)
is NOT in here yet: it needs the attitude history logged per frame, which
the CSV doesn't carry. That's the next step after this plot.
"""
import csv
import sys
from collections import defaultdict
from statistics import mean, median

BINS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 1e9)]
CONFIRM_MIN_ROWS = 10   # CONFIRM_FRAMES in tool_tracker_onnx.cpp


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "frame": int(r["frame"]),
                "t": float(r["t_s"]),
                "comp_on": int(r["comp_on"]),
                "rot": float(r["rot_rate_deg_s"]),
                "tid": int(r["track_id"]),
                "raw": float(r["raw_err_px"]),
                "warped": float(r["warped_err_px"]),
            })
    return rows


def clean(rows):
    # Drop each track's first row (creation frame).
    by_tid = defaultdict(list)
    for r in rows:
        by_tid[r["tid"]].append(r)
    out = []
    for tid, rs in by_tid.items():
        rs.sort(key=lambda r: r["frame"])
        out.extend(rs[1:])
    return out


def summarize(path):
    all_rows = load(path)
    rows = clean(all_rows)
    comp = all_rows[0]["comp_on"] if all_rows else -1
    counts = defaultdict(int)
    for r in all_rows:
        counts[r["tid"]] += 1
    confirmed = sum(1 for n in counts.values() if n >= CONFIRM_MIN_ROWS)

    print(f"\n== {path}  (comp_on={comp}) ==")
    print(f"rows: {len(rows)}  distinct track IDs: {len(counts)}  "
          f"confirmed (>= {CONFIRM_MIN_ROWS} rows): {confirmed}")
    print(f"{'rot bin':>10} {'n':>6} {'raw px':>9} {'warped px':>10} {'improve':>9}")
    centers, pts_raw, pts_warp = [], [], []
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r["rot"] < hi]
        if not sel:
            continue
        mr, mw = mean([r["raw"] for r in sel]), mean([r["warped"] for r in sel])
        imp = 100.0 * (mr - mw) / mr if mr else 0.0
        label = f"{lo}-{int(hi)}" if hi < 1e9 else f"{lo}+"
        print(f"{label:>10} {len(sel):>6} {mr:>9.2f} {mw:>10.2f} {imp:>8.1f}%")
        centers.append((lo + min(hi, 120)) / 2)
        pts_raw.append(mr)
        pts_warp.append(mw)
    mr_all = mean([r["raw"] for r in rows])
    mw_all = mean([r["warped"] for r in rows])
    print(f"{'ALL':>10} {len(rows):>6} {mr_all:>9.2f} {mw_all:>10.2f} "
          f"{100.0 * (mr_all - mw_all) / mr_all:>8.1f}%")
    print(f"median: raw {median([r['raw'] for r in rows]):.2f} px, "
          f"warped {median([r['warped'] for r in rows]):.2f} px")
    return centers, pts_raw, pts_warp, path


def main():
    files = sys.argv[1:] or ["paired_error.csv"]
    series = [summarize(p) for p in files]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed — the tables above are the result; "
              "pip install matplotlib for the plot.")
        return
    fig, axes = plt.subplots(1, len(series), figsize=(6 * len(series), 4),
                             squeeze=False)
    for ax, (centers, raw, warped, path) in zip(axes[0], series):
        ax.plot(centers, raw, "o-", label="raw (Kalman only)")
        ax.plot(centers, warped, "s-", label="warped (IMU comp)")
        ax.set_xlabel("rotation rate (deg/s)")
        ax.set_ylabel("mean prediction error (px)")
        ax.set_title(path)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("error_vs_rot.png", dpi=150)
    print("\nSaved error_vs_rot.png")


if __name__ == "__main__":
    main()