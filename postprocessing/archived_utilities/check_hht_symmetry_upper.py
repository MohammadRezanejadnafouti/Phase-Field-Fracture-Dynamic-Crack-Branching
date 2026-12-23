#!/usr/bin/env python3
"""Analyze saved damage symmetry from completed HHT Option A (upper mirrored downward).

Run in ~/Dynamic:
    python check_hht_symmetry_upper.py

Or specify the snapshots directory:
    python check_hht_symmetry_upper.py Borden_AT2_HHT_symmetric_upper/damage_snapshots_csv

Requires numpy and scipy. Does not need dolfinx and does not rerun fracture simulation.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_FOLDER = Path("Borden_AT2_explicit_adaptive/damage_snapshots_csv")
MIRROR_Y = 0.020   # midheight [m] of the 0.040 m tall specimen
CRACK_TIP_X0 = 0.050
CHECKPOINTS_US = (0, 5, 10, 12, 15, 20, 30, 40, 50, 60, 70, 80)


def snapshot_time(path):
    match = re.fullmatch(r"damage_(\d+(?:\.\d+)?)us\.csv", path.name)
    return float(match.group(1)) if match else None


def check_snapshot(path, tolerance):
    arr = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    arr = np.atleast_1d(arr)
    names = set(arr.dtype.names or ())
    if not {"x_m", "y_m", "d"}.issubset(names):
        raise ValueError(f"{path}: expected columns x_m,y_m,d")

    coords = np.column_stack((arr["x_m"], arr["y_m"]))
    damage = np.asarray(arr["d"], dtype=float)
    if not len(coords) or not np.all(np.isfinite(coords)) or not np.all(np.isfinite(damage)):
        raise ValueError(f"{path}: invalid coordinates or damage")

    mirrored_coords = coords.copy()
    mirrored_coords[:, 1] = 2.0 * MIRROR_Y - coords[:, 1]
    distances, nearest_indices = cKDTree(coords).query(mirrored_coords, k=1)
    has_pair = distances <= tolerance

    damage_error = np.abs(damage[has_pair] - damage[nearest_indices[has_pair]])
    ahead = has_pair & (coords[:, 0] >= CRACK_TIP_X0)
    ahead_error = np.abs(damage[ahead] - damage[nearest_indices[ahead]])

    return {
        "time_us": snapshot_time(path),
        "nodes": int(len(coords)),
        "mirrored_percent": 100.0 * float(np.mean(has_pair)),
        "unpaired": int(np.count_nonzero(~has_pair)),
        "max_abs_damage_diff": float(np.max(damage_error)) if damage_error.size else float("nan"),
        "rms_damage_diff": float(np.sqrt(np.mean(damage_error ** 2))) if damage_error.size else float("nan"),
        "max_abs_damage_diff_ahead": float(np.max(ahead_error)) if ahead_error.size else float("nan"),
        "max_mirror_distance_m": float(np.max(distances)),
        "snapshot": path.name,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_dir", nargs="?", default=DEFAULT_FOLDER, type=Path,
                        help="Damage snapshot directory (default: Option A output folder)")
    parser.add_argument("--all", action="store_true", help="Print all saved times, not just checkpoints")
    parser.add_argument("--tol", type=float, default=1e-9,
                        help="Coordinate matching tolerance in meters; default 1e-9")
    args = parser.parse_args()

    folder = args.csv_dir.expanduser()
    if not folder.is_dir():
        parser.error(f"Snapshot folder not found: {folder}\n"
                     "Run from ~/Dynamic or specify the correct folder path.")

    files = sorted((p for p in folder.glob("damage_*us.csv")
                    if snapshot_time(p) is not None), key=snapshot_time)
    if not files:
        parser.error(f"No damage_*us.csv snapshots in {folder}")

    print(f"Option A snapshots: {folder}")
    print(f"Found {len(files)} snapshots. Comparing d(x,y) with d(x, 0.040-y).")
    rows = [check_snapshot(f, args.tol) for f in files]

    output_csv = folder.parent / "HHT_upper_damage_symmetry_history.csv"
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if args.all:
        selected = rows
    else:
        indices = set()
        for t in CHECKPOINTS_US:
            idx = min(range(len(rows)), key=lambda i: abs(rows[i]["time_us"] - t))
            if abs(rows[idx]["time_us"] - t) <= 1.5:
                indices.add(idx)
        selected = [rows[i] for i in sorted(indices)]

    print("\n t [us]     nodes   mirrored %   unpaired   max |d-d_m|")
    print("-" * 63)
    for r in selected:
        print(f'{r["time_us"]:7.3f}  {r["nodes"]:9,d}    '
              f'{r["mirrored_percent"]:8.2f}%   {r["unpaired"]:8,d}    '
              f'{r["max_abs_damage_diff"]:.6e}')

    print(f"\nFull history saved to: {output_csv}")
    print("Note: max |d-d_m| is calculated only where an exact mirror node exists")
    print(f"within {args.tol:g} m. This check does not test triangle connectivity.")


if __name__ == "__main__":
    main()
