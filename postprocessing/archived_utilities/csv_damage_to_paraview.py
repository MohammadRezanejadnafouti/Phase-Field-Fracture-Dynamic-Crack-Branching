from pathlib import Path
import re
import numpy as np
from scipy.spatial import Delaunay
import meshio

# ------------------------------------------------------------
# Input / output
# ------------------------------------------------------------

root = Path("Borden_AT2_explicit_adaptive")
csv_dir = root / "damage_snapshots_csv"
vtk_dir = root / "paraview_damage"

vtk_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Read time from file name
# ------------------------------------------------------------

def get_time_us(path):
    match = re.search(r"damage_([0-9.]+)us", path.name)
    if match is None:
        raise ValueError(f"Cannot read time from {path.name}")
    return float(match.group(1))

csv_files = sorted(csv_dir.glob("damage_*us.csv"), key=get_time_us)

if not csv_files:
    raise RuntimeError("No damage CSV files found.")

pvd_entries = []

# ------------------------------------------------------------
# Convert every snapshot to VTU
# ------------------------------------------------------------

for i, csv_file in enumerate(csv_files):

    data = np.genfromtxt(csv_file, delimiter=",", names=True)

    x = np.asarray(data["x_m"], dtype=float)
    y = np.asarray(data["y_m"], dtype=float)
    d = np.asarray(data["d"], dtype=float)
    c = np.asarray(data["c"], dtype=float)

    points_2d = np.column_stack((x, y))

    # Reconstruct triangular connectivity for this adaptive snapshot
    triangulation = Delaunay(points_2d)
    triangles = triangulation.simplices.astype(np.int32)

    # ParaView wants 3-D point coordinates
    points_3d = np.column_stack((x, y, np.zeros_like(x)))

    time_us = get_time_us(csv_file)

    vtu_name = f"damage_{i:05d}.vtu"
    vtu_path = vtk_dir / vtu_name

    meshio.write(
        vtu_path,
        meshio.Mesh(
            points=points_3d,
            cells=[("triangle", triangles)],
            point_data={
                "damage_d": d,
                "phasefield_c": c,
            },
        ),
    )

    pvd_entries.append((time_us, vtu_name))

    print(
        f"{i+1:3d}/{len(csv_files)}  "
        f"time={time_us:.3f} us  "
        f"points={len(x)}"
    )

# ------------------------------------------------------------
# PVD time-series file
# ------------------------------------------------------------

pvd_file = vtk_dir / "damage_evolution.pvd"

with open(pvd_file, "w") as f:
    f.write('<?xml version="1.0"?>\n')
    f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
    f.write("  <Collection>\n")

    for time_us, vtu_name in pvd_entries:
        f.write(
            f'    <DataSet timestep="{time_us}" '
            f'group="" part="0" file="{vtu_name}"/>\n'
        )

    f.write("  </Collection>\n")
    f.write("</VTKFile>\n")

print()
print("Finished.")
print("Open this file in ParaView:")
print(pvd_file)