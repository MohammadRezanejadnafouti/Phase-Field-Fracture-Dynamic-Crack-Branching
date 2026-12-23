# -------------------------------------------------------------------- #
# Post-processing for Borden_AT2_explicit_adaptive                    #
# Folder layout:                                                      #
#   E:\phd\Dynamic_fracture\                                         #
#       postprocess_borden_at2_Dynamic_runs.py                         #
#       Elastic_strain_energy.csv                                     #
#       Displacement_energy.csv                                       #
#       Crack_tip_velocity.csv                                        #
#       Dynamic0\                                                     #
#           Borden_AT2_explicit_adaptive\                             #
#               global_results.csv                                    #
#               damage_snapshots_csv\                                 #
# -------------------------------------------------------------------- #
from scipy.signal import savgol_filter
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


# ==================================================================== #
# 1. USER-CHANGEABLE INPUTS                                           #
# ==================================================================== #

# For a new run, change ONLY this line:
run_name = "Dynamic15"

base_directory = Path(__file__).resolve().parent
run_directory = base_directory / run_name

output_directory = run_directory / "Borden_AT2_explicit_adaptive"
global_results_file = output_directory / "global_results.csv"
damage_csv_directory = output_directory / "damage_snapshots_csv"
figures_directory = output_directory / "postprocessing_figures"
figures_directory.mkdir(parents=True, exist_ok=True)

# Digitized Borden Fig. 10 reference data stored beside this script
elastic_reference_file = base_directory / "Elastic_strain_energy.csv"
dissipated_reference_file = base_directory / "Displacement_energy.csv"
velocity_reference_file = base_directory / "Crack_tip_velocity.csv"

vR_reference = 2125.0                 # m/s, Borden et al.
crack_tip_damage_iso = 0.75           # d = 0.75 in this code

selected_damage_times_us = [0, 10, 20, 30, 40, 50, 60, 70, 80]


# ==================================================================== #
# 2. HELPERS                                                          #
# ==================================================================== #

def load_getdata_digitized(file_path):
    """
    Read 2-column text/CSV exported by GetData Graph Digitizer.
    Non-numeric header lines are ignored automatically.
    """
    if not file_path.exists():
        raise FileNotFoundError(file_path)

    values = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.replace(",", " ").split()

            if len(parts) < 2:
                continue

            try:
                x = float(parts[0])
                y = float(parts[1])
                values.append((x, y))
            except ValueError:
                continue

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        raise RuntimeError(f"No numerical data found in {file_path}")

    values = values[np.argsort(values[:, 0])]

    return values[:, 0], values[:, 1]


def snapshot_time_from_name(path):
    match = re.search(r"damage_([0-9.]+)us", path.name)
    return float(match.group(1)) if match else np.nan


def nearest_snapshot(target_us, files):
    times = np.array([snapshot_time_from_name(p) for p in files])

    if times.size == 0:
        return None

    return files[int(np.nanargmin(np.abs(times - target_us)))]


def plot_damage_snapshot(csv_file, png_file, title=None):
    snap = np.genfromtxt(csv_file, delimiter=",", names=True)

    x = snap["x_m"]
    y = snap["y_m"]
    dval = snap["d"]

    triang = mtri.Triangulation(x, y)

    plt.figure(figsize=(9, 3.6))

    levels = np.linspace(0.0, 1.0, 21)

    contour = plt.tricontourf(
        triang,
        dval,
        levels=levels
    )

    plt.tricontour(
        triang,
        dval,
        levels=[crack_tip_damage_iso],
        linewidths=1.0
    )

    plt.colorbar(contour, label="Damage d")

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")

    plt.xlim(0.0, 0.1)
    plt.ylim(0.0, 0.04)

    plt.gca().set_aspect("equal", adjustable="box")

    if title:
        plt.title(title)

    plt.tight_layout()

    plt.savefig(
        png_file,
        dpi=300
    )

    plt.close()


# ==================================================================== #
# 3. LOAD PRESENT SIMULATION RESULTS                                  #
# ==================================================================== #

if not global_results_file.exists():

    raise FileNotFoundError(
        f"Could not find:\n"
        f"{global_results_file}\n\n"
        f"Current run_name = {run_name}"
    )


data = np.genfromtxt(
    global_results_file,
    delimiter=",",
    names=True
)


time_s = data["time"]
time_us = time_s * 1.0e6


Ee = data["elastic_energy"]

Ed = data["fracture_energy"]

Ed_increment = data["fracture_energy_increment"]

Ek = data["kinetic_energy"]

Wext = data["external_work"]


opening_displacement_m = data["opening_displacement"]

opening_displacement_mm = opening_displacement_m * 1.0e3

force_per_thickness = data["applied_force_per_thickness"]


tip_x = data["tip_x"]

tip_y = data["tip_y"]


upper_tip_x = data["upper_tip_x"]

upper_tip_y = data["upper_tip_y"]


lower_tip_x = data["lower_tip_x"]

lower_tip_y = data["lower_tip_y"]
# ================================================================
# Smooth crack-tip velocity for Borden Fig. 10(c) comparison
# ================================================================

# Before branching use the main tip.
# After branching follow the upper branch, as Borden reports.
x_track = tip_x.copy()

branch_separation = upper_tip_y - lower_tip_y

valid_branch = (
    np.isfinite(upper_tip_x)
    & np.isfinite(upper_tip_y)
    & np.isfinite(lower_tip_y)
)

# A visible branch separation of 0.5 mm
branch_indices = np.where(
    valid_branch & (branch_separation > 5.0e-4)
)[0]

if branch_indices.size > 0:

    first_branch_index = branch_indices[0]

    x_track[first_branch_index:] = upper_tip_x[first_branch_index:]

    branch_time_us = time_us[first_branch_index]

else:

    first_branch_index = None

    branch_time_us = np.nan


# ------------------------------------------------
# Resample to Borden Mesh-1 temporal resolution
# dt = 0.1 microsecond
# ------------------------------------------------

comparison_dt_us = 0.1

time_compare_us = np.arange(
    time_us[0],
    time_us[-1] + 0.5 * comparison_dt_us,
    comparison_dt_us
)

x_compare = np.interp(
    time_compare_us,
    time_us,
    x_track
)


# ------------------------------------------------
# Smooth position and calculate velocity
#
# 11 points x 0.1 us = 1.1 us smoothing window
# ------------------------------------------------

window_length = 11
polyorder = 3

x_compare_smooth = savgol_filter(
    x_compare,
    window_length=window_length,
    polyorder=polyorder
)

vtip_compare = savgol_filter(
    x_compare,
    window_length=window_length,
    polyorder=polyorder,
    deriv=1,
    delta=comparison_dt_us * 1.0e-6
)

vtip = data["crack_tip_velocity"]

vtip_over_vR = vtip / vR_reference


# ==================================================================== #
# 4. LOAD DIGITIZED BORDEN FIG. 10 DATA                               #
# ==================================================================== #

borden_Ee_time_us, borden_Ee = load_getdata_digitized(
    elastic_reference_file
)

borden_Ed_time_us, borden_Ed = load_getdata_digitized(
    dissipated_reference_file
)

borden_vtip_time_us, borden_vtip = load_getdata_digitized(
    velocity_reference_file
)


# ==================================================================== #
# 5. COMPARISON-READY CSV                                             #
# ==================================================================== #

comparison_table = np.column_stack((
    time_us,
    Ee,
    Ed,
    Ed_increment,
    vtip,
    vtip_over_vR,
    tip_x,
    tip_y,
))


np.savetxt(

    output_directory / "borden_comparison_ready.csv",

    comparison_table,

    delimiter=",",

    header=(
        "time_us,"
        "elastic_energy_J_per_m,"
        "fracture_energy_J_per_m,"
        "fracture_energy_increment_J_per_m,"
        "vtip_m_per_s,"
        "vtip_over_vR,"
        "tip_x_m,"
        "tip_y_m"
    ),

    comments="",

    fmt="%.16e"
)


# ==================================================================== #
# 6. FIGURE 10(a,b,c) — BORDEN vs PRESENT MODEL                       #
# ==================================================================== #

fig = plt.figure(
    figsize=(11, 8)
)


gs = fig.add_gridspec(

    2,
    4,

    height_ratios=[
        1.0,
        1.0
    ],

    hspace=0.50,

    wspace=0.60
)


ax_a = fig.add_subplot(
    gs[0, 0:2]
)

ax_b = fig.add_subplot(
    gs[0, 2:4]
)

ax_c = fig.add_subplot(
    gs[1, 1:3]
)


# -------------------------------------------------------------------- #
# Fig. 10(a) - Elastic strain energy                                  #
# -------------------------------------------------------------------- #

ax_a.plot(
    borden_Ee_time_us,
    borden_Ee,
    linewidth=1.4,
    label="Borden reference"
)


ax_a.plot(
    time_us,
    Ee,
    linewidth=1.4,
    label="Present AT2 explicit"
)


ax_a.set_xlim(
    0.0,
    80.0
)


ax_a.set_ylim(
    0.0,
    0.16
)


ax_a.set_xlabel(
    r"Time [$\mu$s]"
)


ax_a.set_ylabel(
    "Elastic strain energy [J/m]"
)


ax_a.legend(
    frameon=False
)


ax_a.text(
    0.5,
    -0.26,
    "(a)",
    transform=ax_a.transAxes,
    ha="center",
    va="top"
)


# -------------------------------------------------------------------- #
# Fig. 10(b) - Dissipated fracture energy                             #
# -------------------------------------------------------------------- #

ax_b.plot(
    borden_Ed_time_us,
    borden_Ed,
    linewidth=1.4,
    label="Borden reference"
)


# IMPORTANT:
# Use fracture-energy increment because the initial induced crack
# already contains fracture energy at t = 0.

ax_b.plot(
    time_us,
    Ed_increment,
    linewidth=1.4,
    label="Present AT2 explicit"
)


ax_b.set_xlim(
    0.0,
    80.0
)


ax_b.set_ylim(
    0.0,
    0.60
)


ax_b.set_xlabel(
    r"Time [$\mu$s]"
)


ax_b.set_ylabel(
    "Dissipated fracture energy [J/m]"
)


ax_b.legend(
    frameon=False
)


ax_b.text(
    0.5,
    -0.26,
    "(b)",
    transform=ax_b.transAxes,
    ha="center",
    va="top"
)


# -------------------------------------------------------------------- #
# Fig. 10(c) - Crack-tip velocity                                     #
# -------------------------------------------------------------------- #

ax_c.plot(
    borden_vtip_time_us,
    borden_vtip,
    linewidth=1.2,
    label="Borden reference"
)


ax_c.plot(
    time_us,
    vtip,
    linewidth=1.0,
    label="Present AT2 explicit"
)


ax_c.axhline(
    vR_reference,
    linestyle="--",
    linewidth=1.0
)


ax_c.axhline(
    0.6 * vR_reference,
    linestyle=":",
    linewidth=1.0
)


ax_c.text(
    3.0,
    vR_reference + 60.0,
    r"$v_R$"
)


ax_c.text(
    3.0,
    0.6 * vR_reference + 60.0,
    r"$0.6v_R$"
)


ax_c.set_xlim(
    0.0,
    80.0
)


ax_c.set_ylim(
    0.0,
    2500.0
)


ax_c.set_xlabel(
    r"Time [$\mu$s]"
)


ax_c.set_ylabel(
    "Crack-tip velocity [m/s]"
)


ax_c.legend(
    frameon=False
)


ax_c.text(
    0.5,
    -0.26,
    "(c)",
    transform=ax_c.transAxes,
    ha="center",
    va="top"
)


# Save combined Figure 10

fig.savefig(
    figures_directory / "Figure_10_Borden_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


fig.savefig(
    figures_directory / "Figure_10_Borden_comparison.pdf",
    bbox_inches="tight"
)


plt.close(fig)


# ==================================================================== #
# 7. INDIVIDUAL COMPARISON PLOTS                                      #
# ==================================================================== #

# -------------------- Fig. 10(a) ------------------------------------ #

plt.figure(
    figsize=(6, 4)
)


plt.plot(
    borden_Ee_time_us,
    borden_Ee,
    linewidth=1.4,
    label="Borden reference"
)


plt.plot(
    time_us,
    Ee,
    linewidth=1.4,
    label="Present AT2 explicit"
)


plt.xlabel(
    r"Time [$\mu$s]"
)


plt.ylabel(
    "Elastic strain energy [J/m]"
)


plt.xlim(
    0,
    80
)


plt.ylim(
    0,
    0.16
)


plt.legend(
    frameon=False
)


plt.tight_layout()


plt.savefig(
    figures_directory / "Fig10a_elastic_energy_comparison.png",
    dpi=300
)


plt.close()


# -------------------- Fig. 10(b) ------------------------------------ #

plt.figure(
    figsize=(6, 4)
)


plt.plot(
    borden_Ed_time_us,
    borden_Ed,
    linewidth=1.4,
    label="Borden reference"
)


plt.plot(
    time_us,
    Ed_increment,
    linewidth=1.4,
    label="Present AT2 explicit"
)


plt.xlabel(
    r"Time [$\mu$s]"
)


plt.ylabel(
    "Dissipated fracture energy [J/m]"
)


plt.xlim(
    0,
    80
)


plt.ylim(
    0,
    0.60
)


plt.legend(
    frameon=False
)


plt.tight_layout()


plt.savefig(
    figures_directory / "Fig10b_dissipated_energy_comparison.png",
    dpi=300
)


plt.close()


# -------------------- Fig. 10(c) ------------------------------------ #

plt.figure(
    figsize=(6, 4)
)


plt.plot(
    borden_vtip_time_us,
    borden_vtip,
    linewidth=1.2,
    label="Borden reference"
)


plt.plot(
    time_compare_us,
    vtip_compare,
    linewidth=1.4,
    label="Present AT2 explicit"
)


plt.axhline(
    vR_reference,
    linestyle="--",
    linewidth=1.0
)


plt.axhline(
    0.6 * vR_reference,
    linestyle=":",
    linewidth=1.0
)


plt.xlabel(
    r"Time [$\mu$s]"
)


plt.ylabel(
    "Crack-tip velocity [m/s]"
)


plt.xlim(
    0,
    80
)


plt.ylim(
    0,
    2500
)


plt.legend(
    frameon=False
)


plt.tight_layout()


plt.savefig(
    figures_directory / "Fig10c_crack_tip_velocity_comparison.png",
    dpi=300
)


plt.close()


# ==================================================================== #
# 8. FORCE-DISPLACEMENT                                               #
# ==================================================================== #

plt.figure(
    figsize=(6, 4)
)


plt.plot(
    opening_displacement_mm,
    force_per_thickness,
    linewidth=1.5
)


plt.xlabel(
    "Average opening displacement [mm]"
)


plt.ylabel(
    "Applied force per unit thickness [N/m]"
)


plt.tight_layout()


plt.savefig(
    figures_directory / "force_displacement.png",
    dpi=300
)


plt.close()


# ==================================================================== #
# 9. CRACK-TIP POSITION / BRANCH PATHS                                #
# ==================================================================== #

plt.figure(
    figsize=(6, 4)
)


plt.plot(
    time_us,
    tip_x,
    linewidth=1.5
)


plt.xlabel(
    r"Time [$\mu$s]"
)


plt.ylabel(
    "Crack-tip x [m]"
)


plt.tight_layout()


plt.savefig(
    figures_directory / "crack_tip_x_vs_time.png",
    dpi=300
)


plt.close()


valid_upper = np.isfinite(
    upper_tip_x
) & np.isfinite(
    upper_tip_y
)


valid_lower = np.isfinite(
    lower_tip_x
) & np.isfinite(
    lower_tip_y
)


plt.figure(
    figsize=(7, 3.5)
)


if np.any(valid_upper):

    plt.plot(
        upper_tip_x[valid_upper],
        upper_tip_y[valid_upper],
        linewidth=1.5,
        label="Upper iso-tip"
    )


if np.any(valid_lower):

    plt.plot(
        lower_tip_x[valid_lower],
        lower_tip_y[valid_lower],
        linewidth=1.5,
        label="Lower iso-tip"
    )


plt.xlabel(
    "x [m]"
)


plt.ylabel(
    "y [m]"
)


plt.xlim(
    0.045,
    0.100
)


plt.ylim(
    0.0,
    0.040
)


plt.legend()


plt.tight_layout()


plt.savefig(
    figures_directory / "crack_path_upper_lower.png",
    dpi=300
)


plt.close()


# ==================================================================== #
# 10. DAMAGE / CRACK-GROWTH SNAPSHOTS                                 #
# ==================================================================== #

snapshot_files = sorted(
    damage_csv_directory.glob(
        "damage_*us.csv"
    ),
    key=snapshot_time_from_name
)


for target_us in selected_damage_times_us:

    snap_file = nearest_snapshot(
        target_us,
        snapshot_files
    )

    if snap_file is None:
        continue

    actual_us = snapshot_time_from_name(
        snap_file
    )

    plot_damage_snapshot(
        snap_file,
        figures_directory / f"damage_{target_us:03d}us.png",
        title=f"Damage field, t = {actual_us:.3f} microsecond",
    )


# ==================================================================== #
# 11. SUMMARY                                                         #
# ==================================================================== #

print()

print(
    "Post-processing finished."
)

print(
    "Run:",
    run_name
)

print(
    "Simulation results:",
    output_directory
)

print(
    "Figure 10 comparison PNG:",
    figures_directory / "Figure_10_Borden_comparison.png"
)

print(
    "Figure 10 comparison PDF:",
    figures_directory / "Figure_10_Borden_comparison.pdf"
)

print(
    "Figures directory:",
    figures_directory
)
