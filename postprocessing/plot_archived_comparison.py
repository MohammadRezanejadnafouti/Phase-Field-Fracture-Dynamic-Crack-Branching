"""Generate comparison and AMR nodal-density figures without rerunning the solver."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CASES = ("fixed_mesh", "adaptive_mesh")
LABEL = {"fixed_mesh": "Fixed mesh", "adaptive_mesh": "AMR"}
STYLE = {"fixed_mesh": ("#245c91", "-"), "adaptive_mesh": ("#be522a", "--")}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2,
                     "axes.spines.top": False, "axes.spines.right": False})

def data(case):
    return np.genfromtxt(ROOT / case / "archived_results/global_results.csv",
                         delimiter=",", names=True)

def comparison():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for case in CASES:
        g = data(case)
        color, line = STYLE[case]
        t = g["time"] * 1e6
        axes[0, 0].plot(t, g["elastic_energy"], line, color=color, label=LABEL[case])
        axes[0, 1].plot(t, g["fracture_energy_increment"], line, color=color, label=LABEL[case])
        axes[1, 0].plot(g["upper_tip_x"]*1e3, g["upper_tip_y"]*1e3, line, color=color, label=LABEL[case])
        axes[1, 0].plot(g["lower_tip_x"]*1e3, g["lower_tip_y"]*1e3, line, color=color)
    with (ROOT/"summary/snapshot_node_counts.csv").open() as f:
        counts = list(csv.DictReader(f))
    for case in CASES:
        rows = [r for r in counts if r["case"] == case]
        axes[1, 1].plot([float(r["time_us"]) for r in rows], [int(r["node_count"]) for r in rows],
                        STYLE[case][1], color=STYLE[case][0], label=LABEL[case])
    for ax, name in zip(axes.ravel(), ["Elastic strain energy", "Fracture energy increase",
                                        "Upper and lower iso-tip candidates", "Saved P1 damage nodes"]):
        ax.set_title(name)
        ax.legend(loc="best", frameon=False)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.set_xlabel("Time [µs]")
        ax.set_xlim(0,80)
    axes[0,0].set_ylabel("Energy [J/m]")
    axes[0,1].set_ylabel("Energy [J/m]")
    axes[1,0].set_xlabel("x [mm]")
    axes[1,0].set_ylabel("y [mm]")
    axes[1,0].set_ylim(0,40)
    axes[1,0].set_aspect("equal", adjustable="box")
    axes[1,1].set_ylabel("Number of nodes")
    fig.savefig(ROOT/"figures/fixed_vs_amr_comparison.png", dpi=180)
    plt.close(fig)

def nodes():
    files=sorted((ROOT/"adaptive_mesh/archived_results/selected_damage_snapshots").glob("*.csv.gz"))
    fig, axes = plt.subplots(len(files),1,figsize=(9,9),constrained_layout=True)
    for ax, path in zip(axes,files):
        g=np.genfromtxt(path,delimiter=",",names=True)
        time=path.name.removeprefix("damage_").removesuffix("us.csv.gz")
        ax.scatter(g["x_m"]*1e3,g["y_m"]*1e3,s=0.6,c="#274d67",linewidths=0,rasterized=True)
        ax.set(xlim=(0,100),ylim=(0,40),ylabel="y [mm]",title=f"t = {float(time):.3f} µs | {len(g):,} nodes")
        ax.set_aspect("equal",adjustable="box")
        ax.grid(False)
    axes[-1].set_xlabel("x [mm]")
    fig.suptitle("AMR: saved damage-node coordinates (not element connectivity)",fontsize=13)
    fig.savefig(ROOT/"figures/amr_node_distribution.png",dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    comparison()
    nodes()
