# Dynamic Phase-Field Fracture: Crack Branching (Borden benchmark)

**Mohammad Rezanejadnafouti**  
Ph.D. student, Department of Civil and Environmental Engineering, Case Western Reserve University

An archived numerical study of dynamic brittle crack branching using FEniCSx (DOLFINx). The same AT2 phase-field formulation, tensile–compressive spectral split, and explicit Newmark integrator are applied to a fixed triangular mesh and an adaptively refined triangular mesh (AMR). The benchmark is based on Borden et al. (2012), rather than an exact reproduction of their numerical implementation.

The results originate from two completed historical simulations; no new fracture simulation was run to prepare this repository.

## 1. Crack evolution

The rectangular plate is 100 mm × 40 mm, with an initially induced horizontal crack of length 50 mm at mid-height. Opposing tensile tractions initiate dynamic propagation and branching. The scalar damage field is denoted by $d$, where $d=0$ is intact and $d=1$ is fully damaged.

| Nominal time | Fixed mesh | Adaptive mesh (AMR) |
|:---:|:---:|:---:|
| 0 µs | ![Fixed mesh initial damage](figures/fixed_mesh/damage_000us.png) | ![AMR initial damage](figures/adaptive_mesh/damage_000us.png) |
| 20 µs | ![Fixed mesh 20 us](figures/fixed_mesh/damage_020us.png) | ![AMR 20 us](figures/adaptive_mesh/damage_020us.png) |
| 40 µs | ![Fixed mesh 40 us](figures/fixed_mesh/damage_040us.png) | ![AMR 40 us](figures/adaptive_mesh/damage_040us.png) |
| 60 µs | ![Fixed mesh 60 us](figures/fixed_mesh/damage_060us.png) | ![AMR 60 us](figures/adaptive_mesh/damage_060us.png) |
| 80 µs | ![Fixed mesh final damage](figures/fixed_mesh/damage_080us.png) | ![AMR final damage](figures/adaptive_mesh/damage_080us.png) |

The original archived plots use different axis units (m and mm) but depict the same domain. Times in the table are nominal; saved states can differ slightly because of discrete time increments. Both cases capture branching. The fixed-mesh branches are almost mirror-symmetric, while AMR exhibits some asymmetry. The damage plots are reconstructed nodal visualizations, not records of original adaptive element connectivity.

## 2. Problem parameters

| Parameter | Value |
|---|---:|
| Plate length | 100 mm |
| Plate height | 40 mm |
| Initial crack length | 50 mm |
| Young's modulus, E | 32 GPa |
| Poisson ratio, ν | 0.20 |
| Density, ρ | 2450 kg/m³ |
| Critical fracture energy, Gc | 3 J/m² |
| AT2 length scale, ℓ | 0.50 mm |
| Borden length convention, ℓ₀ = ℓ/2 | 0.25 mm |
| Applied top/bottom traction magnitude | 1 MPa |
| Nominal AMR target cell diameter | 0.25 mm |
| End time | 80 µs |
| Phase-field viscosity | 0 |
| Residual stiffness parameter | 0 |
| Mechanical damping | None |

Small-strain plane strain is assumed. Constant opposing vertical tractions are applied at the top and bottom from the start; the lateral boundaries are traction-free. No essential displacement constraints are imposed. The initial crack is induced through a localized initial history field instead of a geometrical slit. The source implements the initial history expression described in Borden's Appendix A, using ℓ₀ and a history amplitude factor of 1000.

## 3. Governing equations and numerical formulation

Vectors, matrices and higher-order tensors are denoted by bold symbols; scalar fields and parameters remain nonbold.

### Elastodynamics and spectral split

$$
\rho\ddot{\mathbf{u}}=\nabla\cdot\boldsymbol{\sigma}+\mathbf{b},
\qquad
\boldsymbol{\varepsilon}(\mathbf{u})=\frac{1}{2}
\left(\nabla\mathbf{u}+(\nabla\mathbf{u})^T\right).
$$

The displacement is the vector field $\mathbf{u}$, and $\boldsymbol{\varepsilon}$ and $\boldsymbol{\sigma}$ are the small-strain and stress tensors. The Lamé constants are obtained under the plane-strain assumption. The Miehe-style spectral decomposition separates positive and negative principal strains:

$$
\psi^\pm(\boldsymbol{\varepsilon})=
\frac{\lambda}{2}\langle\mathrm{tr}(\boldsymbol{\varepsilon})\rangle_\pm^2+
\mu\sum_{i=1}^{2}\langle\varepsilon_i\rangle_\pm^2,
\qquad
\langle x\rangle_\pm=\frac{x\pm|x|}{2}.
$$

Only the tensile energy is degraded:

$$
g(d)=(1-d)^2+k,
\qquad
\psi_e=g(d)\psi^++\psi^-,
\qquad
\boldsymbol{\sigma}=\frac{\partial\psi_e}{\partial\boldsymbol{\varepsilon}}.
$$

The code evaluates the in-plane principal strains with a small regularization in the eigenvalue radius.

### AT2 phase field

The fracture energy per unit out-of-plane thickness is

$$
\mathcal{E}_f=\int_\Omega\frac{G_c}{2}
\left(\frac{d^2}{\ell}+\ell|\nabla d|^2\right)\,\mathrm{d}\Omega.
$$

A tensile-energy history field promotes irreversibility:

$$
H_{n+1}=\max(H_n,\psi^+(\boldsymbol{\varepsilon}_{n+1})).
$$

The damage weak form corresponds to

$$
-G_c\ell\Delta d+\left(\frac{G_c}{\ell}+2H\right)d=2H
$$

with natural zero normal-gradient boundary conditions. The history-field strategy is used in place of an explicit bound-constrained minimization; no phase-field viscosity is used.

The spatial discretization consists of continuous P1 triangular elements for the two-component displacement and scalar damage fields, and DG0 for the history field. History and damage subproblems use direct linear solvers.

### Explicit Newmark integration

Both files use $\beta=0$, $\gamma=1/2$ (explicit Newmark, equivalent to central differences for constant time steps), rather than implicit Newmark or HHT-alpha. The mechanical mass is row-sum lumped:

$$
\mathbf{u}_{n+1}=\mathbf{u}_n+\Delta t\,\mathbf{v}_n+
\frac{\Delta t^2}{2}\mathbf{a}_n,
$$

$$
\mathbf{M}_L\mathbf{a}_{n+1}=\mathbf{f}_{\mathrm{ext}}-
\mathbf{f}_{\mathrm{int}}(\mathbf{u}_{n+1},d_{n+1}),
$$

$$
\mathbf{v}_{n+1}=\mathbf{v}_n+
\frac{\Delta t}{2}(\mathbf{a}_n+\mathbf{a}_{n+1}).
$$

The staggered algorithm predicts displacement, solves the history and damage subproblems, computes acceleration by componentwise division by the lumped mass, corrects velocity, and records and commits the state. When enabled, AMR occurs before the next time step. Thus the mechanics is explicit, but the damage and history updates are linear solves.

The serial stability calculation uses an undamaged reference stiffness matrix:

$$
\mathbf{K}_{\mathrm{ref}}\boldsymbol{\phi}=
\omega^2\mathbf{M}_L\boldsymbol{\phi},
\qquad
\Delta t_{\mathrm{safe}}=0.8\frac{2}{\omega_{\max}}.
$$

The nominal step is capped at 100 ns and recalculated after refinement; it cannot increase during AMR. The MPI fallback uses a wave-speed estimate; the archived logs report the generalized-eigenvalue method.

## 4. Adaptive mesh refinement

The two solver files differ only in the input mesh filename and the AMR enable flag. The AMR case first refines near the induced crack before starting the analysis.

During propagation, active cells (damage below 0.95) exceeding the 0.25 mm target cell diameter are marked if either:

- cell-interpolated damage is above 0.50; or
- both the positive history increment and tensile energy exceed 50% and 80% of their respective global maxima, within a neighborhood of radius 3ℓ around existing crack seed cells (damage above 0.20).

The algorithm checks every step, marks edges of selected triangles and uses DOLFINx refinement. Displacement, velocity, acceleration, damage and history are transferred via nonmatching interpolation. Boundary tags and operators are rebuilt, acceleration is recomputed, and the explicit stability limit is re-evaluated. Conforming refinement may create cells smaller than the nominal target.

![Saved AMR nodal coordinates at approximately 0, 40 and 80 microseconds](figures/amr_node_distribution.png)

These point plots show actual saved damage-node coordinates. They do not claim to reconstruct the exact adaptive triangle connectivity, which was not saved in the nodal CSV outputs.

## 5. Comparison with Borden et al. (2012)

The historical comparison plots show elastic energy, fracture-energy increase, and crack-tip speed against the reference curves from Figure 10. The reference curves are digitized approximations, not original numerical data from the paper.

| Fixed mesh | Adaptive mesh |
|:---:|:---:|
| ![Fixed mesh Borden comparison](figures/fixed_mesh/Figure_10_Borden_comparison.png) | ![AMR Borden comparison](figures/adaptive_mesh/Figure_10_Borden_comparison.png) |

The overall trends agree qualitatively, with differences in the energy and speed histories. The reported main crack tip is the largest horizontal coordinate on the $d=0.75$ contour (equivalent to $c=0.25$ in Borden's intactness convention). The speed is a finite-difference horizontal velocity, not necessarily the speed along a curved branch. The historical reference-comparison plots use postprocessed velocity; raw scalar histories are retained separately.

The original digitized reference-input CSVs were not supplied in these archives, so the historical comparison figures cannot be regenerated exactly from this repository alone. See [third-party attribution](THIRD_PARTY_NOTICE.md).

### Direct fixed-mesh vs AMR comparison

![Direct comparison of energy histories, branch paths, and saved damage-node counts](figures/fixed_vs_amr_comparison.png)

| Quantity | Fixed mesh | AMR |
|---|---:|---:|
| Input mesh triangles | 163,268 | 2,376 |
| Input mesh nodes | 82,247 | 1,259 |
| Saved nodes at t = 0, after initial refinement/equilibration | 82,247 | 5,342 |
| Saved nodes at t ≈ 80 µs | 82,247 | 15,469 |
| Time increments | 3,191 | 8,196 |
| Initial nominal time step [ns] | 25.078 | 10.066 |
| Final nominal time step [ns] | 25.078 | 9.699 |
| Final elastic energy [J/m] | 0.10499 | 0.09911 |
| Final fracture-energy increase [J/m] | 0.48973 | 0.49015 |
| Final upper tip x [mm] | 99.198 | 99.547 |
| Final lower tip x [mm] | 99.199 | 98.898 |
| Final upper/lower horizontal tip difference [mm] | 0.00045 | 0.64970 |
| Final mirror mismatch in tip y [mm] | 0.00000 | 0.85237 |
| Recorded runtime [min] | 51.32 | 35.10 |

The final AMR snapshot has approximately 81.2% fewer nodes and its final fracture-energy increase differs by about 0.085%. However, AMR requires more time increments because of the smaller stable time step and exhibits less symmetric crack paths. The historical runtimes are descriptive rather than a controlled speed benchmark (hardware and execution conditions are not independently documented). Neither branch is claimed to intersect the right boundary based solely on the final iso-tip coordinates.

Energy is reported per unit out-of-plane thickness. Fracture-energy increase subtracts the initial crack energy. The energy balance residual reported in the summary subtracts the changes in elastic, fracture and kinetic energies from external work; it is not identically zero.

### Archived branch paths

| Fixed mesh | Adaptive mesh |
|:---:|:---:|
| ![Fixed mesh upper and lower crack tips](figures/fixed_mesh/crack_path_upper_lower.png) | ![AMR upper and lower crack tips](figures/adaptive_mesh/crack_path_upper_lower.png) |

## 6. Files and reproduction notes

~~~text
fixed_mesh/
  borden_at2_explicit_adaptive.py
  borden_uniform_symmetric_h250um.msh
  archived_results/
adaptive_mesh/
  borden_at2_explicit_adaptive.py
  borden_branching_initial.msh
  archived_results/
figures/
  fixed_mesh/
  adaptive_mesh/
  fixed_vs_amr_comparison.png
  amr_node_distribution.png
postprocessing/
  plot_archived_comparison.py
  archived_utilities/
summary/
  case_comparison.csv
  snapshot_node_counts.csv
  archive_manifest.csv
README.md
THIRD_PARTY_NOTICE.md
.gitignore
~~~

Both case directories retain the original solver and Gmsh mesh. The archived results contain the original scalar histories, logs, runtime summaries, and resampled simulation series prepared for reference comparison (not the digitized reference input). The adaptive case also retains its historical damage symmetry diagnostic.

Three selected original nodal damage snapshots (approximately 0, 40 and 80 µs) per case are retained as losslessly compressed CSV files. The remaining full nodal history, reconstructed VTU/PVD files, generated intermediate XDMF/HDF5 mesh files and redundant figure formats are omitted. The archive manifest records file provenance and SHA-256 hashes. Keep the full original archives separately.

**Inspect results without running FEniCSx.** The CSV files, including .csv.gz snapshots, can be read with NumPy. Regenerate the two new comparison figures using NumPy and Matplotlib from the repository root:

~~~bash
python postprocessing/plot_archived_comparison.py
~~~

The original utility scripts are retained in postprocessing/archived_utilities for provenance. They preserve historical path assumptions and require additional files to reproduce all old plots. The CSV-to-VTU tool uses Delaunay triangulation, which may differ from the original FE mesh; the symmetry helper has a historical HHT-related filename, but the present solver uses Newmark.

**Historical solver entry points.** Both cases have source and mesh inputs. A compatible DOLFINx/FEniCSx environment with UFL, PETSc/petsc4py, mpi4py, meshio, SciPy and NumPy is needed. Run from the corresponding case folder (shown for fixed mesh):

~~~bash
cd fixed_mesh
python borden_at2_explicit_adaptive.py
~~~

For the adaptive case, use adaptive_mesh/ instead. The solver creates intermediate XDMF/HDF5 mesh files and a new Borden_AT2_explicit_adaptive/ output folder, separate from the curated archived_results/ directory. Exact historical package versions are not established. The solver sources are preserved unchanged and syntax-checked, not re-executed.

## 7. References

1. Hughes, T. J. R. (1987). *The Finite Element Method: Linear Static and Dynamic Finite Element Analysis*. Prentice-Hall, Englewood Cliffs, New Jersey.
2. Borden, M. J., Verhoosel, C. V., Scott, M. A., Hughes, T. J. R., & Landis, C. M. (2012). A phase-field description of dynamic brittle fracture. *Computer Methods in Applied Mechanics and Engineering*, 217–220, 77–95. [https://doi.org/10.1016/j.cma.2012.01.008](https://doi.org/10.1016/j.cma.2012.01.008).
3. Miehe, C., Hofacker, M., & Welschinger, F. (2010). A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. *Computer Methods in Applied Mechanics and Engineering*, 199, 2765–2778. [https://doi.org/10.1016/j.cma.2010.04.011](https://doi.org/10.1016/j.cma.2010.04.011).
