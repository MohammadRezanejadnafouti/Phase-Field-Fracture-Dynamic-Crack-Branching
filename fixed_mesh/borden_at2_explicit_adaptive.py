# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti                                            #
# Dynamic crack branching - Borden et al. (2012) benchmark            #
# AT2 phase-field + history field + explicit Newmark/central difference#
# Plane strain, no mechanical damping, no phase-field viscosity        #
# -------------------------------------------------------------------- #
# This file intentionally keeps the naming/style of Mohammad's two
# source codes wherever possible:
#   1) Miehe_ell_00075_eta_0.py  -> d, H, psi_plus, psi_minus, etc.
#   2) main_exp.py               -> u_old/v_old/a_old, beta/gamma,
#                                    row-sum lumped mass, omega_max,
#                                    dt_critical, stability_safety.
# New pieces are clearly marked as BORDEN / DYNAMIC PHASE-FIELD.
# -------------------------------------------------------------------- #

import os
import gc
import time
from pathlib import Path

import meshio
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from dolfinx import fem, mesh
from dolfinx.io import XDMFFile
from dolfinx.fem import petsc


# ==================================================================== #
# 1. ALL USER-CHANGEABLE INPUTS                                       #
# ==================================================================== #

comm = MPI.COMM_WORLD
rank = comm.rank


def mpi_allreduce_scalar(value, operation):
    """Reduce one scalar without mpi4py's pickle/Comm_dup path."""
    send_buffer = np.asarray([value])
    receive_buffer = np.empty_like(send_buffer)
    comm.Allreduce(send_buffer, receive_buffer, op=operation)
    return receive_buffer[0].item()


def mpi_allgather_float_rows(local_rows, number_columns):
    """Allgather variable-length float rows on the stable world communicator."""
    local_rows = np.ascontiguousarray(
        np.asarray(local_rows, dtype=np.float64).reshape((-1, number_columns))
    )

    local_value_count = np.asarray([local_rows.size], dtype=np.int32)
    value_counts = np.empty(comm.size, dtype=np.int32)
    comm.Allgather(local_value_count, value_counts)

    value_displacements = np.zeros(comm.size, dtype=np.int32)
    if comm.size > 1:
        value_displacements[1:] = np.cumsum(value_counts[:-1], dtype=np.int32)

    gathered_values = np.empty(int(np.sum(value_counts)), dtype=np.float64)
    comm.Allgatherv(
        [local_rows.ravel(), MPI.DOUBLE],
        [gathered_values, value_counts, value_displacements, MPI.DOUBLE],
    )
    return gathered_values.reshape((-1, number_columns))

# ---------- Files / output ----------
mesh_file = "borden_uniform_symmetric_h250um.msh"
output = "Borden_AT2_explicit_adaptive"
output_directory = Path(output)
output_directory.mkdir(parents=True, exist_ok=True)
damage_csv_directory = output_directory / "damage_snapshots_csv"
damage_csv_directory.mkdir(parents=True, exist_ok=True)

# ---------- Borden geometry (SI units: m, s, kg, N, Pa) ----------
length = 0.100
height = 0.040
initial_crack_length = 0.050
initial_crack_y = 0.020

# The Borden crack is NOT a geometric slit.  It is induced through H0.
# Borden notation: ell_0 = 2.5e-4 m.  Miehe/AT2 notation used here:
ell = 5.0e-4                         # m = 2*ell_0
ell_0 = 0.5 * ell                    # 2.5e-4 m

# ---------- Borden material properties ----------
E_value = 32.0e9                     # Pa
nu_value = 0.20
ro_value = 2450.0                    # kg/m^3
Gc = 3.0                             # J/m^2 = N/m

# Borden reports these wave speeds for the benchmark.
vd_reference = 3810.0                # m/s
vs_reference = 2333.0                # m/s
vR_reference = 2125.0                # m/s

# Lamé constants for plane strain / 3-D isotropic constitutive law.
lmbda = E_value * nu_value / ((1.0 + nu_value) * (1.0 - 2.0 * nu_value))
mu = E_value / (2.0 * (1.0 + nu_value))

# ---------- AT2 model ----------
# Borden used k = 0 in the reported calculations.  Explicit mechanics
# does not require a nonsingular global stiffness solve, so zero is usable.
k_residual = 0.0
eta_viscosity = 0.0                  # requested: NO phase-field viscosity

# Borden Appendix A initial induced crack.
# Borden uses c = 1e-3 inside the initial crack and B ~= 1e3.
c_initial_crack = 1.0e-3
B_initial_history = 1.0e3
initial_history_quadrature_degree = 8

# ---------- Dynamic tensile loading ----------
traction_sigma = 1.0e6               # Pa = 1 MPa, applied at t=0 and held
body_force_value = np.array((0.0, 0.0), dtype=PETSc.ScalarType)

# ---------- Explicit Newmark / central difference ----------
beta = 0.0
gamma = 0.5
total_time = 80.0e-6                 # 80 microseconds
stability_safety = 0.80

# Borden Mesh 1 used dt = 1e-7 s with an implicit monolithic scheme.
# Our explicit code treats this only as a USER MAXIMUM; the actual dt is
# reduced automatically if the explicit stability limit is smaller.
dt_user_max = 1.0e-7

# ---------- NO mechanical damping ----------
eta_M_val = 0.0
eta_K_val = 0.0

# ---------- Adaptive mesh ----------
adaptive_mesh = False
adaptive_target_h = 2.5e-4           # requested Borden Mesh 1 scale
adaptive_alpha_history = 0.50
adaptive_damage_threshold = 0.50
adaptive_damage_upper = 0.95
adaptive_energy = 0.80

# Borden's c < 0.8 corresponds to d > 0.2 in our notation.
# What should be considered a crack?
adaptive_crack_seed_threshold = 0.20
# How far around the crack should the area be inspected?
adaptive_crack_neighborhood_radius = 3.0 * ell
# At what step intervals should the inspection be performed?
adaptive_check_every = 1
# During each inspection, how many successive mesh refinements should be applied?
max_refinement_cycles_per_check = 4
# How many times should the initial crack be refined before starting the analysis?
max_initial_refinement_cycles = 8

# ---------- Crack-tip tracking ----------
# Borden measured the crack tip on c = 0.25. Since d = 1-c here:
crack_tip_damage_iso = 0.75

# ---------- CSV output ----------
# Scalar histories are recorded every time step.
# Damage-field snapshots are written every 1 microsecond as CSV so the
# full crack-growth sequence can be reconstructed without ParaView.
damage_snapshot_interval = 1.0e-6
progress_every = 100


# ==================================================================== #
# 2. MESH INPUT (kept close to Mohammad's phase-field code)           #
# ==================================================================== #

def build_dolfinx_mesh_from_msh(mesh_file_name):
    """Read Gmsh v2 triangle mesh through meshio, preserving physical tags."""
    if rank == 0:
        msh = meshio.read(mesh_file_name)

        if "triangle" not in msh.cells_dict:
            raise ValueError("The Borden model requires a 2-D triangular mesh.")

        cells_2d = msh.cells_dict["triangle"]
        domain_data = msh.cell_data_dict["gmsh:physical"]["triangle"]

        meshio.write(
            "borden_model_mesh.xdmf",
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[("triangle", cells_2d)],
                cell_data={"name_to_read": [domain_data]},
            ),
        )

        if "line" not in msh.cells_dict:
            raise ValueError("No line cells were found for boundary facet tags.")

        facet_cells = msh.cells_dict["line"]
        facet_data = msh.cell_data_dict["gmsh:physical"]["line"]

        meshio.write(
            "borden_model_facets.xdmf",
            meshio.Mesh(
                points=msh.points[:, :2],
                cells=[("line", facet_cells)],
                cell_data={"name_to_read": [facet_data]},
            ),
        )

    comm.barrier()

    with XDMFFile(comm, "borden_model_mesh.xdmf", "r") as xdmf:
        domain_local = xdmf.read_mesh(name="Grid")
        cell_tags_local = xdmf.read_meshtags(domain_local, name="Grid")

    domain_local.topology.create_connectivity(
        domain_local.topology.dim - 1,
        domain_local.topology.dim,
    )

    with XDMFFile(comm, "borden_model_facets.xdmf", "r") as xdmf:
        facet_tags_local = xdmf.read_meshtags(domain_local, name="Grid")

    return domain_local, cell_tags_local, facet_tags_local


def create_boundary_meshtags(msh):
    """Rebuild boundary tags geometrically after adaptive refinement."""
    tdim_local = msh.topology.dim
    fdim_local = tdim_local - 1
    msh.topology.create_entities(fdim_local)
    msh.topology.create_connectivity(fdim_local, tdim_local)

    bottom_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[1], 0.0)
    )
    top_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[1], height)
    )
    left_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[0], 0.0)
    )
    right_facets = mesh.locate_entities_boundary(
        msh, fdim_local, lambda x: np.isclose(x[0], length)
    )

    facets = np.hstack((bottom_facets, top_facets, left_facets, right_facets)).astype(np.int32)
    values = np.hstack((
        np.full(bottom_facets.size, 9, dtype=np.int32),
        np.full(top_facets.size, 10, dtype=np.int32),
        np.full(left_facets.size, 12, dtype=np.int32),
        np.full(right_facets.size, 13, dtype=np.int32),
    ))

    order = np.argsort(facets)
    return mesh.meshtags(msh, fdim_local, facets[order], values[order])


domain, cell_tags, facet_tags_from_file = build_dolfinx_mesh_from_msh(mesh_file)
tdim = domain.topology.dim
fdim = tdim - 1
bottom_tag = 9
top_tag = 10
surface_tag = 8
left_tag = 12
right_tag = 13


# ==================================================================== #
# 3. FUNCTION SPACES / STATE VARIABLES                                #
# ==================================================================== #

def create_functionspaces(msh):
    V_u_local = fem.functionspace(msh, ("Lagrange", 1, (2,)))
    V_d_local = fem.functionspace(msh, ("Lagrange", 1))
    V_H_local = fem.functionspace(msh, ("DG", 0))
    return V_u_local, V_d_local, V_H_local


def create_state_functions(V_u_local, V_d_local, V_H_local):
    # Names intentionally follow the two source codes.
    u_old_local = fem.Function(V_u_local, name="u_old")
    v_old_local = fem.Function(V_u_local, name="v_old")
    a_old_local = fem.Function(V_u_local, name="a_old")

    u_new_local = fem.Function(V_u_local, name="u_new")
    v_new_local = fem.Function(V_u_local, name="v_new")
    a_new_local = fem.Function(V_u_local, name="a_new")

    d_local = fem.Function(V_d_local, name="d")
    d_old_local = fem.Function(V_d_local, name="d_old")

    H_local = fem.Function(V_H_local, name="H")
    H_old_local = fem.Function(V_H_local, name="H_old")

    return (
        u_old_local, v_old_local, a_old_local,
        u_new_local, v_new_local, a_new_local,
        d_local, d_old_local, H_local, H_old_local,
    )


V_u, V_d, V_H = create_functionspaces(domain)
(
    u_old, v_old, a_old,
    u_new, v_new, a_new,
    d, d_old, H, H_old,
) = create_state_functions(V_u, V_d, V_H)


# ==================================================================== #
# 4. MATERIAL CONSTANTS AND MIEHE/AT2 ENERGY DEFINITIONS              #
# ==================================================================== #

def create_constants(msh):
    return (
        fem.Constant(msh, PETSc.ScalarType(lmbda)),
        fem.Constant(msh, PETSc.ScalarType(mu)),
        fem.Constant(msh, PETSc.ScalarType(Gc)),
        fem.Constant(msh, PETSc.ScalarType(ell)),
        fem.Constant(msh, PETSc.ScalarType(k_residual)),
        fem.Constant(msh, PETSc.ScalarType(ro_value)),
        fem.Constant(msh, np.array(body_force_value, dtype=PETSc.ScalarType)),
        fem.Constant(msh, np.array((0.0, traction_sigma), dtype=PETSc.ScalarType)),
        fem.Constant(msh, np.array((0.0, -traction_sigma), dtype=PETSc.ScalarType)),
    )


(
    lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
    body_force_c, t_top_c, t_bottom_c,
) = create_constants(domain)


def eps(u):
    return ufl.sym(ufl.grad(u))


def positive(x):
    return ufl.max_value(x, 0.0)


def negative(x):
    return ufl.min_value(x, 0.0)


def psi_plus(u):
    # Same 2-D spectral split structure as Mohammad's Miehe code.
    # With 3-D Lamé constants and epsilon_zz = 0, this is plane strain.
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (
        0.5 * lmbda_c * positive(tr_e) ** 2
        + mu_c * (positive(e1) ** 2 + positive(e2) ** 2)
    )


def psi_minus(u):
    e = eps(u)
    tr_e = ufl.tr(e)
    e00 = e[0, 0]
    e01 = e[0, 1]
    e11 = e[1, 1]
    center = 0.5 * (e00 + e11)
    radius = ufl.sqrt(0.25 * (e00 - e11) ** 2 + e01 ** 2 + 1.0e-16)
    e1 = center + radius
    e2 = center - radius
    return (
        0.5 * lmbda_c * negative(tr_e) ** 2
        + mu_c * (negative(e1) ** 2 + negative(e2) ** 2)
    )


def degradation(d_input):
    return (1.0 - d_input) ** 2 + k_residual_c


def psi_elastic(u_input, d_input):
    return degradation(d_input) * psi_plus(u_input) + psi_minus(u_input)


def sigma_0(u_input):
    """Undamaged plane-strain stress used only for the stability K reference."""
    return (
        lmbda_c * ufl.tr(eps(u_input)) * ufl.Identity(2)
        + 2.0 * mu_c * eps(u_input)
    )


# ==================================================================== #
# 5. BORDEN INITIAL CRACK THROUGH THE HISTORY FIELD H0                #
# ==================================================================== #

def project_borden_initial_history(msh, V_H_local, H_old_local):
    """
    Borden Appendix A, Eq. (104):
        H0 = B * Gc/(4 ell_0) * (1 - distance/ell_0), distance <= ell_0
             0,                                              otherwise
    The crack line is x in [0, a0], y = y0.  There is no geometric slit.
    """
    x = ufl.SpatialCoordinate(msh)
    dx_beyond_tip = ufl.max_value(x[0] - initial_crack_length, 0.0)
    dy_to_crack = x[1] - initial_crack_y
    distance_to_segment = ufl.sqrt(dx_beyond_tip ** 2 + dy_to_crack ** 2)

    H0_expr = ufl.conditional(
        ufl.le(distance_to_segment, ell_0),
        B_initial_history * Gc / (4.0 * ell_0)
        * (1.0 - distance_to_segment / ell_0),
        0.0,
    )

    H_trial_local = ufl.TrialFunction(V_H_local)
    H_test_local = ufl.TestFunction(V_H_local)
    dx_H0 = ufl.Measure(
        "dx",
        domain=msh,
        metadata={"quadrature_degree": initial_history_quadrature_degree},
    )

    a_H0 = H_test_local * H_trial_local * dx_H0
    L_H0 = H_test_local * H0_expr * dx_H0

    problem_H0 = petsc.LinearProblem(
        a_H0,
        L_H0,
        bcs=[],
        u=H_old_local,
        petsc_options_prefix="initial_history",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )
    problem_H0.solve()
    H_old_local.x.scatter_forward()


# ==================================================================== #
# 6. VARIATIONAL FORMS + EXPLICIT OPERATORS                            #
# ==================================================================== #

def create_model_operators(
    msh, facet_tags_local,
    V_u_local, V_d_local, V_H_local,
    u_old_local, v_old_local, a_old_local,
    u_new_local, v_new_local, a_new_local,
    d_local, d_old_local, H_local, H_old_local,
):
    """Build forms/solvers/vectors for the current mesh."""

    dx_local = ufl.Measure("dx", domain=msh)
    ds_local = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags_local)

    # ----- Trials/tests -----
    u_trial_local = ufl.TrialFunction(V_u_local)
    w_test_local = ufl.TestFunction(V_u_local)
    d_trial_local = ufl.TrialFunction(V_d_local)
    d_test_local = ufl.TestFunction(V_d_local)
    H_trial_local = ufl.TrialFunction(V_H_local)
    H_test_local = ufl.TestFunction(V_H_local)

    # ----- History field: H = max(H_old, psi_plus(u_new)) -----
    H_expr = ufl.max_value(H_old_local, psi_plus(u_new_local))
    a_H = H_test_local * H_trial_local * dx_local
    L_H = H_test_local * H_expr * dx_local

    problem_H_local = petsc.LinearProblem(
        a_H,
        L_H,
        bcs=[],
        u=H_local,
        petsc_options_prefix="history",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )

    # ----- AT2 phase field, NO viscosity -----
    a_d = (
        Gc_c * (
            d_test_local * d_trial_local / ell_c
            + ell_c * ufl.inner(ufl.grad(d_test_local), ufl.grad(d_trial_local))
        )
        + 2.0 * H_local * d_test_local * d_trial_local
    ) * dx_local

    L_d = (2.0 * d_test_local * H_local) * dx_local

    problem_d_local = petsc.LinearProblem(
        a_d,
        L_d,
        bcs=[],
        u=d_local,
        petsc_options_prefix="phasefield",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )

    # ----- Row-sum lumped mass (from main_exp.py) -----
    mass_form = fem.form(ro_c * ufl.dot(w_test_local, u_trial_local) * dx_local)
    M = fem.petsc.assemble_matrix(mass_form)
    M.assemble()
    m_lumped_local = M.createVecLeft()
    M.getRowSum(m_lumped_local)
    M.destroy()

    if np.min(np.real(m_lumped_local.array)) <= 0.0:
        raise ValueError("Row-sum lumping produced a non-positive mass entry.")

    # ----- Undamaged linear K only for explicit stability estimation -----
    K_reference_form = fem.form(
        ufl.inner(eps(w_test_local), sigma_0(u_trial_local)) * dx_local
    )
    K_reference = fem.petsc.assemble_matrix(K_reference_form)
    K_reference.assemble()

    # ----- Constant step traction from t=0 -----
    force_form = fem.form(
        ufl.dot(w_test_local, body_force_c) * dx_local
        + ufl.dot(w_test_local, t_top_c) * ds_local(top_tag)
        + ufl.dot(w_test_local, t_bottom_c) * ds_local(bottom_tag)
    )
    F_ext_local = fem.petsc.assemble_vector(force_form)
    F_ext_local.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )

    # ----- Nonlinear damaged internal-force vector -----
    Pi_internal = psi_elastic(u_new_local, d_local) * dx_local
    R_internal = ufl.derivative(Pi_internal, u_new_local, w_test_local)
    internal_force_form = fem.form(R_internal)

    # ----- Scalar output forms -----
    elastic_energy_form = fem.form(psi_elastic(u_new_local, d_local) * dx_local)
    fracture_energy_form = fem.form(
        0.5 * Gc_c * (
            d_local ** 2 / ell_c
            + ell_c * ufl.inner(ufl.grad(d_local), ufl.grad(d_local))
        ) * dx_local
    )
    kinetic_energy_form = fem.form(
        0.5 * ro_c * ufl.dot(v_new_local, v_new_local) * dx_local
    )
    top_uy_integral_form = fem.form(u_new_local[1] * ds_local(top_tag))
    bottom_uy_integral_form = fem.form(u_new_local[1] * ds_local(bottom_tag))
    external_work_form = fem.form(
        ufl.dot(t_top_c, u_new_local) * ds_local(top_tag)
        + ufl.dot(t_bottom_c, u_new_local) * ds_local(bottom_tag)
    )

    return {
        "dx": dx_local,
        "ds": ds_local,
        "problem_H": problem_H_local,
        "problem_d": problem_d_local,
        "m_lumped": m_lumped_local,
        "K_reference": K_reference,
        "F_ext": F_ext_local,
        "internal_force_form": internal_force_form,
        "elastic_energy_form": elastic_energy_form,
        "fracture_energy_form": fracture_energy_form,
        "kinetic_energy_form": kinetic_energy_form,
        "top_uy_integral_form": top_uy_integral_form,
        "bottom_uy_integral_form": bottom_uy_integral_form,
        "external_work_form": external_work_form,
    }


def release_model_operators(operators_local):
    """Release resources attached to a mesh that has just been replaced."""
    if not operators_local:
        return

    # These PETSc objects are created explicitly by this script and therefore
    # are safe to destroy explicitly.  LinearProblem releases its own internal
    # KSP/Mat/Vec objects when its references are dropped below.
    for object_key in ("m_lumped", "K_reference", "F_ext"):
        petsc_object = operators_local.get(object_key)
        if petsc_object is not None:
            try:
                petsc_object.destroy()
            except PETSc.Error:
                pass

    operators_local.clear()
    gc.collect()


def assemble_internal_force(operators):
    f_int = fem.petsc.assemble_vector(operators["internal_force_form"])
    f_int.ghostUpdate(
        addv=PETSc.InsertMode.ADD_VALUES,
        mode=PETSc.ScatterMode.REVERSE,
    )
    return f_int


def assemble_global_scalar(form):
    local_value = fem.assemble_scalar(form)
    return float(
        mpi_allreduce_scalar(float(np.real(local_value)), MPI.SUM)
    )


def explicit_stability_limit(msh, K_reference, m_lumped_local):
    """
    Keep the exact eigenvalue logic from main_exp.py in serial.
    In MPI, fall back to a conservative wave-speed CFL estimate because
    SciPy eigsh is not a distributed eigensolver.
    """
    local_cells = np.arange(
        msh.topology.index_map(msh.topology.dim).size_local,
        dtype=np.int32,
    )
    local_hmin = float(np.min(msh.h(msh.topology.dim, local_cells))) if local_cells.size else np.inf
    global_hmin = float(mpi_allreduce_scalar(local_hmin, MPI.MIN))

    if comm.size == 1:
        row_offsets, column_indices, stiffness_values = K_reference.getValuesCSR()
        K_scipy = csr_matrix(
            (stiffness_values, column_indices, row_offsets),
            shape=K_reference.getSize(),
        )
        m_values = np.asarray(np.real(m_lumped_local.array), dtype=float)
        D_inverse_sqrt = diags(1.0 / np.sqrt(m_values))
        dynamic_matrix = D_inverse_sqrt @ K_scipy @ D_inverse_sqrt
        dynamic_matrix = 0.5 * (dynamic_matrix + dynamic_matrix.getH())
        lambda_max = float(np.real(eigsh(
            dynamic_matrix,
            k=1,
            which="LA",
            return_eigenvectors=False,
            tol=1.0e-8,
        )[0]))
        omega_max = np.sqrt(lambda_max)
        dt_critical = 2.0 / omega_max
        stable_dt_limit = stability_safety * dt_critical
        stability_method = "generalized_eigenvalue"
    else:
        # Conservative explicit estimate based on the fastest reported Borden wave.
        dt_critical = global_hmin / vd_reference
        stable_dt_limit = stability_safety * dt_critical
        omega_max = 2.0 / dt_critical
        lambda_max = omega_max ** 2
        stability_method = "MPI_wave_speed_CFL"

    return lambda_max, omega_max, dt_critical, stable_dt_limit, global_hmin, stability_method


# ==================================================================== #
# 7. ADAPTIVE MESH HELPERS (based on Mohammad's existing functions)   #
# ==================================================================== #

def create_DG0(expression, V0, name):
    """Interpolate into the existing DG0 history space."""
    result = fem.Function(V0, name=name)
    expression_DG0 = fem.Expression(expression, V0.element.interpolation_points)
    result.interpolate(expression_DG0)
    result.x.scatter_forward()
    return result


def mark_cells_for_refinement(msh, u_input, d_input, H_input, H_previous=None):
    tdim_local = msh.topology.dim
    number_local_cells = msh.topology.index_map(tdim_local).size_local
    local_cells = np.arange(number_local_cells, dtype=np.int32)

    # H already lives in a DG0 space on this mesh.  Reusing that space keeps
    # the numerical interpolation identical while avoiding two new IndexMaps
    # and their MPI communicators at every adaptive check.
    V0 = H_input.function_space

    d_cell = create_DG0(d_input, V0, "damage_cell")
    damage_cell_local = np.real(d_cell.x.array[:number_local_cells])

    energy_cell = create_DG0(psi_plus(u_input), V0, "positive_energy")
    energy_cell_local = np.real(energy_cell.x.array[:number_local_cells])

    local_max_energy = float(np.max(energy_cell_local)) if energy_cell_local.size else 0.0
    global_max_energy = float(
        mpi_allreduce_scalar(local_max_energy, MPI.MAX)
    )
    energy_marker = np.zeros(number_local_cells, dtype=bool)
    if global_max_energy > 0.0:
        energy_marker = energy_cell_local > adaptive_energy * global_max_energy

    history_marker = np.zeros(number_local_cells, dtype=bool)
    if H_previous is not None:
        history_increment = np.maximum(
            np.real(H_input.x.array[:number_local_cells])
            - np.real(H_previous.x.array[:number_local_cells]),
            0.0,
        )
        local_max_history_increment = (
            float(np.max(history_increment)) if history_increment.size else 0.0
        )
        global_max_history_increment = float(
            mpi_allreduce_scalar(local_max_history_increment, MPI.MAX)
        )
        if global_max_history_increment > 0.0:
            history_marker = (
                history_increment
                > adaptive_alpha_history * global_max_history_increment
            )

    active_damage_zone = damage_cell_local < adaptive_damage_upper
    damage_marker = (
        (damage_cell_local > adaptive_damage_threshold)
        & active_damage_zone
    )

    # -------------------------------------------------------------- #
    # Keep the ORIGINAL refinement logic, but localize ONLY the
    # predictive (history & energy) part to the neighborhood of the
    # existing phase-field crack.
    #
    # damage_marker remains completely unchanged and unrestricted.
    # -------------------------------------------------------------- #

    predictive_marker = history_marker & energy_marker

    crack_seed_marker = (
        damage_cell_local > adaptive_crack_seed_threshold
    )

    cell_midpoints = mesh.compute_midpoints(
        msh,
        tdim_local,
        local_cells,
    )

    local_crack_seed_centroids = cell_midpoints[
        crack_seed_marker
    ]

    global_crack_seed_centroids = mpi_allgather_float_rows(
        local_crack_seed_centroids,
        cell_midpoints.shape[1],
    )

    near_existing_crack = np.zeros(
        number_local_cells,
        dtype=bool,
    )

    if global_crack_seed_centroids.size:
        crack_tree = cKDTree(
            global_crack_seed_centroids
        )

        nearest_crack_distance, _ = crack_tree.query(
            cell_midpoints,
            k=1,
        )

        near_existing_crack = (
            nearest_crack_distance
            <= adaptive_crack_neighborhood_radius
        )

    predictive_marker &= near_existing_crack

    marker = (
        damage_marker
        | predictive_marker
    ) & active_damage_zone

    cell_size = msh.h(tdim_local, local_cells)
    size_condition = cell_size > adaptive_target_h * (1.0 + 1.0e-12)
    marker &= size_condition

    return local_cells[marker]


def refine_marked_cells(msh, marked_cells):
    tdim_local = msh.topology.dim
    edge_dim = 1
    msh.topology.create_entities(edge_dim)
    msh.topology.create_connectivity(tdim_local, edge_dim)
    marked_edges = mesh.compute_incident_entities(
        msh.topology,
        np.asarray(marked_cells, dtype=np.int32),
        tdim_local,
        edge_dim,
    )
    marked_edges = np.unique(marked_edges).astype(np.int32)
    new_msh, _, _ = mesh.refine(msh, marked_edges)
    return new_msh


def transfer_field_to_new_mesh(old_field, new_space):
    new_field = fem.Function(new_space, name=old_field.name)
    new_msh = new_space.mesh
    tdim_local = new_msh.topology.dim
    new_cell_map = new_msh.topology.index_map(tdim_local)
    number_new_cells = new_cell_map.size_local + new_cell_map.num_ghosts
    new_cells = np.arange(number_new_cells, dtype=np.int32)
    interpolation_data = fem.create_interpolation_data(
        new_space,
        old_field.function_space,
        new_cells,
        padding=1.0e-12,
    )
    new_field.interpolate_nonmatching(
        old_field,
        new_cells,
        interpolation_data=interpolation_data,
    )
    new_field.x.scatter_forward()
    return new_field


# ==================================================================== #
# 8. CSV OUTPUT / CRACK-TIP TRACKING                                  #
# ==================================================================== #

def save_damage_snapshot_csv(current_time, msh, V_d_local, d_input):
    """Save x,y,d,c at owned P1 dofs; one CSV per snapshot time."""
    number_owned = V_d_local.dofmap.index_map.size_local
    coords = V_d_local.tabulate_dof_coordinates()[:number_owned, :2]
    dvals = np.real(d_input.x.array[:number_owned])
    local_data = np.column_stack((coords[:, 0], coords[:, 1], dvals, 1.0 - dvals))
    gathered = comm.gather(local_data, root=0)

    if rank == 0:
        all_data = np.vstack(gathered) if gathered else np.empty((0, 4))
        order = np.lexsort((all_data[:, 1], all_data[:, 0])) if all_data.size else []
        if all_data.size:
            all_data = all_data[order]
        time_us = current_time * 1.0e6
        file_name = damage_csv_directory / f"damage_{time_us:09.3f}us.csv"
        np.savetxt(
            file_name,
            all_data,
            delimiter=",",
            header="x_m,y_m,d,c",
            comments="",
            fmt="%.16e",
        )


def crack_tip_from_iso(msh, V_d_local, d_input, threshold):
    """
    Approximate the P1 iso-curve d=threshold by edge interpolation.
    Borden used c=0.25, i.e. d=0.75 here.  The reported main tip is
    the maximum x-coordinate of that iso-curve.  Upper/lower candidates
    are also returned for branch visualization.
    """
    tdim_local = msh.topology.dim
    number_local_cells = msh.topology.index_map(tdim_local).size_local
    dof_coords = V_d_local.tabulate_dof_coordinates()[:, :2]
    dvals = np.real(d_input.x.array)
    points = []

    for cell in range(number_local_cells):
        cell_dofs = V_d_local.dofmap.cell_dofs(cell)
        if len(cell_dofs) != 3:
            continue
        vals = dvals[cell_dofs]
        xyz = dof_coords[cell_dofs]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            vi = vals[i] - threshold
            vj = vals[j] - threshold
            if vi == 0.0:
                points.append(xyz[i].copy())
            if vi * vj < 0.0:
                alpha = (threshold - vals[i]) / (vals[j] - vals[i])
                p = xyz[i] + alpha * (xyz[j] - xyz[i])
                points.append(p)

    local_points = np.asarray(points, dtype=float).reshape((-1, 2)) if points else np.empty((0, 2))
    gathered = comm.gather(local_points, root=0)

    result = None
    if rank == 0:
        all_points = np.vstack(gathered) if gathered else np.empty((0, 2))
        # Ignore the diffuse contour behind the original crack tip when choosing
        # the propagating tip, but keep a small tolerance at the initial state.
        if all_points.size:
            eligible = all_points[all_points[:, 0] >= initial_crack_length - 2.0 * ell]
        else:
            eligible = all_points

        if eligible.size == 0:
            result = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        else:
            max_x = float(np.max(eligible[:, 0]))
            near = eligible[np.abs(eligible[:, 0] - max_x) <= adaptive_target_h]
            tip_y = float(np.mean(near[:, 1])) if near.size else initial_crack_y

            upper = eligible[eligible[:, 1] >= initial_crack_y]
            lower = eligible[eligible[:, 1] <= initial_crack_y]

            if upper.size:
                iu = int(np.argmax(upper[:, 0]))
                upper_x, upper_y = map(float, upper[iu])
            else:
                upper_x = upper_y = np.nan

            if lower.size:
                il = int(np.argmax(lower[:, 0]))
                lower_x, lower_y = map(float, lower[il])
            else:
                lower_x = lower_y = np.nan

            result = (max_x, tip_y, upper_x, upper_y, lower_x, lower_y)

    return comm.bcast(result, root=0)


def current_global_outputs(operators, current_time, dt_value, previous_tip_x):
    Ee = assemble_global_scalar(operators["elastic_energy_form"])
    Ed = assemble_global_scalar(operators["fracture_energy_form"])
    Ek = assemble_global_scalar(operators["kinetic_energy_form"])
    Wext = assemble_global_scalar(operators["external_work_form"])

    top_int = assemble_global_scalar(operators["top_uy_integral_form"])
    bottom_int = assemble_global_scalar(operators["bottom_uy_integral_form"])
    top_average_uy = top_int / length
    bottom_average_uy = bottom_int / length
    opening_displacement = top_average_uy - bottom_average_uy

    # Force per unit out-of-plane thickness [N/m].
    applied_force_per_thickness = traction_sigma * length

    (
        tip_x, tip_y,
        upper_tip_x, upper_tip_y,
        lower_tip_x, lower_tip_y,
    ) = crack_tip_from_iso(domain, V_d, d, crack_tip_damage_iso)

    if np.isfinite(tip_x) and np.isfinite(previous_tip_x) and dt_value > 0.0:
        crack_tip_velocity = (tip_x - previous_tip_x) / dt_value
    else:
        crack_tip_velocity = 0.0

    return {
        "time": current_time,
        "dt": dt_value,
        "elastic_energy": Ee,
        "fracture_energy": Ed,
        "kinetic_energy": Ek,
        "external_work": Wext,
        "opening_displacement": opening_displacement,
        "applied_force_per_thickness": applied_force_per_thickness,
        "tip_x": tip_x,
        "tip_y": tip_y,
        "upper_tip_x": upper_tip_x,
        "upper_tip_y": upper_tip_y,
        "lower_tip_x": lower_tip_x,
        "lower_tip_y": lower_tip_y,
        "crack_tip_velocity": crack_tip_velocity,
    }


# ==================================================================== #
# 9. INITIAL CRACK EQUILIBRATION + OPTIONAL INITIAL ADAPTIVITY        #
# ==================================================================== #

facet_tags = create_boundary_meshtags(domain)
operators = create_model_operators(
    domain, facet_tags,
    V_u, V_d, V_H,
    u_old, v_old, a_old,
    u_new, v_new, a_new,
    d, d_old, H, H_old,
)

# Start from zero mechanical state.
for fn in (u_old, v_old, a_old, u_new, v_new, a_new):
    fn.x.array[:] = 0.0
    fn.x.scatter_forward()

# Borden induced pre-crack: H0 -> solve AT2 phase field.
project_borden_initial_history(domain, V_H, H_old)
H.x.array[:] = H_old.x.array
H.x.scatter_forward()
operators["problem_d"].solve()
d.x.scatter_forward()
d_old.x.array[:] = d.x.array
d_old.x.scatter_forward()

# Resolve the initial diffuse crack adaptively before t=0 dynamics.
if adaptive_mesh:
    for initial_cycle in range(max_initial_refinement_cycles):
        marked_cells = mark_cells_for_refinement(domain, u_old, d_old, H_old, None)
        number_marked_global = int(
            mpi_allreduce_scalar(marked_cells.size, MPI.SUM)
        )
        if number_marked_global == 0:
            break

        old_domain = domain
        old_operators = operators
        new_domain = refine_marked_cells(domain, marked_cells)
        V_u_new, V_d_new, V_H_new = create_functionspaces(new_domain)

        # Mechanical state is zero initially.  Re-create it exactly on new mesh.
        (
            u_old_new, v_old_new, a_old_new,
            u_new_new, v_new_new, a_new_new,
            d_new, d_old_new, H_new, H_old_new,
        ) = create_state_functions(V_u_new, V_d_new, V_H_new)

        # Rebind mesh-dependent constants before constructing UFL forms.
        domain = new_domain
        V_u, V_d, V_H = V_u_new, V_d_new, V_H_new
        (
            u_old, v_old, a_old,
            u_new, v_new, a_new,
            d, d_old, H, H_old,
        ) = (
            u_old_new, v_old_new, a_old_new,
            u_new_new, v_new_new, a_new_new,
            d_new, d_old_new, H_new, H_old_new,
        )

        (
            lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
            body_force_c, t_top_c, t_bottom_c,
        ) = create_constants(domain)

        facet_tags = create_boundary_meshtags(domain)
        operators = create_model_operators(
            domain, facet_tags,
            V_u, V_d, V_H,
            u_old, v_old, a_old,
            u_new, v_new, a_new,
            d, d_old, H, H_old,
        )

        project_borden_initial_history(domain, V_H, H_old)
        H.x.array[:] = H_old.x.array
        H.x.scatter_forward()
        operators["problem_d"].solve()
        d.x.scatter_forward()
        d_old.x.array[:] = d.x.array
        d_old.x.scatter_forward()

        if rank == 0:
            print(
                f"initial adaptive cycle {initial_cycle + 1}: "
                f"marked_cells={number_marked_global}",
                flush=True,
            )

        release_model_operators(old_operators)
        del old_operators, old_domain
        gc.collect()


# ==================================================================== #
# 10. INITIAL EXPLICIT STABILITY / ACCELERATION                       #
# ==================================================================== #

(
    lambda_max, omega_max, dt_critical, stable_dt_limit,
    current_hmin, stability_method,
) = explicit_stability_limit(domain, operators["K_reference"], operators["m_lumped"])

dt_value = min(dt_user_max, stable_dt_limit)

if rank == 0:
    print("Borden AT2 explicit model")
    print("lambda =", lmbda)
    print("mu =", mu)
    print("ell =", ell)
    print("adaptive target h =", adaptive_target_h)
    print("stability method =", stability_method)
    print("omega_max =", omega_max)
    print("critical time step =", dt_critical)
    print("safe time-step limit =", stable_dt_limit)
    print("selected initial time step =", dt_value)
    print("current h_min =", current_hmin)

# Put current initial state into the 'new' functions because output forms use them.
u_new.x.array[:] = u_old.x.array
v_new.x.array[:] = v_old.x.array
d.x.array[:] = d_old.x.array
H.x.array[:] = H_old.x.array
for fn in (u_new, v_new, d, H):
    fn.x.scatter_forward()

# Initial acceleration: M_L a0 = F_ext - f_int(u0,d0)
f_int = assemble_internal_force(operators)
rhs = operators["F_ext"].copy()
rhs.axpy(-1.0, f_int)
a_old.x.petsc_vec.pointwiseDivide(rhs, operators["m_lumped"])
a_old.x.scatter_forward()
f_int.destroy()
rhs.destroy()


# ==================================================================== #
# 11. TIME LOOP: EXPLICIT MECHANICS + HISTORY + AT2 PHASE FIELD       #
# ==================================================================== #

program_start = time.perf_counter()

results = []
current_time = 0.0
step = 0
next_snapshot_time = 0.0
previous_tip_x = np.nan
initial_fracture_energy = None

# Initial output at t=0.
initial_out = current_global_outputs(operators, current_time, 0.0, previous_tip_x)
initial_fracture_energy = initial_out["fracture_energy"]
initial_out["fracture_energy_increment"] = 0.0
results.append(initial_out)
previous_tip_x = initial_out["tip_x"]
save_damage_snapshot_csv(current_time, domain, V_d, d)
next_snapshot_time += damage_snapshot_interval

while current_time < total_time - 1.0e-16:
    step += 1
    dt_step = min(dt_value, total_time - current_time)

    # -------------------------------------------------------------- #
    # A. Explicit Newmark predictor (from main_exp.py, beta=0)       #
    # -------------------------------------------------------------- #
    u_new.x.array[:] = (
        u_old.x.array
        + dt_step * v_old.x.array
        + 0.5 * dt_step ** 2 * a_old.x.array
    )
    u_new.x.scatter_forward()

    # -------------------------------------------------------------- #
    # B. History field from the UPDATED displacement                 #
    # -------------------------------------------------------------- #
    operators["problem_H"].solve()
    H.x.scatter_forward()

    # -------------------------------------------------------------- #
    # C. AT2 phase-field solve, no viscosity                         #
    # -------------------------------------------------------------- #
    operators["problem_d"].solve()
    d.x.scatter_forward()

    # -------------------------------------------------------------- #
    # D. Explicit mechanical acceleration, NO damping                #
    #    M_L a_{n+1} = F_ext - f_int(u_{n+1}, d_{n+1})             #
    # -------------------------------------------------------------- #
    f_int = assemble_internal_force(operators)
    rhs = operators["F_ext"].copy()
    rhs.axpy(-1.0, f_int)
    a_new.x.petsc_vec.pointwiseDivide(rhs, operators["m_lumped"])
    a_new.x.scatter_forward()

    # -------------------------------------------------------------- #
    # E. Explicit Newmark velocity update, gamma=1/2                 #
    # -------------------------------------------------------------- #
    v_new.x.array[:] = (
        v_old.x.array
        + dt_step * ((1.0 - gamma) * a_old.x.array + gamma * a_new.x.array)
    )
    v_new.x.scatter_forward()

    current_time += dt_step

    # -------------------------------------------------------------- #
    # F. Scalar results for direct Borden comparison                 #
    # -------------------------------------------------------------- #
    out = current_global_outputs(operators, current_time, dt_step, previous_tip_x)
    out["fracture_energy_increment"] = out["fracture_energy"] - initial_fracture_energy
    results.append(out)
    previous_tip_x = out["tip_x"]

    # Full crack-growth snapshots in CSV, not only at 80 us.
    while current_time + 0.5 * dt_step >= next_snapshot_time and next_snapshot_time <= total_time + 1e-16:
        save_damage_snapshot_csv(current_time, domain, V_d, d)
        next_snapshot_time += damage_snapshot_interval

    # -------------------------------------------------------------- #
    # G. Decide adaptive refinement BEFORE overwriting H_old         #
    # -------------------------------------------------------------- #
    marked_cells = np.empty(0, dtype=np.int32)
    if adaptive_mesh and step % adaptive_check_every == 0:
        marked_cells = mark_cells_for_refinement(domain, u_new, d, H, H_old)

    # -------------------------------------------------------------- #
    # H. Store current state for next time step                      #
    # -------------------------------------------------------------- #
    u_old.x.array[:] = u_new.x.array
    v_old.x.array[:] = v_new.x.array
    a_old.x.array[:] = a_new.x.array
    d_old.x.array[:] = d.x.array
    H_old.x.array[:] = H.x.array
    for fn in (u_old, v_old, a_old, d_old, H_old):
        fn.x.scatter_forward()

    f_int.destroy()
    rhs.destroy()

    # -------------------------------------------------------------- #
    # I. Adaptive refinement and state transfer                      #
    # -------------------------------------------------------------- #
    if adaptive_mesh and step % adaptive_check_every == 0:
        for refine_cycle in range(max_refinement_cycles_per_check):
            number_marked_global = int(
                mpi_allreduce_scalar(marked_cells.size, MPI.SUM)
            )
            if number_marked_global == 0:
                break

            old_domain = domain
            old_operators = operators
            new_domain = refine_marked_cells(domain, marked_cells)
            new_V_u, new_V_d, new_V_H = create_functionspaces(new_domain)

            # Transfer the latest time-n+1 state to the refined mesh.
            new_u_old = transfer_field_to_new_mesh(u_old, new_V_u)
            new_v_old = transfer_field_to_new_mesh(v_old, new_V_u)
            new_a_old = transfer_field_to_new_mesh(a_old, new_V_u)
            new_d_old = transfer_field_to_new_mesh(d_old, new_V_d)
            new_H_old = transfer_field_to_new_mesh(H_old, new_V_H)

            # Fresh current-step buffers on the new mesh.
            new_u_new = fem.Function(new_V_u, name="u_new")
            new_v_new = fem.Function(new_V_u, name="v_new")
            new_a_new = fem.Function(new_V_u, name="a_new")
            new_d = fem.Function(new_V_d, name="d")
            new_H = fem.Function(new_V_H, name="H")

            domain = new_domain
            V_u, V_d, V_H = new_V_u, new_V_d, new_V_H
            u_old, v_old, a_old = new_u_old, new_v_old, new_a_old
            u_new, v_new, a_new = new_u_new, new_v_new, new_a_new
            d_old, H_old = new_d_old, new_H_old
            d, H = new_d, new_H

            (
                lmbda_c, mu_c, Gc_c, ell_c, k_residual_c, ro_c,
                body_force_c, t_top_c, t_bottom_c,
            ) = create_constants(domain)

            facet_tags = create_boundary_meshtags(domain)
            operators = create_model_operators(
                domain, facet_tags,
                V_u, V_d, V_H,
                u_old, v_old, a_old,
                u_new, v_new, a_new,
                d, d_old, H, H_old,
            )

            # Put current state into current buffers for consistent forms.
            u_new.x.array[:] = u_old.x.array
            v_new.x.array[:] = v_old.x.array
            d.x.array[:] = d_old.x.array
            H.x.array[:] = H_old.x.array
            for fn in (u_new, v_new, d, H):
                fn.x.scatter_forward()

            # Recompute acceleration on the new mesh to restore dynamic balance.
            f_int_refined = assemble_internal_force(operators)
            rhs_refined = operators["F_ext"].copy()
            rhs_refined.axpy(-1.0, f_int_refined)
            a_old.x.petsc_vec.pointwiseDivide(rhs_refined, operators["m_lumped"])
            a_old.x.scatter_forward()
            f_int_refined.destroy()
            rhs_refined.destroy()

            # Re-evaluate explicit stability after every topology change.
            (
                lambda_max, omega_max, dt_critical, stable_dt_limit,
                current_hmin, stability_method,
            ) = explicit_stability_limit(
                domain, operators["K_reference"], operators["m_lumped"]
            )
            dt_value = min(dt_value, dt_user_max, stable_dt_limit)

            if rank == 0:
                print(
                    f"adaptive: step={step}, cycle={refine_cycle + 1}, "
                    f"marked={number_marked_global}, hmin={current_hmin:.6e}, "
                    f"new_dt={dt_value:.6e}",
                    flush=True,
                )

            # Continue refining current active process zone if necessary.
            marked_cells = mark_cells_for_refinement(domain, u_old, d_old, H_old, None)

            release_model_operators(old_operators)
            del old_operators, old_domain
            gc.collect()

    if rank == 0 and step % progress_every == 0:
        print(
            f"step={step:6d}, time={current_time*1e6:9.4f} us, "
            f"dt={dt_step:.3e} s, tip_x={out['tip_x']:.6e} m, "
            f"vtip={out['crack_tip_velocity']:.3f} m/s, "
            f"Ee={out['elastic_energy']:.6e} J/m, "
            f"Ed_inc={out['fracture_energy_increment']:.6e} J/m",
            flush=True,
        )


# ==================================================================== #
# 12. SAVE ALL REQUESTED SCALAR OUTPUTS AS CSV                        #
# ==================================================================== #

if rank == 0:
    keys = [
        "time", "dt",
        "elastic_energy", "fracture_energy", "fracture_energy_increment",
        "kinetic_energy", "external_work",
        "opening_displacement", "applied_force_per_thickness",
        "tip_x", "tip_y",
        "upper_tip_x", "upper_tip_y",
        "lower_tip_x", "lower_tip_y",
        "crack_tip_velocity",
    ]

    results_table = np.array([[row[k] for k in keys] for row in results], dtype=float)
    np.savetxt(
        output_directory / "global_results.csv",
        results_table,
        delimiter=",",
        header=",".join(keys),
        comments="",
        fmt="%.16e",
    )

    # Separate CSVs make comparison/post-processing easier.
    energy_columns = [0, 2, 3, 4, 5, 6]
    np.savetxt(
        output_directory / "energy_history.csv",
        results_table[:, energy_columns],
        delimiter=",",
        header="time_s,elastic_energy_J_per_m,fracture_energy_J_per_m,fracture_energy_increment_J_per_m,kinetic_energy_J_per_m,external_work_J_per_m",
        comments="",
        fmt="%.16e",
    )

    crack_columns = [0, 9, 10, 11, 12, 13, 14, 15]
    np.savetxt(
        output_directory / "crack_tip_history.csv",
        results_table[:, crack_columns],
        delimiter=",",
        header="time_s,tip_x_m,tip_y_m,upper_tip_x_m,upper_tip_y_m,lower_tip_x_m,lower_tip_y_m,vtip_m_per_s",
        comments="",
        fmt="%.16e",
    )

    force_columns = [0, 7, 8]
    np.savetxt(
        output_directory / "force_displacement.csv",
        results_table[:, force_columns],
        delimiter=",",
        header="time_s,opening_displacement_m,applied_force_per_unit_thickness_N_per_m",
        comments="",
        fmt="%.16e",
    )

    runtime = time.perf_counter() - program_start
    runtime_table = np.array([[
        runtime,
        step,
        dt_value,
        dt_critical,
        stable_dt_limit,
        omega_max,
        current_hmin,
        ell,
        adaptive_target_h,
    ]], dtype=float)
    np.savetxt(
        output_directory / "runtime_summary.csv",
        runtime_table,
        delimiter=",",
        header="runtime_s,number_of_steps,final_dt_s,dt_critical_s,stable_dt_limit_s,omega_max_rad_per_s,hmin_m,ell_m,adaptive_target_h_m",
        comments="",
        fmt="%.16e",
    )

    print("Simulation finished.")
    print("Results directory:", output_directory)
    print("Main scalar history: global_results.csv")
    print("Damage evolution: damage_snapshots_csv/*.csv")
