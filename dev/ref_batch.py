"""Reference results from Moreau's Python package for batches, warm starts
and gradients.

Each case here is built again, entry for entry, in a file under
inst/tinytest/. This script runs it with the Python package and writes the
results as R code, which the tests read. Batched arrays are written with one
problem per column, the layout of the R package.

Run from an environment that has the Python package `moreau` installed:

    python dev/ref_batch.py inst/tinytest/reference_python_batch.R
"""

import sys
import warnings

import numpy as np
from scipy import sparse

import moreau
from moreau import Cones, DirectConeSpec, IPMSettings, Settings

entries = []


def settings(**kwargs):
    return Settings(solver="ipm", device="cpu", verbose=False, **kwargs)


def r_number(t):
    if np.isnan(t):
        return "NaN"
    if np.isinf(t):
        return "Inf" if t > 0 else "-Inf"
    return "%.17g" % t


def r_vector(v):
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0:
        return "numeric(0)"
    return "c(" + ", ".join(r_number(t) for t in v) + ")"


def r_matrix(a, nrow):
    """A (batch, nrow) array as an R matrix with one problem per column."""
    a = np.asarray(a, dtype=float).reshape(-1, nrow)
    return "matrix(%s, nrow = %d, ncol = %d)" % (r_vector(a), nrow, a.shape[0])


def r_strings(names):
    return "c(" + ", ".join('"%s"' % s for s in names) + ")"


def r_ints(v):
    return "c(" + ", ".join("%dL" % int(t) for t in np.atleast_1d(v)) + ")"


def add(name, fields):
    entries.append("  %s = list(\n    %s\n  )" % (name, ",\n    ".join(fields)))
    print("%-22s done" % name)


def single_fields(solver, sol):
    info = solver.info
    return [
        'status = "%s"' % info.status.name,
        "iterations = %dL" % info.iterations,
        "obj_val = %.17g" % info.obj_val,
        "x = " + r_vector(sol.x),
        "z = " + r_vector(sol.z),
        "s = " + r_vector(sol.s),
    ]


def batch_fields(solver, sol, n, m):
    info = solver.info
    return [
        "status = " + r_strings(s.name for s in info.status),
        "iterations = " + r_ints(info.iterations),
        "obj_val = " + r_vector(info.obj_val),
        "x = " + r_matrix(sol.x, n),
        "z = " + r_matrix(sol.z, m),
        "s = " + r_matrix(sol.s, m),
    ]


def grad_fields(g, prefix=""):
    return [
        prefix + "dq = " + r_vector(g["dq"]),
        prefix + "db = " + r_vector(g["db"]),
        prefix + "dP_values = " + r_vector(g["dP_values"]),
        prefix + "dA_values = " + r_vector(g["dA_values"]),
    ]


def batch_grad_fields(g, n, m, nnz_P, nnz_A):
    return [
        "dq = " + r_matrix(g["dq"], n),
        "db = " + r_matrix(g["db"], m),
        "dP_values = " + r_matrix(g["dP_values"], nnz_P),
        "dA_values = " + r_matrix(g["dA_values"], nnz_A),
    ]


def compiled(P, A, cones, s):
    P = sparse.csr_array(np.asarray(P, dtype=float))
    A = sparse.csr_array(np.asarray(A, dtype=float))
    solver = moreau.CompiledSolver(
        n=A.shape[1],
        m=A.shape[0],
        P_row_offsets=P.indptr,
        P_col_indices=P.indices,
        A_row_offsets=A.indptr,
        A_col_indices=A.indices,
        cones=cones,
        settings=s,
    )
    return solver, P.data.copy(), A.data.copy()


# The quadratic program of the basic tests:
# minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = b1, x1 <= b2, x2 <= b3
QP_P = np.eye(2)
QP_A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
QP_CONES = Cones(num_zero_cones=1, num_nonneg_cones=2)
QP_Q = np.array([2.0, 1.0])
QP_B = np.array([1.0, 0.7, 0.7])
QS = np.array([[2.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [1.0, -3.0]])
BS = np.array([[1.0, 0.7, 0.7], [1.0, 0.7, 0.7], [1.0, 0.7, 0.7], [1.0, 0.9, 0.4]])


def qp_single(**kwargs):
    return moreau.Solver(
        sparse.csr_array(QP_P), QP_Q, sparse.csr_array(QP_A), QP_B, QP_CONES, settings(**kwargs)
    )


# --- Batches ---------------------------------------------------------------------
# Four problems that share P and A.
solver, P_vals, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_vals, A_vals)
add("batch_shared", batch_fields(solver, solver.solve(QS, BS), 2, 3))

# Four problems with their own values of P and A.
P_VALUES = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 3.0], [0.5, 0.5]])
A_VALUES = np.array(
    [[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 1.0, 1.0], [2.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0]]
)
solver, _, _ = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_VALUES, A_VALUES)
add("batch_values", batch_fields(solver, solver.solve(QS, BS), 2, 3))

# Two problems, the second one infeasible: minimize x  s.t. x <= b1, -x <= b2
MIX_A = np.array([[1.0], [-1.0]])
MIX_CONES = Cones(num_nonneg_cones=2)
MIX_Q = np.array([[1.0], [1.0]])
MIX_B = np.array([[1.0, 0.0], [-1.0, 0.0]])
solver, P_vals, A_vals = compiled(np.zeros((1, 1)), MIX_A, MIX_CONES, settings(batch_size=2))
solver.setup(P_vals, A_vals)
mixed = solver.solve(MIX_Q, MIX_B)
add("batch_mixed", batch_fields(solver, mixed, 1, 2))

# --- Warm starts -----------------------------------------------------------------
solver = qp_single()
cold = solver.solve()
warm = solver.solve(warm_start=cold.to_warm_start())
add("warm_single", single_fields(solver, warm))

solver, P_vals, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_vals, A_vals)
cold = solver.solve(QS, BS)
warm = solver.solve(QS, BS, warm_start=cold.to_warm_start())
add("warm_batch", batch_fields(solver, warm, 2, 3))

# No status is accepted after a warm start: the solve is always repeated cold.
solver = qp_single(ipm_settings=IPMSettings(warm_start_no_retry=frozenset()))
cold = solver.solve()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    retried = solver.solve(warm_start=cold.to_warm_start())
add("warm_retry_single", single_fields(solver, retried))

# The infeasible problem of the batch is repeated cold, the other one is kept.
solver, P_vals, A_vals = compiled(np.zeros((1, 1)), MIX_A, MIX_CONES, settings(batch_size=2))
solver.setup(P_vals, A_vals)
cold = solver.solve(MIX_Q, MIX_B)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    retried = solver.solve(MIX_Q, MIX_B, warm_start=cold.to_warm_start())
add("warm_retry_batch", batch_fields(solver, retried, 1, 2))

# --- Gradients -------------------------------------------------------------------
solver = qp_single(enable_grad=True)
sol = solver.solve()
fields = single_fields(solver, sol)
fields += grad_fields(solver.backward(np.array([1.0, 0.0])))
fields += grad_fields(
    solver.backward(
        np.array([0.3, -0.2]), dz=np.array([0.1, 0.2, -0.1]), ds=np.array([0.05, 0.0, 0.1])
    ),
    prefix="all_",
)
add("grad_single", fields)

# Equality only: minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = 1.
# Here x1 = (1 - q1 + q2) / 2, so the gradients have a closed form.
solver = moreau.Solver(
    sparse.csr_array(QP_P),
    QP_Q,
    sparse.csr_array(np.array([[1.0, 1.0]])),
    np.array([1.0]),
    Cones(num_zero_cones=1),
    settings(enable_grad=True),
)
sol = solver.solve()
add("grad_eq", single_fields(solver, sol) + grad_fields(solver.backward(np.array([1.0, 0.0]))))

# The same with entries of P off the diagonal: an entry and its mirror image
# are two values of the pattern, and each has a gradient.
solver = moreau.Solver(
    sparse.csr_array(np.array([[2.0, 0.5], [0.5, 1.0]])),
    QP_Q,
    sparse.csr_array(np.array([[1.0, 1.0]])),
    np.array([1.0]),
    Cones(num_zero_cones=1),
    settings(enable_grad=True),
)
sol = solver.solve()
add("grad_offdiag", single_fields(solver, sol) + grad_fields(solver.backward(np.array([1.0, 0.0]))))

DXS = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, -0.5]])
solver, P_vals, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4, enable_grad=True))
solver.setup(P_vals, A_vals)
sol = solver.solve(QS, BS)
add(
    "grad_batch",
    batch_fields(solver, sol, 2, 3) + batch_grad_fields(solver.backward(DXS), 2, 3, 2, 4),
)

# Second-order cone: x = (t, x1, x2), minimize t  s.t. x1 + x2 = 1,
# ||(x1 - 1, x2 - 2)|| <= t
solver = moreau.Solver(
    sparse.csr_array((3, 3)),
    np.array([1.0, 0.0, 0.0]),
    sparse.csr_array(np.vstack([[0.0, 1.0, 1.0], -np.eye(3)])),
    np.array([1.0, 0.0, -1.0, -2.0]),
    Cones(num_zero_cones=1, so_cone_dims=[3]),
    settings(enable_grad=True),
)
sol = solver.solve()
add("grad_soc", single_fields(solver, sol) + grad_fields(solver.backward(np.array([1.0, 0.5, -0.5]))))

# Direct second-order cone: x = (y1, t, y2), minimize t  s.t. y1 + y2 = -2
solver = moreau.Solver(
    sparse.csr_array((3, 3)),
    np.array([0.0, 1.0, 0.0]),
    sparse.csr_array(np.array([[1.0, 0.0, 1.0]])),
    np.array([-2.0]),
    Cones(num_zero_cones=1, dir_cones=[DirectConeSpec(kind="soc", indices=[1, 0, 2])]),
    settings(enable_grad=True),
)
sol = solver.solve()
fields = single_fields(solver, sol) + ["z_x = " + r_vector(sol.z_x)]
fields += grad_fields(solver.backward(np.array([0.5, 1.0, -0.5])))
fields += grad_fields(
    solver.backward(np.array([0.5, 1.0, -0.5]), dz_x=np.array([0.1, 0.2, -0.3])), prefix="zx_"
)
add("grad_dir_soc", fields)

# Linear program with the smoothed derivative:
# minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0
LP_A = np.array([[1.0, 2.0], [3.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
LP_Q = np.array([-1.0, -1.0])
LP_CONES = Cones(num_nonneg_cones=4)
for method in ("smoothed", "exact"):
    solver = moreau.Solver(
        sparse.csr_array((2, 2)),
        LP_Q,
        sparse.csr_array(LP_A),
        np.array([4.0, 6.0, 0.0, 0.0]),
        LP_CONES,
        settings(enable_grad=True, ipm_settings=IPMSettings(diff_method=method)),
    )
    sol = solver.solve()
    add(
        "grad_lp_" + method,
        single_fields(solver, sol) + grad_fields(solver.backward(np.array([1.0, 2.0]))),
    )

# --- An infinite right-hand side ---------------------------------------------------
# The second inequality of the linear program does not constrain.
solver = moreau.Solver(
    sparse.csr_array((2, 2)),
    LP_Q,
    sparse.csr_array(LP_A),
    np.array([4.0, np.inf, 0.0, 0.0]),
    LP_CONES,
    settings(),
)
add("inf_b", single_fields(solver, solver.solve()))


def main(path):
    lines = [
        "## Results from Moreau's Python package, version %s," % moreau.__version__,
        '## with solver = "ipm" and device = "cpu". Batched arrays have one problem',
        "## per column.",
        "## Generated by dev/ref_batch.py. Do not edit by hand.",
        "reference_python_batch <- list(",
        ",\n".join(entries),
        ")",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
