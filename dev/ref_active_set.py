"""Reference results from Moreau's Python package for the active-set solver.

Each case here is built again, entry for entry, in
inst/tinytest/test_active_set.R. This script runs it with the Python package
and writes the results as R code, which the tests read. Batched arrays are
written with one problem per column, the layout of the R package.

Run from an environment that has the Python package `moreau` installed:

    python dev/ref_active_set.py inst/tinytest/reference_python_active_set.R
"""

import sys
import warnings

import numpy as np
from scipy import sparse

import moreau
from moreau import ActiveSetSettings, Cones, IPMSettings, Settings

entries = []


def settings(**kwargs):
    return Settings(solver="active_set", device="cpu", verbose=False, **kwargs)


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
        "obj_val = " + r_number(info.obj_val),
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


def single(P, q, A, b, cones, s):
    return moreau.Solver(
        sparse.csr_array(np.asarray(P, dtype=float)),
        np.asarray(q, dtype=float),
        sparse.csr_array(np.asarray(A, dtype=float)),
        np.asarray(b, dtype=float),
        cones,
        s,
    )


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

# A quadratic program with five variables, whose solve takes several
# iterations: minimize ||x - c||^2 / 2  s.t. sum(x) = 1, x >= 0
N5 = 5
C5 = np.array([0.9, -0.4, 0.3, -0.8, 0.5])
P5 = np.eye(N5)
A5 = np.vstack([np.ones((1, N5)), -np.eye(N5)])
B5 = np.concatenate([[1.0], np.zeros(N5)])
CONES5 = Cones(num_zero_cones=1, num_nonneg_cones=N5)

# The linear program of the basic tests:
# minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0
LP_A = np.array([[1.0, 2.0], [3.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
LP_Q = np.array([-1.0, -1.0])
LP_B = np.array([4.0, 6.0, 0.0, 0.0])
LP_CONES = Cones(num_nonneg_cones=4)

# --- Single problems -------------------------------------------------------------
solver = single(QP_P, QP_Q, QP_A, QP_B, QP_CONES, settings())
add("qp", single_fields(solver, solver.solve()))

solver = single(P5, -C5, A5, B5, CONES5, settings())
add("qp5", single_fields(solver, solver.solve()))

solver = single(np.zeros((2, 2)), LP_Q, LP_A, LP_B, LP_CONES, settings())
add("lp", single_fields(solver, solver.solve()))

# P with entries off the diagonal, given with both triangles.
solver = single([[2.0, 0.5], [0.5, 1.0]], QP_Q, QP_A, QP_B, QP_CONES, settings())
add("qp_offdiag", single_fields(solver, solver.solve()))

# Infeasible: x <= 0 and -x <= -1
solver = single(np.eye(1), [1.0], [[1.0], [-1.0]], [0.0, -1.0], Cones(num_nonneg_cones=2), settings())
add("infeasible", single_fields(solver, solver.solve()))

# An infinite right-hand side: the second inequality does not constrain.
solver = single(np.zeros((2, 2)), LP_Q, LP_A, [4.0, np.inf, 0.0, 0.0], LP_CONES, settings())
add("inf_b", single_fields(solver, solver.solve()))

# --- Settings --------------------------------------------------------------------
# Without active-set settings the iteration limit is max_iter.
solver = single(P5, -C5, A5, B5, CONES5, settings(max_iter=1))
add("iter_max_iter", single_fields(solver, solver.solve()))

# With active-set settings it is their iter_limit, and max_iter is not used.
solver = single(P5, -C5, A5, B5, CONES5, settings(max_iter=1, active_set_settings=ActiveSetSettings()))
add("iter_settings_default", single_fields(solver, solver.solve()))

solver = single(
    P5, -C5, A5, B5, CONES5, settings(active_set_settings=ActiveSetSettings(iter_limit=1))
)
add("iter_settings_limit", single_fields(solver, solver.solve()))

# --- Batches ---------------------------------------------------------------------
solver, P_vals, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_vals, A_vals)
add("batch_shared", batch_fields(solver, solver.solve(QS, BS), 2, 3))

P_VALUES = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 3.0], [0.5, 0.5]])
A_VALUES = np.array(
    [[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 1.0, 1.0], [2.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 2.0]]
)
solver, _, _ = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_VALUES, A_VALUES)
add("batch_values", batch_fields(solver, solver.solve(QS, BS), 2, 3))

# Values of P per problem, one A for all.
solver, _, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_VALUES, A_vals)
add("batch_p_values", batch_fields(solver, solver.solve(QS, BS), 2, 3))

# Two problems, the second one infeasible: minimize x^2 / 2 + x  s.t. x <= b1, -x <= b2
MIX_A = np.array([[1.0], [-1.0]])
MIX_CONES = Cones(num_nonneg_cones=2)
MIX_Q = np.array([[1.0], [1.0]])
MIX_B = np.array([[1.0, 0.0], [-1.0, 0.0]])
solver, P_vals, A_vals = compiled(np.eye(1), MIX_A, MIX_CONES, settings(batch_size=2))
solver.setup(P_vals, A_vals)
add("batch_mixed", batch_fields(solver, solver.solve(MIX_Q, MIX_B), 1, 2))

# --- Warm starts -----------------------------------------------------------------
solver = single(P5, -C5, A5, B5, CONES5, settings())
cold = solver.solve()
warm = solver.solve(warm_start=cold.to_warm_start())
add("warm_single", single_fields(solver, warm))

solver, P_vals, A_vals = compiled(QP_P, QP_A, QP_CONES, settings(batch_size=4))
solver.setup(P_vals, A_vals)
cold = solver.solve(QS, BS)
warm = solver.solve(QS, BS, warm_start=cold.to_warm_start())
add("warm_batch", batch_fields(solver, warm, 2, 3))

# No status is accepted after a warm start: the solve is always repeated cold.
# The statuses come from the settings of the interior point method, which the
# Python package consults for the active-set solver too.
solver = single(
    P5, -C5, A5, B5, CONES5, settings(ipm_settings=IPMSettings(warm_start_no_retry=frozenset()))
)
cold = solver.solve()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    retried = solver.solve(warm_start=cold.to_warm_start())
add("warm_retry_single", single_fields(solver, retried))

# --- Gradients -------------------------------------------------------------------
solver = single(QP_P, QP_Q, QP_A, QP_B, QP_CONES, settings(enable_grad=True))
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
solver = single(QP_P, QP_Q, [[1.0, 1.0]], [1.0], Cones(num_zero_cones=1), settings(enable_grad=True))
sol = solver.solve()
add("grad_eq", single_fields(solver, sol) + grad_fields(solver.backward(np.array([1.0, 0.0]))))

# The same with entries of P off the diagonal.
solver = single(
    [[2.0, 0.5], [0.5, 1.0]],
    QP_Q,
    [[1.0, 1.0]],
    [1.0],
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

# The smoothed derivative.
solver = single(
    P5,
    -C5,
    A5,
    B5,
    CONES5,
    settings(
        enable_grad=True,
        active_set_settings=ActiveSetSettings(diff_method="smoothed", diff_smoothing_mu=1e-3),
    ),
)
sol = solver.solve()
DX5 = np.array([1.0, 0.5, -0.5, 0.25, 0.0])
add("grad_smoothed", single_fields(solver, sol) + grad_fields(solver.backward(DX5)))

solver = single(P5, -C5, A5, B5, CONES5, settings(enable_grad=True))
sol = solver.solve()
add("grad_exact5", single_fields(solver, sol) + grad_fields(solver.backward(DX5)))


def main(path):
    lines = [
        "## Results from Moreau's Python package, version %s," % moreau.__version__,
        '## with solver = "active_set" and device = "cpu". Batched arrays have one',
        "## problem per column.",
        "## Generated by dev/ref_active_set.py. Do not edit by hand.",
        "reference_python_active_set <- list(",
        ",\n".join(entries),
        ")",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
