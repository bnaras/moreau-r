"""Problem data for the port of Moreau's tests of second-order cones of any size.

Moreau's packages/moreau/tests/python/test_soc_variable_dim.py (tag v0.5.0)
builds its problems from NumPy and SciPy random numbers: with
moreau.testing.random_cone_program() and random_batch(), with its own
_make_well_conditioned_soc(), and with dense random matrices for the
finite-difference tests. R cannot reproduce those random numbers, so this
script builds every problem as that file does and writes the data as R code,
which inst/tinytest/test_upstream_soc_variable_dim.R reads.

The problem builders below are copied from that file (Apache License 2.0).

Run from an environment that has `moreau` installed:

    python dev/ref_upstream_soc_variable_dim.py \
        inst/tinytest/upstream_soc_variable_dim_data.R
"""

import sys

import numpy as np
import scipy
import scipy.sparse as sp

import moreau
from moreau.testing import random_batch, random_cone_program

SOLVED = (moreau.SolverStatus.Solved, moreau.SolverStatus.AlmostSolved)


# --- R output ----------------------------------------------------------------


def r_vector(v):
    v = np.asarray(v, dtype=float).ravel()
    return "c(" + ", ".join("%.17g" % t for t in v) + ")"


def r_int_vector(v):
    return "c(" + ", ".join("%dL" % t for t in v) + ")"


def upper_triangle(P):
    """The upper triangle of a symmetric sparse matrix, column by column."""
    assert np.all(P.data != 0), "P stores a zero: a dense copy loses the pattern"
    dense = np.asarray(P.todense(), dtype=float)
    assert np.array_equal(dense, dense.T), "P is not exactly symmetric"
    n = dense.shape[0]
    return np.concatenate([dense[: j + 1, j] for j in range(n)])


def triplets(A):
    """Rows, columns (from 1) and values of a sparse matrix, row by row."""
    assert np.all(A.data != 0), "A stores a zero: a dense copy loses the pattern"
    C = sp.csr_array(A).copy()
    C.sum_duplicates()
    C.sort_indices()
    coo = C.tocoo()
    return coo.row + 1, coo.col + 1, coo.data


def r_list(name, fields, indent="    "):
    body = (",\n" + indent + "  ").join("%s = %s" % kv for kv in fields)
    return "%s%s = list(\n%s  %s\n%s)" % (indent, name, indent, body, indent)


# --- Problems of moreau.testing.random_cone_program() --------------------------

random_entries = []


def add_random(name, n, seed, extra=(), **cone_args):
    cones = moreau.Cones(**cone_args)
    prob = random_cone_program(n=n, cones=cones, seed=seed)
    m = cones.total_constraints()
    i, j, x = triplets(prob.A)
    fields = [
        ("n", "%dL" % n),
        ("m", "%dL" % m),
        ("P_upper", r_vector(upper_triangle(prob.P))),
        ("A_i", r_int_vector(i)),
        ("A_j", r_int_vector(j)),
        ("A_x", r_vector(x)),
        ("q", r_vector(prob.q)),
        ("b", r_vector(prob.b)),
    ]
    random_entries.append((name, fields))
    return prob


def check(name, prob, settings=None, warm_q=None):
    """The status that the upstream test asserts, in Python."""
    args = (prob.P, prob.q, prob.A, prob.b, prob.cones)
    solver = moreau.Solver(*args) if settings is None else moreau.Solver(*args, settings)
    sol = solver.solve()
    assert solver.info.status in SOLVED, (name, solver.info.status)
    line = "%-28s n %3d m %3d  %s" % (name, len(prob.q), len(prob.b), solver.info.status.name)
    if warm_q is not None:
        solver2 = moreau.Solver(prob.P, warm_q, prob.A, prob.b, prob.cones, settings)
        solver2.solve(warm_start=sol.to_warm_start())
        assert solver2.info.status in SOLVED, (name, solver2.info.status)
        line += "  warm start %s" % solver2.info.status.name
    print(line)


# TestSOCVariableDimSolve::test_various_dims
for k, dims in enumerate([[2], [4], [5], [10], [3, 5, 10], [2, 3, 4, 5, 6, 7]]):
    num_sparse = sum(1 for d in dims if d > 4)
    n = max(sum(dims) + 12 + num_sparse * 4, 20)
    name = "various_dims_%d" % (k + 1)
    check(name, add_random(name, n, 300, so_cone_dims=dims))

# TestSOCVariableDimSolve::test_mixed_cones_with_variable_soc
check(
    "mixed_cones",
    add_random("mixed_cones", 15, 123, num_zero_cones=2, num_nonneg_cones=3, so_cone_dims=[4, 6]),
)

# TestSOCVariableDimSolve::test_feasibility_check
check("feasibility_check", add_random("feasibility_check", 10, 77, so_cone_dims=[5]))

# TestSOCVariableDimSolve::test_backward_compat_num_so_cones
assert moreau.Cones(num_so_cones=2).so_cone_dims == [3, 3]
check("backward_compat", add_random("backward_compat", 10, 42, num_so_cones=2))

settings_200 = moreau.Settings(device="cpu", max_iter=200)

# TestSOCVariableDimWarmStart::test_warm_start_mixed_soc_dims
prob = add_random("ws_mixed_soc_dims", 25, 456, so_cone_dims=[3, 5, 10])
rng = np.random.default_rng(456)
q2 = prob.q + 0.05 * rng.normal(size=25)
random_entries[-1][1].append(("q2", r_vector(q2)))
check("ws_mixed_soc_dims", prob, settings_200, warm_q=q2)

# TestSOCVariableDimWarmStart::test_warm_start_mixed_cones_with_soc
prob = add_random(
    "ws_mixed_cones",
    30,
    42,
    num_zero_cones=2,
    num_nonneg_cones=3,
    so_cone_dims=[3, 8],
    num_exp_cones=1,
)
rng = np.random.default_rng(321)
q2 = prob.q + 0.05 * rng.normal(size=30)
random_entries[-1][1].append(("q2", r_vector(q2)))
check("ws_mixed_cones", prob, settings_200, warm_q=q2)

# TestSOCMultipleConesMixed::test_many_small_soc_cones
check("many_small", add_random("many_small", 50, 42, so_cone_dims=[2] * 20), settings_200)

# TestSOCMultipleConesMixed::test_many_large_soc_cones
dims = [5] * 10
check(
    "many_large", add_random("many_large", sum(dims) + 20, 43, so_cone_dims=dims), settings_200
)

# TestSOCMultipleConesMixed::test_mixed_dense_sparse_soc
dims = [2, 3, 4, 5, 8]
check(
    "mixed_dense_sparse",
    add_random("mixed_dense_sparse", sum(dims) + 10, 42, so_cone_dims=dims),
    settings_200,
)

# TestSOCMultipleConesMixed::test_all_cone_types_with_variable_soc
all_types = dict(
    num_zero_cones=3,
    num_nonneg_cones=5,
    so_cone_dims=[2, 4, 5],
    num_exp_cones=2,
    power_alphas=[0.3, 0.7],
)
n = moreau.Cones(**all_types).total_constraints() + 15
check("all_cone_types", add_random("all_cone_types", n, 42, **all_types), settings_200)


# --- Batches of moreau.testing.random_batch() ------------------------------------

batch_entries = []


def add_batch(name, n, batch_size, seed, warm_seed=None, **cone_args):
    cones = moreau.Cones(**cone_args)
    first, problems = random_batch(n=n, cones=cones, batch_size=batch_size, seed=seed)
    m = cones.total_constraints()
    i, j, _ = triplets(first.A)
    for p in problems:
        # All problems share the patterns of the first.
        assert np.array_equal(p.P.indptr, first.P.indptr)
        assert np.array_equal(p.P.indices, first.P.indices)
        pi, pj, _ = triplets(p.A)
        assert np.array_equal(pi, i) and np.array_equal(pj, j)
    fields = [
        ("n", "%dL" % n),
        ("m", "%dL" % m),
        ("batch_size", "%dL" % batch_size),
        ("A_i", r_int_vector(i)),
        ("A_j", r_int_vector(j)),
        # One problem per column.
        (
            "P_upper",
            "cbind(%s)" % ",\n        ".join(r_vector(upper_triangle(p.P)) for p in problems),
        ),
        ("A_x", "cbind(%s)" % ",\n        ".join(r_vector(triplets(p.A)[2]) for p in problems)),
        ("q", "cbind(%s)" % ",\n        ".join(r_vector(p.q) for p in problems)),
        ("b", "cbind(%s)" % ",\n        ".join(r_vector(p.b) for p in problems)),
    ]

    # The statuses that the upstream test asserts, in Python.
    solver = moreau.CompiledSolver(
        n=n,
        m=m,
        P_row_offsets=first.P.indptr,
        P_col_indices=first.P.indices,
        A_row_offsets=first.A.indptr,
        A_col_indices=first.A.indices,
        cones=cones,
        settings=moreau.Settings(batch_size=batch_size),
    )
    qs = [p.q for p in problems]
    bs = [p.b for p in problems]
    solver.setup([p.P.data for p in problems], [p.A.data for p in problems])
    sol1 = solver.solve(qs, bs)
    statuses = list(solver.info.status)
    assert all(s in SOLVED for s in statuses), (name, statuses)
    line = "%-28s n %3d m %3d  %s" % (name, n, m, " ".join(s.name for s in statuses))
    if warm_seed is not None:
        rng = np.random.default_rng(warm_seed)
        qs2 = [q + 0.05 * rng.normal(size=n) for q in qs]
        fields.append(("q2", "cbind(%s)" % ",\n        ".join(r_vector(q) for q in qs2)))
        solver.solve(qs2, bs, warm_start=sol1.to_warm_start())
        statuses = list(solver.info.status)
        assert all(s in SOLVED for s in statuses), (name, statuses)
        line += "  warm start %s" % " ".join(s.name for s in statuses)
    print(line)
    batch_entries.append((name, fields))


# TestSOCVariableDimBatched::test_batched
for k, (dims, batch_size) in enumerate([([5], 4), ([3, 7], 4), ([3, 4, 6], 3)]):
    add_batch("batched_%d" % (k + 1), max(sum(dims) + 15, 20), batch_size, 99, so_cone_dims=dims)

# TestSOCVariableDimBatched::test_batched_mixed_cones
add_batch(
    "batched_mixed_cones", 15, 4, 99, num_zero_cones=1, num_nonneg_cones=2, so_cone_dims=[4, 6]
)

# TestSOCVariableDimWarmStart::test_warm_start_batched_variable_soc
add_batch("ws_batched", 15, 3, 99, warm_seed=789, so_cone_dims=[3, 4])

# TestSOCMultipleConesMixed::test_all_cone_types_batched
batched_types = dict(num_zero_cones=2, num_nonneg_cones=3, so_cone_dims=[3, 5], num_exp_cones=1)
add_batch(
    "all_cone_types_batched",
    moreau.Cones(**batched_types).total_constraints() + 5,
    3,
    99,
    **batched_types,
)


# --- Problems of _make_well_conditioned_soc() -------------------------------------


def _make_well_conditioned_soc(soc_dims, n_extra=20, seed=42):
    """Build a well-conditioned SOCP: diagonal P, identity-block A."""
    m = sum(soc_dims)
    n = m + n_extra
    P = sp.diags([2.0] * n, format="csr")
    A = sp.eye(m, n, format="csr")
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n) * 0.5
    # b: each SOC block needs b[0] > ||b[1:]|| for feasibility
    b = np.empty(m)
    offset = 0
    for d in soc_dims:
        b[offset] = 5.0
        b[offset + 1 : offset + d] = rng.uniform(0.1, 0.5, d - 1)
        offset += d
    cones = moreau.Cones(so_cone_dims=soc_dims)
    return P, q, A, b, cones


well_entries = []


def add_well(name, soc_dims, seed, n_extra=20, settings=None, warm_seed=None):
    """P = 2 I and A = (I 0) are built in R: only q and b are written."""
    P, q, A, b, cones = _make_well_conditioned_soc(soc_dims, n_extra=n_extra, seed=seed)
    fields = [("q", r_vector(q)), ("b", r_vector(b))]
    solver = moreau.Solver(P, q, A, b, cones, settings)
    sol = solver.solve()
    assert solver.info.status in SOLVED, (name, solver.info.status)
    line = "%-28s n %3d m %3d  %s" % (name, len(q), len(b), solver.info.status.name)
    if warm_seed is not None:
        rng = np.random.default_rng(warm_seed)
        q2 = q + 0.05 * rng.normal(size=len(q))
        fields.append(("q2", r_vector(q2)))
        solver2 = moreau.Solver(P, q2, A, b, cones, settings)
        solver2.solve(warm_start=sol.to_warm_start())
        assert solver2.info.status in SOLVED, (name, solver2.info.status)
        line += "  warm start %s" % solver2.info.status.name
    print(line)
    well_entries.append((name, fields))


quiet = moreau.Settings(verbose=False, device="cpu")

# TestSOCVariableDimSolve::test_large_dim_solve and test_large_dim_feasibility
add_well("large_dim_50", [50], 88, settings=settings_200)
add_well("large_dim_100", [100], 88, settings=settings_200)
# TestSOCVariableDimSolve::test_large_dim_mixed
add_well("large_dim_mixed", [10, 30, 50], 42, settings=settings_200)
# TestSOCVariableDimWarmStart::test_warm_start_single_soc
add_well("ws_single_soc", [50], 42, settings=settings_200, warm_seed=123)
# TestSOCBoundaryBehavior::test_near_boundary_interior
for d in [3, 5, 8]:
    add_well("near_boundary_%d" % d, [d], 77, settings=quiet)
# TestSOCDim2EdgeCase::test_dim2_forward and test_dim2_many_cones
add_well("dim2_forward", [2], 900, settings=quiet)
add_well("dim2_many_cones", [2] * 20, 901, n_extra=10, settings=quiet)


# --- Dense problems of the finite-difference tests --------------------------------


def _make_soc_problem(soc_dims, seed=42):
    """Build well-conditioned SOCP with dense P/A for FD tests."""
    m = sum(soc_dims)
    n = m + 4  # small n_extra for tractable FD
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n, n)) * 0.3
    P = L.T @ L + 2.0 * np.eye(n)
    q = rng.standard_normal(n) * 0.5
    A = rng.standard_normal((m, n))
    # Build feasible b: solve for x, then pick s in SOC interior
    x_feas = np.linalg.solve(P, -q)
    s_feas = np.zeros(m)
    offset = 0
    for d in soc_dims:
        s_feas[offset] = 4.0  # t component
        s_feas[offset + 1 : offset + d] = rng.uniform(-0.3, 0.3, d - 1)
        offset += d
    b = A @ x_feas + s_feas
    cones = moreau.Cones(so_cone_dims=soc_dims)
    return P, q, A, b, cones, n, m


fd_entries = []


def add_fd(name, P, q, A, b, dx_bar, dy_bar, ds_bar):
    """P is written as the test makes it, before it is symmetrized."""
    assert np.all(P != 0) and np.all(A != 0)
    m, n = A.shape
    fd_entries.append(
        (
            name,
            [
                ("n", "%dL" % n),
                ("m", "%dL" % m),
                ("P", "matrix(%s, %d, %d, byrow = TRUE)" % (r_vector(P), n, n)),
                ("q", r_vector(q)),
                ("A", "matrix(%s, %d, %d, byrow = TRUE)" % (r_vector(A), m, n)),
                ("b", r_vector(b)),
                ("dx_bar", r_vector(dx_bar)),
                ("dy_bar", r_vector(dy_bar)),
                ("ds_bar", r_vector(ds_bar)),
            ],
        )
    )


def add_fd_soc(name, soc_dims, seed):
    P, q, A, b, cones, n, m = _make_soc_problem(soc_dims, seed=seed)
    rng = np.random.default_rng(seed + 1)
    dx_bar = rng.standard_normal(n)
    dy_bar = rng.standard_normal(m)
    ds_bar = rng.standard_normal(m)
    add_fd(name, P, q, A, b, dx_bar, dy_bar, ds_bar)


# TestSOCVariableDimE2EBackward::test_backward_dq, test_backward_db, test_backward_dP
for k, dims in enumerate([[2], [4], [5], [3, 5], [7]]):
    add_fd_soc("dq_%d" % (k + 1), dims, 700)
for k, dims in enumerate([[2], [4], [5], [3, 5]]):
    add_fd_soc("db_%d" % (k + 1), dims, 710)
for k, dims in enumerate([[2], [5]]):
    add_fd_soc("dP_%d" % (k + 1), dims, 720)

# TestMixedConesWithSOCBackward::test_zero_nonneg_soc5_backward_dq
rng = np.random.default_rng(800)
n = 12
m = 2 + 3 + 5  # 10
L = rng.standard_normal((n, n)) * 0.3
P = L.T @ L + 2.0 * np.eye(n)
q = rng.standard_normal(n) * 0.5
A = rng.standard_normal((m, n))
x_feas = np.linalg.solve(P, -q)
s_feas = np.zeros(m)
s_feas[0:2] = 0.0  # zero cone
s_feas[2:5] = [1.5, 2.0, 1.0]  # nonneg
s_feas[5] = 4.0  # SOC t
s_feas[6:10] = rng.uniform(-0.3, 0.3, 4)
b = A @ x_feas + s_feas
dx_bar = rng.standard_normal(n)
dy_bar = rng.standard_normal(m)
ds_bar = rng.standard_normal(m)
add_fd("mixed_dq", P, q, A, b, dx_bar, dy_bar, ds_bar)

# TestMixedConesWithSOCBackward::test_nonneg_soc_mixed_dims_backward_db
rng = np.random.default_rng(810)
n = 14
m = 2 + 3 + 6  # 11
L = rng.standard_normal((n, n)) * 0.3
P = L.T @ L + 2.0 * np.eye(n)
q = rng.standard_normal(n) * 0.5
A = rng.standard_normal((m, n))
x_feas = np.linalg.solve(P, -q)
s_feas = np.zeros(m)
s_feas[0:2] = [1.5, 2.0]  # nonneg
s_feas[2] = 4.0  # SOC1 t
s_feas[3:5] = [0.3, -0.2]  # SOC1 body
s_feas[5] = 5.0  # SOC2 t
s_feas[6:11] = rng.uniform(-0.3, 0.3, 5)  # SOC2 body
b = A @ x_feas + s_feas
dx_bar = rng.standard_normal(n)
dy_bar = rng.standard_normal(m)
ds_bar = rng.standard_normal(m)
add_fd("mixed_db", P, q, A, b, dx_bar, dy_bar, ds_bar)


# --- Write ---------------------------------------------------------------------


def r_group(name, entries):
    return "  %s = list(\n%s\n  )" % (name, ",\n".join(r_list(k, f) for k, f in entries))


def main(path):
    lines = [
        "## Generated by dev/ref_upstream_soc_variable_dim.py; do not edit.",
        "## The problems of Moreau's packages/moreau/tests/python/",
        "## test_soc_variable_dim.py (tag v0.5.0), which that file builds from random",
        "## numbers of NumPy %s and SciPy %s." % (np.__version__, scipy.__version__),
        "##   random: problems of moreau.testing.random_cone_program(). P_upper is",
        "##     the upper triangle of P, column by column; A_i, A_j and A_x are the",
        "##     rows, columns and values of the entries of A; q2 is the q of the",
        "##     warm-started solve.",
        "##   batch: batches of moreau.testing.random_batch(), one problem per",
        "##     column; all problems of a batch share the entries A_i, A_j.",
        "##   well: q and b of the problems of _make_well_conditioned_soc().",
        "##   fd: the dense problems of the finite-difference tests; P is not yet",
        "##     symmetrized.",
        "upstream_soc_variable_dim_data <- list(",
        ",\n".join(
            [
                r_group("random", random_entries),
                r_group("batch", batch_entries),
                r_group("well", well_entries),
                r_group("fd", fd_entries),
            ]
        ),
        ")",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
