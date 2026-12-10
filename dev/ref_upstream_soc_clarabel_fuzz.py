"""Problem data for the port of Moreau's tests of second-order cones against
Clarabel.

Moreau's packages/moreau/tests/python/test_soc_clarabel_fuzz.py (tag v0.5.0)
draws random problems with second-order cones of several dimensions, solves
each with Moreau and with the Clarabel solver, and compares. The R package
can neither repeat numpy's random numbers nor call Clarabel's Python package,
so this script does that part once: it builds each problem as that file does,
solves it with Clarabel, and writes the problem data and Clarabel's results
as R code, which inst/tinytest/test_upstream_soc_clarabel_fuzz.R reads.

Only the tests of that file whose problems come from numpy seeds are here
(TestSOCSpecificDims and TestSOCEdgeCases on the CPU). The tests that draw
their problems with the hypothesis package are not.

The problem generators below are copied from that file (Apache License 2.0).

Run from an environment that has `moreau`, `clarabel` and `scipy` installed:

    python dev/ref_upstream_soc_clarabel_fuzz.py \
        inst/tinytest/upstream_soc_clarabel_fuzz_data.R
"""

import sys

import clarabel
import numpy as np
import scipy.sparse as sp

import moreau

FIXED_DIMS = [
    [2],
    [3],
    [4],
    [5],
    [10],
    [20],
    [50],
    [2, 3],
    [3, 5],
    [5, 10],
    [10, 20],
    [2, 3, 4, 5],
    [3, 3, 3],
    [5, 5, 5, 5],
    [2, 50],
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
]

MULTI_SEED = [
    ([3], 0),
    ([3], 1),
    ([3], 2),
    ([3], 3),
    ([3], 4),
    ([5], 0),
    ([5], 1),
    ([5], 2),
    ([5], 3),
    ([5], 4),
    ([10], 0),
    ([10], 1),
    ([10], 2),
    ([10], 3),
    ([10], 4),
    ([20], 0),
    ([20], 1),
    ([20], 2),
    ([3, 5], 0),
    ([3, 5], 1),
    ([3, 5], 2),
    ([5, 10, 3], 0),
    ([5, 10, 3], 1),
    ([2, 3, 4, 5, 6, 7], 0),
]


# --- The problems, as the upstream tests build them ---------------------------


def fixed_dims_problem(soc_dims):
    """TestSOCSpecificDims::test_cpu_vs_clarabel_fixed_dims."""
    m_soc = sum(soc_dims)
    n = m_soc + 10

    rng = np.random.default_rng(42)

    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    A = sp.eye(m_soc, n, format="csr")
    q = rng.uniform(-1.0, 1.0, size=n)

    x_feas = rng.uniform(-0.5, 0.5, size=n)
    s_parts = []
    for d in soc_dims:
        tail = rng.uniform(-0.2, 0.2, size=d - 1)
        head = np.linalg.norm(tail) + rng.uniform(0.3, 1.0)
        s_parts.append(np.concatenate([[head], tail]))
    s_feas = np.concatenate(s_parts)
    b = A @ x_feas + s_feas
    return P, q, A, b


def multi_seed_problem(soc_dims, seed):
    """TestSOCSpecificDims::test_cpu_vs_clarabel_multi_seed."""
    m_soc = sum(soc_dims)
    n = m_soc + 10

    rng = np.random.default_rng(seed)

    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    # Dense A for harder problems
    A_dense = rng.standard_normal((m_soc, n)) * 0.3
    for i in range(min(m_soc, n)):
        A_dense[i, i] += 1.0
    A = sp.csr_array(A_dense)

    q = rng.uniform(-2.0, 2.0, size=n)

    x_feas = rng.uniform(-1.0, 1.0, size=n)
    s_parts = []
    for d in soc_dims:
        tail = rng.uniform(-0.3, 0.3, size=d - 1)
        head = np.linalg.norm(tail) + rng.uniform(0.3, 1.0)
        s_parts.append(np.concatenate([[head], tail]))
    s_feas = np.concatenate(s_parts)
    b = A @ x_feas + s_feas
    return P, q, A, b


def single_soc_dim_2_problem():
    """TestSOCEdgeCases::test_single_soc_dim_2."""
    n, m = 5, 2
    rng = np.random.default_rng(99)
    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    A = sp.eye(m, n, format="csr")
    q = rng.uniform(-1.0, 1.0, size=n)
    x_feas = rng.uniform(-0.5, 0.5, size=n)
    s = np.array([1.0, 0.5])  # s[0] > |s[1]|
    b = A @ x_feas + s
    return P, q, A, b, [2]


def many_small_soc_cones_problem():
    """TestSOCEdgeCases::test_many_small_soc_cones."""
    soc_dims = [3] * 20
    m = sum(soc_dims)
    n = m + 10

    rng = np.random.default_rng(42)
    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    A = sp.eye(m, n, format="csr")
    q = rng.uniform(-1.0, 1.0, size=n)

    x_feas = rng.uniform(-0.5, 0.5, size=n)
    s_parts = []
    for d in soc_dims:
        tail = rng.uniform(-0.2, 0.2, size=d - 1)
        head = np.linalg.norm(tail) + rng.uniform(0.3, 1.0)
        s_parts.append(np.concatenate([[head], tail]))
    b = A @ x_feas + np.concatenate(s_parts)
    return P, q, A, b, soc_dims


def single_huge_soc_problem():
    """TestSOCEdgeCases::test_single_huge_soc."""
    soc_dims = [100]
    m = 100
    n = 120

    rng = np.random.default_rng(42)
    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    A = sp.eye(m, n, format="csr")
    q = rng.uniform(-1.0, 1.0, size=n)

    x_feas = rng.uniform(-0.5, 0.5, size=n)
    tail = rng.uniform(-0.1, 0.1, size=99)
    head = np.linalg.norm(tail) + 1.0
    s = np.concatenate([[head], tail])
    b = A @ x_feas + s
    return P, q, A, b, soc_dims


def near_boundary_soc_problem(seed):
    """TestSOCEdgeCases::test_near_boundary_soc."""
    rng = np.random.default_rng(seed)
    d = rng.integers(3, 15)
    n = d + 5
    m = d

    P = sp.diags(rng.uniform(1.0, 3.0, size=n), format="csr")
    A = sp.eye(m, n, format="csr")

    # Push toward boundary: q encourages minimizing s[0]
    q = np.zeros(n)
    q[0] = 1.0  # push s[0] down (toward boundary)
    q[1:d] = rng.uniform(-0.1, 0.1, size=d - 1)

    # Start with interior point but close to boundary
    x_feas = rng.uniform(-0.5, 0.5, size=n)
    tail = rng.uniform(-0.1, 0.1, size=d - 1)
    head = np.linalg.norm(tail) + 0.3
    s = np.concatenate([[head], tail])
    b = A @ x_feas + s
    return P, q, A, b, [int(d)]


# --- The solves, as the helpers of the upstream file ---------------------------


def solve_clarabel(P_csr, q, A_csr, b, soc_dims):
    P_csc = sp.triu(P_csr).tocsc()
    A_csc = A_csr.tocsc()
    clarabel_cones = [clarabel.SecondOrderConeT(d) for d in soc_dims]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(
        P_csc,
        np.asarray(q, dtype=np.float64),
        A_csc,
        np.asarray(b, dtype=np.float64),
        clarabel_cones,
        settings,
    )
    return solver.solve()


def solve_moreau(P_csr, q, A_csr, b, soc_dims):
    cones = moreau.Cones(so_cone_dims=soc_dims)
    settings = moreau.Settings(device="cpu", enable_grad=False)
    solver = moreau.Solver(P_csr, q=q, A=A_csr, b=b, cones=cones, settings=settings)
    sol = solver.solve()
    return sol, solver.info


def verify_soc_membership(s, soc_dims, offset, tol=1e-6):
    idx = offset
    for d in soc_dims:
        s_cone = s[idx : idx + d]
        assert s_cone[0] >= -tol
        assert s_cone[0] + tol >= np.linalg.norm(s_cone[1:])
        idx += d


def verify_kkt(P, q, A, b, sol, tol=1e-4):
    x, s, z = np.asarray(sol.x), np.asarray(sol.s), np.asarray(sol.z)
    prim_res = A @ x + s - b
    prim_scale = max(np.linalg.norm(b), np.linalg.norm(A @ x), 1.0)
    assert np.linalg.norm(prim_res) < max(tol, prim_scale * tol)
    dual_res = P @ x + q + A.T @ z
    dual_scale = max(np.linalg.norm(q), np.linalg.norm(P @ x), 1.0)
    assert np.linalg.norm(dual_res) < max(tol, dual_scale * tol)


SOLVED = (moreau.SolverStatus.Solved, moreau.SolverStatus.AlmostSolved)


# --- Writing R code ------------------------------------------------------------


def r_vector(v):
    return "c(" + ", ".join("%.17g" % t for t in v) + ")"


def r_int_vector(v):
    return "c(" + ", ".join("%dL" % t for t in v) + ")"


def is_eye(A):
    m, n = A.shape
    return (A != sp.eye(m, n, format="csr")).nnz == 0


def entry(name, P, q, A, b, soc_dims, clarabel_sol, extra=()):
    """One problem as an R list. P is diagonal in every problem. A is written
    in full, row by row, unless it is the identity pattern eye(m, n)."""
    assert (P != sp.diags(P.diagonal(), format="csr")).nnz == 0
    fields = [
        "    soc = %s" % r_int_vector(soc_dims),
        "    P_diag = %s" % r_vector(P.diagonal()),
        "    q = %s" % r_vector(q),
    ]
    if not is_eye(A):
        fields.append("    A = %s" % r_vector(np.asarray(A.todense(), dtype=float).ravel()))
    fields.append("    b = %s" % r_vector(b))
    fields.extend("    " + e for e in extra)
    fields.append("    clarabel_obj = %.17g" % clarabel_sol.obj_val)
    return "  %s = list(\n%s\n  )" % (name, ",\n".join(fields))


def main(path):
    entries = []

    # test_cpu_vs_clarabel_fixed_dims
    inner = []
    for soc_dims in FIXED_DIMS:
        P, q, A, b = fixed_dims_problem(soc_dims)
        csol = solve_clarabel(P, q, A, b, soc_dims)
        assert "Solved" in str(csol.status), csol.status
        msol, info = solve_moreau(P, q, A, b, soc_dims)
        # The upstream assertions must hold for these data in Python.
        assert info.status in SOLVED
        np.testing.assert_allclose(info.obj_val, csol.obj_val, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(msol.x), np.asarray(csol.x), rtol=1e-5, atol=1e-5)
        verify_kkt(P, q, A, b, msol)
        inner.append(
            entry(
                "list",
                P,
                q,
                A,
                b,
                soc_dims,
                csol,
                extra=["clarabel_x = %s" % r_vector(csol.x)],
            ).replace("  list = list(", "  list(", 1)
        )
        print("fixed_dims %-32s %s" % (soc_dims, info.status.name))
    entries.append("  fixed_dims = list(\n" + ",\n".join(inner) + "\n  )")

    # test_cpu_vs_clarabel_multi_seed
    inner = []
    for soc_dims, seed in MULTI_SEED:
        P, q, A, b = multi_seed_problem(soc_dims, seed)
        csol = solve_clarabel(P, q, A, b, soc_dims)
        assert "Solved" in str(csol.status), csol.status
        msol, info = solve_moreau(P, q, A, b, soc_dims)
        assert info.status in SOLVED
        np.testing.assert_allclose(info.obj_val, csol.obj_val, rtol=1e-5)
        inner.append(
            entry("list", P, q, A, b, soc_dims, csol, extra=["seed = %dL" % seed]).replace(
                "  list = list(", "  list(", 1
            )
        )
        print("multi_seed %-22s seed %d  %s" % (soc_dims, seed, info.status.name))
    entries.append("  multi_seed = list(\n" + ",\n".join(inner) + "\n  )")

    # The edge cases with one problem each
    for name, build, rtol in [
        ("single_soc_dim_2", single_soc_dim_2_problem, 1e-6),
        ("many_small_soc_cones", many_small_soc_cones_problem, 1e-5),
        ("single_huge_soc", single_huge_soc_problem, 1e-5),
    ]:
        P, q, A, b, soc_dims = build()
        csol = solve_clarabel(P, q, A, b, soc_dims)
        assert "Solved" in str(csol.status), csol.status
        msol, info = solve_moreau(P, q, A, b, soc_dims)
        assert info.status in SOLVED
        np.testing.assert_allclose(info.obj_val, csol.obj_val, rtol=rtol)
        entries.append(entry(name, P, q, A, b, soc_dims, csol))
        print("%-33s %s" % (name, info.status.name))

    # test_near_boundary_soc
    inner = []
    for seed in range(10):
        P, q, A, b, soc_dims = near_boundary_soc_problem(seed)
        csol = solve_clarabel(P, q, A, b, soc_dims)
        solved = "Solved" in str(csol.status)
        if solved:
            msol, info = solve_moreau(P, q, A, b, soc_dims)
            assert info.status in SOLVED
            np.testing.assert_allclose(info.obj_val, csol.obj_val, rtol=1e-4)
            verify_soc_membership(np.asarray(msol.s), soc_dims, offset=0)
        inner.append(
            entry(
                "list",
                P,
                q,
                A,
                b,
                soc_dims,
                csol,
                extra=["seed = %dL" % seed, "clarabel_solved = %s" % ("TRUE" if solved else "FALSE")],
            ).replace("  list = list(", "  list(", 1)
        )
        print("near_boundary seed %d dim %2d  clarabel %s" % (seed, soc_dims[0], csol.status))
    entries.append("  near_boundary = list(\n" + ",\n".join(inner) + "\n  )")

    lines = [
        "## Generated by dev/ref_upstream_soc_clarabel_fuzz.py; do not edit.",
        "## The problems that Moreau's packages/moreau/tests/python/",
        "## test_soc_clarabel_fuzz.py (tag v0.5.0) builds from numpy seeds, and the",
        "## results of Clarabel %s for them. P is diag(P_diag). A is the m by n" % clarabel.__version__,
        "## matrix with ones on its diagonal unless it is given, row by row.",
        "upstream_soc_clarabel_fuzz_data <- list(",
        ",\n".join(entries),
        ")",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
