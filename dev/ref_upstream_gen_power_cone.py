"""Problem data for the port of Moreau's tests of the generalized power cone.

Moreau's packages/moreau/tests/python/test_gen_power_cone.py (tag v0.5.0)
draws its problems from numpy's random number generator, directly and through
moreau.testing. R cannot reproduce those numbers, so this script draws them
once, exactly as that file does, and writes them as R code, which
inst/tinytest/test_upstream_gen_power_cone.R reads.

The helper _make_genpow_problem() below is copied from that file (Apache
License 2.0).

Run from an environment that has `moreau` installed:

    python dev/ref_upstream_gen_power_cone.py inst/tinytest/upstream_gen_power_cone_data.R
"""

import sys

import numpy as np
import scipy
from scipy import sparse

import moreau
from moreau.testing import random_batch, random_cone_program

SOLVED = {moreau.SolverStatus.Solved, moreau.SolverStatus.AlmostSolved}


def _make_genpow_problem(alphas, dim2, n=None, seed=42):
    """Construct a small QP with one GenPowerCone constraint (upstream helper)."""
    dim1 = len(alphas)
    cone_dim = dim1 + dim2
    if n is None:
        n = cone_dim
    m = cone_dim + 1  # cone_dim for genpow + 1 nonneg

    rng = np.random.default_rng(seed)

    # P = diagonal PSD
    P_row_offsets = np.arange(n + 1, dtype=np.int64)
    P_col_indices = np.arange(n, dtype=np.int64)
    P_values = rng.uniform(0.5, 2.0, size=n)

    # A: first cone_dim rows = -I (mapping x -> cone slack)
    # last row = -[1,...,1] for sum constraint
    rows, cols, vals = [], [], []

    for i in range(min(cone_dim, n)):
        rows.append(i)
        cols.append(i)
        vals.append(-1.0)

    for j in range(n):
        rows.append(cone_dim)
        cols.append(j)
        vals.append(-1.0)

    A_dense = sparse.csr_array((vals, (rows, cols)), shape=(m, n))
    A_row_offsets = A_dense.indptr.astype(np.int64)
    A_col_indices = A_dense.indices.astype(np.int64)
    A_values = A_dense.data.astype(np.float64)

    cones = moreau.Cones(
        gen_power_cone_params=[(list(alphas), dim2)],
        num_nonneg_cones=1,
    )

    q = rng.uniform(-0.5, 0.5, size=n)
    b = np.zeros(m)
    b[-1] = -5.0  # sum(x) <= 5

    return {
        "n": n,
        "m": m,
        "P_row_offsets": P_row_offsets,
        "P_col_indices": P_col_indices,
        "P_values": P_values,
        "A_row_offsets": A_row_offsets,
        "A_col_indices": A_col_indices,
        "A_values": A_values,
        "cones": cones,
        "q": q,
        "b": b,
    }


# The problems of _make_genpow_problem() that the ported tests use:
# name -> (alphas, dim2, seed, max_iter)
GENPOW = {
    "alpha_03_07": ([0.3, 0.7], 2, 42, 200),
    "alpha_05_05": ([0.5, 0.5], 1, 100, 200),
    "three_alphas": ([0.2, 0.3, 0.5], 2, 200, 200),
    "four_alphas": ([0.1, 0.2, 0.3, 0.4], 3, 300, 200),
    "single_alpha": ([1.0], 1, 400, 200),
    "high_dim_64": ([1.0 / 40] * 40, 24, 42, 500),
}

# The problems of random_cone_program(): test -> (n, cones, seed)
RANDOM = {
    "test_genpow_random_program": (6, dict(gen_power_cone_params=[([0.3, 0.7], 2)]), 42),
    "test_genpow_random_three_alphas": (
        8,
        dict(gen_power_cone_params=[([0.2, 0.3, 0.5], 2)]),
        100,
    ),
    "test_two_genpow_cones": (
        10,
        dict(gen_power_cone_params=[([0.3, 0.7], 2), ([0.5, 0.5], 2)]),
        42,
    ),
    "test_two_genpow_different_dims": (
        10,
        dict(gen_power_cone_params=[([0.3, 0.7], 1), ([0.2, 0.3, 0.5], 2)]),
        123,
    ),
    "test_genpow_with_nonneg": (
        8,
        dict(num_nonneg_cones=3, gen_power_cone_params=[([0.3, 0.7], 2)]),
        42,
    ),
    "test_genpow_with_zero_nonneg": (
        10,
        dict(num_zero_cones=2, num_nonneg_cones=3, gen_power_cone_params=[([0.4, 0.6], 1)]),
        100,
    ),
    "test_genpow_with_soc": (
        10,
        dict(so_cone_dims=[3], gen_power_cone_params=[([0.3, 0.7], 2)]),
        200,
    ),
    "test_genpow_with_power": (
        8,
        dict(power_alphas=[0.5], gen_power_cone_params=[([0.3, 0.7], 2)]),
        300,
    ),
    "test_genpow_all_cone_types": (
        15,
        dict(
            num_zero_cones=1,
            num_nonneg_cones=2,
            so_cone_dims=[3],
            num_exp_cones=1,
            power_alphas=[0.5],
            gen_power_cone_params=[([0.3, 0.7], 1)],
        ),
        42,
    ),
    "test_warm_start_random_genpow": (
        6,
        dict(num_nonneg_cones=2, gen_power_cone_params=[([0.4, 0.6], 2)]),
        42,
    ),
}
for _seed in [1, 42, 100, 200, 300]:
    RANDOM["test_genpow_multiple_seeds_%d" % _seed] = (
        6,
        dict(gen_power_cone_params=[([0.4, 0.6], 2)]),
        _seed,
    )

# The batches of random_batch(): test -> (n, cones, batch sizes, seed). A batch
# of a smaller size is the first problems of a larger one with the same seed
# (checked below), so the largest is written.
BATCH = {
    "test_batched_genpow": (6, dict(gen_power_cone_params=[([0.3, 0.7], 2)]), [1, 2, 4], 42),
    "test_batched_genpow_mixed": (
        6,
        dict(num_nonneg_cones=2, gen_power_cone_params=[([0.4, 0.6], 1)]),
        [3],
        100,
    ),
}


def r_vector(v):
    return "c(" + ", ".join("%.17g" % t for t in v) + ")"


def r_int_vector(v):
    return "c(" + ", ".join("%dL" % t for t in v) + ")" if len(v) else "integer()"


def check_csr(M):
    """The R side rebuilds a matrix from its stored entries, and takes the
    nonzero entries of that matrix as the sparsity pattern, row by row and
    within a row by column. That is the pattern here only if the indices are
    sorted and no stored value is zero."""
    M = sparse.csr_array(M)
    assert M.has_canonical_format
    assert np.all(M.data != 0.0)
    return M


def row_order(M):
    """The permutation of the stored entries of M that sorts each row by
    column. The P of random_cone_program() comes with unsorted rows; the
    Python package takes the entries in the caller's order, and the R package
    row by row and within a row by column. The matrix is the same."""
    M = sparse.csr_array(M)
    rows = np.repeat(np.arange(M.shape[0]), np.diff(M.indptr))
    return np.lexsort((M.indices, rows))


def r_csr(M):
    M = sparse.csr_array(M, copy=True)
    M.sort_indices()
    M = check_csr(M)
    return "list(dim = %s, p = %s, j = %s, x = %s)" % (
        r_int_vector(M.shape),
        r_int_vector(M.indptr),
        r_int_vector(M.indices),
        r_vector(M.data),
    )


def r_matrix_by_column(columns):
    """A matrix with the given columns."""
    columns = [np.asarray(c, dtype=float) for c in columns]
    return "matrix(%s, %d, %d)" % (
        r_vector(np.concatenate(columns)),
        len(columns[0]),
        len(columns),
    )


def main(path):
    lines = [
        "## Generated by dev/ref_upstream_gen_power_cone.py; do not edit.",
        "## The random numbers of Moreau's",
        "## packages/moreau/tests/python/test_gen_power_cone.py (tag v0.5.0), drawn",
        "## by numpy %s and scipy %s. Matrices are in compressed sparse row"
        % (np.__version__, scipy.__version__),
        "## form: row offsets p and column indices j (both from 0), and values x.",
        "upstream_gen_power_cone_data <- list(",
    ]

    # --- _make_genpow_problem() ------------------------------------------------
    entries = []
    for name, (alphas, dim2, seed, max_iter) in GENPOW.items():
        prob = _make_genpow_problem(alphas, dim2, seed=seed)
        n, m = prob["n"], prob["m"]
        # The R test rebuilds A and b from their description.
        A_expected = np.vstack([-np.eye(n), -np.ones((1, n))])
        A = sparse.csr_array(
            (prob["A_values"], prob["A_col_indices"], prob["A_row_offsets"]), shape=(m, n)
        )
        assert check_csr(A).nnz == 2 * n
        assert np.array_equal(A.toarray(), A_expected)
        assert np.all(prob["A_values"] == -1.0)
        assert np.all(prob["P_values"] != 0.0)

        settings = moreau.Settings(device="cpu", batch_size=1, max_iter=max_iter)
        solver = moreau.CompiledSolver(
            n=n,
            m=m,
            P_row_offsets=prob["P_row_offsets"],
            P_col_indices=prob["P_col_indices"],
            A_row_offsets=prob["A_row_offsets"],
            A_col_indices=prob["A_col_indices"],
            cones=prob["cones"],
            settings=settings,
        )
        solver.setup(P_values=prob["P_values"], A_values=prob["A_values"])
        solver.solve(qs=prob["q"].reshape(1, -1), bs=prob["b"].reshape(1, -1))
        status = solver.info.status[0]
        assert status in SOLVED, (name, status)
        print("%-36s n %2d m %2d  %s" % (name, n, m, status.name))

        entries.append(
            "    %s = list(\n      P_values = %s,\n      q = %s\n    )"
            % (name, r_vector(prob["P_values"]), r_vector(prob["q"]))
        )
    lines.append("  genpow = list(")
    lines.append(",\n".join(entries))
    lines.append("  ),")

    # --- random_cone_program() -------------------------------------------------
    entries = []
    for name, (n, cone_args, seed) in RANDOM.items():
        cones = moreau.Cones(**cone_args)
        prob = random_cone_program(n=n, cones=cones, seed=seed)
        solver = moreau.Solver(
            prob.P, prob.q, prob.A, prob.b, prob.cones, moreau.Settings(device="cpu")
        )
        solver.solve()
        status = solver.info.status
        assert status in SOLVED, (name, status)
        print("%-36s n %2d m %2d  %s" % (name, n, len(prob.b), status.name))
        entries.append(
            "    %s = list(\n      P = %s,\n      q = %s,\n      A = %s,\n      b = %s\n    )"
            % (name, r_csr(prob.P), r_vector(prob.q), r_csr(prob.A), r_vector(prob.b))
        )
    lines.append("  random = list(")
    lines.append(",\n".join(entries))
    lines.append("  ),")

    # --- random_batch() ----------------------------------------------------------
    entries = []
    for name, (n, cone_args, batch_sizes, seed) in BATCH.items():
        cones = moreau.Cones(**cone_args)
        m = cones.total_constraints()
        largest = max(batch_sizes)
        first, problems = random_batch(n=n, cones=cones, batch_size=largest, seed=seed)
        for batch_size in batch_sizes:
            _, fewer = random_batch(n=n, cones=cones, batch_size=batch_size, seed=seed)
            for p, r in zip(fewer, problems):
                assert np.array_equal(p.P.indptr, r.P.indptr)
                assert np.array_equal(p.P.indices, r.P.indices)
                assert np.array_equal(p.A.indptr, r.A.indptr)
                assert np.array_equal(p.A.indices, r.A.indices)
                assert np.array_equal(p.P.data, r.P.data)
                assert np.array_equal(p.A.data, r.A.data)
                assert np.array_equal(p.q, r.q)
                assert np.array_equal(p.b, r.b)

            solver = moreau.CompiledSolver(
                n=n,
                m=m,
                P_row_offsets=first.P.indptr,
                P_col_indices=first.P.indices,
                A_row_offsets=first.A.indptr,
                A_col_indices=first.A.indices,
                cones=cones,
                settings=moreau.Settings(device="cpu", batch_size=batch_size),
            )
            solver.setup([p.P.data for p in fewer], [p.A.data for p in fewer])
            solver.solve([p.q for p in fewer], [p.b for p in fewer])
            for status in solver.info.status:
                assert status in SOLVED, (name, batch_size, status)
            print(
                "%-36s n %2d m %2d  batch %d  %s"
                % (name, n, m, batch_size, " ".join(s.name for s in solver.info.status))
            )

        # All problems share the pattern of the first. The values are written
        # in the order of the R package: row by row, within a row by column.
        P_order = row_order(first.P)
        A_order = row_order(first.A)
        for p in problems:
            assert np.array_equal(p.P.indptr, first.P.indptr)
            assert np.array_equal(p.P.indices, first.P.indices)
            assert np.array_equal(p.A.indptr, first.A.indptr)
            assert np.array_equal(p.A.indices, first.A.indices)
            assert np.all(p.P.data != 0.0) and np.all(p.A.data != 0.0)
            # The reordered values are the same matrices.
            for M, order in ((p.P, P_order), (p.A, A_order)):
                again = sparse.csr_array(
                    (M.data[order], M.indices[order], M.indptr), shape=M.shape
                )
                assert again.has_canonical_format
                assert np.array_equal(again.toarray(), M.toarray())
        entries.append(
            "\n".join(
                [
                    "    %s = list(" % name,
                    "      P = list(dim = %s, p = %s, j = %s),"
                    % (
                        r_int_vector(first.P.shape),
                        r_int_vector(first.P.indptr),
                        r_int_vector(first.P.indices[P_order]),
                    ),
                    "      A = list(dim = %s, p = %s, j = %s),"
                    % (
                        r_int_vector(first.A.shape),
                        r_int_vector(first.A.indptr),
                        r_int_vector(first.A.indices[A_order]),
                    ),
                    "      P_values = %s,"
                    % r_matrix_by_column([p.P.data[P_order] for p in problems]),
                    "      A_values = %s,"
                    % r_matrix_by_column([p.A.data[A_order] for p in problems]),
                    "      q = %s," % r_matrix_by_column([p.q for p in problems]),
                    "      b = %s" % r_matrix_by_column([p.b for p in problems]),
                    "    )",
                ]
            )
        )
    lines.append("  batch = list(")
    lines.append(",\n".join(entries))
    lines.append("  )")

    lines.append(")")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
