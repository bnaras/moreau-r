"""Data for the port of Moreau's tests of semidefinite cones in batches.

Moreau's packages/moreau/tests/python/test_sdp_batch.py (tag v0.5.0) draws
part of its problem data from numpy's random number generator. R cannot
repeat those draws, so this script builds the data exactly as that file does
and writes them as R code, which inst/tinytest/test_upstream_sdp_batch.R
reads.

The functions below are copied from that file (Apache License 2.0), without
the parts that create the solver.

A batch is one problem per row in the Python file and one problem per column
in R: batched arrays are written transposed.

Run from an environment that has `numpy` and `scipy` installed:

    python dev/ref_upstream_sdp_batch.py inst/tinytest/upstream_sdp_batch_data.R
"""

import sys

import numpy as np
from scipy import sparse


def _make_psd_svec(mat_dim, rng):
    """Generate a random PSD matrix and return its svec representation."""
    L = rng.standard_normal((mat_dim, mat_dim)) * 0.5
    M = L @ L.T + 0.1 * np.eye(mat_dim)
    svec = []
    for j in range(mat_dim):
        for i in range(j, mat_dim):
            if i == j:
                svec.append(M[i, j])
            else:
                svec.append(M[i, j] * np.sqrt(2))
    return np.array(svec)


def _make_inverse_matrix_problem(n_mat=3, seed=42):
    """Build a Schur complement SDP: find X s.t. [[A, I], [I, X]] >> 0.

    Returns (n_vars, m, A, b, b_sparsity_pattern).
    """
    rng = np.random.default_rng(seed)
    L = rng.standard_normal((n_mat, n_mat)) * 0.5
    A_mat = L @ L.T + 2.0 * np.eye(n_mat)

    mat_dim = 2 * n_mat
    svec_dim = mat_dim * (mat_dim + 1) // 2

    def svec_idx(i, j):
        if i < j:
            i, j = j, i
        return j * mat_dim - j * (j - 1) // 2 + (i - j)

    n_vars = n_mat * (n_mat + 1) // 2
    rows, cols, vals = [], [], []
    x_idx = 0
    for col_x in range(n_mat):
        for row_x in range(col_x, n_mat):
            svec_row = svec_idx(n_mat + row_x, n_mat + col_x)
            rows.append(svec_row)
            cols.append(x_idx)
            if row_x == col_x:
                vals.append(-1.0)
            else:
                vals.append(-np.sqrt(2))
            x_idx += 1

    m = svec_dim
    A_sparse = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n_vars))

    b = np.zeros(m)
    for col_b in range(n_mat):
        for row_b in range(col_b, n_mat):
            idx = svec_idx(row_b, col_b)
            if row_b == col_b:
                b[idx] = A_mat[row_b, col_b]
            else:
                b[idx] = A_mat[row_b, col_b] * np.sqrt(2)
    for i in range(n_mat):
        idx = svec_idx(n_mat + i, i)
        b[idx] = np.sqrt(2)

    b_sparsity_pattern = [abs(float(v)) > 0 for v in b]

    return n_vars, m, A_sparse, b, b_sparsity_pattern


def _make_block_diagonal_psd_problem(n_blocks=3, block_size=2):
    """Build a sparse PSD problem with block-diagonal structure.

    Returns (n_vars, m, A).
    """
    mat_dim = n_blocks * block_size
    svec_dim = mat_dim * (mat_dim + 1) // 2

    def svec_idx(i, j):
        """Upper-triangular svec index for (i, j) with i >= j."""
        if i < j:
            i, j = j, i
        return j * mat_dim - j * (j - 1) // 2 + (i - j)

    entries_per_block = block_size * (block_size + 1) // 2
    n_vars = n_blocks * entries_per_block

    rows, cols, vals = [], [], []
    var_idx = 0
    for blk in range(n_blocks):
        offset = blk * block_size
        for col_b in range(block_size):
            for row_b in range(col_b, block_size):
                svec_row = svec_idx(offset + row_b, offset + col_b)
                rows.append(svec_row)
                cols.append(var_idx)
                if row_b == col_b:
                    vals.append(-1.0)
                else:
                    vals.append(-np.sqrt(2))
                var_idx += 1

    m = svec_dim
    A_sparse = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n_vars))
    return n_vars, m, A_sparse


def triplets(A):
    """The nonzero entries of A: row and column (counted from 1) and value."""
    coo = sparse.coo_matrix(A)
    return {"A_i": coo.row + 1, "A_j": coo.col + 1, "A_x": coo.data}


data = {}

# --- TestBatchSDPForward.test_batch_sdp_parity_multi_problem ---------------------
rng = np.random.default_rng(42)
n, m, batch_size = 6, 6, 4
bs = np.array([_make_psd_svec(3, rng) for _ in range(batch_size)])
qs = rng.standard_normal((batch_size, n)) * 0.1
data["test_batch_sdp_parity_multi_problem"] = {"bs": bs.T, "qs": qs.T}

# --- TestBatchSDPForward.test_chordal_decomposition_batch ------------------------
mat_dim = 6
batch_size = 2
rng = np.random.default_rng(42)
bs = np.array([_make_psd_svec(mat_dim, rng) for _ in range(batch_size)])
idx = 0
for j in range(mat_dim):
    for i in range(j, mat_dim):
        block_i = 0 if i < 3 else 1
        block_j = 0 if j < 3 else 1
        if block_i != block_j:
            bs[:, idx] = 0.0
        idx += 1
data["test_chordal_decomposition_batch"] = {"bs": bs.T}

# --- _make_inverse_matrix_problem() ---------------------------------------------
n_vars, m, A, b, b_sparsity_pattern = _make_inverse_matrix_problem()
entry = {"n_vars": n_vars, "m": m}
entry.update(triplets(A))
entry["b"] = b
entry["b_sparsity_pattern"] = np.array(b_sparsity_pattern, dtype=bool)
data["inverse_matrix_problem"] = entry

# --- TestChordalWithNonzeroB.test_inverse_matrix_varied_b ------------------------
batch_size = 4
n_mat = 3
mat_dim = 2 * n_mat


def svec_idx(i, j):
    if i < j:
        i, j = j, i
    return j * mat_dim - j * (j - 1) // 2 + (i - j)


bs = np.zeros((batch_size, m))
for k in range(batch_size):
    rng_k = np.random.default_rng(100 + k)
    Lk = rng_k.standard_normal((n_mat, n_mat)) * 0.5
    Ak = Lk @ Lk.T + 2.0 * np.eye(n_mat)
    for col_b in range(n_mat):
        for row_b in range(col_b, n_mat):
            idx = svec_idx(row_b, col_b)
            bs[k, idx] = Ak[row_b, col_b] if row_b == col_b else Ak[row_b, col_b] * np.sqrt(2)
    for i in range(n_mat):
        idx = svec_idx(n_mat + i, i)
        bs[k, idx] = np.sqrt(2)
data["test_inverse_matrix_varied_b"] = {"bs": bs.T}

# --- TestBSparsityPatternEnablesDecomposition ------------------------------------
# 3 blocks of size 2; qs of test_with_true_b_sparsity_enables_decomposition and
# of test_without_b_sparsity_still_solves (the same draws).
n_vars, m, A = _make_block_diagonal_psd_problem(n_blocks=3, block_size=2)
entry = {"n_vars": n_vars, "m": m}
entry.update(triplets(A))
rng = np.random.default_rng(123)
entry["qs"] = (rng.standard_normal((2, n_vars)) * 0.1).T
data["block_diagonal_3_2"] = entry

# 4 blocks of size 3; qs of test_larger_block_diagonal.
n_vars, m, A = _make_block_diagonal_psd_problem(n_blocks=4, block_size=3)
entry = {"n_vars": n_vars, "m": m}
entry.update(triplets(A))
rng = np.random.default_rng(456)
entry["qs"] = (rng.standard_normal((2, n_vars)) * 0.1).T
data["block_diagonal_4_3"] = entry

# --- TestBatchSDPBackward --------------------------------------------------------
n, m = 6, 6
for name, seed, seed2 in [
    ("test_batch_sdp_backward_dq", 42, 100),
    ("test_batch_sdp_backward_db", 43, 101),
    ("test_batch_sdp_backward_dP", 44, 102),
]:
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(n) * 0.1
    rng2 = np.random.default_rng(seed2)
    dx_bar = rng2.standard_normal(n)
    dz_bar = rng2.standard_normal(m)
    data[name] = {"q": q, "dx_bar": dx_bar, "dz_bar": dz_bar}


def r_value(v, indent):
    """R code for a number, an array or a dictionary of them."""
    if isinstance(v, dict):
        pad = " " * (indent + 2)
        items = ["%s%s = %s" % (pad, k, r_value(x, indent + 2)) for k, x in v.items()]
        return "list(\n" + ",\n".join(items) + "\n" + " " * indent + ")"
    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return "%dL" % v
    if isinstance(v, (float, np.floating)):
        return "%.17g" % v
    a = np.asarray(v)
    if a.dtype == bool:
        cells = ["TRUE" if t else "FALSE" for t in a.ravel()]
        empty = "logical()"
    elif np.issubdtype(a.dtype, np.integer):
        cells = ["%dL" % t for t in a.ravel()]
        empty = "integer()"
    else:
        cells = ["%.17g" % t for t in a.ravel()]
        empty = "numeric()"
    if not cells:
        return empty
    pad = " " * (indent + 2)
    per_line = 4 if a.dtype == float else 12
    rows = [", ".join(cells[k : k + per_line]) for k in range(0, len(cells), per_line)]
    body = "c(\n" + ",\n".join(pad + r for r in rows) + "\n" + " " * indent + ")"
    if a.ndim == 1:
        return body
    return "matrix(%s, %d, %d, byrow = TRUE)" % (body, a.shape[0], a.shape[1])


def main(path):
    lines = [
        "## Generated by dev/ref_upstream_sdp_batch.py; do not edit.",
        "## Data that Moreau's packages/moreau/tests/python/test_sdp_batch.py (tag",
        "## v0.5.0) draws from numpy's random number generator, and the sparse",
        "## matrices its helper functions build. Batched data: one problem per column.",
        "upstream_sdp_batch_data <- " + r_value(data, 0),
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
