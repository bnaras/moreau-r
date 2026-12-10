"""Data for the port of Moreau's hardening tests of the semidefinite cone.

Moreau's packages/moreau/tests/python/test_sdp_hardening.py (tag v0.5.0)
draws its right-hand sides, linear terms and loss gradients from numpy's
random number generator. R cannot repeat those draws, so this script builds
the data exactly as that file does and writes them as R code, which
inst/tinytest/test_upstream_sdp_hardening.R reads.

The functions and constructions below are copied from that file (Apache
License 2.0).

Run from an environment that has `numpy` installed:

    python dev/ref_upstream_sdp_hardening.py inst/tinytest/upstream_sdp_hardening_data.R
"""

import sys

import numpy as np


def _svec_dim(n):
    """Number of svec entries for an n×n symmetric matrix."""
    return n * (n + 1) // 2


def _dense_to_svec(M):
    """Convert dense symmetric matrix to svec (upper-triangular, col-major)."""
    n = M.shape[0]
    svec = []
    for j in range(n):
        for i in range(j + 1):  # i <= j: upper triangle, column-major
            if i == j:
                svec.append(M[i, j])
            else:
                svec.append(M[i, j] * np.sqrt(2))
    return np.array(svec)


def _make_random_psd(n, rng, cond=None):
    """Generate a random n×n PSD matrix. If cond is set, control condition number."""
    L = rng.standard_normal((n, n)) * 0.3
    M = L @ L.T + 0.1 * np.eye(n)
    if cond is not None:
        eigvals, eigvecs = np.linalg.eigh(M)
        # Rescale eigenvalues to desired condition number
        eigvals = np.linspace(1.0 / cond, 1.0, n)
        M = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return M


data = {}

# --- TestLargePSD.test_large_psd_forward -----------------------------------------
entry = {}
for mat_dim in [10, 16, 20]:
    rng = np.random.default_rng(42 + mat_dim)
    b_mat = _make_random_psd(mat_dim, rng)
    entry["b_%d" % mat_dim] = _dense_to_svec(b_mat)
data["test_large_psd_forward"] = entry

# --- TestLargePSD.test_large_psd_backward ----------------------------------------
entry = {}
for mat_dim in [10, 16]:
    sd = _svec_dim(mat_dim)
    rng = np.random.default_rng(100 + mat_dim)
    q = rng.standard_normal(sd) * 0.01
    b_mat = _make_random_psd(mat_dim, rng) * 3.0
    b = _dense_to_svec(b_mat)
    dx_bar = rng.standard_normal(sd)
    entry["dim_%d" % mat_dim] = {"q": q, "b": b, "dx_bar": dx_bar}
data["test_large_psd_backward"] = entry

# --- TestHeterogeneousPSD.test_three_different_psd_cones -------------------------
dims = [2, 5, 3]
rng = np.random.default_rng(77)
b_parts = []
for d in dims:
    b_parts.append(_dense_to_svec(_make_random_psd(d, rng)))
data["test_three_different_psd_cones"] = {"b": np.concatenate(b_parts)}

# --- TestHeterogeneousPSD.test_four_psd_cones_with_equality ----------------------
dims = [1, 4, 2, 7]
svec_dims = [_svec_dim(d) for d in dims]
m_psd = sum(svec_dims)
n = m_psd
rng = np.random.default_rng(88)
q = rng.standard_normal(n) * 0.01
b_parts = []
for d in dims:
    b_parts.append(_dense_to_svec(_make_random_psd(d, rng)))
b_psd = np.concatenate(b_parts)
b_eq = np.array([b_psd[0], b_psd[svec_dims[0]]])
data["test_four_psd_cones_with_equality"] = {"q": q, "b": np.concatenate([b_eq, b_psd])}

# --- TestHeterogeneousPSD.test_heterogeneous_psd_backward ------------------------
dims = [2, 3]
svec_dims = [_svec_dim(d) for d in dims]
m = sum(svec_dims)
n = m
rng = np.random.default_rng(55)
q = rng.standard_normal(n) * 0.1
b_parts = [_dense_to_svec(_make_random_psd(d, rng)) for d in dims]
b = np.concatenate(b_parts)
dx_bar = rng.standard_normal(n)
data["test_heterogeneous_psd_backward"] = {"q": q, "b": b, "dx_bar": dx_bar}

# --- TestPSDMixedCones.test_psd_plus_soc -----------------------------------------
rng = np.random.default_rng(33)
b_psd = _dense_to_svec(_make_random_psd(2, rng))
b_soc = np.array([2.0, 0.5, 0.5])
data["test_psd_plus_soc"] = {"b": np.concatenate([b_psd, b_soc])}

# --- TestPSDMixedCones.test_psd_plus_exp -----------------------------------------
rng = np.random.default_rng(44)
b_psd = _dense_to_svec(_make_random_psd(2, rng))
b_exp = np.array([0.5, 1.0, 2.0])
data["test_psd_plus_exp"] = {"b": np.concatenate([b_psd, b_exp])}

# --- TestPSDMixedCones.test_psd_soc_nonneg_zero ----------------------------------
rng = np.random.default_rng(99)
b_zero = np.array([1.0])
b_nonneg = np.array([1.0, 2.0])
b_soc = np.array([3.0, 0.5, 0.5])
b_psd = _dense_to_svec(_make_random_psd(3, rng))
data["test_psd_soc_nonneg_zero"] = {"b": np.concatenate([b_zero, b_nonneg, b_soc, b_psd])}

# --- TestPSDMixedCones.test_psd_soc_backward -------------------------------------
n = _svec_dim(2) + 3
rng = np.random.default_rng(66)
q = rng.standard_normal(n) * 0.1
b_psd = _dense_to_svec(_make_random_psd(2, rng))
b_soc = np.array([2.0, 0.3, 0.3])
b = np.concatenate([b_psd, b_soc])
dx_bar = rng.standard_normal(n)
data["test_psd_soc_backward"] = {"q": q, "b": b, "dx_bar": dx_bar}

# --- TestPSDInfeasibility.test_primal_infeasible_contradictory_equality ----------
sd = _svec_dim(2)
m = 2 + sd
b = np.zeros(m)
b[0] = 1.0
b[1] = 2.0
b[2:] = _dense_to_svec(_make_random_psd(2, np.random.default_rng(11)))
data["test_primal_infeasible_contradictory_equality"] = {"b": b}

# --- TestPSDNumericalEdgeCases.test_near_singular_psd_target ---------------------
mat_dim = 4
rng = np.random.default_rng(200)
v = rng.standard_normal(mat_dim)
b_mat = np.outer(v, v) + 1e-8 * np.eye(mat_dim)
data["test_near_singular_psd_target"] = {"b": _dense_to_svec(b_mat)}

# --- TestPSDNumericalEdgeCases.test_high_condition_number ------------------------
rng = np.random.default_rng(201)
b_mat = _make_random_psd(5, rng, cond=1e6)
data["test_high_condition_number"] = {"b": _dense_to_svec(b_mat)}

# --- TestPSDNumericalEdgeCases.test_zero_objective_psd_feasibility ---------------
rng = np.random.default_rng(202)
b_mat = _make_random_psd(4, rng)
data["test_zero_objective_psd_feasibility"] = {"b": _dense_to_svec(b_mat)}

# --- TestPSDCudaCpuParity.test_parity_backward_psd3 ------------------------------
mat_dim = 3
sd = _svec_dim(mat_dim)
rng = np.random.default_rng(305)
q = rng.standard_normal(sd) * 0.1
b = _dense_to_svec(_make_random_psd(mat_dim, rng))
dx_bar = rng.standard_normal(sd)
data["test_parity_backward_psd3"] = {"q": q, "b": b, "dx_bar": dx_bar}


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
        "## Generated by dev/ref_upstream_sdp_hardening.py; do not edit.",
        "## Data that Moreau's packages/moreau/tests/python/test_sdp_hardening.py",
        "## (tag v0.5.0) draws from numpy's random number generator.",
        "upstream_sdp_hardening_data <- " + r_value(data, 0),
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
