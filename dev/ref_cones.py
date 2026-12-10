"""Reference solutions from Moreau's Python package for the R package tests.

Each problem here is built again, entry for entry, in a file under
inst/tinytest/. This script solves it with the Python package and writes the
solutions as R code, which the tests read.

Run from an environment that has the Python package `moreau` installed:

    python dev/ref_cones.py inst/tinytest/reference_python.R
"""

import sys

import numpy as np
from scipy import sparse
from scipy.linalg import block_diag

import moreau
from moreau import Cones, DirectConeSpec

SETTINGS = moreau.Settings(solver="ipm", device="cpu", verbose=False)
SQRT2 = np.sqrt(2.0)

problems = {}


def add(name, P, q, A, b, cones):
    n = len(q)
    P = np.zeros((n, n)) if P is None else np.asarray(P, dtype=float)
    A = np.asarray(A, dtype=float).reshape(len(b), n)
    problems[name] = (
        sparse.csr_array(P),
        np.asarray(q, dtype=float),
        sparse.csr_array(A),
        np.asarray(b, dtype=float),
        cones,
    )


def svec(M):
    """Upper triangle, column by column, off-diagonal entries times sqrt(2)."""
    k = M.shape[0]
    out = []
    for j in range(k):
        for i in range(j + 1):
            out.append(M[i, j] if i == j else SQRT2 * M[i, j])
    return np.array(out)


# --- Second-order cone -------------------------------------------------------
# x = (t, x1, x2): minimize t  s.t. x1 + x2 = 1, ||(x1 - 1, x2 - 2)|| <= t
add(
    "soc",
    None,
    [1, 0, 0],
    [[0, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    [1, 0, -1, -2],
    Cones(num_zero_cones=1, so_cone_dims=[3]),
)

# x = (t1, t2, y1, y2, y3): minimize t1 + t2 + 0.05 ||y||^2
# s.t. ||(y1 - 1, y2 + 1, y3 - 2)|| <= t1, |y1 + y2| <= t2
add(
    "soc_two",
    np.diag([0, 0, 0.1, 0.1, 0.1]),
    [1, 1, 0, 0, 0],
    [
        [-1, 0, 0, 0, 0],
        [0, 0, -1, 0, 0],
        [0, 0, 0, -1, 0],
        [0, 0, 0, 0, -1],
        [0, -1, 0, 0, 0],
        [0, 0, -1, -1, 0],
    ],
    [0, -1, 1, -2, 0, 0],
    Cones(so_cone_dims=[4, 2]),
)

# --- Positive semidefinite cone ----------------------------------------------
# x = svec(X), X 3 by 3: minimize tr(C X)  s.t. tr(X) = 1, X psd
C = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 3.0]])
TRACE_ROW = [1, 0, 1, 0, 0, 1]
add(
    "psd",
    None,
    svec(C),
    np.vstack([TRACE_ROW, -np.eye(6)]),
    np.concatenate([[1.0], np.zeros(6)]),
    Cones(num_zero_cones=1, psd_dims=[3]),
)

# x = lambda: maximize lambda  s.t. T - lambda I psd, T tridiagonal 4 by 4.
# The zero pattern of the slack lets the solver split the cone.
T = np.array(
    [
        [4.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, 0.5],
        [0.0, 0.0, 0.5, 1.0],
    ]
)
add(
    "psd_sparse",
    None,
    [-1],
    svec(np.eye(4)).reshape(10, 1),
    svec(T),
    Cones(psd_dims=[4]),
)

# --- Exponential cone ---------------------------------------------------------
# x = (u1, v1, w1, u2, v2, w2): maximize u1 + u2
# s.t. v1 = 1, w1 = 2, v2 = 2, w2 = 3, w >= v exp(u / v) for each triple
EXP_ZERO = np.zeros((4, 6))
EXP_ZERO[0, 1] = EXP_ZERO[1, 2] = EXP_ZERO[2, 4] = EXP_ZERO[3, 5] = 1
add(
    "exp",
    None,
    [-1, 0, 0, -1, 0, 0],
    np.vstack([EXP_ZERO, -np.eye(6)]),
    np.concatenate([[1, 2, 2, 3], np.zeros(6)]),
    Cones(num_zero_cones=4, num_exp_cones=2),
)

# --- Power cone ---------------------------------------------------------------
# x = (a1, b1, c1, a2, b2, c2): maximize c1 + c2
# s.t. a1 = 2, b1 = 3, a2 = 1.5, b2 = 0.5, a^alpha b^(1 - alpha) >= |c|
POW_ZERO = np.zeros((4, 6))
POW_ZERO[0, 0] = POW_ZERO[1, 1] = POW_ZERO[2, 3] = POW_ZERO[3, 4] = 1
add(
    "power",
    None,
    [0, 0, -1, 0, 0, -1],
    np.vstack([POW_ZERO, -np.eye(6)]),
    np.concatenate([[2, 3, 1.5, 0.5], np.zeros(6)]),
    Cones(num_zero_cones=4, power_alphas=[0.3, 0.6]),
)

# --- Generalized power cone ---------------------------------------------------
# x = (p1, p2, p3, w1, w2): maximize w1 + w2
# s.t. p = (1, 2, 3), p1^0.2 p2^0.3 p3^0.5 >= ||w||
GP_ALPHA = [0.2, 0.3, 0.5]
GP_ZERO = np.hstack([np.eye(3), np.zeros((3, 2))])
add(
    "gen_power",
    None,
    [0, 0, 0, -1, -1],
    np.vstack([GP_ZERO, -np.eye(5)]),
    np.concatenate([[1, 2, 3], np.zeros(5)]),
    Cones(num_zero_cones=3, gen_power_cone_params=[(GP_ALPHA, 2)]),
)

# --- All slack cones in one problem -------------------------------------------
# Variables: the blocks of "soc", "psd", "exp", "power", "gen_power" and the
# two variables of a linear program, side by side. Rows: all equality rows,
# then the inequality rows of the linear program, then the cone rows in the
# order the solver requires.
LP_ROWS = np.array([[1.0, 2.0], [3.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
zero_blocks = [
    np.array([[0.0, 1.0, 1.0]]),
    np.array([TRACE_ROW], dtype=float),
    EXP_ZERO,
    POW_ZERO,
    GP_ZERO,
]
sizes = [3, 6, 6, 6, 5, 2]
A_zero = np.hstack([block_diag(*zero_blocks), np.zeros((13, 2))])
A_nonneg = np.hstack([np.zeros((4, 26)), LP_ROWS])
A_cone = np.hstack([-np.eye(26), np.zeros((26, 2))])
add(
    "all_slack",
    None,
    np.concatenate(
        [
            [1, 0, 0],
            svec(C),
            [-1, 0, 0, -1, 0, 0],
            [0, 0, -1, 0, 0, -1],
            [0, 0, 0, -1, -1],
            [-1, -1],
        ]
    ),
    np.vstack([A_zero, A_nonneg, A_cone]),
    np.concatenate(
        [
            [1],
            [1],
            [1, 2, 2, 3],
            [2, 3, 1.5, 0.5],
            [1, 2, 3],
            [4, 6, 0, 0],
            # The second-order cone holds (t, x1 - 1, x2 - 2).
            [0, -1, -2],
            np.zeros(23),
        ]
    ),
    Cones(
        num_zero_cones=13,
        num_nonneg_cones=4,
        so_cone_dims=[3],
        psd_dims=[3],
        num_exp_cones=2,
        power_alphas=[0.3, 0.6],
        gen_power_cone_params=[(GP_ALPHA, 2)],
    ),
)

# The same without the semidefinite block. On this problem R and Python agree
# to the last digits; with the block they differ slightly in some duals.
A_zero_np = np.hstack(
    [block_diag(zero_blocks[0], *zero_blocks[2:]), np.zeros((12, 2))]
)
add(
    "all_but_psd",
    None,
    np.concatenate(
        [
            [1, 0, 0],
            [-1, 0, 0, -1, 0, 0],
            [0, 0, -1, 0, 0, -1],
            [0, 0, 0, -1, -1],
            [-1, -1],
        ]
    ),
    np.vstack(
        [
            A_zero_np,
            np.hstack([np.zeros((4, 20)), LP_ROWS]),
            np.hstack([-np.eye(20), np.zeros((20, 2))]),
        ]
    ),
    np.concatenate(
        [
            [1],
            [1, 2, 2, 3],
            [2, 3, 1.5, 0.5],
            [1, 2, 3],
            [4, 6, 0, 0],
            [0, -1, -2],
            np.zeros(17),
        ]
    ),
    Cones(
        num_zero_cones=12,
        num_nonneg_cones=4,
        so_cone_dims=[3],
        num_exp_cones=2,
        power_alphas=[0.3, 0.6],
        gen_power_cone_params=[(GP_ALPHA, 2)],
    ),
)

# --- Direct cones --------------------------------------------------------------
# minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0 directly
add(
    "dir_nonneg",
    None,
    [-1, -1],
    LP_ROWS[:2],
    [4, 6],
    Cones(num_nonneg_cones=2, dir_cones=[DirectConeSpec(kind="nonneg", indices=[0, 1])]),
)

# minimize ||x - c||^2 / 2  s.t. x >= 0 directly; no rows at all
add(
    "dir_nonneg_no_rows",
    np.eye(3),
    [1, -2, 0.5],
    np.zeros((0, 3)),
    [],
    Cones(dir_cones=[DirectConeSpec(kind="nonneg", indices=[0, 1, 2])]),
)

# x = (y1, t, y2): minimize t  s.t. y1 + y2 = -2, ||(y1, y2)|| <= t directly
add(
    "dir_soc",
    None,
    [0, 1, 0],
    [[1, 0, 1]],
    [-2],
    Cones(num_zero_cones=1, dir_cones=[DirectConeSpec(kind="soc", indices=[1, 0, 2])]),
)

# x = svec(X): minimize tr(C X)  s.t. tr(X) = 1, X psd directly
add(
    "dir_psd",
    None,
    svec(C),
    [TRACE_ROW],
    [1],
    Cones(
        num_zero_cones=1,
        dir_cones=[DirectConeSpec(kind="psd_triangle", indices=list(range(6)), psd_k=3)],
    ),
)

# x = (u, v, w): maximize u  s.t. v = 1, w = 2, w >= v exp(u / v) directly
add(
    "dir_exp",
    None,
    [-1, 0, 0],
    [[0, 1, 0], [0, 0, 1]],
    [1, 2],
    Cones(num_zero_cones=2, dir_cones=[DirectConeSpec(kind="exp", indices=[0, 1, 2])]),
)

# x = (a, b, c): maximize c  s.t. a = 2, b = 3, a^0.3 b^0.7 >= |c| directly
add(
    "dir_power",
    None,
    [0, 0, -1],
    [[1, 0, 0], [0, 1, 0]],
    [2, 3],
    Cones(
        num_zero_cones=2,
        dir_cones=[DirectConeSpec(kind="power", indices=[0, 1, 2], alpha=0.3)],
    ),
)

# x = (p1, p2, p3, w1, w2): maximize w1 + w2  s.t. p = (1, 2, 3), cone directly
add(
    "dir_gen_power",
    None,
    [0, 0, 0, -1, -1],
    GP_ZERO,
    [1, 2, 3],
    Cones(
        num_zero_cones=3,
        dir_cones=[
            DirectConeSpec(kind="gen_power", indices=[0, 1, 2, 3, 4], alphas=GP_ALPHA, dim2=2)
        ],
    ),
)

# x = (svec(X), y1, y2, t, v1, v2): minimize tr(C X) + y1 + 2 y2 + t
# s.t. tr(X) = 1, y1 + y2 = 1, v1 + v2 = -2,
#      X psd through rows of A, ||v|| <= t and y >= 0 directly
MIX_ZERO = np.zeros((3, 11))
MIX_ZERO[0, :6] = TRACE_ROW
MIX_ZERO[1, 6:8] = 1
MIX_ZERO[2, 9:11] = 1
add(
    "dir_mixed",
    None,
    np.concatenate([svec(C), [1, 2], [1, 0, 0]]),
    np.vstack([MIX_ZERO, np.hstack([-np.eye(6), np.zeros((6, 5))])]),
    np.concatenate([[1, 1, -2], np.zeros(6)]),
    Cones(
        num_zero_cones=3,
        psd_dims=[3],
        dir_cones=[
            DirectConeSpec(kind="soc", indices=[8, 9, 10]),
            DirectConeSpec(kind="nonneg", indices=[6, 7]),
        ],
    ),
)


def r_vector(v):
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0:
        return "numeric(0)"
    return "c(" + ", ".join("%.17g" % t for t in v) + ")"


def main(path):
    lines = [
        "## Solutions from Moreau's Python package, version %s," % moreau.__version__,
        '## with solver = "ipm" and device = "cpu".',
        "## Generated by dev/ref_cones.py. Do not edit by hand.",
        "reference_python <- list(",
    ]
    entries = []
    for name, (P, q, A, b, cones) in problems.items():
        solver = moreau.Solver(P, q, A, b, cones, SETTINGS)
        sol = solver.solve()
        info = solver.info
        z_x = getattr(sol, "z_x", None)
        fields = [
            'status = "%s"' % info.status.name,
            "iterations = %dL" % info.iterations,
            "obj_val = %.17g" % info.obj_val,
            "x = " + r_vector(sol.x),
            "z = " + r_vector(sol.z),
            "s = " + r_vector(sol.s),
        ]
        if z_x is not None and np.size(z_x) > 0:
            fields.append("z_x = " + r_vector(z_x))
        entries.append("  %s = list(\n    %s\n  )" % (name, ",\n    ".join(fields)))
        print("%-20s %-8s iterations %3d  obj %.12g" % (name, info.status.name, info.iterations, info.obj_val))
    lines.append(",\n".join(entries))
    lines.append(")")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
