"""Data of the ported upstream test test_direct_cone_kkt.py, for R.

Moreau's packages/moreau/tests/python/test_direct_cone_kkt.py (tag v0.5.0)
builds its problems with numpy random numbers, in the helper module
cone_test_utils.py of the same directory: problems whose optimum is known
("planted"), with one direct cone and one slack cone per cone kind. R cannot
draw the same random numbers, so this script builds the problems exactly as
upstream does and writes them, with the random numbers of the directional
derivative test, as an R list to
inst/tinytest/upstream_direct_cone_kkt_data.R.

The functions between the two marker lines are copied from Moreau's
cone_test_utils.py (tag v0.5.0; Copyright, the Moreau authors; Apache
License, Version 2.0), without the methods of KKTProblem, which the R test
file ports.

Run from a directory whose Python environment has moreau 0.5.0:
    uv run --offline python dev/ref_upstream_direct_cone_kkt.py \
        inst/tinytest/upstream_direct_cone_kkt_data.R
"""

import sys
from dataclasses import dataclass

import moreau
import numpy as np
from scipy import sparse

# ----- copied from cone_test_utils.py (Moreau v0.5.0) -----------------------

# Canonical slack order, with multiple sizes for the dimension-dependent paths.
CONE_CASES = ("nonneg", "soc3", "soc6", "psd2", "psd3", "exp", "power", "gen_power")


def svec(matrix):
    return np.array(
        [
            matrix[i, j] * (1 if i == j else np.sqrt(2))
            for j in range(len(matrix))
            for i in range(j + 1)
        ]
    )


def complementary_pair(case):
    """Analytic complementary points, independent of solver outputs/projections."""
    if case == "nonneg":
        x, z, params = np.array([0.0, 1.3, 0.0]), np.array([0.7, 0.0, 1.1]), {}
        kind = case
    elif case.startswith("soc"):
        tail = np.linspace(-0.7, 0.9, int(case[3:]) - 1)
        norm = np.linalg.norm(tail)
        x, z = np.r_[norm, tail], np.r_[1.0, -tail / norm]
        kind, params = "soc", {}
    elif case.startswith("psd"):
        k = int(case[3:])
        Q, _ = np.linalg.qr(np.random.default_rng(k).normal(size=(k, k)))
        x = svec((Q[:, 1:] * np.arange(1, k)) @ Q[:, 1:].T)
        z = svec(np.outer(Q[:, 0], Q[:, 0]))
        kind, params = "psd_triangle", {"psd_k": k}
    elif case == "exp":
        t, y = 0.2, 1.3
        x = np.array([t * y, y, y * np.exp(t)])
        z = np.array([-np.exp(t), np.exp(t) * (t - 1), 1.0])
        kind, params = case, {}
    else:
        alpha = np.array([0.3, 0.7]) if case == "power" else np.array([0.2, 0.3, 0.5])
        head = np.linspace(0.8, 1.4, len(alpha))
        radius = np.prod(head**alpha)
        direction = np.array([1.0]) if case == "power" else np.array([0.6, -0.8])
        x = np.r_[head, radius * direction]
        z = np.r_[alpha * radius / head, -direction]
        kind = case
        params = {"alpha": 0.3} if case == "power" else {"alphas": alpha.tolist(), "dim2": 2}
    spec = moreau.DirectConeSpec(kind=kind, indices=list(range(len(x))), **params)
    return spec, x, z


def slack_cones(specs, *, zero=0, direct=()):
    return moreau.Cones(
        num_zero_cones=zero,
        num_nonneg_cones=sum(len(c.indices) for c in specs if c.kind == "nonneg"),
        so_cone_dims=[len(c.indices) for c in specs if c.kind == "soc"],
        psd_dims=[c.psd_k for c in specs if c.kind == "psd_triangle"],
        num_exp_cones=sum(c.kind == "exp" for c in specs),
        power_alphas=[c.alpha for c in specs if c.kind == "power"],
        gen_power_cone_params=[(c.alphas, c.dim2) for c in specs if c.kind == "gen_power"],
        dir_cones=list(direct),
    )


@dataclass
class KKTProblem:
    P: object
    q: np.ndarray
    A: object
    b: np.ndarray
    cones: moreau.Cones
    slack_specs: list
    optimum: moreau.WarmStart


def planted_problem(cases=CONE_CASES, seed=17):
    pairs = [complementary_pair(case) for case in cases]
    size = sum(len(x) for _, x, _ in pairs)
    n, m = 2 * size + 2, size + 1
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    indices, free = permutation[:size], permutation[size:]
    x = rng.uniform(-0.3, 0.3, n)
    direct, slack, zx, s, z = [], [], [], [np.array([0.0])], [np.array([0.7])]
    offset = 0
    for i, (spec, u, v) in enumerate(pairs):
        slots = indices[offset : offset + len(u)]
        direct.append(spec.model_copy(update={"indices": slots.tolist()}))
        slack.append(spec)
        x[slots] = u * (1 + i / 8)
        zx.append(v * (0.7 + i / 9))
        s.append(u * (0.8 + i / 7))
        z.append(v * (1.2 + i / 6))
        offset += len(u)
    s, z, zx = np.concatenate(s), np.concatenate(z), np.concatenate(zx)
    H = rng.normal(size=(n, n)) / np.sqrt(n)
    P = sparse.csr_matrix(np.diag(np.geomspace(0.5, 12.0, n)) + 0.2 * H.T @ H)
    A = rng.normal(scale=0.08, size=(m, n))
    A[:, free[:m]] += np.diag(np.geomspace(0.4, 3.0, m))
    A = sparse.csr_matrix(A)
    q = -P @ x - A.T @ z
    q[indices] += zx
    return KKTProblem(
        P,
        q,
        A,
        A @ x + s,
        slack_cones(slack, zero=1, direct=direct),
        slack,
        moreau.WarmStart(x=x, s=s, z=z, z_x=zx),
    )


# ----- end of the copy -------------------------------------------------------

# The case sets of test_direct_cone_kkt.py: each case alone, all of them, and
# the reordered set of test_all_cones_directional_derivatives.
REORDERED = (
    "nonneg",
    "soc7",
    "soc3",
    "soc5",
    "soc4",
    "psd3",
    "psd2",
    "exp",
    "power",
    "gen_power",
    "gen_power",
)
CASE_SETS = {c: (c,) for c in CONE_CASES}
CASE_SETS["all"] = CONE_CASES
CASE_SETS["multiple_reordered_cones"] = REORDERED


def r_vec(values, indent, per_line=4):
    """An R c(...) of doubles, each printed so that it reads back exactly."""
    values = [repr(float(v)) for v in np.asarray(values, dtype=float).ravel()]
    if not values:
        return "numeric(0)"
    pad = " " * indent
    lines = [
        pad + "  " + ", ".join(values[i : i + per_line]) for i in range(0, len(values), per_line)
    ]
    return "c(\n" + ",\n".join(lines) + "\n" + pad + ")"


def r_spec(spec):
    """One direct cone as an R list: kind, 1-based indices, parameters."""
    kind = "psd" if spec.kind == "psd_triangle" else spec.kind
    parts = [
        f'kind = "{kind}"',
        "indices = c(" + ", ".join(f"{i + 1}L" for i in spec.indices) + ")",
    ]
    if spec.kind == "power":
        parts.append(f"alpha = {spec.alpha!r}")
    if spec.kind == "gen_power":
        parts.append("alpha = c(" + ", ".join(repr(float(a)) for a in spec.alphas) + ")")
        parts.append(f"dim2 = {spec.dim2}L")
    return "list(" + ", ".join(parts) + ")"


def r_problem(name, problem):
    P = problem.P.toarray()
    A = problem.A.toarray()
    n, m = len(problem.q), len(problem.b)
    # P and A must be dense: R takes the nonzero entries of a matrix as the
    # sparsity pattern. P is written in full: upstream computes it as
    # D + 0.2 * H' H, whose two triangles differ in the last digit.
    assert problem.P.nnz == n * n and problem.A.nnz == m * n
    # The slack cones have the kinds and sizes of the direct cones, in the
    # same order.
    for d, s in zip(problem.cones.dir_cones, problem.slack_specs):
        assert d.kind == s.kind and len(d.indices) == len(s.indices)
    out = [f"    {name} = list("]
    out.append(f"      n = {n}L, m = {m}L,")
    # Column by column, as matrix() fills.
    out.append("      P = " + r_vec(P.T, 6) + ",")
    out.append("      q = " + r_vec(problem.q, 6) + ",")
    out.append("      A = " + r_vec(A.T, 6) + ",")
    out.append("      b = " + r_vec(problem.b, 6) + ",")
    out.append("      dir_cones = list(")
    out.append(",\n".join("        " + r_spec(c) for c in problem.cones.dir_cones))
    out.append("      ),")
    out.append("      optimum = list(")
    out.append("        x = " + r_vec(problem.optimum.x, 8) + ",")
    out.append("        s = " + r_vec(problem.optimum.s, 8) + ",")
    out.append("        z = " + r_vec(problem.optimum.z, 8) + ",")
    out.append("        z_x = " + r_vec(problem.optimum.z_x, 8))
    out.append("      )")
    out.append("    )")
    return "\n".join(out)


def normal_stream(problems):
    """The standard normal numbers of test_all_cones_directional_derivatives.

    The test draws, from default_rng(42) and in this order: the upstream
    gradient (of the length of the output), H (n by n), the direction of A
    (m by n, scale 0.03), of q (n) and of b (m). One stream of standard
    normal numbers gives them all; this is checked here for every case set
    and output of the test.
    """
    sizes = {}
    for name in ("all", "multiple_reordered_cones"):
        p = problems[name]
        n, m = len(p.q), len(p.b)
        sizes[name] = (n, m, {"x": n, "s": m, "z": m, "z_x": len(p.optimum.z_x)})
    length = max(max(k.values()) + n * n + m * n + n + m for n, m, k in sizes.values())
    stream = np.random.default_rng(42).normal(size=length)
    for n, m, outputs in sizes.values():
        for k in outputs.values():
            rng = np.random.default_rng(42)
            upstream = rng.normal(size=k)
            H = rng.normal(size=(n, n))
            dA = rng.normal(scale=0.03, size=(m, n))
            dq = rng.normal(size=n)
            db = rng.normal(size=m)
            o = 0
            assert np.array_equal(upstream, stream[o : o + k])
            o += k
            assert np.array_equal(H, stream[o : o + n * n].reshape(n, n))
            o += n * n
            assert np.array_equal(dA, 0.03 * stream[o : o + m * n].reshape(m, n))
            o += m * n
            assert np.array_equal(dq, stream[o : o + n])
            o += n
            assert np.array_equal(db, stream[o : o + m])
    return stream


def main(path):
    problems = {name: planted_problem(cases) for name, cases in CASE_SETS.items()}
    stream = normal_stream(problems)
    out = [
        "## Generated by dev/ref_upstream_direct_cone_kkt.py with moreau "
        + moreau.__version__
        + " and numpy "
        + np.__version__
        + ".",
        "## Do not edit by hand.",
        "##",
        "## The problems of Moreau's test_direct_cone_kkt.py (tag v0.5.0), which",
        "## upstream builds with numpy random numbers: problems with a known",
        "## optimum. P and A are given column by column, as matrix() fills.",
        "## normal_stream holds the first standard normal numbers of",
        "## numpy's default_rng(42), which test_all_cones_directional_derivatives",
        "## uses for its directions. gen_power_q is numpy.linspace(-1.7, 0.6, 8).",
        "upstream_direct_cone_kkt_data <- list(",
        "  gen_power_q = " + r_vec(np.linspace(-1.7, 0.6, 8), 2) + ",",
        "  normal_stream = " + r_vec(stream, 2, per_line=5) + ",",
        "  problems = list(",
        ",\n".join(r_problem(name, p) for name, p in problems.items()),
        "  )",
        ")",
    ]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {path}: {len(problems)} problems, {len(stream)} normal numbers")


if __name__ == "__main__":
    main(sys.argv[1])
