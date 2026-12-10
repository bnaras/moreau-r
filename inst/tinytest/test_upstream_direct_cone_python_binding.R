## Port of Moreau's
## packages/moreau-cpu/tests/python/test_direct_cone_python_binding.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Differences of the interface, not of the tests: the Python tests call the
## single-problem solver of the crate (DefaultSolver) and turn its presolve
## off; here the problems go through moreau(), which has no such setting.
## The presolve only removes rows whose right-hand side is infinite, and
## these problems have none.
##
## Not ported: test_xcone_pyclass_repr, which tests how Python prints the
## cone classes of the crate.

source("upstream_helpers.R", local = TRUE)

## Python's str(status).endswith("Solved"): "Solved" or "AlmostSolved".
ends_with_solved <- function(status) endsWith(status, "Solved")

## minimize x' P x / 2 + q' x  s.t.  x >= 0, as a direct cone on all of x.
direct_x_solve_nonneg <- function(P, q, n) {
  moreau(P, q, A = matrix(0, 0, n), b = numeric(0),
         cones = moreau_cones(dir_cones = moreau_dir_cone("nonneg", seq_len(n))))
}

## The same problem with a slack: -x + s = 0, s >= 0.
slack_solve_nonneg <- function(P, q, n) {
  moreau(P, q, A = -diag(n), b = numeric(n), cones = moreau_cones(nonneg = n))
}

## @moreau test_direct_cone_python_binding.py::test_nonneg_direct_x_active_constraint
## minimize x^2 / 2 + 2 x  s.t.  x >= 0: x = 0
sol <- direct_x_solve_nonneg(matrix(1), 2, 1L)
expect_true(ends_with_solved(sol$status))
expect_true(abs(sol$x[1]) < 1e-6)

## @moreau test_direct_cone_python_binding.py::test_nonneg_direct_x_matches_slack_3d
## Three variables, P = 2 I, q = (-1, 2, -0.5).
P <- 2 * diag(3)
q <- c(-1, 2, -0.5)
slack <- slack_solve_nonneg(P, q, 3L)
direct <- direct_x_solve_nonneg(P, q, 3L)
expect_true(ends_with_solved(slack$status))
expect_true(ends_with_solved(direct$status))
expect_true(allclose(slack$x, direct$x, atol = 1e-6))

## @moreau test_direct_cone_python_binding.py::test_soc_direct_x_matches_slack
## minimize x' x / 2 + (1, 2, 0)' x  s.t.  x in the second-order cone of 3.
## The constraint is active.
n <- 3L
P <- diag(n)
q <- c(1, 2, 0)
slack_sol <- moreau(P, q, A = -diag(n), b = numeric(n), cones = moreau_cones(soc = n))
dx_sol <- moreau(P, q, A = matrix(0, 0, n), b = numeric(0),
                 cones = moreau_cones(dir_cones = moreau_dir_cone("soc", seq_len(n))))
expect_true(ends_with_solved(slack_sol$status))
expect_true(ends_with_solved(dx_sol$status))
expect_true(allclose(slack_sol$x, dx_sol$x, atol = 1e-6))
