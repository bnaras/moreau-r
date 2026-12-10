## Port of Moreau's packages/moreau/tests/python/
## test_backward_requires_solution.py (tag v0.5.0, Apache License 2.0): the
## same problem, assertions and tolerances. The class TestNumpy of that file:
## differentiating a problem that has no solution is an error, unless the
## loss does not depend on that problem.
##
## The problem is x >= 1, x <= u with objective x^2 / 2. With u = 2 it is
## feasible; with u = 0 it is primal infeasible.
##
## Not ported:
## - TestHelper (6 tests): they call _check_backward_statuses(), a private
##   function of the Python package. This package makes that check inside
##   moreau_backward(), where the tests below reach it.
## - TestTorch (7 tests), test_torch_batched_masked_failure_shared_PA: tests
##   of the torch interface.
## - TestJax (3 tests): tests of the JAX interface.
##
## The error messages are this package's own: "Cannot differentiate" where
## the Python package says "Cannot backpropagate", and "problem 2" (counted
## from 1) where it says "indices [1]" (counted from 0).

source("upstream_helpers.R", local = TRUE)

N <- 1L
M <- 2L
P <- matrix(1, N, N)
A <- matrix(c(-1, 1), M, N)
P_VALS <- 1
A_VALS <- c(-1, 1)
Q <- 0
B_FEAS <- c(-1, 2)
B_INFEAS <- c(-1, 0)
CONES <- moreau_cones(nonneg = 2)
SOLVERS <- c("ipm", "active_set")
MATCH <- "Cannot differentiate"

settings <- function(solver) {
  moreau_control(device = "cpu", solver = solver, enable_grad = TRUE)
}

## A batch of two problems: the first feasible, the second infeasible.
batched <- function(solver_type) {
  solver <- moreau_compiled_solver(P, A, CONES, batch_size = 2L,
                                   control = settings(solver_type))
  moreau_setup(solver, P_VALS, A_VALS)
  sol <- moreau_solve(solver, q = cbind(Q, Q), b = cbind(B_FEAS, B_INFEAS))
  expect_identical(sol$status[1], "Solved", info = solver_type)
  expect_identical(sol$status[2], "PrimalInfeasible", info = solver_type)
  solver
}

## @moreau test_backward_requires_solution.py::TestNumpy::test_single_infeasible_raises
for (solver_type in SOLVERS) {
  solver <- moreau_solver(P, Q, A, B_INFEAS, CONES, control = settings(solver_type))
  sol <- moreau_solve(solver)
  expect_identical(sol$status, "PrimalInfeasible", info = solver_type)
  expect_error(moreau_backward(solver, rep(1, N)), MATCH, info = solver_type)
}

## @moreau test_backward_requires_solution.py::TestNumpy::test_batched_used_failure_raises
for (solver_type in SOLVERS) {
  solver <- batched(solver_type)
  expect_error(moreau_backward(solver, matrix(1, N, 2)), "problem 2", info = solver_type)
}

## @moreau test_backward_requires_solution.py::TestNumpy::test_batched_masked_failure_passes
for (solver_type in SOLVERS) {
  solver <- batched(solver_type)
  grads <- moreau_backward(solver, cbind(1, 0))
  ## x* = 1 is pinned by x >= 1, so dx*/db[1] = -1.
  expect_true(allclose(grads$db[, 1], c(-1, 0), atol = 1e-6), info = solver_type)
}

## @moreau test_backward_requires_solution.py::TestNumpy::test_batched_failure_used_through_dz_raises
for (solver_type in SOLVERS) {
  solver <- batched(solver_type)
  dz <- matrix(0, M, 2)
  dz[1, 2] <- 1
  expect_error(moreau_backward(solver, matrix(0, N, 2), dz = dz), "problem 2",
               info = solver_type)
}
