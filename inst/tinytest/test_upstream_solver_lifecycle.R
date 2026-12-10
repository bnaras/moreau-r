## Port of Moreau's packages/moreau/tests/python/test_solver_lifecycle.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; and
## what Python reads from solver.info (status, iterations, times, objective)
## is part of the solution here.
##
## Not ported:
## - TestSolverInfoLifecycle::test_info_none_before_solve and
##   TestCompiledSolverInfoLifecycle::test_info_none_before_solve: a solver
##   object of this package has no `info` that could be empty before a solve.
## - the torch and jax instances of
##   TestPSymmetryValidation::test_asymmetric_sparsity_pattern_rejected.

source("upstream_helpers.R", local = TRUE)

## A quadratic program with two variables: one equality and two inequalities.
d <- list(
  n = 2L,
  m = 3L,
  P = rbind(c(4, 1), c(1, 2)),
  P_values = c(4, 1, 1, 2),
  A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  A_values = c(1, 1, 1, 1),
  cones = moreau_cones(zero = 1, nonneg = 2),
  q = c(1, 1),
  b = c(1, 10, 10)
)

compiled <- function(batch_size) {
  moreau_compiled_solver(d$P, d$A, d$cones, batch_size = batch_size,
                         control = moreau_control(device = "cpu"))
}

## --- Solver for one problem ---------------------------------------------------

## @moreau test_solver_lifecycle.py::TestSolverInfoLifecycle::test_info_populated_after_solve
solver <- moreau_solver(d$P, d$q, d$A, d$b, cones = d$cones,
                        control = moreau_control(device = "cpu"))
info <- moreau_solve(solver)
expect_false(is.null(info))
expect_identical(info$status, "Solved")
expect_true(info$iterations > 0)
expect_true(info$solve_time >= 0)
expect_true(is.double(info$obj_val))

## @moreau test_solver_lifecycle.py::TestSolverInfoLifecycle::test_solver_properties
## The last assertion fails here: the construction time is a difference of
## proc.time(), which counts in milliseconds, and is 0 for a small problem.
solver <- moreau_solver(d$P, d$q, d$A, d$b, cones = d$cones,
                        control = moreau_control(device = "cpu"))
expect_identical(solver$n, 2L)
expect_identical(solver$m, 3L)
expect_true(solver$control$device %in% c("cpu", "cuda"))
expect_true(solver$construction_time > 0)

## --- Compiled solver ------------------------------------------------------------

## @moreau test_solver_lifecycle.py::TestCompiledSolverInfoLifecycle::test_info_populated_after_solve
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
info <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
expect_false(is.null(info))
## One status per problem.
expect_identical(length(info$status), 1L)
expect_identical(info$status[1], "Solved")

## @moreau test_solver_lifecycle.py::TestCompiledSolverInfoLifecycle::test_compiled_solver_properties
## The last assertion fails here, as for the solver for one problem.
solver <- compiled(2L)
expect_identical(solver$n, 2L)
expect_identical(solver$m, 3L)
expect_identical(solver$batch_size, 2L)
expect_true(solver$control$device %in% c("cpu", "cuda"))
expect_true(solver$construction_time > 0)

## --- Solving several times with one compiled solver -----------------------------

## @moreau test_solver_lifecycle.py::TestSequentialSolves::test_same_data_gives_same_result
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
sol1 <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
sol2 <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
expect_identical(sol1$status[1], "Solved")
expect_identical(sol2$status[1], "Solved")
expect_true(allclose(sol1$x, sol2$x, atol = 1e-8))

## @moreau test_solver_lifecycle.py::TestSequentialSolves::test_different_q_gives_different_result
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
sol1 <- moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(d$b))
sol2 <- moreau_solve(solver, q = cbind(c(2, 0.5)), b = cbind(d$b))
expect_identical(sol2$status[1], "Solved")
expect_false(allclose(sol1$x, sol2$x, rtol = 1e-5, atol = 1e-4))

## @moreau test_solver_lifecycle.py::TestSequentialSolves::test_re_setup_and_solve
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
sol1 <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
expect_identical(sol1$status[1], "Solved")
## Set up again with a very different P.
new_P_values <- c(2, 0, 0, 20)
moreau_setup(solver, new_P_values, d$A_values)
sol2 <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
expect_identical(sol2$status[1], "Solved")
expect_false(allclose(sol1$x, sol2$x, rtol = 1e-5, atol = 1e-4))

## @moreau test_solver_lifecycle.py::TestSequentialSolves::test_many_sequential_solves
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
ref_sol <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
expect_identical(ref_sol$status[1], "Solved")
for (i in seq_len(20)) {
  sol <- moreau_solve(solver, q = cbind(d$q), b = cbind(d$b))
  expect_identical(sol$status[1], "Solved", info = i)
  expect_true(allclose(sol$x, ref_sol$x, atol = 1e-8), info = i)
}

## --- Values for all problems or per problem -------------------------------------

## @moreau test_solver_lifecycle.py::TestSetupValueBroadcasting::test_shared_values_1d
batch_size <- 3L
solver <- compiled(batch_size)
## Vectors of values are used for every problem.
moreau_setup(solver, d$P_values, d$A_values)
q_batch <- matrix(d$q, d$n, batch_size)
b_batch <- matrix(d$b, d$m, batch_size)
sol <- moreau_solve(solver, q = q_batch, b = b_batch)
expect_true(all(sol$status == "Solved"))
for (i in 2:batch_size) {
  expect_true(allclose(sol$x[, i], sol$x[, 1], atol = 1e-8), info = i)
}

## @moreau test_solver_lifecycle.py::TestSetupValueBroadcasting::test_per_batch_values_2d
batch_size <- 2L
solver <- compiled(batch_size)
## Very different values of P per problem.
P_batch <- cbind(c(4, 1, 1, 2), c(2, 0, 0, 20))
A_batch <- matrix(d$A_values, length(d$A_values), batch_size)
moreau_setup(solver, P_batch, A_batch)
q_batch <- matrix(d$q, d$n, batch_size)
b_batch <- matrix(d$b, d$m, batch_size)
sol <- moreau_solve(solver, q = q_batch, b = b_batch)
expect_true(all(sol$status == "Solved"))
expect_false(allclose(sol$x[, 1], sol$x[, 2], rtol = 1e-5, atol = 1e-4))

## @moreau test_solver_lifecycle.py::TestSetupValueBroadcasting::test_shared_1d_matches_explicit_2d
batch_size <- 2L
solver1 <- compiled(batch_size)
moreau_setup(solver1, d$P_values, d$A_values)
solver2 <- compiled(batch_size)
moreau_setup(
  solver2,
  matrix(d$P_values, length(d$P_values), batch_size),
  matrix(d$A_values, length(d$A_values), batch_size)
)
q_batch <- matrix(d$q, d$n, batch_size)
b_batch <- matrix(d$b, d$m, batch_size)
sol1 <- moreau_solve(solver1, q = q_batch, b = b_batch)
sol2 <- moreau_solve(solver2, q = q_batch, b = b_batch)
expect_true(allclose(sol1$x, sol2$x, atol = 1e-8))

## --- Symmetry of P --------------------------------------------------------------

## @moreau test_solver_lifecycle.py::TestPSymmetryValidation::test_asymmetric_P_rejected_by_solver
P <- rbind(c(1, 2), c(0, 1))
q <- c(1, 1)
A <- rbind(c(-1, 0), c(0, -1))
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
expect_error(
  moreau_solver(P, q, A, b, cones, moreau_control(device = "cpu")),
  "is not symmetric"
)

## @moreau test_solver_lifecycle.py::TestPSymmetryValidation::test_symmetric_P_accepted
P <- rbind(c(2, 1), c(1, 2))
q <- c(1, 1)
A <- rbind(c(-1, 0), c(0, -1))
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
solver <- moreau_solver(P, q, A, b, cones, moreau_control(device = "cpu"))
expect_identical(solver$n, 2L)

## @moreau test_solver_lifecycle.py::TestPSymmetryValidation::test_asymmetric_sparsity_pattern_rejected
## One triangle of P is rejected whatever the method.
for (method in c("auto", "ipm", "active_set")) {
  for (triangle in c("upper", "lower")) {
    P <- rbind(c(2, 0.5), c(0.5, 2))
    if (triangle == "upper") {
      P[lower.tri(P)] <- 0
    } else {
      P[upper.tri(P)] <- 0
    }
    expect_error(
      moreau_compiled_solver(
        P = P, A = diag(2), cones = moreau_cones(nonneg = 2),
        control = moreau_control(device = "cpu", solver = method)
      ),
      "is not symmetric",
      info = paste(method, triangle)
    )
  }
}

## @moreau test_solver_lifecycle.py::TestPSymmetryValidation::test_diagonal_P_accepted
solver <- moreau_compiled_solver(
  P = diag(2), A = diag(2), cones = moreau_cones(nonneg = 2),
  control = moreau_control(device = "cpu")
)
expect_identical(solver$n, 2L)

## --- Validation of the warm start -----------------------------------------------

## @moreau test_solver_lifecycle.py::TestWarmStartValidation::test_wrong_type_rejected
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
expect_error(
  moreau_solve(solver, q = cbind(d$q), b = cbind(d$b), warm_start = "not_a_warm_start"),
  "warm_start` must be"
)

## @moreau test_solver_lifecycle.py::TestWarmStartValidation::test_wrong_shape_rejected
solver <- compiled(1L)
moreau_setup(solver, d$P_values, d$A_values)
wrong_ws <- list(
  x = matrix(0, d$n + 1L, 1),
  z = matrix(0, d$m, 1),
  s = matrix(0, d$m, 1)
)
expect_error(
  moreau_solve(solver, q = cbind(d$q), b = cbind(d$b), warm_start = wrong_ws),
  "warm_start\\$x` must have length"
)
