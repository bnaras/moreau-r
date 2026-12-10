## Port of Moreau's packages/moreau/tests/python/test_batch.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.

source("upstream_helpers.R", local = TRUE)

## minimize x' P x / 2 + q' x  s.t.  A x + s = b, with P = 2 I and
##   row 1: x + y = 1,  row 2: -x <= 0,  row 3: -y <= 0,  row 4: x <= 1,
##   row 5: y <= 1
n <- 2L
m <- 5L
P <- diag(c(2, 2))
A <- rbind(c(1, 1), c(-1, 0), c(0, -1), c(1, 0), c(0, 1))
P_values <- c(2, 2)
A_values <- c(1, 1, -1, -1, 1, 1)
cones <- moreau_cones(zero = 1, nonneg = 4)

## @moreau test_batch.py::test_compiled_solver_creation_with_batch_hint
batch_size <- 4L
solver <- moreau_compiled_solver(P, A, cones, batch_size = batch_size,
                                 control = moreau_control(verbose = FALSE))
expect_false(is.null(solver))
expect_identical(solver$n, n)
expect_identical(solver$m, m)

## @moreau test_batch.py::test_batch_solve_single_problem
batch_size <- 1L
solver <- moreau_compiled_solver(P, A, cones, batch_size = batch_size,
                                 control = moreau_control(verbose = FALSE))
moreau_setup(solver, matrix(P_values, ncol = 1), matrix(A_values, ncol = 1))
result <- moreau_solve(solver, q = cbind(c(0, 0)), b = cbind(c(1, 0, 0, 1, 1)))
expect_identical(dim(result$x), c(n, batch_size))
## minimize x^2 + y^2  s.t. x + y = 1
expect_true(allclose(result$x[, 1], c(0.5, 0.5), atol = 1e-4))

## @moreau test_batch.py::test_batch_solve_multiple_problems
batch_size <- 4L
solver <- moreau_compiled_solver(P, A, cones, batch_size = batch_size,
                                 control = moreau_control(verbose = FALSE))
P_batch <- matrix(P_values, length(P_values), batch_size)
A_batch <- matrix(A_values, length(A_values), batch_size)
b_batch <- matrix(c(1, 0, 0, 1, 1), m, batch_size)
## The linear cost varies across the batch.
q_batch <- matrix(0, n, batch_size)
for (i in seq_len(batch_size)) {
  scale <- 1 + (i - 1) * 0.1
  q_batch[, i] <- c(-1 * scale, -0.5 * scale)
}
moreau_setup(solver, P_batch, A_batch)
result <- moreau_solve(solver, q_batch, b_batch)
expect_identical(dim(result$x), c(n, batch_size))
for (i in seq_len(batch_size)) {
  expect_false(is.nan(result$obj_val[i]), info = i)
  expect_true(allclose(sum(result$x[, i]), 1, atol = 1e-4), info = i)
}

## @moreau test_batch.py::test_compiled_solver_dimensions
solver <- moreau_compiled_solver(
  P = diag(2), A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  cones = moreau_cones(zero = 1, nonneg = 2), batch_size = 2L,
  control = moreau_control(verbose = FALSE)
)
expect_identical(solver$n, 2L)
expect_identical(solver$m, 3L)

## @moreau test_batch.py::test_batch_vs_single_solve
q <- c(0, 0)
b <- c(1, 0, 0, 1, 1)
single_solver <- moreau_solver(P, q, A, b, cones, moreau_control(verbose = FALSE))
single_result <- moreau_solve(single_solver)
compiled_solver <- moreau_compiled_solver(P, A, cones, batch_size = 1L,
                                          control = moreau_control(verbose = FALSE))
moreau_setup(compiled_solver, matrix(P_values, ncol = 1), matrix(A_values, ncol = 1))
batch_result <- moreau_solve(compiled_solver, cbind(q), cbind(b))
expect_true(allclose(single_result$x, batch_result$x[, 1], atol = 1e-6))
expect_true(allclose(single_result$obj_val, batch_result$obj_val[1], atol = 1e-6))
