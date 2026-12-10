## Port of Moreau's packages/moreau-cpu/tests/python/test_flat_bindings.py (tag
## v0.5.0, Apache License 2.0): the same problems and assertions. The Python
## file tests the functions of the crate's Python binding that take a batch
## as one flat array (setup_flat, solve_flat, backward_flat). This package
## passes every batch that way: a matrix with one problem per column is such
## a flat array. The tests go through moreau_compiled_solver(), moreau_setup(),
## moreau_solve() and moreau_backward(). The batch size, an argument of each
## flat function in Python, is fixed when the solver is created here.
##
## Not ported:
## - TestFlatSetup::test_setup_flat_wrong_dtype: an integer array is refused in
##   Python. R converts integer values to double, so there is no such error.
## - TestFlatSolve::test_solve_flat_matches_non_flat and
##   TestFlatBackward::test_backward_flat_matches_non_flat: they compare the
##   flat functions with the ones that take a list per problem. This package
##   has one way only.

source("upstream_helpers.R", local = TRUE)

## A compiled solver for a problem of 2 variables with one equality row and
## two inequality rows; the first row of A has two entries.
N <- 2L
M <- 3L
compiled_solver <- function(batch_size) {
  moreau_compiled_solver(
    P = diag(2), A = rbind(c(1, 1), c(1, 0), c(0, 1)),
    cones = moreau_cones(zero = 1, nonneg = 2), batch_size = batch_size,
    control = moreau_control(verbose = FALSE, enable_grad = TRUE)
  )
}

## --- TestFlatSetup ---------------------------------------------------------------

## @moreau test_flat_bindings.py::TestFlatSetup::test_setup_flat_basic
solver <- compiled_solver(3L)
expect_silent(moreau_setup(solver, matrix(c(1, 1), 2, 3), matrix(c(1, 1, 1, 1), 4, 3)))

## @moreau test_flat_bindings.py::TestFlatSetup::test_setup_flat_wrong_length
## The values of P for one problem and the values of A for two, for a batch
## of two.
solver <- compiled_solver(2L)
expect_error(moreau_setup(solver, matrix(c(1, 1), 2, 1), matrix(1, 4, 2)))

## --- TestFlatSolve ---------------------------------------------------------------

## @moreau test_flat_bindings.py::TestFlatSolve::test_solve_flat_returns_all_fields
batch_size <- 2L
solver <- compiled_solver(batch_size)
moreau_setup(solver, matrix(c(2, 2), 2, batch_size), matrix(c(1, 1, -1, -1), 4, batch_size))
q <- matrix(c(1, -1, 1, -1), 2, batch_size)
b <- matrix(c(1, 0, 0, 1, 0, 0), 3, batch_size)
result <- moreau_solve(solver, q, b)
expect_equal(length(result$x), batch_size * N)
expect_equal(length(result$s), batch_size * M)
expect_equal(length(result$z), batch_size * M)
expect_equal(length(result$status), batch_size)
expect_equal(length(result$obj_val), batch_size)
expect_equal(length(result$obj_val_dual), batch_size)
expect_equal(length(result$iterations), batch_size)
expect_true(result$solve_time > 0)

## @moreau test_flat_bindings.py::TestFlatSolve::test_solve_flat_wrong_q_length
batch_size <- 2L
solver <- compiled_solver(batch_size)
moreau_setup(solver, matrix(c(2, 2), 2, batch_size), matrix(c(1, 1, -1, -1), 4, batch_size))
q <- c(1, -1)  # one problem, where two are expected
b <- matrix(c(1, 0, 0, 1, 0, 0), 3, batch_size)
expect_error(moreau_solve(solver, q, b))

## --- TestFlatBackward ------------------------------------------------------------

## @moreau test_flat_bindings.py::TestFlatBackward::test_backward_flat_wrong_batch_size
## In Python the gradients are for two problems and the call claims a batch
## of three. Here the batch size is the one of the solver, two, and the
## gradients are for three problems.
batch_size <- 2L
solver <- compiled_solver(batch_size)
moreau_setup(solver, matrix(c(2, 2), 2, batch_size), matrix(c(1, 1, -1, -1), 4, batch_size))
moreau_solve(solver, matrix(c(1, -1), 2, batch_size), matrix(c(1, 0, 0), 3, batch_size))
dx <- matrix(c(1, 0), N, batch_size + 1L)
ds <- matrix(0, M, batch_size + 1L)
dz <- matrix(0, M, batch_size + 1L)
expect_error(moreau_backward(solver, dx, dz = dz, ds = ds))

## --- TestFlatEndToEnd ------------------------------------------------------------

## @moreau test_flat_bindings.py::TestFlatEndToEnd::test_high_level_api_uses_flat_path
## Shapes are (n, batch) here, where Python has (batch, n).
solver <- moreau_compiled_solver(
  P = diag(2), A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  cones = moreau_cones(zero = 1, nonneg = 2), batch_size = 4L,
  control = moreau_control(verbose = FALSE, enable_grad = TRUE)
)
moreau_setup(
  solver,
  P_values = matrix(c(2, 2), 2, 4),
  A_values = matrix(c(1, 1, -1, -1), 4, 4)
)
solution <- moreau_solve(
  solver,
  q = matrix(c(1, -1), 2, 4),
  b = matrix(c(1, 0, 0), 3, 4)
)
expect_identical(dim(solution$x), c(2L, 4L))
grads <- moreau_backward(
  solver,
  dx = matrix(1, N, 4),
  ds = matrix(0, M, 4),
  dz = matrix(0, M, 4)
)
expect_identical(dim(grads$dq), c(N, 4L))
expect_identical(dim(grads$db), c(M, 4L))

## @moreau test_flat_bindings.py::TestFlatEndToEnd::test_unconstrained_m_zero
## A problem without constraints (m = 0) must work, forward and backward.
n <- 2L
batch_size <- 2L
solver <- moreau_compiled_solver(
  P = diag(2), A = matrix(0, 0, n), cones = moreau_cones(), batch_size = batch_size,
  control = moreau_control(enable_grad = TRUE)
)
moreau_setup(solver, c(2, 2), numeric(0))
q <- matrix(c(1, -1, 0.5, -0.5), n, batch_size)
b <- matrix(0, 0, batch_size)
result <- moreau_solve(solver, q, b)
expect_equal(length(result$x), batch_size * n)
expect_equal(length(result$s), 0)
expect_equal(length(result$z), 0)
dx <- matrix(1, n, batch_size)
ds <- matrix(0, 0, batch_size)
dz <- matrix(0, 0, batch_size)
grads <- moreau_backward(solver, dx, dz = dz, ds = ds)
expect_equal(length(grads$dq), batch_size * n)
