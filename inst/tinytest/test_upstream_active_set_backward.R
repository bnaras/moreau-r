## Port of Moreau's packages/moreau-cpu/tests/python/test_active_set_backward.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. The Python file calls the active-set solver of the crate's own
## Python binding; here the same problems go through moreau_solver() and
## moreau_compiled_solver() with solver = "active_set".
##
## Not ported:
## - the second half of test_active_set_zero_constraints_forward_backward and
##   all of test_active_set_backward_with_data_uses_saved_forward_state. They
##   differentiate an earlier solve from its saved state after the solver has
##   solved another problem (backward_with_data_flat() and
##   _last_backward_state of the Python binding). This package differentiates
##   the last solve only.
## - test_active_set_backward_with_data_flat_delegates_to_backend, which
##   replaces the backend with a Python stand-in to test how the Python
##   wrapper passes its arguments on.

source("upstream_helpers.R", local = TRUE)

## The shape of a NumPy array: the length of a vector, the dimensions of a
## matrix.
shape <- function(x) if (is.null(dim(x))) length(x) else dim(x)

## @moreau test_active_set_backward.py::test_active_set_zero_constraints_forward_backward
## A problem without constraints, as one problem and as batches of 1 and 3:
## x = -q / P, and the gradients of sum(x) are dq = -1 / P and dP = q / P^2.
## The Python test then solves another problem and differentiates the first
## solve again from its saved state; that part has no counterpart here.
P_values <- c(2, 4)
control <- moreau_control(solver = "active_set", enable_grad = TRUE)
for (batch in list(NULL, 1L, 3L)) {
  label <- if (is.null(batch)) "one problem" else paste("batch of", batch)
  if (is.null(batch)) {
    q <- c(1, -2)
    b <- numeric(0)
    solver <- moreau_solver(diag(P_values), q, matrix(0, 0, 2), b, moreau_cones(), control)
    result <- moreau_solve(solver)
  } else {
    q <- matrix(c(1, -2), 2, batch)
    b <- matrix(0, 0, batch)
    solver <- moreau_compiled_solver(diag(2), matrix(0, 0, 2), moreau_cones(),
                                     batch_size = batch, control = control)
    moreau_setup(solver, P_values, numeric(0))
    result <- moreau_solve(solver, q, b)
  }
  expect_true(allclose(result$x, -q / P_values), info = label)
  expect_identical(shape(result$z), shape(b), info = label)
  expect_identical(shape(result$s), shape(b), info = label)
  ones <- q
  ones[] <- 1
  direct <- moreau_backward(solver, ones)
  expect_true(allclose(direct$dq, -ones / P_values), info = label)
  expect_true(allclose(direct$dP_values, q / P_values^2), info = label)
  expect_identical(length(direct$dA_values), 0L, info = label)
  expect_identical(length(direct$db), 0L, info = label)
}

if (requireNamespace("Matrix", quietly = TRUE)) {
  ## An active-set solver for n variables and m inequality rows, with a
  ## diagonal P and one entry of A in each of the first min(m, n) rows.
  diagonal_active_set_solver <- function(n, m) {
    k <- min(m, n)
    moreau_compiled_solver(
      P = Matrix::Diagonal(n),
      A = Matrix::sparseMatrix(i = seq_len(k), j = seq_len(k), x = 1, dims = c(m, n)),
      cones = moreau_cones(nonneg = m),
      control = moreau_control(solver = "active_set")
    )
  }

  ## @moreau test_active_set_backward.py::test_active_set_warns_when_dense_storage_is_large
  ## 8 * (n^2 + m * n) bytes for n = 12000, m = 1 is about 1.07 GiB. The
  ## warning is caught where it is raised, before the solver allocates that
  ## storage. (In Python the constructor allocates nothing.)
  caught <- tryCatch(diagonal_active_set_solver(12000L, 1L), warning = function(w) w)
  expect_inherits(caught, "warning")
  message_text <- if (inherits(caught, "warning")) conditionMessage(caught) else ""
  expect_true(grepl("dense matrices", message_text))
  expect_true(grepl("1.1 GiB", message_text, fixed = TRUE))
  expect_true(grepl("solver = \"ipm\"", message_text, fixed = TRUE))

  ## @moreau test_active_set_backward.py::test_active_set_small_problems_do_not_warn
  ## n = 500, m = 1000.
  expect_silent(diagonal_active_set_solver(500L, 1000L))
}
