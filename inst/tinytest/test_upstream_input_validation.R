## Port of Moreau's packages/moreau/tests/python/test_input_validation.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. Bad inputs raise clear errors instead of crashing or returning
## a wrong "Solved".
##
## Differences of the interface, not of the tests: the matrices are ordinary
## R matrices; the Python compiled solver is made from sparsity patterns and
## here from matrices, whose entries give the pattern; an error is matched
## against the message of this package (or of R, for a misspelled argument);
## and the malformed sparse matrix of test_solver_rejects_malformed_csr,
## whose arrays are set past the checks of its constructor, is an object of
## package Matrix whose slots are set past its validity check.
##
## Not ported:
## - test_solver_rejects_duplicate_entries: a valid object of package Matrix
##   holds an entry twice only in triplet form, and Matrix adds such entries
##   up, so there is nothing to reject here.
## - test_raw_csr_interfaces_validate_structure: malformed arrays of row
##   offsets and column indices given to the Python compiled solver and to
##   the PyTorch and JAX interfaces. This package takes matrices and builds
##   those arrays itself.
## - test_unsorted_csr_keeps_caller_order: a sparse matrix with unsorted
##   column indices. Objects of package Matrix are sorted, and the gradients
##   here follow the order of moreau_pattern().
## - test_torch_cpu_rejects_non_finite_values and
##   test_jax_cpu_rejects_non_finite_values: the PyTorch and JAX interfaces.

source("upstream_helpers.R", local = TRUE)

P <- rbind(c(2, 1), c(1, 2))
Q <- c(1, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
B <- c(1, 0.7, 0.7)
CONES <- moreau_cones(zero = 1, nonneg = 2)
SOLVERS <- c("auto", "ipm")

make_solver <- function(P_ = P, q = Q, A_ = A, b = B, cones = CONES, ...) {
  moreau_solver(P_, q, A_, b, cones, moreau_control(device = "cpu", verbose = FALSE, ...))
}

## --- NaN and Inf in problem data --------------------------------------------

## The bad argument of each case and the message it gets.
NON_FINITE <- list(
  q_nan = list(args = list(q = c(NaN, 1)), message = "q.*must not contain missing values"),
  q_inf = list(args = list(q = c(Inf, 1)), message = "q.*must not contain infinite values"),
  P_nan = list(args = list(P_ = rbind(c(NaN, 1), c(1, 2))),
               message = "P.*must not contain missing or infinite values"),
  A_nan = list(args = list(A_ = rbind(c(NaN, 1), c(1, 0), c(0, 1))),
               message = "A.*must not contain missing or infinite values"),
  b_nan = list(args = list(b = c(NaN, 0.7, 0.7)), message = "b.*must not contain missing values")
)

## @moreau test_input_validation.py::test_solver_rejects_non_finite_data
for (solver in SOLVERS) {
  for (case in names(NON_FINITE)) {
    expect_error(
      do.call(make_solver, c(list(solver = solver), NON_FINITE[[case]]$args)),
      NON_FINITE[[case]]$message,
      info = paste(case, solver)
    )
  }
}

## @moreau test_input_validation.py::test_inf_in_b_is_still_allowed
## Inf on a nonnegative row is an absent bound, handled by the solver.
solver <- make_solver(b = c(1, Inf, 0.7), solver = "ipm")
expect_identical(moreau_solve(solver)$status, "Solved")

## --- Malformed sparse structure ---------------------------------------------

## The cases of MALFORMED_A: values, column indices and row offsets, from 0.
MALFORMED_A <- list(
  non_monotone_indptr = list(c(1, 1, 1), c(0L, 1L, 0L), c(0L, 2L, 1L, 3L)),
  column_out_of_range = list(c(1, 1, 1), c(0L, 7L, 0L), c(0L, 1L, 2L, 3L)),
  negative_column = list(c(1, 1, 1), c(0L, -1L, 0L), c(0L, 1L, 2L, 3L))
)

if (requireNamespace("Matrix", quietly = TRUE)) {
  ## A sparse matrix in row form whose slots are set past the validity check
  ## of package Matrix, as a caller could.
  raw_csr <- function(data, indices, indptr, shape) {
    matrix <- methods::as(Matrix::Matrix(0, shape[1], shape[2], sparse = TRUE), "RsparseMatrix")
    matrix@x <- data
    matrix@j <- indices
    matrix@p <- indptr
    matrix
  }

  ## @moreau test_input_validation.py::test_solver_rejects_malformed_csr
  for (solver in SOLVERS) {
    for (case in names(MALFORMED_A)) {
      bad <- do.call(raw_csr, c(unname(MALFORMED_A[[case]]), list(shape = c(3, 2))))
      expect_error(make_solver(A_ = bad, solver = solver),
                   "A.*is not a valid",
                   info = paste(case, solver))
    }
  }
}

## @moreau test_input_validation.py::test_compiled_solver_rejects_non_finite_values
A_values <- c(1, 1, 1, 1)
P_values <- c(2, 1, 1, 2)
solver <- moreau_compiled_solver(P, A, CONES, control = moreau_control(device = "cpu"))
expect_error(moreau_setup(solver, c(NaN, 1, 1, 2), A_values),
             "P_values.*must not contain missing or infinite values")
moreau_setup(solver, P_values, A_values)
expect_error(moreau_solve(solver, c(NaN, 1), B), "q.*must not contain missing values")
expect_error(moreau_solve(solver, Q, c(NaN, 0.7, 0.7)), "b.*must not contain missing values")

## --- Misspelled settings ----------------------------------------------------

## @moreau test_input_validation.py::test_settings_reject_unknown_fields
## R names the unused argument.
expect_error(moreau_control(max_iters = 3), "max_iters", info = "Settings")
expect_error(moreau_ipm_control(tol_feasibility = 1e-3), "tol_feasibility", info = "IPMSettings")
expect_error(moreau_active_set_control(iter_limt = 5), "iter_limt", info = "ActiveSetSettings")

## --- Inputs are copied, not aliased -----------------------------------------

## @moreau test_input_validation.py::test_solver_copies_inputs
for (solver in SOLVERS) {
  P_ <- diag(2)
  q <- c(1, 1)
  s <- moreau_solver(
    P_, q, diag(2), c(10, 10), moreau_cones(nonneg = 2),
    moreau_control(device = "cpu", solver = solver, verbose = FALSE)
  )
  P_[] <- P_ * 4
  q[] <- q * 2
  expect_true(allclose(moreau_solve(s)$x, c(-1, -1), atol = 1e-7), info = solver)
}

## @moreau test_input_validation.py::test_compiled_solver_setup_copies_values
for (solver in SOLVERS) {
  compiled <- moreau_compiled_solver(
    P = diag(2), A = diag(2), cones = moreau_cones(nonneg = 2),
    control = moreau_control(device = "cpu", solver = solver, verbose = FALSE)
  )
  P_values <- c(1, 1)
  moreau_setup(compiled, P_values, c(1, 1))
  P_values[] <- P_values * 4
  expect_true(
    allclose(as.vector(moreau_solve(compiled, c(1, 1), c(10, 10))$x), c(-1, -1), atol = 1e-7),
    info = solver
  )
}

## --- Clearer errors ---------------------------------------------------------

## @moreau test_input_validation.py::test_cuda_only_methods_on_cpu
for (method in c("riccati", "cudss", "woodbury")) {
  expect_error(
    moreau_solve(make_solver(solver = "ipm", ipm = moreau_ipm_control(direct_solve_method = method))),
    "only on CUDA",
    info = method
  )
}

## @moreau test_input_validation.py::test_cones_type_is_checked
expect_error(make_solver(cones = NULL), "cones.*must come from", info = "None")
expect_error(make_solver(cones = list(num_zero_cones = 1)), "cones.*must come from", info = "dict")

## @moreau test_input_validation.py::test_non_real_inputs_are_rejected
expect_error(make_solver(q = c(1 + 5i, 1)), "q.*must be a numeric vector", info = "complex")
expect_error(make_solver(q = c("1", "1")), "q.*must be a numeric vector", info = "string")
