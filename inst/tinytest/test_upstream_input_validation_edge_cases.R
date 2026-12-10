## Port of Moreau's
## packages/moreau/tests/python/test_input_validation_edge_cases.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## NaN and Inf in the inputs, invalid cone parameters, calls in the wrong
## order, and inputs of other types.
##
## Differences of the interface, not of the tests: the matrices are ordinary
## R matrices; the Python compiled solver is made from sparsity patterns and
## here from matrices, whose entries give the pattern; a batch is one problem
## per row there and one per column here; an error is matched against the
## message of this package.
##
## Not ported:
## - TestAPIMisuse::test_solve_without_setup: in Python a compiled solver has
##   no values of P and A before setup(), and solve() is an error. Here the
##   solver has the values of the matrices it was made from, and
##   moreau_setup() is optional.
## - TestTypeConversions::test_float32_arrays_accepted: R has no
##   single-precision numbers.
## - TestTypeConversions::test_list_inputs_accepted: a plain Python list in
##   place of an array. R has one kind of numeric vector, which every test
##   uses.

source("upstream_helpers.R", local = TRUE)

## P, q, A, b and the cones of a simple feasible problem.
simple_solver_args <- function(n = 2L, m = 2L) {
  list(P = diag(n), q = rep(1, n), A = diag(1, m, n), b = rep(0, m),
       cones = moreau_cones(nonneg = m))
}

## A compiled solver with P = I and an A whose row i has one entry, in
## column min(i, n).
simple_compiled_solver <- function(n = 2L, m = 2L, batch_size = 1L) {
  A <- matrix(0, m, n)
  A[cbind(seq_len(m), pmin(seq_len(m), n))] <- 1
  moreau_compiled_solver(
    diag(n), A, moreau_cones(nonneg = m), batch_size = batch_size,
    control = moreau_control(device = "cpu", verbose = FALSE, max_iter = 100, solver = "ipm")
  )
}

## What the upstream tests accept for bad data: an error, or a solve whose
## status is NumericalError or MaxIterations or whose x has a NaN (or an Inf
## where `or_inf` is TRUE).
raises_or_flags <- function(solve, or_inf = FALSE) {
  tryCatch({
    sol <- solve()
    sol$status[1] %in% c("NumericalError", "MaxIterations") ||
      any(is.nan(sol$x)) || (or_inf && any(is.infinite(sol$x)))
  }, error = function(e) TRUE)
}

## --- TestSolverNaNInf -------------------------------------------------------

args <- simple_solver_args()
P <- args$P
q <- args$q
A <- args$A
b <- args$b
cones <- args$cones
control <- moreau_control(verbose = FALSE, max_iter = 50, solver = "ipm")

## @moreau test_input_validation_edge_cases.py::TestSolverNaNInf::test_nan_in_q
expect_true(raises_or_flags(function() {
  moreau_solve(moreau_solver(P, c(1, NaN), A, b, cones, control))
}))

## @moreau test_input_validation_edge_cases.py::TestSolverNaNInf::test_inf_in_q
expect_true(raises_or_flags(function() {
  moreau_solve(moreau_solver(P, c(1, Inf), A, b, cones, control))
}, or_inf = TRUE))

## @moreau test_input_validation_edge_cases.py::TestSolverNaNInf::test_nan_in_b
expect_true(raises_or_flags(function() {
  moreau_solve(moreau_solver(P, q, A, c(NaN, 0), cones, control))
}))

## @moreau test_input_validation_edge_cases.py::TestSolverNaNInf::test_inf_in_b
## Inf in b on a nonnegative row: the row does not constrain, and the solver
## finds the optimum.
sol <- moreau_solve(moreau_solver(P, q, A, c(Inf, 0), cones,
                                  moreau_control(verbose = FALSE, max_iter = 50)))
expect_identical(sol$status, "Solved")
expect_false(any(is.nan(sol$x)))
expect_false(any(is.infinite(sol$x)))

## --- TestCompiledSolverNaNInf -----------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestCompiledSolverNaNInf::test_nan_in_P_values
solver <- simple_compiled_solver(n = 2L, m = 2L)
expect_true(raises_or_flags(function() {
  moreau_setup(solver, P_values = c(NaN, 1), A_values = c(1, 1))
  moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)))
}))

## @moreau test_input_validation_edge_cases.py::TestCompiledSolverNaNInf::test_nan_in_A_values
solver <- simple_compiled_solver(n = 2L, m = 2L)
expect_true(raises_or_flags(function() {
  moreau_setup(solver, P_values = c(1, 1), A_values = c(NaN, 1))
  moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)))
}))

## @moreau test_input_validation_edge_cases.py::TestCompiledSolverNaNInf::test_nan_in_qs
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
expect_true(raises_or_flags(function() {
  moreau_solve(solver, q = cbind(c(NaN, 1)), b = cbind(c(0, 0)))
}))

## @moreau test_input_validation_edge_cases.py::TestCompiledSolverNaNInf::test_inf_in_qs
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
expect_true(raises_or_flags(function() {
  moreau_solve(solver, q = cbind(c(Inf, 1)), b = cbind(c(0, 0)))
}, or_inf = TRUE))

## --- TestConeValidation -----------------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_power_alpha_zero
expect_error(moreau_cones(power = 0), "strictly between 0 and 1")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_power_alpha_one
expect_error(moreau_cones(power = 1), "strictly between 0 and 1")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_power_alpha_negative
expect_error(moreau_cones(power = -0.5), "strictly between 0 and 1")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_power_alpha_greater_than_one
expect_error(moreau_cones(power = 1.5), "strictly between 0 and 1")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_negative_num_zero_cones
expect_error(moreau_cones(zero = -1), "zero.*nonnegative whole number")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_negative_num_nonneg_cones
expect_error(moreau_cones(nonneg = -1), "nonneg.*nonnegative whole number")

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_valid_power_alpha
cones_p <- moreau_cones(power = 0.5)
expect_identical(length(cones_p$power), 1L)
expect_identical(moreau:::cones_num_rows(cones_p), 3L)

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_multiple_valid_power_alphas
cones_p <- moreau_cones(power = c(0.1, 0.5, 0.9))
expect_identical(length(cones_p$power), 3L)
expect_identical(moreau:::cones_num_rows(cones_p), 9L)

## @moreau test_input_validation_edge_cases.py::TestConeValidation::test_cone_total_constraints
cones_p <- moreau_cones(zero = 2, nonneg = 3, soc = 3, exp = 1, power = 0.5)
## 2 + 3 + 3 + 3 + 3
expect_identical(moreau:::cones_num_rows(cones_p), 14L)

## --- TestAPIMisuse ----------------------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestAPIMisuse::test_double_setup
## A second setup replaces the values of the first.
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
moreau_setup(solver, P_values = c(2, 2), A_values = c(2, 2))
sol <- moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)))
expect_false(any(is.nan(sol$x)))

## @moreau test_input_validation_edge_cases.py::TestAPIMisuse::test_solve_twice
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
sol1 <- moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)))
sol2 <- moreau_solve(solver, q = cbind(c(2, 2)), b = cbind(c(0, 0)))
expect_false(any(is.nan(sol1$x)))
expect_false(any(is.nan(sol2$x)))

## @moreau test_input_validation_edge_cases.py::TestAPIMisuse::test_warm_start_wrong_type
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
expect_error(
  moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)), warm_start = "not a warm start"),
  "warm_start.*must be"
)

## @moreau test_input_validation_edge_cases.py::TestAPIMisuse::test_warm_start_wrong_dimensions
solver <- simple_compiled_solver(n = 2L, m = 2L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1))
## n is 2, but x has 5 entries.
ws <- list(x = numeric(5), z = numeric(2), s = numeric(2))
expect_error(
  moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(0, 0)), warm_start = ws),
  "x.*must have length 2, not 5"
)

## --- TestTypeConversions ----------------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestTypeConversions::test_int_arrays_accepted
## Integer q and b are converted to double.
sol <- moreau_solve(moreau_solver(diag(c(1, 1)), c(1L, 1L), diag(2), c(0L, 0L),
                                  moreau_cones(nonneg = 2), moreau_control(verbose = FALSE)))
expect_true(is.double(sol$x))

## @moreau test_input_validation_edge_cases.py::TestTypeConversions::test_csc_matrix_accepted
## Matrices in compressed sparse column form are converted.
if (requireNamespace("Matrix", quietly = TRUE)) {
  P_csc <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(1, 1))
  A_csc <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(1, 1))
  sol <- moreau_solve(moreau_solver(P_csc, c(1, 1), A_csc, c(0, 0),
                                    moreau_cones(nonneg = 2), moreau_control(verbose = FALSE)))
  expect_false(any(is.nan(sol$x)))
}

## --- TestSettingsValidation -------------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestSettingsValidation::test_zero_max_iter
## Upstream accepts either a solve that stops at once or the rejection of 0.
outcome <- tryCatch({
  solver <- moreau_solver(P, q, A, b, cones, moreau_control(verbose = FALSE, max_iter = 0))
  moreau_solve(solver)$status %in% c("MaxIterations", "Solved", "AlmostSolved")
}, error = function(e) TRUE)
expect_true(outcome)

## @moreau test_input_validation_edge_cases.py::TestSettingsValidation::test_negative_max_iter_rejected
expect_error(moreau_control(max_iter = -1), "max_iter.*at least 1")

## @moreau test_input_validation_edge_cases.py::TestSettingsValidation::test_invalid_device_string
expect_error(
  moreau_solver(P, q, A, b, cones, moreau_control(device = "nonexistent_device")),
  "device.*must be one of"
)

## --- TestPSymmetryValidation ------------------------------------------------

## @moreau test_input_validation_edge_cases.py::TestPSymmetryValidation::test_upper_triangular_P_rejected
## P must hold both triangles.
expect_error(
  moreau_solver(rbind(c(1, 2), c(0, 3)), c(1, 1), diag(2), c(0, 0), moreau_cones(nonneg = 2)),
  "[Ss]ymmetr"
)

## @moreau test_input_validation_edge_cases.py::TestPSymmetryValidation::test_full_symmetric_P_accepted
sol <- moreau_solve(moreau_solver(rbind(c(1, 2), c(2, 3)), c(1, 1), diag(2), c(0, 0),
                                  moreau_cones(nonneg = 2), moreau_control(verbose = FALSE)))
expect_false(any(is.nan(sol$x)))
