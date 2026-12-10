## Port of Moreau's packages/moreau/tests/python/test_error_handling.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Infeasible and unbounded problems, the iteration limit, and the checks of
## the dimensions of the inputs.
##
## Differences of the interface, not of the tests: the Python compiled solver
## is made from sparsity patterns and here from matrices, whose entries give
## the pattern; a batch is one problem per row there and one per column here;
## an error is matched against the message of this package.
##
## The CVXPY assertions of the three tests that state their problem in CVXPY
## (CVXPY with Clarabel finds it infeasible or unbounded) are made by
## dev/ref_upstream_error_handling.py, which also writes the conic form that
## test_primal_infeasible_bounds gives to Moreau.
##
## Not ported:
## - TestTorchInputValidation::test_wrong_size_rejected: the PyTorch
##   interface.
## - TestCompiledSolverCSRValidation::test_P_row_offsets_wrong_length,
##   test_A_row_offsets_wrong_length, test_P_col_indices_wrong_length,
##   test_A_col_indices_wrong_length, test_P_col_indices_out_of_range and
##   test_A_col_indices_out_of_range: they give the Python compiled solver
##   malformed arrays of row offsets and column indices. This package takes
##   matrices and builds those arrays itself.
## - TestCompiledSolverSolveValidation::test_solve_requires_setup: in Python
##   a compiled solver has no values of P and A before setup(), and solve()
##   is an error. Here the solver has the values of the matrices it was made
##   from, and moreau_setup() is optional.

source("upstream_helpers.R", local = TRUE)
source("upstream_error_handling_data.R", local = TRUE)

## A compiled solver with P = I and an A whose rows have one entry each: row
## i in column i for the first min(m, n) rows, in column 1 for the others.
create_simple_compiled_solver <- function(n = 2L, m = 3L, batch_size = 1L) {
  cols <- rep(1L, m)
  k <- min(m, n)
  cols[seq_len(k)] <- seq_len(k)
  A <- matrix(0, m, n)
  A[cbind(seq_len(m), cols)] <- 1
  moreau_compiled_solver(
    diag(n), A, moreau_cones(nonneg = m), batch_size = batch_size,
    control = moreau_control(device = "cpu", verbose = FALSE, max_iter = 100)
  )
}

## --- TestInfeasibility ------------------------------------------------------

## @moreau test_error_handling.py::TestInfeasibility::test_primal_infeasible_equality
## x = 1 and x = 2
sol <- moreau(
  P = matrix(1, 1, 1), q = 0, A = matrix(c(1, 1), 2, 1), b = c(1, 2),
  cones = moreau_cones(zero = 2),
  control = moreau_control(verbose = FALSE, max_iter = 200, solver = "ipm")
)
expect_true(sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible", "MaxIterations"))

## @moreau test_error_handling.py::TestInfeasibility::test_primal_infeasible_bounds
## x >= 2 and x <= 1, in the conic form of CVXPY
d <- upstream_error_handling_data$test_primal_infeasible_bounds
sol <- moreau(
  d$P, d$q, d$A, d$b, moreau_cones(zero = d$zero, nonneg = d$nonneg),
  control = moreau_control(verbose = FALSE, max_iter = 200)
)
expect_true(sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible", "MaxIterations"))

## --- TestUnboundedness ------------------------------------------------------

## @moreau test_error_handling.py::TestUnboundedness::test_dual_infeasible_unbounded
## minimize -x subject to x >= 0
sol <- moreau(
  P = matrix(0, 1, 1), q = -1, A = matrix(-1, 1, 1), b = 0,
  cones = moreau_cones(nonneg = 1),
  control = moreau_control(verbose = FALSE, max_iter = 200, solver = "ipm")
)
expect_true(sol$status %in% c("DualInfeasible", "AlmostDualInfeasible", "MaxIterations"))

## --- TestMaxIterations ------------------------------------------------------

## @moreau test_error_handling.py::TestMaxIterations::test_max_iterations_reached
sol <- moreau(
  P = diag(c(0.001, 0.001)), q = c(1, 1), A = diag(2), b = c(0, 0),
  cones = moreau_cones(nonneg = 2),
  control = moreau_control(verbose = FALSE, max_iter = 2)
)
expect_true(sol$status %in% c("Solved", "AlmostSolved", "MaxIterations"))

## --- TestDimensionValidation ------------------------------------------------

## @moreau test_error_handling.py::TestDimensionValidation::test_wrong_q_size
n <- 2L
m <- 3L
solver <- create_simple_compiled_solver(n = n, m = m)
P_values <- matrix(1, n, 1)
A_values <- matrix(1, m, 1)
q_wrong <- matrix(1, n + 1L, 1)
b <- matrix(1, m, 1)
moreau_setup(solver, P_values, A_values)
expect_error(moreau_solve(solver, q_wrong, b), "q.*must have length 2, not 3")

## @moreau test_error_handling.py::TestDimensionValidation::test_wrong_b_size
solver <- create_simple_compiled_solver(n = n, m = m)
q <- matrix(1, n, 1)
b_wrong <- matrix(1, m + 1L, 1)
moreau_setup(solver, P_values, A_values)
expect_error(moreau_solve(solver, q, b_wrong), "b.*must have length 3, not 4")

## @moreau test_error_handling.py::TestDimensionValidation::test_wrong_P_values_size
solver <- create_simple_compiled_solver(n = n, m = m)
P_values_wrong <- matrix(1, n + 5L, 1)
expect_error(moreau_setup(solver, P_values_wrong, A_values),
             "P_values.*must be 2 by 1.*not 7 by 1")

## @moreau test_error_handling.py::TestDimensionValidation::test_wrong_A_values_size
solver <- create_simple_compiled_solver(n = n, m = m)
A_values_wrong <- matrix(1, m + 5L, 1)
expect_error(moreau_setup(solver, P_values, A_values_wrong),
             "A_values.*must be 3 by 1.*not 8 by 1")

## --- TestSolverDimensionValidation ------------------------------------------

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_P_wrong_size
## P is 3 by 3, but q has length 2.
q <- c(2, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
b <- c(1, 0.7, 0.7)
cones <- moreau_cones(zero = 1, nonneg = 2)
expect_error(moreau_solver(diag(3), q, A, b, cones), "P.*is 3 by 3.*q.*has length 2")

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_A_wrong_columns
## A has 3 columns, but q has length 2.
expect_error(
  moreau_solver(diag(2), q, rbind(c(1, 1, 1), c(1, 0, 0), c(0, 1, 0)), b, cones),
  "A.*is 3 by 3.*q.*has length 2"
)

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_A_wrong_rows
## A has 2 rows, but b has length 3.
expect_error(
  moreau_solver(diag(2), q, rbind(c(1, 1), c(1, 0)), b, cones),
  "A.*is 2 by 2.*b.*has length 3"
)

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_cones_wrong_total
## The cones take 2 rows, but there are 3.
expect_error(
  moreau_solver(diag(2), q, A, b, moreau_cones(zero = 1, nonneg = 1)),
  "cones take 2 rows.*b.*has length 3"
)

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_P_not_square
expect_error(
  moreau_solver(rbind(c(1, 0, 0), c(0, 1, 0)), q, A, b, cones),
  "P.*is 2 by 3"
)

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_q_not_1d
expect_error(moreau_solver(diag(2), rbind(c(2, 1)), A, b, cones),
             "q.*must be a numeric vector")

## @moreau test_error_handling.py::TestSolverDimensionValidation::test_b_not_1d
expect_error(moreau_solver(diag(2), q, A, rbind(c(1, 0.7, 0.7)), cones),
             "b.*must be a numeric vector")

## --- TestCompiledSolverCSRValidation ----------------------------------------

## The structure of the compiled solvers below: n = 2, m = 3, P with entries
## on its diagonal, A with one entry per row, in columns 1, 2 and 1.
P_pattern <- diag(2)
A_pattern <- rbind(c(1, 0), c(0, 1), c(1, 0))

## @moreau test_error_handling.py::TestCompiledSolverCSRValidation::test_cones_wrong_total_compiled
expect_error(
  moreau_compiled_solver(P_pattern, A_pattern, moreau_cones(zero = 1, nonneg = 1)),
  "cones take 2 rows.*A.*has 3 rows"
)

## --- TestCompiledSolverSetupValidation --------------------------------------

compiled <- function(batch_size) {
  moreau_compiled_solver(P_pattern, A_pattern, moreau_cones(zero = 1, nonneg = 2),
                         batch_size = batch_size)
}

## @moreau test_error_handling.py::TestCompiledSolverSetupValidation::test_P_values_wrong_nnz
solver <- compiled(1L)
expect_error(
  moreau_setup(solver, P_values = c(1, 1, 1), A_values = c(1, 1, 1)),
  "P_values.*one entry per entry of the sparsity pattern: 2"
)

## @moreau test_error_handling.py::TestCompiledSolverSetupValidation::test_A_values_wrong_nnz
solver <- compiled(1L)
expect_error(
  moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1)),
  "A_values.*one entry per entry of the sparsity pattern: 3"
)

## @moreau test_error_handling.py::TestCompiledSolverSetupValidation::test_P_values_wrong_batch_size
## Values for 2 problems, but the solver has 4.
solver <- compiled(4L)
expect_error(
  moreau_setup(solver, P_values = matrix(1, 2, 2), A_values = matrix(1, 3, 4)),
  "P_values.*must be 2 by 4"
)

## @moreau test_error_handling.py::TestCompiledSolverSetupValidation::test_A_values_wrong_batch_size
solver <- compiled(4L)
expect_error(
  moreau_setup(solver, P_values = matrix(1, 2, 4), A_values = matrix(1, 3, 2)),
  "A_values.*must be 3 by 4"
)

## --- TestCompiledSolverSolveValidation --------------------------------------

## @moreau test_error_handling.py::TestCompiledSolverSolveValidation::test_qs_wrong_n
solver <- compiled(1L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1))
expect_error(
  moreau_solve(solver, q = cbind(c(1, 1, 1)), b = cbind(c(1, 1, 1))),
  "q.*must have length 2, not 3"
)

## @moreau test_error_handling.py::TestCompiledSolverSolveValidation::test_bs_wrong_m
solver <- compiled(1L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1))
expect_error(
  moreau_solve(solver, q = cbind(c(1, 1)), b = cbind(c(1, 1))),
  "b.*must have length 3, not 2"
)

## @moreau test_error_handling.py::TestCompiledSolverSolveValidation::test_qs_wrong_batch_size
solver <- compiled(4L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1))
expect_error(
  moreau_solve(solver, q = matrix(1, 2, 2), b = matrix(1, 3, 4)),
  "q.*must be 2 by 4.*not 2 by 2"
)

## @moreau test_error_handling.py::TestCompiledSolverSolveValidation::test_bs_wrong_batch_size
solver <- compiled(4L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1))
expect_error(
  moreau_solve(solver, q = matrix(1, 2, 4), b = matrix(1, 3, 2)),
  "b.*must be 3 by 4.*not 3 by 2"
)

## @moreau test_error_handling.py::TestCompiledSolverSolveValidation::test_qs_1d_with_batch_size_gt_1
## A vector q is one problem, but the solver has 4.
solver <- compiled(4L)
moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1))
expect_error(
  moreau_solve(solver, q = c(1, 1), b = matrix(1, 3, 4)),
  "q.*must be 2 by 4.*not 2 by 1"
)

## --- TestSolverStatus -------------------------------------------------------

## @moreau test_error_handling.py::TestSolverStatus::test_single_problem_returns_scalar_status
## One problem has one status, not a vector of them.
solver <- moreau_solver(
  P = diag(c(1, 1)), q = c(1, 1), A = diag(2), b = c(0, 0),
  cones = moreau_cones(nonneg = 2), control = moreau_control(verbose = FALSE)
)
result <- moreau_solve(solver)
expect_true(is.character(result$status) && length(result$status) == 1L &&
              result$status %in% moreau:::STATUS_NAMES)

## @moreau test_error_handling.py::TestSolverStatus::test_batched_problems_return_list_of_status
batch_size <- 3L
n <- 2L
m <- 2L
solver <- create_simple_compiled_solver(n = n, m = m, batch_size = batch_size)
moreau_setup(solver, P_values = matrix(1, n, batch_size), A_values = matrix(1, m, batch_size))
result <- moreau_solve(solver, q = matrix(1, n, batch_size), b = matrix(0, m, batch_size))
## A batch has one status per problem.
expect_true(is.character(result$status))
expect_identical(length(result$status), batch_size)
for (s in result$status) {
  expect_true(s %in% moreau:::STATUS_NAMES)
}
