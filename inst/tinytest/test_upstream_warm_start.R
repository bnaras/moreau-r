## Port of Moreau's packages/moreau/tests/python/test_warm_start.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; the
## status and the iteration count are read from the solution, not from
## solver.info; and a warm start is a solution or a list with x, z and s,
## where Python has the classes WarmStart and BatchedWarmStart. The
## assertions on those classes (isinstance) are left out.
##
## Not ported:
## - test_warm_start_cpu_gpu_parity: needs CUDA.
## - test_to_warm_start_types, test_batched_warm_start_indexing,
##   test_solver_to_warm_start_type: tests of the Python classes WarmStart and
##   BatchedWarmStart (type, length, indexing), which this package does not
##   have.
## - test_warm_start_retry_on_failure,
##   test_warm_start_partial_failure_preserves_successful_warm_results,
##   test_warm_start_no_retry_on_success,
##   test_warm_start_no_retry_without_warm_start,
##   test_warm_start_retry_on_infeasible,
##   test_warm_start_no_retry_on_max_iterations,
##   test_warm_start_custom_no_retry, test_solver_warm_start_retry_on_failure:
##   they replace the solve of the Python backend object (solver._impl) by a
##   mock that counts the calls and falsifies the status.
## - the second assertion of test_solver_warm_start_type_validation: that a
##   BatchedWarmStart is rejected by a single-problem solver. Here a warm
##   start with one-column matrices is a valid warm start of one problem.

source("upstream_helpers.R", local = TRUE)

## warnings.catch_warnings(record = True): the value of `expr` and the
## messages of the warnings it raised.
record_warnings <- function(expr) {
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}

## minimize x' P x / 2 + q' x  s.t.  x + y = 1, x >= 0, y >= 0, x <= 1,
## y <= 1, with P = 2 I
simple_qp <- list(
  n = 2L,
  m = 5L,
  P = diag(c(2, 2)),
  P_values = c(2, 2),
  A = rbind(c(1, 1), c(-1, 0), c(0, -1), c(1, 0), c(0, 1)),
  A_values = c(1, 1, -1, -1, 1, 1),
  cones = moreau_cones(zero = 1, nonneg = 4)
)

## minimize q' x  s.t.  ||(x2, x3)|| <= x1: P = 0, A = -I, so that s = x
soc_problem <- list(
  n = 3L,
  m = 3L,
  P = NULL,
  P_values = numeric(0),
  A = -diag(3),
  A_values = c(-1, -1, -1),
  cones = moreau_cones(soc = 3)
)

make_solver <- function(prob, batch_size = 1L, verbose = FALSE) {
  solver <- moreau_compiled_solver(
    prob$P, prob$A, prob$cones, batch_size = batch_size,
    control = moreau_control(
      solver = "ipm", device = "cpu", verbose = verbose,
      ipm = moreau_ipm_control(direct_solve_method = "qdldl")
    )
  )
  moreau_setup(solver, prob$P_values, prob$A_values)
  solver
}

## @moreau test_warm_start.py::test_nan_warm_start_detected_as_numerical_error_cpu
## Fails here: this package rejects a warm start with NaN with an error,
## where Python solves, gets NumericalError and solves again without the
## warm start. tryCatch() lets the rest of the file run.
prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))
ws <- list(
  x = matrix(NaN, prob$n, 1),
  z = matrix(1, prob$m, 1),
  s = matrix(1, prob$m, 1)
)
solver <- make_solver(prob)
r <- tryCatch(
  record_warnings(moreau_solve(solver, q, b, warm_start = ws)),
  error = function(e) NULL
)
expect_false(is.null(r) || anyNA(r$value$x))
expect_identical(length(r$warnings), 1L)
expect_true(grepl("NumericalError", r$warnings[1]))
expect_true(grepl("without the warm start", r$warnings[1]))

## @moreau test_warm_start.py::test_warm_start_fewer_iterations
prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_identical(sol_cold$status[1], "Solved")
iters_cold <- sol_cold$iterations[1]
ws <- sol_cold
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = ws)
expect_identical(sol_warm$status[1], "Solved")
iters_warm <- sol_warm$iterations[1]
expect_true(iters_warm < iters_cold)
## The warm start converges to the same optimum from another point of the
## central path, hence the tolerance.
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start.py::test_warm_start_perturbed_problem
prob <- simple_qp
q1 <- cbind(c(1, -1))
q2 <- cbind(c(1.1, -0.9))
b <- cbind(c(1, 0, 0, 1, 1))
solver1 <- make_solver(prob)
sol1 <- moreau_solve(solver1, q1, b)
expect_identical(sol1$status[1], "Solved")
solver2_cold <- make_solver(prob)
sol2_cold <- moreau_solve(solver2_cold, q2, b)
expect_identical(sol2_cold$status[1], "Solved")
ws <- sol1
solver2_warm <- make_solver(prob)
sol2_warm <- moreau_solve(solver2_warm, q2, b, warm_start = ws)
expect_identical(sol2_warm$status[1], "Solved")
expect_true(allclose(sol2_warm$x, sol2_cold$x, atol = 1e-4))

## @moreau test_warm_start.py::test_warm_start_soc
prob <- soc_problem
q <- cbind(c(1, 0.5, 0.5))
b <- cbind(c(0, 0, 0))
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_identical(sol_cold$status[1], "Solved")
ws <- sol_cold
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = ws)
expect_identical(sol_warm$status[1], "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-6))

## @moreau test_warm_start.py::test_warm_start_bad_point_still_converges
prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))
solver_ref <- make_solver(prob)
sol_ref <- moreau_solve(solver_ref, q, b)
expect_identical(sol_ref$status[1], "Solved")
## A point that is reasonable but not optimal.
ws <- list(
  x = cbind(c(0.5, 0.5)),
  z = matrix(1, prob$m, 1),
  s = matrix(1, prob$m, 1)
)
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = ws)
expect_true(sol_warm$status[1] %in% c("Solved", "AlmostSolved"))
expect_true(allclose(sol_warm$x, sol_ref$x, atol = 1e-5))

## @moreau test_warm_start.py::test_warm_start_validation_wrong_type
prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))
solver <- make_solver(prob)
expect_error(
  moreau_solve(solver, q, b, warm_start = "not a warm start"),
  "warm_start` must be a solution or a list"
)

## @moreau test_warm_start.py::test_warm_start_validation_wrong_dims
prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))
solver <- make_solver(prob)
## x of the wrong dimension
ws <- list(
  x = matrix(0, prob$n + 1L, 1),
  z = matrix(1, prob$m, 1),
  s = matrix(1, prob$m, 1)
)
expect_error(moreau_solve(solver, q, b, warm_start = ws))

## @moreau test_warm_start.py::test_warm_start_batched
prob <- simple_qp
batch_size <- 2L
q_batch <- cbind(c(1, -1), c(0.5, -0.5))
b_batch <- cbind(c(1, 0, 0, 1, 1), c(1, 0, 0, 1, 1))
solver_cold <- make_solver(prob, batch_size = batch_size)
sol_cold <- moreau_solve(solver_cold, q_batch, b_batch)
expect_true(all(sol_cold$status == "Solved"))
## The solution of the batch is its warm start, one problem per column.
ws <- sol_cold
expect_identical(ncol(ws$x), batch_size)
solver_warm <- make_solver(prob, batch_size = batch_size)
sol_warm <- moreau_solve(solver_warm, q_batch, b_batch, warm_start = ws)
expect_true(all(sol_warm$status == "Solved"))
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## --- The solver for one problem -----------------------------------------------

simple_qp_single <- list(
  P = diag(c(2, 2)),
  q = c(1, -1),
  A = rbind(
    c(1, 1),   # equality: x + y = 1
    c(-1, 0),  # x >= 0
    c(0, -1),  # y >= 0
    c(1, 0),   # x <= 1
    c(0, 1)    # y <= 1
  ),
  b = c(1, 0, 0, 1, 1),
  cones = moreau_cones(zero = 1, nonneg = 4),
  n = 2L,
  m = 5L
)

make_single_solver <- function(prob) {
  moreau_solver(prob$P, prob$q, prob$A, prob$b, cones = prob$cones,
                control = moreau_control(solver = "ipm", device = "cpu"))
}

## @moreau test_warm_start.py::test_solver_warm_start_fewer_iterations
prob <- simple_qp_single
solver_cold <- make_single_solver(prob)
sol_cold <- moreau_solve(solver_cold)
expect_identical(sol_cold$status, "Solved")
iters_cold <- sol_cold$iterations
ws <- sol_cold
solver_warm <- make_single_solver(prob)
sol_warm <- moreau_solve(solver_warm, warm_start = ws)
expect_identical(sol_warm$status, "Solved")
iters_warm <- sol_warm$iterations
expect_true(iters_warm < iters_cold)
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start.py::test_solver_warm_start_type_validation
solver <- make_single_solver(simple_qp_single)
expect_error(
  moreau_solve(solver, warm_start = "not a warm start"),
  "warm_start` must be a solution or a list"
)

## @moreau test_warm_start.py::test_solver_warm_start_dim_validation
solver <- make_single_solver(simple_qp_single)
ws_bad <- list(
  x = numeric(3),  # wrong: n = 2
  z = rep(1, 5),
  s = rep(1, 5)
)
expect_error(moreau_solve(solver, warm_start = ws_bad), "warm_start\\$x` must have length")
