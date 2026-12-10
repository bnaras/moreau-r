## Adaptations, not exact ports, of the tests of Moreau's
## packages/moreau/tests/python/test_warm_start.py and test_caching.py (tag
## v0.5.0, Apache License 2.0) that replace the solve of the Python backend
## object (solver._impl) by a mock, to count its calls and to falsify the
## status it returns. The problems and the assertions are those of the Python
## tests. What is adapted is the mock: here it replaces `solver$ptr`, the
## backend object of this package, which moreau_solve() calls as
## solver$ptr$solve(q, b, x, z, s, z_x) with a warm start and as
## solver$ptr$solve(q, b) when it solves again without one.
##
## Other differences of the interface: a batch is one problem per column;
## the status is read from the solution; and the warning names the problems
## from 1 ("problem 3" where Python has "[2]") and says "without the warm
## start" where Python says "without warm start".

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

## The status codes of the backend: the position in the list of statuses,
## from 0.
status_code <- function(name) {
  match(name, moreau:::STATUS_NAMES) - 1L
}
SOLVED <- status_code("Solved")
PRIMAL_INFEASIBLE <- status_code("PrimalInfeasible")
MAX_ITERATIONS <- status_code("MaxIterations")
NUMERICAL_ERROR <- status_code("NumericalError")

## Replace the backend of `solver` by one whose solve() passes the real
## result and whether the call had a warm start through `change`. Returns a
## function that gives the number of solve and setup calls so far.
mock_backend <- function(solver, change = function(result, warm) result) {
  real <- solver$ptr
  calls <- c(solve = 0L, setup = 0L)
  mock <- new.env()
  mock$backward <- real$backward
  mock$setup <- function(...) {
    calls[["setup"]] <<- calls[["setup"]] + 1L
    real$setup(...)
  }
  mock$setup_shared <- function(...) {
    calls[["setup"]] <<- calls[["setup"]] + 1L
    real$setup_shared(...)
  }
  mock$solve <- function(q, b, ...) {
    calls[["solve"]] <<- calls[["solve"]] + 1L
    change(real$solve(q, b, ...), warm = ...length() > 0L && !is.null(..1))
  }
  solver$ptr <- mock
  function() calls
}

simple_qp <- list(
  n = 2L, m = 5L,
  P = diag(c(2, 2)), P_values = c(2, 2),
  A = rbind(c(1, 1), c(-1, 0), c(0, -1), c(1, 0), c(0, 1)),
  A_values = c(1, 1, -1, -1, 1, 1),
  cones = moreau_cones(zero = 1, nonneg = 4)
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

prob <- simple_qp
q <- cbind(c(1, -1))
b <- cbind(c(1, 0, 0, 1, 1))

## @moreau test_warm_start.py::test_warm_start_retry_on_failure
solver <- make_solver(prob)
sol_cold <- moreau_solve(solver, q, b)
expect_identical(sol_cold$status[1], "Solved")
ws <- sol_cold
solver2 <- make_solver(prob)
calls <- mock_backend(solver2, function(result, warm) {
  if (warm) result$status <- NUMERICAL_ERROR
  result
})
r <- record_warnings(moreau_solve(solver2, q, b, warm_start = ws))
expect_identical(calls()[["solve"]], 2L)
expect_identical(length(r$warnings), 1L)
expect_true(grepl("without the warm start", r$warnings[1]))
expect_true(grepl("NumericalError", r$warnings[1]))
expect_identical(r$value$status[1], "Solved")

## @moreau test_warm_start.py::test_warm_start_partial_failure_preserves_successful_warm_results
batch_size <- 4L
q4 <- matrix(c(1, -1), 2, batch_size)
b4 <- matrix(c(1, 0, 0, 1, 1), 5, batch_size)
solver <- make_solver(prob, batch_size = batch_size)
sol_cold <- moreau_solve(solver, q4, b4)
ws <- sol_cold
solver2 <- make_solver(prob, batch_size = batch_size)
failed_index <- 3L
calls <- mock_backend(solver2, function(result, warm) {
  if (warm) {
    ## The warm-started solve fails for one problem only, whose x is marked.
    statuses <- rep(SOLVED, batch_size)
    statuses[failed_index] <- NUMERICAL_ERROR
    result$status <- statuses
    result$x[(failed_index - 1L) * prob$n + seq_len(prob$n)] <- 99
  } else {
    ## The solve without warm start marks every x.
    result$x <- result$x + 1000
  }
  result
})
r <- record_warnings(moreau_solve(solver2, q4, b4, warm_start = ws))
sol <- r$value
for (i in seq_len(batch_size)) {
  if (i == failed_index) next
  expect_true(max(sol$x[, i]) < 1000, info = i)
}
expect_true(max(sol$x[, failed_index]) >= 1000)
for (i in seq_len(batch_size)) {
  expect_identical(sol$status[i], "Solved", info = i)
}
## The warning names the problem that failed.
expect_true(any(grepl("problem 3", r$warnings)))

## @moreau test_warm_start.py::test_warm_start_no_retry_on_success
solver <- make_solver(prob)
ws <- moreau_solve(solver, q, b)
solver2 <- make_solver(prob)
calls <- mock_backend(solver2)
r <- record_warnings(moreau_solve(solver2, q, b, warm_start = ws))
expect_identical(calls()[["solve"]], 1L)
expect_identical(length(r$warnings), 0L)
expect_identical(r$value$status[1], "Solved")

## @moreau test_warm_start.py::test_warm_start_no_retry_without_warm_start
solver <- make_solver(prob)
calls <- mock_backend(solver, function(result, warm) {
  result$status <- MAX_ITERATIONS
  result
})
r <- record_warnings(moreau_solve(solver, q, b))
expect_identical(calls()[["solve"]], 1L)
expect_identical(length(r$warnings), 0L)
expect_identical(r$value$status[1], "MaxIterations")

## @moreau test_warm_start.py::test_warm_start_retry_on_infeasible
solver <- make_solver(prob)
ws <- moreau_solve(solver, q, b)
solver2 <- make_solver(prob)
calls <- mock_backend(solver2, function(result, warm) {
  if (warm) result$status <- PRIMAL_INFEASIBLE
  result
})
r <- record_warnings(moreau_solve(solver2, q, b, warm_start = ws))
expect_identical(calls()[["solve"]], 2L)
expect_identical(length(r$warnings), 1L)
expect_true(grepl("PrimalInfeasible", r$warnings[1]))
expect_identical(r$value$status[1], "Solved")

## @moreau test_warm_start.py::test_warm_start_no_retry_on_max_iterations
solver <- make_solver(prob)
ws <- moreau_solve(solver, q, b)
solver2 <- make_solver(prob)
calls <- mock_backend(solver2, function(result, warm) {
  result$status <- MAX_ITERATIONS
  result
})
r <- record_warnings(moreau_solve(solver2, q, b, warm_start = ws))
expect_identical(calls()[["solve"]], 1L)
expect_identical(length(r$warnings), 0L)
expect_identical(r$value$status[1], "MaxIterations")

## @moreau test_warm_start.py::test_warm_start_custom_no_retry
solver <- make_solver(prob)
ws <- moreau_solve(solver, q, b)
solver2 <- moreau_compiled_solver(
  prob$P, prob$A, prob$cones, batch_size = 1L,
  control = moreau_control(
    device = "cpu",
    ipm = moreau_ipm_control(direct_solve_method = "qdldl",
                             warm_start_no_retry = c("Solved", "MaxIterations"))
  )
)
moreau_setup(solver2, prob$P_values, prob$A_values)
calls <- mock_backend(solver2, function(result, warm) {
  if (warm) result$status <- MAX_ITERATIONS
  result
})
r <- record_warnings(moreau_solve(solver2, q, b, warm_start = ws))
expect_identical(calls()[["solve"]], 1L)
expect_identical(length(r$warnings), 0L)
expect_identical(r$value$status[1], "MaxIterations")

## @moreau test_warm_start.py::test_solver_warm_start_retry_on_failure
make_single_solver <- function() {
  moreau_solver(prob$P, c(1, -1), prob$A, c(1, 0, 0, 1, 1), cones = prob$cones,
                control = moreau_control(solver = "ipm", device = "cpu"))
}
solver <- make_single_solver()
ws <- moreau_solve(solver)
solver2 <- make_single_solver()
calls <- mock_backend(solver2, function(result, warm) {
  if (warm) result$status <- NUMERICAL_ERROR
  result
})
r <- record_warnings(moreau_solve(solver2, warm_start = ws))
expect_identical(calls()[["solve"]], 2L)
expect_identical(length(r$warnings), 1L)
expect_true(grepl("NumericalError", r$warnings[1]))
expect_identical(r$value$status, "Solved")

## @moreau test_caching.py::TestCompiledSolverCaching::test_repeated_solves_reuse_setup
n <- 5L
m <- 5L
P_val <- rep(2, n)
A_val <- rep(-1, m)
q5 <- rep(-1, n)
b5 <- rep(0, m)
solver <- moreau_compiled_solver(
  diag(P_val), diag(A_val), moreau_cones(nonneg = m), batch_size = 1L,
  control = moreau_control(device = "cpu", solver = "ipm", verbose = FALSE)
)
calls <- mock_backend(solver)
backend <- solver$ptr
moreau_setup(solver, P_val, A_val)
## With P = 2 I and A = -I the solution is x = max(-q / 2, -b).
for (case in list(list(q5, b5), list(2 * q5, b5), list(q5, b5 - 2), list(q5, b5))) {
  qi <- case[[1]]
  bi <- case[[2]]
  result <- moreau_solve(solver, cbind(qi), cbind(bi))
  expect_identical(result$status[1], "Solved")
  expect_true(allclose(result$x[, 1], pmax(-qi / 2, -bi), atol = 1e-6))
  expect_true(identical(solver$ptr, backend))
  expect_identical(calls()[["setup"]], 1L)
}
expect_identical(calls()[["solve"]], 4L)
