## Port of Moreau's packages/moreau/tests/python/test_time_limit.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The random numbers of the hard problem come from numpy; they are in
## upstream_time_limit_data.R, written by dev/ref_upstream_time_limit.py.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; and
## the status is read from the solution, not from solver.info.

source("upstream_helpers.R", local = TRUE)
source("upstream_time_limit_data.R", local = TRUE)

## A quadratic program with a poorly conditioned P (n = 50):
## minimize x' P x / 2 + q' x  s.t.  sum(x) = 1, and x in the rows of a
## nonnegative cone.
hard_qp <- local({
  n <- upstream_time_limit_data$n
  P <- matrix(0, n, n)
  P[upper.tri(P, diag = TRUE)] <- upstream_time_limit_data$P_upper
  P[lower.tri(P)] <- t(P)[lower.tri(P)]
  list(
    P = P,
    q = upstream_time_limit_data$q,
    A = rbind(rep(1, n), diag(n)),
    b = c(1, rep(0, n)),
    cones = moreau_cones(zero = 1, nonneg = n)
  )
})

## --- Solver for one problem ---------------------------------------------------

## @moreau test_time_limit.py::TestTimeLimitSolver::test_time_limit_zero_triggers_max_time
## A time limit that cannot be met.
p <- hard_qp
solver <- moreau_solver(
  p$P, p$q, p$A, p$b, p$cones,
  moreau_control(solver = "ipm", device = "cpu", time_limit = 1e-10)
)
solution <- moreau_solve(solver)
expect_true(solution$status %in% c("MaxTime", "Solved"))

## @moreau test_time_limit.py::TestTimeLimitSolver::test_time_limit_allows_completion
## A generous time limit on a problem that solves quickly.
P <- diag(c(1, 1))
q <- c(2, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
b <- c(1, 2, 2)
cones <- moreau_cones(zero = 1, nonneg = 2)
solver <- moreau_solver(
  P, q, A, b, cones,
  moreau_control(solver = "ipm", device = "cpu", time_limit = 60)
)
solution <- moreau_solve(solver)
expect_true(solution$status %in% c("Solved", "AlmostSolved"))

## @moreau test_time_limit.py::TestTimeLimitSolver::test_time_limit_default_is_infinity
settings <- moreau_control(device = "cpu")
expect_identical(settings$time_limit, Inf)

## --- Compiled solver ------------------------------------------------------------

## @moreau test_time_limit.py::TestTimeLimitCompiledSolver::test_compiled_solver_time_limit_zero
n <- 50L
m <- 51L
P <- diag(n)
A <- rbind(rep(1, n), diag(n))
cones <- moreau_cones(zero = 1, nonneg = n)
solver <- moreau_compiled_solver(
  P, A, cones, batch_size = 1L,
  control = moreau_control(
    solver = "ipm", device = "cpu", time_limit = 1e-10,
    ipm = moreau_ipm_control(direct_solve_method = "qdldl")
  )
)
moreau_setup(solver, matrix(1, n, 1), matrix(1, 2 * n, 1))
q <- cbind(upstream_time_limit_data$q_compiled)
b <- cbind(c(1, rep(0, n)))
solution <- moreau_solve(solver, q, b)
expect_true(solution$status[1] %in% c("MaxTime", "Solved"))

## @moreau test_time_limit.py::TestTimeLimitCompiledSolver::test_compiled_solver_batch_time_limit
n <- 2L
m <- 3L
batch_size <- 4L
P <- diag(c(1, 1))
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
cones <- moreau_cones(zero = 1, nonneg = 2)
solver <- moreau_compiled_solver(
  P, A, cones, batch_size = batch_size,
  control = moreau_control(solver = "ipm", device = "cpu", time_limit = 60)
)
P_values <- matrix(c(1, 1), 2, batch_size)
A_values <- matrix(c(1, 1, 1, 1), 4, batch_size)
moreau_setup(solver, P_values, A_values)
q <- matrix(c(2, 1), n, batch_size)
b <- matrix(c(1, 2, 2), m, batch_size)
solution <- moreau_solve(solver, q, b)
## With a generous limit every problem of the batch is solved.
for (i in seq_len(batch_size)) {
  expect_true(solution$status[i] %in% c("Solved", "AlmostSolved"), info = i)
}

## --- Validation -------------------------------------------------------------------

## @moreau test_time_limit.py::TestTimeLimitValidation::test_time_limit_must_be_positive
expect_error(moreau_control(time_limit = 0))
expect_error(moreau_control(time_limit = -1))

## @moreau test_time_limit.py::TestTimeLimitValidation::test_time_limit_accepts_float
settings <- moreau_control(time_limit = 0.5)
expect_identical(settings$time_limit, 0.5)
settings <- moreau_control(time_limit = 100)
expect_identical(settings$time_limit, 100)

## @moreau test_time_limit.py::TestTimeLimitValidation::test_time_limit_accepts_int
## An integer becomes a double.
settings <- moreau_control(time_limit = 10L)
expect_identical(settings$time_limit, 10)
