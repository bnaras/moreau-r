## Port of Moreau's packages/moreau/tests/python/test_numerical_edge_cases.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. Ill-conditioned and badly scaled problems, problems at the
## edge of infeasibility, and degenerate problem structures.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.
##
## Two upstream tests (test_near_zero_P_diagonal and test_large_q) are marked
## as strictly expected to fail: they describe a known limitation, and pytest
## reports an error when their assertions hold. They are ported as that:
## their assertions must not all hold.

source("upstream_helpers.R", local = TRUE)

## _solve_qp() of the upstream file.
solve_qp <- function(P, q, A, b, cones, ...) {
  args <- list(...)
  if (is.null(args$verbose)) args$verbose <- FALSE
  if (is.null(args$max_iter)) args$max_iter <- 200
  if (is.null(args$solver)) args$solver <- "ipm"
  moreau(P, q, A, b, cones, control = do.call(moreau_control, args))
}

## _assert_optimal() of the upstream file: the two comparisons with a known
## optimum, as two logical values. The accuracy of the interior point method
## is relative to the scale of the problem, so the coordinates are compared
## at the scale of the optimum and the objective at that of its value.
optimal <- function(x, expected, P, q, rtol = 1e-6) {
  obj <- function(v) 0.5 * sum(v * (P %*% v)) + sum(q * v)
  c(
    x = allclose(x, expected, rtol = rtol, atol = rtol * max(abs(expected))),
    objective = abs(obj(x) - obj(expected)) <= rtol * max(1, abs(obj(expected)))
  )
}

## numpy.allclose(a, b, atol = atol), with its default rtol.
np_allclose_atol <- function(a, b, atol) {
  allclose(a, b, rtol = 1e-5, atol = atol)
}

## ---------------------------------------------------------------------------
## P with a wide spread of eigenvalues
## ---------------------------------------------------------------------------

## @moreau test_numerical_edge_cases.py::TestIllConditionedP::test_large_condition_number
## Eigenvalues 1e-6 and 1e6: condition number 1e12.
P <- diag(c(1e-6, 1e6))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1, 1)
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_identical(sol$status, "Solved")
## The unconstrained minimizer x = -q / diag(P) = (-1e6, -1e-6) satisfies x <= 0.
ok <- optimal(sol$x, c(-1e6, -1e-6), P, q)
expect_true(ok[["x"]])
expect_true(ok[["objective"]])

## @moreau test_numerical_edge_cases.py::TestIllConditionedP::test_near_zero_P_diagonal
## Strictly expected to fail upstream. P = 1e-10 I is positive definite, so
## the problem is bounded, with the unique optimum x = (-1e10, 10). The
## interior point method reports DualInfeasible, which is wrong (as Clarabel
## does; Moreau's issue 38).
eps <- 1e-10
P <- diag(c(eps, eps))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1, -1)
b <- c(10, 10)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones, device = "cpu")
expect_false(identical(sol$status, "Solved") && all(optimal(sol$x, c(-1e10, 10), P, q)))

## @moreau test_numerical_edge_cases.py::TestIllConditionedP::test_large_P_values
P <- diag(c(1e8, 1e8))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1, 1)
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
## x is near zero: the large P penalizes any deviation.
expect_true(np_allclose_atol(sol$x, 0, atol = 1e-3))

## @moreau test_numerical_edge_cases.py::TestIllConditionedP::test_mixed_scale_P
n <- 3
P <- diag(c(1e-4, 1, 1e4))
A <- diag(n)
q <- c(1, 1, 1)
b <- numeric(n)
cones <- moreau_cones(nonneg = n)
sol <- solve_qp(P, q, A, b, cones)
expect_identical(sol$status, "Solved")
## The unconstrained minimizer x = -q / diag(P) satisfies x <= 0.
ok <- optimal(sol$x, c(-1e4, -1, -1e-4), P, q)
expect_true(ok[["x"]])
expect_true(ok[["objective"]])

## ---------------------------------------------------------------------------
## q, b or A of extreme magnitude
## ---------------------------------------------------------------------------

## @moreau test_numerical_edge_cases.py::TestBadlyScaledData::test_large_q
## Strictly expected to fail upstream. minimize ||x||^2 / 2 + 1e10 (x1 + x2)
## s.t. x <= 0 has the unique optimum x = (-1e10, -1e10). The interior point
## method reports DualInfeasible, which is wrong (as Clarabel does; Moreau's
## issue 38).
P <- diag(c(1, 1))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1e10, 1e10)
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones, device = "cpu")
expect_false(identical(sol$status, "Solved") && all(optimal(sol$x, c(-1e10, -1e10), P, q)))

## @moreau test_numerical_edge_cases.py::TestBadlyScaledData::test_tiny_q
P <- diag(c(1, 1))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1e-12, 1e-12)
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_numerical_edge_cases.py::TestBadlyScaledData::test_large_b
P <- diag(c(1, 1))
A <- rbind(c(1, 0), c(0, 1))
q <- c(1, 1)
b <- c(1e10, 1e10)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
expect_false(any(is.nan(sol$x)))

## @moreau test_numerical_edge_cases.py::TestBadlyScaledData::test_mixed_scale_A
P <- diag(c(1, 1))
A <- rbind(c(1e-6, 1e6), c(1e6, 1e-6))
q <- c(1, 1)
b <- c(1, 1)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
## The solver ends without a NaN.
expect_false(any(is.nan(sol$x)))

## @moreau test_numerical_edge_cases.py::TestBadlyScaledData::test_zero_q_zero_b
## minimize x' x / 2 over the nonnegative orthant.
P <- diag(c(1, 1))
A <- diag(2)
q <- numeric(2)
b <- numeric(2)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
## The optimum is the origin; the interior point method need not hit it exactly.
expect_true(np_allclose_atol(sol$x, 0, atol = 1e-3))

## ---------------------------------------------------------------------------
## Detection of infeasibility
## ---------------------------------------------------------------------------

## @moreau test_numerical_edge_cases.py::TestInfeasibilityEdgeCases::test_contradictory_equality_three_vars
## x1 + x2 = 1 and x1 + x2 = 2: primal infeasible.
P <- diag(c(1, 1))
A <- rbind(c(1, 1), c(1, 1))
q <- numeric(2)
b <- c(1, 2)
cones <- moreau_cones(zero = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible"))

## @moreau test_numerical_edge_cases.py::TestInfeasibilityEdgeCases::test_infeasible_nonneg_and_equality
## x = -1 and x >= 0.
P <- matrix(1, 1, 1)
A <- rbind(1, -1)
q <- 0
b <- c(-1, 0)  # x = -1; -x + s = 0, so that s = x >= 0
cones <- moreau_cones(zero = 1, nonneg = 1)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible"))

## @moreau test_numerical_edge_cases.py::TestInfeasibilityEdgeCases::test_unbounded_no_constraints
## minimize -x with x >= 0 only: dual infeasible (unbounded).
P <- matrix(0, 1, 1)
A <- matrix(-1, 1, 1)  # -x + s = 0 with s >= 0, so that x >= 0
q <- -1
b <- 0
cones <- moreau_cones(nonneg = 1)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("DualInfeasible", "AlmostDualInfeasible"))

## @moreau test_numerical_edge_cases.py::TestInfeasibilityEdgeCases::test_redundant_constraints_feasible
## x >= 0 stated twice: redundant, and feasible.
P <- matrix(1, 1, 1)
A <- rbind(-1, -1)
q <- 1
b <- c(0, 0)
cones <- moreau_cones(nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_numerical_edge_cases.py::TestInfeasibilityEdgeCases::test_barely_feasible
P <- diag(c(1, 1))
A <- rbind(
  c(1, 1),   # x1 + x2 = 1
  c(-1, 0),  # x1 >= 0
  c(0, -1)   # x2 >= 0
)
q <- c(0, 0)
b <- c(1, 0, 0)
cones <- moreau_cones(zero = 1, nonneg = 2)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
expect_true(np_allclose_atol(sol$x[1] + sol$x[2], 1, atol = 1e-5))

## ---------------------------------------------------------------------------
## Degenerate or unusual structures
## ---------------------------------------------------------------------------

## @moreau test_numerical_edge_cases.py::TestDegenerateProblemStructures::test_zero_P_feasible
## P = 0: a linear program. minimize x1 + x2 subject to x = b.
n <- 2
m <- 2
P <- matrix(0, n, n)
A <- diag(n)
q <- c(1, 1)
b <- c(0.5, 0.5)
cones <- moreau_cones(zero = m)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
expect_true(np_allclose_atol(sol$x, c(0.5, 0.5), atol = 1e-5))

## @moreau test_numerical_edge_cases.py::TestDegenerateProblemStructures::test_single_variable_single_constraint
P <- matrix(2, 1, 1)
A <- matrix(-1, 1, 1)
q <- -1
b <- 0
cones <- moreau_cones(nonneg = 1)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
## minimize x^2 - x subject to x >= 0: x = 0.5.
expect_true(np_allclose_atol(sol$x, 0.5, atol = 1e-5))

## @moreau test_numerical_edge_cases.py::TestDegenerateProblemStructures::test_many_redundant_constraints
## Twenty copies of the row x1 + x2 <= 10.
num_copies <- 20
P <- diag(c(1, 1))
A <- matrix(1, num_copies, 2)
q <- c(1, 1)
b <- rep(10, num_copies)
cones <- moreau_cones(nonneg = num_copies)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_numerical_edge_cases.py::TestDegenerateProblemStructures::test_equality_only_problem
n <- 2
m <- 2
P <- diag(c(1, 1))
A <- diag(n)
q <- c(1, -1)
b <- c(0.5, 0.5)
cones <- moreau_cones(zero = m)
sol <- solve_qp(P, q, A, b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))
## The equality constraints fix x.
expect_true(np_allclose_atol(sol$x, c(0.5, 0.5), atol = 1e-5))

## ---------------------------------------------------------------------------
## The same through the batch solver
## ---------------------------------------------------------------------------

## @moreau test_numerical_edge_cases.py::TestBatchedNumericalEdgeCases::test_mixed_feasible_infeasible_batch
## One variable and two equality rows x = b1, x = b2: feasible for b = (0, 0),
## infeasible for b = (1, 2).
cones <- moreau_cones(zero = 2)
solver <- moreau_compiled_solver(
  P = matrix(1, 1, 1), A = rbind(1, 1), cones = cones, batch_size = 2L,
  control = moreau_control(solver = "ipm", verbose = FALSE, max_iter = 200)
)
moreau_setup(solver, P_values = 1, A_values = c(1, 1))
qs <- cbind(0, 0)
bs <- cbind(c(0, 0), c(1, 2))
sol <- moreau_solve(solver, qs, bs)
expect_true(sol$status[1] %in% c("Solved", "AlmostSolved"))
## The second may be found infeasible or run out of iterations.
expect_true(sol$status[2] %in% c(
  "PrimalInfeasible", "AlmostPrimalInfeasible", "MaxIterations",
  "Solved", "AlmostSolved"
))

## @moreau test_numerical_edge_cases.py::TestBatchedNumericalEdgeCases::test_batched_ill_conditioned
n <- 2
m <- 2
cones <- moreau_cones(nonneg = 2)
batch <- 3L
solver <- moreau_compiled_solver(
  P = diag(n), A = diag(m), cones = cones, batch_size = batch,
  control = moreau_control(solver = "ipm", verbose = FALSE, max_iter = 200)
)
## Another condition number in every problem.
P_vals <- cbind(c(1e-4, 1e4), c(1, 1), c(1e-2, 1e2))
A_vals <- matrix(1, m, batch)
moreau_setup(solver, P_vals, A_vals)
qs <- matrix(1, n, batch)
bs <- matrix(0, m, batch)
sol <- moreau_solve(solver, qs, bs)
for (i in seq_len(batch)) {
  expect_false(any(is.nan(sol$x[, i])), info = i)
}
