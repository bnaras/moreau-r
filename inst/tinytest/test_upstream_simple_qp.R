## Port of Moreau's packages/moreau/tests/python/test_simple_qp.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances.

source("upstream_helpers.R", local = TRUE)

## @moreau test_simple_qp.py::test_simple_qp
## A simple QP with equality and inequality constraints.
n <- 2L
m <- 3L
P <- diag(c(1, 1))
q <- c(2, 1)
A <- rbind(
  c(1, 1), # x1 + x2 = 1
  c(1, 0), # x1 <= 2
  c(0, 1)  # x2 <= 2
)
b <- c(1, 2, 2)
cones <- moreau_cones(zero = 1, nonneg = 2)
control <- moreau_control(max_iter = 50, verbose = FALSE)
solver <- moreau_solver(P, q, A, b, cones, control)
result <- moreau_solve(solver)
expect_true(solved_or_almost(result$status))
## The solution of the Clarabel reference solver.
expected_x <- c(2.4308818538642494e-10, 0.9999999997569121)
expected_s <- c(0.0, 1.9999999997569118, 1.0000000002430876)
expect_identical(length(result$x), n)
expect_true(allclose(result$x, expected_x, rtol = 1e-6, atol = 1e-6))
expect_identical(length(result$s), m)
expect_true(allclose(result$s, expected_s, rtol = 1e-6, atol = 1e-6))
expect_true(abs((result$x[1] + result$x[2]) - 1) < 1e-6)
expect_true(result$x[1] <= 2 + 1e-6)
expect_true(result$x[2] <= 2 + 1e-6)

## @moreau test_simple_qp.py::test_solver_dimensions_with_batch_hint
n <- 5L
m <- 3L
solver <- moreau_solver(
  P = diag(n), q = numeric(n), A = matrix(0, m, n), b = numeric(m),
  cones = moreau_cones(nonneg = m), control = moreau_control(verbose = FALSE)
)
expect_identical(solver$n, n)
expect_identical(solver$m, m)

## @moreau test_simple_qp.py::test_cones
## The Python class is filled field by field; moreau_cones() takes the counts
## as arguments. Its degree() has no counterpart here and is left out.
cones <- moreau_cones()
expect_identical(cones$zero, 0L)
expect_identical(cones$nonneg, 0L)
expect_identical(cones$exp, 0L)
expect_identical(length(cones$soc), 0L)
expect_identical(length(cones$power), 0L)
cones <- moreau_cones(zero = 2, nonneg = 5, soc = 3)
expect_identical(cones$zero, 2L)
expect_identical(cones$nonneg, 5L)
expect_identical(length(cones$soc), 1L)
## Rows in all: zero 2, nonneg 5, the second-order cone 3.
expect_identical(moreau:::cones_num_rows(cones), 2L + 5L + 3L)

## @moreau test_simple_qp.py::test_settings
## The Python settings are changed in place; here they are set when made.
control <- moreau_control()
expect_identical(control$max_iter, 200L)
expect_false(control$verbose)
expect_identical(control$ipm$tol_gap_abs, 1e-8)
control <- moreau_control(max_iter = 100, verbose = FALSE,
                          ipm = moreau_ipm_control(tol_gap_abs = 1e-6))
expect_identical(control$max_iter, 100L)
expect_false(control$verbose)
expect_identical(control$ipm$tol_gap_abs, 1e-6)
