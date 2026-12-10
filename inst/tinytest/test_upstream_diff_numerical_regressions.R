## Port of Moreau's
## packages/moreau/tests/python/test_diff_numerical_regressions.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Regressions for corrections of the derivative code of the interior point
## method and of the exponential and power cones.
##
## The Python file compares with Clarabel, which it runs during the test.
## dev/ref_upstream_diff_numerical_regressions.py runs Clarabel on the same
## problems and writes its solutions to
## upstream_diff_numerical_regressions_data.R.
##
## Every test of the Python file is ported.

source("upstream_helpers.R", local = TRUE)
source("upstream_diff_numerical_regressions_data.R", local = TRUE)
clarabel <- upstream_diff_numerical_regressions_data

## The cones for kind "exp" or for the exponent of a power cone.
cones_of <- function(kind) {
  if (identical(kind, "exp")) moreau_cones(exp = 1) else moreau_cones(power = kind)
}

## minimize x' diag(P) x / 2 + q' x  subject to  a x + s = b, s in K
## (n = m = 3), on the CPU. Returns the solver and the solution.
solve_problem <- function(P_diag, q, a, b, kind, enable_grad = FALSE, ...) {
  solver <- moreau_solver(
    diag(P_diag, 3), q, a * diag(3), b, cones_of(kind),
    control = moreau_control(device = "cpu", solver = "ipm", enable_grad = enable_grad,
                             verbose = FALSE, ipm = moreau_ipm_control(...))
  )
  list(solver = solver, sol = moreau_solve(solver))
}

central_difference <- function(f, eps) {
  vapply(1:3, function(i) {
    e <- numeric(3)
    e[i] <- 1
    (f(eps * e) - f(-eps * e)) / (2 * eps)
  }, numeric(1))
}

## @moreau test_diff_numerical_regressions.py::test_bug1_dead_code_build_qp_kkt_matrix
## minimize x1^2 + x2^2 subject to x1 + x2 = 2: the solution is (1, 1).
n <- 2L
m <- 1L
P <- diag(c(2, 2))
A <- rbind(c(1, 1))
q <- c(0, 0)
b <- 2
solver <- moreau_solver(P, q, A, b, moreau_cones(zero = m),
                        control = moreau_control(verbose = FALSE))
result <- moreau_solve(solver)
expect_false(is.null(result))
x <- result$x
expect_true(abs(x[1] - 1) < 1e-4)
expect_true(abs(x[2] - 1) < 1e-4)

## @moreau test_diff_numerical_regressions.py::test_bug2_singular_matrix_regularization
## With P = 1e-6 I the optimum lies on the degenerate face of the exponential
## cone, with x of the order of 1e6. x[1] is only weakly determined, so the
## optimal value and x[3] = -q[3] / P are compared with Clarabel.
P <- rep(1e-6, 3)
q <- c(0, -1, 1)
b <- c(0, 1, exp(1))
res <- solve_problem(P, q, 1, b, "exp")
expect_identical(res$sol$status, "Solved")
expect_true(allclose(res$sol$obj_val, clarabel$bug2$obj_val, rtol = 1e-7))
expect_true(allclose(res$sol$x[3], clarabel$bug2$x[3], rtol = 1e-8))

## @moreau test_diff_numerical_regressions.py::test_original_cone_regressions_match_clarabel
## The cone is inactive at each optimum, so these check the solve.
ORIGINAL_CONE_CASES <- list(
  bug3_exp_s_near_zero = list(q = c(1, 0, 0), b = c(-1, 0.5, 1), kind = "exp"),
  bug4_exp_negative_s = list(q = c(0, 1, 0), b = c(0, -0.5, 1), kind = "exp"),
  bug5_power_small_denominator = list(q = c(0, 0, 1), b = c(1, 1, 0.9), kind = 0.5),
  bug6_power_z_zero = list(q = c(0, 0, 0), b = c(1, 1, 0), kind = 0.5),
  bug6_power_z_tiny = list(q = c(0, 0, 0), b = c(1, 1, 1e-15), kind = 0.5)
)
for (case in names(ORIGINAL_CONE_CASES)) {
  cc <- ORIGINAL_CONE_CASES[[case]]
  res <- solve_problem(rep(1, 3), cc$q, 1, cc$b, cc$kind)
  expect_identical(res$sol$status, "Solved", info = case)
  expect_true(allclose(res$sol$x, clarabel$original[[case]], atol = 1e-6), info = case)
}

## @moreau test_diff_numerical_regressions.py::test_exp_power_projection_derivative
## Points c whose projection on the cone makes the cone active: the general
## case, the exponential cone near and on its face s = 0, and the power cone
## with a small second entry. The derivative of the projection is compared
## with finite differences.
PROJECTION_CASES <- list(
  exp_general_a = list(kind = "exp", c = c(1, 1, 1)),
  exp_general_b = list(kind = "exp", c = c(2, 0.5, 0.3)),
  exp_near_s_zero = list(kind = "exp", c = c(0.3, -0.5, 0.4)),
  exp_on_s_zero_face_a = list(kind = "exp", c = c(-1, -0.05, 0.3)),
  exp_on_s_zero_face_b = list(kind = "exp", c = c(-0.4, -1, 0.8)),
  power_general_a = list(kind = 0.3, c = c(0.2, 0.3, 1)),
  power_general_b = list(kind = 0.3, c = c(-0.1, 0.5, 0.8)),
  power_general_c = list(kind = 0.3, c = c(1, 0.1, 0.9)),
  power_small_second = list(kind = 0.3, c = c(1, 0.01, 0.9))
)
for (case in names(PROJECTION_CASES)) {
  kind <- PROJECTION_CASES[[case]]$kind
  c0 <- PROJECTION_CASES[[case]]$c

  ## minimize ||x - c||^2 / 2  subject to  -x + s = 0, s in K
  project <- function(c, enable_grad = FALSE) {
    solve_problem(rep(1, 3), -c, -1, numeric(3), kind, enable_grad,
                  diff_method = "exact", tol_gap_abs = 1e-10, tol_gap_rel = 1e-10,
                  tol_feas = 1e-10)
  }

  res <- project(c0, enable_grad = TRUE)
  expect_identical(res$sol$status, "Solved", info = case)
  ## The cone must be active for this test to mean anything.
  expect_true(sqrt(sum(res$sol$z^2)) > 1e-3, info = case)
  ## Clarabel at its default tolerances is itself accurate to about 2e-5 here.
  expect_true(allclose(res$sol$x, clarabel$projection[[case]], atol = 5e-5), info = case)

  ## q = -c, so the derivative of w' x with respect to c is -dq. The solve is
  ## accurate to about 1e-6, so a step of 1e-3 keeps the noise of the finite
  ## differences near 1e-3; a wrong Jacobian (the identity, say) is off by
  ## more than 0.5.
  w <- c(0.3, -1.1, 0.7)
  analytic <- -moreau_backward(res$solver, w)$dq
  fd <- central_difference(function(d) sum(w * project(c0 + d)$sol$x), 1e-3)
  expect_true(allclose(analytic, fd, atol = 1e-2), info = case)
}

## @moreau test_diff_numerical_regressions.py::test_inactive_exp_cone_gradient_matches_finite_differences
## With the exponential cone inactive, dx/dq = -P^{-1}.
P <- rep(0.5, 3)
b <- c(0, 1, 3)
res <- solve_problem(P, numeric(3), 1, b, "exp", enable_grad = TRUE)
expect_identical(res$sol$status, "Solved")
analytic <- moreau_backward(res$solver, rep(1, 3))$dq
fd <- central_difference(function(d) sum(solve_problem(P, d, 1, b, "exp")$sol$x), 1e-4)
expect_true(allclose(analytic, fd, atol = 1e-5))
expect_true(allclose(analytic, -1 / P, atol = 1e-6))
