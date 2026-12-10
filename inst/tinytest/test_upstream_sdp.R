## Port of Moreau's packages/moreau/tests/python/test_sdp.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances.
## Positive semidefinite cones: the solve, the derivatives against finite
## differences, and the checks of the cone sizes.
##
## The data that the Python file draws from numpy's random number generator,
## and the conic form that CVXPY gives its log-determinant problem, are in
## upstream_sdp_data.R, written by dev/ref_upstream_sdp.py.
##
## Not ported:
## - TestPSDValidation::test_psd_degree: the Python cones object has a method
##   degree(), which this package does not have.
## - TestPSDForwardCUDA (3 tests) and TestPSDBackwardCUDA (1 test): they need
##   CUDA.

source("upstream_helpers.R", local = TRUE)
source("upstream_sdp_data.R", local = TRUE)

EPS_FD <- 1e-5
TOL_FD <- 1e-2

sdp_control <- function(enable_grad) {
  moreau_control(
    device = "cpu", enable_grad = enable_grad, verbose = FALSE,
    ipm = moreau_ipm_control(tol_gap_abs = 1e-9, tol_feas = 1e-9)
  )
}

## A new solver for every solve; returns the solution (x, z, s).
solve_fresh <- function(P, A, cones, q, b) {
  P_sym <- 0.5 * (P + t(P))
  moreau(P_sym, q, A, b, cones, sdp_control(FALSE))
}

## The gradients with respect to q and b of the loss whose gradients with
## respect to x, z and s are dx_bar, dy_bar and ds_bar.
backward_moreau <- function(P, A, q, b, cones, dx_bar, dy_bar, ds_bar) {
  P_sym <- 0.5 * (P + t(P))
  solver <- moreau_solver(P_sym, q, A, b, cones, sdp_control(TRUE))
  moreau_solve(solver)
  grads <- moreau_backward(solver, dx = dx_bar, dz = dy_bar, ds = ds_bar)
  list(
    dP = moreau_as_matrix(solver, grads$dP_values, "P"),
    dq = grads$dq,
    dA = moreau_as_matrix(solver, grads$dA_values, "A"),
    db = grads$db
  )
}

## The same gradients by central differences.
fd_backward_dq <- function(P, A, cones, q, b, dx_bar, dy_bar, ds_bar) {
  dq_fd <- numeric(length(q))
  for (j in seq_along(q)) {
    qp <- q
    qp[j] <- qp[j] + EPS_FD
    qm <- q
    qm[j] <- qm[j] - EPS_FD
    sp <- solve_fresh(P, A, cones, qp, b)
    sm <- solve_fresh(P, A, cones, qm, b)
    dq_fd[j] <- (sum(dx_bar * (sp$x - sm$x)) + sum(dy_bar * (sp$z - sm$z)) +
                   sum(ds_bar * (sp$s - sm$s))) / (2 * EPS_FD)
  }
  dq_fd
}

fd_backward_db <- function(P, A, cones, q, b, dx_bar, dy_bar, ds_bar) {
  db_fd <- numeric(length(b))
  for (j in seq_along(b)) {
    bp <- b
    bp[j] <- bp[j] + EPS_FD
    bm <- b
    bm[j] <- bm[j] - EPS_FD
    sp <- solve_fresh(P, A, cones, q, bp)
    sm <- solve_fresh(P, A, cones, q, bm)
    db_fd[j] <- (sum(dx_bar * (sp$x - sm$x)) + sum(dy_bar * (sp$z - sm$z)) +
                   sum(ds_bar * (sp$s - sm$s))) / (2 * EPS_FD)
  }
  db_fd
}

## --- TestPSDForward ---------------------------------------------------------

## @moreau test_sdp.py::TestPSDForward::test_basic_sdp
## minimize ||x||^2 / 2  s.t.  x + s = b, s a 3 by 3 semidefinite matrix
n <- 6L
m <- 6L
sol <- solve_fresh(diag(n), diag(m), moreau_cones(psd = 3), numeric(n),
                   c(-3, 1, 4, 1, 2, 5))
expect_identical(length(sol$x), n)
expect_identical(length(sol$z), m)
expect_identical(length(sol$s), m)

## @moreau test_sdp.py::TestPSDForward::test_psd_dim1
## A semidefinite cone of size 1 is a nonnegative cone:
## minimize x^2 / 2 + 2 x  s.t.  x + s = 0, s >= 0
sol <- solve_fresh(diag(1), diag(1), moreau_cones(psd = 1), 2, 0)
expect_true(sol$x[1] < 0.0 + 1e-6)

## @moreau test_sdp.py::TestPSDForward::test_psd_dim2
n <- 3L
sol <- solve_fresh(diag(n), diag(3), moreau_cones(psd = 2), numeric(n), c(1, 0, 1))
expect_identical(length(sol$x), n)

## @moreau test_sdp.py::TestPSDForward::test_psd_with_equality
## Row 1: x1 + x2 = 1. Rows 2 to 4: a 2 by 2 semidefinite cone.
n <- 2L
m <- 4L
A <- matrix(0, m, n)
A[1, 1] <- 1
A[1, 2] <- 1
A[2, 1] <- 1
A[3, ] <- 0
A[4, 2] <- 1
sol <- solve_fresh(diag(n), A, moreau_cones(zero = 1, psd = 2), numeric(n),
                   c(1, 2, 0, 2))
expect_true(abs(sol$x[1] + sol$x[2] - 1.0) < 1e-6)

## @moreau test_sdp.py::TestPSDForward::test_multiple_psd_cones
## Two semidefinite cones, 2 by 2 and 3 by 3; b holds two identity matrices.
n <- 9L
sol <- solve_fresh(diag(n), diag(9), moreau_cones(psd = c(2, 3)), numeric(n),
                   c(1, 0, 1, 1, 0, 0, 1, 0, 1))
expect_identical(length(sol$x), n)

## --- TestPSDLogDetSchurRegression ------------------------------------------

## @moreau test_sdp.py::TestPSDLogDetSchurRegression::test_logdet_schur_psd_solves
## maximize log det(Lambda) - trace(Lambda S) with the inverse of Lambda
## bounded by a matrix of unit diagonal, in the conic form CVXPY gives it.
d <- upstream_sdp_data$test_logdet_schur_psd_solves
A <- matrix(0, d$m, d$n)
A[cbind(d$A_i, d$A_j)] <- d$A_x
cones <- moreau_cones(zero = d$zero, nonneg = d$nonneg, soc = d$soc, exp = d$exp,
                      power = d$power, psd = d$psd)
solver <- moreau_solver(NULL, d$c, A, d$b, cones, moreau_control(device = "cpu"))
info <- moreau_solve(solver)
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, 2.6143375, atol = 1e-4))

## --- TestPSDBackward ---------------------------------------------------------

## One 3 by 3 semidefinite cone; b is the identity matrix.
bw <- list(
  n = 6L, m = 6L,
  P = upstream_sdp_data$backward_setup$P,
  A = diag(6),
  q = upstream_sdp_data$backward_setup$q,
  b = c(1, 0, 0, 1, 0, 1),
  cones = moreau_cones(psd = 3)
)

## @moreau test_sdp.py::TestPSDBackward::test_backward_dq
d <- upstream_sdp_data$test_backward_dq
ds_bar <- numeric(bw$m)
g <- backward_moreau(bw$P, bw$A, bw$q, bw$b, bw$cones, d$dx_bar, d$dy_bar, ds_bar)
dq_fd <- fd_backward_dq(bw$P, bw$A, bw$cones, bw$q, bw$b, d$dx_bar, d$dy_bar, ds_bar)
expect_true(allclose(g$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))

## @moreau test_sdp.py::TestPSDBackward::test_backward_db
d <- upstream_sdp_data$test_backward_db
ds_bar <- numeric(bw$m)
g <- backward_moreau(bw$P, bw$A, bw$q, bw$b, bw$cones, d$dx_bar, d$dy_bar, ds_bar)
db_fd <- fd_backward_db(bw$P, bw$A, bw$cones, bw$q, bw$b, d$dx_bar, d$dy_bar, ds_bar)
expect_true(allclose(g$db, db_fd, rtol = 1e-5, atol = TOL_FD))

## @moreau test_sdp.py::TestPSDBackward::test_backward_psd_dim1
## Two semidefinite cones of size 1 (as nonnegative cones).
d <- upstream_sdp_data$test_backward_psd_dim1
P <- diag(2) * 2.0
A <- diag(2)
q <- c(1, -1)
b <- c(0, 0)
cones <- moreau_cones(psd = c(1, 1))
ds_bar <- numeric(2)
g <- backward_moreau(P, A, q, b, cones, d$dx_bar, d$dy_bar, ds_bar)
dq_fd <- fd_backward_dq(P, A, cones, q, b, d$dx_bar, d$dy_bar, ds_bar)
expect_true(allclose(g$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))

## @moreau test_sdp.py::TestPSDBackward::test_backward_mixed_psd_zero
## One equality row and a 2 by 2 semidefinite cone.
d <- upstream_sdp_data$test_backward_mixed_psd_zero
P <- diag(4)
cones <- moreau_cones(zero = 1, psd = 2)
ds_bar <- numeric(4)
g <- backward_moreau(P, d$A, d$q, d$b, cones, d$dx_bar, d$dy_bar, ds_bar)
dq_fd <- fd_backward_dq(P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, ds_bar)
expect_true(allclose(g$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))

## --- TestPSDValidation ------------------------------------------------------

## @moreau test_sdp.py::TestPSDValidation::test_psd_dim_zero_rejected
expect_error(moreau_cones(psd = 0), "psd.*must be at least 1")

## @moreau test_sdp.py::TestPSDValidation::test_psd_negative_dim_rejected
expect_error(moreau_cones(psd = -1), "psd.*must be at least 1")

## @moreau test_sdp.py::TestPSDValidation::test_psd_total_constraints
## 2 zero rows + 3 * 4 / 2 + 2 * 3 / 2 = 2 + 6 + 3 = 11
cones <- moreau_cones(zero = 2, psd = c(3, 2))
expect_equal(moreau:::cones_num_rows(cones), 11)
