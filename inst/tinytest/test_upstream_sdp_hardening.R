## Port of Moreau's packages/moreau/tests/python/test_sdp_hardening.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Positive semidefinite cones: large cones, several cones of different
## sizes, mixes with second-order and exponential cones, infeasible problems
## and numerically hard ones.
##
## The right-hand sides, linear terms and loss gradients that the Python file
## draws from numpy's random number generator are in
## upstream_sdp_hardening_data.R, written by dev/ref_upstream_sdp_hardening.py.
##
## Not ported: the six tests of TestPSDCudaCpuParity that compare the CPU
## with CUDA (test_parity_psd3, test_parity_psd10, test_parity_multiple_psd,
## test_parity_psd_plus_soc, test_parity_chordal_block_diagonal,
## test_parity_mixed_kitchen_sink): they need CUDA.

source("upstream_helpers.R", local = TRUE)
source("upstream_sdp_hardening_data.R", local = TRUE)
hd <- upstream_sdp_hardening_data

EPS_FD <- 1e-5
TOL_FD <- 1e-2
KKT_TOL <- 1e-6

## Number of rows a k by k semidefinite cone takes.
svec_dim <- function(k) (k * (k + 1L)) %/% 2L

## A symmetric matrix as cone rows: the upper triangle column by column, the
## entries off the diagonal scaled by sqrt(2).
dense_to_svec <- function(M) {
  k <- nrow(M)
  svec <- numeric(0)
  for (j in seq_len(k)) {
    for (i in seq_len(j)) {
      svec <- c(svec, if (i == j) M[i, j] else M[i, j] * sqrt(2))
    }
  }
  svec
}

## And back.
svec_to_dense <- function(svec, k) {
  M <- matrix(0, k, k)
  idx <- 1L
  for (j in seq_len(k)) {
    for (i in seq_len(j)) {
      if (i == j) {
        M[i, j] <- svec[idx]
      } else {
        M[i, j] <- svec[idx] / sqrt(2)
        M[j, i] <- M[i, j]
      }
      idx <- idx + 1L
    }
  }
  M
}

## Whether the cone rows hold a positive semidefinite matrix.
check_psd <- function(svec, k) {
  M <- svec_to_dense(svec, k)
  all(is.finite(M)) &&
    min(eigen(M, symmetric = TRUE, only.values = TRUE)$values) > -1e-6
}

## Solve; returns the solution and the solver.
solve_psd <- function(P, A, q, b, cones, enable_grad = FALSE, tol = 1e-9) {
  P_sym <- 0.5 * (P + t(P))
  control <- moreau_control(
    device = "cpu", enable_grad = enable_grad, verbose = FALSE,
    ipm = moreau_ipm_control(tol_gap_abs = tol, tol_feas = tol)
  )
  solver <- moreau_solver(P_sym, q, A, b, cones, control)
  list(sol = moreau_solve(solver), solver = solver)
}

## The gradient with respect to q of the loss dx_bar' x, by central
## differences.
fd_dq <- function(P, A, q, b, cones, dx_bar) {
  dq_fd <- numeric(length(q))
  for (j in seq_along(q)) {
    qp <- q
    qp[j] <- qp[j] + EPS_FD
    qm <- q
    qm[j] <- qm[j] - EPS_FD
    xp <- solve_psd(P, A, qp, b, cones)$sol$x
    xm <- solve_psd(P, A, qm, b, cones)$sol$x
    dq_fd[j] <- sum(dx_bar * (xp - xm)) / (2 * EPS_FD)
  }
  dq_fd
}

## --- 1. Large semidefinite cones -------------------------------------------

## @moreau test_sdp_hardening.py::TestLargePSD::test_large_psd_forward
## minimize ||x||^2 / 2  s.t.  x + s = b, s semidefinite
for (mat_dim in c(10L, 16L, 20L)) {
  sd <- svec_dim(mat_dim)
  b <- hd$test_large_psd_forward[[paste0("b_", mat_dim)]]
  res <- solve_psd(diag(sd), diag(sd), numeric(sd), b, moreau_cones(psd = mat_dim))
  expect_identical(res$sol$status, "Solved", info = mat_dim)
  expect_true(check_psd(res$sol$s, mat_dim), info = mat_dim)
}

## @moreau test_sdp_hardening.py::TestLargePSD::test_large_psd_backward
## A strong P keeps the solution in the interior of the cone.
for (mat_dim in c(10L, 16L)) {
  sd <- svec_dim(mat_dim)
  d <- hd$test_large_psd_backward[[paste0("dim_", mat_dim)]]
  P <- diag(sd) * 2.0
  A <- diag(sd)
  cones <- moreau_cones(psd = mat_dim)
  dy_bar <- numeric(sd)
  ds_bar <- numeric(sd)
  res <- solve_psd(P, A, d$q, d$b, cones, enable_grad = TRUE)
  expect_identical(res$sol$status, "Solved", info = mat_dim)
  grads <- moreau_backward(res$solver, dx = d$dx_bar, dz = dy_bar, ds = ds_bar)
  dq_fd <- fd_dq(P, A, d$q, d$b, cones, d$dx_bar)
  expect_true(allclose(grads$dq, dq_fd, rtol = 1e-5, atol = TOL_FD), info = mat_dim)
}

## --- 2. Several semidefinite cones of different sizes ----------------------

## @moreau test_sdp_hardening.py::TestHeterogeneousPSD::test_three_different_psd_cones
dims <- c(2L, 5L, 3L)
svec_dims <- svec_dim(dims)
m <- sum(svec_dims)
n <- m
res <- solve_psd(diag(n), diag(m), numeric(n), hd$test_three_different_psd_cones$b,
                 moreau_cones(psd = dims))
expect_identical(res$sol$status, "Solved")
## Each cone's part of the slack is positive semidefinite.
offset <- 0L
for (k in seq_along(dims)) {
  expect_true(check_psd(res$sol$s[offset + seq_len(svec_dims[k])], dims[k]), info = k)
  offset <- offset + svec_dims[k]
}

## @moreau test_sdp_hardening.py::TestHeterogeneousPSD::test_four_psd_cones_with_equality
d <- hd$test_four_psd_cones_with_equality
dims <- c(1L, 4L, 2L, 7L)
svec_dims <- svec_dim(dims)
m_psd <- sum(svec_dims)
n_eq <- 2L
n <- m_psd
P <- diag(n) * 0.1
## The equalities fix the first entry of the first cone and of the second.
A_eq <- matrix(0, n_eq, n)
A_eq[1, 1] <- 1.0
A_eq[2, svec_dims[1] + 1L] <- 1.0
A <- rbind(A_eq, diag(m_psd))
res <- solve_psd(P, A, d$q, d$b, moreau_cones(zero = n_eq, psd = dims))
expect_identical(res$sol$status, "Solved")

## @moreau test_sdp_hardening.py::TestHeterogeneousPSD::test_heterogeneous_psd_backward
d <- hd$test_heterogeneous_psd_backward
dims <- c(2L, 3L)
m <- sum(svec_dim(dims))
n <- m
P <- diag(n) * 0.5
A <- diag(m)
cones <- moreau_cones(psd = dims)
dy_bar <- numeric(m)
ds_bar <- numeric(m)
res <- solve_psd(P, A, d$q, d$b, cones, enable_grad = TRUE)
expect_identical(res$sol$status, "Solved")
grads <- moreau_backward(res$solver, dx = d$dx_bar, dz = dy_bar, ds = ds_bar)
dq_fd <- fd_dq(P, A, d$q, d$b, cones, d$dx_bar)
expect_true(allclose(grads$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))

## --- 3. Semidefinite with second-order and exponential cones ---------------

## @moreau test_sdp_hardening.py::TestPSDMixedCones::test_psd_plus_soc
## As in the Python file, b holds the semidefinite part first and the
## second-order part second, and the slack is checked in that order.
psd_dim <- 2L
soc_dim <- 3L
sd <- svec_dim(psd_dim)
m <- sd + soc_dim
n <- m
res <- solve_psd(diag(n) * 0.1, diag(m), numeric(n), hd$test_psd_plus_soc$b,
                 moreau_cones(psd = psd_dim, soc = soc_dim))
expect_identical(res$sol$status, "Solved")
s <- res$sol$s
expect_true(check_psd(s[seq_len(sd)], psd_dim))
s_soc <- s[-seq_len(sd)]
expect_true(s_soc[1] >= sqrt(sum(s_soc[-1]^2)) - 1e-6)

## @moreau test_sdp_hardening.py::TestPSDMixedCones::test_psd_plus_exp
psd_dim <- 2L
sd <- svec_dim(psd_dim)
m <- sd + 3L
n <- m
res <- solve_psd(diag(n) * 0.1, diag(m), numeric(n), hd$test_psd_plus_exp$b,
                 moreau_cones(psd = psd_dim, exp = 1))
expect_identical(res$sol$status, "Solved")
expect_true(check_psd(res$sol$s[seq_len(sd)], psd_dim))

## @moreau test_sdp_hardening.py::TestPSDMixedCones::test_psd_soc_nonneg_zero
## Zero, nonnegative, second-order and semidefinite cones in one problem.
psd_dim <- 3L
sd <- svec_dim(psd_dim)
n_zero <- 1L
n_nonneg <- 2L
soc_dim <- 3L
m <- n_zero + n_nonneg + soc_dim + sd
n <- m
cones <- moreau_cones(zero = n_zero, nonneg = n_nonneg, soc = soc_dim, psd = psd_dim)
res <- solve_psd(diag(n) * 0.01, diag(m), numeric(n), hd$test_psd_soc_nonneg_zero$b, cones)
expect_identical(res$sol$status, "Solved")
expect_true(abs(res$sol$x[1] - 1.0) < KKT_TOL)
expect_true(check_psd(res$sol$s[-seq_len(n_zero + n_nonneg + soc_dim)], psd_dim))

## @moreau test_sdp_hardening.py::TestPSDMixedCones::test_psd_soc_backward
d <- hd$test_psd_soc_backward
psd_dim <- 2L
soc_dim <- 3L
m <- svec_dim(psd_dim) + soc_dim
n <- m
P <- diag(n) * 0.5
A <- diag(m)
cones <- moreau_cones(psd = psd_dim, soc = soc_dim)
dy_bar <- numeric(m)
ds_bar <- numeric(m)
res <- solve_psd(P, A, d$q, d$b, cones, enable_grad = TRUE)
expect_identical(res$sol$status, "Solved")
grads <- moreau_backward(res$solver, dx = d$dx_bar, dz = dy_bar, ds = ds_bar)
dq_fd <- fd_dq(P, A, d$q, d$b, cones, d$dx_bar)
expect_true(allclose(grads$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))

## --- 4. Infeasible problems with semidefinite cones -------------------------

## @moreau test_sdp_hardening.py::TestPSDInfeasibility::test_primal_infeasible_contradictory_equality
## Two equalities that contradict each other: x1 = 1 and x1 = 2.
psd_dim <- 2L
sd <- svec_dim(psd_dim)
n <- sd
m <- 2L + sd
A <- matrix(0, m, n)
A[1, 1] <- 1.0
A[2, 1] <- 1.0
A[3:m, ] <- diag(sd)
res <- solve_psd(diag(n), A, numeric(n),
                 hd$test_primal_infeasible_contradictory_equality$b,
                 moreau_cones(zero = 2, psd = psd_dim))
expect_true(res$sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible"))

## @moreau test_sdp_hardening.py::TestPSDInfeasibility::test_primal_infeasible_psd_diagonal
## The equality x1 = 0 leaves the slack matrix [[-1, 0], [0, 1]], which is
## not positive semidefinite.
n <- 3L
m <- 1L + 3L
A <- matrix(0, m, n)
A[1, 1] <- 1.0
A[2:m, ] <- diag(3)
b <- c(0, -1, 0, 1)
res <- solve_psd(diag(n), A, numeric(n), b, moreau_cones(zero = 1, psd = 2))
expect_true(res$sol$status %in% c("PrimalInfeasible", "AlmostPrimalInfeasible"))

## @moreau test_sdp_hardening.py::TestPSDInfeasibility::test_dual_infeasible_psd
## minimize -x1 with x1 free and one nonnegative row on x2: unbounded.
n <- 2L
m <- 1L
P <- matrix(0, n, n)
q <- c(-1, 0)
A <- matrix(0, m, n)
A[1, 2] <- 1.0
b <- numeric(m)
res <- solve_psd(P, A, q, b, moreau_cones(nonneg = 1), tol = 1e-8)
expect_true(res$sol$status %in% c("DualInfeasible", "AlmostDualInfeasible"))

## --- 5. Numerically hard problems ---------------------------------------------

## @moreau test_sdp_hardening.py::TestPSDNumericalEdgeCases::test_near_singular_psd_target
## b is a matrix of rank 1 plus 1e-8 I.
mat_dim <- 4L
sd <- svec_dim(mat_dim)
res <- solve_psd(diag(sd), diag(sd), numeric(sd), hd$test_near_singular_psd_target$b,
                 moreau_cones(psd = mat_dim))
expect_identical(res$sol$status, "Solved")
expect_true(check_psd(res$sol$s, mat_dim))

## @moreau test_sdp_hardening.py::TestPSDNumericalEdgeCases::test_high_condition_number
## b has condition number 1e6.
mat_dim <- 5L
sd <- svec_dim(mat_dim)
res <- solve_psd(diag(sd), diag(sd), numeric(sd), hd$test_high_condition_number$b,
                 moreau_cones(psd = mat_dim))
expect_true(solved_or_almost(res$sol$status))

## @moreau test_sdp_hardening.py::TestPSDNumericalEdgeCases::test_zero_objective_psd_feasibility
## P = 0 and q = 0: any feasible point is optimal.
mat_dim <- 4L
sd <- svec_dim(mat_dim)
res <- solve_psd(matrix(0, sd, sd), diag(sd), numeric(sd),
                 hd$test_zero_objective_psd_feasibility$b, moreau_cones(psd = mat_dim))
expect_identical(res$sol$status, "Solved")

## @moreau test_sdp_hardening.py::TestPSDNumericalEdgeCases::test_tight_psd_constraint
## minimize 1e-4 ||x||^2 / 2 + x1  s.t.  b - x semidefinite (2 by 2): the
## optimum is on the boundary of the cone.
n <- 3L
m <- 3L
res <- solve_psd(diag(n) * 1e-4, diag(m), c(1, 0, 0), c(0, 0, 1), moreau_cones(psd = 2))
expect_identical(res$sol$status, "Solved")
expect_true(res$sol$x[1] < 0.1)

## @moreau test_sdp_hardening.py::TestPSDNumericalEdgeCases::test_identity_psd_many_variables
mat_dim <- 12L
sd <- svec_dim(mat_dim)
res <- solve_psd(diag(sd) * 2.0, diag(sd), numeric(sd), dense_to_svec(diag(mat_dim)),
                 moreau_cones(psd = mat_dim))
expect_identical(res$sol$status, "Solved")

## --- 6. The test of TestPSDCudaCpuParity that runs on each device ------------

## @moreau test_sdp_hardening.py::TestPSDCudaCpuParity::test_parity_backward_psd3
d <- hd$test_parity_backward_psd3
mat_dim <- 3L
sd <- svec_dim(mat_dim)
P <- diag(sd) * 0.5
A <- diag(sd)
cones <- moreau_cones(psd = mat_dim)
dy_bar <- numeric(sd)
ds_bar <- numeric(sd)
res <- solve_psd(P, A, d$q, d$b, cones, enable_grad = TRUE)
expect_identical(res$sol$status, "Solved")
grads <- moreau_backward(res$solver, dx = d$dx_bar, dz = dy_bar, ds = ds_bar)
dq_fd <- fd_dq(P, A, d$q, d$b, cones, d$dx_bar)
expect_true(allclose(grads$dq, dq_fd, rtol = 1e-5, atol = TOL_FD))
