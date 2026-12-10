## Port of Moreau's packages/moreau/tests/python/test_direct_cone_misc.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Direct cones together with other features: warm starts, the active-set
## method (which must refuse them), semidefinite slack cones with and
## without chordal decomposition, and the order of mixed slack cones.
## Differences of the interface, not of the tests: indices start at 1 here;
## a solution is its own warm start (Python's Solution.to_warm_start()); the
## Python compiled solver is made from sparsity patterns and here from
## matrices, whose entries give the pattern.
##
## Not ported:
## - need CUDA: test_cuda_torch_asymmetric_direct_x_kinds,
##   test_cuda_torch_warm_start_with_direct_x,
##   test_cuda_torch_dz_x_zerocopy_matches_numpy,
##   test_woodbury_with_nonneg_direct_x_matches_cudss.
## - test the PyTorch interface:
##   test_cpu_torch_auto_solver_skips_active_set_when_dir_cones, and the
##   torch instance of test_sparse_psd_direct_dual_chordal_backward.

source("upstream_helpers.R", local = TRUE)

## From Moreau's cone_test_utils.py: smat() and assert_member(). is_member()
## returns TRUE or FALSE where assert_member() asserts. `spec` is an object
## from moreau_dir_cone(), which says which cone and with which parameters.
smat <- function(vector, k) {
  U <- matrix(0, k, k)
  U[upper.tri(U, diag = TRUE)] <- vector
  off <- upper.tri(U)
  U[off] <- U[off] / sqrt(2)
  M <- U + t(U)
  diag(M) <- diag(U)
  M
}

## The general eigenvalue routine: the symmetric one crashes with some
## linear algebra libraries on macOS.
min_eigenvalue <- function(M) {
  min(Re(eigen(M, symmetric = FALSE, only.values = TRUE)$values))
}

is_member <- function(spec, vector, dual = FALSE, tol = 2e-5) {
  v <- vector / max(1, sqrt(sum(vector^2)))
  if (!all(is.finite(v))) {
    return(FALSE)
  }
  if (spec$kind == "nonneg") {
    return(min(v) >= -tol)
  }
  if (spec$kind == "soc") {
    return(v[1] >= sqrt(sum(v[-1]^2)) - tol)
  }
  if (spec$kind == "psd") {
    return(min_eigenvalue(smat(v, spec$psd_k)) >= -tol)
  }
  if (spec$kind == "exp") {
    if (dual) {
      v <- c(-v[2], -v[1], exp(1) * v[3])
    }
    if (!(v[2] >= -tol && v[3] >= -tol)) {
      return(FALSE)
    }
    if (v[2] > tol) {
      return(v[1] <= v[2] * log(max(v[3], tol) / v[2]) + tol)
    }
    return(v[1] <= tol)
  }
  alpha <- if (spec$kind == "power") c(spec$alpha, 1 - spec$alpha) else spec$alpha
  head <- v[seq_along(alpha)]
  if (min(head) < -tol) {
    return(FALSE)
  }
  if (dual) {
    head <- head / alpha
  }
  radius <- prod(pmax(head, 0)^alpha)
  sqrt(sum(v[-seq_along(alpha)]^2)) <= radius + tol
}

## @moreau test_direct_cone_misc.py::test_nonneg_dual_scaling_and_external_warm_start
## x* = (0, 1, 0), the dual of the equality is 4, the direct duals are (3, 6).
## The direct cone takes its entries out of order, with a free entry between
## them.
for (equilibrate in c(FALSE, TRUE)) {
  P <- diag(c(4, 2, 0.25))
  q <- c(2, -6, 3)
  A <- rbind(c(1, 1, 0))
  b <- 1
  cones <- moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", c(3, 1)))
  settings <- function(...) {
    moreau_control(
      device = "cpu", solver = "ipm", verbose = FALSE,
      ipm = moreau_ipm_control(equilibrate_enable = equilibrate), ...
    )
  }
  sol <- moreau_solve(moreau_solver(P, q, A, b, cones = cones, control = settings()))
  expect_identical(sol$status, "Solved", info = equilibrate)
  stationarity <- drop(P %*% sol$x) + q + drop(crossprod(A, sol$z))
  expect_true(allclose(sol$z_x, stationarity[c(3, 1)], atol = 1e-6), info = equilibrate)
  expect_true(allclose(sol$z_x, c(3, 6), atol = 1e-6), info = equilibrate)

  ## A warm start that does not come from a solve shows a wrong scaling of
  ## the input, which a solution used as its own warm start could hide.
  warm_solver <- moreau_solver(P, q, A, b, cones = cones, control = settings(max_iter = 1))
  warm <- moreau_solve(
    warm_solver,
    warm_start = list(x = c(0, 1, 0), z = 4, s = 0, z_x = c(3, 6))
  )
  expect_identical(warm$status, "Solved", info = equilibrate)
  expect_identical(warm$iterations, 0L, info = equilibrate)
}

## @moreau test_direct_cone_misc.py::test_direct_x_warm_start_reduces_iters
## A problem with a direct cone, started from its own solution, takes fewer
## iterations than from a cold start: the direct duals of the warm start are
## used.
n <- 3L
P <- diag(n) * 0.1
q <- c(-0.5, -0.5, 5)
A <- matrix(0, 0, n)
b <- numeric(0)
cones <- moreau_cones(
  dir_cones = moreau_dir_cone("gen_power", 1:3, alpha = c(0.3, 0.7), dim2 = 1)
)
control <- moreau_control(
  device = "cpu", solver = "ipm", verbose = FALSE, max_iter = 300,
  ipm = moreau_ipm_control(equilibrate_enable = FALSE)
)
sol_cold <- moreau_solve(moreau_solver(P, q, A, b, cones = cones, control = control))
iter_cold <- sol_cold$iterations
expect_identical(sol_cold$status, "Solved")

expect_true(!is.null(sol_cold$z_x) && length(sol_cold$z_x) == 3L)

sol_warm <- moreau_solve(moreau_solver(P, q, A, b, cones = cones, control = control),
                         warm_start = sol_cold)
iter_warm <- sol_warm$iterations
expect_identical(sol_warm$status, "Solved")

## The warm start is the solution. A margin of 2 allows for noise.
expect_true(iter_warm < iter_cold - 2)

## @moreau test_direct_cone_misc.py::test_direct_x_warm_start_without_z_x_uses_default_init
## A warm start with x, z and s but without z_x: the direct cones start from
## their default, not from the duals of an earlier solve.
n <- 3L
P <- diag(n) * 0.1
A <- matrix(0, 0, n)
b <- numeric(0)
cones <- moreau_cones(
  dir_cones = moreau_dir_cone("gen_power", 1:3, alpha = c(0.3, 0.7), dim2 = 1)
)
control <- moreau_control(
  device = "cpu", solver = "ipm", verbose = FALSE, max_iter = 300,
  ipm = moreau_ipm_control(equilibrate_enable = FALSE)
)
## A cold solve of problem A. Its z_x would be wrong for problem B.
q_a <- c(-0.5, -0.5, 5)
sol_a <- moreau_solve(moreau_solver(P, q_a, A, b, cones = cones, control = control))
expect_false(is.null(sol_a))

## Problem B, started from x, z and s only.
q_b <- c(1, 1, 2)
ws_no_zx <- list(x = sol_a$x, z = sol_a$z, s = sol_a$s)
warm_b <- moreau_solve(moreau_solver(P, q_b, A, b, cones = cones, control = control),
                       warm_start = ws_no_zx)
expect_true(solved_or_almost(warm_b$status))

## @moreau test_direct_cone_misc.py::test_active_set_solver_rejects_dir_cones
## The active-set method knows zero and nonnegative slack cones only. It
## must refuse direct cones, not drop them.
n <- 3L
cones <- moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:3))
expect_error(
  moreau_compiled_solver(
    P = diag(n), A = matrix(0, 0, n), cones = cones, batch_size = 2L,
    control = moreau_control(device = "cpu", solver = "active_set")
  ),
  "does not support direct cones"
)

## @moreau test_direct_cone_misc.py::test_active_set_solver_rejects_exotic_slack_cones
## Nor does it take second-order, exponential, power, semidefinite or
## generalized power slack cones.
n <- 3L
cones <- moreau_cones(zero = 1, exp = 1)
A <- matrix(0, 4, n)
A[cbind(1:4, c(1, 1, 2, 3))] <- 1
expect_error(
  moreau_compiled_solver(
    P = diag(n), A = A, cones = cones, batch_size = 1L,
    control = moreau_control(device = "cpu", solver = "active_set")
  ),
  "supports zero and nonnegative cones only"
)

## ---------- Semidefinite slack cone with a direct cone ----------

## @moreau test_direct_cone_misc.py::test_mixed_psd_exp_power_slack_order_with_direct_x
## Mixed slack rows are read in the order semidefinite, exponential, power.
## Each slice of three entries of b is strictly inside its own cone and
## outside the cone that another order would put there.
psd <- c(1, 0, 1)
exp_part <- c(0, 1, 2)
power <- c(1, 1, 0.25)
b <- c(psd, exp_part, power)

P <- diag(1)
q <- -1
A <- matrix(0, length(b), 1)
cones <- moreau_cones(psd = 2, exp = 1, power = 0.4,
                      dir_cones = moreau_dir_cone("nonneg", 1))
control <- moreau_control(
  device = "cpu", solver = "ipm", verbose = FALSE,
  ipm = moreau_ipm_control(equilibrate_enable = FALSE)
)
solution <- moreau_solve(moreau_solver(P, q, A, b, cones, control))
expect_true(solved_or_almost(solution$status))
expect_true(allclose(solution$x, 1, atol = 1e-6))
expect_true(allclose(solution$s, b, atol = 1e-7))

## minimize ||x||^2 / 2 + q' x  s.t.  x[1:3] is the upper triangle of a 2 by
## 2 positive semidefinite matrix, x[4] >= 0; q[4] = -1 drives x[4] to 1.
build_psd_dx_problem <- function() {
  n <- 4L
  list(
    P = diag(n),
    q = c(0, 0, 0, -1),
    A = cbind(diag(3), 0),
    b = numeric(3),
    cones = moreau_cones(psd = 2, dir_cones = moreau_dir_cone("nonneg", 4))
  )
}

## @moreau test_direct_cone_misc.py::test_psd_slack_plus_direct_x_solver_chordal_default
## Chordal decomposition on, the default.
d <- build_psd_dx_problem()
sol <- moreau_solve(moreau_solver(d$P, d$q, d$A, d$b, d$cones))
expect_true(abs(sol$x[4] - 1) < 1e-6)
## The semidefinite entries are about 0.
expect_true(max(abs(sol$x[1:3])) < 1e-4)

## @moreau test_direct_cone_misc.py::test_psd_slack_plus_direct_x_compiled_solver
d <- build_psd_dx_problem()
s <- moreau_compiled_solver(d$P, d$A, d$cones, batch_size = 1L)
moreau_setup(s, P_values = rep(1, 4), A_values = rep(1, 3))
sol <- moreau_solve(s, q = cbind(d$q), b = cbind(d$b))
expect_true(abs(sol$x[4, 1] - 1) < 1e-6)

## @moreau test_direct_cone_misc.py::test_psd_slack_plus_direct_x_chordal_disabled
d <- build_psd_dx_problem()
control <- moreau_control(ipm = moreau_ipm_control(chordal_decomposition_enable = FALSE))
sol <- moreau_solve(moreau_solver(d$P, d$q, d$A, d$b, d$cones, control))
expect_true(abs(sol$x[4] - 1) < 1e-6)

## @moreau test_direct_cone_misc.py::test_sparse_psd_direct_dual_chordal_backward
## Two separate 2 by 2 blocks inside a semidefinite slack cone of size 4, and
## an active direct bound. With and without chordal decomposition.
P <- diag(c(1, 3, 2, 5, 2, 0.4, 4))
q <- c(0, -1, 0, 0, -1, 0, 2)
rows <- c(0, 1, 2, 5, 8, 9)
A <- matrix(0, 10, 7)
A[cbind(rows + 1, 1:6)] <- -1
b <- numeric(10)
cones <- moreau_cones(psd = 4, dir_cones = moreau_dir_cone("nonneg", 7))
psd4 <- moreau_dir_cone("psd", 1:10)
results <- list()
for (chordal in c(FALSE, TRUE)) {
  control <- moreau_control(
    device = "cpu", solver = "ipm", enable_grad = TRUE, verbose = FALSE,
    ipm = moreau_ipm_control(
      chordal_decomposition_enable = chordal,
      chordal_decomposition_merge_method = "none",
      tol_feas = 1e-10, tol_gap_abs = 1e-10, tol_gap_rel = 1e-10
    )
  )
  solver <- moreau_solver(P, q, A, b, cones, control)
  sol <- moreau_solve(solver)
  grad <- moreau_backward(solver, numeric(7), dz_x = 1)$dq
  expect_true(allclose(sol$z_x, 2, atol = 1e-6), info = chordal)
  stationarity <- drop(P %*% sol$x) + q + drop(crossprod(A, sol$z))
  stationarity[7] <- stationarity[7] - sol$z_x[1]
  expect_true(allclose(stationarity, 0, atol = 1e-6), info = chordal)
  expect_true(allclose(drop(A %*% sol$x) + sol$s, b, atol = 1e-6), info = chordal)
  expect_true(is_member(psd4, sol$s), info = chordal)
  expect_true(is_member(psd4, sol$z, dual = TRUE), info = chordal)
  expect_true(abs(sum(sol$s * sol$z)) < 1e-6, info = chordal)
  expect_true(allclose(grad, c(0, 0, 0, 0, 0, 0, 1), atol = 1e-5), info = chordal)
  results[[length(results) + 1L]] <- sol[c("x", "s", "z", "z_x")]
}
for (name in c("x", "s", "z", "z_x")) {
  expect_true(allclose(results[[1]][[name]], results[[2]][[name]], atol = 1e-5), info = name)
}
