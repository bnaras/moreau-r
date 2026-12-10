## Port of Moreau's packages/moreau/tests/python/test_diff_e2e.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances. For
## each kind of cone, the solution is checked against the optimality
## conditions, and the gradients that moreau_backward() returns for q, b and
## P are compared with central finite differences.
##
## The Python file draws its problems and the gradients of the loss from
## NumPy's random number generator. dev/ref_upstream_diff_e2e.py draws them
## the same way and writes them to upstream_diff_e2e_data.R.
##
## Every test of the Python file is ported; each runs there on the CPU and on
## CUDA, and here on the CPU.

source("upstream_helpers.R", local = TRUE)
source("upstream_diff_e2e_data.R", local = TRUE)

EPS_FD <- 1e-5
TOL <- 1e-3
KKT_TOL <- 1e-6

ipm <- function(...) {
  moreau_ipm_control(tol_gap_abs = 1e-9, tol_feas = 1e-9, ...)
}

## Solve with a fresh solver. The dual z is called y in the Python file.
solve_fresh <- function(P, A, cones, q, b) {
  P_sym <- 0.5 * (P + t(P))
  moreau(P_sym, q, A, b, cones,
         control = moreau_control(device = "cpu", enable_grad = FALSE,
                                  verbose = FALSE, ipm = ipm()))
}

## The optimality conditions.
check_kkt <- function(d, cones, label) {
  sol <- solve_fresh(d$P, d$A, cones, d$q, d$b)
  stat <- d$P %*% sol$x + d$q + t(d$A) %*% sol$z
  expect_true(sqrt(sum(stat^2)) < KKT_TOL, info = paste(label, "stationarity"))
  pfeas <- d$A %*% sol$x + sol$s - d$b
  expect_true(sqrt(sum(pfeas^2)) < KKT_TOL, info = paste(label, "primal feasibility"))
  comp <- abs(sum(sol$s * sol$z))
  expect_true(comp < KKT_TOL, info = paste(label, "complementarity"))
}

## Central difference of the loss dx' x + dy' z + ds' s between two solves.
loss_difference <- function(bar, plus, minus) {
  (sum(bar$dx * (plus$x - minus$x)) + sum(bar$dy * (plus$z - minus$z)) +
     sum(bar$ds * (plus$s - minus$s))) / (2 * EPS_FD)
}

fd_backward_dq <- function(d, cones, bar) {
  vapply(seq_len(d$n), function(j) {
    qp <- d$q
    qp[j] <- qp[j] + EPS_FD
    qm <- d$q
    qm[j] <- qm[j] - EPS_FD
    loss_difference(bar, solve_fresh(d$P, d$A, cones, qp, d$b),
                    solve_fresh(d$P, d$A, cones, qm, d$b))
  }, numeric(1))
}

fd_backward_db <- function(d, cones, bar) {
  vapply(seq_len(d$m), function(j) {
    bp <- d$b
    bp[j] <- bp[j] + EPS_FD
    bm <- d$b
    bm[j] <- bm[j] - EPS_FD
    loss_difference(bar, solve_fresh(d$P, d$A, cones, d$q, bp),
                    solve_fresh(d$P, d$A, cones, d$q, bm))
  }, numeric(1))
}

## An entry of P off the diagonal is changed together with its mirror image,
## and the derivative is shared between the two.
fd_backward_dP <- function(d, cones, bar) {
  n <- d$n
  dP_fd <- matrix(0, n, n)
  for (i in seq_len(n)) {
    for (j in i:n) {
      E <- matrix(0, n, n)
      E[i, j] <- 1
      E[j, i] <- 1
      dirderiv <- loss_difference(
        bar,
        solve_fresh(d$P + EPS_FD * E, d$A, cones, d$q, d$b),
        solve_fresh(d$P - EPS_FD * E, d$A, cones, d$q, d$b)
      )
      if (i == j) {
        dP_fd[i, j] <- dirderiv
      } else {
        dP_fd[i, j] <- dirderiv / 2
        dP_fd[j, i] <- dirderiv / 2
      }
    }
  }
  dP_fd
}

## The gradients from moreau_backward(), dP and dA as matrices.
backward_moreau <- function(d, cones, bar, diff_method = "exact") {
  P_sym <- 0.5 * (d$P + t(d$P))
  solver <- moreau_solver(
    P_sym, d$q, d$A, d$b, cones,
    control = moreau_control(
      solver = "ipm", device = "cpu", enable_grad = TRUE, verbose = FALSE,
      ## With so small a mu the smoothed derivative is close to the exact one,
      ## so finite differences can check it.
      ipm = ipm(diff_method = diff_method, diff_smoothing_mu = 1e-8)
    )
  )
  moreau_solve(solver)
  grads <- moreau_backward(solver, dx = bar$dx, dz = bar$dy, ds = bar$ds)
  list(
    dP = moreau_as_matrix(solver, grads$dP_values, "P"),
    dq = grads$dq,
    dA = moreau_as_matrix(solver, grads$dA_values, "A"),
    db = grads$db
  )
}

check_backward_dq <- function(d, cones, label, diff_method = "exact") {
  bar <- d$bars$dq
  dq <- backward_moreau(d, cones, bar, diff_method)$dq
  dq_fd <- fd_backward_dq(d, cones, bar)
  expect_true(allclose(dq, dq_fd, rtol = 1e-5, atol = TOL), info = paste(label, "dq", diff_method))
}

check_backward_db <- function(d, cones, label, diff_method = "exact") {
  bar <- d$bars$db
  db <- backward_moreau(d, cones, bar, diff_method)$db
  db_fd <- fd_backward_db(d, cones, bar)
  expect_true(allclose(db, db_fd, rtol = 1e-5, atol = TOL), info = paste(label, "db", diff_method))
}

check_backward_dP <- function(d, cones, label, diff_method = "exact") {
  bar <- d$bars$dP
  dP <- backward_moreau(d, cones, bar, diff_method)$dP
  dP_fd <- fd_backward_dP(d, cones, bar)
  expect_true(allclose(dP, dP_fd, rtol = 1e-5, atol = TOL), info = paste(label, "dP", diff_method))
}

DIFF_METHODS_LP <- c("exact", "smoothed")

## --- TestZeroCone: equality constraints only (n = 4, m = 2) ------------------
d <- upstream_diff_e2e_data$TestZeroCone
cones <- moreau_cones(zero = d$m)
for (diff_method in DIFF_METHODS_LP) {
  ## @moreau test_diff_e2e.py::TestZeroCone::test_kkt
  check_kkt(d, cones, paste("Zero", diff_method))
  ## @moreau test_diff_e2e.py::TestZeroCone::test_backward_dq
  check_backward_dq(d, cones, "Zero", diff_method)
  ## @moreau test_diff_e2e.py::TestZeroCone::test_backward_db
  check_backward_db(d, cones, "Zero", diff_method)
  ## @moreau test_diff_e2e.py::TestZeroCone::test_backward_dP
  check_backward_dP(d, cones, "Zero", diff_method)
}

## --- TestNonnegCone: x >= 0 (n = m = 4) --------------------------------------
d <- upstream_diff_e2e_data$TestNonnegCone
cones <- moreau_cones(nonneg = d$n)
for (diff_method in DIFF_METHODS_LP) {
  ## @moreau test_diff_e2e.py::TestNonnegCone::test_kkt
  check_kkt(d, cones, paste("Nonneg", diff_method))
  ## @moreau test_diff_e2e.py::TestNonnegCone::test_backward_dq
  check_backward_dq(d, cones, "Nonneg", diff_method)
  ## @moreau test_diff_e2e.py::TestNonnegCone::test_backward_db
  check_backward_db(d, cones, "Nonneg", diff_method)
  ## @moreau test_diff_e2e.py::TestNonnegCone::test_backward_dP
  check_backward_dP(d, cones, "Nonneg", diff_method)
}

## --- TestSOCCone: one second-order cone of dimension 3 (n = 4) ---------------
d <- upstream_diff_e2e_data$TestSOCCone
cones <- moreau_cones(soc = 3)
## @moreau test_diff_e2e.py::TestSOCCone::test_kkt
check_kkt(d, cones, "SOC")
## @moreau test_diff_e2e.py::TestSOCCone::test_backward_dq
check_backward_dq(d, cones, "SOC")
## @moreau test_diff_e2e.py::TestSOCCone::test_backward_db
check_backward_db(d, cones, "SOC")
## @moreau test_diff_e2e.py::TestSOCCone::test_backward_dP
check_backward_dP(d, cones, "SOC")

## --- TestSOCConeVarDim: one second-order cone of dimension 5 (n = 6) ---------
d <- upstream_diff_e2e_data$TestSOCConeVarDim
cones <- moreau_cones(soc = 5)
## @moreau test_diff_e2e.py::TestSOCConeVarDim::test_kkt
check_kkt(d, cones, "SOC5")
## @moreau test_diff_e2e.py::TestSOCConeVarDim::test_backward_dq
check_backward_dq(d, cones, "SOC5")
## @moreau test_diff_e2e.py::TestSOCConeVarDim::test_backward_db
check_backward_db(d, cones, "SOC5")
## @moreau test_diff_e2e.py::TestSOCConeVarDim::test_backward_dP
check_backward_dP(d, cones, "SOC5")

## --- TestExpCone: one exponential cone (n = 4, m = 3) ------------------------
d <- upstream_diff_e2e_data$TestExpCone
cones <- moreau_cones(exp = 1)
## @moreau test_diff_e2e.py::TestExpCone::test_kkt
check_kkt(d, cones, "Exp")
## @moreau test_diff_e2e.py::TestExpCone::test_backward_dq
check_backward_dq(d, cones, "Exp")
## @moreau test_diff_e2e.py::TestExpCone::test_backward_db
check_backward_db(d, cones, "Exp")
## @moreau test_diff_e2e.py::TestExpCone::test_backward_dP
check_backward_dP(d, cones, "Exp")

## --- TestPowerCone: one power cone with exponent 0.3 (n = 4, m = 3) ----------
d <- upstream_diff_e2e_data$TestPowerCone
cones <- moreau_cones(power = 0.3)
## @moreau test_diff_e2e.py::TestPowerCone::test_kkt
check_kkt(d, cones, "Power")
## @moreau test_diff_e2e.py::TestPowerCone::test_backward_dq
check_backward_dq(d, cones, "Power")
## @moreau test_diff_e2e.py::TestPowerCone::test_backward_db
check_backward_db(d, cones, "Power")
## @moreau test_diff_e2e.py::TestPowerCone::test_backward_dP
check_backward_dP(d, cones, "Power")

## --- TestAllCones: zero, nonnegative, second-order, exponential and power ----
## cones at once: m = 2 + 3 + 5 + 3 + 3 = 16 rows (n = 5)
d <- upstream_diff_e2e_data$TestAllCones
cones <- moreau_cones(zero = 2, nonneg = 3, soc = 5, exp = 1, power = 0.4)
## @moreau test_diff_e2e.py::TestAllCones::test_kkt
check_kkt(d, cones, "All")
## @moreau test_diff_e2e.py::TestAllCones::test_backward_dq
check_backward_dq(d, cones, "All")
## @moreau test_diff_e2e.py::TestAllCones::test_backward_db
check_backward_db(d, cones, "All")
## @moreau test_diff_e2e.py::TestAllCones::test_backward_dP
check_backward_dP(d, cones, "All")

## --- TestPowerConeMRE --------------------------------------------------------
## minimize x' P x / 2 + q' x  subject to  x2 = 2, x3 = 1 (zero cone) and
## (x2, x3, x1) in the power cone with exponent 0.3
d <- upstream_diff_e2e_data$TestPowerConeMRE
cones <- moreau_cones(zero = 2, power = 0.3)
## @moreau test_diff_e2e.py::TestPowerConeMRE::test_kkt
check_kkt(d, cones, "PowerMRE")
## @moreau test_diff_e2e.py::TestPowerConeMRE::test_backward_dq
check_backward_dq(d, cones, "PowerMRE")
## @moreau test_diff_e2e.py::TestPowerConeMRE::test_backward_db
check_backward_db(d, cones, "PowerMRE")
## @moreau test_diff_e2e.py::TestPowerConeMRE::test_backward_dP
check_backward_dP(d, cones, "PowerMRE")
