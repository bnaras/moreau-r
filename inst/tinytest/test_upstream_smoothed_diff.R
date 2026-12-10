## Port of Moreau's packages/moreau/tests/python/test_smoothed_diff.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The smoothed derivative (diff_method = "smoothed") exists for zero,
## nonnegative and second-order cones. Where the set of active constraints
## changes, the exact derivative jumps and the smoothed one does not.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.
##
## Some tests of the Python file draw data from NumPy's random number
## generators. dev/ref_upstream_smoothed_diff.py draws them the same way and
## writes them to upstream_smoothed_diff_data.R. The grids of
## numpy.linspace() are those of seq(): the two agree to the last bit.
##
## Not ported:
## - test_smoothed_cpu_cuda_parity_nonneg, test_smoothed_cpu_cuda_parity_sweep,
##   test_smoothed_cpu_cuda_parity_mixed_cones,
##   test_smoothed_stress_cpu_cuda_parity_large and
##   test_smoothed_stress_cpu_cuda_parity_large_batch, which need CUDA.
## - test_smoothed_stress_step_factor_invariance and
##   test_smoothed_stress_fd_of_smoothed_map, which read the iterates of the
##   smoothing (debug_smoothing_x). Only a debug build of the solver returns
##   them; with a release build the Python tests skip themselves, and this
##   package does not return them either.

source("upstream_helpers.R", local = TRUE)
source("upstream_smoothed_diff_data.R", local = TRUE)
rand <- upstream_smoothed_diff_data

## Sweep parameters: the number of q values (odd, so that the kink is hit
## exactly), and the values of mu in ascending order.
N <- 201L
MU_VALUES <- c(1e-3, 1e-2, 1e-1)
## Up to 10 percent of non-monotonicity is allowed when the largest jumps are
## compared.
MONO_TOL <- 1.1

## A matrix from its compressed sparse row form, with indices that count from
## 0 as in the Python file.
from_csr <- function(row_offsets, col_indices, values, nrow, ncol) {
  M <- matrix(0, nrow, ncol)
  M[cbind(rep(seq_len(nrow), diff(row_offsets)), col_indices + 1L)] <- values
  M
}

## A problem structure as the Python tests state it.
problem <- function(n, m, P_ro, P_ci, P_vals, A_ro, A_ci, A_vals, cones) {
  list(n = n, m = m,
       P = from_csr(P_ro, P_ci, P_vals, n, n), P_vals = P_vals,
       A = from_csr(A_ro, A_ci, A_vals, m, n), A_vals = A_vals,
       cones = cones)
}

## dq of the smoothed derivative for a batch of problems, for the loss x[1]:
## an n by batch matrix.
compute_dq <- function(p, qs, bs, mu) {
  batch <- ncol(qs)
  solver <- moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = batch,
    control = moreau_control(
      solver = "ipm", device = "cpu", enable_grad = TRUE,
      ipm = moreau_ipm_control(diff_method = "smoothed", diff_smoothing_mu = mu,
                               tol_gap_abs = 1e-9, tol_feas = 1e-9,
                               direct_solve_method = "qdldl")
    )
  )
  moreau_setup(solver, P_values = p$P_vals, A_values = p$A_vals)
  moreau_solve(solver, q = qs, b = bs)
  dx <- matrix(0, p$n, batch)
  dx[1, ] <- 1
  dz <- matrix(0, p$m, batch)
  ds <- matrix(0, p$m, batch)
  moreau_backward(solver, dx = dx, dz = dz, ds = ds)$dq
}

## The smoothed gradients do not jump, and jump less for a larger mu.
assert_smoothness <- function(grads_by_mu, component = 1L) {
  max_jumps <- numeric(length(MU_VALUES))
  for (k in seq_along(MU_VALUES)) {
    g <- grads_by_mu[[k]][component, ]
    ## The sweep must cross a point where the exact derivative jumps.
    expect_true(diff(range(g)) > 0.1, info = MU_VALUES[k])
    max_jumps[k] <- max(abs(diff(g)))
  }
  for (k in seq_len(length(MU_VALUES) - 1L)) {
    expect_true(max_jumps[k + 1L] <= max_jumps[k] * MONO_TOL, info = MU_VALUES[k])
  }
}

## Solve one problem and return all its gradients as vectors.
compute_grads <- function(p, q, b, dx, dz, ds, diff_method = "exact", mu = NULL) {
  ipm_args <- list(diff_method = diff_method, tol_gap_abs = 1e-9, tol_feas = 1e-9,
                   direct_solve_method = "qdldl")
  if (!is.null(mu)) {
    ipm_args$diff_smoothing_mu <- mu
  }
  solver <- moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = 1L,
    control = moreau_control(solver = "ipm", device = "cpu", enable_grad = TRUE,
                             ipm = do.call(moreau_ipm_control, ipm_args))
  )
  moreau_setup(solver, P_values = p$P_vals, A_values = p$A_vals)
  moreau_solve(solver, q = cbind(q), b = cbind(b))
  grads <- moreau_backward(solver, dx = cbind(dx), dz = cbind(dz), ds = cbind(ds))
  lapply(grads, as.vector)
}

## Central differences of the loss dx' x, from a batch of two problems.
fd_solver <- function(p, mu, ...) {
  solver <- moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = 2L,
    control = moreau_control(
      ..., device = "cpu", enable_grad = FALSE,
      ipm = moreau_ipm_control(diff_method = "smoothed", diff_smoothing_mu = mu,
                               tol_gap_abs = 1e-9, tol_feas = 1e-9)
    )
  )
  moreau_setup(solver, P_values = p$P_vals, A_values = p$A_vals)
  solver
}

## min x^2 / 2 + q x  subject to  x >= 0
NONNEG_1 <- problem(
  n = 1L, m = 1L,
  P_ro = c(0, 1), P_ci = 0, P_vals = 1,
  A_ro = c(0, 1), A_ci = 0, A_vals = -1,
  cones = moreau_cones(nonneg = 1)
)

## ---------- Nonnegative cone ----------

## @moreau test_smoothed_diff.py::test_smoothed_diff_nonneg
## x* = max(0, -q), so dx*/dq is a step at q = 0.
q_vals <- seq(-1, 1, length.out = N)
qs <- rbind(q_vals)
bs <- matrix(0, 1, N)
grads_by_mu <- lapply(MU_VALUES, function(mu) compute_dq(NONNEG_1, qs, bs, mu))
assert_smoothness(grads_by_mu, component = 1L)

## ---------- The walk along the central path ----------

## @moreau test_smoothed_diff.py::test_smoothed_walkup_actually_changes_gradient
## At a moderate mu (0.1) the smoothed gradient must differ from the exact
## one. If the walk failed silently, the two would be equal.
n <- 2L
m <- 2L
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 1, 2), A_ci = c(0, 1), A_vals = c(-1, -1),
  cones = moreau_cones(nonneg = m)
)
q <- c(-0.01, 1)  # x1 near the boundary of the nonnegative cone
b <- numeric(m)
dx <- c(1, 0)
dz <- numeric(m)
ds <- numeric(m)
exact <- compute_grads(p, q, b, dx, dz, ds)
smoothed <- compute_grads(p, q, b, dx, dz, ds, diff_method = "smoothed", mu = 0.1)
expect_true(max(abs(exact$dq - smoothed$dq)) > 0.01)

## @moreau test_smoothed_diff.py::test_smoothed_all_grads_vary_with_mu
## dq, db, dP_values and dA_values all change with mu.
n <- 3L
m <- 3L
p <- problem(
  n = n, m = m,
  P_ro = c(0, 3, 6, 9), P_ci = c(0, 1, 2, 0, 1, 2, 0, 1, 2),
  P_vals = c(2, 0.5, 0.5, 0.5, 2, 0.5, 0.5, 0.5, 2),
  A_ro = c(0, 1, 2, 3), A_ci = c(0, 1, 2), A_vals = c(-1, -1, -1),
  cones = moreau_cones(nonneg = m)
)
q <- c(-0.05, 1, -0.5)
b <- numeric(m)
bar <- rand$test_smoothed_all_grads_vary_with_mu
g_small <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds, diff_method = "smoothed", mu = 1e-4)
g_large <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds, diff_method = "smoothed", mu = 1e-1)
for (key in c("dq", "db", "dP_values", "dA_values")) {
  expect_true(max(abs(g_small[[key]] - g_large[[key]])) > 1e-3, info = key)
}

## @moreau test_smoothed_diff.py::test_smoothed_mixed_zero_nonneg
## One equality row and two inequality rows:
## x1 + x2 = 1, x1 >= 0, x2 >= 0, with A = [[1, 1, 0], [-1, 0, 0], [0, -1, 0]].
n <- 3L
m <- 3L
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2, 3), P_ci = c(0, 1, 2), P_vals = c(1, 1, 1),
  A_ro = c(0, 2, 3, 4), A_ci = c(0, 1, 0, 1), A_vals = c(1, 1, -1, -1),
  cones = moreau_cones(zero = 1, nonneg = 2)
)
q <- c(-0.01, 0.5, 0)  # x1 near the boundary
b <- c(1, 0, 0)
bar <- rand$test_smoothed_mixed_zero_nonneg
exact <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds)
g_small <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds, diff_method = "smoothed", mu = 1e-6)
g_large <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds, diff_method = "smoothed", mu = 1e-1)
## With a tiny mu the smoothed gradient is close to the exact one.
for (key in c("dq", "db")) {
  expect_true(max(abs(exact[[key]] - g_small[[key]])) < 1e-3, info = key)
}
## With a large mu it differs from the exact one.
expect_true(max(abs(exact$dq - g_large$dq)) > 1e-3)

## @moreau test_smoothed_diff.py::test_smoothed_convergence_rate
## The smoothed gradient tends to the exact one at the rate O(mu): a mu ten
## times smaller gives an error about ten times smaller (between 2.5 and 40
## times is accepted).
n <- 4L
m <- 4L
p <- problem(
  n = n, m = m,
  P_ro = 0:n, P_ci = 0:(n - 1L), P_vals = rep(1, n),
  A_ro = 0:m, A_ci = 0:(m - 1L), A_vals = rep(-1, m),
  cones = moreau_cones(nonneg = m)
)
q <- c(0.5, -1, 0.3, -0.2)
b <- numeric(m)
bar <- rand$test_smoothed_convergence_rate
exact <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds)
mus <- c(1e-2, 1e-3, 1e-4)
errors <- vapply(mus, function(mu) {
  g <- compute_grads(p, q, b, bar$dx, bar$dz, bar$ds, diff_method = "smoothed", mu = mu)
  max(abs(exact$dq - g$dq))
}, numeric(1))
for (i in seq_len(length(errors) - 1L)) {
  ratio <- errors[i] / max(errors[i + 1L], 1e-15)
  expect_true(2.5 < ratio && ratio < 40, info = mus[i])
}

## ---------- Smoothness across the kink ----------

## @moreau test_smoothed_diff.py::test_smoothed_gradient_is_smooth_across_kink
## The exact dx*/dq jumps by 1 at q = 0. With mu = 1e-3 the smoothed one is a
## sigmoid whose largest step between neighbors is much smaller than 1: its
## largest slope is about 1 / (4 sqrt(mu)), or 8, and the spacing is 0.01, so
## the largest step is about 0.08. A walk that does not work gives about 0.49.
n_pts <- 101L
mu <- 1e-3
q_vals <- seq(-0.5, 0.5, length.out = n_pts)
qs <- rbind(q_vals)
bs <- matrix(0, 1, n_pts)
dq_grads <- compute_dq(NONNEG_1, qs, bs, mu)
g <- dq_grads[1, ]
max_jump <- max(abs(diff(g)))
expect_true(max_jump < 0.15)
expect_true(diff(range(g)) > 0.5)

## ---------- Second-order cone ----------

## min ||x||^2 / 2 + q' x  subject to  ||x|| <= 1, the unit ball as a
## second-order cone of dimension 3:
## A = [[0, 0], [-1, 0], [0, -1]], b = (1, 0, 0), s = (1, x1, x2)
SOC_UNIT_BALL <- problem(
  n = 2L, m = 3L,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 0, 1, 2), A_ci = c(0, 1), A_vals = c(-1, -1),
  cones = moreau_cones(soc = 3)
)

## @moreau test_smoothed_diff.py::test_smoothed_diff_soc
## x1* is -q1 clamped to [-1, 1], so dx1*/dq1 has kinks at q1 = -1 and 1.
q_vals <- seq(-2, 2, length.out = N)
qs <- rbind(q_vals, 0)
bs <- matrix(c(1, 0, 0), 3, N)
grads_by_mu <- lapply(MU_VALUES, function(mu) compute_dq(SOC_UNIT_BALL, qs, bs, mu))
assert_smoothness(grads_by_mu, component = 1L)

## @moreau test_smoothed_diff.py::test_smoothed_soc_gradient_is_smooth_across_kink
## The sweep crosses the kink at q1 = 1.
n_pts <- 101L
mu <- 1e-3
q_vals <- seq(0.5, 1.5, length.out = n_pts)
qs <- rbind(q_vals, 0)
bs <- matrix(c(1, 0, 0), 3, n_pts)
dq_grads <- compute_dq(SOC_UNIT_BALL, qs, bs, mu)
g <- dq_grads[1, ]
max_jump <- max(abs(diff(g)))
expect_true(max_jump < 0.15)
expect_true(diff(range(g)) > 0.3)

## @moreau test_smoothed_diff.py::test_smoothed_soc_walkup_changes_gradient
n <- 2L
m <- 3L
q <- c(-0.99, 0)  # x1 near the boundary of the unit ball
b <- c(1, 0, 0)
dx <- c(1, 0)
dz <- numeric(m)
ds <- numeric(m)
exact <- compute_grads(SOC_UNIT_BALL, q, b, dx, dz, ds)
smoothed <- compute_grads(SOC_UNIT_BALL, q, b, dx, dz, ds, diff_method = "smoothed", mu = 0.1)
expect_true(max(abs(exact$dq - smoothed$dq)) > 0.01)

## @moreau test_smoothed_diff.py::test_smoothed_soc_fd_consistency_dq
n <- SOC_UNIT_BALL$n
m <- SOC_UNIT_BALL$m
eps <- 1e-6
mu <- 1e-4
q_base <- c(-0.5, 0.3)
b <- c(1, 0, 0)
dx <- rand$test_smoothed_soc_fd_consistency_dq$dx
g <- compute_grads(SOC_UNIT_BALL, q_base, b, dx, numeric(m), numeric(m),
                   diff_method = "smoothed", mu = mu)
dq_analytic <- g$dq
dq_fd <- numeric(n)
for (j in seq_len(n)) {
  q_p <- q_base
  q_p[j] <- q_p[j] + eps
  q_m <- q_base
  q_m[j] <- q_m[j] - eps
  solver <- fd_solver(SOC_UNIT_BALL, mu)
  sol <- moreau_solve(solver, q = cbind(q_p, q_m), b = cbind(b, b))
  dq_fd[j] <- sum(dx * (sol$x[, 1] - sol$x[, 2])) / (2 * eps)
}
expect_true(allclose(dq_analytic, dq_fd, rtol = 1e-5, atol = 5e-3))

## ---------- Cones that the smoothed derivative accepts or rejects ----------

## @moreau test_smoothed_diff.py::test_smoothed_accepted_for_soc
I3 <- problem(
  n = 3L, m = 3L,
  P_ro = c(0, 1, 2, 3), P_ci = c(0, 1, 2), P_vals = c(1, 1, 1),
  A_ro = c(0, 1, 2, 3), A_ci = c(0, 1, 2), A_vals = c(1, 1, 1),
  cones = moreau_cones(soc = 3)
)
solver <- moreau_compiled_solver(
  I3$P, I3$A, I3$cones, batch_size = 1L,
  control = moreau_control(
    device = "cpu", enable_grad = TRUE,
    ipm = moreau_ipm_control(diff_method = "smoothed", diff_smoothing_mu = 0.01)
  )
)
moreau_setup(solver, P_values = c(1, 1, 1), A_values = c(1, 1, 1))
sol <- moreau_solve(solver, q = cbind(c(0, 0, -1)), b = cbind(c(1, 0, 0)))
dx <- matrix(0, 3, 1)
dx[3, 1] <- 1
dz <- matrix(0, 3, 1)
ds <- matrix(0, 3, 1)
grads <- moreau_backward(solver, dx = dx, dz = dz, ds = ds)
## It must not fail, and must give finite gradients.
expect_true(all(is.finite(grads$dq)))

## @moreau test_smoothed_diff.py::test_smoothed_rejected_for_exp
## P has no entries; A has the pattern of the identity.
expect_error(
  moreau_compiled_solver(
    matrix(0, 3, 3), diag(3), moreau_cones(exp = 1), batch_size = 1L,
    control = moreau_control(
      solver = "ipm", device = "cpu", enable_grad = TRUE,
      ipm = moreau_ipm_control(diff_method = "smoothed")
    )
  ),
  "smoothed.*supports.*only"
)

## @moreau test_smoothed_diff.py::test_smoothed_accepted_for_lp
## Zero and nonnegative cones must be accepted: nothing here may fail.
p <- problem(
  n = 2L, m = 3L,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 1, 2, 3), A_ci = c(0, 0, 1), A_vals = c(1, -1, -1),
  cones = moreau_cones(zero = 1, nonneg = 2)
)
expect_null(tryCatch({
  solver <- moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = 1L,
    control = moreau_control(
      solver = "ipm", device = "cpu", enable_grad = TRUE,
      ipm = moreau_ipm_control(diff_method = "smoothed")
    )
  )
  moreau_setup(solver, P_values = c(1, 1), A_values = c(1, -1, -1))
  moreau_solve(solver, q = cbind(c(0.5, 0.5)), b = cbind(c(1, 0, 0)))
  NULL
}, error = conditionMessage))

## ---------- Zero cone only ----------

## @moreau test_smoothed_diff.py::test_smoothed_zero_cone_only
## The zero cone has nothing to smooth: the smoothed gradient is the exact
## one.
n <- 2L
m <- 1L
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 2), A_ci = c(0, 1), A_vals = c(1, 1),
  cones = moreau_cones(zero = 1)
)
q <- c(1, 2)
b <- 3
dx <- c(1, 0)
dz <- numeric(m)
ds <- numeric(m)
exact <- compute_grads(p, q, b, dx, dz, ds)
smoothed <- compute_grads(p, q, b, dx, dz, ds, diff_method = "smoothed", mu = 1e-4)
for (key in c("dq", "db")) {
  expect_true(max(abs(exact[[key]] - smoothed[[key]])) < 1e-8, info = key)
}

## ---------- Agreement with finite differences ----------

## @moreau test_smoothed_diff.py::test_smoothed_fd_consistency_dq
## mu is small, so that finite differences of the solution can check the
## smoothed gradient.
n <- 3L
m <- 3L
eps <- 1e-6
mu <- 1e-4
p <- problem(
  n = n, m = m,
  P_ro = 0:n, P_ci = 0:(n - 1L), P_vals = rep(1, n),
  A_ro = 0:m, A_ci = 0:(m - 1L), A_vals = rep(-1, m),
  cones = moreau_cones(nonneg = m)
)
q_base <- c(-0.5, 1, -0.3)
b <- numeric(m)
dx <- rand$test_smoothed_fd_consistency_dq$dx
g <- compute_grads(p, q_base, b, dx, numeric(m), numeric(m), diff_method = "smoothed", mu = mu)
dq_analytic <- g$dq
dq_fd <- numeric(n)
for (j in seq_len(n)) {
  q_p <- q_base
  q_p[j] <- q_p[j] + eps
  q_m <- q_base
  q_m[j] <- q_m[j] - eps
  solver <- fd_solver(p, mu, solver = "ipm")
  sol <- moreau_solve(solver, q = cbind(q_p, q_m), b = cbind(b, b))
  dq_fd[j] <- sum(dx * (sol$x[, 1] - sol$x[, 2])) / (2 * eps)
}
expect_true(allclose(dq_analytic, dq_fd, rtol = 1e-5, atol = 5e-3))

## @moreau test_smoothed_diff.py::test_smoothed_fd_consistency_db
## One equality row (x1 + x2 = b1) and two inequality rows (x1 >= 0, x2 >= 0).
n <- 2L
m <- 3L
eps <- 1e-6
mu <- 1e-8  # so small that the smoothed gradient is close to the exact one
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 2, 3, 4), A_ci = c(0, 1, 0, 1), A_vals = c(1, 1, -1, -1),
  cones = moreau_cones(zero = 1, nonneg = 2)
)
q <- c(-0.5, 0.3)
b_base <- c(1, 0, 0)
dx <- rand$test_smoothed_fd_consistency_db$dx
g <- compute_grads(p, q, b_base, dx, numeric(m), numeric(m), diff_method = "smoothed", mu = mu)
db_analytic <- g$db
db_fd <- numeric(m)
for (j in seq_len(m)) {
  b_p <- b_base
  b_p[j] <- b_p[j] + eps
  b_m <- b_base
  b_m[j] <- b_m[j] - eps
  solver <- fd_solver(p, mu, solver = "ipm")
  sol <- moreau_solve(solver, q = cbind(q, q), b = cbind(b_p, b_m))
  db_fd[j] <- sum(dx * (sol$x[, 1] - sol$x[, 2])) / (2 * eps)
}
expect_true(allclose(db_analytic, db_fd, rtol = 1e-5, atol = 1e-3))

## ---------- Step factor ----------

## @moreau test_smoothed_diff.py::test_step_factor_affects_iteration_count
## All step factors aim at the same mu, so their gradients are close.
n <- 2L
m <- 2L
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 1, 2), A_ci = c(0, 1), A_vals = c(-1, -1),
  cones = moreau_cones(nonneg = m)
)
q <- c(-0.01, 1)
b <- numeric(m)
dx <- c(1, 0)
dz <- numeric(m)
ds <- numeric(m)
mu <- 1e-2
factors <- c(10, 30, 100)
results <- lapply(factors, function(factor) {
  solver <- moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = 1L,
    control = moreau_control(
      solver = "ipm", device = "cpu", enable_grad = TRUE,
      ipm = moreau_ipm_control(diff_method = "smoothed", diff_smoothing_mu = mu,
                               diff_smoothing_step_factor = factor,
                               tol_gap_abs = 1e-9, tol_feas = 1e-9)
    )
  )
  moreau_setup(solver, P_values = c(1, 1), A_values = c(-1, -1))
  moreau_solve(solver, q = cbind(q), b = cbind(b))
  as.vector(moreau_backward(solver, dx = cbind(dx), dz = cbind(dz), ds = cbind(ds))$dq)
})
names(results) <- factors
for (f in c("10", "100")) {
  expect_true(max(abs(results[[f]] - results[["30"]])) < 0.05, info = f)
}

## ---------- Batches ----------

## @moreau test_smoothed_diff.py::test_smoothed_batched_consistency
## A batch gives the same gradients as its problems solved one by one.
n <- 2L
m <- 2L
batch <- 8L
qs <- rand$test_smoothed_batched_consistency$qs
bs <- matrix(0, m, batch)
mu <- 1e-3
p <- problem(
  n = n, m = m,
  P_ro = c(0, 1, 2), P_ci = c(0, 1), P_vals = c(1, 1),
  A_ro = c(0, 1, 2), A_ci = c(0, 1), A_vals = c(-1, -1),
  cones = moreau_cones(nonneg = m)
)
batched_dq <- compute_dq(p, qs, bs, mu)
for (i in seq_len(batch)) {
  individual <- compute_grads(p, qs[, i], bs[, i], c(1, 0), numeric(m), numeric(m),
                              diff_method = "smoothed", mu = mu)
  expect_true(max(abs(batched_dq[, i] - individual$dq)) < 1e-8, info = i)
}

## ---------- Stress ----------

## @moreau test_smoothed_diff.py::test_smoothed_stress_large_batch
## 256 problems whose q values put many constraints near the point where
## they become active.
big <- rand$test_smoothed_stress_large_batch
n <- 5L
m <- 5L
batch <- 256L
p <- problem(
  n = n, m = m,
  P_ro = big$P_ro, P_ci = big$P_ci, P_vals = big$P_vals,
  A_ro = 0:m, A_ci = 0:(m - 1L), A_vals = rep(-1, m),
  cones = moreau_cones(nonneg = m)
)
qs <- big$qs
bs <- matrix(0, m, batch)
mu <- 1e-3
solver <- moreau_compiled_solver(
  p$P, p$A, p$cones, batch_size = batch,
  control = moreau_control(
    solver = "ipm", device = "cpu", enable_grad = TRUE,
    ipm = moreau_ipm_control(diff_method = "smoothed", diff_smoothing_mu = mu,
                             tol_gap_abs = 1e-9, tol_feas = 1e-9,
                             direct_solve_method = "qdldl")
  )
)
moreau_setup(solver, P_values = p$P_vals, A_values = p$A_vals)
moreau_solve(solver, q = qs, b = bs)
## The loss is x[1] in every problem, as in compute_dq().
dx <- matrix(0, n, batch)
dx[1, ] <- 1
dz <- matrix(0, m, batch)
ds <- matrix(0, m, batch)
dq <- moreau_backward(solver, dx = dx, dz = dz, ds = ds)$dq
## The gradients are finite and not all close to zero.
expect_true(all(is.finite(dq)))
expect_true(max(abs(dq)) > 1e-6)
## The first 4 problems, solved one by one, match the batch.
for (i in 1:4) {
  individual <- compute_grads(p, qs[, i], bs[, i], dx[, i], numeric(m), numeric(m),
                              diff_method = "smoothed", mu = mu)
  expect_true(max(abs(dq[, i] - individual$dq)) < 1e-8, info = i)
}
