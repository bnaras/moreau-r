## Port of Moreau's packages/moreau/tests/python/test_soc_variable_dim.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Second-order cones of any dimension from 2 up: validation, single and
## batched solves, warm starts, infeasible problems, solutions on the boundary
## of the cone, and derivatives against finite differences.
##
## The upstream file builds most problems from random numbers of NumPy and
## SciPy. dev/ref_upstream_soc_variable_dim.py builds them the same way and
## writes them to upstream_soc_variable_dim_data.R, which is read here.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; the
## tests that take the pytest fixture `device` run here on the CPU.
##
## Not ported:
## - TestSOCValidation::test_num_so_cones_read_only: tests that a property of
##   the Python class Cones cannot be assigned to. The cones are a plain list
##   here.
## - TestSOCVariableDimSampling (2 tests): tests moreau.testing, the random
##   problem generator of the Python package, which this package does not
##   have.
## - TestSOCVariableDimGradient (5 tests), TestSparseSocGradient (6),
##   TestLargeSparseSocGradient (6), TestSOCDim2EdgeCase::test_dim2_gradcheck:
##   tests of the torch interface (torch.autograd.gradcheck).
## - TestJaxVariableDimSOC (7 tests): tests of the JAX interface.
## - TestSOCVariableDimParity (2 tests),
##   TestSOCMultipleConesMixed::test_mixed_dense_sparse_parity,
##   TestSparseSocBackwardParity (4 tests): compare the CPU with CUDA.
## - TestSOCVariableDimCVXPY (2 tests): skipped upstream, and tests of
##   CVXPY's interface to Moreau.

source("upstream_helpers.R", local = TRUE)
source("upstream_soc_variable_dim_data.R", local = TRUE)
DATA <- upstream_soc_variable_dim_data

## A symmetric matrix from its upper triangle, given column by column.
sym_from_upper <- function(upper, n) {
  M <- matrix(0, n, n)
  M[upper.tri(M, diag = TRUE)] <- upper
  M[lower.tri(M)] <- t(M)[lower.tri(M)]
  M
}

## A matrix from the rows, columns and values of its entries.
from_triplets <- function(i, j, x, m, n) {
  M <- matrix(0, m, n)
  M[cbind(i, j)] <- x
  M
}

## A problem of moreau.testing.random_cone_program(), from the data file.
random_problem <- function(name) {
  d <- DATA$random[[name]]
  list(P = sym_from_upper(d$P_upper, d$n), q = d$q,
       A = from_triplets(d$A_i, d$A_j, d$A_x, d$m, d$n), b = d$b, q2 = d$q2)
}

## As _make_well_conditioned_soc() of the upstream file: P = 2 I, A = (I 0),
## and q and b from the data file.
well_conditioned <- function(name, soc_dims, n_extra = 20L) {
  d <- DATA$well[[name]]
  m <- sum(soc_dims)
  n <- m + n_extra
  stopifnot(length(d$q) == n, length(d$b) == m)
  list(P = diag(2, n), q = d$q, A = diag(1, m, n), b = d$b,
       cones = moreau_cones(soc = soc_dims), q2 = d$q2)
}

## A batch of moreau.testing.random_batch(), from the data file: a compiled
## solver with the values of P and A set for every problem, and q and b.
batch_problem <- function(name, cones, control) {
  d <- DATA$batch[[name]]
  P <- lapply(seq_len(d$batch_size), function(k) sym_from_upper(d$P_upper[, k], d$n))
  A <- lapply(seq_len(d$batch_size), function(k) {
    from_triplets(d$A_i, d$A_j, d$A_x[, k], d$m, d$n)
  })
  solver <- moreau_compiled_solver(P[[1]], A[[1]], cones, batch_size = d$batch_size,
                                   control = control)
  pat <- moreau_pattern(solver)
  moreau_setup(solver,
               P_values = vapply(P, function(M) M[pat$P], numeric(nrow(pat$P))),
               A_values = vapply(A, function(M) M[pat$A], numeric(nrow(pat$A))))
  list(solver = solver, q = d$q, b = d$b, q2 = d$q2)
}

norm2 <- function(v) sqrt(sum(v^2))

## ---------------------------------------------------------------------------
## Validation
## ---------------------------------------------------------------------------

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_rejects_dim_less_than_2
expect_error(moreau_cones(soc = 1), "at least 2")

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_rejects_dim_zero
expect_error(moreau_cones(soc = 0), "at least 2")

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_rejects_negative_dim
expect_error(moreau_cones(soc = -1), "at least 2")

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_rejects_invalid_in_list
expect_error(moreau_cones(soc = c(3, 1, 5)), "at least 2")

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_empty_so_cone_dims
cones <- moreau_cones(soc = integer())
expect_identical(length(cones$soc), 0L)
expect_identical(cones$soc, integer())

## @moreau test_soc_variable_dim.py::TestSOCValidation::test_no_soc_only_nonneg
n <- 3L
P <- diag(c(2, 2, 2))
A <- diag(n)
q <- c(1, -1, 0.5)
b <- numeric(n)
cones <- moreau_cones(nonneg = n)
expect_identical(length(cones$soc), 0L)
solver <- moreau_compiled_solver(P, A, cones, batch_size = 1L,
                                 control = moreau_control(device = "cpu"))
moreau_setup(solver, P_values = c(2, 2, 2), A_values = c(1, 1, 1))
sol <- moreau_solve(solver, q = cbind(q), b = cbind(b))
expect_true(solved_or_almost(sol$status[1]))

## ---------------------------------------------------------------------------
## Forward solve
## ---------------------------------------------------------------------------

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_various_dims
all_dims <- list(2, 4, 5, 10, c(3, 5, 10), c(2, 3, 4, 5, 6, 7))
for (k in seq_along(all_dims)) {
  dims <- all_dims[[k]]
  cones <- moreau_cones(soc = dims)
  prob <- random_problem(paste0("various_dims_", k))
  sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
  expect_true(solved_or_almost(sol$status),
              info = sprintf("dims = %s, status = %s", toString(dims), sol$status))
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_mixed_cones_with_variable_soc
cones <- moreau_cones(zero = 2, nonneg = 3, soc = c(4, 6))
prob <- random_problem("mixed_cones")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(solved_or_almost(sol$status))

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_feasibility_check
cones <- moreau_cones(soc = 5)
prob <- random_problem("feasibility_check")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(solved_or_almost(sol$status))
## A x + s = b
residual <- drop(prob$A %*% sol$x) + sol$s - prob$b
expect_true(allclose(residual, 0, atol = 1e-6))
## s in the cone: s[1] >= ||s[-1]||
s <- sol$s
expect_true(s[1] >= norm2(s[-1]) - 1e-6)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_large_dim_solve
for (soc_dim in c(50, 100)) {
  prob <- well_conditioned(paste0("large_dim_", soc_dim), soc_dim)
  sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones,
                moreau_control(device = "cpu", max_iter = 200))
  expect_true(solved_or_almost(sol$status),
              info = sprintf("dim = %d, status = %s", soc_dim, sol$status))
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_large_dim_feasibility
prob <- well_conditioned("large_dim_100", 100)
sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones,
              moreau_control(device = "cpu", max_iter = 200))
expect_true(solved_or_almost(sol$status))
residual <- drop(prob$A %*% sol$x) + sol$s - prob$b
expect_true(allclose(residual, 0, atol = 1e-6))
s <- sol$s
expect_true(s[1] >= norm2(s[-1]) - 1e-6)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_large_dim_mixed
dims <- c(10, 30, 50)
prob <- well_conditioned("large_dim_mixed", dims)
sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones,
              moreau_control(device = "cpu", max_iter = 200))
expect_true(solved_or_almost(sol$status))

## @moreau test_soc_variable_dim.py::TestSOCVariableDimSolve::test_backward_compat_num_so_cones
## Python's Cones(num_so_cones = 2) stands for two cones of dimension 3. This
## package has no such argument: the two cones are given as they are.
cones <- moreau_cones(soc = c(3, 3))
prob <- random_problem("backward_compat")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(solved_or_almost(sol$status))

## ---------------------------------------------------------------------------
## Batched solve
## ---------------------------------------------------------------------------

## @moreau test_soc_variable_dim.py::TestSOCVariableDimBatched::test_batched
all_dims <- list(5, c(3, 7), c(3, 4, 6))
for (k in seq_along(all_dims)) {
  cones <- moreau_cones(soc = all_dims[[k]])
  batch <- batch_problem(paste0("batched_", k), cones, moreau_control())
  sol <- moreau_solve(batch$solver, batch$q, batch$b)
  for (i in seq_along(sol$status)) {
    expect_true(solved_or_almost(sol$status[i]),
                info = sprintf("batch %d, problem %d: %s", k, i, sol$status[i]))
  }
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimBatched::test_batched_mixed_cones
cones <- moreau_cones(zero = 1, nonneg = 2, soc = c(4, 6))
batch <- batch_problem("batched_mixed_cones", cones, moreau_control())
sol <- moreau_solve(batch$solver, batch$q, batch$b)
for (i in seq_along(sol$status)) {
  expect_true(solved_or_almost(sol$status[i]), info = i)
}

## ---------------------------------------------------------------------------
## Warm start
## ---------------------------------------------------------------------------

settings_200 <- moreau_control(device = "cpu", max_iter = 200)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimWarmStart::test_warm_start_single_soc
prob <- well_conditioned("ws_single_soc", 50)
solver <- moreau_solver(prob$P, prob$q, prob$A, prob$b, prob$cones, settings_200)
sol1 <- moreau_solve(solver)
expect_true(solved_or_almost(sol1$status))
## q slightly changed, started from the first solution
solver2 <- moreau_solver(prob$P, prob$q2, prob$A, prob$b, prob$cones, settings_200)
sol2 <- moreau_solve(solver2, warm_start = sol1)
expect_true(solved_or_almost(sol2$status))

## @moreau test_soc_variable_dim.py::TestSOCVariableDimWarmStart::test_warm_start_mixed_soc_dims
cones <- moreau_cones(soc = c(3, 5, 10))
prob <- random_problem("ws_mixed_soc_dims")
solver <- moreau_solver(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
sol1 <- moreau_solve(solver)
expect_true(solved_or_almost(sol1$status))
solver2 <- moreau_solver(prob$P, prob$q2, prob$A, prob$b, cones, settings_200)
sol2 <- moreau_solve(solver2, warm_start = sol1)
expect_true(solved_or_almost(sol2$status))

## @moreau test_soc_variable_dim.py::TestSOCVariableDimWarmStart::test_warm_start_batched_variable_soc
cones <- moreau_cones(soc = c(3, 4))
batch <- batch_problem("ws_batched", cones, moreau_control(device = "cpu"))
sol1 <- moreau_solve(batch$solver, batch$q, batch$b)
for (i in seq_along(sol1$status)) {
  expect_true(solved_or_almost(sol1$status[i]), info = sprintf("first solve, problem %d", i))
}
sol2 <- moreau_solve(batch$solver, batch$q2, batch$b, warm_start = sol1)
for (i in seq_along(sol2$status)) {
  expect_true(solved_or_almost(sol2$status[i]), info = sprintf("warm start, problem %d", i))
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimWarmStart::test_warm_start_mixed_cones_with_soc
cones <- moreau_cones(zero = 2, nonneg = 3, soc = c(3, 8), exp = 1)
prob <- random_problem("ws_mixed_cones")
solver <- moreau_solver(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
sol1 <- moreau_solve(solver)
expect_true(solved_or_almost(sol1$status))
solver2 <- moreau_solver(prob$P, prob$q2, prob$A, prob$b, cones, settings_200)
sol2 <- moreau_solve(solver2, warm_start = sol1)
expect_true(solved_or_almost(sol2$status), info = sol2$status)

## ---------------------------------------------------------------------------
## Many second-order cones, of mixed sizes, with other cones
## ---------------------------------------------------------------------------

## @moreau test_soc_variable_dim.py::TestSOCMultipleConesMixed::test_many_small_soc_cones
cones <- moreau_cones(soc = rep(2, 20))
prob <- random_problem("many_small")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
expect_true(solved_or_almost(sol$status))

## @moreau test_soc_variable_dim.py::TestSOCMultipleConesMixed::test_many_large_soc_cones
cones <- moreau_cones(soc = rep(5, 10))
prob <- random_problem("many_large")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
expect_true(solved_or_almost(sol$status))

## @moreau test_soc_variable_dim.py::TestSOCMultipleConesMixed::test_mixed_dense_sparse_soc
cones <- moreau_cones(soc = c(2, 3, 4, 5, 8))
prob <- random_problem("mixed_dense_sparse")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
expect_true(solved_or_almost(sol$status))

## @moreau test_soc_variable_dim.py::TestSOCMultipleConesMixed::test_all_cone_types_with_variable_soc
cones <- moreau_cones(zero = 3, nonneg = 5, soc = c(2, 4, 5), exp = 2, power = c(0.3, 0.7))
prob <- random_problem("all_cone_types")
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones, settings_200)
expect_true(solved_or_almost(sol$status), info = sol$status)

## @moreau test_soc_variable_dim.py::TestSOCMultipleConesMixed::test_all_cone_types_batched
cones <- moreau_cones(zero = 2, nonneg = 3, soc = c(3, 5), exp = 1)
batch <- batch_problem("all_cone_types_batched", cones, moreau_control(device = "cpu"))
sol <- moreau_solve(batch$solver, batch$q, batch$b)
for (i in seq_along(sol$status)) {
  expect_true(solved_or_almost(sol$status[i]), info = i)
}

## ---------------------------------------------------------------------------
## Infeasible and unbounded problems
## ---------------------------------------------------------------------------

quiet_200 <- moreau_control(verbose = FALSE, max_iter = 200, device = "cpu")
PRIMAL_INFEASIBLE <- c("PrimalInfeasible", "AlmostPrimalInfeasible", "MaxIterations")
DUAL_INFEASIBLE <- c("DualInfeasible", "AlmostDualInfeasible", "MaxIterations")

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_primal_infeasible_soc_dim5
## Variables (t, x1, ..., x4): t = 0.1, x1 + ... + x4 = 100, ||x|| <= t.
n <- 5L
P <- diag(1, n)
A <- rbind(
  c(1, 0, 0, 0, 0),
  c(0, 1, 1, 1, 1),
  -diag(1, 5, n)
)
q <- numeric(n)
b <- c(0.1, 100, 0, 0, 0, 0, 0)
cones <- moreau_cones(zero = 2, soc = 5)
sol <- moreau(P, q, A, b, cones, quiet_200)
expect_true(sol$status %in% PRIMAL_INFEASIBLE)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_primal_infeasible_soc_dim10
d <- 10L
n <- d
m <- 2L + d
P <- diag(1, n)
A <- rbind(
  c(1, rep(0, d - 1)),
  c(0, rep(1, d - 1)),
  -diag(d)
)
q <- numeric(n)
b <- numeric(m)
b[1] <- 0.1
b[2] <- 100
cones <- moreau_cones(zero = 2, soc = d)
sol <- moreau(P, q, A, b, cones, quiet_200)
expect_true(sol$status %in% PRIMAL_INFEASIBLE)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_dual_infeasible_soc_dim5
## minimize -t subject to (t, x1, x2, x3) in the cone: unbounded.
d <- 4L
n <- d
A <- -diag(d)
q <- numeric(n)
q[1] <- -1
b <- numeric(d)
cones <- moreau_cones(soc = d)
sol <- moreau(matrix(0, n, n), q, A, b, cones, quiet_200)
expect_true(sol$status %in% DUAL_INFEASIBLE)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_dual_infeasible_soc_dim8
d <- 8L
n <- d
A <- -diag(d)
q <- numeric(n)
q[1] <- -1
b <- numeric(d)
cones <- moreau_cones(soc = d)
sol <- moreau(matrix(0, n, n), q, A, b, cones, quiet_200)
expect_true(sol$status %in% DUAL_INFEASIBLE)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_infeasible_mixed_soc_nonneg
## Variables (t, x1, x2): t = -1, x1, x2 >= 0, (t, x1, x2) in the cone.
n <- 3L
P <- diag(1, n)
A <- rbind(
  c(1, 0, 0),
  c(0, -1, 0),
  c(0, 0, -1),
  -diag(3)
)
q <- numeric(n)
b <- c(-1, 0, 0, 0, 0, 0)
cones <- moreau_cones(zero = 1, nonneg = 2, soc = 3)
sol <- moreau(P, q, A, b, cones, quiet_200)
expect_true(sol$status %in% PRIMAL_INFEASIBLE)

## @moreau test_soc_variable_dim.py::TestSOCVariableDimInfeasible::test_infeasible_multiple_variable_soc
n <- 6L
soc_dims <- c(3, 3)
m_eq <- 2L
m <- m_eq + sum(soc_dims)
P <- diag(1, n)
A <- rbind(
  c(1, 0, 0, 0, 0, 0),
  c(0, 1, 1, 0, 0, 0),
  -diag(n)
)
q <- numeric(n)
b <- numeric(m)
b[1] <- 0.01
b[2] <- 100
cones <- moreau_cones(zero = m_eq, soc = soc_dims)
sol <- moreau(P, q, A, b, cones, quiet_200)
expect_true(sol$status %in% PRIMAL_INFEASIBLE)

## ---------------------------------------------------------------------------
## Solutions at or near the boundary of the cone
## ---------------------------------------------------------------------------

quiet <- moreau_control(verbose = FALSE, device = "cpu")

## @moreau test_soc_variable_dim.py::TestSOCBoundaryBehavior::test_solution_on_boundary
## minimize t^2 - 2 t + ||x||^2 subject to (t, x) in the cone and t <= 1.
for (d in c(2L, 3L, 5L, 10L)) {
  n <- d
  m <- d + 1L
  P <- diag(2, n)
  q <- numeric(n)
  q[1] <- -2
  A <- rbind(-diag(d), c(1, rep(0, n - 1)))
  b <- numeric(m)
  b[d + 1L] <- 1
  cones <- moreau_cones(soc = d, nonneg = 1)
  sol <- moreau(P, q, A, b, cones, quiet)
  expect_true(solved_or_almost(sol$status), info = d)
  s <- sol$s
  t_soc <- s[1]
  x_body <- s[2:d]
  expect_true(t_soc >= norm2(x_body) - 1e-5, info = d)
}

## @moreau test_soc_variable_dim.py::TestSOCBoundaryBehavior::test_near_boundary_interior
for (soc_dim in c(3L, 5L, 8L)) {
  prob <- well_conditioned(paste0("near_boundary_", soc_dim), soc_dim)
  sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones, quiet)
  expect_true(solved_or_almost(sol$status), info = soc_dim)
  s <- sol$s
  gap <- s[1] - norm2(s[2:soc_dim])
  expect_true(gap > -1e-6, info = soc_dim)
}

## ---------------------------------------------------------------------------
## Derivatives against finite differences
## ---------------------------------------------------------------------------

EPS_FD <- 1e-5

fd_control <- function(enable_grad) {
  moreau_control(device = "cpu", enable_grad = enable_grad, verbose = FALSE,
                 ipm = moreau_ipm_control(tol_gap_abs = 1e-9, tol_feas = 1e-9))
}

## Solve with a new solver; x, z and s.
solve_fresh <- function(P_dense, A_dense, cones, q, b) {
  P_sym <- 0.5 * (P_dense + t(P_dense))
  moreau(P_sym, q, A_dense, b, cones, fd_control(FALSE))[c("x", "z", "s")]
}

## The gradients of the loss dx_bar' x + dy_bar' z + ds_bar' s with respect
## to P, q, A and b, with P and A as matrices.
backward_moreau <- function(P_dense, A_dense, cones, q, b, dx_bar, dy_bar, ds_bar) {
  P_sym <- 0.5 * (P_dense + t(P_dense))
  solver <- moreau_solver(P_sym, q, A_dense, b, cones, fd_control(TRUE))
  moreau_solve(solver)
  grads <- moreau_backward(solver, dx = dx_bar, dz = dy_bar, ds = ds_bar)
  list(dP = moreau_as_matrix(solver, grads$dP_values, "P"), dq = grads$dq,
       dA = moreau_as_matrix(solver, grads$dA_values, "A"), db = grads$db)
}

## The central difference of the loss between two solutions.
fd_quotient <- function(plus, minus, d) {
  (sum(d$dx_bar * (plus$x - minus$x)) + sum(d$dy_bar * (plus$z - minus$z)) +
     sum(d$ds_bar * (plus$s - minus$s))) / (2 * EPS_FD)
}

fd_dq <- function(d, cones) {
  vapply(seq_len(d$n), function(j) {
    qp <- d$q
    qp[j] <- qp[j] + EPS_FD
    qm <- d$q
    qm[j] <- qm[j] - EPS_FD
    fd_quotient(solve_fresh(d$P, d$A, cones, qp, d$b),
                solve_fresh(d$P, d$A, cones, qm, d$b), d)
  }, numeric(1))
}

fd_db <- function(d, cones) {
  vapply(seq_len(d$m), function(j) {
    bp <- d$b
    bp[j] <- bp[j] + EPS_FD
    bm <- d$b
    bm[j] <- bm[j] - EPS_FD
    fd_quotient(solve_fresh(d$P, d$A, cones, d$q, bp),
                solve_fresh(d$P, d$A, cones, d$q, bm), d)
  }, numeric(1))
}

TOL <- 1e-3

## @moreau test_soc_variable_dim.py::TestSOCVariableDimE2EBackward::test_backward_dq
all_dims <- list(2, 4, 5, c(3, 5), 7)
for (k in seq_along(all_dims)) {
  cones <- moreau_cones(soc = all_dims[[k]])
  d <- DATA$fd[[paste0("dq_", k)]]
  dq <- backward_moreau(d$P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, d$ds_bar)$dq
  dq_fd <- fd_dq(d, cones)
  expect_true(allclose(dq, dq_fd, rtol = 1e-5, atol = TOL),
              info = sprintf("SOC %s dq max err: %.2e", toString(all_dims[[k]]),
                             max(abs(dq - dq_fd))))
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimE2EBackward::test_backward_db
all_dims <- list(2, 4, 5, c(3, 5))
for (k in seq_along(all_dims)) {
  cones <- moreau_cones(soc = all_dims[[k]])
  d <- DATA$fd[[paste0("db_", k)]]
  db <- backward_moreau(d$P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, d$ds_bar)$db
  db_fd <- fd_db(d, cones)
  expect_true(allclose(db, db_fd, rtol = 1e-5, atol = TOL),
              info = sprintf("SOC %s db max err: %.2e", toString(all_dims[[k]]),
                             max(abs(db - db_fd))))
}

## @moreau test_soc_variable_dim.py::TestSOCVariableDimE2EBackward::test_backward_dP
all_dims <- list(2, 5)
for (k in seq_along(all_dims)) {
  cones <- moreau_cones(soc = all_dims[[k]])
  d <- DATA$fd[[paste0("dP_", k)]]
  n <- d$n
  dP <- backward_moreau(d$P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, d$ds_bar)$dP
  dP_fd <- matrix(0, n, n)
  for (i in seq_len(n)) {
    for (j in i:n) {
      E <- matrix(0, n, n)
      E[i, j] <- 1
      E[j, i] <- 1
      dirderiv <- fd_quotient(solve_fresh(d$P + EPS_FD * E, d$A, cones, d$q, d$b),
                              solve_fresh(d$P - EPS_FD * E, d$A, cones, d$q, d$b), d)
      if (i == j) {
        dP_fd[i, j] <- dirderiv
      } else {
        dP_fd[i, j] <- dirderiv / 2
        dP_fd[j, i] <- dirderiv / 2
      }
    }
  }
  expect_true(allclose(dP, dP_fd, rtol = 1e-5, atol = TOL),
              info = sprintf("SOC %s dP max err: %.2e", toString(all_dims[[k]]),
                             max(abs(dP - dP_fd))))
}

## Problems that mix zero, nonnegative and second-order cones need a looser
## tolerance than problems with one cone.
TOL <- 1e-2

## @moreau test_soc_variable_dim.py::TestMixedConesWithSOCBackward::test_zero_nonneg_soc5_backward_dq
cones <- moreau_cones(zero = 2, nonneg = 3, soc = 5)
d <- DATA$fd$mixed_dq
dq <- backward_moreau(d$P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, d$ds_bar)$dq
dq_fd <- fd_dq(d, cones)
expect_true(allclose(dq, dq_fd, rtol = 1e-5, atol = TOL),
            info = sprintf("Mixed dq max err: %.2e", max(abs(dq - dq_fd))))

## @moreau test_soc_variable_dim.py::TestMixedConesWithSOCBackward::test_nonneg_soc_mixed_dims_backward_db
cones <- moreau_cones(nonneg = 2, soc = c(3, 6))
d <- DATA$fd$mixed_db
db <- backward_moreau(d$P, d$A, cones, d$q, d$b, d$dx_bar, d$dy_bar, d$ds_bar)$db
db_fd <- fd_db(d, cones)
expect_true(allclose(db, db_fd, rtol = 1e-5, atol = TOL),
            info = sprintf("Mixed db max err: %.2e", max(abs(db - db_fd))))

## ---------------------------------------------------------------------------
## Dimension 2, the smallest second-order cone
## ---------------------------------------------------------------------------

## @moreau test_soc_variable_dim.py::TestSOCDim2EdgeCase::test_dim2_forward
prob <- well_conditioned("dim2_forward", 2)
sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones, quiet)
expect_true(solved_or_almost(sol$status))
s <- sol$s
expect_true(s[1] >= abs(s[2]) - 1e-6)

## @moreau test_soc_variable_dim.py::TestSOCDim2EdgeCase::test_dim2_many_cones
prob <- well_conditioned("dim2_many_cones", rep(2, 20), n_extra = 10L)
sol <- moreau(prob$P, prob$q, prob$A, prob$b, prob$cones, quiet)
expect_true(solved_or_almost(sol$status))
