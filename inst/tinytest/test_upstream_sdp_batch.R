## Port of Moreau's packages/moreau/tests/python/test_sdp_batch.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Positive semidefinite cones in batches: batch against single solves, the
## decomposition of sparse semidefinite cones with and without the sparsity
## pattern of b, and the derivatives against finite differences. All tests of
## the Python file are ported; those that take a device run on the CPU.
##
## The data that the Python file draws from numpy's random number generator,
## and the sparse matrices its helper functions build, are in
## upstream_sdp_batch_data.R, written by dev/ref_upstream_sdp_batch.py.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.

source("upstream_helpers.R", local = TRUE)
source("upstream_sdp_batch_data.R", local = TRUE)

EPS_FD <- 1e-5
TOL_FD <- 1e-2

## A matrix from its nonzero entries.
from_triplets <- function(d) {
  A <- matrix(0, d$m, d$n_vars)
  A[cbind(d$A_i, d$A_j)] <- d$A_x
  A
}

## The values of a matrix in the order of the solver's sparsity pattern.
pattern_values <- function(M, index) {
  if (is.null(M)) numeric(0) else M[index]
}

## A compiled solver with the values of P and A set, as the Python file does
## in two steps. P = NULL is a problem without quadratic term.
make_sdp_batch_solver <- function(P, A, cones, batch_size, enable_grad = FALSE,
                                  tol = 1e-9, b_sparsity_pattern = NULL) {
  control <- moreau_control(
    device = "cpu", verbose = FALSE, enable_grad = enable_grad,
    ipm = moreau_ipm_control(tol_gap_abs = tol, tol_feas = tol)
  )
  solver <- moreau_compiled_solver(P, A, cones, batch_size = batch_size,
                                   control = control, b_pattern = b_sparsity_pattern)
  pat <- moreau_pattern(solver)
  moreau_setup(solver, P_values = pattern_values(P, pat$P),
               A_values = pattern_values(A, pat$A))
  solver
}

single_solve <- function(P, q, A, b, cones, tol = 1e-9) {
  control <- moreau_control(
    device = "cpu", verbose = FALSE,
    ipm = moreau_ipm_control(tol_gap_abs = tol, tol_feas = tol)
  )
  moreau(P, q, A, b, cones, control)
}

## --- TestBatchSDPForward ----------------------------------------------------

## @moreau test_sdp_batch.py::TestBatchSDPForward::test_basic_batch_sdp
## minimize ||x||^2 / 2  s.t.  x + s = b, s a 3 by 3 semidefinite matrix
n <- 6L
m <- 6L
batch_size <- 2L
P <- diag(n)
A <- diag(m)
cones <- moreau_cones(psd = 3)
solver <- make_sdp_batch_solver(P, A, cones, batch_size)
qs <- matrix(0, n, batch_size)
bs <- cbind(c(-3, 1, 4, 1, 2, 5), c(1, 0, 0, 1, 0, 1))
solution <- moreau_solve(solver, q = qs, b = bs)
expect_identical(dim(solution$x), c(n, batch_size))
for (i in seq_len(batch_size)) {
  ref <- single_solve(P, qs[, i], A, bs[, i], cones)
  expect_true(allclose(solution$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestBatchSDPForward::test_batch_sdp_parity_multi_problem
d <- upstream_sdp_batch_data$test_batch_sdp_parity_multi_problem
n <- 6L
m <- 6L
batch_size <- 4L
P <- diag(n)
A <- diag(m)
cones <- moreau_cones(psd = 3)
solver <- make_sdp_batch_solver(P, A, cones, batch_size)
batch_sol <- moreau_solve(solver, q = d$qs, b = d$bs)
for (i in seq_len(batch_size)) {
  ref <- single_solve(P, d$qs[, i], A, d$bs[, i], cones)
  expect_true(allclose(batch_sol$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestBatchSDPForward::test_batch_sdp_mixed_cones
## One equality row and a 2 by 2 semidefinite cone.
n <- 2L
m <- 4L
batch_size <- 2L
P <- diag(n)
A <- matrix(0, m, n)
A[1, 1] <- 1
A[1, 2] <- 1
A[2, 1] <- 1
A[4, 2] <- 1
cones <- moreau_cones(zero = 1, psd = 2)
solver <- make_sdp_batch_solver(P, A, cones, batch_size)
qs <- matrix(0, n, batch_size)
bs <- cbind(c(1, 2, 0, 2), c(2, 3, 0, 3))
solution <- moreau_solve(solver, q = qs, b = bs)
expect_identical(dim(solution$x), c(n, batch_size))
for (i in seq_len(batch_size)) {
  expect_true(abs(solution$x[1, i] + solution$x[2, i] - bs[1, i]) < 1e-4, info = i)
}

## @moreau test_sdp_batch.py::TestBatchSDPForward::test_dense_psd_no_chordal
## A dense 2 by 2 semidefinite cone: there is nothing to decompose.
n <- 3L
m <- 3L
batch_size <- 2L
P <- diag(n)
A <- diag(m)
cones <- moreau_cones(psd = 2)
solver <- make_sdp_batch_solver(P, A, cones, batch_size)
qs <- matrix(0, n, batch_size)
bs <- cbind(c(1, 0, 1), c(2, 0, 2))
solution <- moreau_solve(solver, q = qs, b = bs)
expect_identical(dim(solution$x), c(n, batch_size))
for (i in seq_len(batch_size)) {
  ref <- single_solve(P, qs[, i], A, bs[, i], cones)
  expect_true(allclose(solution$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestBatchSDPForward::test_chordal_decomposition_batch
## A 6 by 6 semidefinite cone whose A touches the entries of two 3 by 3
## diagonal blocks only, so that the cone is decomposed.
d <- upstream_sdp_batch_data$test_chordal_decomposition_batch
mat_dim <- 6L
svec_dim <- (mat_dim * (mat_dim + 1L)) %/% 2L
n <- svec_dim
m <- svec_dim
batch_size <- 2L
A <- diag(m)
idx <- 1L
for (j in seq_len(mat_dim)) {
  for (i in j:mat_dim) {
    block_i <- if (i <= 3L) 0L else 1L
    block_j <- if (j <= 3L) 0L else 1L
    if (block_i != block_j) {
      A[idx, idx] <- 0
    }
    idx <- idx + 1L
  }
}
P <- diag(n)
cones <- moreau_cones(psd = mat_dim)
solver <- make_sdp_batch_solver(P, A, cones, batch_size)
qs <- matrix(0, n, batch_size)
solution <- moreau_solve(solver, q = qs, b = d$bs)
expect_identical(dim(solution$x), c(n, batch_size))
for (i in seq_len(batch_size)) {
  ref <- single_solve(P, qs[, i], A, d$bs[, i], cones)
  expect_true(allclose(solution$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## --- TestChordalWithNonzeroB ------------------------------------------------

## Find X such that [[A, I], [I, X]] is positive semidefinite, for a 3 by 3
## matrix A that enters through b. The 6 by 6 cone can be decomposed only
## when the sparsity pattern of b is known. No quadratic term.
inv <- upstream_sdp_batch_data$inverse_matrix_problem
inv$A <- from_triplets(inv)
inv$cones <- moreau_cones(psd = 6)

## @moreau test_sdp_batch.py::TestChordalWithNonzeroB::test_inverse_matrix_single_solver
sol <- single_solve(NULL, numeric(inv$n_vars), inv$A, inv$b, inv$cones)
expect_false(is.null(sol$x))

## @moreau test_sdp_batch.py::TestChordalWithNonzeroB::test_inverse_matrix_batch_with_b_sparsity_pattern
batch_size <- 2L
solver <- make_sdp_batch_solver(NULL, inv$A, inv$cones, batch_size,
                                b_sparsity_pattern = inv$b_sparsity_pattern)
qs <- matrix(0, inv$n_vars, batch_size)
bs <- matrix(inv$b, inv$m, batch_size)
batch_sol <- moreau_solve(solver, q = qs, b = bs)
expect_identical(dim(batch_sol$x), c(inv$n_vars, batch_size))

## @moreau test_sdp_batch.py::TestChordalWithNonzeroB::test_inverse_matrix_batch_matches_single
batch_size <- 2L
ref <- single_solve(NULL, numeric(inv$n_vars), inv$A, inv$b, inv$cones)
solver <- make_sdp_batch_solver(NULL, inv$A, inv$cones, batch_size,
                                b_sparsity_pattern = inv$b_sparsity_pattern)
qs <- matrix(0, inv$n_vars, batch_size)
bs <- matrix(inv$b, inv$m, batch_size)
batch_sol <- moreau_solve(solver, q = qs, b = bs)
for (i in seq_len(batch_size)) {
  expect_true(allclose(batch_sol$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestChordalWithNonzeroB::test_inverse_matrix_varied_b
## Four matrices A (through b), with P = I so that the solution is unique.
d <- upstream_sdp_batch_data$test_inverse_matrix_varied_b
batch_size <- 4L
P <- diag(inv$n_vars)
solver <- make_sdp_batch_solver(P, inv$A, inv$cones, batch_size,
                                b_sparsity_pattern = inv$b_sparsity_pattern)
qs <- matrix(0, inv$n_vars, batch_size)
batch_sol <- moreau_solve(solver, q = qs, b = d$bs)
for (i in seq_len(batch_size)) {
  ref <- single_solve(P, qs[, i], inv$A, d$bs[, i], inv$cones)
  expect_true(allclose(batch_sol$x[, i], ref$x, rtol = 1e-5, atol = 1e-3), info = i)
}

## --- TestBSparsityPatternEnablesDecomposition -----------------------------

## A semidefinite cone of which A touches the diagonal blocks only, with
## b = 0 and P = I. Without the sparsity pattern of b, every row that A does
## not touch counts as a possible nonzero of b, which prevents the
## decomposition.
blk <- upstream_sdp_batch_data$block_diagonal_3_2
blk$A <- from_triplets(blk)
blk$P <- diag(blk$n_vars)
blk$cones <- moreau_cones(psd = 6)

## @moreau test_sdp_batch.py::TestBSparsityPatternEnablesDecomposition::test_with_true_b_sparsity_enables_decomposition
batch_size <- 2L
b_sparsity_pattern <- rep(FALSE, blk$m)
solver <- make_sdp_batch_solver(blk$P, blk$A, blk$cones, batch_size,
                                b_sparsity_pattern = b_sparsity_pattern)
bs <- matrix(0, blk$m, batch_size)
batch_sol <- moreau_solve(solver, q = blk$qs, b = bs)
for (i in seq_len(batch_size)) {
  ref <- single_solve(blk$P, blk$qs[, i], blk$A, bs[, i], blk$cones)
  expect_true(allclose(batch_sol$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestBSparsityPatternEnablesDecomposition::test_without_b_sparsity_still_solves
batch_size <- 2L
solver <- make_sdp_batch_solver(blk$P, blk$A, blk$cones, batch_size,
                                b_sparsity_pattern = NULL)
bs <- matrix(0, blk$m, batch_size)
batch_sol <- moreau_solve(solver, q = blk$qs, b = bs)
solver_exact <- make_sdp_batch_solver(blk$P, blk$A, blk$cones, batch_size,
                                      b_sparsity_pattern = rep(FALSE, blk$m))
batch_sol_exact <- moreau_solve(solver_exact, q = blk$qs, b = bs)
for (i in seq_len(batch_size)) {
  expect_true(allclose(batch_sol$x[, i], batch_sol_exact$x[, i], rtol = 1e-5, atol = 1e-3),
              info = i)
}

## @moreau test_sdp_batch.py::TestBSparsityPatternEnablesDecomposition::test_inverse_matrix_exact_b_pattern_matches_single
batch_size <- 2L
qs <- matrix(0, inv$n_vars, batch_size)
bs <- matrix(inv$b, inv$m, batch_size)
solver_exact <- make_sdp_batch_solver(NULL, inv$A, inv$cones, batch_size,
                                      b_sparsity_pattern = inv$b_sparsity_pattern)
sol_exact <- moreau_solve(solver_exact, q = qs, b = bs)
ref <- single_solve(NULL, qs[, 1], inv$A, bs[, 1], inv$cones)
for (i in seq_len(batch_size)) {
  expect_true(allclose(sol_exact$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_sdp_batch.py::TestBSparsityPatternEnablesDecomposition::test_larger_block_diagonal
## Four blocks of size 3 in a 12 by 12 semidefinite cone.
big <- upstream_sdp_batch_data$block_diagonal_4_3
big$A <- from_triplets(big)
big$P <- diag(big$n_vars)
big$cones <- moreau_cones(psd = 12)
batch_size <- 2L
b_sparsity_pattern <- rep(FALSE, big$m)
solver <- make_sdp_batch_solver(big$P, big$A, big$cones, batch_size,
                                b_sparsity_pattern = b_sparsity_pattern)
bs <- matrix(0, big$m, batch_size)
batch_sol <- moreau_solve(solver, q = big$qs, b = bs)
for (i in seq_len(batch_size)) {
  ref <- single_solve(big$P, big$qs[, i], big$A, bs[, i], big$cones)
  expect_true(allclose(batch_sol$x[, i], ref$x, rtol = 1e-5, atol = 1e-4), info = i)
}

## --- TestBatchSDPBackward ---------------------------------------------------

## The gradient of the loss dx_bar' x + dz_bar' z + ds_bar' s of the first
## problem of a batch, by central differences. `solve_with` solves the batch
## with one entry of the data changed by `step`.
fd_first_problem <- function(count, solve_with, dx_bar, dz_bar, ds_bar) {
  fd <- numeric(count)
  for (j in seq_len(count)) {
    sol_p <- solve_with(j, EPS_FD)
    sol_m <- solve_with(j, -EPS_FD)
    fd[j] <- (sum(dx_bar * (sol_p$x[, 1] - sol_m$x[, 1])) +
                sum(dz_bar * (sol_p$z[, 1] - sol_m$z[, 1])) +
                sum(ds_bar * (sol_p$s[, 1] - sol_m$s[, 1]))) / (2 * EPS_FD)
  }
  fd
}

## @moreau test_sdp_batch.py::TestBatchSDPBackward::test_batch_sdp_backward_dq
d <- upstream_sdp_batch_data$test_batch_sdp_backward_dq
batch_size <- 2L
n <- 6L
m <- 6L
solver <- make_sdp_batch_solver(diag(n), diag(m), moreau_cones(psd = 3), batch_size,
                                enable_grad = TRUE)
b <- c(1, 0, 0, 1, 0, 1)
qs <- matrix(d$q, n, batch_size)
bs <- matrix(b, m, batch_size)
moreau_solve(solver, q = qs, b = bs)
ds_bar <- numeric(m)
grads <- moreau_backward(
  solver,
  dx = matrix(d$dx_bar, n, batch_size),
  dz = matrix(d$dz_bar, m, batch_size),
  ds = matrix(ds_bar, m, batch_size)
)
dq_analytic <- grads$dq[, 1]
dq_fd <- fd_first_problem(n, function(j, step) {
  qs_step <- qs
  qs_step[j, 1] <- qs_step[j, 1] + step
  moreau_solve(solver, q = qs_step, b = bs)
}, d$dx_bar, d$dz_bar, ds_bar)
expect_true(allclose(dq_analytic, dq_fd, rtol = 1e-5, atol = TOL_FD))

## @moreau test_sdp_batch.py::TestBatchSDPBackward::test_batch_sdp_backward_db
d <- upstream_sdp_batch_data$test_batch_sdp_backward_db
batch_size <- 2L
n <- 6L
m <- 6L
solver <- make_sdp_batch_solver(diag(n), diag(m), moreau_cones(psd = 3), batch_size,
                                enable_grad = TRUE)
b <- c(1, 0, 0, 1, 0, 1)
qs <- matrix(d$q, n, batch_size)
bs <- matrix(b, m, batch_size)
moreau_solve(solver, q = qs, b = bs)
ds_bar <- numeric(m)
grads <- moreau_backward(
  solver,
  dx = matrix(d$dx_bar, n, batch_size),
  dz = matrix(d$dz_bar, m, batch_size),
  ds = matrix(ds_bar, m, batch_size)
)
db_analytic <- grads$db[, 1]
db_fd <- fd_first_problem(m, function(j, step) {
  bs_step <- bs
  bs_step[j, 1] <- bs_step[j, 1] + step
  moreau_solve(solver, q = qs, b = bs_step)
}, d$dx_bar, d$dz_bar, ds_bar)
expect_true(allclose(db_analytic, db_fd, rtol = 1e-5, atol = TOL_FD))

## @moreau test_sdp_batch.py::TestBatchSDPBackward::test_batch_sdp_backward_dP
d <- upstream_sdp_batch_data$test_batch_sdp_backward_dP
batch_size <- 1L
n <- 6L
m <- 6L
P <- diag(n) * 2.0
A <- diag(m)
solver <- make_sdp_batch_solver(P, A, moreau_cones(psd = 3), batch_size,
                                enable_grad = TRUE)
pat <- moreau_pattern(solver)
P_data <- P[pat$P]
A_data <- A[pat$A]
b <- c(1, 0, 0, 1, 0, 1)
qs <- cbind(d$q)
bs <- cbind(b)
moreau_solve(solver, q = qs, b = bs)
ds_bar <- numeric(m)
grads <- moreau_backward(solver, dx = cbind(d$dx_bar), dz = cbind(d$dz_bar),
                         ds = cbind(ds_bar))
dP_analytic <- grads$dP_values[, 1]
dP_fd <- fd_first_problem(length(P_data), function(k, step) {
  P_step <- P_data
  P_step[k] <- P_step[k] + step
  moreau_setup(solver, P_values = P_step, A_values = A_data)
  moreau_solve(solver, q = qs, b = bs)
}, d$dx_bar, d$dz_bar, ds_bar)
expect_true(allclose(dP_analytic, dP_fd, rtol = 1e-5, atol = TOL_FD))

## --- TestChordalUnequalValuesInColumn --------------------------------------

## X(t, s) = [[1, t, 0, 0], [t, 1, 2t, 0], [0, 2t, 1, s], [0, 0, s, 1]] must
## be positive semidefinite, t = 0.3, maximize s. det X = 0.55 - 0.91 s^2, so
## the optimum is s = sqrt(55 / 91). The decomposition reorders rows within a
## column of A that holds unequal values; filling the values of A in the
## wrong order exchanges the coefficients of t and gives s = sqrt(55 / 64).
S_OPT <- sqrt(55 / 91)
uneq <- local({
  r2 <- sqrt(2)
  A <- matrix(0, 11, 2)
  b <- numeric(11)
  A[1, 1] <- 1.0        # zero cone: t = 0.3
  b[1] <- 0.3
  A[3, 1] <- -r2        # entry (1, 2) of X is t
  A[6, 1] <- -2 * r2    # entry (2, 3) of X is 2t
  A[10, 2] <- -r2       # entry (3, 4) of X is s
  b[c(2, 4, 7, 11)] <- 1.0  # the diagonal of X
  list(A = A, b = b, q = c(0, -1), cones = moreau_cones(zero = 1, psd = 4))
})

uneq_compiled <- function(chordal) {
  control <- moreau_control(
    device = "cpu", verbose = FALSE, enable_grad = TRUE,
    ipm = moreau_ipm_control(chordal_decomposition_enable = chordal)
  )
  solver <- moreau_compiled_solver(NULL, uneq$A, uneq$cones, batch_size = 1L,
                                   control = control, b_pattern = uneq$b != 0)
  moreau_setup(solver, P_values = numeric(0),
               A_values = uneq$A[moreau_pattern(solver)$A])
  sol <- moreau_solve(solver, q = cbind(uneq$q), b = cbind(uneq$b))
  list(solver = solver, x = as.vector(sol$x))
}

## @moreau test_sdp_batch.py::TestChordalUnequalValuesInColumn::test_solver_chordal_on_matches_optimum
sol <- moreau(NULL, uneq$q, uneq$A, uneq$b, uneq$cones,
              moreau_control(device = "cpu", verbose = FALSE))
expect_true(abs(sol$x[2] - S_OPT) < 1e-5)

## @moreau test_sdp_batch.py::TestChordalUnequalValuesInColumn::test_compiled_dA_chordal_on_matches_off
grads <- list()
for (chordal in c(TRUE, FALSE)) {
  res <- uneq_compiled(chordal)
  expect_true(abs(res$x[2] - S_OPT) < 1e-5, info = chordal)
  g <- moreau_backward(res$solver, dx = cbind(c(0, 1)))
  grads[[as.character(chordal)]] <- as.vector(g$dA_values)
}
expect_true(allclose(grads[["TRUE"]], grads[["FALSE"]], atol = 1e-4))

## --- TestChordalSingularDual -----------------------------------------------

## X is 4 by 4 with unit diagonal and X[3, 4] = 0; x holds the other five
## entries above the diagonal, and the objective is their sum. The cliques
## are {1, 2, 3} and {1, 2, 4}. The optimum is -2, and the optimal dual is
## the matrix with all entries 1/2, whose block for the separator {1, 2} is
## singular. The completion of the dual must still fill entry (3, 4) with
## 1/2.
sing <- local({
  ## The row of entry (i, j), i <= j, of the upper triangle taken column by
  ## column.
  row_of <- function(i, j) ((j - 1L) * j) %/% 2L + i
  edges <- rbind(c(1, 2), c(1, 3), c(2, 3), c(1, 4), c(2, 4))
  rows <- row_of(edges[, 1], edges[, 2])
  A <- matrix(0, 10, 5)
  A[cbind(rows, 1:5)] <- -sqrt(2)
  b <- numeric(10)
  b[row_of(1:4, 1:4)] <- 1.0
  list(A = A, b = b, q = rep(1, 5), cones = moreau_cones(psd = 4),
       row_3_4 = row_of(3L, 4L))
})

sing_solve <- function(chordal) {
  control <- moreau_control(
    device = "cpu", verbose = FALSE,
    ipm = moreau_ipm_control(chordal_decomposition_enable = chordal)
  )
  sol <- moreau(NULL, sing$q, sing$A, sing$b, sing$cones, control)
  list(obj = sum(sing$q * sol$x), z = sol$z)
}

## @moreau test_sdp_batch.py::TestChordalSingularDual::test_solver_chordal_on_completes_dual
on <- sing_solve(TRUE)
expect_true(abs(on$obj + 2.0) < 1e-6)
expect_true(abs(on$z[sing$row_3_4] - sqrt(2) / 2) < 1e-6)
off <- sing_solve(FALSE)
expect_true(allclose(on$z, off$z, atol = 1e-6))
