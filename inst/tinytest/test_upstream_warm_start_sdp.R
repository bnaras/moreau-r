## Port of Moreau's packages/moreau/tests/python/test_warm_start_sdp.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Warm starts of problems with positive semidefinite cones, for the batch
## solver and for the single solver. The tests that take a device run on the
## CPU.
##
## The right-hand sides that the Python file draws from numpy's random number
## generator are in upstream_warm_start_sdp_data.R, written by
## dev/ref_upstream_warm_start_sdp.py.
##
## Differences of the interface, not of the tests:
## - The Python solver is made from sparsity patterns and here from matrices,
##   whose entries give the pattern; a batch is one problem per row there and
##   one per column here.
## - Python turns a solution into a warm start object with to_warm_start().
##   Here the solution itself is the warm start. The Python assertions on the
##   class of that object have no counterpart; those on its sizes are made on
##   the solution.
##
## Not ported: test_warm_start_sdp_cpu_gpu_parity,
## test_warm_start_sdp_cpu_gpu_parity_batched,
## test_warm_start_sdp_cpu_gpu_parity_mixed_cones and
## test_warm_start_sdp_cpu_gpu_parity_multi_psd: they need CUDA.

source("upstream_helpers.R", local = TRUE)
source("upstream_warm_start_sdp_data.R", local = TRUE)
wd <- upstream_warm_start_sdp_data

## A matrix with ones at the entries of a sparsity pattern in compressed
## sparse row form (indices counted from 0, as in the Python file).
pattern_matrix <- function(nrow, ncol, row_offsets, col_indices) {
  M <- matrix(0, nrow, ncol)
  M[cbind(rep(seq_len(nrow), diff(row_offsets)), col_indices + 1L)] <- 1
  M
}

## minimize x' P x / 2 + q' x  s.t.  x + s = b, s a 3 by 3 semidefinite
## matrix (6 rows), with P = 2 I.
sdp_problem <- list(
  n = 6L, m = 6L,
  P_row_offsets = c(0, 1, 2, 3, 4, 5, 6),
  P_col_indices = c(0, 1, 2, 3, 4, 5),
  P_values = c(2, 2, 2, 2, 2, 2),
  A_row_offsets = c(0, 1, 2, 3, 4, 5, 6),
  A_col_indices = c(0, 1, 2, 3, 4, 5),
  A_values = c(1, 1, 1, 1, 1, 1),
  cones = moreau_cones(psd = 3)
)

## One equality row and a 2 by 2 semidefinite cone (3 rows); 2 variables. The
## pattern of A has three entries whose value is zero.
mixed_sdp_problem <- list(
  n = 2L, m = 4L,
  P_row_offsets = c(0, 1, 2),
  P_col_indices = c(0, 1),
  P_values = c(2, 2),
  A_row_offsets = c(0, 2, 4, 5, 6),
  A_col_indices = c(0, 1, 0, 1, 0, 1),
  A_values = c(1, 1, 1, 0, 0, 0),
  cones = moreau_cones(zero = 1, psd = 2)
)

## Two semidefinite cones, 2 by 2 (3 rows) and 3 by 3 (6 rows).
multi_psd_problem <- list(
  n = 9L, m = 9L,
  P_row_offsets = 0:9,
  P_col_indices = 0:8,
  P_values = rep(2, 9),
  A_row_offsets = 0:9,
  A_col_indices = 0:8,
  A_values = rep(1, 9),
  cones = moreau_cones(psd = c(2, 3))
)

## A compiled solver for the problem, with the values of P and A set.
make_solver <- function(prob, batch_size = 1L) {
  control <- moreau_control(
    device = "cpu", verbose = FALSE,
    ipm = moreau_ipm_control(direct_solve_method = "qdldl")
  )
  solver <- moreau_compiled_solver(
    P = pattern_matrix(prob$n, prob$n, prob$P_row_offsets, prob$P_col_indices),
    A = pattern_matrix(prob$m, prob$n, prob$A_row_offsets, prob$A_col_indices),
    cones = prob$cones, batch_size = batch_size, control = control
  )
  moreau_setup(solver, P_values = prob$P_values, A_values = prob$A_values)
  solver
}

## --- Batch solver ---------------------------------------------------------------

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_fewer_iterations
prob <- sdp_problem
b <- wd$sdp_b_3_seed_42
q <- matrix(0, prob$n, 1)
bs <- cbind(b)
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q = q, b = bs)
expect_identical(sol_cold$status[1], "Solved")
iters_cold <- sol_cold$iterations[1]
## The warm-started solve, with its warnings recorded.
solver_warm <- make_solver(prob)
w <- character(0)
sol_warm <- withCallingHandlers(
  moreau_solve(solver_warm, q = q, b = bs, warm_start = sol_cold),
  warning = function(cond) {
    w <<- c(w, conditionMessage(cond))
    invokeRestart("muffleWarning")
  }
)
expect_identical(sol_warm$status[1], "Solved")
iters_warm <- sol_warm$iterations[1]
## The solve must not have been repeated without the warm start, which
## gives a warning.
expect_identical(length(w), 0L, info = paste(w, collapse = "; "))
expect_true(iters_warm < iters_cold)
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_auto_retry_correct
prob <- sdp_problem
b <- wd$sdp_b_3_seed_42
q <- matrix(0, prob$n, 1)
bs <- cbind(b)
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q = q, b = bs)
expect_identical(sol_cold$status[1], "Solved")
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q = q, b = bs, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_perturbed_problem
## Problem 2 is problem 1 with b perturbed; it starts from the solution of
## problem 1.
prob <- sdp_problem
b1 <- wd$sdp_b_3_seed_42
b2 <- wd$test_warm_start_sdp_perturbed_problem$b2
q <- matrix(0, prob$n, 1)
solver1 <- make_solver(prob)
sol1 <- moreau_solve(solver1, q = q, b = cbind(b1))
expect_identical(sol1$status[1], "Solved")
solver2_cold <- make_solver(prob)
sol2_cold <- moreau_solve(solver2_cold, q = q, b = cbind(b2))
expect_identical(sol2_cold$status[1], "Solved")
solver2_warm <- make_solver(prob)
sol2_warm <- moreau_solve(solver2_warm, q = q, b = cbind(b2), warm_start = sol1)
expect_identical(sol2_warm$status[1], "Solved")
expect_true(allclose(sol2_warm$x, sol2_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_mixed_cones
prob <- mixed_sdp_problem
q <- cbind(c(0.5, -0.5))
b <- cbind(c(1, 2, 0, 2))
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q = q, b = b)
expect_identical(sol_cold$status[1], "Solved")
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q = q, b = b, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_multiple_psd_cones
prob <- multi_psd_problem
b <- c(wd$sdp_b_2_seed_10, wd$sdp_b_3_seed_11)
q <- matrix(0, prob$n, 1)
bs <- cbind(b)
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q = q, b = bs)
expect_identical(sol_cold$status[1], "Solved")
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q = q, b = bs, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_bad_point_still_converges
## A warm start that is far from the solution.
prob <- sdp_problem
b <- wd$sdp_b_3_seed_42
q <- matrix(0, prob$n, 1)
bs <- cbind(b)
solver_ref <- make_solver(prob)
sol_ref <- moreau_solve(solver_ref, q = q, b = bs)
expect_identical(sol_ref$status[1], "Solved")
ws <- list(
  x = matrix(1, prob$n, 1) * 0.1,
  z = matrix(1, prob$m, 1),
  s = matrix(1, prob$m, 1)
)
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q = q, b = bs, warm_start = ws)
expect_true(sol_warm$status[1] %in% c("Solved", "AlmostSolved"))
expect_true(allclose(sol_warm$x, sol_ref$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_warm_start_sdp_batched
## Each problem of the batch starts from its own solution.
prob <- sdp_problem
batch_size <- 3L
bs <- cbind(wd$sdp_b_3_seed_42, wd$sdp_b_3_seed_43, wd$sdp_b_3_seed_44)
qs <- matrix(0, prob$n, batch_size)
solver_cold <- make_solver(prob, batch_size = batch_size)
sol_cold <- moreau_solve(solver_cold, q = qs, b = bs)
expect_true(all(sol_cold$status == "Solved"))
## The warm start holds one point per problem.
expect_identical(ncol(sol_cold$x), batch_size)
solver_warm <- make_solver(prob, batch_size = batch_size)
sol_warm <- moreau_solve(solver_warm, q = qs, b = bs, warm_start = sol_cold)
expect_true(all(sol_warm$status == "Solved"))
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## --- Single solver --------------------------------------------------------------

## @moreau test_warm_start_sdp.py::test_solver_warm_start_sdp_correct
n <- 6L
m <- 6L
P <- diag(n) * 2.0
A <- diag(m)
b <- wd$sdp_b_3_seed_42
q <- numeric(n)
cones <- moreau_cones(psd = 3)
control <- moreau_control(
  device = "cpu", ipm = moreau_ipm_control(tol_gap_abs = 1e-9, tol_feas = 1e-9)
)
solver_cold <- moreau_solver(P, q, A, b, cones, control)
sol_cold <- moreau_solve(solver_cold)
expect_identical(sol_cold$status, "Solved")
solver_warm <- moreau_solver(P, q, A, b, cones, control)
sol_warm <- moreau_solve(solver_warm, warm_start = sol_cold)
expect_identical(sol_warm$status, "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_sdp.py::test_solver_warm_start_sdp_to_warm_start_types
## The sizes of the warm start that a solution gives.
n <- 3L
m <- 3L
P <- diag(n) * 2.0
A <- diag(m)
b <- wd$sdp_b_2_seed_42
q <- numeric(n)
cones <- moreau_cones(psd = 2)
solver <- moreau_solver(P, q, A, b, cones, moreau_control(device = "cpu"))
sol <- moreau_solve(solver)
expect_identical(length(sol$x), n)
expect_identical(length(sol$z), m)
expect_identical(length(sol$s), m)
