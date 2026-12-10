## Port of Moreau's packages/moreau/tests/python/test_caching.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances.
## Differences of the interface, not of the tests: the Python compiled solver
## is made from sparsity patterns and here from matrices, whose entries give
## the pattern; a batch is one problem per row there and one per column here;
## and the status is read from the solution, not from solver.info.
##
## Not ported:
## - TestGradientCaching::test_backward_after_single_solve,
##   TestGradientCaching::test_backward_after_repeated_solves and
##   TestBatchCaching::test_batch_backward_caching: tests of the torch
##   interface.
## - TestCompiledSolverCaching::test_repeated_solves_reuse_setup: it wraps the
##   Python backend object (solver._impl) in a mock to count its setup and
##   solve calls. It is adapted in test_upstream_backend_mock.R, with a mock
##   of this package's backend object.

source("upstream_helpers.R", local = TRUE)

## minimize x' P x / 2 + q' x  s.t.  x >= 0, with P = 2 I, A = -I, b = 0 and
## q = -1: the solution is x = 0.5.
n <- 5L
m <- 5L
P_val <- rep(2, n)
A_val <- rep(-1, m)
P <- diag(P_val)
A <- diag(A_val)
q <- rep(-1, n)
b <- rep(0, m)
cones <- moreau_cones(nonneg = m)

## @moreau test_caching.py::TestSingleProblemCaching::test_repeated_solve_same_pa_reuses_equilibration
settings <- moreau_control(device = "cpu", verbose = FALSE)
solver <- moreau_solver(P, q, A, b, cones, settings)
result1 <- moreau_solve(solver)
expect_identical(result1$status, "Solved")
## Other q and b with the same P and A
q2 <- q * 2
b2 <- b * 2
solver2 <- moreau_solver(P, q2, A, b2, cones, settings)
result2 <- moreau_solve(solver2)
expect_identical(result2$status, "Solved")
## The first q and b again
solver3 <- moreau_solver(P, q, A, b, cones, settings)
result3 <- moreau_solve(solver3)
expect_identical(result3$status, "Solved")
expect_true(allclose(result1$x, result3$x, rtol = 1e-6))

## @moreau test_caching.py::TestSingleProblemCaching::test_setup_with_new_pa_recomputes_equilibration
settings <- moreau_control(device = "cpu", verbose = FALSE)
solver1 <- moreau_solver(P, q, A, b, cones, settings)
result1 <- moreau_solve(solver1)
expect_identical(result1$status, "Solved")
## Other values of P
P_new <- diag(P_val * 2)
solver2 <- moreau_solver(P_new, q, A, b, cones, settings)
result2 <- moreau_solve(solver2)
expect_identical(result2$status, "Solved")
expect_false(allclose(result1$x, result2$x, rtol = 1e-3, atol = 1e-8))

## @moreau test_caching.py::TestSingleProblemCaching::test_caching_across_many_solves
settings <- moreau_control(device = "cpu", verbose = FALSE)
solutions <- list()
for (i in 0:9) {
  qi <- q * (1 + i * 0.1)
  solver <- moreau_solver(P, qi, A, b, cones, settings)
  result <- moreau_solve(solver)
  expect_identical(result$status, "Solved", info = i)
  solutions[[i + 1L]] <- result$x
}
## Another q gives another solution.
for (i in 2:10) {
  expect_false(allclose(solutions[[1]], solutions[[i]], rtol = 1e-3, atol = 1e-8), info = i)
}

## @moreau test_caching.py::TestBatchCaching::test_batch_shared_pa_caching
batch_size <- 4L
settings <- moreau_control(device = "cpu", verbose = FALSE)
solver <- moreau_compiled_solver(P, A, cones, batch_size = batch_size, control = settings)
## One vector of values of P and of A for all problems of the batch
moreau_setup(solver, P_val, A_val)
q_batch <- matrix(q, n, batch_size)
b_batch <- matrix(b, m, batch_size)
for (i in seq_len(batch_size)) {
  q_batch[, i] <- q_batch[, i] * (1 + (i - 1) * 0.1)
}
result1 <- moreau_solve(solver, q_batch, b_batch)
expect_identical(length(result1$status), batch_size)
expect_true(all(result1$status == "Solved"))
## The batch again with another q
result2 <- moreau_solve(solver, q_batch * 2, b_batch)
expect_true(all(result2$status == "Solved"))
