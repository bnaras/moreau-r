## Port of Moreau's packages/moreau/tests/python/test_lazy_init.py (tag
## v0.5.0, Apache License 2.0): the same problems and assertions.
## Differences of the interface, not of the tests: the Python compiled solver
## is made from sparsity patterns and here from matrices, whose entries give
## the pattern; a batch is one problem per row there and one per column here;
## and the status is read from the solution, not from solver.info.
##
## Not ported: the three tests of TestTorchDynamicBatch, which test the torch
## interface.

source("upstream_helpers.R", local = TRUE)

## --- Solver for one problem ---------------------------------------------------

simple_qp <- list(
  n = 2L,
  m = 3L,
  P = diag(c(1, 1)),
  q = c(2, 1),
  A = rbind(
    c(1, 1),  # equality
    c(1, 0),  # inequality
    c(0, 1)   # inequality
  ),
  b = c(1, 2, 2),
  cones = moreau_cones(zero = 1, nonneg = 2)
)

## @moreau test_lazy_init.py::TestSolverSingleProblem::test_solver_single_problem
p <- simple_qp
settings <- moreau_control(verbose = FALSE)
solver <- moreau_solver(p$P, p$q, p$A, p$b, p$cones, settings)
result <- moreau_solve(solver)
## The solution of one problem is a vector.
expect_null(dim(result$x))
expect_identical(length(result$x), p$n)
expect_true(result$status %in% c("Solved", "AlmostSolved"))

## @moreau test_lazy_init.py::TestSolverSingleProblem::test_solver_eager_init
p <- simple_qp
settings <- moreau_control(device = "cpu", verbose = FALSE)
solver <- moreau_solver(p$P, p$q, p$A, p$b, p$cones, settings)
expect_identical(solver$n, p$n)
expect_identical(solver$m, p$m)
expect_identical(solver$control$device, "cpu")

## --- Compiled solver ------------------------------------------------------------

problem_structure <- list(
  n = 2L,
  m = 3L,
  P = diag(2),
  A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  cones = moreau_cones(zero = 1, nonneg = 2),
  nnzP = 2L,
  nnzA = 4L
)

## @moreau test_lazy_init.py::TestCompiledSolverMultipleProblems::test_compiled_solver_multiple_problems
p <- problem_structure
batch_size <- 4L
solver <- moreau_compiled_solver(
  p$P, p$A, p$cones, batch_size = batch_size,
  control = moreau_control(verbose = FALSE)
)
P_values <- matrix(1, p$nnzP, batch_size)
A_values <- matrix(1, p$nnzA, batch_size)
q <- matrix(2, p$n, batch_size)
b <- matrix(1, p$m, batch_size)
moreau_setup(solver, P_values = P_values, A_values = A_values)
result <- moreau_solve(solver, q = q, b = b)
## The solution of a batch is a matrix.
expect_identical(dim(result$x), c(p$n, batch_size))

## @moreau test_lazy_init.py::TestCompiledSolverMultipleProblems::test_compiled_solver_dimensions
p <- problem_structure
batch_size <- 4L
solver <- moreau_compiled_solver(
  p$P, p$A, p$cones, batch_size = batch_size,
  control = moreau_control(verbose = FALSE)
)
expect_identical(solver$n, p$n)
expect_identical(solver$m, p$m)
