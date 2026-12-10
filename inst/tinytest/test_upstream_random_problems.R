## Port of Moreau's packages/moreau/tests/python/test_random_problems.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## That file tests moreau.testing, the generator of random feasible problems
## of Moreau's Python package, and solves what it generates. This package has
## no such generator. dev/ref_upstream_random_problems.py generates the same
## problems once and writes them to upstream_random_problems_data.R; the
## tests that solve a generated problem are ported, and their assertions on
## the generated problem are made on those data.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.
##
## Not ported, because they test the generator of the Python package only:
## - TestSampleConeInterior (6 tests) and TestSampleDualConeInterior (3
##   tests): the sampling of points inside a cone and inside its dual.
## - TestRandomConeProgram::test_reproducibility: the same seed gives the
##   same problem.
## - TestRandomBatch::test_shared_pattern: the problems of a batch share
##   their sparsity patterns and differ in their values.

source("upstream_helpers.R", local = TRUE)
source("upstream_random_problems_data.R", local = TRUE)
DATA <- upstream_random_problems_data

## The matrix with the given compressed sparse row form: dimensions dim, row
## offsets p and column indices j (both from 0), and values x.
csr_dense <- function(csr, x = csr$x) {
  M <- matrix(0, csr$dim[1], csr$dim[2])
  M[cbind(rep(seq_len(csr$dim[1]), diff(csr$p)), csr$j + 1L)] <- x
  M
}

## A problem of moreau.testing.random_cone_program().
random_program <- function(name) {
  d <- DATA$random[[name]]
  c(list(P = csr_dense(d$P), A = csr_dense(d$A)), d[setdiff(names(d), c("P", "A"))])
}

## A batch of moreau.testing.random_batch(), solved as the upstream tests do:
## the compiled solver gets the patterns of the first problem, then the
## values of P and A and q and b of every problem.
solve_random_batch <- function(name, n, m, cones, batch_size) {
  d <- DATA$batch[[name]]
  stopifnot(identical(d$P$dim, c(n, n)), identical(d$A$dim, c(m, n)),
            ncol(d$q) == batch_size)
  solver <- moreau_compiled_solver(
    P = csr_dense(d$P, d$P_values[, 1]),
    A = csr_dense(d$A, d$A_values[, 1]),
    cones = cones, batch_size = batch_size
  )
  ## The values of the data file are in the order of these patterns.
  pattern <- moreau_pattern(solver)
  stopifnot(identical(unname(pattern$P[, "col"]) - 1L, d$P$j),
            identical(unname(pattern$A[, "col"]) - 1L, d$A$j))
  moreau_setup(solver, d$P_values, d$A_values)
  moreau_solve(solver, d$q, d$b)
}

## ---------------------------------------------------------------------------
## Random problems
## ---------------------------------------------------------------------------

## @moreau test_random_problems.py::TestRandomConeProgram::test_basic_qp
cones <- moreau_cones(zero = 2, nonneg = 5)
prob <- random_program("test_basic_qp")
expect_identical(dim(prob$P), c(10L, 10L))
expect_identical(dim(prob$A), c(7L, 10L))
expect_identical(length(prob$q), 10L)
expect_identical(length(prob$b), 7L)
expect_identical(length(prob$x_feas), 10L)
expect_identical(length(prob$s_feas), 7L)
## The generated point is feasible: b = A x_feas + s_feas.
expect_true(allclose(drop(prob$A %*% prob$x_feas) + prob$s_feas, prob$b, rtol = 1e-10))
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_random_problems.py::TestRandomConeProgram::test_with_soc
cones <- moreau_cones(zero = 1, nonneg = 2, soc = c(3, 3))
prob <- random_program("test_with_soc")
expected_m <- 1L + 2L + 6L
expect_identical(dim(prob$A), c(expected_m, 8L))
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_random_problems.py::TestRandomConeProgram::test_with_exp_cones
cones <- moreau_cones(zero = 1, exp = 2)
prob <- random_program("test_with_exp_cones")
expected_m <- 1L + 6L
expect_identical(dim(prob$A), c(expected_m, 6L))
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## @moreau test_random_problems.py::TestRandomConeProgram::test_with_power_cones
cones <- moreau_cones(zero = 1, power = c(0.3, 0.7))
prob <- random_program("test_with_power_cones")
expected_m <- 1L + 6L
expect_identical(dim(prob$A), c(expected_m, 6L))
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## ---------------------------------------------------------------------------
## A random problem with given sparsity patterns
## ---------------------------------------------------------------------------

## @moreau test_random_problems.py::TestRandomConeProgramWithPattern::test_respects_pattern
cones <- moreau_cones(zero = 1, nonneg = 2)
n <- 4L
m <- 3L
## The patterns asked for: a diagonal P, and a sparse A.
A_row_offsets <- c(0L, 2L, 3L, 4L)
A_col_indices <- c(0L, 1L, 2L, 3L)
prob <- random_program("test_respects_pattern")
expect_identical(dim(prob$P), c(n, n))
expect_identical(dim(prob$A), c(m, n))
expect_identical(DATA$random$test_respects_pattern$A$p, A_row_offsets)
expect_identical(DATA$random$test_respects_pattern$A$j, A_col_indices)
sol <- moreau(prob$P, prob$q, prob$A, prob$b, cones)
expect_true(sol$status %in% c("Solved", "AlmostSolved"))

## ---------------------------------------------------------------------------
## Batches of random problems
## ---------------------------------------------------------------------------

## @moreau test_random_problems.py::TestRandomBatch::test_batch_solve
cones <- moreau_cones(zero = 1, nonneg = 3)
sol <- solve_random_batch("test_batch_solve", n = 6L, m = 4L, cones, batch_size = 4L)
for (i in seq_along(sol$status)) {
  expect_true(sol$status[i] %in% c("Solved", "AlmostSolved"), info = i)
}

## @moreau test_random_problems.py::TestMixedConesBatched::test_soc_batch
cones <- moreau_cones(zero = 1, nonneg = 2, soc = 3)
m <- moreau:::cones_num_rows(cones)  # cones.total_constraints() upstream: 6
sol <- solve_random_batch("test_soc_batch", n = 5L, m = m, cones, batch_size = 3L)
for (i in seq_along(sol$status)) {
  expect_true(sol$status[i] %in% c("Solved", "AlmostSolved"), info = i)
}
