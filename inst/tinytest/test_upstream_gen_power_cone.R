## Port of Moreau's packages/moreau/tests/python/test_gen_power_cone.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The generalized power cone: (p, w) with prod(p_i^alpha_i) >= ||w||_2 and
## p >= 0, where the alpha_i are positive and sum to 1.
##
## That file draws its problems from numpy's random number generator.
## dev/ref_upstream_gen_power_cone.py draws the same numbers once and writes
## them to upstream_gen_power_cone_data.R.
##
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here.
## Tests that upstream runs on every device are run on the CPU.
##
## Not ported:
## - TestGenPowerConeGradcheck (6 tests) and TestGenPowerConeHighDimGradcheck
##   (4 tests): they differentiate through Moreau's PyTorch interface
##   (torch.autograd).
## - TestGenPowerConeCpuGpuParity (5 tests), TestGenPowerConeGpuGradients
##   (2 tests) and TestGenPowerConeBatchParity (1 test): they need CUDA.

source("upstream_helpers.R", local = TRUE)
source("upstream_gen_power_cone_data.R", local = TRUE)
DATA <- upstream_gen_power_cone_data

## The matrix with the given compressed sparse row form: dimensions dim, row
## offsets p and column indices j (both from 0), and values x.
csr_dense <- function(csr, x = csr$x) {
  M <- matrix(0, csr$dim[1], csr$dim[2])
  M[cbind(rep(seq_len(csr$dim[1]), diff(csr$p)), csr$j + 1L)] <- x
  M
}

genpow <- function(alpha, dim2) {
  list(alpha = alpha, dim2 = dim2)
}

## _make_genpow_problem() of the upstream file: a small quadratic program
## with one generalized power cone and one nonnegative row,
##   minimize x' P x / 2 + q' x  s.t.  -x + s[1:n] = 0,  -sum(x) + s[n + 1] = -5
## with P diagonal and n = length(alphas) + dim2. P and q are random.
make_genpow_problem <- function(name, alphas, dim2) {
  d <- DATA$genpow[[name]]
  n <- length(alphas) + dim2
  stopifnot(length(d$q) == n, length(d$P_values) == n)
  list(
    n = n, m = n + 1L,
    P = diag(d$P_values, nrow = n), P_values = d$P_values,
    A = rbind(-diag(n), rep(-1, n)), A_values = rep(-1, 2 * n),
    cones = moreau_cones(nonneg = 1, gen_power = list(genpow(alphas, dim2))),
    q = d$q, b = c(numeric(n), -5)
  )
}

## _make_compiled_solver() of the upstream file.
make_compiled_solver <- function(prob, batch_size = 1L) {
  solver <- moreau_compiled_solver(
    P = prob$P, A = prob$A, cones = prob$cones, batch_size = batch_size,
    control = moreau_control(device = "cpu")
  )
  moreau_setup(solver, P_values = prob$P_values, A_values = prob$A_values)
  solver
}

## A problem of moreau.testing.random_cone_program().
random_program <- function(name, n, cones) {
  d <- DATA$random[[name]]
  stopifnot(length(d$q) == n)
  list(P = csr_dense(d$P), q = d$q, A = csr_dense(d$A), b = d$b, cones = cones)
}

solve_random <- function(prob) {
  moreau(prob$P, prob$q, prob$A, prob$b, prob$cones, moreau_control(device = "cpu"))
}

## A batch of moreau.testing.random_batch(), solved as the upstream tests do:
## the compiled solver gets the patterns of the first problem, then the
## values of P and A and q and b of every problem.
solve_random_batch <- function(name, n, cones, batch_size) {
  d <- DATA$batch[[name]]
  m <- moreau:::cones_num_rows(cones)  # cones.total_constraints() upstream
  stopifnot(identical(d$P$dim, c(n, n)), identical(d$A$dim, c(m, n)))
  keep <- seq_len(batch_size)
  solver <- moreau_compiled_solver(
    P = csr_dense(d$P, d$P_values[, 1]),
    A = csr_dense(d$A, d$A_values[, 1]),
    cones = cones, batch_size = batch_size,
    control = moreau_control(device = "cpu")
  )
  ## The values of the data file are in the order of these patterns.
  pattern <- moreau_pattern(solver)
  stopifnot(identical(unname(pattern$P[, "col"]) - 1L, d$P$j),
            identical(unname(pattern$A[, "col"]) - 1L, d$A$j))
  moreau_setup(solver, d$P_values[, keep, drop = FALSE], d$A_values[, keep, drop = FALSE])
  moreau_solve(solver, d$q[, keep, drop = FALSE], d$b[, keep, drop = FALSE])
}

## ---------------------------------------------------------------------------
## Forward solve
## ---------------------------------------------------------------------------

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_basic_genpow_alpha_03_07
prob <- make_genpow_problem("alpha_03_07", c(0.3, 0.7), dim2 = 2)
solver <- make_compiled_solver(prob)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_basic_genpow_alpha_05_05
## With dim2 = 1 this is the three-dimensional power cone.
prob <- make_genpow_problem("alpha_05_05", c(0.5, 0.5), dim2 = 1)
solver <- make_compiled_solver(prob)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_three_alphas
prob <- make_genpow_problem("three_alphas", c(0.2, 0.3, 0.5), dim2 = 2)
solver <- make_compiled_solver(prob)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_four_alphas
prob <- make_genpow_problem("four_alphas", c(0.1, 0.2, 0.3, 0.4), dim2 = 3)
solver <- make_compiled_solver(prob)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_single_alpha
prob <- make_genpow_problem("single_alpha", 1.0, dim2 = 1)
solver <- make_compiled_solver(prob)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_random_program
cones <- moreau_cones(gen_power = list(genpow(c(0.3, 0.7), 2)))
sol <- solve_random(random_program("test_genpow_random_program", n = 6, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_random_three_alphas
cones <- moreau_cones(gen_power = list(genpow(c(0.2, 0.3, 0.5), 2)))
sol <- solve_random(random_program("test_genpow_random_three_alphas", n = 8, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_multiple_seeds
for (seed in c(1, 42, 100, 200, 300)) {
  cones <- moreau_cones(gen_power = list(genpow(c(0.4, 0.6), 2)))
  name <- sprintf("test_genpow_multiple_seeds_%d", seed)
  sol <- solve_random(random_program(name, n = 6, cones))
  expect_true(solved_or_almost(sol$status), info = seed)
}

## @moreau test_gen_power_cone.py::TestGenPowerConeForwardSolve::test_genpow_high_dim_64
## 40 exponents and dim2 = 24: a cone of dimension 64.
prob <- make_genpow_problem("high_dim_64", rep(1 / 40, 40), dim2 = 24)
solver <- moreau_compiled_solver(
  P = prob$P, A = prob$A, cones = prob$cones, batch_size = 1L,
  control = moreau_control(device = "cpu", max_iter = 500)
)
moreau_setup(solver, P_values = prob$P_values, A_values = prob$A_values)
sol <- moreau_solve(solver, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol$status[1]))

## ---------------------------------------------------------------------------
## Several generalized power cones in one problem
## ---------------------------------------------------------------------------

## @moreau test_gen_power_cone.py::TestGenPowerConeMultiple::test_two_genpow_cones
cones <- moreau_cones(
  gen_power = list(genpow(c(0.3, 0.7), 2), genpow(c(0.5, 0.5), 2))
)
sol <- solve_random(random_program("test_two_genpow_cones", n = 10, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeMultiple::test_two_genpow_different_dims
cones <- moreau_cones(
  gen_power = list(
    genpow(c(0.3, 0.7), 1),      # dimension 3
    genpow(c(0.2, 0.3, 0.5), 2)  # dimension 5
  )
)
sol <- solve_random(random_program("test_two_genpow_different_dims", n = 10, cones))
expect_true(solved_or_almost(sol$status))

## ---------------------------------------------------------------------------
## Generalized power cones with other cones
## ---------------------------------------------------------------------------

## @moreau test_gen_power_cone.py::TestGenPowerConeMixed::test_genpow_with_nonneg
cones <- moreau_cones(nonneg = 3, gen_power = list(genpow(c(0.3, 0.7), 2)))
sol <- solve_random(random_program("test_genpow_with_nonneg", n = 8, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeMixed::test_genpow_with_zero_nonneg
cones <- moreau_cones(zero = 2, nonneg = 3, gen_power = list(genpow(c(0.4, 0.6), 1)))
sol <- solve_random(random_program("test_genpow_with_zero_nonneg", n = 10, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeMixed::test_genpow_with_soc
cones <- moreau_cones(soc = 3, gen_power = list(genpow(c(0.3, 0.7), 2)))
sol <- solve_random(random_program("test_genpow_with_soc", n = 10, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeMixed::test_genpow_with_power
cones <- moreau_cones(power = 0.5, gen_power = list(genpow(c(0.3, 0.7), 2)))
sol <- solve_random(random_program("test_genpow_with_power", n = 8, cones))
expect_true(solved_or_almost(sol$status))

## @moreau test_gen_power_cone.py::TestGenPowerConeMixed::test_genpow_all_cone_types
cones <- moreau_cones(
  zero = 1, nonneg = 2, soc = 3, exp = 1, power = 0.5,
  gen_power = list(genpow(c(0.3, 0.7), 1))
)
sol <- solve_random(random_program("test_genpow_all_cone_types", n = 15, cones))
expect_true(solved_or_almost(sol$status))

## ---------------------------------------------------------------------------
## Batches
## ---------------------------------------------------------------------------

## @moreau test_gen_power_cone.py::TestGenPowerConeBatched::test_batched_genpow
## The batch of a smaller size is the first problems of the batch of 4.
for (batch_size in c(1L, 2L, 4L)) {
  cones <- moreau_cones(gen_power = list(genpow(c(0.3, 0.7), 2)))
  sol <- solve_random_batch("test_batched_genpow", n = 6L, cones, batch_size)
  for (i in seq_len(batch_size)) {
    expect_true(solved_or_almost(sol$status[i]),
                info = sprintf("batch size %d, problem %d", batch_size, i))
  }
}

## @moreau test_gen_power_cone.py::TestGenPowerConeBatched::test_batched_genpow_mixed
cones <- moreau_cones(nonneg = 2, gen_power = list(genpow(c(0.4, 0.6), 1)))
batch_size <- 3L
sol <- solve_random_batch("test_batched_genpow_mixed", n = 6L, cones, batch_size)
for (i in seq_len(batch_size)) {
  expect_true(solved_or_almost(sol$status[i]), info = i)
}

## ---------------------------------------------------------------------------
## Warm start
## ---------------------------------------------------------------------------

## @moreau test_gen_power_cone.py::TestGenPowerConeWarmStart::test_warm_start_solution_correct
prob <- make_genpow_problem("alpha_03_07", c(0.3, 0.7), dim2 = 2)
q <- cbind(prob$q)
b <- cbind(prob$b)
solver_cold <- make_compiled_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_true(solved_or_almost(sol_cold$status[1]))
solver_warm <- make_compiled_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = sol_cold)
expect_true(solved_or_almost(sol_warm$status[1]))
## Both end within the stopping tolerance of the solution, about 1e-5 apart.
expect_true(allclose(sol_warm$x, sol_cold$x, rtol = 1e-4, atol = 1e-4))

## @moreau test_gen_power_cone.py::TestGenPowerConeWarmStart::test_warm_start_perturbed_q
## A warm start from the solution of a problem with a nearby q.
prob <- make_genpow_problem("alpha_03_07", c(0.3, 0.7), dim2 = 2)
q1 <- cbind(prob$q)
q2 <- cbind(prob$q + c(0.1, -0.1, 0.05, 0.0))
b <- cbind(prob$b)
solver1 <- make_compiled_solver(prob)
sol1 <- moreau_solve(solver1, q1, b)
expect_true(solved_or_almost(sol1$status[1]))
solver2_warm <- make_compiled_solver(prob)
sol2_warm <- moreau_solve(solver2_warm, q2, b, warm_start = sol1)
expect_true(solved_or_almost(sol2_warm$status[1]))
solver2_cold <- make_compiled_solver(prob)
sol2_cold <- moreau_solve(solver2_cold, q2, b)
expect_true(solved_or_almost(sol2_cold$status[1]))
expect_true(allclose(sol2_warm$x, sol2_cold$x, rtol = 1e-4, atol = 1e-4))

## @moreau test_gen_power_cone.py::TestGenPowerConeWarmStart::test_warm_start_random_genpow
cones <- moreau_cones(nonneg = 2, gen_power = list(genpow(c(0.4, 0.6), 2)))
prob <- random_program("test_warm_start_random_genpow", n = 6, cones)
compiled_random <- function(prob) {
  solver <- moreau_compiled_solver(
    P = prob$P, A = prob$A, cones = prob$cones, batch_size = 1L,
    control = moreau_control(device = "cpu")
  )
  pattern <- moreau_pattern(solver)
  moreau_setup(solver, prob$P[pattern$P], prob$A[pattern$A])
  solver
}
solver_cold <- compiled_random(prob)
sol_cold <- moreau_solve(solver_cold, cbind(prob$q), cbind(prob$b))
expect_true(solved_or_almost(sol_cold$status[1]))
solver_warm <- compiled_random(prob)
sol_warm <- moreau_solve(solver_warm, cbind(prob$q), cbind(prob$b), warm_start = sol_cold)
expect_true(solved_or_almost(sol_warm$status[1]))
expect_true(allclose(sol_warm$x, sol_cold$x, rtol = 1e-4, atol = 1e-4))

## ---------------------------------------------------------------------------
## Invalid cone parameters are rejected
## ---------------------------------------------------------------------------

## The patterns allow for a line break between any two words: the messages
## are wrapped to the width of the console.

## @moreau test_gen_power_cone.py::TestGenPowerConeValidation::test_alphas_not_summing_to_one
expect_error(moreau_cones(gen_power = list(genpow(c(0.3, 0.6), 2))),
             "must\\s+sum\\s+to\\s+1")

## @moreau test_gen_power_cone.py::TestGenPowerConeValidation::test_alpha_not_positive
expect_error(moreau_cones(gen_power = list(genpow(c(0.0, 1.0), 2))),
             "positive\\s+numbers")

## @moreau test_gen_power_cone.py::TestGenPowerConeValidation::test_alpha_negative
expect_error(moreau_cones(gen_power = list(genpow(c(-0.5, 1.5), 2))),
             "positive\\s+numbers")

## @moreau test_gen_power_cone.py::TestGenPowerConeValidation::test_dim2_zero
expect_error(moreau_cones(gen_power = list(genpow(c(0.5, 0.5), 0))),
             "dim2\\s+must\\s+be\\s+a\\s+single\\s+whole\\s+number,\\s+at\\s+least\\s+1")

## @moreau test_gen_power_cone.py::TestGenPowerConeValidation::test_empty_alphas
expect_error(moreau_cones(gen_power = list(genpow(numeric(0), 2))), "nonempty")
