## Port of Moreau's packages/moreau/tests/python/test_warm_start_cones.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Warm starts with direct, exponential and power cones.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; the
## status and the iteration count are read from the solution, not from
## solver.info; and the solution itself is the warm start.

source("upstream_helpers.R", local = TRUE)

make_solver <- function(prob, batch_size = 1L) {
  solver <- moreau_compiled_solver(
    prob$P, prob$A, prob$cones, batch_size = batch_size,
    control = moreau_control(device = "cpu")
  )
  moreau_setup(solver, prob$P_values, prob$A_values)
  solver
}

## @moreau test_warm_start_cones.py::test_compiled_direct_cone_warm_start
## No rows of A: x1 and x2 are nonnegative through a direct cone.
for (batch_size in c(1L, 2L)) {
  solver <- moreau_compiled_solver(
    P = diag(c(4, 0.25)), A = matrix(0, 0, 2),
    cones = moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:2)),
    batch_size = batch_size, control = moreau_control(device = "cpu")
  )
  moreau_setup(solver, c(4, 0.25), numeric(0))
  q <- matrix(c(-4, 2), 2, batch_size)
  b <- matrix(0, 0, batch_size)
  cold <- moreau_solve(solver, q, b)
  expect_true(all(cold$iterations > 0), info = batch_size)
  warm <- moreau_solve(solver, q, b, warm_start = cold)
  expect_identical(warm$status, rep("Solved", batch_size), info = batch_size)
  expect_true(all(warm$iterations == 0), info = batch_size)
  expect_true(allclose(warm$x, matrix(c(1, 0), 2, batch_size), atol = 1e-6),
              info = batch_size)
  expect_true(allclose(warm$z_x, matrix(c(0, 2), 2, batch_size), atol = 1e-6),
              info = batch_size)
}

## The two problems below have n = 3, m = 4, P = I and the rows
##   -x1 + s1 = 0, -x2 + s2 = 0, -x3 + s3 = 0, -(x1 + x2 + x3) + s4 = b4.
## The cones take the rows in the solver's order: the nonnegative cone has
## row 1, and the exponential or power cone has rows 2 to 4.
A_cone <- rbind(c(-1, 0, 0), c(0, -1, 0), c(0, 0, -1), c(-1, -1, -1))

exp_problem <- list(
  n = 3L,
  m = 4L,
  P = diag(3),
  P_values = c(1, 1, 1),
  A = A_cone,
  A_values = c(-1, -1, -1, -1, -1, -1),
  cones = moreau_cones(exp = 1, nonneg = 1),
  q = c(1, 1, -1),
  b = c(0, 0, 0, -3)
)

power_problem <- list(
  n = 3L,
  m = 4L,
  P = diag(3),
  P_values = c(1, 1, 1),
  A = A_cone,
  A_values = c(-1, -1, -1, -1, -1, -1),
  cones = moreau_cones(power = 0.5, nonneg = 1),
  q = c(1, 1, 0),
  b = c(0, 0, 0, -5)
)

## @moreau test_warm_start_cones.py::TestWarmStartExpCone::test_warm_start_exp_fewer_iterations
prob <- exp_problem
q <- cbind(prob$q)
b <- cbind(prob$b)
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_identical(sol_cold$status[1], "Solved")
iters_cold <- sol_cold$iterations[1]
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
iters_warm <- sol_warm$iterations[1]
## The warm start needs at most as many iterations.
expect_true(iters_warm <= iters_cold)
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 5e-4))

## @moreau test_warm_start_cones.py::TestWarmStartExpCone::test_warm_start_exp_perturbed
prob <- exp_problem
q1 <- cbind(prob$q)
q2 <- cbind(prob$q + c(0.1, -0.1, 0.05))
b <- cbind(prob$b)
solver1 <- make_solver(prob)
sol1 <- moreau_solve(solver1, q1, b)
expect_identical(sol1$status[1], "Solved")
solver2_warm <- make_solver(prob)
sol2_warm <- moreau_solve(solver2_warm, q2, b, warm_start = sol1)
expect_identical(sol2_warm$status[1], "Solved")
solver2_cold <- make_solver(prob)
sol2_cold <- moreau_solve(solver2_cold, q2, b)
expect_identical(sol2_cold$status[1], "Solved")
expect_true(allclose(sol2_warm$x, sol2_cold$x, atol = 1e-4))

## @moreau test_warm_start_cones.py::TestWarmStartPowerCone::test_warm_start_power_fewer_iterations
prob <- power_problem
q <- cbind(prob$q)
b <- cbind(prob$b)
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_identical(sol_cold$status[1], "Solved")
iters_cold <- sol_cold$iterations[1]
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
iters_warm <- sol_warm$iterations[1]
expect_true(iters_warm <= iters_cold)
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))

## @moreau test_warm_start_cones.py::TestWarmStartPowerCone::test_warm_start_power_perturbed
prob <- power_problem
q1 <- cbind(prob$q)
q2 <- cbind(prob$q + c(0.1, -0.1, 0.05))
b <- cbind(prob$b)
solver1 <- make_solver(prob)
sol1 <- moreau_solve(solver1, q1, b)
expect_identical(sol1$status[1], "Solved")
solver2_warm <- make_solver(prob)
sol2_warm <- moreau_solve(solver2_warm, q2, b, warm_start = sol1)
expect_identical(sol2_warm$status[1], "Solved")
solver2_cold <- make_solver(prob)
sol2_cold <- moreau_solve(solver2_cold, q2, b)
expect_identical(sol2_cold$status[1], "Solved")
expect_true(allclose(sol2_warm$x, sol2_cold$x, atol = 1e-4))

## @moreau test_warm_start_cones.py::TestWarmStartPowerCone::test_warm_start_power_different_alpha
## The power cone problem with exponent 0.3.
prob <- list(
  n = 3L,
  m = 4L,
  P = diag(3),
  P_values = c(1, 1, 1),
  A = A_cone,
  A_values = c(-1, -1, -1, -1, -1, -1),
  cones = moreau_cones(power = 0.3, nonneg = 1)
)
q <- cbind(c(1, 1, 0))
b <- cbind(c(0, 0, 0, -5))
solver_cold <- make_solver(prob)
sol_cold <- moreau_solve(solver_cold, q, b)
expect_identical(sol_cold$status[1], "Solved")
solver_warm <- make_solver(prob)
sol_warm <- moreau_solve(solver_warm, q, b, warm_start = sol_cold)
expect_identical(sol_warm$status[1], "Solved")
expect_true(allclose(sol_warm$x, sol_cold$x, atol = 1e-4))
