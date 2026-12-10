## minimize (x1^2 + x2^2) / 2 + 2 x1 + x2
## subject to x1 + x2 = 1, x1 <= 0.7, x2 <= 0.7
##
## Reference values: Python moreau 0.5.0, Settings(solver = "ipm", device = "cpu").

P <- diag(2)
q <- c(2, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
b <- c(1, 0.7, 0.7)
cones <- moreau_cones(zero = 1, nonneg = 2)

ref_x <- c(0.3000000019398645, 0.6999999980601375)
ref_z <- c(-2.3000000020524505e+00, 3.3035425647162590e-10, 6.0000000421006605e-01)
ref_s <- c(0.000000000000000e+00, 3.999999981371481e-01, 2.016871268961149e-09)
ref_obj <- 1.5900000011639221

sol <- moreau(P, q, A, b, cones)

expect_inherits(sol, "moreau_solution")
expect_identical(sol$status, "Solved")
expect_identical(sol$iterations, 6L)
expect_true(max(abs(sol$x - ref_x)) < 1e-12)
expect_true(max(abs(sol$z - ref_z)) < 1e-12)
expect_true(max(abs(sol$s - ref_s)) < 1e-12)
expect_true(abs(sol$obj_val - ref_obj) < 1e-12)

## The exact solution is x = (0.3, 0.7) with objective 1.59.
expect_true(max(abs(sol$x - c(0.3, 0.7))) < 1e-7)
expect_true(abs(sol$obj_val - 1.59) < 1e-7)
expect_true(abs(sol$obj_val - sol$obj_val_dual) < 1e-7)

## A problem without direct cones has no duals for them.
expect_null(sol$z_x)

## A solver object gives the same solution, and can be solved again.
solver <- moreau_solver(P, q, A, b, cones)
expect_inherits(solver, "moreau_solver")
sol1 <- moreau_solve(solver)
sol2 <- moreau_solve(solver)
expect_identical(sol1$x, sol$x)
expect_identical(sol2$x, sol$x)
expect_identical(sol2$status, "Solved")

## A sparse P and A give the same solution as the dense ones.
if (requireNamespace("Matrix", quietly = TRUE)) {
  sol_sparse <- moreau(Matrix::Diagonal(2), q, Matrix::Matrix(A, sparse = TRUE), b, cones)
  expect_identical(sol_sparse$x, sol$x)
  expect_identical(sol_sparse$z, sol$z)

  ## A symmetric Matrix class stores one triangle; the solver gets both.
  P2 <- Matrix::forceSymmetric(Matrix::Matrix(c(2, 1, 1, 2), 2, 2, sparse = TRUE))
  sol_sym <- moreau(P2, q, A, b, cones)
  sol_full <- moreau(matrix(c(2, 1, 1, 2), 2, 2), q, A, b, cones)
  expect_identical(sol_sym$x, sol_full$x)
}

## Settings reach the solver: one iteration is not enough.
sol_short <- moreau(P, q, A, b, cones, moreau_control(max_iter = 1))
expect_identical(sol_short$status, "MaxIterations")
expect_identical(sol_short$iterations, 1L)
