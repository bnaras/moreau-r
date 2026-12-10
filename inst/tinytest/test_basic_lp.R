## minimize -x1 - x2
## subject to x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0
##
## Reference values: Python moreau 0.5.0, Settings(solver = "ipm", device = "cpu").

q <- c(-1, -1)
A <- rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1))
b <- c(4, 6, 0, 0)
cones <- moreau_cones(nonneg = 4)

ref_x <- c(1.5999999999867944, 1.199999999906407)
ref_z <- c(4.0000000002763675e-01, 2.0000000003554991e-01,
           8.4252130085605085e-11, 5.0010225602019056e-11)
ref_s <- c(2.1473980772849197e-10, 1.5078340692800443e-10,
           1.5999999999926589e+00, 1.1999999999135864e+00)
ref_obj <- -2.7999999998932017

## No quadratic term: P is NULL.
sol <- moreau(NULL, q, A, b, cones)

expect_identical(sol$status, "Solved")
expect_identical(sol$iterations, 6L)
expect_true(max(abs(sol$x - ref_x)) < 1e-12)
expect_true(max(abs(sol$z - ref_z)) < 1e-12)
expect_true(max(abs(sol$s - ref_s)) < 1e-12)
expect_true(abs(sol$obj_val - ref_obj) < 1e-12)

## The exact solution is x = (1.6, 1.2) with objective -2.8.
expect_true(max(abs(sol$x - c(1.6, 1.2))) < 1e-7)
expect_true(abs(sol$obj_val + 2.8) < 1e-7)

## An all-zero P is the same problem.
sol_zero <- moreau(matrix(0, 2, 2), q, A, b, cones)
expect_identical(sol_zero$x, sol$x)

## Infeasible: x <= -1 and x >= 0.
sol_inf <- moreau(NULL, 1, rbind(1, -1), c(-1, 0), moreau_cones(nonneg = 2))
expect_identical(sol_inf$status, "PrimalInfeasible")

## Unbounded: minimize -x subject to x >= 0.
sol_unb <- moreau(NULL, -1, matrix(-1), 0, moreau_cones(nonneg = 1))
expect_identical(sol_unb$status, "DualInfeasible")
