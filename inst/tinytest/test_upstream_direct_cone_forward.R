## Port of Moreau's packages/moreau/tests/python/test_direct_cone_forward.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. A direct cone on entries of x gives the solution of the same
## problem written with slack rows.
##
## Not ported, because they need CUDA: the nine tests named
## test_solver_with_dir_cones_cuda_* (nonneg_scalar, soc_dense_boundary_active,
## soc_rank2_boundary_active, soc_large_dim_boundary_active,
## nonneg_enable_grad_supported, soc_enable_grad_supported,
## psd_enable_grad_supported, psd_supported, psd_enable_grad_runs).

source("upstream_helpers.R", local = TRUE)

## @moreau test_direct_cone_forward.py::test_solver_with_dir_cones_cpu_matches_slack
## minimize x' x / 2 + q' x  s.t.  x1 + x2 = 1, x >= 0
P <- diag(c(1, 1))
q <- c(-0.5, 1)
A <- rbind(c(1, 1))
b <- 1
control <- moreau_control(device = "cpu", verbose = FALSE)
cones_direct <- moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", 1:2))
sol_direct <- moreau_solve(moreau_solver(P, q, A, b, cones = cones_direct, control = control))

## With slacks: two nonnegative rows -x[i] + s[i] = 0, s[i] >= 0.
A_slack <- rbind(A, c(-1, 0), c(0, -1))
b_slack <- c(b, 0, 0)
cones_slack <- moreau_cones(zero = 1, nonneg = 2)
sol_slack <- moreau_solve(
  moreau_solver(P, q, A_slack, b_slack, cones = cones_slack, control = control)
)
expect_true(allclose(sol_direct$x, sol_slack$x, atol = 1e-6))

## @moreau test_direct_cone_forward.py::test_solver_with_dir_cones_cpu_psd_matches_slack
## minimize ||X||_F^2 / 2 - X[1, 2] over 2 by 2 positive semidefinite X.
## x = (a, sqrt(2) b, c) holds the upper triangle; the unconstrained optimum
## (0, 1, 0) is not positive semidefinite, so the constraint is active.
P <- diag(c(1, 1, 1))
q <- c(0, -1, 0)
cones_direct <- moreau_cones(dir_cones = moreau_dir_cone("psd", 1:3))
control <- moreau_control(device = "cpu", verbose = FALSE, solver = "ipm")
sol_direct <- moreau_solve(
  moreau_solver(P, q, matrix(0, 0, 3), numeric(0), cones = cones_direct, control = control)
)

## With slacks: -x + s = 0, s in the semidefinite cone of size 2.
sol_slack <- moreau_solve(
  moreau_solver(P, q, -diag(3), numeric(3), cones = moreau_cones(psd = 2), control = control)
)
expect_true(allclose(sol_direct$x, sol_slack$x, atol = 1e-6))

## The solution is positive semidefinite: its determinant is not negative.
a <- sol_direct$x[1]
b_entry <- sol_direct$x[2] / sqrt(2)
c_entry <- sol_direct$x[3]
expect_true(a + 1e-8 >= 0)
expect_true(c_entry + 1e-8 >= 0)
expect_true(a * c_entry - b_entry * b_entry + 1e-8 >= 0)
