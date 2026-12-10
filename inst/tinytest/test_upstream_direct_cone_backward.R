## Port of Moreau's packages/moreau/tests/python/test_direct_cone_backward.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. Derivatives of problems with direct cones: against the same
## problem written with slack rows, a batch against its problems one by one,
## and the derivative of the direct duals z_x against finite differences.
## A batch is one problem per row in Python and one per column here.
##
## Not ported:
## - need CUDA: test_compiled_solver_xcone_backward_batch_cuda,
##   test_solver_dz_x_finite_difference_cuda.
## - test the PyTorch interface:
##   test_torch_solver_direct_x_autograd_through_z_x_cpu,
##   test_torch_solver_direct_x_autograd_through_z_x_cuda,
##   test_torch_cpu_direct_duals_batch_and_warm_start.
## - test the JAX interface:
##   test_jax_solver_direct_x_autograd_through_z_x,
##   test_cuda_jax_solver_direct_x_autograd_through_z_x,
##   test_cuda_jax_fallback_duals_and_gradients,
##   test_cuda_jax_solve_warm_without_z_x.

source("upstream_helpers.R", local = TRUE)

## @moreau test_direct_cone_backward.py::test_solver_with_dir_cones_backward_matches_slack
## dP and dq agree with the slack form. A problem with direct cones only has
## no rows, so dA and db are empty.
P <- diag(c(2, 2, 2))
q <- c(-1, 2, -0.5)
cones_direct <- moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:3))
## The interior point method for both forms.
control <- moreau_control(device = "cpu", verbose = FALSE, solver = "ipm", enable_grad = TRUE)
solver_direct <- moreau_solver(P, q, matrix(0, 0, 3), numeric(0),
                               cones = cones_direct, control = control)
moreau_solve(solver_direct)
dx <- c(1, 1, 1)
grads_direct <- moreau_backward(solver_direct, dx)

solver_slack <- moreau_solver(P, q, -diag(3), numeric(3),
                              cones = moreau_cones(nonneg = 3), control = control)
moreau_solve(solver_slack)
grads_slack <- moreau_backward(solver_slack, dx)

expect_true(allclose(grads_direct$dq, grads_slack$dq, atol = 1e-5))
expect_true(allclose(grads_direct$dP_values, grads_slack$dP_values, atol = 1e-5))
expect_identical(length(grads_direct$db), 0L)
expect_identical(length(grads_direct$dA_values), 0L)

## @moreau test_direct_cone_backward.py::test_solver_with_dir_cones_cpu_psd_backward_matches_slack
P <- diag(c(1, 1, 1))
q <- c(0, -1, 0)
cones_direct <- moreau_cones(dir_cones = moreau_dir_cone("psd", 1:3))
control <- moreau_control(device = "cpu", verbose = FALSE, solver = "ipm", enable_grad = TRUE)
solver_direct <- moreau_solver(P, q, matrix(0, 0, 3), numeric(0),
                               cones = cones_direct, control = control)
moreau_solve(solver_direct)
dx <- c(1, 1, 1)
grads_direct <- moreau_backward(solver_direct, dx)

solver_slack <- moreau_solver(P, q, -diag(3), numeric(3),
                              cones = moreau_cones(psd = 2), control = control)
moreau_solve(solver_slack)
grads_slack <- moreau_backward(solver_slack, dx)

expect_true(allclose(grads_direct$dq, grads_slack$dq, atol = 1e-5))
expect_true(allclose(grads_direct$dP_values, grads_slack$dP_values, atol = 1e-5))
expect_identical(length(grads_direct$db), 0L)
expect_identical(length(grads_direct$dA_values), 0L)

## @moreau test_direct_cone_backward.py::test_compiled_solver_xcone_backward_batch_cpu
## The derivatives of a batch agree with those of its problems one by one.
n <- 3L
cones <- moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:3))
solver <- moreau_compiled_solver(
  P = diag(n), A = matrix(0, 0, n), cones = cones, batch_size = 2L,
  control = moreau_control(device = "cpu", enable_grad = TRUE, verbose = FALSE)
)
## Two problems with the same P. The first solution is inside the cone, the
## second on its boundary.
P_values <- cbind(c(2, 2, 2), c(2, 2, 2))
A_values <- matrix(0, 0, 2)
qs <- cbind(c(-1, -1, -1), c(-0.5, -0.5, 1))
bs <- matrix(0, 0, 2)

moreau_setup(solver, P_values, A_values)
sol <- moreau_solve(solver, qs, bs)
expect_true(solved_or_almost(sol$status))

dxs <- matrix(1, n, 2)
dzs <- matrix(0, 0, 2)
dss <- matrix(0, 0, 2)
grads <- moreau_backward(solver, dxs, dzs, dss)

P_dense <- diag(c(2, 2, 2))
for (b_idx in 1:2) {
  ref_control <- moreau_control(device = "cpu", solver = "ipm", enable_grad = TRUE,
                                verbose = FALSE)
  ref <- moreau_solver(P_dense, qs[, b_idx], matrix(0, 0, n), numeric(0),
                       cones = cones, control = ref_control)
  moreau_solve(ref)
  ref_grads <- moreau_backward(ref, dxs[, b_idx])
  expect_true(allclose(grads$dq[, b_idx], ref_grads$dq, atol = 1e-4), info = b_idx)
}

## @moreau test_direct_cone_backward.py::test_solver_dz_x_finite_difference_cpu
## moreau_backward() with dz_x = e_j agrees with central differences of
## z_x[j]. The bound on x[3] is active, which keeps the problem well
## conditioned. The derivatives are in the original coordinates, so they hold
## with and without equilibration.
for (equilibrate in c(FALSE, TRUE)) {
  n <- 3L
  P <- diag(c(4, 2, 0.25))
  q <- c(-0.5, -0.5, 1)
  A <- matrix(0, 0, n)
  b <- numeric(0)
  cones <- moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:3))
  control <- moreau_control(
    device = "cpu", solver = "ipm", enable_grad = TRUE, verbose = FALSE,
    ipm = moreau_ipm_control(equilibrate_enable = equilibrate)
  )
  solver <- moreau_solver(P, q, A, b, cones = cones, control = control)
  sol <- moreau_solve(solver)
  expect_identical(length(sol$z_x), n, info = equilibrate)

  ## The derivative of z_x[j] with respect to q.
  j <- 3L
  dx <- numeric(n)
  dz_x <- numeric(n)
  dz_x[j] <- 1
  analytic <- moreau_backward(solver, dx, dz_x = dz_x)$dq

  eps <- 1e-6
  fd <- numeric(n)
  for (k in seq_len(n)) {
    q_plus <- q
    q_plus[k] <- q_plus[k] + eps
    sol_plus <- moreau_solve(moreau_solver(P, q_plus, A, b, cones = cones, control = control))
    q_minus <- q
    q_minus[k] <- q_minus[k] - eps
    sol_minus <- moreau_solve(moreau_solver(P, q_minus, A, b, cones = cones, control = control))
    fd[k] <- (sol_plus$z_x[j] - sol_minus$z_x[j]) / (2 * eps)
  }
  expect_true(allclose(analytic, fd, atol = 1e-3), info = equilibrate)
}
