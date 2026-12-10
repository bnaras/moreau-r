## Port of Moreau's packages/moreau/tests/python/test_differentiation.py (tag
## v0.5.0, Apache License 2.0): the same problem, assertions and tolerances.
## The one test of that file that has instances without torch or JAX:
## test_equality_qp_symmetric_P_gradient with interface "numpy" and storage
## "full", for both solvers. A symmetric P given with both triangles shares
## the sensitivity of an off-diagonal entry between the entry and its mirror
## image.
##
## Not ported:
## - test_equality_qp_symmetric_P_gradient with storage "full_unsorted" (2
##   instances for the NumPy interface): P is given there as compressed sparse
##   row arrays whose column indices are not sorted. This package takes
##   matrices and always builds sorted arrays from them.
## - test_equality_qp_symmetric_P_gradient with interface "torch" or "jax" (8
##   instances), and the classes TestBackwardDifferentiation,
##   TestPyTorchAutograd, TestTorchSolverDifferentiation and
##   TestBatchedDifferentiation (7 tests): tests of the torch and JAX
##   interfaces.

source("upstream_helpers.R", local = TRUE)

P <- rbind(c(3, 0.7), c(0.7, 2))
q <- c(-1, 0.3)
A <- rbind(c(1, 2))
b <- 1.4
dx <- c(0.4, -0.8)
cones <- moreau_cones(zero = 1)

settings <- function(method) {
  moreau_control(
    device = "cpu", solver = method, enable_grad = TRUE, verbose = FALSE,
    ipm = moreau_ipm_control(diff_method = "exact", tol_feas = 1e-11,
                             tol_gap_abs = 1e-11, tol_gap_rel = 1e-11)
  )
}

## The solution from the KKT system of the equality-constrained problem.
analytic_solution <- function(H) {
  K <- rbind(cbind(H, t(A)), cbind(A, 0))
  solve(K, c(-q, b))[1:2]
}

## Row and column of each value of P, in the order of the values.
row <- c(1, 1, 2, 2)
col <- c(1, 2, 1, 2)

## @moreau test_differentiation.py::test_equality_qp_symmetric_P_gradient
for (method in c("active_set", "ipm")) {
  solver <- moreau_solver(P, q, A, b, cones, settings(method))
  sol <- moreau_solve(solver)
  x <- sol$x
  gradients <- moreau_backward(solver, dx)
  grad <- gradients$dP_values
  expect_identical(solver$control$solver, method, info = method)

  expect_true(allclose(x, analytic_solution(P), atol = 1e-7), info = method)
  ## Compare the algorithms explicitly. The independent analytic check below
  ## stays: agreement alone is not enough.
  reference <- moreau_solver(P, q, A, b, cones, settings("ipm"))
  ref_sol <- moreau_solve(reference)
  expect_true(allclose(x, ref_sol$x, atol = 1e-7), info = method)
  ref_grad <- moreau_backward(reference, dx)
  for (name in c("dP_values", "dq", "dA_values", "db")) {
    expected <- ref_grad[[name]]
    if (name == "dP_values") {
      expected <- matrix(expected, 2, 2, byrow = TRUE)[cbind(row, col)]
    }
    expect_true(
      allclose(gradients[[name]], expected, atol = 1e-7, rtol = 1e-6),
      info = paste(method, "vs IPM:", name)
    )
  }
  for (direction in list(diag(c(1, 0)), diag(c(0, 1)), rbind(c(0, 1), c(1, 0)))) {
    eps <- 1e-5
    fd <- sum(
      dx * (analytic_solution(P + eps * direction) - analytic_solution(P - eps * direction))
    ) / (2 * eps)
    expect_true(abs(fd) > 1e-3, info = method)
    expect_true(
      allclose(sum(grad * direction[cbind(row, col)]), fd, atol = 1e-7, rtol = 1e-6),
      info = method
    )
  }
}
