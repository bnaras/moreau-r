## Port of Moreau's packages/moreau/tests/python/test_backend_consistency.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. The tests of that file that run on the CPU: a power cone
## problem, the comparison of a quadratic program with Clarabel's solution,
## and the explicit choice of the CPU.
##
## Clarabel's solution is in upstream_backend_consistency_data.R, written by
## dev/ref_upstream_backend_consistency.py.
##
## Not ported:
## - TestCpuGpuConsistency::test_simple_qp_consistency, test_soc_consistency,
##   test_exp_cone_consistency, test_mixed_cone_consistency,
##   test_pure_lp_consistency, test_multiple_soc_consistency,
##   test_batched_consistency; TestClarabelReference::test_cuda_vs_clarabel;
##   TestAutoBackendSelection::test_cuda_backend_explicit: they need CUDA.
## - TestDerivativeConsistency (4 tests): they need CUDA and the torch
##   interface.
## - TestAutoBackendSelection::test_auto_uses_smart_device_selection and
##   test_auto_selects_cuda_for_large_problems: they assert the device that
##   device = "auto" resolved to. A solver of this package does not record
##   that; the CPU is its only device.
##
## solver.device of test_cpu_backend_explicit is the device setting the
## solver was created with, solver$control$device.

source("upstream_helpers.R", local = TRUE)
source("upstream_backend_consistency_data.R", local = TRUE)

## The fixture simple_qp:
## minimize (x1^2 + x2^2) / 2 + 2 x1 + x2
## subject to x1 + x2 = 1, x1 <= 2, x2 <= 2.
simple_qp <- list(
  P = diag(2),
  A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  q = c(2, 1),
  b = c(1, 2, 2),
  cones = moreau_cones(zero = 1, nonneg = 2)
)

## The fixture power_cone_problem: one power cone with alpha = 0.5,
## P = A = I.
power_cone_problem <- list(
  P = diag(3),
  A = diag(3),
  q = c(0, 0, -1),
  b = c(1, 1, 0),
  cones = moreau_cones(power = 0.5)
)

## @moreau test_backend_consistency.py::TestCpuGpuConsistency::test_power_cone_cpu_only
p <- power_cone_problem
cpu_solver <- moreau_solver(p$P, p$q, p$A, p$b, p$cones, moreau_control(device = "cpu"))
result <- moreau_solve(cpu_solver)
expect_true("x" %in% names(result))
## Minimizing -z, so the objective is negative.
expect_true(result$obj_val < 0)

## @moreau test_backend_consistency.py::TestClarabelReference::test_simple_qp_vs_clarabel
p <- simple_qp
clarabel_solution <- upstream_backend_consistency_data$simple_qp_clarabel
moreau_solver_cpu <- moreau_solver(p$P, p$q, p$A, p$b, p$cones, moreau_control(device = "cpu"))
moreau_result <- moreau_solve(moreau_solver_cpu)
expect_true(allclose(moreau_result$x, clarabel_solution$x, rtol = 1e-6, atol = 1e-6))
expect_true(allclose(moreau_result$s, clarabel_solution$s, rtol = 1e-6, atol = 1e-6))
expect_true(allclose(moreau_result$z, clarabel_solution$z, rtol = 1e-6, atol = 1e-6))
expect_true(allclose(moreau_result$obj_val, clarabel_solution$obj_val, rtol = 1e-6))

## @moreau test_backend_consistency.py::TestAutoBackendSelection::test_cpu_backend_explicit
p <- simple_qp
solver <- moreau_solver(p$P, p$q, p$A, p$b, p$cones, control = moreau_control(device = "cpu"))
expect_identical(solver$control$device, "cpu")
result <- moreau_solve(solver)
expect_true("x" %in% names(result))
