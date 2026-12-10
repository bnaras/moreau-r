## Port of Moreau's packages/moreau/tests/python/test_unified_api.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The tests of that file that use the NumPy interface on the CPU: settings,
## cones, the solver for one problem, the solver for a batch, and the choice
## of the device.
##
## Not ported:
## - TestSettings::test_settings_to_cpu_passthrough: it tests that a settings
##   object of the Python extension module is passed on as it is. This
##   package has no such object.
## - TestSolverNumpy::test_solver_cuda_solve and
##   test_solver_auto_uses_smart_device_selection: they need CUDA.
## - TestDeviceSelection::test_cuda_available_returns_bool: it tests the type
##   that moreau.device_available("cuda") returns. This package has no such
##   function; moreau_available_devices() lists the devices.
## - TestTorchSolver (5 tests), TestTorchFunctionalSolver (3 tests),
##   TestBackward (1 test): tests of the torch interface.
##
## Differences from the Python tests, where the two packages differ:
## - Settings are given when the control object is created; the Python tests
##   also change them afterwards.
## - The conversion of the settings to the form the solver takes is the
##   internal function control_encode(). The Python tests of that conversion
##   (test_settings_to_cpu, test_settings_to_cpu_converter) also check the
##   class of the result, which has no counterpart here.
## - cones.total_constraints() is the internal function cones_num_rows().
## - solver.device is the device setting the solver was created with,
##   solver$control$device.
## - test_auto_uses_ipm_for_small_qp asserts that the Python package wrote
##   the interior point method into the solver's settings. This package
##   leaves solver = "auto" in the control; the test checks instead that the
##   solver object is the one of the interior point method.
## - test_cuda_unavailable_raises: this package raises the error when the
##   control object is created, not when the solver is.

source("upstream_helpers.R", local = TRUE)

## The fixture simple_qp_matrices:
## minimize (x^2 + y^2) / 2 + x + y subject to x + y = 1, x >= 0, y >= 0.
## Solution: x = y = 0.5, objective 1.25.
simple_qp <- list(
  n = 2L,
  m = 3L,
  P = diag(2),
  A = rbind(c(1, 1), c(-1, 0), c(0, -1)),
  q = c(1, 1),
  b = c(1, 0, 0),
  cones = moreau_cones(zero = 1, nonneg = 2),
  expected_x = c(0.5, 0.5),
  expected_obj = 1.25
)
## The fixture simple_qp_csr gives the same matrices by their values.
P_values <- c(1, 1)
A_values <- c(1, 1, -1, -1)

## @moreau test_unified_api.py::TestSettings::test_settings_defaults
settings <- moreau_control()
expect_equal(settings$max_iter, 200L)
expect_false(settings$verbose)
expect_equal(settings$ipm$tol_gap_abs, 1e-8)
expect_equal(settings$ipm$tol_feas, 1e-8)

## @moreau test_unified_api.py::TestSettings::test_settings_modification
ipm <- moreau_ipm_control(tol_gap_abs = 1e-6)
settings <- moreau_control(ipm = ipm, max_iter = 500, verbose = TRUE)
expect_equal(settings$max_iter, 500L)
expect_true(settings$verbose)
expect_equal(settings$ipm$tol_gap_abs, 1e-6)

## @moreau test_unified_api.py::TestSettings::test_settings_to_cpu
settings <- moreau_control(max_iter = 100, verbose = TRUE)
cpu_settings <- moreau:::control_encode(settings)
expect_equal(cpu_settings$settings$max_iter, 100L)
expect_true(cpu_settings$settings$verbose)

## @moreau test_unified_api.py::TestSettings::test_settings_to_cpu_converter
ipm <- moreau_ipm_control(tol_feas = 1e-6)
settings <- moreau_control(max_iter = 500, verbose = TRUE, ipm = ipm)
cpu_settings <- moreau:::control_encode(settings)
expect_equal(cpu_settings$settings$max_iter, 500L)
expect_true(cpu_settings$settings$verbose)
expect_equal(cpu_settings$ipm$tol_feas, 1e-6)

## @moreau test_unified_api.py::TestCones::test_cones_creation
cones <- moreau_cones()
expect_equal(cones$zero, 0L)
expect_equal(cones$nonneg, 0L)

## @moreau test_unified_api.py::TestCones::test_cones_basic
cones <- moreau_cones(zero = 1, nonneg = 5)
expect_equal(cones$zero, 1L)
expect_equal(cones$nonneg, 5L)
expect_equal(moreau:::cones_num_rows(cones), 6L)

## @moreau test_unified_api.py::TestCones::test_cones_soc
cones <- moreau_cones(soc = rep(3, 3))
expect_equal(length(cones$soc), 3L)
expect_equal(moreau:::cones_num_rows(cones), 9L)

## @moreau test_unified_api.py::TestCones::test_cones_power
cones <- moreau_cones(power = c(0.5, 0.3))
expect_equal(length(cones$power), 2L)
expect_equal(moreau:::cones_num_rows(cones), 6L)

## @moreau test_unified_api.py::TestSolverNumpy::test_solver_cpu_creation
d <- simple_qp
settings <- moreau_control(device = "cpu")
solver <- moreau_solver(d$P, d$q, d$A, d$b, d$cones, settings)
expect_identical(solver$control$device, "cpu")
expect_equal(solver$n, d$n)
expect_equal(solver$m, d$m)

## @moreau test_unified_api.py::TestSolverNumpy::test_solver_cpu_solve
d <- simple_qp
settings <- moreau_control(device = "cpu")
solver <- moreau_solver(d$P, d$q, d$A, d$b, d$cones, settings)
result <- moreau_solve(solver)
expect_identical(result$status, "Solved")
expect_true(allclose(result$x, d$expected_x, rtol = 1e-5, atol = 1e-4))
expect_true(allclose(result$obj_val, d$expected_obj, rtol = 1e-5, atol = 1e-4))

## @moreau test_unified_api.py::TestSolverNumpy::test_compiled_solver_cpu
d <- simple_qp
## A batch of 3 identical problems
batch_size <- 3L
settings <- moreau_control(device = "cpu")
solver <- moreau_compiled_solver(d$P, d$A, d$cones, batch_size = batch_size,
                                 control = settings)
P_batch <- matrix(P_values, length(P_values), batch_size)
A_batch <- matrix(A_values, length(A_values), batch_size)
q <- matrix(d$q, d$n, batch_size)
b <- matrix(d$b, d$m, batch_size)
moreau_setup(solver, P_batch, A_batch)
result <- moreau_solve(solver, q, b)
## One problem per column, where the Python package has one per row.
expect_identical(dim(result$x), c(d$n, batch_size))
for (i in seq_len(batch_size)) {
  expect_true(allclose(result$x[, i], d$expected_x, rtol = 1e-5, atol = 1e-4), info = i)
}

## @moreau test_unified_api.py::TestSolverNumpy::test_solver_with_settings
d <- simple_qp
ipm_settings <- moreau_ipm_control(tol_gap_abs = 1e-6)
settings <- moreau_control(device = "cpu", max_iter = 50, ipm = ipm_settings)
solver <- moreau_solver(d$P, d$q, d$A, d$b, d$cones, settings)
result <- moreau_solve(solver)
expect_identical(result$status, "Solved")

## @moreau test_unified_api.py::TestSolverNumpy::test_auto_uses_ipm_for_small_qp
## The default solver must not send a small quadratic program to the
## active-set method, which reported this unbounded one as solved:
## minimize x1^2 / 2 - x2 subject to x1 <= 1.
solver <- moreau_solver(
  diag(c(1, 0)), c(0, -1), rbind(c(1, 0)), 1,
  moreau_cones(nonneg = 1), moreau_control(device = "cpu")
)
result <- moreau_solve(solver)
expect_true(inherits(solver$ptr, "MoreauSolver"))
expect_identical(result$status, "DualInfeasible")

## @moreau test_unified_api.py::TestSolverNumpy::test_explicit_active_set_is_kept
d <- simple_qp
settings <- moreau_control(solver = "active_set", device = "cpu")
solver <- moreau_solver(d$P, d$q, d$A, d$b, d$cones, settings)
expect_identical(solver$control$solver, "active_set")

## @moreau test_unified_api.py::TestDeviceSelection::test_cuda_unavailable_raises
d <- simple_qp
expect_error(
  moreau_solver(d$P, d$q, d$A, d$b, d$cones, moreau_control(device = "cuda")),
  "not available"
)

## @moreau test_unified_api.py::TestDeviceSelection::test_explicit_cpu_device
d <- simple_qp
settings <- moreau_control(device = "cpu")
solver <- moreau_solver(d$P, d$q, d$A, d$b, d$cones, settings)
expect_identical(solver$control$device, "cpu")
result <- moreau_solve(solver)
expect_identical(result$status, "Solved")
