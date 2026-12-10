## Port of Moreau's packages/moreau/tests/python/test_tune.py (tag v0.5.0,
## Apache License 2.0): the three tests of that file that do not look at the
## tuner, with the same problem, assertions and tolerances.
##
## The Python package can time the linear solvers on the first solve and keep
## the fastest one (auto_tune = True). This package has no such tuner, so its
## solvers are those of auto_tune = False, the default in Python.
##
## Differences of the interface, not of the tests: the Python compiled solver
## is made from sparsity patterns and here from matrices, whose entries give
## the pattern; a batch is one problem per row there and one per column here.
##
## Not ported:
## - TestAutoTuneCandidates (6 tests) and TestSolverMethodsForDevice (3
##   tests): functions of the Python package that list the devices and
##   linear solvers to time.
## - TestAutoTuneDisabledByDefault::test_default_auto_tune_is_false,
##   test_auto_device_no_benchmark_by_default and
##   test_auto_device_heuristic_picks_device: the setting auto_tune, the
##   record of a tuning, and the device a solver resolved "auto" to, none of
##   which this package has.
## - TestAutoTuneOnFirstSolve (4 tests), TestAutoTuneDoesNotRepeat (1 test),
##   TestAutoTuneResults (6 tests), TestAutoTuneTimeLimits (2 tests),
##   TestAutoTuneBatchSizes (2 tests), TestAutoTunePerBatchValues (1 test),
##   TestCrossDeviceAutoTune (5 tests), TestAutoTuneEndToEnd (3 tests), and in
##   TestAutoTuneSolveCorrectness test_solve_after_auto_tune_is_correct,
##   test_auto_tune_matches_explicit and test_second_solve_correct: the
##   tuner.
## - TestTorchAutoTune (5 tests) and TestJaxAutoTune (5 tests): the PyTorch
##   and JAX interfaces.

source("upstream_helpers.R", local = TRUE)

## A compiled solver for n = 2, m = 3, with its values set:
## P = I and A = [1 1; 1 0; 0 1].
make_compiled_solver <- function(device, batch_size = 4L, method = "auto") {
  solver <- moreau_compiled_solver(
    P = diag(2), A = rbind(c(1, 1), c(1, 0), c(0, 1)),
    cones = moreau_cones(zero = 1, nonneg = 2), batch_size = batch_size,
    control = moreau_control(
      device = device, solver = "ipm",
      ipm = moreau_ipm_control(direct_solve_method = method)
    )
  )
  moreau_setup(solver, P_values = c(1, 1), A_values = c(1, 1, 1, 1))
  solver
}

qs <- matrix(c(2, 1), 2, 4)
bs <- matrix(c(1, 0.7, 0.7), 3, 4)

## @moreau test_tune.py::TestAutoTuneDisabledByDefault::test_auto_method_left_to_rust_on_cpu
## On the CPU the method "auto" is passed on, so that the Rust core chooses.
solver <- make_compiled_solver("cpu", method = "auto")
expect_identical(solver$control$ipm$direct_solve_method, "auto")

## @moreau test_tune.py::TestAutoTuneDisabledByDefault::test_explicit_device_and_method_works
solver <- make_compiled_solver("cpu", method = "qdldl")
solution <- moreau_solve(solver, qs, bs)
expect_identical(dim(solution$x), c(2L, 4L))

## @moreau test_tune.py::TestAutoTuneSolveCorrectness::test_heuristic_solve_matches_explicit
explicit_solver <- make_compiled_solver("cpu", method = "qdldl")
sol_explicit <- moreau_solve(explicit_solver, qs, bs)
heuristic_solver <- make_compiled_solver("auto", method = "auto")
sol_heuristic <- moreau_solve(heuristic_solver, qs, bs)
expect_true(allclose(sol_heuristic$x, sol_explicit$x, atol = 1e-6))
expect_true(allclose(sol_heuristic$z, sol_explicit$z, atol = 1e-6))
expect_true(allclose(sol_heuristic$s, sol_explicit$s, atol = 1e-6))
