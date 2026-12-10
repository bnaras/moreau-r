## Port of Moreau's packages/moreau/tests/python/test_types_and_containers.py
## (tag v0.5.0, Apache License 2.0): the same assertions. The cones, the
## settings and the solver statuses.
##
## Differences of the interface, not of the tests: Cones is moreau_cones(),
## Settings is moreau_control(), IPMSettings is moreau_ipm_control(); the
## number of constraint rows of the cones, total_constraints() in Python, is
## the internal cones_num_rows(); the batch size is an argument of
## moreau_compiled_solver(), not a setting; a status is a string here, and
## its number in Python is its position in the internal STATUS_NAMES, counted
## from 0; an error is matched against the message of this package.
##
## Not ported:
## - TestConesValidation::test_degree_zero_cone_not_counted,
##   test_degree_nonneg, test_degree_soc, test_degree_exp, test_degree_power
##   and test_degree_mixed: this package has no counterpart of
##   Cones.degree().
## - TestConesValidation::test_validate_assignment: a Python object that
##   checks a value assigned to one of its fields. The cones of this package
##   are checked when moreau_cones() makes them.
## - TestSolutionRepr, TestBatchedSolutionContainer (9 tests),
##   TestTorchBatchedSolutionContainer (2 tests), TestSolveInfo (3 tests) and
##   TestBatchedSolveInfo (2 tests): containers of the Python package
##   (indexing, length, iteration and printing of Solution, BatchedSolution,
##   SolveInfo and BatchedSolveInfo objects made by hand). A solution here is
##   a list, and a batch holds one problem per column.
## - TestNormalizeStatus (6 tests): the Python function _normalize_status().
## - TestSolverStatus::test_name: the name of a Python enumeration member. A
##   status here is its name.

source("upstream_helpers.R", local = TRUE)

num_rows <- moreau:::cones_num_rows

## --- TestConesValidation ----------------------------------------------------

## @moreau test_types_and_containers.py::TestConesValidation::test_default_cones
cones <- moreau_cones()
expect_identical(cones$zero, 0L)
expect_identical(cones$nonneg, 0L)
expect_identical(length(cones$soc), 0L)
expect_identical(cones$exp, 0L)
expect_identical(cones$power, numeric())
expect_identical(length(cones$power), 0L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_zero_only
expect_identical(num_rows(moreau_cones(zero = 5)), 5L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_nonneg_only
expect_identical(num_rows(moreau_cones(nonneg = 3)), 3L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_soc
expect_identical(num_rows(moreau_cones(soc = c(3, 3))), 6L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_exp
expect_identical(num_rows(moreau_cones(exp = 4)), 12L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_power
expect_identical(num_rows(moreau_cones(power = c(0.5, 0.3))), 6L)

## @moreau test_types_and_containers.py::TestConesValidation::test_total_constraints_mixed
cones <- moreau_cones(zero = 2, nonneg = 3, soc = 3, exp = 1, power = 0.5)
expect_identical(num_rows(cones), 2L + 3L + 3L + 3L + 3L)

## @moreau test_types_and_containers.py::TestConesValidation::test_num_power_cones
expect_identical(length(moreau_cones(power = c(0.1, 0.5, 0.9))$power), 3L)

## @moreau test_types_and_containers.py::TestConesValidation::test_power_alpha_zero_rejected
expect_error(moreau_cones(power = 0), "strictly between 0 and 1")

## @moreau test_types_and_containers.py::TestConesValidation::test_power_alpha_one_rejected
expect_error(moreau_cones(power = 1), "strictly between 0 and 1")

## @moreau test_types_and_containers.py::TestConesValidation::test_power_alpha_negative_rejected
expect_error(moreau_cones(power = -0.5), "strictly between 0 and 1")

## @moreau test_types_and_containers.py::TestConesValidation::test_power_alpha_greater_than_one_rejected
expect_error(moreau_cones(power = 1.5), "strictly between 0 and 1")

## @moreau test_types_and_containers.py::TestConesValidation::test_negative_cone_count_rejected
expect_error(moreau_cones(zero = -1), "zero.*nonnegative whole number")

## --- TestSettingsValidation -------------------------------------------------

## @moreau test_types_and_containers.py::TestSettingsValidation::test_default_settings
s <- moreau_control()
expect_identical(s$device, "auto")
expect_identical(formals(moreau_compiled_solver)$batch_size, 1L)
expect_identical(s$max_iter, 200L)
expect_identical(s$time_limit, Inf)
expect_identical(s$verbose, FALSE)
expect_identical(s$enable_grad, FALSE)
expect_identical(s$solver, "auto")
expect_false(is.null(s$ipm))

## @moreau test_types_and_containers.py::TestSettingsValidation::test_invalid_device_rejected
expect_error(moreau_control(device = "tpu"), "device.*must be one of")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_invalid_device_gpu_rejected
expect_error(moreau_control(device = "gpu"), "device.*must be one of")

## The batch size is an argument of moreau_compiled_solver(); the structure
## given with it here is the smallest one.
compiled_with_batch_size <- function(batch_size) {
  moreau_compiled_solver(diag(1), diag(1), moreau_cones(nonneg = 1), batch_size = batch_size)
}

## @moreau test_types_and_containers.py::TestSettingsValidation::test_batch_size_zero_rejected
expect_error(compiled_with_batch_size(0), "batch_size.*at least 1")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_batch_size_negative_rejected
expect_error(compiled_with_batch_size(-1), "batch_size.*at least 1")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_max_iter_zero_rejected
expect_error(moreau_control(max_iter = 0), "max_iter.*at least 1")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_time_limit_zero_rejected
expect_error(moreau_control(time_limit = 0), "time_limit.*positive")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_time_limit_negative_rejected
expect_error(moreau_control(time_limit = -1), "time_limit.*positive")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_time_limit_positive
expect_identical(moreau_control(time_limit = 5)$time_limit, 5)

## @moreau test_types_and_containers.py::TestSettingsValidation::test_solver_string_normalized
expect_identical(moreau_control(solver = "ipm")$solver, "ipm")

## @moreau test_types_and_containers.py::TestSettingsValidation::test_solver_string_case_insensitive
## An error is reported as a failure of this test, not of the file.
expect_identical(
  tryCatch(moreau_control(solver = "IPM")$solver, error = function(e) conditionMessage(e)),
  "ipm"
)

## @moreau test_types_and_containers.py::TestSettingsValidation::test_ipm_settings_auto_created
expect_true(inherits(moreau_control()$ipm, "moreau_ipm_control"))

## @moreau test_types_and_containers.py::TestSettingsValidation::test_explicit_ipm_settings_used
ipm <- moreau_ipm_control(tol_gap_abs = 1e-4)
expect_identical(moreau_control(ipm = ipm)$ipm$tol_gap_abs, 1e-4)

## --- TestIPMSettingsValidation ----------------------------------------------

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_defaults
ipm <- moreau_ipm_control()
expect_identical(ipm$tol_gap_abs, 1e-8)
expect_identical(ipm$tol_feas, 1e-8)
expect_identical(ipm$equilibrate_enable, TRUE)
expect_identical(ipm$direct_solve_method, "auto")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_tolerance_zero_rejected
expect_error(moreau_ipm_control(tol_gap_abs = 0), "tol_gap_abs.*positive")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_tolerance_negative_rejected
expect_error(moreau_ipm_control(tol_feas = -1e-8), "tol_feas.*positive")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_max_step_fraction_zero_rejected
expect_error(moreau_ipm_control(max_step_fraction = 0), "max_step_fraction.*positive")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_max_step_fraction_above_one_rejected
expect_error(moreau_ipm_control(max_step_fraction = 1.01), "max_step_fraction.*at most 1")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_max_step_fraction_one_ok
expect_identical(moreau_ipm_control(max_step_fraction = 1)$max_step_fraction, 1)

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_invalid_direct_solve_method
expect_error(moreau_ipm_control(direct_solve_method = "cholmod"),
             "direct_solve_method.*must be one of")

## @moreau test_types_and_containers.py::TestIPMSettingsValidation::test_qdldl_method_accepted
expect_identical(moreau_ipm_control(direct_solve_method = "qdldl")$direct_solve_method, "qdldl")

## --- TestSolverStatus -------------------------------------------------------

## The number of a status in Moreau: its position in STATUS_NAMES, from 0.
status_value <- function(name) match(name, moreau:::STATUS_NAMES) - 1L

## @moreau test_types_and_containers.py::TestSolverStatus::test_int_comparison
expect_identical(status_value("Solved"), 1L)
expect_identical(status_value("PrimalInfeasible"), 2L)

## @moreau test_types_and_containers.py::TestSolverStatus::test_value
expect_identical(status_value("Solved"), 1L)
expect_identical(status_value("NumericalError"), 9L)

## @moreau test_types_and_containers.py::TestSolverStatus::test_all_statuses_exist
expected <- c(
  "Unsolved", "Solved", "PrimalInfeasible", "DualInfeasible", "AlmostSolved",
  "AlmostPrimalInfeasible", "AlmostDualInfeasible", "MaxIterations", "MaxTime",
  "NumericalError", "InsufficientProgress", "CallbackTerminated"
)
for (name in expected) {
  expect_true(name %in% moreau:::STATUS_NAMES, info = name)
}
