## Port of Moreau's packages/moreau/tests/python/test_torch_integration.py
## (tag v0.5.0, Apache License 2.0): the same assertions. Only the two tests
## of that file that do not use torch: the defaults and the setting of the
## settings and of the cones. test_simple_qp.py has the same two tests in a
## slightly longer form (see test_upstream_simple_qp.R).
##
## Not ported: the 15 other tests of the file (TestZeroCopyForward,
## TestSolverProperties::test_dimensions, TestAutogradFunction,
## TestTorchSolverForward, TestInputValidation, TestGarbageCollection), which
## test the torch interface; two of them also need CUDA.

source("upstream_helpers.R", local = TRUE)

## @moreau test_torch_integration.py::TestSolverProperties::test_settings
## The Python settings are changed in place; here they are set when made.
settings <- moreau_control()
expect_identical(settings$max_iter, 200L)
expect_false(settings$verbose)
expect_identical(settings$ipm$tol_gap_abs, 1e-8)
settings <- moreau_control(max_iter = 100, verbose = FALSE,
                           ipm = moreau_ipm_control(tol_gap_abs = 1e-6))
expect_identical(settings$max_iter, 100L)
expect_false(settings$verbose)
expect_identical(settings$ipm$tol_gap_abs, 1e-6)

## @moreau test_torch_integration.py::TestSolverProperties::test_cones
## The Python class is filled field by field; moreau_cones() takes the counts
## as arguments. Its degree() has no counterpart here and is left out.
cones <- moreau_cones()
expect_identical(cones$zero, 0L)
expect_identical(cones$nonneg, 0L)
cones <- moreau_cones(zero = 2, nonneg = 5, soc = 3)
## Rows in all: zero 2, nonneg 5, the second-order cone 3.
expect_identical(moreau:::cones_num_rows(cones), 2L + 5L + 3L)
