## Port of the NumPy tests of Moreau's packages/moreau/tests/python/test_cones.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. The Python file states each problem in CVXPY, solves CVXPY's
## conic form of it with Moreau and compares the objective with the one CVXPY
## gets from Clarabel. That conic form and that objective are in
## upstream_cones_data.R, written once by dev/ref_upstream_cones.py.

source("upstream_helpers.R", local = TRUE)
source("upstream_cones_data.R", local = TRUE)

solve_with_moreau <- function(name, max_iter = 200) {
  data <- upstream_cones_data[[name]]
  cones <- moreau_cones(zero = data$zero, nonneg = data$nonneg, soc = data$soc,
                        exp = data$exp, power = data$power)
  control <- moreau_control(max_iter = max_iter, verbose = FALSE)
  result <- moreau(data$P, data$q, data$A, data$b, cones, control)
  result$cvxpy_obj <- data$cvxpy_obj
  result
}

## --- TestSecondOrderCone ---------------------------------------------------------

## @moreau test_cones.py::TestSecondOrderCone::test_soc_basic
## min x1  s.t. ||(x2, x3)|| <= x1, x2 = 1, x3 = 0
info <- solve_with_moreau("test_soc_basic")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-4, atol = 1e-6))

## @moreau test_cones.py::TestSecondOrderCone::test_soc_norm_minimization
## min ||x - target||^2  s.t. sum(x) = 3
info <- solve_with_moreau("test_soc_norm_minimization")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-4, atol = 1e-6))

## @moreau test_cones.py::TestSecondOrderCone::test_soc_with_linear
## min x1 + x2 + x3  s.t. ||(x2, x3)|| <= x1, x >= 0, x1 >= 1
info <- solve_with_moreau("test_soc_with_linear")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-4, atol = 1e-6))

## --- TestExponentialCone ---------------------------------------------------------

## @moreau test_cones.py::TestExponentialCone::test_exp_log
## min x  s.t. log(x) >= 1; the solution is e.
info <- solve_with_moreau("test_exp_log")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-3, atol = 1e-5))

## @moreau test_cones.py::TestExponentialCone::test_exp_entropy
## max -sum(x log x)  s.t. sum(x) = 1; the entropy of the uniform
## distribution on three points, log(3).
info <- solve_with_moreau("test_exp_entropy")
expect_true(solved_or_almost(info$status))
expect_true(allclose(-info$obj_val, info$cvxpy_obj, rtol = 1e-3, atol = 1e-5))

## @moreau test_cones.py::TestExponentialCone::test_exp_with_linear
## min -log(x1) - log(x2)  s.t. x1 + x2 <= 2, x1 >= 0.5
info <- solve_with_moreau("test_exp_with_linear")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-3, atol = 1e-5))

## --- TestPowerCone ---------------------------------------------------------------

## @moreau test_cones.py::TestPowerCone::test_power_geometric_mean
## max sqrt(x1 x2)  s.t. x1 + x2 <= 2, x >= 0; the solution is x = (1, 1).
info <- solve_with_moreau("test_power_geometric_mean")
expect_true(solved_or_almost(info$status))
expect_true(allclose(-info$obj_val, info$cvxpy_obj, rtol = 1e-3, atol = 1e-5))

## @moreau test_cones.py::TestPowerCone::test_power_p_norm
## min ||x - target||_1.5  s.t. sum(x) = 3
info <- solve_with_moreau("test_power_p_norm", max_iter = 500)
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-2, atol = 1e-4))

## --- TestMixedCones --------------------------------------------------------------

## @moreau test_cones.py::TestMixedCones::test_mixed_zero_nonneg_soc
## min x1 - x2 + x3  s.t. x1 + x2 = 2, x >= 0, ||(x2, x3)|| <= x1
info <- solve_with_moreau("test_mixed_zero_nonneg_soc")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-4, atol = 1e-6))

## @moreau test_cones.py::TestMixedCones::test_qp_with_soc
## min ||x||^2  s.t. returns' x >= 0.12, sum(x) = 1, x >= 0
info <- solve_with_moreau("test_qp_with_soc")
expect_true(solved_or_almost(info$status))
expect_true(allclose(info$obj_val, info$cvxpy_obj, rtol = 1e-4, atol = 1e-6))
