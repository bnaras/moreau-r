## Port of Moreau's
## packages/moreau-cpu/tests/python/test_active_set_ill_scaling.py (tag v0.5.0,
## Apache License 2.0): the same problem, assertions and tolerances. The
## active-set solver must not return an infeasible point with status "Solved"
## for an ill-scaled quadratic program.
##
## The Python file draws the problem from NumPy's random number generator. The
## problem is in upstream_active_set_ill_scaling_data.R, written once by
## dev/ref_upstream_active_set_ill_scaling.py.

source("upstream_helpers.R", local = TRUE)
source("upstream_active_set_ill_scaling_data.R", local = TRUE)

## P = 1e-6 * (positive definite), q of order 1e6, A of order 1e6, b of order
## 1, eight inequality rows (n = 5, m = 8).
ill <- upstream_active_set_ill_scaling_data
M <- 8L
cones <- moreau_cones(nonneg = M)
cost <- function(x) 0.5 * sum(x * (ill$P %*% x)) + sum(ill$q * x)

## @moreau test_active_set_ill_scaling.py::test_active_set_ill_scaled_lp_never_silent_violation
solver <- moreau_solver(
  ill$P, ill$q, ill$A, ill$b, cones,
  control = moreau_control(solver = "active_set", device = "cpu", verbose = FALSE)
)
sol <- moreau_solve(solver)
primal_tol <- 1e-6 * max(1, max(abs(ill$b)))
if (sol$status == "Solved") {
  ## A solved problem must have its slack in the nonnegative cone.
  expect_true(min(sol$s) >= -primal_tol)
} else {
  ## Otherwise the solver must report an error.
  expect_identical(sol$status, "NumericalError")
}

## @moreau test_active_set_ill_scaling.py::test_active_set_ill_scaled_matches_ipm_when_solved
## When both methods return "Solved", their objectives agree. As in the Python
## test, nothing is asserted when one of them does not.
ipm_sol <- moreau(
  ill$P, ill$q, ill$A, ill$b, cones,
  control = moreau_control(solver = "ipm", device = "cpu", verbose = FALSE)
)
if (ipm_sol$status == "Solved") {
  ipm_cost <- cost(ipm_sol$x)
  as_sol <- moreau(
    ill$P, ill$q, ill$A, ill$b, cones,
    control = moreau_control(solver = "active_set", device = "cpu", verbose = FALSE)
  )
  if (as_sol$status == "Solved") {
    as_cost <- cost(as_sol$x)
    rel_gap <- abs(ipm_cost - as_cost) / max(1, abs(ipm_cost))
    expect_true(rel_gap < 1e-3)
  }
}
