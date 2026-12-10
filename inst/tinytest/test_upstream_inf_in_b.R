## Port of the NumPy test of Moreau's
## packages/moreau/tests/python/test_inf_in_b.py (tag v0.5.0, Apache License
## 2.0): the same problem, assertions and tolerances.
##
## minimize x  s.t.  x >= 0, x <= Inf, as A = (-1, 1)', b = (0, Inf), both rows
## nonnegative. The second constraint says nothing; the solver removes the
## rows of b that are infinite before it scales the problem.
##
## Not ported: test_inf_in_b_backward, which tests the PyTorch interface.

## @moreau test_inf_in_b.py::test_inf_in_b_solves
solver <- moreau_solver(
  P = matrix(0, 1, 1), q = 1, A = rbind(-1, 1), b = c(0, Inf),
  cones = moreau_cones(nonneg = 2), control = moreau_control(verbose = FALSE)
)
solution <- moreau_solve(solver)
expect_identical(solution$status, "Solved")
expect_true(abs(solution$x[1]) < 1e-6)
expect_true(abs(solution$obj_val) < 1e-6)
