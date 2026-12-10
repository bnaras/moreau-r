## Port of Moreau's packages/moreau-cpu/tests/python/test_basic_qp.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The Python file drives the crate's single-problem solver, which takes the
## upper triangle of P and a list of cones; here the same problems go through
## moreau(), with P in full and the two nonnegative cones of 3 as one of 6.

source("upstream_helpers.R", local = TRUE)

basic_qp_data <- function() {
  list(
    P = rbind(c(4, 1), c(1, 2)),
    q = c(1, 1),
    A = rbind(c(-1, -1), c(-1, 0), c(0, -1), c(1, 1), c(1, 0), c(0, 1)),
    b = c(-1, 0, 0, 1, 0.7, 0.7),
    cones = moreau_cones(nonneg = 6)
  )
}

## @moreau test_basic_qp.py::test_qp_feasible
d <- basic_qp_data()
solution <- moreau(d$P, d$q, d$A, d$b, d$cones)
refsol <- c(0.3, 0.7)
refobj <- 1.8800000298331538
expect_identical(solution$status, "Solved")
expect_true(np_allclose(solution$x, refsol))
expect_true(np_allclose(solution$obj_val, refobj))
expect_true(np_allclose(solution$obj_val_dual, refobj))

## @moreau test_basic_qp.py::test_qp_primal_infeasible
d <- basic_qp_data()
d$b[1] <- -1
d$b[4] <- -1
solution <- moreau(d$P, d$q, d$A, d$b, d$cones)
expect_identical(solution$status, "PrimalInfeasible")
expect_true(is.nan(solution$obj_val))
expect_true(is.nan(solution$obj_val_dual))

## @moreau test_basic_qp.py::test_qp_dual_infeasible
solution <- moreau(
  P = rbind(c(1, 1), c(1, 1)),
  q = c(1, -1),
  A = rbind(c(1, 1), c(1, 0)),
  b = c(1, 1),
  cones = moreau_cones(nonneg = 2)
)
expect_identical(solution$status, "DualInfeasible")
expect_true(is.nan(solution$obj_val))
expect_true(is.nan(solution$obj_val_dual))
