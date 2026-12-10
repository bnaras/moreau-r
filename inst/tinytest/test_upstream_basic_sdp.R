## Port of Moreau's packages/moreau-cpu/tests/python/test_basic_sdp.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## The Python file drives the crate's single-problem solver; here the same
## problems go through moreau().

source("upstream_helpers.R", local = TRUE)

P <- diag(6)
A <- diag(6)
q <- numeric(6)
b <- c(-3, 1, 4, 1, 2, 5)

refsol <- c(
  -3.0729833267361095,
  0.3696004167288786,
  -0.022226685581313674,
  0.31441213129613066,
  -0.026739700851545107,
  -0.016084530571308823
)
refobj <- 4.840076866013861

## @moreau test_basic_sdp.py::test_sdp_feasible
solution <- moreau(P, q, A, b, moreau_cones(psd = 3))
expect_identical(solution$status, "Solved")
expect_true(np_allclose(solution$x, refsol))
expect_true(np_allclose(solution$obj_val, refobj))
expect_true(np_allclose(solution$obj_val_dual, refobj))

## @moreau test_basic_sdp.py::test_sdp_empty_cone
## A semidefinite cone of side 0 is refused. The Python test matches the
## crate's message; this package refuses it earlier, with its own.
expect_error(moreau_cones(psd = c(3, 0)), "at least 1")

## @moreau test_basic_sdp.py::test_sdp_primal_infeasible
solution <- moreau(P, q, rbind(A, -A), c(b, numeric(6)), moreau_cones(psd = c(3, 3)))
expect_identical(solution$status, "PrimalInfeasible")
expect_true(is.nan(solution$obj_val))
expect_true(is.nan(solution$obj_val_dual))
