## Port of Moreau's packages/moreau/tests/python/test_cpu_kkt_method.py (tag
## v0.5.0, Apache License 2.0): the same problem, assertions and tolerances.
## moreau_solver() and moreau_compiled_solver() factor the KKT system the
## same way.
##
## Not ported: test_cpu_ranking_puts_faer_first, which tests a function of the
## Python package (the ranking of linear solvers) that this package does not
## have.

source("upstream_helpers.R", local = TRUE)

## A problem with one nonnegative row, a second-order cone of 2 and an
## exponential cone (n = 7, m = 6, P = 0). The batch solver used to resolve
## "auto" to QDLDL, which returns a numerical error at iteration 1 here.
N <- 7L
M <- 6L
A_INDPTR <- c(0, 4, 5, 7, 10, 14, 17)
A_INDICES <- c(0, 2, 3, 4, 3, 0, 6, 1, 4, 5, 0, 1, 2, 5, 0, 2, 5)
A_DATA <- c(
  -2.1636742943438168,
  -0.456492661923377,
  -12.729568434349678,
  -1.1654351578815638,
  -1336.3515092926057,
  1.0134427222111277,
  -651.72121822529,
  0.0196326053348175,
  -0.09681822425269146,
  -64.89869093242976,
  0.16521179558807483,
  0.02632437792959761,
  0.05383480507157506,
  -162.11530692777032,
  0.04787525148810976,
  0.0495469995931264,
  42.15196828765506
)
Q <- c(
  -2.0230472049143406,
  0.02609628324814776,
  -0.0677988705390978,
  2515.6620159552212,
  -0.18574508385335897,
  -90.81525564355267,
  1226.8555857352953
)
B <- c(
  -8.057044893523672,
  -411.01072784487013,
  514.2074041000508,
  25.831627350143258,
  65.44311381319277,
  -16.88628085334989
)
CONES <- moreau_cones(nonneg = 1, soc = 2, exp = 1)
OPTIMUM <- -158.42504408

## A from its compressed sparse row form.
A <- matrix(0, M, N)
A[cbind(rep(seq_len(M), diff(A_INDPTR)), A_INDICES + 1L)] <- A_DATA

compiled <- function(...) {
  solver <- moreau_compiled_solver(
    P = NULL, A = A, cones = CONES, batch_size = 1L,
    control = moreau_control(solver = "ipm", device = "cpu", ipm = moreau_ipm_control(...))
  )
  moreau_setup(solver, numeric(0), A_DATA)
  solver
}

## @moreau test_cpu_kkt_method.py::test_compiled_solver_leaves_cpu_auto_to_rust
expect_identical(compiled()$control$ipm$direct_solve_method, "auto")

## @moreau test_cpu_kkt_method.py::test_compiled_solver_matches_solver
solver <- moreau_solver(
  P = NULL, q = Q, A = A, b = B, cones = CONES,
  control = moreau_control(solver = "ipm", device = "cpu")
)
single <- moreau_solve(solver)
batch <- moreau_solve(compiled(), cbind(Q), cbind(B))
expect_identical(single$status, "Solved")
expect_identical(batch$status[1], "Solved")
expect_true(approx(single$obj_val, OPTIMUM, rel = 1e-8))
expect_true(approx(batch$obj_val[1], OPTIMUM, rel = 1e-8))

## @moreau test_cpu_kkt_method.py::test_explicit_qdldl_is_still_honoured
expect_identical(
  compiled(direct_solve_method = "qdldl")$control$ipm$direct_solve_method,
  "qdldl"
)
