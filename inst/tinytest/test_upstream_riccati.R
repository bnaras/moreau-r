## Port of Moreau's packages/moreau-cpu/tests/python/test_riccati.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Control problems have a block-tridiagonal structure. With
## direct_solve_method = "auto" the solver detects it and chooses a linear
## solver, and the solution must be the one of a named linear solver.
##
## The Python file calls the single-problem solver of the crate's own Python
## binding; here the same problems go through moreau().
##
## The constraint matrix of test_non_mpc_falls_back_to_ldl is random. The
## Python test draws a new one on every run, without a seed. The port uses
## one draw, in upstream_riccati_data.R, written once by
## dev/ref_upstream_riccati.py.

source("upstream_helpers.R", local = TRUE)
source("upstream_riccati_data.R", local = TRUE)

## A control problem for a double integrator: `horizon` steps, nx states and
## nu controls per step. The variables are (x_0, u_0, ..., x_T-1, u_T-1, x_T).
## Rows: the initial state, the dynamics (both equalities), then the bounds
## -1 <= u <= 1.
build_mpc_qp <- function(horizon, nx, nu, dt = 0.1) {
  n_vars <- horizon * (nx + nu) + nx

  ## P: diagonal (state cost, control cost, terminal cost)
  P <- diag(c(rep(c(rep(1, nx), rep(0.1, nu)), horizon), rep(10, nx)))
  q <- numeric(n_vars)

  n_eq_init <- nx
  n_eq_dyn <- horizon * nx
  n_ineq <- horizon * nu * 2
  n_con <- n_eq_init + n_eq_dyn + n_ineq
  A <- matrix(0, n_con, n_vars)
  b <- numeric(n_con)
  half <- nx %/% 2

  ## Initial condition: x_0 = (1, 0, ...)
  row <- 0
  for (i in seq_len(nx)) {
    row <- row + 1
    A[row, i] <- 1
    b[row] <- if (i == 1) 1 else 0
  }

  ## Dynamics. The offsets count the variables before a block.
  for (t in seq_len(horizon) - 1) {
    x_off <- t * (nx + nu)
    u_off <- x_off + nx
    x_next <- x_off + nx + nu
    for (i in seq_len(half)) {
      ## Position: x_{t+1,i} = x_{t,i} + dt * x_{t,half+i} + 0.5 * dt^2 * u_{t,i}
      row <- row + 1
      A[row, x_off + i] <- 1
      A[row, x_off + half + i] <- dt
      if (i <= nu) {
        A[row, u_off + i] <- 0.5 * dt * dt
      }
      A[row, x_next + i] <- -1
      ## Velocity: x_{t+1,half+i} = x_{t,half+i} + dt * u_{t,i}
      row <- row + 1
      A[row, x_off + half + i] <- 1
      if (i <= nu) {
        A[row, u_off + i] <- dt
      }
      A[row, x_next + half + i] <- -1
    }
  }

  ## Control bounds: -1 <= u <= 1
  for (t in seq_len(horizon) - 1) {
    u_off <- t * (nx + nu) + nx
    for (i in seq_len(nu)) {
      row <- row + 1
      A[row, u_off + i] <- 1
      b[row] <- 1
      row <- row + 1
      A[row, u_off + i] <- -1
      b[row] <- 1
    }
  }
  stopifnot(row == n_con)

  list(P = P, q = q, A = A, b = b,
       cones = moreau_cones(zero = n_eq_init + n_eq_dyn, nonneg = n_ineq))
}

solve_with_method <- function(p, method) {
  control <- moreau_control(
    verbose = FALSE,
    ipm = moreau_ipm_control(direct_solve_method = method)
  )
  moreau(p$P, p$q, p$A, p$b, p$cones, control)
}

## --- TestRiccatiDetection --------------------------------------------------------

## @moreau test_riccati.py::TestRiccatiDetection::test_mpc_auto_matches_qdldl
p <- build_mpc_qp(horizon = 20, nx = 6, nu = 3)
sol_auto <- solve_with_method(p, "auto")
sol_qdldl <- solve_with_method(p, "qdldl")
expect_identical(sol_auto$status, "Solved")
expect_identical(sol_qdldl$status, "Solved")
expect_true(allclose(sol_auto$x, sol_qdldl$x, atol = 1e-6))
expect_true(allclose(sol_auto$obj_val, sol_qdldl$obj_val, atol = 1e-6))

## @moreau test_riccati.py::TestRiccatiDetection::test_mpc_auto_matches_faer
p <- build_mpc_qp(horizon = 10, nx = 4, nu = 2)
sol_auto <- solve_with_method(p, "auto")
sol_faer <- solve_with_method(p, "faer")
expect_identical(sol_auto$status, "Solved")
expect_identical(sol_faer$status, "Solved")
expect_true(allclose(sol_auto$x, sol_faer$x, atol = 1e-6))
expect_true(allclose(sol_auto$obj_val, sol_faer$obj_val, atol = 1e-6))

## @moreau test_riccati.py::TestRiccatiDetection::test_non_mpc_falls_back_to_ldl
## A problem that is not block tridiagonal: "auto" still works.
n <- 10L
p <- list(P = diag(n), q = rep(1, n), A = upstream_riccati_data$non_mpc_A,
          b = rep(10, n), cones = moreau_cones(nonneg = n))
sol <- solve_with_method(p, "auto")
expect_true(solved_or_almost(sol$status))

## --- TestRiccatiSizes ------------------------------------------------------------

## @moreau test_riccati.py::TestRiccatiSizes::test_mpc_sizes
for (size in list(c(5, 4, 2), c(10, 6, 3), c(50, 4, 2), c(20, 8, 4))) {
  label <- paste(size, collapse = ", ")
  p <- build_mpc_qp(size[1], size[2], size[3])
  sol_auto <- solve_with_method(p, "auto")
  sol_qdldl <- solve_with_method(p, "qdldl")
  expect_identical(sol_auto$status, "Solved", info = label)
  expect_true(allclose(sol_auto$x, sol_qdldl$x, atol = 1e-6), info = label)
}

## --- TestMinimalHorizons ---------------------------------------------------------

## @moreau test_riccati.py::TestMinimalHorizons::test_minimal_horizon
## Very short horizons and small blocks, where the block-tridiagonal
## structure may be degenerate.
for (size in list(c(1, 2, 1), c(1, 4, 2), c(2, 2, 1), c(2, 4, 2))) {
  label <- paste(size, collapse = ", ")
  p <- build_mpc_qp(size[1], size[2], size[3])
  sol_auto <- solve_with_method(p, "auto")
  sol_qdldl <- solve_with_method(p, "qdldl")
  expect_true(solved_or_almost(sol_auto$status), info = label)
  expect_true(allclose(sol_auto$x, sol_qdldl$x, atol = 1e-6), info = label)
}
