## Gradients of a loss with respect to the problem data. Each case is the
## case of the same name in dev/ref_batch.py, and is compared with the result
## of Moreau's Python package (reference_python_batch.R) and, where there is
## one, with the closed form or with finite differences.

source("reference_python_batch.R", local = TRUE)
ref_all <- reference_python_batch

tol <- 1e-7

check <- function(name, sol, g, prefix = "") {
  ref <- ref_all[[name]]
  expect_identical(sol$status, ref$status, info = name)
  expect_equal(sol$x, ref$x, tolerance = tol, info = name)
  for (field in c("dq", "db", "dP_values", "dA_values")) {
    expect_equal(g[[field]], ref[[paste0(prefix, field)]], tolerance = tol,
                 info = paste(name, prefix, field))
  }
}

grad <- moreau_control(enable_grad = TRUE)

## minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = b1, x1 <= b2, x2 <= b3
P <- diag(2)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
cones <- moreau_cones(zero = 1, nonneg = 2)
q <- c(2, 1)
b <- c(1, 0.7, 0.7)

## --- One problem --------------------------------------------------------------------
solver <- moreau_solver(P, q, A, b, cones, control = grad)
sol <- moreau_solve(solver)
g <- moreau_backward(solver, dx = c(1, 0))
check("grad_single", sol, g)
expect_identical(names(g), c("dP_values", "dq", "dA_values", "db"))
expect_identical(lengths(g), c(dP_values = 2L, dq = 2L, dA_values = 4L, db = 3L))
## Gradients with respect to z and s as well.
g <- moreau_backward(solver, dx = c(0.3, -0.2), dz = c(0.1, 0.2, -0.1), ds = c(0.05, 0, 0.1))
check("grad_single", sol, g, prefix = "all_")
## The solver still solves the same problem afterward.
expect_identical(moreau_solve(solver)$x, sol$x)

## --- Equality only: a closed form ------------------------------------------------------
## minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = b
## has x1 = (b - q1 + q2) / 2. With the loss x1:
A_eq <- rbind(c(1, 1))
solver <- moreau_solver(P, q, A_eq, 1, moreau_cones(zero = 1), control = grad)
sol <- moreau_solve(solver)
g <- moreau_backward(solver, dx = c(1, 0))
check("grad_eq", sol, g)
expect_equal(g$dq, c(-0.5, 0.5), tolerance = 1e-8)
expect_equal(g$db, 0.5, tolerance = 1e-8)
## The gradient with respect to A, as a matrix.
expect_identical(moreau_as_matrix(solver, g$dA_values), rbind(g$dA_values))

## The same with entries of P off the diagonal. With P12 and P21 taken as two
## separate values, x1 = N / D where N = P22 - (P12 + P21) / 2 - q1 + q2 and
## D = P11 - P12 - P21 + P22: here N = -0.5 and D = 2.
P_off <- rbind(c(2, 0.5), c(0.5, 1))
solver <- moreau_solver(P_off, q, A_eq, 1, moreau_cones(zero = 1), control = grad)
sol <- moreau_solve(solver)
g <- moreau_backward(solver, dx = c(1, 0))
check("grad_offdiag", sol, g)
dP <- moreau_as_matrix(solver, g$dP_values, "P")
## An entry and its mirror image each get the derivative: -1/(2D) + N/D^2.
expect_equal(dP, rbind(c(0.125, -0.375), c(-0.375, 0.625)), tolerance = 1e-8)

## --- A batch ---------------------------------------------------------------------------
qs <- cbind(c(2, 1), c(0, 1), c(-1, 1), c(1, -3))
bs <- cbind(b, b, b, c(1, 0.9, 0.4))
dxs <- cbind(c(1, 0), c(0, 1), c(1, 1), c(0.5, -0.5))
batch <- moreau_compiled_solver(P, A, cones, batch_size = 4, control = grad)
sol <- moreau_solve(batch, qs, bs)
g <- moreau_backward(batch, dxs)
check("grad_batch", sol, g)
expect_identical(dim(g$dq), c(2L, 4L))
expect_identical(dim(g$db), c(3L, 4L))
expect_identical(dim(g$dP_values), c(2L, 4L))
expect_identical(dim(g$dA_values), c(4L, 4L))
## The first column is the single problem above.
alone <- moreau_solver(P, q, A, b, cones, control = grad)
moreau_solve(alone)
g1 <- moreau_backward(alone, dx = c(1, 0))
expect_equal(g$db[, 1], g1$db, tolerance = 1e-9)
expect_equal(g$dA_values[, 1], g1$dA_values, tolerance = 1e-9)

## --- Second-order cone, checked by finite differences -----------------------------------
## x = (t, x1, x2): minimize t  s.t. x1 + x2 = 1, ||(x1 - 1, x2 - 2)|| <= t
soc_q <- c(1, 0, 0)
soc_A <- rbind(c(0, 1, 1), -diag(3))
soc_b <- c(1, 0, -1, -2)
soc_cones <- moreau_cones(zero = 1, soc = 3)
dx <- c(1, 0.5, -0.5)
solver <- moreau_solver(q = soc_q, A = soc_A, b = soc_b, cones = soc_cones, control = grad)
sol <- moreau_solve(solver)
g <- moreau_backward(solver, dx = dx)
check("grad_soc", sol, g)

## The loss is sum(dx * x). Its derivative with respect to q[i] and b[i], by
## central differences on solves with tight tolerances.
tight <- moreau_control(ipm = moreau_ipm_control(
  tol_gap_abs = 1e-12, tol_gap_rel = 1e-12, tol_feas = 1e-12
))
loss <- function(q, b) {
  sum(dx * moreau(q = q, A = soc_A, b = b, cones = soc_cones, control = tight)$x)
}
h <- 1e-3
fd_q <- vapply(1:3, function(i) {
  e <- replace(numeric(3), i, h)
  (loss(soc_q + e, soc_b) - loss(soc_q - e, soc_b)) / (2 * h)
}, numeric(1))
fd_b <- vapply(1:4, function(i) {
  e <- replace(numeric(4), i, h)
  (loss(soc_q, soc_b + e) - loss(soc_q, soc_b - e)) / (2 * h)
}, numeric(1))
## Measured: the differences in b agree to 1e-8. Those in q agree to 4e-5 and
## get worse with a smaller step, because the solution of this problem is
## less accurate in x than the stopping tolerances suggest.
expect_true(max(abs(g$db - fd_b)) < 1e-6)
expect_true(max(abs(g$dq - fd_q)) < 1e-3)

## --- Direct second-order cone, with a gradient on its duals ---------------------------------
## x = (y1, t, y2): minimize t  s.t. y1 + y2 = -2, ||(y1, y2)|| <= t directly
solver <- moreau_solver(
  q = c(0, 1, 0), A = rbind(c(1, 0, 1)), b = -2,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("soc", c(2, 1, 3))),
  control = grad
)
sol <- moreau_solve(solver)
expect_equal(sol$z_x, ref_all$grad_dir_soc$z_x, tolerance = tol)
g <- moreau_backward(solver, dx = c(0.5, 1, -0.5))
check("grad_dir_soc", sol, g)
g <- moreau_backward(solver, dx = c(0.5, 1, -0.5), dz_x = c(0.1, 0.2, -0.3))
check("grad_dir_soc", sol, g, prefix = "zx_")
expect_error(moreau_backward(solver, dx = c(0.5, 1, -0.5), dz_x = 1:2), "length 3")

## --- The two ways to differentiate a linear program -----------------------------------------
## minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0
lp_A <- rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1))
lp_b <- c(4, 6, 0, 0)
for (method in c("smoothed", "exact")) {
  solver <- moreau_solver(
    q = c(-1, -1), A = lp_A, b = lp_b, cones = moreau_cones(nonneg = 4),
    control = moreau_control(enable_grad = TRUE,
                             ipm = moreau_ipm_control(diff_method = method))
  )
  sol <- moreau_solve(solver)
  g <- moreau_backward(solver, dx = c(1, 2))
  check(paste0("grad_lp_", method), sol, g)
}

## The smoothed derivative does not exist for every cone.
expect_error(
  moreau_solver(
    q = c(-1, 0, 0), A = rbind(c(0, 1, 0), c(0, 0, 1), -diag(3)), b = c(1, 2, 0, 0, 0),
    cones = moreau_cones(zero = 2, exp = 1),
    control = moreau_control(ipm = moreau_ipm_control(diff_method = "smoothed"))
  ),
  "exponential"
)

## --- What cannot be differentiated ------------------------------------------------------------
## The solver must keep what differentiation needs.
plain <- moreau_solver(P, q, A, b, cones)
moreau_solve(plain)
expect_error(moreau_backward(plain, dx = c(1, 0)), "enable_grad")

## There must be a solve.
fresh <- moreau_solver(P, q, A, b, cones, control = grad)
expect_error(moreau_backward(fresh, dx = c(1, 0)), "moreau_solve")

## New matrix values call for a new solve.
moreau_setup(batch)
expect_error(moreau_backward(batch, dxs), "moreau_solve")

## Shapes.
moreau_solve(fresh)
expect_error(moreau_backward(fresh, dx = 1:3), "length 2")
expect_error(moreau_backward(fresh, dx = c(1, 0), dz = 1:2), "length 3")
expect_error(moreau_backward(fresh, dx = c(1, 0), dz_x = 1), "no direct cones")
expect_error(moreau_backward(list(), dx = 1), "moreau_solver")

## A problem without a solution may not contribute to the loss:
## minimize x  s.t. x <= b1, -x <= b2, the second problem infeasible.
mixed <- moreau_compiled_solver(A = matrix(c(1, -1), 2, 1), cones = moreau_cones(nonneg = 2),
                                batch_size = 2, control = grad)
sol <- moreau_solve(mixed, matrix(1, 1, 2), cbind(c(1, 0), c(-1, 0)))
expect_identical(sol$status, c("Solved", "PrimalInfeasible"))
expect_error(moreau_backward(mixed, dx = cbind(1, 1)), "problem 2")
expect_error(moreau_backward(mixed, dx = cbind(1, 0), dz = cbind(c(0, 0), c(0, 1))), "problem 2")
## With a zero gradient there, the batch is differentiated.
g <- moreau_backward(mixed, dx = cbind(1, 0))
expect_identical(dim(g$dq), c(1L, 2L))
expect_true(all(is.finite(g$dq[, 1])))
