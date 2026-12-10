## Every slack cone, alone and together. Each problem here is the problem of
## the same name in dev/ref_cones.py, and its solution is compared with the
## one Moreau's Python package gives (reference_python.R) and, where there is
## one, with the closed form.

source("reference_python.R", local = TRUE)

## The two packages run the same solver. Measured on macOS, every problem
## here but one agrees with Python to 1e-12 or better; the exception is
## explained where it occurs.
tol <- 1e-7

check <- function(name, sol, tol_dual = tol) {
  ref <- reference_python[[name]]
  expect_identical(sol$status, ref$status, info = name)
  expect_identical(sol$iterations, ref$iterations, info = name)
  expect_equal(sol$obj_val, ref$obj_val, tolerance = tol, info = name)
  expect_equal(sol$x, ref$x, tolerance = tol, info = name)
  expect_equal(sol$z, ref$z, tolerance = tol_dual, info = name)
  expect_equal(sol$s, ref$s, tolerance = tol, info = name)
  expect_null(sol$z_x, info = name)
}

## Upper triangle, column by column, off-diagonal entries times sqrt(2).
svec <- function(M) {
  S <- M * sqrt(2)
  diag(S) <- diag(M)
  S[upper.tri(S, diag = TRUE)]
}

## The general eigenvalue routine: the symmetric one crashes with some
## linear algebra libraries on macOS.
min_eigenvalue <- function(M) {
  min(Re(eigen(M, symmetric = FALSE, only.values = TRUE)$values))
}

block_diag <- function(...) {
  blocks <- list(...)
  out <- matrix(0, sum(vapply(blocks, nrow, 1L)), sum(vapply(blocks, ncol, 1L)))
  r <- 0L
  k <- 0L
  for (B in blocks) {
    out[r + seq_len(nrow(B)), k + seq_len(ncol(B))] <- B
    r <- r + nrow(B)
    k <- k + ncol(B)
  }
  out
}

## --- Second-order cone -------------------------------------------------------
## x = (t, x1, x2): minimize t  s.t. x1 + x2 = 1, ||(x1 - 1, x2 - 2)|| <= t
soc_zero <- rbind(c(0, 1, 1))
sol <- moreau(
  q = c(1, 0, 0),
  A = rbind(soc_zero, -diag(3)),
  b = c(1, 0, -1, -2),
  cones = moreau_cones(zero = 1, soc = 3)
)
check("soc", sol)
expect_equal(sol$obj_val, sqrt(2), tolerance = 1e-6)
expect_equal(sol$x, c(sqrt(2), 0, 1), tolerance = 1e-6)

## x = (t1, t2, y1, y2, y3): minimize t1 + t2 + 0.05 ||y||^2
## s.t. ||(y1 - 1, y2 + 1, y3 - 2)|| <= t1, |y1 + y2| <= t2
sol <- moreau(
  P = diag(c(0, 0, 0.1, 0.1, 0.1)),
  q = c(1, 1, 0, 0, 0),
  A = rbind(
    c(-1, 0, 0, 0, 0),
    c(0, 0, -1, 0, 0),
    c(0, 0, 0, -1, 0),
    c(0, 0, 0, 0, -1),
    c(0, -1, 0, 0, 0),
    c(0, 0, -1, -1, 0)
  ),
  b = c(0, -1, 1, -2, 0, 0),
  cones = moreau_cones(soc = c(4, 2))
)
check("soc_two", sol)

## --- Positive semidefinite cone ----------------------------------------------
## x = svec(X), X 3 by 3: minimize tr(C X)  s.t. tr(X) = 1, X psd
C <- rbind(c(2, 1, 0), c(1, 2, 1), c(0, 1, 3))
trace_row <- rbind(c(1, 0, 1, 0, 0, 1))
sol <- moreau(
  q = svec(C),
  A = rbind(trace_row, -diag(6)),
  b = c(1, numeric(6)),
  cones = moreau_cones(zero = 1, psd = 3)
)
check("psd", sol)
expect_equal(sol$obj_val, min_eigenvalue(C), tolerance = 1e-6)

## x = lambda: maximize lambda  s.t. T - lambda I psd, T tridiagonal 4 by 4.
## The zero pattern of the slack lets the solver split the cone.
T4 <- rbind(c(4, 1, 0, 0), c(1, 3, -1, 0), c(0, -1, 2, 0.5), c(0, 0, 0.5, 1))
sol <- moreau(
  q = -1,
  A = matrix(svec(diag(4)), 10, 1),
  b = svec(T4),
  cones = moreau_cones(psd = 4)
)
check("psd_sparse", sol)
expect_equal(sol$x, min_eigenvalue(T4), tolerance = 1e-6)

## The same problem without the splitting.
sol <- moreau(
  q = -1,
  A = matrix(svec(diag(4)), 10, 1),
  b = svec(T4),
  cones = moreau_cones(psd = 4),
  control = moreau_control(ipm = moreau_ipm_control(chordal_decomposition_enable = FALSE))
)
expect_identical(sol$status, "Solved")
expect_equal(sol$x, min_eigenvalue(T4), tolerance = 1e-6)

## --- Exponential cone ---------------------------------------------------------
## x = (u1, v1, w1, u2, v2, w2): maximize u1 + u2
## s.t. v1 = 1, w1 = 2, v2 = 2, w2 = 3, w >= v exp(u / v) for each triple
exp_zero <- matrix(0, 4, 6)
exp_zero[cbind(1:4, c(2, 3, 5, 6))] <- 1
sol <- moreau(
  q = c(-1, 0, 0, -1, 0, 0),
  A = rbind(exp_zero, -diag(6)),
  b = c(1, 2, 2, 3, numeric(6)),
  cones = moreau_cones(zero = 4, exp = 2)
)
check("exp", sol)
expect_equal(sol$x[c(1, 4)], c(log(2), 2 * log(1.5)), tolerance = 1e-6)

## --- Power cone ---------------------------------------------------------------
## x = (a1, b1, c1, a2, b2, c2): maximize c1 + c2
## s.t. a1 = 2, b1 = 3, a2 = 1.5, b2 = 0.5, a^alpha b^(1 - alpha) >= |c|
pow_zero <- matrix(0, 4, 6)
pow_zero[cbind(1:4, c(1, 2, 4, 5))] <- 1
sol <- moreau(
  q = c(0, 0, -1, 0, 0, -1),
  A = rbind(pow_zero, -diag(6)),
  b = c(2, 3, 1.5, 0.5, numeric(6)),
  cones = moreau_cones(zero = 4, power = c(0.3, 0.6))
)
## The duals get a wider tolerance: on Windows they differ from the reference
## by 1.7e-5. The math library rounds differently there in the last digit,
## and at the default stopping tolerances the duals of a power cone are
## accurate to about 1e-4 only and move by up to 3e-5 with such a change.
check("power", sol, tol_dual = 1e-4)
expect_equal(sol$x[c(3, 6)], c(2^0.3 * 3^0.7, 1.5^0.6 * 0.5^0.4), tolerance = 1e-6)

## --- Generalized power cone ---------------------------------------------------
## x = (p1, p2, p3, w1, w2): maximize w1 + w2
## s.t. p = (1, 2, 3), p1^0.2 p2^0.3 p3^0.5 >= ||w||
gp_alpha <- c(0.2, 0.3, 0.5)
gp_zero <- cbind(diag(3), matrix(0, 3, 2))
gp <- list(list(alpha = gp_alpha, dim2 = 2))
sol <- moreau(
  q = c(0, 0, 0, -1, -1),
  A = rbind(gp_zero, -diag(5)),
  b = c(1, 2, 3, numeric(5)),
  cones = moreau_cones(zero = 3, gen_power = gp)
)
check("gen_power", sol)
expect_equal(sol$x[4:5], rep(2^0.3 * 3^0.5 / sqrt(2), 2), tolerance = 1e-6)

## --- All slack cones in one problem -------------------------------------------
## Variables: the blocks of the problems above and the two variables of a
## linear program, side by side. Rows: all equality rows, then the inequality
## rows of the linear program, then the cone rows in the order the solver
## requires.
lp_rows <- rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1))
A_zero <- cbind(block_diag(soc_zero, trace_row, exp_zero, pow_zero, gp_zero), matrix(0, 13, 2))
A_nonneg <- cbind(matrix(0, 4, 26), lp_rows)
A_cone <- cbind(-diag(26), matrix(0, 26, 2))
sol <- moreau(
  q = c(c(1, 0, 0), svec(C), c(-1, 0, 0, -1, 0, 0), c(0, 0, -1, 0, 0, -1),
        c(0, 0, 0, -1, -1), c(-1, -1)),
  A = rbind(A_zero, A_nonneg, A_cone),
  b = c(1, 1, c(1, 2, 2, 3), c(2, 3, 1.5, 0.5), c(1, 2, 3), c(4, 6, 0, 0),
        ## The second-order cone holds (t, x1 - 1, x2 - 2).
        c(0, -1, -2), numeric(23)),
  cones = moreau_cones(zero = 13, nonneg = 4, soc = 3, psd = 3, exp = 2,
                       power = c(0.3, 0.6), gen_power = gp)
)
## The duals get a wider tolerance here. At the default stopping tolerances
## the solver's duals of the exponential and power cones are within about
## 4e-5 of their exact values, in R and in Python, on this problem and on
## the single-cone problems above. With the semidefinite block the two
## packages differ from each other by up to 2.3e-5 in those duals; without
## it (the next problem) they agree to the last digits.
check("all_slack", sol, tol_dual = 1e-4)
## The exact duals of the rows v1 = 1 and w1 = 2: the derivatives of
## u = v log(w / v).
expect_equal(sol$z[3:4], c(log(2) - 1, 0.5), tolerance = 1e-4)
expect_equal(
  sol$obj_val,
  sqrt(2) + min_eigenvalue(C) - log(2) - 2 * log(1.5) -
    2^0.3 * 3^0.7 - 1.5^0.6 * 0.5^0.4 - sqrt(2) * 2^0.3 * 3^0.5 - 2.8,
  tolerance = 1e-6
)

## The same without the semidefinite block.
sol_np <- moreau(
  q = c(c(1, 0, 0), c(-1, 0, 0, -1, 0, 0), c(0, 0, -1, 0, 0, -1),
        c(0, 0, 0, -1, -1), c(-1, -1)),
  A = rbind(
    cbind(block_diag(soc_zero, exp_zero, pow_zero, gp_zero), matrix(0, 12, 2)),
    cbind(matrix(0, 4, 20), lp_rows),
    cbind(-diag(20), matrix(0, 20, 2))
  ),
  b = c(1, c(1, 2, 2, 3), c(2, 3, 1.5, 0.5), c(1, 2, 3), c(4, 6, 0, 0),
        c(0, -1, -2), numeric(17)),
  cones = moreau_cones(zero = 12, nonneg = 4, soc = 3, exp = 2,
                       power = c(0.3, 0.6), gen_power = gp)
)
## On the machine of the reference the duals agree to the last digits. On
## Windows they differ by 1e-5, for the reason given at the power cone
## problem.
check("all_but_psd", sol_np, tol_dual = 1e-4)

## Sparse input gives the same answer.
if (requireNamespace("Matrix", quietly = TRUE)) {
  sol_sparse <- moreau(
    q = c(c(1, 0, 0), svec(C), c(-1, 0, 0, -1, 0, 0), c(0, 0, -1, 0, 0, -1),
          c(0, 0, 0, -1, -1), c(-1, -1)),
    A = Matrix::Matrix(rbind(A_zero, A_nonneg, A_cone), sparse = TRUE),
    b = c(1, 1, c(1, 2, 2, 3), c(2, 3, 1.5, 0.5), c(1, 2, 3), c(4, 6, 0, 0),
          c(0, -1, -2), numeric(23)),
    cones = moreau_cones(zero = 13, nonneg = 4, soc = 3, psd = 3, exp = 2,
                         power = c(0.3, 0.6), gen_power = gp)
  )
  expect_identical(sol_sparse$x, sol$x)
}
