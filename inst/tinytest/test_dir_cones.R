## Direct cones: constraints on entries of x itself. Each problem here is the
## problem of the same name in dev/ref_cones.py, and its solution is compared
## with the one Moreau's Python package gives (reference_python.R) and with
## the closed form.

source("reference_python.R", local = TRUE)

## The two packages run the same solver. Measured on macOS, every problem
## here agrees with Python to 1e-12 or better.
tol <- 1e-7

check <- function(name, sol) {
  ref <- reference_python[[name]]
  expect_identical(sol$status, ref$status, info = name)
  expect_identical(sol$iterations, ref$iterations, info = name)
  expect_equal(sol$obj_val, ref$obj_val, tolerance = tol, info = name)
  expect_equal(sol$x, ref$x, tolerance = tol, info = name)
  expect_equal(sol$z, ref$z, tolerance = tol, info = name)
  expect_equal(sol$s, ref$s, tolerance = tol, info = name)
  expect_equal(sol$z_x, ref$z_x, tolerance = tol, info = name)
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

## --- Nonnegative ---------------------------------------------------------------
## minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0 directly
sol <- moreau(
  q = c(-1, -1),
  A = rbind(c(1, 2), c(3, 1)),
  b = c(4, 6),
  cones = moreau_cones(nonneg = 2, dir_cones = moreau_dir_cone("nonneg", 1:2))
)
check("dir_nonneg", sol)
expect_equal(sol$x, c(1.6, 1.2), tolerance = 1e-6)
expect_equal(length(sol$z_x), 2L)

## A warm start takes the duals of the direct cones as well. A missing or
## infinite value there is an error: the solver would end that solve and
## every later one with a numerical error.
dir_solver <- moreau_solver(
  q = c(-1, -1),
  A = rbind(c(1, 2), c(3, 1)),
  b = c(4, 6),
  cones = moreau_cones(nonneg = 2, dir_cones = moreau_dir_cone("nonneg", 1:2))
)
dir_cold <- moreau_solve(dir_solver)
expect_identical(moreau_solve(dir_solver, warm_start = dir_cold)$status, "Solved")
for (bad in c(NaN, NA, Inf, -Inf)) {
  bad_start <- list(x = dir_cold$x, z = dir_cold$z, s = dir_cold$s,
                    z_x = replace(dir_cold$z_x, 1, bad))
  expect_error(moreau_solve(dir_solver, warm_start = bad_start),
               "warm_start\\$z_x.*must\\s+not\\s+contain", info = format(bad))
}
## The solver is as good as before. Not to the last digit: here a second
## solve on one solver object differs from the first by one unit in the last
## place, with or without a warm start in between.
dir_again <- moreau_solve(dir_solver)
expect_identical(dir_again$status, "Solved")
expect_equal(dir_again$x, dir_cold$x, tolerance = 1e-12)

## minimize ||x - c||^2 / 2  s.t. x >= 0 directly; no rows at all
sol <- moreau(
  P = diag(3),
  q = c(1, -2, 0.5),
  A = matrix(0, 0, 3),
  b = numeric(0),
  cones = moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:3))
)
check("dir_nonneg_no_rows", sol)
expect_equal(sol$x, c(0, 2, 0), tolerance = 1e-6)

## --- Second-order ----------------------------------------------------------------
## x = (y1, t, y2): minimize t  s.t. y1 + y2 = -2, ||(y1, y2)|| <= t directly.
## The cone lists t first, so the indices are not in increasing order.
sol <- moreau(
  q = c(0, 1, 0),
  A = rbind(c(1, 0, 1)),
  b = -2,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("soc", c(2, 1, 3)))
)
check("dir_soc", sol)
expect_equal(sol$x, c(-1, sqrt(2), -1), tolerance = 1e-6)

## --- Positive semidefinite -------------------------------------------------------
## x = svec(X): minimize tr(C X)  s.t. tr(X) = 1, X psd directly
C <- rbind(c(2, 1, 0), c(1, 2, 1), c(0, 1, 3))
trace_row <- rbind(c(1, 0, 1, 0, 0, 1))
sol <- moreau(
  q = svec(C),
  A = trace_row,
  b = 1,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("psd", 1:6))
)
check("dir_psd", sol)
expect_equal(sol$obj_val, min_eigenvalue(C), tolerance = 1e-6)

## --- Exponential -------------------------------------------------------------------
## x = (u, v, w): maximize u  s.t. v = 1, w = 2, w >= v exp(u / v) directly
sol <- moreau(
  q = c(-1, 0, 0),
  A = rbind(c(0, 1, 0), c(0, 0, 1)),
  b = c(1, 2),
  cones = moreau_cones(zero = 2, dir_cones = moreau_dir_cone("exp", 1:3))
)
check("dir_exp", sol)
expect_equal(sol$x, c(log(2), 1, 2), tolerance = 1e-6)

## --- Power -------------------------------------------------------------------------
## x = (a, b, c): maximize c  s.t. a = 2, b = 3, a^0.3 b^0.7 >= |c| directly
sol <- moreau(
  q = c(0, 0, -1),
  A = rbind(c(1, 0, 0), c(0, 1, 0)),
  b = c(2, 3),
  cones = moreau_cones(zero = 2, dir_cones = moreau_dir_cone("power", 1:3, alpha = 0.3))
)
check("dir_power", sol)
expect_equal(sol$x, c(2, 3, 2^0.3 * 3^0.7), tolerance = 1e-6)

## --- Generalized power -------------------------------------------------------------
## x = (p1, p2, p3, w1, w2): maximize w1 + w2  s.t. p = (1, 2, 3), cone directly
gp_alpha <- c(0.2, 0.3, 0.5)
sol <- moreau(
  q = c(0, 0, 0, -1, -1),
  A = cbind(diag(3), matrix(0, 3, 2)),
  b = c(1, 2, 3),
  cones = moreau_cones(
    zero = 3,
    dir_cones = moreau_dir_cone("gen_power", 1:5, alpha = gp_alpha, dim2 = 2)
  )
)
check("dir_gen_power", sol)
expect_equal(sol$x[4:5], rep(2^0.3 * 3^0.5 / sqrt(2), 2), tolerance = 1e-6)

## --- Direct cones next to a slack cone ---------------------------------------------
## x = (svec(X), y1, y2, t, v1, v2): minimize tr(C X) + y1 + 2 y2 + t
## s.t. tr(X) = 1, y1 + y2 = 1, v1 + v2 = -2,
##      X psd through rows of A, ||v|| <= t and y >= 0 directly
mix_zero <- matrix(0, 3, 11)
mix_zero[1, 1:6] <- trace_row
mix_zero[2, 7:8] <- 1
mix_zero[3, 10:11] <- 1
sol <- moreau(
  q = c(svec(C), 1, 2, 1, 0, 0),
  A = rbind(mix_zero, cbind(-diag(6), matrix(0, 6, 5))),
  b = c(1, 1, -2, numeric(6)),
  cones = moreau_cones(
    zero = 3, psd = 3,
    dir_cones = list(moreau_dir_cone("soc", 9:11), moreau_dir_cone("nonneg", 7:8))
  )
)
check("dir_mixed", sol)
expect_equal(sol$obj_val, min_eigenvalue(C) + 1 + sqrt(2), tolerance = 1e-6)
## The duals follow the order of dir_cones: three for the second-order cone,
## then two for the nonnegative entries.
expect_equal(length(sol$z_x), 5L)

## --- Describing direct cones ---------------------------------------------------------
d <- moreau_dir_cone("psd", 1:6)
expect_identical(d$psd_k, 3L)
expect_identical(moreau_dir_cone(indices = 4)$kind, "nonneg")
expect_identical(
  moreau:::cones_num_direct(moreau_cones(
    dir_cones = list(moreau_dir_cone("soc", 1:3), moreau_dir_cone("nonneg", 5))
  )),
  4L
)
## Direct cones take no rows.
expect_identical(
  moreau:::cones_num_rows(moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1:2))),
  0L
)
## Indices are 0-based on the solver's side.
enc <- moreau:::cones_encode_direct(moreau_cones(
  dir_cones = list(moreau_dir_cone("power", c(3, 1, 2), alpha = 0.25),
                   moreau_dir_cone("gen_power", 4:7, alpha = c(0.5, 0.5), dim2 = 2))
))
expect_identical(enc$types, c(5L, 6L))
expect_identical(enc$nidx, c(3L, 4L))
expect_identical(enc$dims, c(0L, 2L))
expect_identical(enc$nalpha, c(1L, 2L))
expect_identical(enc$indices, c(2L, 0L, 1L, 3L, 4L, 5L, 6L))
expect_identical(enc$alphas, c(0.25, 0.5, 0.5))

expect_error(moreau_dir_cone("box", 1:2), "must be one of")
expect_error(moreau_dir_cone("nonneg", integer()), "nonempty")
expect_error(moreau_dir_cone("nonneg", 0:1), "at least 1")
expect_error(moreau_dir_cone("nonneg", c(1, 1)), "duplicates")
expect_error(moreau_dir_cone("nonneg", 1:2, alpha = 0.5), "not used")
expect_error(moreau_dir_cone("soc", 1:3, dim2 = 1), "not used")
expect_error(moreau_dir_cone("soc", 1), "at least 2 indices")
expect_error(moreau_dir_cone("psd", 1:5), "cannot take 5 indices")
expect_error(moreau_dir_cone("exp", 1:4), "exactly 3 indices")
expect_error(moreau_dir_cone("power", 1:3), "strictly between 0 and 1")
expect_error(moreau_dir_cone("power", 1:3, alpha = 1), "strictly between 0 and 1")
expect_error(moreau_dir_cone("power", 1:2, alpha = 0.5), "exactly 3 indices")
expect_error(moreau_dir_cone("gen_power", 1:4, alpha = c(0.5, 0.6), dim2 = 2), "sum to 1")
expect_error(moreau_dir_cone("gen_power", 1:4, alpha = c(0.5, 0.5)), "dim2")
expect_error(moreau_dir_cone("gen_power", 1:5, alpha = c(0.5, 0.5), dim2 = 2), "not 5")

expect_error(moreau_cones(dir_cones = list(1:3)), "moreau_dir_cone")
expect_error(
  moreau_cones(dir_cones = list(moreau_dir_cone("nonneg", 1:2), moreau_dir_cone("soc", 2:4))),
  "Entry 2"
)
## An index beyond the number of variables is found when the problem is built.
expect_error(
  moreau(q = c(-1, -1), A = rbind(c(1, 2), c(3, 1)), b = c(4, 6),
         cones = moreau_cones(nonneg = 2, dir_cones = moreau_dir_cone("nonneg", 2:3))),
  "entry 3"
)
