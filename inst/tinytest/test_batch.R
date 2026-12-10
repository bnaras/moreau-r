## Batches of problems, warm starts, and an infinite right-hand side. Each
## case is the case of the same name in dev/ref_batch.py, and is compared
## with the result of Moreau's Python package (reference_python_batch.R).
## Batched quantities have one problem per column.

source("reference_python_batch.R", local = TRUE)
ref_all <- reference_python_batch

tol <- 1e-7

check <- function(name, sol) {
  ref <- ref_all[[name]]
  expect_identical(sol$status, ref$status, info = name)
  expect_identical(sol$iterations, ref$iterations, info = name)
  expect_equal(sol$obj_val, ref$obj_val, tolerance = tol, info = name)
  expect_equal(sol$x, ref$x, tolerance = tol, info = name)
  expect_equal(sol$z, ref$z, tolerance = tol, info = name)
  expect_equal(sol$s, ref$s, tolerance = tol, info = name)
}

## minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = b1, x1 <= b2, x2 <= b3
P <- diag(2)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
cones <- moreau_cones(zero = 1, nonneg = 2)
q <- c(2, 1)
b <- c(1, 0.7, 0.7)
qs <- cbind(c(2, 1), c(0, 1), c(-1, 1), c(1, -3))
bs <- cbind(b, b, b, c(1, 0.9, 0.4))

## --- Four problems that share P and A ---------------------------------------------
solver <- moreau_compiled_solver(P, A, cones, batch_size = 4)
sol <- moreau_solve(solver, qs, bs)
check("batch_shared", sol)
expect_inherits(sol, "moreau_batch_solution")
expect_identical(dim(sol$x), c(2L, 4L))
expect_identical(dim(sol$z), c(3L, 4L))
expect_identical(dim(sol$s), c(3L, 4L))
expect_null(sol$z_x)
expect_identical(length(sol$obj_val), 4L)

## Every column is the solution of that problem solved alone.
for (k in 1:4) {
  alone <- moreau(P, qs[, k], A, bs[, k], cones)
  expect_equal(sol$x[, k], alone$x, tolerance = 1e-9, info = k)
  expect_equal(sol$z[, k], alone$z, tolerance = 1e-9, info = k)
  expect_identical(sol$iterations[k], alone$iterations, info = k)
}

## The solver can be used again, and dimnames do not matter.
expect_identical(moreau_solve(solver, qs, unname(bs))$x, sol$x)

## The batch runs on the threads the settings allow.
expect_identical(solver$ptr$num_threads(), moreau_control()$threads)
one_thread <- moreau_compiled_solver(P, A, cones, batch_size = 4,
                                     control = moreau_control(threads = 1))
expect_identical(one_thread$ptr$num_threads(), 1L)
expect_identical(moreau_solve(one_thread, qs, bs)$x, sol$x)

## A batch of one takes vectors.
single <- moreau_compiled_solver(P, A, cones)
sol1 <- moreau_solve(single, q, b)
expect_identical(dim(sol1$x), c(2L, 1L))
expect_equal(sol1$x[, 1], moreau(P, q, A, b, cones)$x, tolerance = 1e-9)

## --- The sparsity patterns -----------------------------------------------------------
pat <- moreau_pattern(solver)
expect_identical(unname(pat$P), cbind(1:2, 1:2))
expect_identical(unname(pat$A), cbind(c(1L, 1L, 2L, 3L), c(1L, 2L, 1L, 2L)))
expect_identical(colnames(pat$A), c("row", "col"))
expect_identical(A[pat$A], c(1, 1, 1, 1))
expect_identical(moreau_pattern(moreau_solver(P, q, A, b, cones)), pat)

## --- Matrices from pattern values ----------------------------------------------------
## The values of a matrix, in the order of the pattern, give the matrix back.
expect_identical(moreau_as_matrix(solver, A[pat$A]), A)
expect_identical(moreau_as_matrix(solver, P[pat$P], "P"), P)
## Zero outside the pattern.
expect_identical(moreau_as_matrix(solver, c(1, 2, 3, 4)), rbind(c(1, 2), c(3, 0), c(0, 4)))
## One matrix per problem.
mats <- moreau_as_matrix(solver, cbind(c(1, 2, 3, 4), c(5, 6, 7, 8)))
expect_identical(length(mats), 2L)
expect_identical(mats[[1]], rbind(c(1, 2), c(3, 0), c(0, 4)))
expect_identical(mats[[2]], rbind(c(5, 6), c(7, 0), c(0, 8)))
## No quadratic term: P has no entries.
no_P <- moreau_compiled_solver(A = A, cones = cones)
expect_identical(moreau_as_matrix(no_P, numeric(0), "P"), matrix(0, 2, 2))

if (requireNamespace("Matrix", quietly = TRUE)) {
  S <- moreau_as_matrix(solver, c(1, 2, 3, 4), sparse = TRUE)
  expect_true(inherits(S, "sparseMatrix"))
  expect_identical(unname(as.matrix(S)), rbind(c(1, 2), c(3, 0), c(0, 4)))
  ## A zero at an entry of the pattern stays a stored entry.
  expect_identical(length(moreau_as_matrix(solver, c(1, 0, 3, 4), sparse = TRUE)@x), 4L)

  ## The default follows the matrices the solver was created with.
  M <- Matrix::sparseMatrix(i = c(1, 1, 2, 3), j = c(1, 2, 1, 2), x = c(1, 2, 3, 4))
  from_sparse <- moreau_compiled_solver(
    Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(1, 1)), M, cones
  )
  expect_true(inherits(moreau_as_matrix(from_sparse, c(1, 2, 3, 4)), "sparseMatrix"))
  expect_true(inherits(moreau_as_matrix(from_sparse, c(1, 1), "P"), "sparseMatrix"))
  expect_true(is.matrix(moreau_as_matrix(from_sparse, c(1, 2, 3, 4), sparse = FALSE)))
  ## The order of the pattern is by row; the x slot of M is by column.
  M_values <- M[moreau_pattern(from_sparse)$A]
  expect_identical(M_values, c(1, 2, 3, 4))
  expect_identical(M@x, c(1, 3, 2, 4))
  expect_identical(unname(as.matrix(moreau_as_matrix(from_sparse, M_values))),
                   unname(as.matrix(M)))
}

expect_error(moreau_as_matrix(solver, 1:3), "4 entries")
expect_error(moreau_as_matrix(solver, matrix(1, 3, 2)), "3 rows")
expect_error(moreau_as_matrix(solver, 1:4, "P"), "2 entries")
expect_error(moreau_as_matrix(solver, letters[1:4]), "numeric")
expect_error(moreau_as_matrix(solver, 1:4, sparse = NA), "sparse")
expect_error(moreau_as_matrix(1, 1:4), "moreau_solver")

## --- Four problems with their own values of P and A ----------------------------------
P_values <- cbind(c(1, 1), c(2, 1), c(1, 3), c(0.5, 0.5))
A_values <- cbind(c(1, 1, 1, 1), c(1, 2, 1, 1), c(2, 1, 1, 1), c(1, 1, 1, 2))
expect_identical(moreau_setup(solver, P_values, A_values), solver)
sol <- moreau_solve(solver, qs, bs)
check("batch_values", sol)
for (k in 1:4) {
  Ak <- A
  Ak[pat$A] <- A_values[, k]
  alone <- moreau(diag(P_values[, k]), qs[, k], Ak, bs[, k], cones)
  expect_equal(sol$x[, k], alone$x, tolerance = 1e-9, info = k)
}

## One vector of values is used for all problems, next to values per problem.
moreau_setup(solver, P_values = c(2, 2), A_values = A_values)
sol <- moreau_solve(solver, qs, bs)
for (k in 1:4) {
  Ak <- A
  Ak[pat$A] <- A_values[, k]
  alone <- moreau(2 * diag(2), qs[, k], Ak, bs[, k], cones)
  expect_equal(sol$x[, k], alone$x, tolerance = 1e-9, info = k)
}

## Without values, the matrices the solver was created with are back.
moreau_setup(solver)
check("batch_shared", moreau_solve(solver, qs, bs))

## --- Two problems, the second one infeasible -------------------------------------------
## minimize x  s.t. x <= b1, -x <= b2
mix_A <- matrix(c(1, -1), 2, 1)
mix_cones <- moreau_cones(nonneg = 2)
mix_q <- matrix(1, 1, 2)
mix_b <- cbind(c(1, 0), c(-1, 0))
mix_solver <- moreau_compiled_solver(A = mix_A, cones = mix_cones, batch_size = 2)
mix_cold <- moreau_solve(mix_solver, mix_q, mix_b)
check("batch_mixed", mix_cold)
expect_identical(mix_cold$status, c("Solved", "PrimalInfeasible"))

## --- Warm starts -----------------------------------------------------------------------
one <- moreau_solver(P, q, A, b, cones)
cold <- moreau_solve(one)
warm <- moreau_solve(one, warm_start = cold)
check("warm_single", warm)
expect_true(warm$iterations < cold$iterations)
## A list does as well as a solution.
from_list <- moreau_solve(one, warm_start = list(x = cold$x, z = cold$z, s = cold$s))
expect_identical(from_list$x, warm$x)
expect_identical(from_list$iterations, warm$iterations)

cold4 <- moreau_solve(solver, qs, bs)
warm4 <- moreau_solve(solver, qs, bs, warm_start = cold4)
check("warm_batch", warm4)
expect_true(all(warm4$iterations < cold4$iterations))

## No status is accepted after a warm start: the solve is always repeated
## without it, and the result is the cold one.
picky <- moreau_solver(
  P, q, A, b, cones,
  control = moreau_control(ipm = moreau_ipm_control(warm_start_no_retry = character()))
)
cold <- moreau_solve(picky)
expect_warning(retried <- moreau_solve(picky, warm_start = cold), "warm-started solve")
check("warm_retry_single", retried)
expect_identical(retried$x, cold$x)
expect_identical(retried$iterations, cold$iterations)

## In a batch only the problems that did not work are repeated: here the
## infeasible one. The other keeps its warm-started result.
expect_warning(
  mix_retried <- moreau_solve(mix_solver, mix_q, mix_b, warm_start = mix_cold),
  "problem 2"
)
check("warm_retry_batch", mix_retried)
expect_true(mix_retried$iterations[1] < mix_cold$iterations[1])
expect_identical(mix_retried$x[, 2], mix_cold$x[, 2])
## One problem is repeated: the warning is in the singular.
expect_warning(
  moreau_solve(mix_solver, mix_q, mix_b, warm_start = mix_cold),
  "for\\s+problem\\s+2;\\s+solving\\s+it\\s+again"
)

## The values of z and s of a warm start are not checked. With NaN in z the
## solver ends with a numerical error, and the problems concerned are solved
## again: here two of four, which the warning names in the plural.
nan4 <- list(x = cold4$x, z = cold4$z, s = cold4$s)
nan4$z[, c(1, 3)] <- NaN
expect_warning(
  nan_retried <- moreau_solve(solver, qs, bs, warm_start = nan4),
  "NumericalError.*for\\s+problems\\s+1\\s+and\\s+3;\\s+solving\\s+them\\s+again"
)
expect_identical(nan_retried$status, cold4$status)
expect_identical(nan_retried$x[, c(1, 3)], cold4$x[, c(1, 3)])
expect_identical(nan_retried$x[, c(2, 4)], warm4$x[, c(2, 4)])
expect_identical(nan_retried$iterations, ifelse(1:4 %in% c(1, 3), cold4$iterations, warm4$iterations))
## The same for an infinite value in s.
inf4 <- list(x = cold4$x, z = cold4$z, s = replace(cold4$s, 1, Inf))
expect_warning(inf_retried <- moreau_solve(solver, qs, bs, warm_start = inf4), "NumericalError")
expect_identical(inf_retried$status, cold4$status)
expect_identical(inf_retried$x[, 1], cold4$x[, 1])
## The solver is as good as before.
expect_identical(moreau_solve(solver, qs, bs)$x, cold4$x)

## A missing or infinite value in x is an error: the solver would end that
## solve and every later one with a numerical error.
for (bad in c(NaN, NA, Inf, -Inf)) {
  bad_x <- list(x = replace(cold4$x, 3, bad), z = cold4$z, s = cold4$s)
  expect_error(moreau_solve(solver, qs, bs, warm_start = bad_x),
               "warm_start\\$x.*must\\s+not\\s+contain", info = format(bad))
}
bad_x <- list(x = replace(cold$x, 1, NaN), z = cold$z, s = cold$s)
expect_error(moreau_solve(one, warm_start = bad_x), "warm_start\\$x.*missing")

## --- An infinite right-hand side ---------------------------------------------------------
## minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= Inf, x >= 0:
## the second row does not constrain.
lp_A <- rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1))
sol <- moreau(q = c(-1, -1), A = lp_A, b = c(4, Inf, 0, 0), cones = moreau_cones(nonneg = 4))
check("inf_b", sol)
expect_equal(sol$x, c(4, 0), tolerance = 1e-6)

## --- Wrong inputs ----------------------------------------------------------------------------
expect_error(moreau_compiled_solver(P, A, cones, batch_size = 0), "at least 1")
expect_error(moreau_compiled_solver(diag(3), A, cones), "2 columns")
expect_error(moreau_compiled_solver(P, A, moreau_cones(nonneg = 2)), "3 rows")
expect_error(moreau_compiled_solver(P, A, cones, b_pattern = c(TRUE, FALSE)), "length 3")
expect_error(moreau_compiled_solver(P, A, list()), "moreau_cones")
expect_error(moreau_compiled_solver(matrix(c(1, 0, 1, 1), 2, 2), A, cones), "not symmetric")

expect_error(moreau_solve(solver, qs[, 1:3], bs), "2 by 4")
expect_error(moreau_solve(solver, qs, bs[1:2, ]), "3 by 4")
expect_error(moreau_solve(solver, qs, replace(bs, 1, NA)), "missing")
expect_error(moreau_solve(solver, replace(qs, 1, Inf), bs), "infinite")
expect_error(moreau_solve(solver, "q", bs), "numeric")
expect_error(moreau_solve(list()), "moreau_compiled_solver")
expect_error(moreau_solve(one, q = qs), "Unused argument")

expect_error(moreau_setup(one), "moreau_compiled_solver")
expect_error(moreau_setup(solver, P_values = 1:3), "sparsity pattern")
expect_error(moreau_setup(solver, A_values = matrix(1, 4, 3)), "4 by 4")
expect_error(moreau_setup(solver, A_values = c(1, NA, 1, 1)), "missing or infinite")

## Both triangles of P must agree in every problem.
full <- moreau_compiled_solver(matrix(1, 2, 2) + diag(2), A, cones, batch_size = 2)
expect_identical(unname(moreau_pattern(full)$P), cbind(c(1L, 1L, 2L, 2L), c(1L, 2L, 1L, 2L)))
expect_error(
  moreau_setup(full, P_values = cbind(c(2, 1, 1, 2), c(2, 1, 0.5, 2))),
  "symmetric"
)

expect_error(moreau_solve(one, warm_start = 1:2), "x.*z.*s")
expect_error(moreau_solve(one, warm_start = list(x = 1:3, z = cold$z, s = cold$s)), "length 2")
expect_error(moreau_solve(solver, qs, bs, warm_start = cold), "2 by 4")
expect_error(moreau_ipm_control(warm_start_no_retry = "Done"), "solver statuses")
expect_error(moreau_pattern(1), "moreau_solver")
