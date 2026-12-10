## The active-set method for quadratic programs. Each case with a reference
## is the case of the same name in dev/ref_active_set.py, and is compared
## with the result of Moreau's Python package
## (reference_python_active_set.R). Batched quantities have one problem per
## column.

source("reference_python_active_set.R", local = TRUE)
ref_all <- reference_python_active_set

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

check_grad <- function(name, g, prefix = "") {
  ref <- ref_all[[name]]
  for (field in c("dq", "db", "dP_values", "dA_values")) {
    expect_equal(g[[field]], ref[[paste0(prefix, field)]], tolerance = tol,
                 info = paste(name, prefix, field))
  }
}

as_control <- function(...) moreau_control(solver = "active_set", ...)

## minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = b1, x1 <= b2, x2 <= b3
P <- diag(2)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
cones <- moreau_cones(zero = 1, nonneg = 2)
q <- c(2, 1)
b <- c(1, 0.7, 0.7)
qs <- cbind(c(2, 1), c(0, 1), c(-1, 1), c(1, -3))
bs <- cbind(b, b, b, c(1, 0.9, 0.4))

## minimize ||x - c||^2 / 2  s.t. sum(x) = 1, x >= 0
c5 <- c(0.9, -0.4, 0.3, -0.8, 0.5)
P5 <- diag(5)
A5 <- rbind(rep(1, 5), -diag(5))
b5 <- c(1, rep(0, 5))
cones5 <- moreau_cones(zero = 1, nonneg = 5)

## minimize -x1 - x2  s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6, x >= 0
lp_A <- rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1))
lp_q <- c(-1, -1)
lp_b <- c(4, 6, 0, 0)
lp_cones <- moreau_cones(nonneg = 4)

## --- Single problems -----------------------------------------------------------------
sol <- moreau(P, q, A, b, cones, control = as_control())
check("qp", sol)
expect_inherits(sol, "moreau_solution")
expect_null(sol$z_x)
## One objective value is reported, and no residuals.
expect_identical(sol$obj_val_dual, sol$obj_val)
expect_true(is.na(sol$r_prim))
expect_true(is.na(sol$r_dual))
expect_true(sol$solve_time >= 0)
## The interior point method finds the same point.
ipm <- moreau(P, q, A, b, cones)
expect_equal(sol$x, ipm$x, tolerance = 1e-7)
expect_equal(sol$z, ipm$z, tolerance = 1e-6)

check("qp5", moreau(P5, -c5, A5, b5, cones5, control = as_control()))
check("lp", moreau(NULL, lp_q, lp_A, lp_b, lp_cones, control = as_control()))
check("lp", moreau(matrix(0, 2, 2), lp_q, lp_A, lp_b, lp_cones, control = as_control()))

P_off <- rbind(c(2, 0.5), c(0.5, 1))
check("qp_offdiag", moreau(P_off, q, A, b, cones, control = as_control()))

## Sparse input gives the same result.
if (requireNamespace("Matrix", quietly = TRUE)) {
  sparse <- moreau(Matrix::Matrix(P_off, sparse = TRUE), q, Matrix::Matrix(A, sparse = TRUE),
                   b, cones, control = as_control())
  check("qp_offdiag", sparse)
}

## Infeasible: x <= 0 and -x <= -1
check("infeasible", moreau(diag(1), 1, rbind(1, -1), c(0, -1), moreau_cones(nonneg = 2),
                           control = as_control()))

## An infinite right-hand side: the second inequality does not constrain.
check("inf_b", moreau(NULL, lp_q, lp_A, c(4, Inf, 0, 0), lp_cones, control = as_control()))

## --- Settings ------------------------------------------------------------------------
## Without active-set settings the iteration limit is max_iter.
check("iter_max_iter", moreau(P5, -c5, A5, b5, cones5, control = as_control(max_iter = 1)))
## With active-set settings it is their iter_limit, and max_iter is not used.
check("iter_settings_default",
      moreau(P5, -c5, A5, b5, cones5,
             control = as_control(max_iter = 1, active_set = moreau_active_set_control())))
check("iter_settings_limit",
      moreau(P5, -c5, A5, b5, cones5,
             control = as_control(active_set = moreau_active_set_control(iter_limit = 1))))

## --- A problem without constraints -----------------------------------------------------
## x = -q / P. The arrays of the constraints are empty, which the solve, a
## warm-started solve and both derivatives must cope with.
free_P <- c(2, 4)
free_q <- c(1, -2)
for (method in c("exact", "smoothed")) {
  free <- moreau_solver(
    diag(free_P), free_q, matrix(0, 0, 2), numeric(0), moreau_cones(),
    control = as_control(enable_grad = TRUE,
                         active_set = moreau_active_set_control(diff_method = method))
  )
  free_cold <- moreau_solve(free)
  expect_identical(free_cold$status, "Solved", info = method)
  expect_equal(free_cold$x, -free_q / free_P, tolerance = 1e-9, info = method)
  free_warm <- moreau_solve(free, warm_start = free_cold)
  expect_identical(free_warm$status, "Solved", info = method)
  expect_equal(free_warm$x, free_cold$x, tolerance = 1e-9, info = method)
  g <- moreau_backward(free, dx = c(1, 1))
  expect_equal(g$dq, -1 / free_P, tolerance = 1e-6, info = method)
  expect_identical(length(g$db), 0L, info = method)
}

## The defaults of moreau_active_set_control() are the defaults of the C++
## solver. Two settings of the C++ solver are not in it: the time limit,
## which comes from moreau_control(), and the thread limit, which comes
## from `threads`.
cxx <- moreau:::moreau_active_set_default_settings()
r_defaults <- unclass(moreau_active_set_control())
expect_identical(sort(names(r_defaults)), sort(setdiff(names(cxx), c("time_limit", "max_threads"))))
for (name in names(r_defaults)) {
  expect_equal(r_defaults[[name]], cxx[[name]], info = name)
}
expect_identical(cxx$max_threads, 0L)

enc <- moreau:::control_encode_active_set(as_control(), threads = 3L)
expect_identical(enc, list(iter_limit = 200L, max_threads = 3L))
enc <- moreau:::control_encode_active_set(
  as_control(time_limit = 5, active_set = moreau_active_set_control()), threads = 1L
)
expect_identical(enc$iter_limit, 10000L)
expect_identical(enc$time_limit, 5)
expect_true(all(names(cxx) %in% names(enc)))

## --- Batches -------------------------------------------------------------------------
two <- as_control(threads = 2)
solver <- moreau_compiled_solver(P, A, cones, batch_size = 4, control = two)
sol <- moreau_solve(solver, qs, bs)
check("batch_shared", sol)
expect_inherits(sol, "moreau_batch_solution")
expect_identical(dim(sol$x), c(2L, 4L))
expect_null(sol$z_x)
expect_true(all(is.na(sol$r_prim)))
## Every column is the solution of that problem solved alone.
for (k in 1:4) {
  alone <- moreau(P, qs[, k], A, bs[, k], cones, control = as_control())
  expect_equal(sol$x[, k], alone$x, tolerance = 1e-12, info = k)
  expect_identical(sol$iterations[k], alone$iterations, info = k)
}
## The solver can be used again.
expect_identical(moreau_solve(solver, qs, bs)$x, sol$x)

## Values of P and A per problem.
pat <- moreau_pattern(solver)
P_values <- cbind(c(1, 1), c(2, 1), c(1, 3), c(0.5, 0.5))
A_values <- cbind(c(1, 1, 1, 1), c(1, 2, 1, 1), c(2, 1, 1, 1), c(1, 1, 1, 2))
moreau_setup(solver, P_values = P_values, A_values = A_values)
check("batch_values", moreau_solve(solver, qs, bs))
## Values of P per problem, one A for all.
moreau_setup(solver, P_values = P_values)
check("batch_p_values", moreau_solve(solver, qs, bs))
## Back to the matrices the solver was created with.
moreau_setup(solver)
check("batch_shared", moreau_solve(solver, qs, bs))

## Two problems, the second one infeasible.
mix <- moreau_compiled_solver(diag(1), rbind(1, -1), moreau_cones(nonneg = 2),
                              batch_size = 2, control = two)
check("batch_mixed", moreau_solve(mix, rbind(c(1, 1)), cbind(c(1, 0), c(-1, 0))))

## --- Threads -------------------------------------------------------------------------
## A batch runs on `threads` threads, or on one per problem if that is less.
expect_identical(solver$ptr$num_threads(), 2L)
one <- moreau_compiled_solver(P, A, cones, batch_size = 4, control = as_control(threads = 1))
expect_identical(one$ptr$num_threads(), 1L)
expect_identical(moreau_solve(one, qs, bs)$x, sol$x)
three <- moreau_compiled_solver(P, A, cones, batch_size = 2, control = as_control(threads = 3))
expect_identical(three$ptr$num_threads(), 2L)
## One problem runs on the calling thread.
expect_identical(moreau_solver(P, q, A, b, cones, control = as_control(threads = 8))$ptr$num_threads(), 1L)
## The default limit obeys OMP_THREAD_LIMIT.
old <- options(moreau.threads = NULL)
old_limit <- Sys.getenv("OMP_THREAD_LIMIT", unset = NA)
Sys.setenv(OMP_THREAD_LIMIT = "1")
capped <- moreau_compiled_solver(P, A, cones, batch_size = 4, control = as_control())
expect_identical(capped$ptr$num_threads(), 1L)
if (is.na(old_limit)) Sys.unsetenv("OMP_THREAD_LIMIT") else Sys.setenv(OMP_THREAD_LIMIT = old_limit)
options(old)

## --- Verbose output ------------------------------------------------------------------
## The progress text goes through R, so R can capture it.
out <- capture.output(
  verbose <- moreau(P, q, A, b, cones, control = as_control(verbose = TRUE))
)
expect_identical(verbose$x, moreau(P, q, A, b, cones, control = as_control())$x)
expect_true(any(grepl("Active-Set QP Solver", out, fixed = TRUE)))
expect_true(any(grepl("variables     = 2", out, fixed = TRUE)))
expect_true(any(grepl("parallelism: 1 threads", out, fixed = TRUE)))
expect_true(any(grepl("status        = 1 solved", out, fixed = TRUE)))
out <- capture.output(
  moreau_compiled_solver(P, A, cones, batch_size = 4, control = as_control(verbose = TRUE, threads = 2))
)
expect_true(any(grepl("batch size: 4", out, fixed = TRUE)))
expect_true(any(grepl("parallelism: 2 threads", out, fixed = TRUE)))
## A solver that is not verbose prints nothing.
expect_identical(capture.output(invisible(moreau(P, q, A, b, cones, control = as_control()))),
                 character(0))

## --- Warm starts ---------------------------------------------------------------------
solver5 <- moreau_solver(P5, -c5, A5, b5, cones5, control = as_control())
cold <- moreau_solve(solver5)
check("qp5", cold)
warm <- moreau_solve(solver5, warm_start = cold)
check("warm_single", warm)
expect_true(warm$iterations < cold$iterations)

solver <- moreau_compiled_solver(P, A, cones, batch_size = 4, control = two)
cold <- moreau_solve(solver, qs, bs)
check("warm_batch", moreau_solve(solver, qs, bs, warm_start = cold))

## No status is accepted after a warm start: the solve is repeated cold. The
## statuses are a setting of the interior point method, which applies to the
## active-set method too, as in Moreau's Python package.
retry <- moreau_solver(P5, -c5, A5, b5, cones5,
                       control = as_control(ipm = moreau_ipm_control(warm_start_no_retry = character())))
cold <- moreau_solve(retry)
expect_warning(retried <- moreau_solve(retry, warm_start = cold), "solving again")
check("warm_retry_single", retried)

## --- Gradients -----------------------------------------------------------------------
grad <- as_control(enable_grad = TRUE)
solver <- moreau_solver(P, q, A, b, cones, control = grad)
sol <- moreau_solve(solver)
check("grad_single", sol)
g <- moreau_backward(solver, dx = c(1, 0))
check_grad("grad_single", g)
expect_identical(names(g), c("dP_values", "dq", "dA_values", "db"))
g <- moreau_backward(solver, dx = c(0.3, -0.2), dz = c(0.1, 0.2, -0.1), ds = c(0.05, 0, 0.1))
check_grad("grad_single", g, prefix = "all_")

## Equality only: minimize (x1^2 + x2^2) / 2 + q' x  s.t. x1 + x2 = 1 has
## x1 = (1 - q1 + q2) / 2. With the loss x1:
solver <- moreau_solver(P, q, rbind(c(1, 1)), 1, moreau_cones(zero = 1), control = grad)
sol <- moreau_solve(solver)
check("grad_eq", sol)
g <- moreau_backward(solver, dx = c(1, 0))
check_grad("grad_eq", g)
expect_equal(g$dq, c(-0.5, 0.5), tolerance = 1e-8)
expect_equal(g$db, 0.5, tolerance = 1e-8)

## Entries of P off the diagonal: the gradients of the interior point method.
solver <- moreau_solver(P_off, q, rbind(c(1, 1)), 1, moreau_cones(zero = 1), control = grad)
sol <- moreau_solve(solver)
check("grad_offdiag", sol)
g <- moreau_backward(solver, dx = c(1, 0))
check_grad("grad_offdiag", g)
expect_equal(moreau_as_matrix(solver, g$dP_values, "P"),
             rbind(c(0.125, -0.375), c(-0.375, 0.625)), tolerance = 1e-8)

## A batch.
dxs <- cbind(c(1, 0), c(0, 1), c(1, 1), c(0.5, -0.5))
solver <- moreau_compiled_solver(P, A, cones, batch_size = 4,
                                 control = as_control(enable_grad = TRUE, threads = 2))
sol <- moreau_solve(solver, qs, bs)
check("grad_batch", sol)
g <- moreau_backward(solver, dx = dxs)
check_grad("grad_batch", g)
expect_identical(dim(g$dA_values), c(4L, 4L))

## The exact and the smoothed derivative.
dx5 <- c(1, 0.5, -0.5, 0.25, 0)
solver <- moreau_solver(P5, -c5, A5, b5, cones5, control = grad)
check("grad_exact5", moreau_solve(solver))
exact <- moreau_backward(solver, dx = dx5)
check_grad("grad_exact5", exact)
solver <- moreau_solver(
  P5, -c5, A5, b5, cones5,
  control = as_control(enable_grad = TRUE,
                       active_set = moreau_active_set_control(diff_method = "smoothed",
                                                              diff_smoothing_mu = 1e-3))
)
check("grad_smoothed", moreau_solve(solver))
smoothed <- moreau_backward(solver, dx = dx5)
check_grad("grad_smoothed", smoothed)
expect_false(isTRUE(all.equal(smoothed$dq, exact$dq, tolerance = 1e-10)))

## The exact derivative against finite differences in q.
loss <- function(qq) sum(dx5 * moreau(P5, qq, A5, b5, cones5, control = as_control())$x)
h <- 1e-6
fd <- vapply(seq_along(c5), function(i) {
  e <- replace(numeric(5), i, h)
  (loss(-c5 + e) - loss(-c5 - e)) / (2 * h)
}, numeric(1))
expect_equal(exact$dq, fd, tolerance = 1e-6)

## A problem without a solution cannot be differentiated.
bad <- moreau_solver(diag(1), 1, rbind(1, -1), c(0, -1), moreau_cones(nonneg = 2), control = grad)
expect_identical(moreau_solve(bad)$status, "PrimalInfeasible")
expect_error(moreau_backward(bad, dx = 1), "PrimalInfeasible")
## Differentiation needs enable_grad, and a solve.
expect_error(moreau_backward(moreau_solver(P, q, A, b, cones, control = as_control()), dx = c(1, 0)),
             "enable_grad")
expect_error(moreau_backward(moreau_solver(P, q, A, b, cones, control = grad), dx = c(1, 0)),
             "moreau_solve")

## --- What the active-set method does not solve -----------------------------------------
expect_error(moreau(NULL, c(1, 0, 0), -diag(3), rep(0, 3), moreau_cones(soc = 3), control = as_control()),
             "second-order")
expect_error(moreau(NULL, c(1, 0, 0), -diag(3), rep(0, 3), moreau_cones(psd = 2), control = as_control()),
             "positive semidefinite")
expect_error(moreau(NULL, c(1, 0, 0), -diag(3), rep(0, 3), moreau_cones(exp = 1), control = as_control()),
             "exponential")
expect_error(moreau(NULL, c(1, 0, 0), -diag(3), rep(0, 3), moreau_cones(power = 0.5), control = as_control()),
             "power")
expect_error(
  moreau(NULL, c(1, 1), rbind(c(1, 1)), 1,
         moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", 1:2)), control = as_control()),
  "direct cones"
)
expect_error(
  moreau_compiled_solver(NULL, -diag(3), moreau_cones(soc = 3), control = as_control()),
  "second-order"
)

## --- Settings are checked ------------------------------------------------------------
expect_error(moreau_control(solver = "simplex"), "solver")
expect_error(moreau_control(active_set = list(iter_limit = 5)), "moreau_active_set_control")
expect_error(moreau_active_set_control(primal_tol = 0), "primal_tol")
expect_error(moreau_active_set_control(iter_limit = 0), "iter_limit")
expect_error(moreau_active_set_control(cycle_tol = 1.5), "cycle_tol")
expect_error(moreau_active_set_control(diff_method = "auto"), "diff_method")
expect_error(moreau_active_set_control(fval_bound = NA), "fval_bound")
expect_inherits(moreau_active_set_control(), "moreau_active_set_control")
