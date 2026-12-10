## Names of the solver statuses, in the order of the solver's status codes
## (the first name has code 0).
STATUS_NAMES <- c(
  "Unsolved", "Solved", "PrimalInfeasible", "DualInfeasible", "AlmostSolved",
  "AlmostPrimalInfeasible", "AlmostDualInfeasible", "MaxIterations", "MaxTime",
  "NumericalError", "InsufficientProgress", "CallbackTerminated"
)

## Statuses whose returned point is not a solution, so that there is nothing
## to differentiate. After MaxIterations, MaxTime and CallbackTerminated the
## last iterate is differentiated as it is.
NO_SOLUTION_STATUSES <- c(
  "Unsolved", "PrimalInfeasible", "DualInfeasible", "AlmostPrimalInfeasible",
  "AlmostDualInfeasible", "NumericalError", "InsufficientProgress"
)

## Tolerance of the symmetry check on P.
P_SYMMETRY_TOL <- 1e-10

#' Solve a conic problem
#'
#' Solves
#'
#' \deqn{\min_x \; \tfrac{1}{2} x^\top P x + q^\top x \quad
#'   \text{subject to} \quad A x + s = b, \; s \in \mathcal{K}_2, \;
#'   x \in \mathcal{K}_1.}
#'
#' The cones \eqn{\mathcal{K}_2} of the slack `s` and the optional direct
#' cones \eqn{\mathcal{K}_1} on entries of `x` come from [moreau_cones()].
#'
#' `moreau()` solves the problem in one call. `moreau_solver()` creates a
#' solver object that keeps its factorization structure, and
#' [moreau_solve()] solves it, optionally from a warm start. To solve many
#' problems of one structure at once, see [moreau_compiled_solver()].
#'
#' @param P the quadratic term of the objective: a symmetric `n` by `n`
#'   numeric matrix or \pkg{Matrix} object holding both triangles, or `NULL`
#'   for no quadratic term.
#' @param q the linear term of the objective, a numeric vector of length `n`.
#' @param A the constraint matrix: an `m` by `n` numeric matrix or
#'   \pkg{Matrix} object.
#' @param b the right-hand side of the constraints, a numeric vector of
#'   length `m`. An entry of an inequality row may be `Inf`: that row then
#'   does not constrain.
#' @param cones the cones of the problem, from [moreau_cones()]. Their rows
#'   must add up to `m`.
#' @param control solver settings, from [moreau_control()].
#' @return `moreau()` returns the solution, a list of class
#'   `moreau_solution` with elements
#'   \describe{
#'     \item{`x`}{the primal solution.}
#'     \item{`z`}{the dual solution.}
#'     \item{`s`}{the slack.}
#'     \item{`z_x`}{the duals of the direct cones, one entry per index, cone
#'       after cone in the order of `dir_cones`; `NULL` for a problem
#'       without direct cones.}
#'     \item{`status`}{the solver status, a string such as `"Solved"`,
#'       `"PrimalInfeasible"` or `"MaxIterations"`.}
#'     \item{`obj_val`, `obj_val_dual`}{the primal and dual objective values.
#'       The active-set method reports one objective value, which is given
#'       as both.}
#'     \item{`iterations`}{the number of iterations.}
#'     \item{`r_prim`, `r_dual`}{the primal and dual residuals; `NA` for the
#'       active-set method, which reports none.}
#'     \item{`construction_time`, `setup_time`, `solve_time`}{times in
#'       seconds.}
#'   }
#'   `moreau_solver()` returns an object of class `moreau_solver`.
#' @examples
#' ## minimize (x1^2 + x2^2) / 2 + 2 x1 + x2
#' ## subject to x1 + x2 = 1, x1 <= 0.7, x2 <= 0.7
#' P <- diag(2)
#' q <- c(2, 1)
#' A <- rbind(c(1, 1), c(1, 0), c(0, 1))
#' b <- c(1, 0.7, 0.7)
#' sol <- moreau(P, q, A, b, moreau_cones(zero = 1, nonneg = 2))
#' sol$status
#' sol$x
#' @export
moreau <- function(P = NULL, q, A, b, cones, control = moreau_control()) {
  moreau_solve(moreau_solver(P, q, A, b, cones, control))
}

#' @rdname moreau
#' @export
moreau_solver <- function(P = NULL, q, A, b, cones, control = moreau_control()) {
  check_cones_control(cones, control)
  q <- check_vector(q, "q", allow_inf = FALSE)
  b <- check_vector(b, "b", allow_inf = TRUE)
  n <- length(q)
  m <- length(b)

  check_matrix_arg(A, "A")
  if (!identical(dim(A), c(m, n))) {
    cli::cli_abort(
      "{.arg A} is {nrow(A)} by {ncol(A)}, but {.arg b} has length {m} and {.arg q} has length {n}."
    )
  }
  if (!is.null(P)) {
    check_matrix_arg(P, "P")
    if (!identical(dim(P), c(n, n))) {
      cli::cli_abort("{.arg P} is {nrow(P)} by {ncol(P)}, but {.arg q} has length {n}.")
    }
  }
  cone_rows <- cones_num_rows(cones)
  if (cone_rows != m) {
    cli::cli_abort("The cones take {cone_rows} row{?s}, but {.arg b} has length {m}.")
  }

  solver <- new_solver(
    P, A, n, m, cones, control,
    batch_size = 1L,
    ## One problem is solved on one worker thread.
    num_threads = 1L,
    ## The zero pattern of b lets the solver split sparse semidefinite cones.
    ## As in Moreau's Python package, it is not passed along with direct
    ## cones.
    b_pattern = if (length(cones$dir_cones) == 0L) b != 0
  )
  started <- moreau_clock()
  solver$ptr$setup(solver$P_csr$x, solver$A_csr$x, 1L)
  solver$setup_time <- moreau_clock() - started
  solver$batch_size <- 1L
  solver$q <- q
  solver$b <- b
  class(solver) <- "moreau_solver"
  solver
}

#' Solve many problems of one structure at once
#'
#' A compiled solver holds the structure that a batch of problems shares:
#' the dimensions, the sparsity patterns of `P` and `A`, and the cones. The
#' problems of the batch may differ in `q` and `b`, and in the values of `P`
#' and `A`. They are solved in parallel, on up to `threads` threads (see
#' [moreau_control()]).
#'
#' The work is in three steps, as in Moreau's Python package:
#' 1. `moreau_compiled_solver()` analyzes the structure once.
#' 2. `moreau_setup()` sets the values of `P` and `A`. This step is optional:
#'    the values of the matrices given in step 1 are used for all problems
#'    until `moreau_setup()` sets others.
#' 3. [moreau_solve()] solves the batch for given `q` and `b`.
#'
#' Batched quantities are matrices with **one problem per column**: `q` is
#' `n` by `batch_size`, `b` is `m` by `batch_size`, and so are the solutions.
#'
#' The values of `P` and `A` are ordered row by row, and within a row by
#' column, over the entries of the sparsity pattern. [moreau_pattern()] gives
#' the row and column of every value, so that `M[moreau_pattern(solver)$A]`
#' extracts the values of a matrix `M` in the right order.
#'
#' @param P,A matrices that give the sparsity patterns: numeric matrices or
#'   \pkg{Matrix} objects, `P` symmetric with both triangles or `NULL`. Every
#'   nonzero entry of a numeric matrix and every stored entry of a sparse
#'   \pkg{Matrix} object is part of the pattern. Their values are the values
#'   of all problems until `moreau_setup()` sets others.
#' @param cones the cones of the problems, from [moreau_cones()].
#' @param batch_size the number of problems solved at once.
#' @param control solver settings, from [moreau_control()].
#' @param b_pattern optional logical vector of length `m`: which entries of
#'   `b` can be nonzero in some problem. It lets the interior point method
#'   split sparse positive semidefinite cones into smaller ones.
#' @param solver a compiled solver.
#' @param P_values,A_values the values of `P` and `A`: a vector with one
#'   entry per pattern entry, used for all problems, or a matrix with one
#'   column per problem. `NULL` stands for the values of the matrix given to
#'   `moreau_compiled_solver()`.
#' @return `moreau_compiled_solver()` returns an object of class
#'   `moreau_compiled_solver`. `moreau_setup()` returns its `solver`,
#'   invisibly.
#' @examples
#' ## Four problems with the same P and A, and different q
#' P <- diag(2)
#' A <- rbind(c(1, 1), c(1, 0), c(0, 1))
#' solver <- moreau_compiled_solver(P, A, moreau_cones(zero = 1, nonneg = 2),
#'                                  batch_size = 4,
#'                                  control = moreau_control(threads = 2))
#' q <- rbind(c(2, 1, 0, -1), c(1, 1, 1, 1))
#' b <- matrix(c(1, 0.7, 0.7), nrow = 3, ncol = 4)
#' sol <- moreau_solve(solver, q, b)
#' sol$status
#' sol$x
#'
#' ## The second problem gets another P
#' pat <- moreau_pattern(solver)
#' P_values <- matrix(P[pat$P], nrow = nrow(pat$P), ncol = 4)
#' P_values[, 2] <- (2 * P)[pat$P]
#' moreau_setup(solver, P_values = P_values)
#' moreau_solve(solver, q, b)$x
#' @export
moreau_compiled_solver <- function(P = NULL, A, cones, batch_size = 1L,
                                   control = moreau_control(), b_pattern = NULL) {
  check_cones_control(cones, control)
  batch_size <- check_whole(batch_size, "batch_size", min = 1)
  check_matrix_arg(A, "A")
  n <- ncol(A)
  m <- nrow(A)
  if (!is.null(P)) {
    check_matrix_arg(P, "P")
    if (!identical(dim(P), c(n, n))) {
      cli::cli_abort("{.arg P} is {nrow(P)} by {ncol(P)}, but {.arg A} has {n} column{?s}.")
    }
  }
  cone_rows <- cones_num_rows(cones)
  if (cone_rows != m) {
    cli::cli_abort("The cones take {cone_rows} row{?s}, but {.arg A} has {m} row{?s}.")
  }
  if (!is.null(b_pattern)) {
    if (!is.logical(b_pattern) || length(b_pattern) != m || anyNA(b_pattern)) {
      cli::cli_abort(
        "{.arg b_pattern} must be a logical vector of length {m} without missing values."
      )
    }
  }

  solver <- new_solver(P, A, n, m, cones, control, batch_size = batch_size,
                       num_threads = control$threads, b_pattern = b_pattern)
  solver$batch_size <- batch_size
  class(solver) <- "moreau_compiled_solver"
  moreau_setup(solver)
  solver
}

#' @rdname moreau_compiled_solver
#' @export
moreau_setup <- function(solver, P_values = NULL, A_values = NULL) {
  if (!inherits(solver, "moreau_compiled_solver")) {
    cli::cli_abort("{.arg solver} must come from {.fn moreau_compiled_solver}.")
  }
  batch <- solver$batch_size
  P_values <- check_values(P_values, solver$P_csr$x, batch, "P_values")
  A_values <- check_values(A_values, solver$A_csr$x, batch, "A_values")

  ## Both triangles of P must agree, in every problem.
  if (length(solver$P_csr$x) > 0L) {
    mirrored <- if (is.matrix(P_values)) {
      P_values[solver$P_transpose, , drop = FALSE]
    } else {
      P_values[solver$P_transpose]
    }
    asym <- max(abs(P_values - mirrored))
    if (asym > P_SYMMETRY_TOL) {
      cli::cli_abort(
        "{.arg P_values} do not describe symmetric matrices: an entry and its mirror image differ by {signif(asym, 3)}."
      )
    }
  }

  started <- moreau_clock()
  if (is.matrix(P_values) || is.matrix(A_values)) {
    ## Values per problem: a shared vector is repeated for every problem.
    if (!is.matrix(P_values)) P_values <- rep.int(P_values, batch)
    if (!is.matrix(A_values)) A_values <- rep.int(A_values, batch)
    solver$ptr$setup(P_values, A_values, batch)
  } else {
    solver$ptr$setup_shared(P_values, A_values, batch)
  }
  solver$setup_time <- moreau_clock() - started
  ## A solve made before this setup is no longer the one to differentiate.
  solver$last_status <- NULL
  invisible(solver)
}

#' The sparsity patterns of a solver, and matrices from pattern values
#'
#' The values of `P` and `A` that [moreau_setup()] takes and the gradients
#' `dP_values` and `dA_values` that [moreau_backward()] returns have one
#' entry per entry of the sparsity pattern, ordered row by row and within a
#' row by column. This is not the order of the `x` slot of a sparse
#' \pkg{Matrix} object, which goes column by column.
#'
#' `moreau_pattern()` gives the row and column of every value, and
#' `moreau_as_matrix()` puts such values back into a matrix.
#'
#' An entry of `P` off the diagonal and its mirror image are two entries of
#' the pattern. Each has its own value and its own gradient.
#'
#' @param solver a solver object from [moreau_solver()] or
#'   [moreau_compiled_solver()].
#' @param values values in the order of the pattern: a vector with one entry
#'   per pattern entry, or a matrix with one problem per column.
#' @param which the matrix the values belong to, `"A"` or `"P"`.
#' @param sparse whether to return sparse matrices of package \pkg{Matrix}
#'   instead of ordinary ones. The default follows the matrix that the solver
#'   was created with.
#' @return `moreau_pattern()` returns a list with elements `P` and `A`:
#'   integer matrices with columns `row` and `col`, one row per entry of the
#'   sparsity pattern.
#'
#'   `moreau_as_matrix()` returns the matrix that holds `values` at the
#'   entries of the pattern and zero elsewhere, or for a matrix of `values` a
#'   list of such matrices, one per problem.
#' @examples
#' A <- rbind(c(1, 1), c(1, 0), c(0, 1))
#' solver <- moreau_compiled_solver(diag(2), A, moreau_cones(zero = 1, nonneg = 2),
#'                                  control = moreau_control(threads = 2))
#' pat <- moreau_pattern(solver)
#' pat$A
#' ## The values of A in that order, and back
#' A[pat$A]
#' moreau_as_matrix(solver, A[pat$A])
#' @export
moreau_pattern <- function(solver) {
  check_solver(solver)
  list(P = csr_index(solver$P_csr), A = csr_index(solver$A_csr))
}

#' @rdname moreau_pattern
#' @export
moreau_as_matrix <- function(solver, values, which = c("A", "P"), sparse = NULL) {
  check_solver(solver)
  which <- match.arg(which)
  csr <- if (which == "A") solver$A_csr else solver$P_csr
  nnz <- length(csr$x)
  if (is.null(sparse)) {
    sparse <- solver$sparse[[which]]
  } else if (!is.logical(sparse) || length(sparse) != 1L || is.na(sparse)) {
    cli::cli_abort("{.arg sparse} must be {.code TRUE}, {.code FALSE} or {.code NULL}.")
  }
  if (sparse && !requireNamespace("Matrix", quietly = TRUE)) {
    cli::cli_abort("{.code sparse = TRUE} needs package {.pkg Matrix}, which is not installed.")
  }
  if (!is.numeric(values)) {
    cli::cli_abort("{.arg values} must be numeric.")
  }
  per_problem <- is.matrix(values)
  got <- if (per_problem) nrow(values) else length(values)
  if (got != nnz) {
    cli::cli_abort(
      "The pattern of {.arg {which}} has {nnz} entr{?y/ies}, but {.arg values} has {got}{if (per_problem) ' rows'}."
    )
  }

  idx <- csr_index(csr)
  build <- function(v) {
    if (sparse) {
      Matrix::sparseMatrix(i = idx[, "row"], j = idx[, "col"], x = as.numeric(v),
                           dims = csr$dim)
    } else {
      out <- matrix(0, csr$dim[1L], csr$dim[2L])
      out[idx] <- v
      out
    }
  }
  if (per_problem) {
    lapply(seq_len(ncol(values)), function(k) build(values[, k]))
  } else {
    build(values)
  }
}

#' Solve the problems held by a solver object
#'
#' @param solver a solver object from [moreau_solver()] or
#'   [moreau_compiled_solver()].
#' @param warm_start an earlier solution to start from: a solution returned
#'   by `moreau_solve()` or [moreau()] for a problem of the same structure,
#'   or a list with elements `x`, `z`, `s` and optionally `z_x`. If the
#'   warm-started solve ends with a status that is not in
#'   `warm_start_no_retry` (see [moreau_ipm_control()]), the problem is
#'   solved again without the warm start, with a warning; in a batch, only
#'   the problems concerned are replaced. That is also what happens to
#'   missing or infinite values in `z` or `s`, which end the solve with
#'   status `"NumericalError"`. In `x` or `z_x` they are an error.
#' @param q,b for a compiled solver, the linear terms and right-hand sides of
#'   the batch: matrices with one problem per column, `n` by `batch_size` and
#'   `m` by `batch_size`. A vector is taken as one problem.
#' @param ... not used.
#' @return For a solver from [moreau_solver()], the solution, a list of class
#'   `moreau_solution`; see [moreau()].
#'
#'   For a compiled solver, a list of class `moreau_batch_solution` with the
#'   same elements for the whole batch: `x`, `z`, `s` and `z_x` are matrices
#'   with one problem per column; `status`, `obj_val`, `obj_val_dual`,
#'   `iterations`, `r_prim` and `r_dual` are vectors with one entry per
#'   problem; the times are for the batch.
#' @examples
#' solver <- moreau_solver(diag(2), c(2, 1), rbind(c(1, 1), c(1, 0), c(0, 1)),
#'                         c(1, 0.7, 0.7), moreau_cones(zero = 1, nonneg = 2))
#' sol <- moreau_solve(solver)
#' sol$x
#' ## Solve again, starting from the solution
#' moreau_solve(solver, warm_start = sol)$iterations
#' @export
moreau_solve <- function(solver, ...) {
  UseMethod("moreau_solve")
}

#' @export
moreau_solve.default <- function(solver, ...) {
  cli::cli_abort(
    "{.arg solver} must come from {.fn moreau_solver} or {.fn moreau_compiled_solver}."
  )
}

#' @rdname moreau_solve
#' @export
moreau_solve.moreau_solver <- function(solver, warm_start = NULL, ...) {
  check_dots_empty(...)
  res <- solve_with_retry(solver, solver$q, solver$b, warm_start)
  for (name in intersect(c("x", "z", "s", "z_x"), names(res))) {
    dim(res[[name]]) <- NULL
  }
  class(res) <- "moreau_solution"
  res
}

#' @rdname moreau_solve
#' @export
moreau_solve.moreau_compiled_solver <- function(solver, q, b, warm_start = NULL, ...) {
  check_dots_empty(...)
  q <- check_batch(q, solver$n, solver$batch_size, "q", allow_inf = FALSE)
  b <- check_batch(b, solver$m, solver$batch_size, "b", allow_inf = TRUE)
  res <- solve_with_retry(solver, q, b, warm_start)
  class(res) <- "moreau_batch_solution"
  res
}

#' Differentiate the solution with respect to the problem data
#'
#' Given the gradient of a scalar loss with respect to the solution of the
#' last solve, `moreau_backward()` returns the gradient of that loss with
#' respect to the problem data. The solver must have been created with
#' `moreau_control(enable_grad = TRUE)`.
#'
#' A problem whose solve did not return a solution (for example an infeasible
#' one) cannot be differentiated. Its gradients `dx`, `dz`, `ds` and `dz_x`
#' must be zero, which excludes it from the loss; anything else is an error.
#'
#' @param solver a solver object from [moreau_solver()] or
#'   [moreau_compiled_solver()], after a call of [moreau_solve()].
#' @param dx the gradient of the loss with respect to `x`: a vector of length
#'   `n`, or for a compiled solver a matrix with one problem per column.
#' @param dz,ds the gradients with respect to `z` and `s`, of the shape of
#'   `z` and `s`; `NULL` stands for zero.
#' @param dz_x the gradient with respect to the duals `z_x` of the direct
#'   cones, of the shape of `z_x`; `NULL` stands for zero.
#' @return a list with elements `dP_values`, `dq`, `dA_values` and `db`, the
#'   gradients with respect to the values of `P`, to `q`, to the values of
#'   `A` and to `b`. `dP_values` and `dA_values` have one entry per entry of
#'   the sparsity patterns, in the order of [moreau_pattern()];
#'   [moreau_as_matrix()] turns them into matrices. For a compiled solver all
#'   four are matrices with one problem per column.
#' @examples
#' ## minimize (x1^2 + x2^2) / 2 + q' x  subject to x1 + x2 = 1
#' A <- rbind(c(1, 1))
#' solver <- moreau_solver(diag(2), c(2, 1), A, 1, moreau_cones(zero = 1),
#'                         control = moreau_control(enable_grad = TRUE))
#' sol <- moreau_solve(solver)
#' ## The loss is x1: its gradient with respect to x is (1, 0).
#' g <- moreau_backward(solver, dx = c(1, 0))
#' g$dq
#' ## The gradient with respect to A, as a matrix
#' moreau_as_matrix(solver, g$dA_values)
#' moreau_as_matrix(solver, g$dP_values, "P")
#' @export
moreau_backward <- function(solver, dx, dz = NULL, ds = NULL, dz_x = NULL) {
  check_solver(solver)
  if (!solver$control$enable_grad) {
    cli::cli_abort(c(
      "This solver does not keep what differentiation needs.",
      i = "Create it with {.code control = moreau_control(enable_grad = TRUE)}."
    ))
  }
  if (is.null(solver$last_status)) {
    cli::cli_abort("There is no solve to differentiate: call {.fn moreau_solve} first.")
  }
  n <- solver$n
  m <- solver$m
  xn <- solver$xn
  batch <- solver$batch_size

  dx <- check_batch(dx, n, batch, "dx", allow_inf = FALSE)
  dz <- if (is.null(dz)) matrix(0, m, batch) else check_batch(dz, m, batch, "dz", allow_inf = FALSE)
  ds <- if (is.null(ds)) matrix(0, m, batch) else check_batch(ds, m, batch, "ds", allow_inf = FALSE)
  if (length(dz_x) == 0L) {
    dz_x <- NULL
  } else {
    if (xn == 0L) {
      cli::cli_abort("{.arg dz_x} was given, but the problem has no direct cones.")
    }
    dz_x <- check_batch(dz_x, xn, batch, "dz_x", allow_inf = FALSE)
  }

  ## A problem without a solution may not contribute to the loss.
  used <- colSums(dx != 0) + colSums(dz != 0) + colSums(ds != 0) > 0
  if (!is.null(dz_x)) {
    used <- used | colSums(dz_x != 0) > 0
  }
  hit <- which(used & solver$last_status %in% NO_SOLUTION_STATUSES)
  if (length(hit) > 0L) {
    statuses <- unique(solver$last_status[hit])
    cli::cli_abort(c(
      if (batch == 1L) {
        "Cannot differentiate a problem with status {.val {statuses}}."
      } else {
        "Cannot differentiate {cli::qty(length(hit))}problem{?s} {hit}, with status {.val {statuses}}."
      },
      i = "The solver returned no solution there. Exclude such problems from the loss: their gradients must be exactly zero."
    ))
  }

  res <- solver$ptr$backward(dx, dz, ds, dz_x)
  if (inherits(solver, "moreau_compiled_solver")) {
    dim(res$dP_values) <- c(length(solver$P_csr$x), batch)
    dim(res$dq) <- c(n, batch)
    dim(res$dA_values) <- c(length(solver$A_csr$x), batch)
    dim(res$db) <- c(m, batch)
  }
  res
}

## ---------------------------------------------------------------------------
## Internals
## ---------------------------------------------------------------------------

check_cones_control <- function(cones, control) {
  if (!inherits(cones, "moreau_cones")) {
    cli::cli_abort("{.arg cones} must come from {.fn moreau_cones}.", call = parent.frame())
  }
  if (!inherits(control, "moreau_control")) {
    cli::cli_abort("{.arg control} must come from {.fn moreau_control}.", call = parent.frame())
  }
  ## The active-set method solves quadratic programs only.
  if (control$solver == "active_set") {
    if (length(cones$dir_cones) > 0L) {
      cli::cli_abort(c(
        "{.code solver = \"active_set\"} does not support direct cones.",
        i = "Use {.code solver = \"ipm\"} or {.code \"auto\"}."
      ), call = parent.frame())
    }
    unsupported <- c(
      if (length(cones$soc) > 0L) "second-order",
      if (length(cones$psd) > 0L) "positive semidefinite",
      if (cones$exp > 0L) "exponential",
      if (length(cones$power) > 0L) "power",
      if (length(cones$gen_power) > 0L) "generalized power"
    )
    if (length(unsupported) > 0L) {
      cli::cli_abort(c(
        "{.code solver = \"active_set\"} supports zero and nonnegative cones only, but the problem has {cli::qty(length(unsupported))}{unsupported} cone{?s}.",
        i = "Use {.code solver = \"ipm\"} or {.code \"auto\"}."
      ), call = parent.frame())
    }
  }
  ## The smoothed derivative exists for zero, nonnegative and second-order
  ## cones only.
  if (control$ipm$diff_method == "smoothed") {
    unsupported <- c(
      if (cones$exp > 0L) "exponential",
      if (length(cones$power) > 0L) "power",
      if (length(cones$gen_power) > 0L) "generalized power"
    )
    if (length(unsupported) > 0L) {
      cli::cli_abort(c(
        "{.code diff_method = \"smoothed\"} supports zero, nonnegative and second-order cones only, but the problem has {cli::qty(length(unsupported))}{unsupported} cone{?s}.",
        i = "Use {.code diff_method = \"exact\"} or {.code \"auto\"}."
      ), call = parent.frame())
    }
  }
  invisible(NULL)
}

check_solver <- function(solver) {
  if (!inherits(solver, c("moreau_solver", "moreau_compiled_solver"))) {
    cli::cli_abort(
      "{.arg solver} must come from {.fn moreau_solver} or {.fn moreau_compiled_solver}.",
      call = parent.frame()
    )
  }
  invisible(solver)
}

check_dots_empty <- function(...) {
  if (...length() > 0L) {
    cli::cli_abort("Unused arguments in {.arg ...}.", call = parent.frame())
  }
  invisible(NULL)
}

## The active-set method stores P and A as dense matrices. Above this many
## bytes for one copy of both, the user is warned, as in Moreau's Python
## package.
ACTIVE_SET_DENSE_WARN_BYTES <- 2^30

## Build the solver for a structure. `P` and `A` have been checked for type
## and dimension. Returns an environment: the solver objects are mutable.
new_solver <- function(P, A, n, m, cones, control, batch_size, num_threads, b_pattern) {
  for (i in seq_along(cones$dir_cones)) {
    largest <- max(cones$dir_cones[[i]]$indices)
    if (largest > n) {
      cli::cli_abort(
        "Direct cone {i} uses entry {largest} of {.arg x}, but the number of variables is {n}.",
        call = parent.frame()
      )
    }
  }

  A_csr <- as_csr(A, "A")
  if (is.null(P)) {
    P_csr <- empty_csr(n)
  } else {
    P_csr <- as_csr(P, "P")
    asym <- max_asymmetry(P)
    if (asym > P_SYMMETRY_TOL) {
      cli::cli_abort(c(
        "{.arg P} is not symmetric: the largest difference between {.arg P} and its transpose is {signif(asym, 3)}.",
        i = "Supply both triangles of the matrix, or symmetrize with {.code (P + t(P)) / 2}."
      ), call = parent.frame())
    }
  }
  P_transpose <- csr_transpose_position(P_csr)
  if (anyNA(P_transpose)) {
    cli::cli_abort(
      "The sparsity pattern of {.arg P} is not symmetric: an entry is stored without its mirror image.",
      call = parent.frame()
    )
  }

  started <- moreau_clock()
  if (control$solver == "active_set") {
    dense_bytes <- 8 * (n * n + m * n)
    if (dense_bytes > ACTIVE_SET_DENSE_WARN_BYTES) {
      cli::cli_warn(c(
        "The active-set solver stores {.arg P} and {.arg A} as dense matrices: at least {signif(dense_bytes / 2^30, 2)} GiB here, and about twice that during a solve.",
        i = "Use {.code solver = \"ipm\"} for large sparse problems."
      ), call = parent.frame())
    }
    ## The batch size is part of this solver's structure. The sparsity
    ## pattern of b is of no use to it.
    ptr <- MoreauActiveSet$new(
      n = n, m = m, batch_size = batch_size,
      P_row_offsets = P_csr$p, P_col_indices = P_csr$j,
      A_row_offsets = A_csr$p, A_col_indices = A_csr$j,
      num_zero = cones$zero, num_nonneg = cones$nonneg,
      settings = control_encode_active_set(control, threads = num_threads),
      enable_grad = control$enable_grad,
      verbose = control$verbose
    )
  } else {
    enc <- cones_encode(cones)
    dir <- cones_encode_direct(cones)
    settings <- control_encode(control)
    ptr <- MoreauSolver$new(
      n = n, m = m,
      P_row_offsets = P_csr$p, P_col_indices = P_csr$j,
      A_row_offsets = A_csr$p, A_col_indices = A_csr$j,
      cone_types = enc$types, cone_dims = enc$dims,
      cone_nalpha = enc$nalpha, cone_alphas = enc$alphas,
      dir_types = dir$types, dir_nidx = dir$nidx, dir_dims = dir$dims,
      dir_nalpha = dir$nalpha, dir_indices = dir$indices, dir_alphas = dir$alphas,
      settings = settings$settings, ipm_settings = settings$ipm,
      num_threads = num_threads,
      enable_grad = control$enable_grad,
      b_sparsity_pattern = b_pattern
    )
  }

  solver <- new.env(parent = emptyenv())
  solver$ptr <- ptr
  solver$construction_time <- moreau_clock() - started
  solver$n <- n
  solver$m <- m
  solver$xn <- cones_num_direct(cones)
  solver$P_csr <- P_csr
  solver$A_csr <- A_csr
  solver$P_transpose <- P_transpose
  solver$sparse <- list(P = is_Matrix(P), A = is_Matrix(A))
  solver$cones <- cones
  solver$control <- control
  solver$last_status <- NULL
  solver
}

## Solve, and solve again without the warm start where it did not work.
## `q` and `b` hold one problem per column (or are vectors, for one problem).
## Returns the solution with one problem per column.
solve_with_retry <- function(solver, q, b, warm_start) {
  batch <- solver$batch_size
  warm <- check_warm_start(warm_start, solver)
  res <- shape_solution(
    solver$ptr$solve(q, b, warm$x, warm$z, warm$s, warm$z_x), solver
  )

  if (!is.null(warm)) {
    failed <- which(!res$status %in% solver$control$ipm$warm_start_no_retry)
    if (length(failed) > 0L) {
      statuses <- unique(res$status[failed])
      if (batch == 1L) {
        cli::cli_warn(
          "The warm-started solve ended with status {.val {statuses}}; solving again without the warm start."
        )
      } else {
        ## As text: cli takes a number in braces for a quantity.
        problems <- as.character(failed)
        cli::cli_warn(
          "The warm-started solve ended with status {.val {statuses}} for {cli::qty(problems)}problem{?s} {problems}; solving {?it/them} again without the warm start."
        )
      }
      cold <- shape_solution(solver$ptr$solve(q, b), solver)
      for (name in c("x", "z", "s", "z_x")) {
        res[[name]][, failed] <- cold[[name]][, failed]
      }
      for (name in c("status", "obj_val", "obj_val_dual", "iterations", "r_prim", "r_dual")) {
        res[[name]][failed] <- cold[[name]][failed]
      }
      ## Both solves took time.
      res$solve_time <- res$solve_time + cold$solve_time
    }
  }

  solver$last_status <- res$status
  if (solver$xn == 0L) {
    ## A problem without direct cones has no duals for them.
    res$z_x <- NULL
  }
  res
}

## Turn the flat solution of the Rust side into matrices with one problem per
## column, and status codes into names.
shape_solution <- function(res, solver) {
  batch <- solver$batch_size
  dim(res$x) <- c(solver$n, batch)
  dim(res$z) <- c(solver$m, batch)
  dim(res$s) <- c(solver$m, batch)
  dim(res$z_x) <- c(solver$xn, batch)
  res$status <- STATUS_NAMES[res$status + 1L]
  ## The Rust side reports no time for steps it did not see.
  if (res$construction_time == 0) res$construction_time <- solver$construction_time
  if (res$setup_time == 0) res$setup_time <- solver$setup_time
  res
}

## A warm start as a list of x, z, s and z_x, each with one problem per
## column, or NULL. `z_x` is NULL when there is none to use.
check_warm_start <- function(warm_start, solver) {
  if (is.null(warm_start)) {
    return(NULL)
  }
  if (!is.list(warm_start) || !all(c("x", "z", "s") %in% names(warm_start))) {
    cli::cli_abort(
      "{.arg warm_start} must be a solution or a list with elements {.field x}, {.field z} and {.field s}.",
      call = parent.frame(2L)
    )
  }
  batch <- solver$batch_size
  ## A warm start is a guess, so the values of z and s are not checked: the
  ## solver ends a bad one with a numerical error, and the problem is solved
  ## again without it. Not so for x and z_x: after a missing or infinite
  ## value there the solver ends every later solve with a numerical error as
  ## well (Moreau 0.5.0), so these two are checked here.
  out <- list(
    x = check_batch(warm_start$x, solver$n, batch, "warm_start$x", allow_inf = FALSE),
    z = check_batch(warm_start$z, solver$m, batch, "warm_start$z", values = FALSE),
    s = check_batch(warm_start$s, solver$m, batch, "warm_start$s", values = FALSE)
  )
  if (solver$xn > 0L && length(warm_start$z_x) > 0L) {
    out$z_x <- check_batch(warm_start$z_x, solver$xn, batch, "warm_start$z_x", allow_inf = FALSE)
  }
  out
}

## A batched quantity as a double matrix with `nrow` rows and one problem per
## column. A vector is taken as one problem. With `values = FALSE` only the
## type and the shape are checked.
check_batch <- function(x, nrow, batch, arg, allow_inf = FALSE, values = TRUE) {
  if (!is.numeric(x) || length(dim(x)) > 2L) {
    cli::cli_abort("{.arg {arg}} must be a numeric vector or matrix.", call = parent.frame())
  }
  if (is.null(dim(x))) {
    dim(x) <- c(length(x), 1L)
  }
  if (!identical(dim(x), c(as.integer(nrow), as.integer(batch)))) {
    cli::cli_abort(
      if (batch == 1L) {
        "{.arg {arg}} must have length {nrow}, not {length(x)}."
      } else {
        "{.arg {arg}} must be {nrow} by {batch} (one problem per column), not {paste(dim(x), collapse = ' by ')}."
      },
      call = parent.frame()
    )
  }
  storage.mode(x) <- "double"
  if (values) {
    if (anyNA(x)) {
      cli::cli_abort("{.arg {arg}} must not contain missing values.", call = parent.frame())
    }
    if (!allow_inf && any(is.infinite(x))) {
      cli::cli_abort("{.arg {arg}} must not contain infinite values.", call = parent.frame())
    }
  }
  attributes(x) <- list(dim = dim(x))
  x
}

## The values of P or A for a batch: `template` when `values` is NULL, a
## double vector for shared values, a double matrix with one problem per
## column otherwise.
check_values <- function(values, template, batch, arg) {
  if (is.null(values)) {
    return(template)
  }
  nnz <- length(template)
  if (!is.numeric(values) || length(dim(values)) > 2L) {
    cli::cli_abort("{.arg {arg}} must be a numeric vector or matrix.", call = parent.frame())
  }
  if (is.matrix(values)) {
    if (!identical(dim(values), c(nnz, batch))) {
      cli::cli_abort(
        "{.arg {arg}} must be {nnz} by {batch} (one problem per column), not {nrow(values)} by {ncol(values)}.",
        call = parent.frame()
      )
    }
  } else if (length(values) != nnz) {
    cli::cli_abort(
      "{.arg {arg}} must have one entry per entry of the sparsity pattern: {nnz}, not {length(values)}.",
      call = parent.frame()
    )
  }
  storage.mode(values) <- "double"
  if (!all(is.finite(values))) {
    cli::cli_abort("{.arg {arg}} must not contain missing or infinite values.", call = parent.frame())
  }
  attributes(values) <- if (is.matrix(values)) list(dim = dim(values))
  values
}

check_vector <- function(x, arg, allow_inf) {
  if (!is.numeric(x) || !is.null(dim(x)) && length(dim(x)) > 1L) {
    cli::cli_abort("{.arg {arg}} must be a numeric vector.")
  }
  x <- as.numeric(x)
  if (anyNA(x)) {
    cli::cli_abort("{.arg {arg}} must not contain missing values.")
  }
  if (!allow_inf && any(is.infinite(x))) {
    cli::cli_abort("{.arg {arg}} must not contain infinite values.")
  }
  x
}

#' @export
print.moreau_solver <- function(x, ...) {
  cat("<moreau_solver> ", x$n, " variable", if (x$n != 1L) "s", ", ",
      x$m, " constraint row", if (x$m != 1L) "s", "\n", sep = "")
  invisible(x)
}

#' @export
print.moreau_compiled_solver <- function(x, ...) {
  cat("<moreau_compiled_solver> ", x$batch_size, " problem", if (x$batch_size != 1L) "s",
      " of ", x$n, " variable", if (x$n != 1L) "s", " and ",
      x$m, " constraint row", if (x$m != 1L) "s", "\n", sep = "")
  invisible(x)
}

#' @export
print.moreau_solution <- function(x, ...) {
  cat("<moreau_solution>\n")
  cat("  status:     ", x$status, "\n", sep = "")
  cat("  objective:  ", format(x$obj_val), "\n", sep = "")
  cat("  iterations: ", x$iterations, "\n", sep = "")
  cat("  solve time: ", format(x$solve_time), " s\n", sep = "")
  invisible(x)
}

#' @export
print.moreau_batch_solution <- function(x, ...) {
  counts <- table(x$status)
  cat("<moreau_batch_solution> ", length(x$status), " problem",
      if (length(x$status) != 1L) "s", "\n", sep = "")
  cat("  status:     ", paste0(names(counts), " (", counts, ")", collapse = ", "), "\n", sep = "")
  cat("  iterations: ", min(x$iterations), " to ", max(x$iterations), "\n", sep = "")
  cat("  solve time: ", format(x$solve_time), " s\n", sep = "")
  invisible(x)
}
