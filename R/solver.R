## Names of the solver statuses, in the order of the solver's status codes
## (the first name has code 0).
STATUS_NAMES <- c(
  "Unsolved", "Solved", "PrimalInfeasible", "DualInfeasible", "AlmostSolved",
  "AlmostPrimalInfeasible", "AlmostDualInfeasible", "MaxIterations", "MaxTime",
  "NumericalError", "InsufficientProgress", "CallbackTerminated"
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
#' [moreau_solve()] solves it.
#'
#' @param P the quadratic term of the objective: a symmetric `n` by `n`
#'   numeric matrix or \pkg{Matrix} object holding both triangles, or `NULL`
#'   for no quadratic term.
#' @param q the linear term of the objective, a numeric vector of length `n`.
#' @param A the constraint matrix: an `m` by `n` numeric matrix or
#'   \pkg{Matrix} object.
#' @param b the right-hand side of the constraints, a numeric vector of
#'   length `m`.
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
#'     \item{`obj_val`, `obj_val_dual`}{the primal and dual objective values.}
#'     \item{`iterations`}{the number of iterations.}
#'     \item{`r_prim`, `r_dual`}{the primal and dual residuals.}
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
  if (!inherits(cones, "moreau_cones")) {
    cli::cli_abort("{.arg cones} must come from {.fn moreau_cones}.")
  }
  if (!inherits(control, "moreau_control")) {
    cli::cli_abort("{.arg control} must come from {.fn moreau_control}.")
  }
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
  for (i in seq_along(cones$dir_cones)) {
    largest <- max(cones$dir_cones[[i]]$indices)
    if (largest > n) {
      cli::cli_abort(
        "Direct cone {i} uses entry {largest} of {.arg x}, but {.arg q} has length {n}."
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
      ))
    }
  }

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
    ## One problem is solved on one worker thread.
    num_threads = 1L,
    enable_grad = control$enable_grad,
    ## The zero pattern of b lets the solver split sparse semidefinite cones.
    ## As in Moreau's Python package, it is not passed along with direct
    ## cones.
    b_sparsity_pattern = if (length(cones$dir_cones) == 0L) b != 0
  )
  ptr$setup(P_csr$x, A_csr$x, 1L)

  solver <- new.env(parent = emptyenv())
  solver$ptr <- ptr
  solver$n <- n
  solver$m <- m
  solver$q <- q
  solver$b <- b
  solver$cones <- cones
  solver$control <- control
  class(solver) <- "moreau_solver"
  solver
}

#' Solve the problem held by a solver object
#'
#' @param solver a solver object from [moreau_solver()].
#' @return the solution, a list of class `moreau_solution`; see [moreau()].
#' @examples
#' solver <- moreau_solver(diag(2), c(2, 1), rbind(c(1, 1), c(1, 0), c(0, 1)),
#'                         c(1, 0.7, 0.7), moreau_cones(zero = 1, nonneg = 2))
#' moreau_solve(solver)$x
#' @export
moreau_solve <- function(solver) {
  if (!inherits(solver, "moreau_solver")) {
    cli::cli_abort("{.arg solver} must come from {.fn moreau_solver}.")
  }
  res <- solver$ptr$solve(solver$q, solver$b)
  res$status <- STATUS_NAMES[res$status + 1L]
  ## A problem without direct cones has no duals for them.
  if (length(res$z_x) == 0L) {
    res$z_x <- NULL
  }
  class(res) <- "moreau_solution"
  res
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
print.moreau_solution <- function(x, ...) {
  cat("<moreau_solution>\n")
  cat("  status:     ", x$status, "\n", sep = "")
  cat("  objective:  ", format(x$obj_val), "\n", sep = "")
  cat("  iterations: ", x$iterations, "\n", sep = "")
  cat("  solve time: ", format(x$solve_time), " s\n", sep = "")
  invisible(x)
}
