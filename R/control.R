#' Solver settings
#'
#' @param solver the algorithm: `"auto"`, `"ipm"` or `"active_set"`.
#'   `"ipm"` is the interior point method, which solves every problem this
#'   package accepts, and `"auto"` selects it. `"active_set"` is a dual
#'   active-set method for quadratic programs: problems whose cones are zero
#'   and nonnegative cones only, without direct cones. It is fast for small
#'   problems, and it stores `P` and `A` as dense matrices.
#' @param device where to solve: `"auto"` or `"cpu"`. Both select the CPU,
#'   the only device this package provides; see [moreau_available_devices()].
#' @param threads the largest number of threads a solve may use. The default
#'   is the option `moreau.threads`. If that option is not set, the default
#'   is half of the logical cores of the machine (at least 1), and no more
#'   than the environment variable `OMP_THREAD_LIMIT` when that is set. A
#'   value given here or in the option is used as it is.
#' @param enable_grad whether to keep what is needed to differentiate the
#'   solution with respect to the problem data.
#' @param max_iter maximum number of iterations.
#' @param time_limit maximum solve time in seconds.
#' @param verbose whether the solver prints its progress. The active-set
#'   method prints to the R console. The interior point method writes from
#'   compiled code to the standard output of the R process: its text shows
#'   in a terminal, but a graphical front end may not show it, and
#'   `capture.output()` and `sink()` do not see it.
#' @param yolo whether to run exactly `yolo_num_iters` iterations with no
#'   convergence test. Cannot be combined with `enable_grad`, and turns
#'   `verbose` off. The active-set method has no such mode and ignores it.
#' @param yolo_num_iters number of iterations when `yolo` is `TRUE`.
#' @param ipm settings of the interior point method, from
#'   [moreau_ipm_control()].
#' @param active_set settings of the active-set method, from
#'   [moreau_active_set_control()], or `NULL` for its defaults. As in
#'   Moreau's Python package, the iteration limit of the active-set method
#'   is `max_iter` when `active_set` is `NULL`, and the `iter_limit` of
#'   `active_set` otherwise.
#' @return an object of class `moreau_control`.
#' @examples
#' moreau_control(max_iter = 50, ipm = moreau_ipm_control(tol_feas = 1e-6))
#' moreau_control(solver = "active_set")
#' @export
moreau_control <- function(solver = c("auto", "ipm", "active_set"),
                           device = c("auto", "cpu"),
                           threads = default_threads(),
                           enable_grad = FALSE,
                           max_iter = 200L,
                           time_limit = Inf,
                           verbose = FALSE,
                           yolo = FALSE,
                           yolo_num_iters = 15L,
                           ipm = moreau_ipm_control(),
                           active_set = NULL) {
  ## As in Moreau's Python package, the case of `solver` does not matter.
  if (is.character(solver)) {
    solver <- tolower(solver)
  }
  solver <- check_choice(solver, c("auto", "ipm", "active_set"), "solver")
  device <- check_choice(device, c("auto", "cpu"), "device",
    unavailable = c(cuda = "this package has no CUDA backend")
  )
  threads <- check_whole(threads, "threads", min = 1)
  enable_grad <- check_flag(enable_grad, "enable_grad")
  max_iter <- check_whole(max_iter, "max_iter", min = 1)
  time_limit <- check_positive(time_limit, "time_limit")
  verbose <- check_flag(verbose, "verbose")
  yolo <- check_flag(yolo, "yolo")
  yolo_num_iters <- check_whole(yolo_num_iters, "yolo_num_iters", min = 1)
  if (!inherits(ipm, "moreau_ipm_control")) {
    cli::cli_abort("{.arg ipm} must come from {.fn moreau_ipm_control}.")
  }
  if (!is.null(active_set) && !inherits(active_set, "moreau_active_set_control")) {
    cli::cli_abort(
      "{.arg active_set} must come from {.fn moreau_active_set_control}, or be {.code NULL}."
    )
  }
  if (yolo) {
    if (enable_grad) {
      cli::cli_abort(
        "{.code yolo = TRUE} cannot be combined with {.code enable_grad = TRUE}: differentiation needs a converged solve."
      )
    }
    verbose <- FALSE
  }

  structure(
    list(solver = solver, device = device, threads = threads,
         enable_grad = enable_grad, max_iter = max_iter,
         time_limit = time_limit, verbose = verbose, yolo = yolo,
         yolo_num_iters = yolo_num_iters, ipm = ipm, active_set = active_set),
    class = "moreau_control"
  )
}

#' Settings of the active-set method
#'
#' The active-set method is selected with
#' `moreau_control(solver = "active_set")`. It solves quadratic programs:
#' problems whose cones are zero and nonnegative cones only.
#'
#' @param primal_tol primal feasibility tolerance.
#' @param dual_tol dual feasibility tolerance.
#' @param zero_tol tolerance below which a number counts as zero.
#' @param pivot_tol pivot tolerance of the factorization.
#' @param progress_tol smallest progress of the objective that counts as
#'   progress, used to detect cycling.
#' @param fval_bound bound on the objective value beyond which the problem
#'   is declared infeasible.
#' @param iter_limit maximum number of iterations.
#' @param cycle_tol number of iterations without progress after which the
#'   solver stops for cycling.
#' @param diff_method how the solution is differentiated: `"exact"` or
#'   `"smoothed"`. The smoothed derivative is continuous where the set of
#'   active constraints changes.
#' @param diff_smoothing_mu smoothing parameter of the `"smoothed"` method.
#' @return an object of class `moreau_active_set_control`.
#' @examples
#' moreau_control(solver = "active_set",
#'                active_set = moreau_active_set_control(primal_tol = 1e-8))
#' @export
moreau_active_set_control <- function(primal_tol = 1e-6,
                                      dual_tol = 1e-12,
                                      zero_tol = 1e-11,
                                      pivot_tol = 1e-6,
                                      progress_tol = 1e-14,
                                      fval_bound = 1e30,
                                      iter_limit = 10000L,
                                      cycle_tol = 10L,
                                      diff_method = c("exact", "smoothed"),
                                      diff_smoothing_mu = 1e-4) {
  if (!is.numeric(fval_bound) || length(fval_bound) != 1L || is.na(fval_bound)) {
    cli::cli_abort("{.arg fval_bound} must be a single number.")
  }
  structure(
    list(
      primal_tol = check_positive(primal_tol, "primal_tol"),
      dual_tol = check_positive(dual_tol, "dual_tol"),
      zero_tol = check_positive(zero_tol, "zero_tol"),
      pivot_tol = check_positive(pivot_tol, "pivot_tol"),
      progress_tol = check_positive(progress_tol, "progress_tol"),
      fval_bound = as.numeric(fval_bound),
      iter_limit = check_whole(iter_limit, "iter_limit", min = 1),
      cycle_tol = check_whole(cycle_tol, "cycle_tol", min = 1),
      diff_method = check_choice(diff_method, c("exact", "smoothed"), "diff_method"),
      diff_smoothing_mu = check_positive(diff_smoothing_mu, "diff_smoothing_mu")
    ),
    class = "moreau_active_set_control"
  )
}

#' Settings of the interior point method
#'
#' @param tol_gap_abs,tol_gap_rel absolute and relative duality gap
#'   tolerance.
#' @param tol_feas feasibility tolerance.
#' @param tol_infeas_abs,tol_infeas_rel absolute and relative infeasibility
#'   tolerance.
#' @param tol_ktratio tolerance on the ratio of the homogenizing variables.
#' @param max_step_fraction largest fraction of the step to the cone
#'   boundary that is taken; in (0, 1].
#' @param equilibrate_enable whether the problem data are rescaled before
#'   the solve.
#' @param presolve_enable whether constraints with infinite bounds are
#'   removed before the solve. Passed to the solver as it is; Moreau 0.5.0
#'   switches presolve off in every solve, so the setting has no effect with
#'   that version.
#' @param direct_solve_method linear solver for the KKT system: `"auto"`,
#'   `"qdldl"`, `"faer-1t"` (single-threaded), `"faer-nt"` (multi-threaded)
#'   or `"faer"` (the same as `"faer-1t"`).
#' @param reduced_tol_gap_abs,reduced_tol_gap_rel,reduced_tol_feas,reduced_tol_infeas_abs,reduced_tol_infeas_rel,reduced_tol_ktratio
#'   the looser tolerances at which a solve that stalls is still reported,
#'   with an "Almost" status.
#' @param diff_method how the solution is differentiated: `"auto"`,
#'   `"smoothed"` or `"exact"`.
#' @param diff_smoothing_mu smoothing parameter of the `"smoothed"` method.
#' @param diff_smoothing_step_factor step factor of the `"smoothed"` method;
#'   greater than 1.
#' @param chordal_decomposition_enable whether sparse positive semidefinite
#'   cones are decomposed into smaller ones.
#' @param chordal_decomposition_merge_method how the cliques of a
#'   decomposition are merged: `"clique_graph"`, `"parent_child"` or
#'   `"none"`.
#' @param warm_start_no_retry the statuses after which a warm-started solve
#'   is accepted as it is. After any other status the problem is solved
#'   again without the warm start, with a warning.
#' @return an object of class `moreau_ipm_control`.
#' @examples
#' moreau_ipm_control(tol_gap_abs = 1e-6, tol_gap_rel = 1e-6)
#' @export
moreau_ipm_control <- function(tol_gap_abs = 1e-8,
                               tol_gap_rel = 1e-8,
                               tol_feas = 1e-8,
                               tol_infeas_abs = 1e-8,
                               tol_infeas_rel = 1e-8,
                               tol_ktratio = 1e-6,
                               max_step_fraction = 0.99,
                               equilibrate_enable = TRUE,
                               presolve_enable = TRUE,
                               direct_solve_method = c("auto", "qdldl", "faer-1t", "faer-nt", "faer"),
                               reduced_tol_gap_abs = 5e-5,
                               reduced_tol_gap_rel = 5e-5,
                               reduced_tol_feas = 1e-4,
                               reduced_tol_infeas_abs = 5e-12,
                               reduced_tol_infeas_rel = 5e-5,
                               reduced_tol_ktratio = 1e-4,
                               diff_method = c("auto", "smoothed", "exact"),
                               diff_smoothing_mu = 1e-4,
                               diff_smoothing_step_factor = 30,
                               chordal_decomposition_enable = TRUE,
                               chordal_decomposition_merge_method = c("clique_graph", "parent_child", "none"),
                               warm_start_no_retry = c("Solved", "AlmostSolved", "MaxIterations",
                                                       "CallbackTerminated")) {
  cuda_only <- "this linear solver exists only on CUDA"
  if (!is.character(warm_start_no_retry) || anyNA(warm_start_no_retry) ||
      !all(warm_start_no_retry %in% STATUS_NAMES)) {
    cli::cli_abort(
      "{.arg warm_start_no_retry} must be a character vector of solver statuses: {.val {STATUS_NAMES}}."
    )
  }
  direct_solve_method <- check_choice(
    direct_solve_method, c("auto", "qdldl", "faer-1t", "faer-nt", "faer"),
    "direct_solve_method",
    unavailable = c(cudss = cuda_only, riccati = cuda_only, woodbury = cuda_only)
  )
  diff_method <- check_choice(diff_method, c("auto", "smoothed", "exact"), "diff_method")
  chordal_decomposition_merge_method <- check_choice(
    chordal_decomposition_merge_method, c("clique_graph", "parent_child", "none"),
    "chordal_decomposition_merge_method"
  )

  max_step_fraction <- check_positive(max_step_fraction, "max_step_fraction")
  if (max_step_fraction > 1) {
    cli::cli_abort("{.arg max_step_fraction} must be at most 1.")
  }
  diff_smoothing_step_factor <- check_positive(diff_smoothing_step_factor, "diff_smoothing_step_factor")
  if (diff_smoothing_step_factor <= 1) {
    cli::cli_abort("{.arg diff_smoothing_step_factor} must be greater than 1.")
  }

  structure(
    list(
      tol_gap_abs = check_positive(tol_gap_abs, "tol_gap_abs"),
      tol_gap_rel = check_positive(tol_gap_rel, "tol_gap_rel"),
      tol_feas = check_positive(tol_feas, "tol_feas"),
      tol_infeas_abs = check_positive(tol_infeas_abs, "tol_infeas_abs"),
      tol_infeas_rel = check_positive(tol_infeas_rel, "tol_infeas_rel"),
      tol_ktratio = check_positive(tol_ktratio, "tol_ktratio"),
      max_step_fraction = max_step_fraction,
      equilibrate_enable = check_flag(equilibrate_enable, "equilibrate_enable"),
      presolve_enable = check_flag(presolve_enable, "presolve_enable"),
      direct_solve_method = direct_solve_method,
      reduced_tol_gap_abs = check_positive(reduced_tol_gap_abs, "reduced_tol_gap_abs"),
      reduced_tol_gap_rel = check_positive(reduced_tol_gap_rel, "reduced_tol_gap_rel"),
      reduced_tol_feas = check_positive(reduced_tol_feas, "reduced_tol_feas"),
      reduced_tol_infeas_abs = check_positive(reduced_tol_infeas_abs, "reduced_tol_infeas_abs"),
      reduced_tol_infeas_rel = check_positive(reduced_tol_infeas_rel, "reduced_tol_infeas_rel"),
      reduced_tol_ktratio = check_positive(reduced_tol_ktratio, "reduced_tol_ktratio"),
      diff_method = diff_method,
      diff_smoothing_mu = check_positive(diff_smoothing_mu, "diff_smoothing_mu"),
      diff_smoothing_step_factor = diff_smoothing_step_factor,
      chordal_decomposition_enable = check_flag(chordal_decomposition_enable, "chordal_decomposition_enable"),
      chordal_decomposition_merge_method = chordal_decomposition_merge_method,
      warm_start_no_retry = unique(warm_start_no_retry)
    ),
    class = "moreau_ipm_control"
  )
}

#' Devices this package can solve on
#'
#' @return a character vector. This version of the package solves on the CPU
#'   only, so the value is `"cpu"`.
#' @examples
#' moreau_available_devices()
#' @export
moreau_available_devices <- function() {
  "cpu"
}

## The default of `threads`: the option `moreau.threads` when set; otherwise
## half of the logical cores, at least 1, and at most `OMP_THREAD_LIMIT` when
## that variable holds a positive whole number. This is the rule of package
## 'data.table': a session on a shared machine does not take every core, and
## a check farm that sets `OMP_THREAD_LIMIT` is obeyed.
default_threads <- function() {
  option <- getOption("moreau.threads")
  if (!is.null(option)) {
    return(option)
  }
  cores <- parallel::detectCores(logical = TRUE)
  threads <- if (is.na(cores)) 1L else max(1L, cores %/% 2L)
  limit <- Sys.getenv("OMP_THREAD_LIMIT")
  if (grepl("^[0-9]{1,9}$", limit) && as.integer(limit) >= 1L) {
    threads <- min(threads, as.integer(limit))
  }
  threads
}

## The settings the Rust side takes, as two named lists.
## `warm_start_no_retry` is acted on in R and is not sent.
control_encode <- function(control) {
  ipm <- unclass(control$ipm)
  ipm$warm_start_no_retry <- NULL
  list(
    settings = control[c("max_iter", "time_limit", "verbose", "yolo", "yolo_num_iters")],
    ipm = c(ipm, list(max_threads = control$threads))
  )
}

## The settings the active-set solver takes, as one named list. A setting
## that is not in the list keeps the default of the C++ solver. As in
## Moreau's Python package:
##   - without `active_set` settings the iteration limit is `max_iter`;
##     with them it is their `iter_limit`
##   - a finite `time_limit` is passed on; an infinite one leaves the
##     solver's own default, which is no limit
control_encode_active_set <- function(control, threads) {
  settings <- if (is.null(control$active_set)) {
    list(iter_limit = control$max_iter)
  } else {
    unclass(control$active_set)
  }
  if (is.finite(control$time_limit)) {
    settings$time_limit <- control$time_limit
  }
  settings$max_threads <- threads
  settings
}

## ---------------------------------------------------------------------------
## Argument checks
## ---------------------------------------------------------------------------

## One of `choices`. A value named in `unavailable` gets its own message: it
## is a real option of the solver that this package does not provide.
check_choice <- function(x, choices, arg, unavailable = character()) {
  if (identical(x, choices)) {
    return(choices[[1L]])
  }
  if (!is.character(x) || length(x) != 1L || is.na(x)) {
    cli::cli_abort("{.arg {arg}} must be a single string, one of {.val {choices}}.")
  }
  if (x %in% names(unavailable)) {
    cli::cli_abort("{.code {arg} = \"{x}\"} is not available: {unavailable[[x]]}.")
  }
  if (!x %in% choices) {
    cli::cli_abort("{.arg {arg}} must be one of {.val {choices}}, not {.val {x}}.")
  }
  x
}

check_flag <- function(x, arg) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    cli::cli_abort("{.arg {arg}} must be {.code TRUE} or {.code FALSE}.")
  }
  x
}

check_whole <- function(x, arg, min) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x != trunc(x) || x < min ||
        x > .Machine$integer.max) {
    cli::cli_abort("{.arg {arg}} must be a single whole number, at least {min}.")
  }
  as.integer(x)
}

check_positive <- function(x, arg) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x <= 0) {
    cli::cli_abort("{.arg {arg}} must be a single positive number.")
  }
  as.numeric(x)
}
