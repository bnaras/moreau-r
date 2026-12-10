## Port of Moreau's
## packages/moreau-cpu/tests/python/test_thread_pool_lifecycle.py (tag v0.5.0,
## Apache License 2.0): the same scenario and assertions. Once every solver
## of a process is released, a forked child process must be able to create a
## solver and solve: it must not wait for worker threads that existed only in
## the parent.
##
## As the Python test does, this runs in a fresh process, and only where
## processes can be forked. The Python test forks with multiprocessing; here
## the child comes from parallel::mcparallel().

source("upstream_helpers.R", local = TRUE)

## @moreau test_thread_pool_lifecycle.py::test_fresh_solver_after_releasing_parent_solvers_and_forking
if (.Platform$OS.type == "unix") {
  lib <- dirname(find.package("moreau"))
  code <- c(
    sprintf("library(moreau, lib.loc = %s)", deparse(lib)),
    "make_solver <- function() {",
    "  solver <- moreau_compiled_solver(",
    "    P = matrix(1), A = matrix(1), cones = moreau_cones(nonneg = 1),",
    "    batch_size = 1L, control = moreau_control(verbose = FALSE, threads = 2L)",
    "  )",
    "  moreau_setup(solver, 1, 1)",
    "  solver",
    "}",
    "check_solution <- function(solver) {",
    "  solution <- moreau_solve(solver, -1, 10)",
    "  stopifnot(abs(solution$x[1] - 1) < 1e-6)",
    "}",
    "first <- make_solver()",
    "second <- make_solver()",
    "check_solution(first)",
    "rm(first)",
    "invisible(gc())",
    "## Releasing one solver must not stop the workers of another.",
    "check_solution(second)",
    "rm(second)",
    "invisible(gc())",
    "child <- parallel::mcparallel({",
    "  check_solution(make_solver())",
    "  TRUE",
    "})",
    "result <- parallel::mccollect(child, wait = FALSE, timeout = 10)",
    "if (is.null(result)) {",
    "  tools::pskill(child$pid, tools::SIGKILL)",
    "  parallel::mccollect(child)",
    "  stop(\"fresh child solver hung after parent solvers were released\")",
    "}",
    "if (!isTRUE(result[[1]])) {",
    "  stop(\"child solver failed: \", paste(format(result[[1]]), collapse = \" \"))",
    "}"
  )
  script <- tempfile(fileext = ".R")
  log <- tempfile(fileext = ".log")
  writeLines(code, script)
  returncode <- system2(
    file.path(R.home("bin"), "Rscript"), shQuote(script),
    env = c("OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1"),
    stdout = log, stderr = log, timeout = 30
  )
  expect_identical(returncode, 0L, info = paste(readLines(log), collapse = "\n"))
  unlink(c(script, log))
}
