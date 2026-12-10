## The defaults of moreau_control() and moreau_ipm_control() are the defaults
## of the Rust solver, with two deliberate differences:
##   verbose      the Rust default is TRUE; the R default is FALSE, as in
##                Moreau's Python package
##   max_threads  the Rust default is 0 (all cores); R passes `threads`

rust <- moreau:::moreau_rust_default_settings()
control <- moreau_control()
enc <- moreau:::control_encode(control)

## Every setting the Rust side knows is sent, and nothing else.
expect_identical(sort(names(enc$settings)), sort(names(rust$settings)))
expect_identical(sort(names(enc$ipm)), sort(names(rust$ipm)))

for (name in setdiff(names(rust$settings), "verbose")) {
  expect_equal(enc$settings[[name]], rust$settings[[name]], info = name)
}
expect_true(rust$settings$verbose)
expect_false(control$verbose)

for (name in setdiff(names(rust$ipm), "max_threads")) {
  expect_equal(enc$ipm[[name]], rust$ipm[[name]], info = name)
}
expect_identical(rust$ipm$max_threads, 0L)
expect_identical(enc$ipm$max_threads, control$threads)

## The thread default: the option `moreau.threads` when set; otherwise half
## of the logical cores (at least 1), and at most `OMP_THREAD_LIMIT`.
old <- options(moreau.threads = NULL)
old_limit <- Sys.getenv("OMP_THREAD_LIMIT", unset = NA)
half <- function() {
  cores <- parallel::detectCores(logical = TRUE)
  if (is.na(cores)) 1L else max(1L, cores %/% 2L)
}

Sys.unsetenv("OMP_THREAD_LIMIT")
expect_identical(moreau_control()$threads, half())

## The limit caps the default, and the solver's thread pool with it.
Sys.setenv(OMP_THREAD_LIMIT = "1")
expect_identical(moreau_control()$threads, 1L)
capped <- moreau_compiled_solver(diag(2), rbind(c(1, 1)), moreau_cones(zero = 1),
                                 batch_size = 4)
expect_identical(capped$ptr$num_threads(), 1L)

## A limit above the default does not raise it; a limit that is not a
## positive whole number is ignored.
Sys.setenv(OMP_THREAD_LIMIT = "1000000")
expect_identical(moreau_control()$threads, half())
for (bad in c("0", "-1", "two", "1.5", "")) {
  Sys.setenv(OMP_THREAD_LIMIT = bad)
  expect_identical(moreau_control()$threads, half(), info = bad)
}

## An explicit value wins over the limit: the option, and the argument.
Sys.setenv(OMP_THREAD_LIMIT = "1")
options(moreau.threads = 4L)
expect_identical(moreau_control()$threads, 4L)
expect_identical(moreau_control(threads = 3)$threads, 3L)
explicit <- moreau_compiled_solver(diag(2), rbind(c(1, 1)), moreau_cones(zero = 1),
                                   batch_size = 4)
expect_identical(explicit$ptr$num_threads(), 4L)

if (is.na(old_limit)) Sys.unsetenv("OMP_THREAD_LIMIT") else Sys.setenv(OMP_THREAD_LIMIT = old_limit)
options(old)
