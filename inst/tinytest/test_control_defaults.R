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

## The thread default is the option `moreau.threads`, or 2.
old <- options(moreau.threads = NULL)
expect_identical(moreau_control()$threads, 2L)
options(moreau.threads = 4L)
expect_identical(moreau_control()$threads, 4L)
options(old)
