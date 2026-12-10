if (requireNamespace("tinytest", quietly = TRUE)) {
  ## The package's own checks use at most 2 threads, whatever the machine.
  options(moreau.threads = 2L)
  tinytest::test_package("moreau")
}
