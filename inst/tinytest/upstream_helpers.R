## Comparisons used by Moreau's own Python tests, for the test_upstream_*.R
## files, which are ports of those tests. Each returns TRUE or FALSE.

## numpy.testing.assert_allclose(actual, desired, rtol = 1e-7, atol = 0) and
## numpy.allclose(a, b, rtol = 1e-5, atol = 1e-8): every entry within
## atol + rtol * |desired|. The defaults here are those of assert_allclose.
allclose <- function(actual, desired, rtol = 1e-7, atol = 0) {
  stopifnot(length(desired) == length(actual) || length(desired) == 1L)
  all(abs(actual - desired) <= atol + rtol * abs(desired))
}

## numpy.allclose() with its own defaults.
np_allclose <- function(a, b) {
  allclose(a, b, rtol = 1e-5, atol = 1e-8)
}

## actual == pytest.approx(expected, rel = rel): within the larger of
## rel * |expected| and 1e-12.
approx <- function(actual, expected, rel = 1e-6) {
  abs(actual - expected) <= max(rel * abs(expected), 1e-12)
}

## Moreau's tests accept either status where they say so.
solved_or_almost <- function(status) {
  all(status %in% c("Solved", "AlmostSolved"))
}
