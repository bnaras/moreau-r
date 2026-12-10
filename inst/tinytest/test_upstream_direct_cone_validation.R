## Port of Moreau's packages/moreau/tests/python/test_direct_cone_validation.py
## (tag v0.5.0, Apache License 2.0): the same inputs and assertions.
## Differences of the interface, not of the tests: Python's
## DirectConeSpec(kind, indices) is moreau_dir_cone(kind, indices) here;
## indices start at 1 here and at 0 there; the kind "psd_triangle" is "psd"
## here; errors are matched against this package's own messages.
##
## Not ported:
## - test_xconespec_psd_requires_psd_k and test_xconespec_nonneg_rejects_psd_k:
##   moreau_dir_cone() has no psd_k argument. The matrix size of a
##   semidefinite cone follows from the number of indices.
## - test_cones_validate_dir_cone_indices_oob: this package has no separate
##   function that checks the indices against the number of variables. The
##   check is made when the solver is created, which
##   test_solver_out_of_bounds_index_raises_before_backend covers.
## - test_cones_degree_includes_dir_cones and
##   test_cones_degree_counts_each_x_cone_kind: this package has no degree()
##   of the cones.
## - test_cones_reject_unknown_fields[dir_cone]: in R an argument named
##   dir_cone is the argument dir_cones (partial matching), so it is used and
##   not rejected. The other two instances of the test are ported.

source("upstream_helpers.R", local = TRUE)

## ---------- moreau_dir_cone() validation ----------

## @moreau test_direct_cone_validation.py::test_xconespec_nonneg_valid
spec <- moreau_dir_cone("nonneg", 4)
expect_identical(length(spec$indices), 1L)
expect_identical(spec$kind, "nonneg")
expect_identical(spec$indices, 4L)
expect_null(spec$psd_k)

## @moreau test_direct_cone_validation.py::test_xconespec_soc_valid
spec <- moreau_dir_cone("soc", 1:4)
expect_identical(length(spec$indices), 4L)

## @moreau test_direct_cone_validation.py::test_xconespec_psd_valid
## A 3 by 3 matrix: 6 indices.
spec <- moreau_dir_cone("psd", 1:6)
expect_identical(length(spec$indices), 6L)

## @moreau test_direct_cone_validation.py::test_xconespec_rejects_empty_indices
expect_error(moreau_dir_cone("nonneg", integer(0)), "nonempty")

## @moreau test_direct_cone_validation.py::test_xconespec_rejects_duplicate_indices
expect_error(moreau_dir_cone("nonneg", c(3, 3)), "duplicates")

## @moreau test_direct_cone_validation.py::test_xconespec_rejects_negative_indices
## Python's index -1 is one below the first entry; that is 0 here.
expect_error(moreau_dir_cone("nonneg", 0), "at least 1")

## @moreau test_direct_cone_validation.py::test_xconespec_soc_rejects_size_one
expect_error(moreau_dir_cone("soc", 1), "at least 2 indices")

## @moreau test_direct_cone_validation.py::test_xconespec_psd_rejects_wrong_length
## A 3 by 3 matrix needs 6 indices; 5 are given.
expect_error(moreau_dir_cone("psd", 1:5), "cannot take 5 indices")

## ---------- moreau_cones(dir_cones = ) validation ----------

## @moreau test_direct_cone_validation.py::test_cones_dir_cones_disjoint_ok
cones <- moreau_cones(
  dir_cones = list(
    moreau_dir_cone("nonneg", 1:2),
    moreau_dir_cone("soc", 3:5)
  )
)
expect_identical(length(cones$dir_cones), 2L)

## @moreau test_direct_cone_validation.py::test_cones_dir_cones_overlapping_rejected
expect_error(
  moreau_cones(
    dir_cones = list(
      moreau_dir_cone("nonneg", 2:3),
      moreau_dir_cone("nonneg", 3:4)
    )
  ),
  "belongs to direct cones"
)

## @moreau test_direct_cone_validation.py::test_solver_out_of_bounds_index_raises_before_backend
P <- diag(c(1, 1))
q <- c(1, 1)
A <- rbind(c(1, 1))
b <- 1
## n = 2, but entry 6 does not exist.
cones <- moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", 6))
expect_error(moreau_solver(P, q, A, b, cones = cones),
             "uses entry 6 of .* the number of variables is 2")

## @moreau test_direct_cone_validation.py::test_cones_reject_unknown_fields
## The message is R's own ("unused argument"), which depends on the language
## of the session, so it is not matched.
for (field in c("x_cones", "num_nonnegative_cones")) {
  args <- stats::setNames(list(list(moreau_dir_cone("nonneg", 1))), field)
  expect_error(do.call(moreau_cones, args), info = field)
}

## @moreau test_direct_cone_validation.py::test_direct_cone_rejects_unknown_fields
expect_error(moreau_dir_cone("nonneg", indices = 1, index = 2))

## @moreau test_direct_cone_validation.py::test_direct_generalized_power_rejects_nonfinite_weights
for (weight in c(NaN, Inf, -Inf)) {
  expect_error(
    moreau_dir_cone("gen_power", indices = 1:2, alpha = weight, dim2 = 1),
    "positive numbers",
    info = weight
  )
}
