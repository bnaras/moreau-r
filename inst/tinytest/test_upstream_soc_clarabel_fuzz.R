## Port of Moreau's packages/moreau/tests/python/test_soc_clarabel_fuzz.py
## (tag v0.5.0, Apache License 2.0): the same problems, assertions and
## tolerances. Second-order cones of several dimensions, solved on the CPU
## and compared with the Clarabel solver. The tests of that file whose
## problems come from numpy seeds: TestSOCSpecificDims and TestSOCEdgeCases.
##
## The problems and Clarabel's results are in
## upstream_soc_clarabel_fuzz_data.R, written by
## dev/ref_upstream_soc_clarabel_fuzz.py. Upstream marks the whole file as
## slow and skips it unless pytest is run with --runslow.
##
## Not ported:
## - TestSOCClarabelFuzz::test_cpu_vs_clarabel,
##   TestSOCLargeDimsFuzz::test_large_soc_cpu_vs_clarabel,
##   TestSOCHardProblems::test_ill_conditioned_cpu_vs_clarabel and
##   test_dense_cpu_vs_clarabel,
##   TestSOCMixedConesFuzz::test_mixed_cones_vs_clarabel: their problems are
##   drawn by the Python package hypothesis (100 to 200 problems per test),
##   which cannot be repeated here.
## - Every test with "gpu" in its name, and the classes TestSOCCpuGpuFuzz
##   and TestSOCBatchedFuzz: they need CUDA (and hypothesis).

source("upstream_helpers.R", local = TRUE)
source("upstream_soc_clarabel_fuzz_data.R", local = TRUE)

## The matrices of a problem of the data file.
problem <- function(d) {
  n <- length(d$q)
  m <- length(d$b)
  list(
    P = diag(d$P_diag),
    q = d$q,
    A = if (is.null(d$A)) diag(1, m, n) else matrix(d$A, m, n, byrow = TRUE),
    b = d$b,
    cones = moreau_cones(soc = d$soc)
  )
}

## _solve_moreau() of the upstream file.
solve_moreau <- function(p) {
  moreau(p$P, p$q, p$A, p$b, p$cones,
         control = moreau_control(device = "cpu", enable_grad = FALSE))
}

norm2 <- function(v) sqrt(sum(v^2))

## _verify_soc_membership() of the upstream file: s[1] >= ||s[-1]|| for each
## cone. `offset` is the number of rows before the first cone.
verify_soc_membership <- function(s, soc_dims, offset, tol = 1e-6) {
  ok <- TRUE
  idx <- offset
  for (d in soc_dims) {
    s_cone <- s[idx + seq_len(d)]
    ok <- ok && s_cone[1] >= -tol && s_cone[1] + tol >= norm2(s_cone[-1])
    idx <- idx + d
  }
  ok
}

## _verify_kkt() of the upstream file: primal and dual feasibility.
verify_kkt <- function(p, sol, tol = 1e-4) {
  Ax <- drop(p$A %*% sol$x)
  Px <- drop(p$P %*% sol$x)
  prim_res <- Ax + sol$s - p$b
  prim_scale <- max(norm2(p$b), norm2(Ax), 1)
  dual_res <- Px + p$q + drop(crossprod(p$A, sol$z))
  dual_scale <- max(norm2(p$q), norm2(Px), 1)
  c(primal = norm2(prim_res) < max(tol, prim_scale * tol),
    dual = norm2(dual_res) < max(tol, dual_scale * tol))
}

## @moreau test_soc_clarabel_fuzz.py::TestSOCSpecificDims::test_cpu_vs_clarabel_fixed_dims
## Specific cone dimensions, well-conditioned problems.
for (d in upstream_soc_clarabel_fuzz_data$fixed_dims) {
  label <- paste("soc_dims", paste(d$soc, collapse = " "))
  p <- problem(d)
  sol <- solve_moreau(p)
  expect_true(solved_or_almost(sol$status), info = label)
  expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-6), info = label)
  expect_true(allclose(sol$x, d$clarabel_x, rtol = 1e-5, atol = 1e-5), info = label)
  kkt <- verify_kkt(p, sol)
  expect_true(kkt[["primal"]], info = label)
  expect_true(kkt[["dual"]], info = label)
}

## @moreau test_soc_clarabel_fuzz.py::TestSOCSpecificDims::test_cpu_vs_clarabel_multi_seed
## Each configuration of dimensions with several seeds, and a dense A.
for (d in upstream_soc_clarabel_fuzz_data$multi_seed) {
  label <- paste("soc_dims", paste(d$soc, collapse = " "), "seed", d$seed)
  sol <- solve_moreau(problem(d))
  expect_true(solved_or_almost(sol$status), info = label)
  expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-5), info = label)
}

## @moreau test_soc_clarabel_fuzz.py::TestSOCEdgeCases::test_single_soc_dim_2
## The smallest second-order cone, of dimension 2.
d <- upstream_soc_clarabel_fuzz_data$single_soc_dim_2
sol <- solve_moreau(problem(d))
expect_true(solved_or_almost(sol$status))
expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-6))

## @moreau test_soc_clarabel_fuzz.py::TestSOCEdgeCases::test_many_small_soc_cones
## 20 second-order cones of dimension 3.
d <- upstream_soc_clarabel_fuzz_data$many_small_soc_cones
sol <- solve_moreau(problem(d))
expect_true(solved_or_almost(sol$status))
expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-5))

## @moreau test_soc_clarabel_fuzz.py::TestSOCEdgeCases::test_single_huge_soc
## One second-order cone of dimension 100.
d <- upstream_soc_clarabel_fuzz_data$single_huge_soc
sol <- solve_moreau(problem(d))
expect_true(solved_or_almost(sol$status))
expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-5))

## @moreau test_soc_clarabel_fuzz.py::TestSOCEdgeCases::test_near_boundary_soc
## Problems whose optimal s is near the boundary of the cone.
for (d in upstream_soc_clarabel_fuzz_data$near_boundary) {
  ## The upstream test skips a seed that Clarabel does not solve.
  if (!d$clarabel_solved) next
  label <- paste("dim", d$soc, "seed", d$seed)
  sol <- solve_moreau(problem(d))
  expect_true(solved_or_almost(sol$status), info = label)
  expect_true(allclose(sol$obj_val, d$clarabel_obj, rtol = 1e-4), info = label)
  expect_true(verify_soc_membership(sol$s, d$soc, offset = 0), info = label)
}
