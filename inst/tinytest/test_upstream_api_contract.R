## Port of Moreau's packages/moreau/tests/python/test_api_contract.py (tag
## v0.5.0, Apache License 2.0): the same problems and assertions.
## Differences of the interface, not of the tests: the Python solver is made
## from sparsity patterns and here from matrices, whose entries give the
## pattern; a batch is one problem per row there and one per column here; and
## the fields Python has on solver.info are part of the solution here.
##
## Not ported:
## - TestTorchBackward::test_torch_backward_basic: a test of the torch
##   interface.
## - TestGradientConsistency::test_cpu_gpu_gradient_agreement: needs CUDA and
##   torch.

source("upstream_helpers.R", local = TRUE)

p <- list(
  n = 2L,
  m = 3L,
  P = diag(2),
  P_values = c(1, 1),
  A = rbind(c(1, 1), c(1, 0), c(0, 1)),
  A_values = c(1, 1, 1, 1),
  q = c(2, 1),
  b = c(1, 0.7, 0.7),
  cones = moreau_cones(zero = 1, nonneg = 2)
)

compiled <- function(batch_size = 1L, enable_grad = FALSE) {
  moreau_compiled_solver(
    p$P, p$A, p$cones, batch_size = batch_size,
    control = moreau_control(device = "cpu", enable_grad = enable_grad)
  )
}

backward_single <- function() {
  solver <- compiled(1L, enable_grad = TRUE)
  moreau_setup(solver, cbind(p$P_values), cbind(p$A_values))
  moreau_solve(solver, cbind(p$q), cbind(p$b))
  moreau_backward(solver, dx = cbind(c(1, 0)), dz = matrix(0, p$m, 1), ds = matrix(0, p$m, 1))
}

backward_batch <- function(batch_size) {
  solver <- compiled(batch_size, enable_grad = TRUE)
  P_batch <- matrix(p$P_values, length(p$P_values), batch_size)
  A_batch <- matrix(p$A_values, length(p$A_values), batch_size)
  q_batch <- matrix(p$q, p$n, batch_size)
  b_batch <- matrix(p$b, p$m, batch_size)
  moreau_setup(solver, P_batch, A_batch)
  moreau_solve(solver, q_batch, b_batch)
  moreau_backward(
    solver,
    dx = matrix(1, p$n, batch_size),
    dz = matrix(0, p$m, batch_size),
    ds = matrix(0, p$m, batch_size)
  )
}

expected_keys <- c("dP_values", "dq", "dA_values", "db")

## @moreau test_api_contract.py::TestBackwardReturnKeys::test_backward_returns_six_keys_single
result <- backward_single()
missing_keys <- setdiff(expected_keys, names(result))
expect_identical(missing_keys, character(0))

## @moreau test_api_contract.py::TestBackwardReturnKeys::test_backward_returns_six_keys_batch
result <- backward_batch(3L)
missing_keys <- setdiff(expected_keys, names(result))
expect_identical(missing_keys, character(0))

## @moreau test_api_contract.py::TestBackwardReturnKeys::test_backward_single_vs_batch_same_keys
result_single <- backward_single()
result_batch <- backward_batch(3L)
expect_true(setequal(names(result_single), names(result_batch)))

## @moreau test_api_contract.py::TestSolveSignature::test_solve_works
solver <- compiled()
moreau_setup(solver, cbind(p$P_values), cbind(p$A_values))
result <- moreau_solve(solver, cbind(p$q), cbind(p$b))
expect_true("x" %in% names(result))
expect_true("status" %in% names(result))

## @moreau test_api_contract.py::TestSolutionFields::test_solution_has_required_fields
solver <- compiled()
moreau_setup(solver, cbind(p$P_values), cbind(p$A_values))
result <- moreau_solve(solver, cbind(p$q), cbind(p$b))
for (field in c("x", "z", "s")) {
  expect_true(field %in% names(result), info = field)
}
for (field in c("status", "obj_val")) {
  expect_true(field %in% names(result), info = field)
}
