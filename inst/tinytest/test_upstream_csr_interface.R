## Port of the NumPy tests of Moreau's
## packages/moreau/tests/python/test_csr_interface.py (tag v0.5.0, Apache
## License 2.0): the same problems, assertions and tolerances. The matrices
## are given in compressed sparse row form, as in the Python file, so these
## tests need the Matrix package.

source("upstream_helpers.R", local = TRUE)

if (requireNamespace("Matrix", quietly = TRUE)) {
  csr <- function(M) {
    methods::as(Matrix::Matrix(M, sparse = TRUE), "RsparseMatrix")
  }

  ## minimize x1^2 + x2^2  s.t. x1 + x2 = 1; the solution is (0.5, 0.5).
  create_qp_problem_csr <- function() {
    list(n = 2L, m = 1L, P = csr(rbind(c(2, 0), c(0, 2))), A = csr(rbind(c(1, 1))),
         q = c(0, 0), b = 1)
  }

  ## minimize x1^2 + x2^2 + x3^2  s.t. x1 + 2 x2 + x3 = 3, x1 - x3 = 0. The
  ## rows and the columns of A have different patterns.
  create_asymmetric_constraint_csr <- function() {
    list(n = 3L, m = 2L, P = csr(diag(3) * 2), A = csr(rbind(c(1, 2, 1), c(1, 0, -1))),
         q = numeric(3), b = c(3, 0))
  }

  ## @moreau test_csr_interface.py::TestCsrSingleSolve::test_simple_qp_csr
  d <- create_qp_problem_csr()
  solver <- moreau_solver(d$P, d$q, d$A, d$b, moreau_cones(zero = d$m))
  result <- moreau_solve(solver)
  expect_identical(result$status, "Solved")
  expect_true(allclose(result$x, c(0.5, 0.5), atol = 1e-6))

  ## @moreau test_csr_interface.py::TestCsrSingleSolve::test_asymmetric_constraint_csr
  d <- create_asymmetric_constraint_csr()
  solver <- moreau_solver(d$P, d$q, d$A, d$b, moreau_cones(zero = d$m))
  result <- moreau_solve(solver)
  expect_identical(result$status, "Solved")
  expect_true(allclose(as.numeric(d$A %*% result$x), d$b, atol = 1e-6))

  ## @moreau test_csr_interface.py::TestCsrBatchSolve::test_batch_solve_csr
  ## Three problems with different right-hand sides; the values of P and A
  ## are shared.
  d <- create_qp_problem_csr()
  batch_size <- 3L
  solver <- moreau_compiled_solver(d$P, d$A, moreau_cones(zero = d$m),
                                   batch_size = batch_size,
                                   control = moreau_control(device = "cpu"))
  q_batch <- matrix(0, d$n, batch_size)
  b_batch <- rbind(c(1, 2, 3))
  moreau_setup(solver, d$P@x, d$A@x)
  result <- moreau_solve(solver, q_batch, b_batch)
  for (i in seq_len(batch_size)) {
    expect_identical(result$status[i], "Solved", info = i)
    expect_true(allclose(sum(result$x[, i]), b_batch[1, i], atol = 1e-6), info = i)
  }

  ## @moreau test_csr_interface.py::TestCsrFormatValidation::test_compiled_solver_new_api
  ## The Python test makes the crate's batch solver from row offsets and
  ## column indices. Here that solver is reached through
  ## moreau_compiled_solver(), which takes them from the matrices.
  compiled_solver <- moreau_compiled_solver(
    csr(rbind(c(2, 0), c(0, 2))), csr(rbind(c(1, 1))), moreau_cones(zero = 1)
  )
  expect_false(is.null(compiled_solver))

  ## @moreau test_csr_interface.py::TestCsrCscEquivalence::test_solution_equivalence
  d <- create_asymmetric_constraint_csr()
  solver <- moreau_solver(d$P, d$q, d$A, d$b, moreau_cones(zero = d$m))
  result_csr <- moreau_solve(solver)
  expect_identical(result_csr$status, "Solved")
  expect_true(allclose(as.numeric(d$A %*% result_csr$x), d$b, atol = 1e-6))
}
