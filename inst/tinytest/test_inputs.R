## Input validation: a wrong input gives an error, never a wrong answer.

P <- diag(2)
q <- c(2, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
b <- c(1, 0.7, 0.7)
cones <- moreau_cones(zero = 1, nonneg = 2)

## P must hold both triangles.
expect_error(
  moreau(matrix(c(1, 0, 1, 1), 2, 2), q, A, b, cones),
  "not symmetric"
)

## Dimensions must agree.
expect_error(moreau(diag(3), q, A, b, cones), "length 2")
expect_error(moreau(P, q, A[, 1, drop = FALSE], b, cones), "3 by 1")
expect_error(moreau(P, q, A, b[1:2], cones), "length 2")
expect_error(moreau(P, q, A, b, moreau_cones(nonneg = 2)), "2 rows")

## Data must be numeric, without missing values.
expect_error(moreau(P, c(2, NA), A, b, cones), "missing")
expect_error(moreau(P, c(2, Inf), A, b, cones), "infinite")
expect_error(moreau(P, q, replace(A, 1, NA), b, cones), "missing or infinite")
expect_error(moreau(P, q, "A", b, cones), "numeric matrix")

## Cones and settings must come from their constructors.
expect_error(moreau(P, q, A, b, list(zero = 1, nonneg = 2)), "moreau_cones")
expect_error(moreau(P, q, A, b, cones, control = list()), "moreau_control")

## Cone descriptions are checked.
expect_error(moreau_cones(zero = -1), "nonnegative whole number")
expect_error(moreau_cones(nonneg = 1.5), "nonnegative whole number")
expect_error(moreau_cones(soc = 1), "at least 2")
expect_error(moreau_cones(psd = 0), "at least 1")
expect_error(moreau_cones(power = 1), "strictly between 0 and 1")
expect_error(moreau_cones(gen_power = list(list(alpha = c(0.5, 0.6), dim2 = 1))), "sum to 1")
expect_error(moreau_cones(gen_power = list(list(alpha = c(0.5, 0.5)))), "alpha.*dim2")

## The rows the cones take.
expect_identical(moreau:::cones_num_rows(moreau_cones()), 0L)
expect_identical(
  moreau:::cones_num_rows(moreau_cones(
    zero = 1, nonneg = 2, soc = c(3, 4), psd = 3, exp = 2, power = 0.3,
    gen_power = list(list(alpha = c(0.5, 0.5), dim2 = 2))
  )),
  ## 1 + 2 + 7 + 6 + 6 + 3 + 4
  29L
)
## A k by k semidefinite cone takes k (k + 1) / 2 rows.
expect_identical(moreau:::cones_num_rows(moreau_cones(psd = c(1, 2, 4, 5))), 1L + 3L + 10L + 15L)

## Settings are checked, and options the solver has elsewhere but this
## package does not provide say so.
expect_error(moreau_control(max_iter = 0), "at least 1")
expect_error(moreau_control(time_limit = -1), "positive")
expect_error(moreau_control(verbose = NA), "TRUE")
expect_error(moreau_control(device = "cuda"), "no CUDA backend")
expect_error(moreau_control(device = "gpu"), "must be one of")
expect_identical(moreau_control(solver = "active_set")$solver, "active_set")
expect_identical(moreau_control()$solver, "auto")
expect_error(moreau_control(yolo = TRUE, enable_grad = TRUE), "cannot be combined")
expect_error(moreau_control(ipm = list()), "moreau_ipm_control")
expect_error(moreau_ipm_control(tol_feas = 0), "positive")
expect_error(moreau_ipm_control(max_step_fraction = 1.5), "at most 1")
expect_error(moreau_ipm_control(direct_solve_method = "cudss"), "only on CUDA")
expect_error(moreau_ipm_control(diff_method = "fast"), "must be one of")

## presolve_enable is a flag, and it is sent to the solver. Moreau 0.5.0
## switches presolve off in every solve, so both values give the same solve.
expect_error(moreau_ipm_control(presolve_enable = NA), "TRUE")
expect_false(moreau_ipm_control(presolve_enable = FALSE)$presolve_enable)
no_presolve <- moreau_control(ipm = moreau_ipm_control(presolve_enable = FALSE))
expect_false(moreau:::control_encode(no_presolve)$ipm$presolve_enable)
lp <- list(q = c(-1, -1), A = rbind(c(1, 2), c(3, 1), c(-1, 0), c(0, -1)),
           b = c(4, 6, 0, 0), cones = moreau_cones(nonneg = 4))
with_presolve <- moreau(NULL, lp$q, lp$A, lp$b, lp$cones)
without_presolve <- moreau(NULL, lp$q, lp$A, lp$b, lp$cones, control = no_presolve)
expect_identical(without_presolve$status, "Solved")
expect_identical(without_presolve$x, with_presolve$x)

expect_identical(moreau_available_devices(), "cpu")
expect_identical(moreau_control(threads = 3)$threads, 3L)
expect_false(moreau_control(yolo = TRUE, verbose = TRUE)$verbose)
