## Port of Moreau's packages/moreau/tests/python/test_direct_cone_kkt.py (tag
## v0.5.0, Apache License 2.0): the same problems, assertions and tolerances.
## Problems with a known optimum ("planted"), with one direct cone and one
## slack cone of every kind: the optimality conditions, warm starts from the
## known optimum, the same problem written with slack rows only, directional
## derivatives against finite differences, and batches.
##
## Upstream builds the planted problems with numpy random numbers, in its
## helper module cone_test_utils.py. dev/ref_upstream_direct_cone_kkt.py
## builds them in the same way and writes them to
## upstream_direct_cone_kkt_data.R, with the random numbers of the derivative
## test. The checks of that module (KKTProblem.check, assert_member) are
## ported here.
##
## Differences of the interface, not of the tests: indices start at 1 here; a
## batch is one problem per column here; a solution is its own warm start;
## where Python turns warnings into errors around a warm-started solve (a
## failed warm start is solved again cold, with a warning), expect_silent()
## does the same here.
##
## Not ported: test_all_cones_delayed_chained_backward, which tests the
## PyTorch interface.

source("upstream_helpers.R", local = TRUE)
source("upstream_direct_cone_kkt_data.R", local = TRUE)
kkt_data <- upstream_direct_cone_kkt_data

## ---------- From Moreau's cone_test_utils.py ----------

## The symmetric matrix whose scaled upper triangle is `vector`.
smat <- function(vector, k) {
  U <- matrix(0, k, k)
  U[upper.tri(U, diag = TRUE)] <- vector
  off <- upper.tri(U)
  U[off] <- U[off] / sqrt(2)
  M <- U + t(U)
  diag(M) <- diag(U)
  M
}

## The general eigenvalue routine: the symmetric one crashes with some
## linear algebra libraries on macOS.
min_eigenvalue <- function(M) {
  min(Re(eigen(M, symmetric = FALSE, only.values = TRUE)$values))
}

## assert_member(): the inequalities of a cone, or of its dual cone. Returns
## TRUE or FALSE. `spec` is an object from moreau_dir_cone(), which says
## which cone and with which parameters.
is_member <- function(spec, vector, dual = FALSE, tol = 2e-5) {
  v <- vector / max(1, sqrt(sum(vector^2)))
  if (!all(is.finite(v))) {
    return(FALSE)
  }
  if (spec$kind == "nonneg") {
    return(min(v) >= -tol)
  }
  if (spec$kind == "soc") {
    return(v[1] >= sqrt(sum(v[-1]^2)) - tol)
  }
  if (spec$kind == "psd") {
    return(min_eigenvalue(smat(v, spec$psd_k)) >= -tol)
  }
  if (spec$kind == "exp") {
    if (dual) {
      v <- c(-v[2], -v[1], exp(1) * v[3])
    }
    if (!(v[2] >= -tol && v[3] >= -tol)) {
      return(FALSE)
    }
    if (v[2] > tol) {
      return(v[1] <= v[2] * log(max(v[3], tol) / v[2]) + tol)
    }
    return(v[1] <= tol)
  }
  alpha <- if (spec$kind == "power") c(spec$alpha, 1 - spec$alpha) else spec$alpha
  head <- v[seq_along(alpha)]
  if (min(head) < -tol) {
    return(FALSE)
  }
  if (dual) {
    head <- head / alpha
  }
  radius <- prod(pmax(head, 0)^alpha)
  sqrt(sum(v[-seq_along(alpha)]^2)) <= radius + tol
}

## slack_cones(): the slack cones with the kinds and sizes of `specs`.
slack_cones <- function(specs, zero = 0, direct = list()) {
  kinds <- vapply(specs, function(s) s$kind, "")
  sizes <- vapply(specs, function(s) length(s$indices), 1L)
  moreau_cones(
    zero = zero,
    nonneg = sum(sizes[kinds == "nonneg"]),
    soc = sizes[kinds == "soc"],
    psd = vapply(specs[kinds == "psd"], function(s) s$psd_k, 1L),
    exp = sum(kinds == "exp"),
    power = vapply(specs[kinds == "power"], function(s) s$alpha, 1),
    gen_power = lapply(specs[kinds == "gen_power"],
                       function(s) list(alpha = s$alpha, dim2 = s$dim2)),
    dir_cones = direct
  )
}

## planted_problem(): the problem of a set of cone cases, from the data
## file. The slack cones have the kinds and sizes of the direct cones, in
## the same order, after one equality row.
planted_problem <- function(cases = "all") {
  d <- kkt_data$problems[[cases]]
  direct <- lapply(d$dir_cones, function(s) {
    moreau_dir_cone(s$kind, s$indices, alpha = s$alpha, dim2 = s$dim2)
  })
  slack <- lapply(d$dir_cones, function(s) {
    moreau_dir_cone(s$kind, seq_along(s$indices), alpha = s$alpha, dim2 = s$dim2)
  })
  list(
    P = matrix(d$P, d$n, d$n),
    q = d$q,
    A = matrix(d$A, d$m, d$n),
    b = d$b,
    cones = slack_cones(slack, zero = 1, direct = direct),
    slack_specs = slack,
    optimum = d$optimum
  )
}

## KKTProblem.solver()
planted_solver <- function(problem, equilibrate = TRUE, ipm_options = list(), ...) {
  ipm <- do.call(
    moreau_ipm_control,
    c(list(equilibrate_enable = equilibrate, chordal_decomposition_enable = FALSE),
      ipm_options)
  )
  moreau_solver(
    problem$P, problem$q, problem$A, problem$b, cones = problem$cones,
    control = moreau_control(device = "cpu", solver = "ipm", verbose = FALSE, ipm = ipm, ...)
  )
}

dir_indices <- function(problem) {
  unlist(lapply(problem$cones$dir_cones, function(s) s$indices))
}

## KKTProblem.check(): the names of the checks that `sol` fails; none for a
## solution that passes. One check per assertion of upstream.
kkt_failures <- function(problem, sol, tol = 2e-5) {
  failed <- character(0)
  note <- function(ok, name) {
    if (!isTRUE(ok)) failed <<- c(failed, name)
  }
  indices <- dir_indices(problem)
  residual <- drop(problem$P %*% sol$x) + problem$q + drop(crossprod(problem$A, sol$z))
  residual[indices] <- residual[indices] - sol$z_x
  scale <- max(1, max(abs(problem$q)), max(abs(problem$b)))
  note(allclose(residual / scale, 0, atol = tol), "stationarity")
  note(allclose((drop(problem$A %*% sol$x) + sol$s - problem$b) / scale, 0, atol = tol),
       "primal feasibility")
  note(allclose(sol$s[1], 0, atol = tol), "equality row")
  groups <- list(
    list("direct", problem$cones$dir_cones, sol$x[indices], sol$z_x, 0L),
    list("slack", problem$slack_specs, sol$s, sol$z, 1L)
  )
  for (g in groups) {
    offset <- g[[5]]
    for (i in seq_along(g[[2]])) {
      spec <- g[[2]][[i]]
      idx <- offset + seq_along(spec$indices)
      u <- g[[3]][idx]
      v <- g[[4]][idx]
      label <- paste(g[[1]], "cone", i, spec$kind)
      note(is_member(spec, u, tol = tol), paste(label, "primal membership"))
      note(is_member(spec, v, dual = TRUE, tol = tol), paste(label, "dual membership"))
      note(abs(sum(u * v)) <= tol * max(1, sqrt(sum(u^2)) * sqrt(sum(v^2))),
           paste(label, "complementarity"))
      offset <- offset + length(spec$indices)
    }
  }
  note(allclose(sol$x, problem$optimum$x, atol = 3e-4, rtol = 3e-4), "x at the optimum")
  note(allclose(sol$z_x, problem$optimum$z_x, atol = 3e-4, rtol = 3e-4), "z_x at the optimum")
  note(allclose(sol$z, problem$optimum$z, atol = 3e-4, rtol = 3e-4), "z at the optimum")
  failed
}

## The case sets of upstream's parametrized tests: each case alone, and all.
case_sets <- c("nonneg", "soc3", "soc6", "psd2", "psd3", "exp", "power", "gen_power", "all")

## ---------- The tests ----------

## @moreau test_direct_cone_kkt.py::test_boundary_warm_start_respects_tolerances
## x* = (0, 1), z_x* = 1. The perturbations of the warm start are below the
## smoothing floor of 1e-6 and above the tolerance asked for. They must not
## leave the interior point method stuck.
for (equilibrate in c(FALSE, TRUE)) {
  for (equality_rows in c(FALSE, TRUE)) {
    for (perturbation in c("exact", "dual", "primal", "gap")) {
      info <- paste(equilibrate, equality_rows, perturbation)
      P <- diag(c(2, 4))
      q <- c(1, -4)
      A <- if (equality_rows) rbind(c(0, 1)) else matrix(0, 0, 2)
      b <- rep(1, nrow(A))
      warm <- list(x = c(0, 1), z = numeric(length(b)), s = numeric(length(b)), z_x = 1)
      if (perturbation == "dual") {
        warm$z_x[1] <- warm$z_x[1] + 5e-7
      } else if (perturbation == "primal") {
        warm$x[2] <- warm$x[2] + 5e-7
      } else if (perturbation == "gap") {
        warm$x[1] <- warm$x[1] + 5e-7
        ## Keeps stationarity while it perturbs complementarity.
        warm$z_x[1] <- warm$z_x[1] + 1e-6
      }
      solver <- moreau_solver(
        P, q, A, b,
        cones = moreau_cones(zero = length(b), dir_cones = moreau_dir_cone("nonneg", 1)),
        control = moreau_control(
          device = "cpu", solver = "ipm", verbose = FALSE,
          ipm = moreau_ipm_control(equilibrate_enable = equilibrate, tol_feas = 1e-10,
                                   tol_gap_abs = 1e-10, tol_gap_rel = 1e-10)
        )
      )
      ## A cold retry must not hide a failed warm solve.
      expect_silent(sol <- moreau_solve(solver, warm_start = warm), info = info)
      expect_identical(sol$status, "Solved", info = info)
      expect_identical(sol$iterations == 0L, perturbation == "exact", info = info)
      expect_true(allclose(sol$x, c(0, 1), atol = 2e-9, rtol = 0), info = info)
      stationarity <- drop(P %*% sol$x) + q + drop(crossprod(A, sol$z))
      expect_true(allclose(stationarity, c(sol$z_x[1], 0), atol = 2e-9), info = info)
      expect_true(abs(sol$x[1] * sol$z_x[1]) < 2e-9, info = info)
    }
  }
}

## @moreau test_direct_cone_kkt.py::test_known_kkt_and_external_warm_start
for (cases in case_sets) {
  for (equilibrate in c(FALSE, TRUE)) {
    info <- paste(cases, equilibrate)
    problem <- planted_problem(cases)
    sol <- moreau_solve(planted_solver(problem, equilibrate))
    expect_identical(sol$status, "Solved", info = info)
    expect_identical(kkt_failures(problem, sol), character(0), info = info)

    ## A budget of 5 iterations: the warm start cannot be ignored silently.
    warm_solver <- planted_solver(problem, equilibrate, max_iter = 5)
    expect_silent(warm <- moreau_solve(warm_solver, warm_start = problem$optimum), info = info)
    expect_true(solved_or_almost(warm$status), info = info)
    expect_true(warm$iterations < sol$iterations, info = info)
    expect_identical(kkt_failures(problem, warm), character(0), info = info)
  }
}

## @moreau test_direct_cone_kkt.py::test_all_cones_match_slack_representation
for (equilibrate in c(FALSE, TRUE)) {
  problem <- planted_problem()
  direct_solver <- planted_solver(problem, equilibrate)
  sol <- moreau_solve(direct_solver)
  expect_identical(kkt_failures(problem, sol), character(0), info = equilibrate)

  ## Within each family of cones, the rows that were there alternate with the
  ## new rows, which replace a direct cone.
  n <- length(problem$q)
  blocks <- list(problem$A[1, , drop = FALSE])
  rhs <- list(problem$b[1])
  specs <- list()
  expected_z <- list(sol$z[1])
  offset <- 1L
  direct_offset <- 0L
  for (spec in problem$cones$dir_cones) {
    dim <- length(spec$indices)
    rows <- offset + seq_len(dim)
    blocks <- c(blocks, list(problem$A[rows, , drop = FALSE],
                             -diag(n)[spec$indices, , drop = FALSE]))
    rhs <- c(rhs, list(problem$b[rows], numeric(dim)))
    specs <- c(specs, list(spec, spec))
    expected_z <- c(expected_z, list(sol$z[rows], sol$z_x[direct_offset + seq_len(dim)]))
    offset <- offset + dim
    direct_offset <- direct_offset + dim
  }
  slack_solver <- moreau_solver(
    problem$P, problem$q, do.call(rbind, blocks), unlist(rhs),
    cones = slack_cones(specs, zero = 1), control = direct_solver$control
  )
  reference <- moreau_solve(slack_solver)
  expect_identical(reference$status, "Solved", info = equilibrate)
  expect_true(allclose(reference$x, sol$x, atol = 3e-4, rtol = 3e-4), info = equilibrate)
  expect_true(allclose(reference$z, unlist(expected_z), atol = 3e-4, rtol = 3e-4),
              info = equilibrate)
}

## @moreau test_direct_cone_kkt.py::test_all_cones_directional_derivatives
## Several dense and sparse blocks and cone sizes that are not sorted, on the
## slack side and on the direct side. The random numbers are those that
## upstream draws from numpy's default_rng(42), in its order: the gradient
## of the loss, then H, then the directions of A, q and b.
for (cases in c("all", "multiple_reordered_cones")) {
  for (output in c("x", "s", "z", "z_x")) {
    info <- paste(cases, output)
    problem <- planted_problem(cases)
    ipm <- list(diff_method = "exact", tol_gap_abs = 1e-11, tol_gap_rel = 1e-11,
                tol_feas = 1e-11)
    solver <- planted_solver(problem, enable_grad = TRUE, ipm_options = ipm)
    sol <- moreau_solve(solver)
    expect_identical(kkt_failures(problem, sol), character(0), info = info)

    n <- length(problem$q)
    m <- length(problem$b)
    position <- 0L
    draw <- function(count) {
      values <- kkt_data$normal_stream[position + seq_len(count)]
      position <<- position + count
      values
    }
    upstream <- draw(length(sol[[output]]))
    args <- list(solver = solver, dx = numeric(n))
    args[[paste0("d", output)]] <- upstream
    grad <- do.call(moreau_backward, args)

    ## One direction per piece of data shows which derivative is wrong. The
    ## direction of P is symmetric, as P holds both triangles.
    H <- matrix(draw(n * n), n, n, byrow = TRUE)
    directions <- list(
      P = 0.03 * (H + t(H)),
      A = 0.03 * matrix(draw(m * n), m, n, byrow = TRUE),
      q = draw(n),
      b = draw(m)
    )
    pattern <- moreau_pattern(solver)
    ## A central difference of fourth order: a large step keeps the noise of
    ## solves on the boundary small, without the error of a two-point
    ## difference.
    eps <- 2e-2
    for (name in names(directions)) {
      direction <- directions[[name]]
      value <- problem[[name]]
      losses <- numeric(0)
      for (step in c(-2, -1, 1, 2)) {
        problem[[name]] <- value + step * eps * direction
        perturbed <- moreau_solve(planted_solver(problem, ipm_options = ipm))
        expect_true(solved_or_almost(perturbed$status), info = paste(info, name, step))
        losses <- c(losses, sum(upstream * perturbed[[output]]))
      }
      problem[[name]] <- value
      analytic <- if (name %in% c("P", "A")) {
        sum(grad[[paste0("d", name, "_values")]] * direction[pattern[[name]]])
      } else {
        sum(grad[[paste0("d", name)]] * direction)
      }
      expect_true(
        allclose(analytic,
                 (losses[1] - 8 * losses[2] + 8 * losses[3] - losses[4]) / (12 * eps),
                 atol = 2e-3, rtol = 3e-3),
        info = paste(info, "wrt", name)
      )
    }
  }
}

## @moreau test_direct_cone_kkt.py::test_all_cones_batched_setup_and_warm_reuse
problem <- planted_problem()
solver <- moreau_compiled_solver(
  problem$P, problem$A, problem$cones, batch_size = 2L,
  control = moreau_control(
    device = "cpu", solver = "ipm", verbose = FALSE,
    ipm = moreau_ipm_control(chordal_decomposition_enable = FALSE)
  )
)
pattern <- moreau_pattern(solver)
previous <- NULL
for (factors in list(c(0.7, 1.4), c(1.8, 0.4))) {
  problems <- lapply(factors, function(factor) {
    p <- planted_problem()
    p$P <- p$P * factor
    p$A <- p$A / factor
    indices <- dir_indices(p)
    p$q <- -drop(p$P %*% p$optimum$x) - drop(crossprod(p$A, p$optimum$z))
    p$q[indices] <- p$q[indices] + p$optimum$z_x
    p$b <- drop(p$A %*% p$optimum$x) + p$optimum$s
    p
  })
  moreau_setup(
    solver,
    sapply(problems, function(p) p$P[pattern$P]),
    sapply(problems, function(p) p$A[pattern$A])
  )
  expect_silent(
    sol <- moreau_solve(
      solver,
      sapply(problems, function(p) p$q),
      sapply(problems, function(p) p$b),
      warm_start = previous
    )
  )
  for (i in seq_along(problems)) {
    expect_true(solved_or_almost(sol$status[i]), info = i)
    one <- list(x = sol$x[, i], s = sol$s[, i], z = sol$z[, i], z_x = sol$z_x[, i])
    expect_identical(kkt_failures(problems[[i]], one), character(0), info = i)
  }
  previous <- sol
}

## @moreau test_direct_cone_kkt.py::test_sparse_inactive_and_active_blocks
## Direct cones whose blocks are all sparse. The first cone is inactive (its
## duals are zero), the second is active.
for (cone_kind in c("soc", "gen_power")) {
  for (diff_method in c("auto", "exact")) {
    for (equilibrate in c(FALSE, TRUE)) {
      info <- paste(cone_kind, diff_method, equilibrate)
      if (cone_kind == "gen_power") {
        n <- 8L
        q <- kkt_data$gen_power_q
        specs <- list(
          moreau_dir_cone("gen_power", c(1, 2, 3, 7), alpha = c(0.2, 0.3, 0.5), dim2 = 1),
          moreau_dir_cone("gen_power", c(4, 5, 6, 8), alpha = c(0.3, 0.3, 0.4), dim2 = 1)
        )
      } else {
        n <- 12L
        q <- numeric(n)
        q[seq(1, n, by = 2)] <- c(-2.0, 0.1, -0.1, 0.2, -0.2, 0.3)
        q[seq(2, n, by = 2)] <- c(0.2, 0.4, -0.8, 0.6, 0.3, -0.5)
        specs <- lapply(1:2, function(start) moreau_dir_cone("soc", seq(start, n, by = 2)))
      }
      P <- diag(n)
      A <- matrix(0, 0, n)
      b <- numeric(0)
      cones <- moreau_cones(dir_cones = specs)
      control <- moreau_control(
        device = "cpu", solver = "ipm", enable_grad = TRUE, verbose = FALSE,
        ipm = moreau_ipm_control(
          diff_method = diff_method, equilibrate_enable = equilibrate,
          tol_gap_abs = 1e-10, tol_gap_rel = 1e-10, tol_feas = 1e-10
        )
      )
      solver <- moreau_solver(P, q, A, b, cones, control)
      sol <- moreau_solve(solver)
      half <- n %/% 2L
      expect_true(allclose(sol$z_x[seq_len(half)], 0, atol = 1e-6), info = info)
      expect_true(sqrt(sum(sol$z_x[half + seq_len(half)]^2)) > 0.1, info = info)
      ## Every entry of the Jacobian, through the primal output and through
      ## the direct duals: row i is the derivative of output i by q.
      unit <- diag(n)
      analytic <- list(
        x = t(sapply(seq_len(n), function(i) moreau_backward(solver, dx = unit[i, ])$dq)),
        z_x = t(sapply(seq_len(n), function(i) {
          moreau_backward(solver, dx = numeric(n), dz_x = unit[i, ])$dq
        }))
      )
      for (j in seq_len(n)) {
        eps <- 1e-3
        plus <- moreau_solve(moreau_solver(P, q + eps * unit[j, ], A, b, cones, control))
        minus <- moreau_solve(moreau_solver(P, q - eps * unit[j, ], A, b, cones, control))
        for (out in names(analytic)) {
          fd <- (plus[[out]] - minus[[out]]) / (2 * eps)
          expect_true(allclose(analytic[[out]][, j], fd, atol = 5e-4, rtol = 5e-3),
                      info = paste(info, out, "wrt q", j))
        }
      }
    }
  }
}
