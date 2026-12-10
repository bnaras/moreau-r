## Port of Moreau's
## packages/moreau/tests/python/test_direct_cone_infeasibility.py (tag v0.5.0,
## Apache License 2.0): the same problems, assertions and tolerances.
## Infeasible and unbounded problems with direct cones are detected, and the
## certificate that the solver returns lies in the right cone.
##
## test_direct_cone_certificates takes the direct cones and the known optimum
## of upstream's planted problems, which are built with numpy random numbers.
## dev/ref_upstream_direct_cone_infeasibility.py builds them in the same way
## and writes what the test uses to upstream_direct_cone_infeasibility_data.R.
## The membership check of upstream's cone_test_utils.py (assert_member) is
## ported here.
##
## Every test of the file is ported, for the CPU.

source("upstream_helpers.R", local = TRUE)
source("upstream_direct_cone_infeasibility_data.R", local = TRUE)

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

settings <- function(...) moreau_control(device = "cpu", verbose = FALSE, ...)

primal_infeasible <- c("PrimalInfeasible", "AlmostPrimalInfeasible")
dual_infeasible <- c("DualInfeasible", "AlmostDualInfeasible")

## ---------- Nonnegative direct cone ----------

## @moreau test_direct_cone_infeasibility.py::test_nonneg_direct_x_primal_infeasible
## minimize 0  s.t.  x = -1 (zero cone), x >= 0 (direct)
sol <- moreau(
  P = matrix(0, 1, 1), q = 0, A = matrix(1), b = -1,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", 1)),
  control = settings()
)
expect_true(sol$status %in% primal_infeasible)

## @moreau test_direct_cone_infeasibility.py::test_nonneg_direct_x_dual_infeasible
## minimize -x  s.t.  x >= 0 (direct): unbounded
sol <- moreau(
  P = matrix(0, 1, 1), q = -1, A = matrix(0, 0, 1), b = numeric(0),
  cones = moreau_cones(dir_cones = moreau_dir_cone("nonneg", 1)),
  control = settings()
)
expect_true(sol$status %in% dual_infeasible)

## ---------- Second-order direct cone ----------

## @moreau test_direct_cone_infeasibility.py::test_soc_direct_x_primal_infeasible
## The cone asks for x[1] >= ||(x[2], x[3])||, so x[1] = -1 is infeasible.
n <- 3L
sol <- moreau(
  P = matrix(0, n, n), q = numeric(n), A = rbind(c(1, 0, 0)), b = -1,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("soc", 1:3)),
  control = settings()
)
expect_true(sol$status %in% primal_infeasible)

## @moreau test_direct_cone_infeasibility.py::test_soc_direct_x_dual_infeasible
## minimize -x[1]  s.t.  x in the second-order cone of 3: unbounded
n <- 3L
sol <- moreau(
  P = matrix(0, n, n), q = c(-1, 0, 0), A = matrix(0, 0, n), b = numeric(0),
  cones = moreau_cones(dir_cones = moreau_dir_cone("soc", 1:3)),
  control = settings()
)
expect_true(sol$status %in% dual_infeasible)

## ---------- Semidefinite direct cone ----------

## @moreau test_direct_cone_infeasibility.py::test_psd_direct_x_primal_infeasible
## A 2 by 2 positive semidefinite matrix has a nonnegative diagonal, so its
## first entry cannot be -1.
n <- 3L
sol <- moreau(
  P = matrix(0, n, n), q = numeric(n), A = rbind(c(1, 0, 0)), b = -1,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("psd", 1:3)),
  control = settings()
)
expect_true(sol$status %in% primal_infeasible)

## ---------- Slack rows and a direct cone ----------

## @moreau test_direct_cone_infeasibility.py::test_mixed_direct_x_primal_infeasible
## x >= 0 (direct) and x[1] + x[2] = -2: infeasible
sol <- moreau(
  P = matrix(0, 2, 2), q = c(1, 1), A = rbind(c(1, 1)), b = -2,
  cones = moreau_cones(zero = 1, dir_cones = moreau_dir_cone("nonneg", 1:2)),
  control = settings()
)
expect_true(sol$status %in% primal_infeasible)

## @moreau test_direct_cone_infeasibility.py::test_direct_cone_certificates
## For every kind of direct cone, alone and all together: a primal
## infeasible and a dual infeasible problem made from the known optimum of
## the planted problem, and the certificate of each.
for (cases in names(upstream_direct_cone_infeasibility_data)) {
  for (is_primal_infeasible in c(TRUE, FALSE)) {
    info <- paste(cases, if (is_primal_infeasible) "primal" else "dual", "infeasible")
    d <- upstream_direct_cone_infeasibility_data[[cases]]
    n <- d$n
    dir_cones <- lapply(d$dir_cones, function(s) {
      moreau_dir_cone(s$kind, s$indices, alpha = s$alpha, dim2 = s$dim2)
    })
    indices <- unlist(lapply(dir_cones, function(s) s$indices))
    if (is_primal_infeasible) {
      ## x = -z_x* is separated from the primal cone by z_x*.
      target <- numeric(n)
      target[indices] <- -d$optimum_z_x
      A <- diag(d$geomspace)
      b <- d$geomspace * target
      q <- numeric(n)
    } else {
      A <- matrix(0, 0, n)
      b <- numeric(0)
      q <- -d$optimum_x
    }
    cones <- moreau_cones(zero = length(b), dir_cones = dir_cones)
    certificate <- moreau(matrix(0, n, n), q, A, b, cones = cones,
                          control = settings(solver = "ipm"))
    if (is_primal_infeasible) {
      expect_true(certificate$status %in% primal_infeasible, info = info)
      scale <- -sum(b * certificate$z)
      expect_true(scale > 0, info = info)
      residual <- drop(crossprod(A, certificate$z))
      residual[indices] <- residual[indices] - certificate$z_x
      expect_true(allclose(residual / scale, 0, atol = 2e-6), info = info)
      vector <- certificate$z_x / scale
    } else {
      expect_true(certificate$status %in% dual_infeasible, info = info)
      scale <- -sum(q * certificate$x)
      expect_true(scale > 0, info = info)
      expect_true(allclose(drop(A %*% certificate$x) + certificate$s, 0, atol = 2e-6),
                  info = info)
      vector <- certificate$x[indices] / scale
    }
    offset <- 0L
    for (i in seq_along(dir_cones)) {
      spec <- dir_cones[[i]]
      idx <- offset + seq_along(spec$indices)
      expect_true(is_member(spec, vector[idx], dual = is_primal_infeasible, tol = 2e-6),
                  info = paste(info, "cone", i, spec$kind))
      offset <- offset + length(spec$indices)
    }
  }
}
