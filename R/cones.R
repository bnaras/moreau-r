## Cone type codes shared with src/rust/src/lib.rs.
CONE_ZERO <- 0L
CONE_NONNEG <- 1L
CONE_SOC <- 2L
CONE_PSD <- 3L
CONE_EXP <- 4L
CONE_POWER <- 5L
CONE_GEN_POWER <- 6L

#' Describe the cones of a problem
#'
#' The slack variable `s` in the constraint `A x + s = b` lies in a product of
#' cones. The rows of `A` and `b` must be ordered as the cones are listed
#' here: zero, nonnegative, second-order, positive semidefinite, exponential,
#' power, generalized power.
#'
#' @param zero number of rows in the zero cone (equality constraints).
#' @param nonneg number of rows in the nonnegative cone (inequality
#'   constraints).
#' @param soc integer vector with the dimension of each second-order cone;
#'   each must be at least 2.
#' @param psd integer vector with the matrix size `k` of each positive
#'   semidefinite cone. Such a cone takes `k * (k + 1) / 2` rows: the upper
#'   triangle of the matrix, column by column, with off-diagonal entries
#'   scaled by `sqrt(2)`.
#' @param exp number of exponential cones; each takes 3 rows.
#' @param power numeric vector with the exponent of each three-dimensional
#'   power cone; each must lie strictly between 0 and 1. Each cone takes 3
#'   rows.
#' @param gen_power list with one element per generalized power cone. Each
#'   element is a list with `alpha`, a vector of positive exponents that sum
#'   to 1, and `dim2`, the dimension of the norm-bounded part. Such a cone
#'   takes `length(alpha) + dim2` rows.
#' @param dir_cones direct cones, which constrain entries of `x` itself and
#'   take no rows of `A`: one object from [moreau_dir_cone()] or a list of
#'   them. No entry of `x` may belong to more than one direct cone.
#' @return an object of class `moreau_cones`.
#' @details
#' Within the rows of a cone, the order is:
#' \describe{
#'   \item{second-order}{`(t, v)` with \eqn{\|v\|_2 \le t}.}
#'   \item{positive semidefinite}{the upper triangle of the matrix, column by
#'     column, with off-diagonal entries scaled by `sqrt(2)`.}
#'   \item{exponential}{`(u, v, w)` with \eqn{v > 0} and
#'     \eqn{w \ge v \exp(u / v)}.}
#'   \item{power}{`(s1, s2, s3)` with
#'     \eqn{s_1^{\alpha} s_2^{1 - \alpha} \ge |s_3|} and
#'     \eqn{s_1, s_2 \ge 0}.}
#'   \item{generalized power}{`(p, w)` with
#'     \eqn{\prod_i p_i^{\alpha_i} \ge \|w\|_2} and \eqn{p \ge 0}.}
#' }
#' @examples
#' ## One equality row and two inequality rows
#' moreau_cones(zero = 1, nonneg = 2)
#'
#' ## A second-order cone of dimension 3 and one 2 by 2 semidefinite cone
#' moreau_cones(soc = 3, psd = 2)
#'
#' ## x[1] and x[2] nonnegative, without rows of A
#' moreau_cones(nonneg = 2, dir_cones = moreau_dir_cone("nonneg", 1:2))
#' @export
moreau_cones <- function(zero = 0L, nonneg = 0L, soc = integer(),
                         psd = integer(), exp = 0L, power = numeric(),
                         gen_power = list(), dir_cones = list()) {
  zero <- check_count(zero, "zero")
  nonneg <- check_count(nonneg, "nonneg")
  exp <- check_count(exp, "exp")

  soc <- check_whole_vector(soc, "soc")
  if (any(soc < 2L)) {
    cli::cli_abort("Each entry of {.arg soc} must be at least 2.")
  }

  psd <- check_whole_vector(psd, "psd")
  if (any(psd < 1L)) {
    cli::cli_abort("Each entry of {.arg psd} must be at least 1.")
  }

  if (!is.numeric(power) || anyNA(power)) {
    cli::cli_abort("{.arg power} must be a numeric vector without missing values.")
  }
  power <- as.numeric(power)
  if (any(power <= 0 | power >= 1)) {
    cli::cli_abort("Each entry of {.arg power} must lie strictly between 0 and 1.")
  }

  if (!is.list(gen_power)) {
    cli::cli_abort("{.arg gen_power} must be a list.")
  }
  gen_power <- lapply(seq_along(gen_power), function(i) {
    check_gen_power(gen_power[[i]], i)
  })

  if (inherits(dir_cones, "moreau_dir_cone")) {
    dir_cones <- list(dir_cones)
  }
  if (!is.list(dir_cones) ||
      !all(vapply(dir_cones, inherits, logical(1), what = "moreau_dir_cone"))) {
    cli::cli_abort(
      "{.arg dir_cones} must be an object from {.fn moreau_dir_cone} or a list of them."
    )
  }
  dir_cones <- unname(dir_cones)
  owner <- rep.int(seq_along(dir_cones), lengths(lapply(dir_cones, `[[`, "indices")))
  all_indices <- unlist(lapply(dir_cones, `[[`, "indices"))
  dup <- anyDuplicated(all_indices)
  if (dup > 0L) {
    first <- owner[match(all_indices[dup], all_indices)]
    cli::cli_abort(
      "Entry {all_indices[dup]} of {.arg x} belongs to direct cones {first} and {owner[dup]}."
    )
  }

  structure(
    list(zero = zero, nonneg = nonneg, soc = soc, psd = psd, exp = exp,
         power = power, gen_power = gen_power, dir_cones = dir_cones),
    class = "moreau_cones"
  )
}

#' Describe a direct cone
#'
#' A direct cone constrains entries of the variable `x` itself:
#' `x[indices]` must lie in the cone. It needs no slack variable and no rows
#' of `A`, which can make a problem much faster to solve than the same
#' constraint written with rows of `A`.
#'
#' @param kind the cone: `"nonneg"`, `"soc"`, `"psd"`, `"exp"`, `"power"` or
#'   `"gen_power"`.
#' @param indices the entries of `x` in the cone: distinct whole numbers
#'   starting at 1, in the order the cone lists its entries (see the details
#'   of [moreau_cones()]). The number of indices fixes the size of the cone:
#'   at least 2 for `"soc"`, `k * (k + 1) / 2` for a `k` by `k` `"psd"` cone,
#'   3 for `"exp"` and `"power"`, and `length(alpha) + dim2` for
#'   `"gen_power"`.
#' @param alpha for `"power"`, the exponent, strictly between 0 and 1; for
#'   `"gen_power"`, a vector of positive exponents that sum to 1. Not used by
#'   the other cones.
#' @param dim2 for `"gen_power"`, the dimension of the norm-bounded part. Not
#'   used by the other cones.
#' @return an object of class `moreau_dir_cone`, for the `dir_cones` argument
#'   of [moreau_cones()].
#' @examples
#' ## x[1], x[2] >= 0
#' moreau_dir_cone("nonneg", 1:2)
#'
#' ## || (x[4], x[5]) || <= x[3]
#' moreau_dir_cone("soc", 3:5)
#'
#' ## x[1]^0.3 * x[2]^0.7 >= |x[3]|
#' moreau_dir_cone("power", 1:3, alpha = 0.3)
#' @export
moreau_dir_cone <- function(kind = c("nonneg", "soc", "psd", "exp", "power", "gen_power"),
                            indices, alpha = NULL, dim2 = NULL) {
  kind <- check_choice(kind, c("nonneg", "soc", "psd", "exp", "power", "gen_power"), "kind")

  if (!is.numeric(indices) || length(indices) == 0L || anyNA(indices) ||
      any(indices != trunc(indices)) || any(indices < 1)) {
    cli::cli_abort(
      "{.arg indices} must be a nonempty vector of whole numbers, each at least 1."
    )
  }
  indices <- as.integer(indices)
  if (anyDuplicated(indices) > 0L) {
    cli::cli_abort("{.arg indices} must not contain duplicates.")
  }
  len <- length(indices)

  if (!kind %in% c("power", "gen_power") && !is.null(alpha)) {
    cli::cli_abort("{.arg alpha} is not used by a {.val {kind}} cone.")
  }
  if (kind != "gen_power" && !is.null(dim2)) {
    cli::cli_abort("{.arg dim2} is not used by a {.val {kind}} cone.")
  }

  psd_k <- NULL
  if (kind == "soc") {
    if (len < 2L) {
      cli::cli_abort("A second-order cone takes at least 2 indices, not {len}.")
    }
  } else if (kind == "psd") {
    psd_k <- as.integer(round((sqrt(8 * len + 1) - 1) / 2))
    if ((psd_k * (psd_k + 1L)) %/% 2L != len) {
      cli::cli_abort(c(
        "A positive semidefinite cone cannot take {len} indices.",
        i = "A {.var k} by {.var k} matrix takes {.code k * (k + 1) / 2} indices."
      ))
    }
  } else if (kind == "exp") {
    if (len != 3L) {
      cli::cli_abort("An exponential cone takes exactly 3 indices, not {len}.")
    }
  } else if (kind == "power") {
    if (len != 3L) {
      cli::cli_abort("A power cone takes exactly 3 indices, not {len}.")
    }
    if (!is.numeric(alpha) || length(alpha) != 1L || is.na(alpha) ||
        alpha <= 0 || alpha >= 1) {
      cli::cli_abort(
        "{.arg alpha} must be a single number strictly between 0 and 1 for a power cone."
      )
    }
    alpha <- as.numeric(alpha)
  } else if (kind == "gen_power") {
    if (!is.numeric(alpha) || length(alpha) == 0L || anyNA(alpha) ||
        any(!is.finite(alpha)) || any(alpha <= 0)) {
      cli::cli_abort(
        "{.arg alpha} must be a nonempty vector of positive numbers for a generalized power cone."
      )
    }
    if (abs(sum(alpha) - 1) > 1e-8 * length(alpha)) {
      cli::cli_abort("{.arg alpha} must sum to 1, not {sum(alpha)}.")
    }
    if (!is.numeric(dim2) || length(dim2) != 1L || is.na(dim2) || dim2 < 1 ||
        dim2 != trunc(dim2)) {
      cli::cli_abort(
        "{.arg dim2} must be a single whole number, at least 1, for a generalized power cone."
      )
    }
    alpha <- as.numeric(alpha)
    dim2 <- as.integer(dim2)
    if (len != length(alpha) + dim2) {
      cli::cli_abort(
        "A generalized power cone with {length(alpha)} exponent{?s} and {.arg dim2} = {dim2} takes {length(alpha) + dim2} indices, not {len}."
      )
    }
  }

  structure(
    list(kind = kind, indices = indices, alpha = alpha, dim2 = dim2, psd_k = psd_k),
    class = "moreau_dir_cone"
  )
}

## Number of entries of x that lie in direct cones.
cones_num_direct <- function(cones) {
  sum(lengths(lapply(cones$dir_cones, `[[`, "indices")))
}

check_count <- function(x, arg) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x < 0 || x != trunc(x)) {
    cli::cli_abort("{.arg {arg}} must be a single nonnegative whole number.")
  }
  as.integer(x)
}

check_whole_vector <- function(x, arg) {
  if (!is.numeric(x) || anyNA(x) || any(x != trunc(x))) {
    cli::cli_abort("{.arg {arg}} must be a vector of whole numbers without missing values.")
  }
  as.integer(x)
}

check_gen_power <- function(p, i) {
  if (!is.list(p) || !all(c("alpha", "dim2") %in% names(p))) {
    cli::cli_abort(
      "Element {i} of {.arg gen_power} must be a list with {.field alpha} and {.field dim2}."
    )
  }
  alpha <- p$alpha
  if (!is.numeric(alpha) || length(alpha) == 0L || anyNA(alpha) || any(alpha <= 0)) {
    cli::cli_abort(
      "Element {i} of {.arg gen_power}: {.field alpha} must be a nonempty vector of positive numbers."
    )
  }
  if (abs(sum(alpha) - 1) > 1e-8 * length(alpha)) {
    cli::cli_abort(
      "Element {i} of {.arg gen_power}: {.field alpha} must sum to 1, not {sum(alpha)}."
    )
  }
  dim2 <- p$dim2
  if (!is.numeric(dim2) || length(dim2) != 1L || is.na(dim2) || dim2 < 1 || dim2 != trunc(dim2)) {
    cli::cli_abort(
      "Element {i} of {.arg gen_power}: {.field dim2} must be a single whole number, at least 1."
    )
  }
  list(alpha = as.numeric(alpha), dim2 = as.integer(dim2))
}

## Total number of constraint rows the cones take.
cones_num_rows <- function(cones) {
  gp <- vapply(cones$gen_power, function(p) length(p$alpha) + p$dim2, integer(1))
  cones$zero + cones$nonneg + sum(cones$soc) + sum((cones$psd * (cones$psd + 1L)) %/% 2L) +
    3L * cones$exp + 3L * length(cones$power) + sum(gp)
}

## Flat encoding of the cones, in solver row order, for the Rust side.
cones_encode <- function(cones) {
  n_gp <- length(cones$gen_power)
  gp_nalpha <- vapply(cones$gen_power, function(p) length(p$alpha), integer(1))
  gp_dim2 <- vapply(cones$gen_power, function(p) p$dim2, integer(1))
  gp_alpha <- unlist(lapply(cones$gen_power, function(p) p$alpha))

  has_zero <- cones$zero > 0L
  has_nonneg <- cones$nonneg > 0L
  n_power <- length(cones$power)

  list(
    types = c(
      if (has_zero) CONE_ZERO,
      if (has_nonneg) CONE_NONNEG,
      rep.int(CONE_SOC, length(cones$soc)),
      rep.int(CONE_PSD, length(cones$psd)),
      rep.int(CONE_EXP, cones$exp),
      rep.int(CONE_POWER, n_power),
      rep.int(CONE_GEN_POWER, n_gp)
    ),
    dims = c(
      if (has_zero) cones$zero,
      if (has_nonneg) cones$nonneg,
      cones$soc,
      cones$psd,
      rep.int(3L, cones$exp),
      rep.int(3L, n_power),
      gp_dim2
    ),
    nalpha = c(
      if (has_zero) 0L,
      if (has_nonneg) 0L,
      integer(length(cones$soc) + length(cones$psd) + cones$exp),
      rep.int(1L, n_power),
      gp_nalpha
    ),
    alphas = as.numeric(c(cones$power, gp_alpha))
  )
}

## Flat encoding of the direct cones for the Rust side. Indices become
## 0-based here.
cones_encode_direct <- function(cones) {
  dc <- cones$dir_cones
  codes <- c(nonneg = CONE_NONNEG, soc = CONE_SOC, psd = CONE_PSD, exp = CONE_EXP,
             power = CONE_POWER, gen_power = CONE_GEN_POWER)
  kinds <- vapply(dc, `[[`, character(1), "kind")
  list(
    types = unname(codes[kinds]),
    nidx = vapply(dc, function(d) length(d$indices), integer(1)),
    dims = vapply(dc, function(d) {
      switch(d$kind, psd = d$psd_k, gen_power = d$dim2, 0L)
    }, integer(1)),
    nalpha = vapply(dc, function(d) length(d$alpha), integer(1)),
    indices = as.integer(unlist(lapply(dc, `[[`, "indices"))) - 1L,
    alphas = as.numeric(unlist(lapply(dc, `[[`, "alpha")))
  )
}

#' @export
print.moreau_dir_cone <- function(x, ...) {
  cat("<moreau_dir_cone> ", x$kind, " on x[", paste(x$indices, collapse = ", "), "]",
      if (x$kind == "psd") sprintf(", %d by %d", x$psd_k, x$psd_k),
      if (!is.null(x$alpha)) paste0(", alpha = ", paste(format(x$alpha), collapse = ", ")),
      "\n", sep = "")
  invisible(x)
}

#' @export
print.moreau_cones <- function(x, ...) {
  parts <- c(
    if (x$zero > 0L) sprintf("zero: %d", x$zero),
    if (x$nonneg > 0L) sprintf("nonneg: %d", x$nonneg),
    if (length(x$soc)) sprintf("soc: %s", paste(x$soc, collapse = ", ")),
    if (length(x$psd)) sprintf("psd: %s", paste(x$psd, collapse = ", ")),
    if (x$exp > 0L) sprintf("exp: %d", x$exp),
    if (length(x$power)) sprintf("power: %s", paste(format(x$power), collapse = ", ")),
    if (length(x$gen_power)) sprintf("gen_power: %d", length(x$gen_power))
  )
  cat("<moreau_cones> ", cones_num_rows(x), " rows\n", sep = "")
  if (length(parts)) cat(paste0("  ", parts, "\n"), sep = "")
  for (d in x$dir_cones) {
    cat("  direct ", d$kind, " on x[", paste(d$indices, collapse = ", "), "]\n", sep = "")
  }
  invisible(x)
}
