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
#' @return an object of class `moreau_cones`.
#' @examples
#' ## One equality row and two inequality rows
#' moreau_cones(zero = 1, nonneg = 2)
#' @export
moreau_cones <- function(zero = 0L, nonneg = 0L, soc = integer(),
                         psd = integer(), exp = 0L, power = numeric(),
                         gen_power = list()) {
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

  structure(
    list(zero = zero, nonneg = nonneg, soc = soc, psd = psd, exp = exp,
         power = power, gen_power = gen_power),
    class = "moreau_cones"
  )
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
  cones$zero + cones$nonneg + sum(cones$soc) + sum(cones$psd * (cones$psd + 1L) %/% 2L) +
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
  invisible(x)
}
