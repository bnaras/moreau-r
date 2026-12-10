## Conversion of user matrices to the compressed sparse row (CSR) form the
## solver takes: row offsets `p` (length nrow + 1) and column indices `j`,
## both 0-based, and values `x`, with the column indices of each row in
## increasing order and no duplicates.

is_Matrix <- function(x) {
  inherits(x, "Matrix")
}

check_matrix_arg <- function(x, arg) {
  if (is_Matrix(x)) {
    ## An object read from a file can arrive before its package is loaded.
    if (!requireNamespace("Matrix", quietly = TRUE)) {
      cli::cli_abort("{.arg {arg}} is a {.pkg Matrix} object, but package {.pkg Matrix} is not installed.")
    }
    ## Slots set by hand can break the structure, and a broken structure can
    ## end the R session inside package Matrix.
    problem <- tryCatch(
      {
        methods::validObject(x)
        NULL
      },
      error = function(e) conditionMessage(e)
    )
    if (!is.null(problem)) {
      cli::cli_abort(c(
        "{.arg {arg}} is not a valid {.pkg Matrix} object.",
        x = "{problem}"
      ))
    }
    return(invisible(x))
  }
  if (!is.matrix(x) || !is.numeric(x)) {
    cli::cli_abort("{.arg {arg}} must be a numeric matrix or a {.pkg Matrix} object.")
  }
  invisible(x)
}

as_csr <- function(x, arg) {
  check_matrix_arg(x, arg)
  if (is_Matrix(x)) {
    ## The compressed sparse column form of t(x) is the CSR form of x, and
    ## Matrix keeps it sorted and free of duplicates.
    tx <- Matrix::t(x)
    tx <- methods::as(methods::as(methods::as(tx, "dMatrix"), "generalMatrix"), "CsparseMatrix")
    out <- list(p = tx@p, j = tx@i, x = tx@x, dim = rev(tx@Dim))
  } else {
    if (!all(is.finite(x))) {
      cli::cli_abort("{.arg {arg}} must not contain missing or infinite values.")
    }
    tx <- t(x)
    idx <- which(tx != 0, arr.ind = TRUE)
    counts <- tabulate(idx[, 2L], nbins = nrow(x))
    out <- list(
      p = c(0L, as.integer(cumsum(counts))),
      j = as.integer(idx[, 1L] - 1L),
      x = as.numeric(tx[idx]),
      dim = dim(x)
    )
  }
  if (anyNA(out$x) || any(!is.finite(out$x))) {
    cli::cli_abort("{.arg {arg}} must not contain missing or infinite values.")
  }
  out
}

## The (row, column) position of every value of a CSR structure, 1-based, in
## the order of the values.
csr_index <- function(csr) {
  cbind(
    row = rep.int(seq_len(csr$dim[1L]), diff(csr$p)),
    col = csr$j + 1L
  )
}

## For every entry (i, j) of a square CSR structure, the position of the
## entry (j, i) among the values; NA where the structure has no such entry.
csr_transpose_position <- function(csr) {
  idx <- csr_index(csr)
  n <- as.numeric(csr$dim[1L])
  key <- (idx[, "row"] - 1) * n + idx[, "col"]
  key_t <- (idx[, "col"] - 1) * n + idx[, "row"]
  match(key_t, key)
}

## An n x n matrix with no entries, for problems with no quadratic term.
empty_csr <- function(n) {
  list(p = integer(n + 1L), j = integer(), x = numeric(), dim = c(n, n))
}

## Largest absolute difference between a matrix and its transpose.
max_asymmetry <- function(x) {
  if (prod(dim(x)) == 0) {
    0
  } else if (is_Matrix(x)) {
    max(abs(x - Matrix::t(x)))
  } else {
    max(abs(x - t(x)))
  }
}
