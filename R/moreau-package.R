#' moreau: Batched and Differentiable Conic Optimization Solver
#'
#' An interface to the 'Moreau' solver, which solves convex conic problems of
#' the form
#'
#' \deqn{\min_x \; \tfrac{1}{2} x^\top P x + q^\top x \quad
#'   \text{subject to} \quad A x + s = b, \; s \in \mathcal{K},}
#'
#' where \eqn{\mathcal{K}} is a product of cones described with
#' [moreau_cones()].
#'
#' @keywords internal
#' @useDynLib moreau, .registration = TRUE
## cli::cli_abort() and cli::cli_warn() signal their conditions with rlang,
## which cli only suggests. This import makes rlang a dependency of the package;
## without rlang every error and warning of the package fails with "there is no
## package called 'rlang'".
#' @importFrom rlang abort
"_PACKAGE"
