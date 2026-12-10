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
"_PACKAGE"
