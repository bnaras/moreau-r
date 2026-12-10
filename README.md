# moreau <img src="man/figures/logo.png" align="right" height="139" alt="" />

An R interface to [Moreau](https://github.com/moreau-project/moreau), a solver
for convex conic optimization problems of the form

    minimize    (1/2) x' P x + q' x
    subject to  A x + s = b,  s in K

where `K` is a product of cones: zero, nonnegative, second-order,
positive semidefinite, exponential and power cones.

The package offers:

- an interior point method for all of these cones, and an active-set method
  for quadratic programs;
- batches: many problems with the same sparsity structure, solved in parallel;
- warm starts;
- derivatives of the solution with respect to the problem data.

## Installation

Binary packages for Windows, macOS and Linux are on r-universe:

```r
install.packages("moreau",
                 repos = c("https://bnaras.r-universe.dev", "https://cloud.r-project.org"))
```

Built from source, the package needs a Rust toolchain: Cargo and rustc
(>= 1.84.0), see <https://rust-lang.org/tools/install/>. The Rust crates it
is built from are part of the source package, so the installation does not
use the network.

## Example

```r
library(moreau)

## minimize (x1^2 + x2^2) / 2 + 2 x1 + x2
## subject to x1 + x2 = 1, x1 <= 0.7, x2 <= 0.7
P <- diag(2)
q <- c(2, 1)
A <- rbind(c(1, 1), c(1, 0), c(0, 1))
b <- c(1, 0.7, 0.7)
sol <- moreau(P, q, A, b, moreau_cones(zero = 1, nonneg = 2))
sol$status
sol$x
```

A batch of four problems that share `P` and `A`:

```r
solver <- moreau_compiled_solver(P, A, moreau_cones(zero = 1, nonneg = 2),
                                 batch_size = 4)
q <- rbind(c(2, 1, 0, -1), c(1, 1, 1, 1))  # one problem per column
b <- matrix(c(1, 0.7, 0.7), nrow = 3, ncol = 4)
moreau_solve(solver, q, b)$x
```

`vignette("moreau")` is an introduction to the package.

## Threads

A batch is solved on several threads. The default number is half of the
logical cores, capped by the environment variable `OMP_THREAD_LIMIT` when
that is set. Choose another number with `moreau_control(threads = )` or
`options(moreau.threads = )`.

## License

Apache License 2.0. The authors of the code that the package is built from
are listed in `inst/AUTHORS`, and their licenses in `LICENSE.note`.
