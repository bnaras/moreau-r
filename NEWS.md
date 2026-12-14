# moreau 0.5.0

First release, an interface to version 0.5.0 of the 'Moreau' solver.

- Interior point method for linear, quadratic, second-order cone,
  semidefinite, exponential cone and power cone programs, and an active-set
  method for quadratic programs.
- Batches of problems that share a sparsity structure, solved in parallel.
- Warm starts.
- Derivatives of the solution with respect to the problem data.
- A vignette, "Getting started with moreau".
- The package now installs with clang 23 and Flang 23.
