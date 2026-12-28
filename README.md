# Spectral determination of the number of conductivity inclusions

Code for the numerical results in

> A. Abhishek and D. Choi, *Spectral determination of the number of conductivity inclusions*, 2026.

The number of inclusions is found from the counting eigenvalues of a generalized eigenvalue problem, which is built from the contracted generalized polarization tensors of the second type.

## Requirements

Python 3 with NumPy, SciPy, and Matplotlib:

    pip install -r requirements.txt

## Reproducing the results

Run the scripts from the top folder. The computed eigenvalues and the configurations are stored in `results/`, so the figures are drawn without repeating the computation.

| Script | Result in the paper |
|---|---|
| `make_figures.py` | Figures 1 and 2 and the numbers quoted in Section 5 |
| `check_cgpts.py` | Second CGPTs compared with the exact values for a disk, and the polynomial basis of Appendix B compared with the monomial basis |

## Recomputing the eigenvalues

These commands overwrite the files in `results/`. The first takes about an hour and the second a few minutes.

    python experiments.py main
    python experiments.py order

The configurations are random with fixed seeds, 2026 for `main` and 7 for `order`. To run only the five configurations with, for example, three inclusions, use `python experiments.py main 3`. To try a new random configuration with three inclusions and seed 1, use `python experiments.py single 3 1`.

## Modules

- `counting.py`: Nyström method, polynomial basis from the Arnoldi process, log-barrier method for the HPD problem, and counting eigenvalues
- `experiments.py`: random configurations and the computations of Section 5

## Result files

- `results/main_N{N}_{i}.npz`: configuration `i` with `N` inclusions and `M = 40`
- `results/order_M{M}.npz`: the fixed configuration with five inclusions
- `*_geom.npz`: shapes, centers, rotations, and conductivities

The main entries are `eta` (all counting eigenvalues in increasing order, so `eta[0]` is zero up to rounding errors) and `t` (the optimal value of the HPD problem). The array `log` has one row for each run of Newton's method: phase, `tau`, number of iterations, half the squared Newton decrement at the end, and the reason for stopping (1: decrement below the tolerance, 2: decrement at the level of rounding errors, -1: no further decrease in the line search, 0: iteration limit).

## Use of AI

The code was written with the assistance of Claude (Anthropic).
