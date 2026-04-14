# VPFP DLR

This repository contains the JAX implementations and figure-generation scripts accompanying **“A Separable and Asymptotic-Preserving Dynamical Low-Rank Method for the Vlasov–Poisson–Fokker–Planck System”** by **Shiheng Zhang** and **Jingwei Hu**.

It includes:

- first-order and second-order low-rank IMEX solvers for the 1D1V VPFP system,
- a first-order full-tensor reference solver,
- manuscript-aligned experiment configurations under `configs/paper/`,
- lightweight regression tests, and
- the manuscript snapshot under `paper/`.

## Repository layout

```text
src/vpfp_dlr/
  config.py              Configuration/dataclass helpers
  numerics.py            Shared grids, Poisson solver, norms, QR, SVD, stencils
  plotting.py            Common plotting helpers/styles
  problems.py            Initial data and epsilon profiles
  solvers/
    first_order.py       Full-tensor + low-rank first-order IMEX solver
    second_order.py      Low-rank second-order Strang–IMEX solver
  experiments/
    first_order.py       First-order convergence/AP figures
    second_order.py      Second-order convergence/AP figures
    mixed_regime.py      Mixed-regime figures
    bump_on_tail.py      Bump-on-tail figures
configs/paper/           JSON configs for the manuscript figures
scripts/                 Command-line entrypoints for each experiment suite
paper/                   Manuscript TeX source and PDF snapshot
tests/                   Small regression tests
```

## Installation

```bash
python -m pip install -e .
```

For development extras:

```bash
python -m pip install -e .[dev]
```

If you need a platform-specific `jax` / `jaxlib` wheel, install it first and then install this package.

## Reproducing the manuscript figures

Run all manuscript experiments:

```bash
python scripts/reproduce_paper_figures.py
```

Or run figure groups individually:

```bash
python scripts/run_first_order.py
python scripts/run_second_order.py
python scripts/run_mixed_regime.py
python scripts/run_bump_on_tail.py
```

Generated figures are written to `figs/`.

## Tests

```bash
pytest -q
```

The test suite is intentionally lightweight. It checks imports, initializers, and small solver runs rather than re-running the full paper-scale experiments.

## License

This project is released under the BSD 3-Clause License. See `LICENSE`.
