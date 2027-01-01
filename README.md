# Greedy approximation of aggregate persistence landscapes

Code and numerical results for the article

> P. M. Berná, A. Falcó and D. Mondéjar, *Greedy approximation of aggregate persistence landscapes: optimal rates and stability*.

The aggregate landscape of a persistence diagram, the sum of all its landscape layers, equals the sum of the tent functions of its bars. This repository implements greedy approximation of aggregate landscapes over tent dictionaries and reproduces every table and figure of the article.

Repository: https://github.com/pablomates/greedy-persistence-landscapes. The version used in the article is release [v1.1](https://github.com/pablomates/greedy-persistence-landscapes/tree/v1.1). Release v1.0 contains the same code and results, but its README and citation metadata list only two of the three authors.

<!-- To do: add the article DOI once available (and, optionally, a Zenodo DOI badge). -->

## Contents

| Path | Description |
|---|---|
| `code/tdagreedy.py` | Library: landscapes, tent dictionaries and the greedy algorithms (PGA, WGA, OGA, WCGA, RGA, GAFR, COGA, CGAFR) |
| `code/data.py` | Data generation: SHAPES point clouds, linked-twist-map orbits and MNIST height filtrations |
| `code/experiments.py` | Experiments E1–E5 (Sections 6.2 and 6.4–6.6, Tables 1–5) |
| `code/sharpness.py` | Lower-bound experiment with exact quadrature (Section 6.3) |
| `code/journal_figures.py` | Figures 1–5 of the article, written to `figures/` |
| `code/download_mnist.py` | Downloads the MNIST archive and checks its SHA-256 digest |
| `code/test_lib.py`, `code/test_regressions.py` | Tests |
| `results/` | Numerical results used in the article (JSON) and a SHA-256 manifest |
| `figures/` | Figures 1–5 as used in the article |
| `requirements-lock.txt` | Exact package versions |

## Quick start

Python 3.9 is recommended, as in the original runs.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
cd code
../.venv/bin/python test_lib.py
../.venv/bin/python test_regressions.py
```

See [REPRODUCTION.md](REPRODUCTION.md) to regenerate all results and figures.

## Results at a glance

| Table / figure | Experiment | Result file |
|---|---|---|
| Table 1, Fig. 2 | Convergence of eight greedy algorithms | `results/E1.json` |
| Fig. 3 | Lower bound on equal adjacent bars | `results/sharp.json` |
| Table 2 | Fixed-width versus lattice dictionaries | `results/E2.json` |
| Table 3, Fig. 4 | Coverage and one-to-one recovery of dominant bars | `results/E3.json`, `results/E3_coherence.tex` |
| Table 4 | Sensitivity of greedy codes to perturbations | `results/E4.json` |
| Table 5, Fig. 5 | Exploratory classification | `results/E5.json`, `results/E5_table.tex` |

## Citation

If you use this code, please cite the article (see `CITATION.cff`).

## License

The code is released under the MIT License (see `LICENSE`). The MNIST archive is not redistributed here; `code/download_mnist.py` fetches it from its public source.
