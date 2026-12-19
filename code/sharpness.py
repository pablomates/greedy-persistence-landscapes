"""Extremal combs, with exact L2 products by piecewise Gaussian quadrature."""
from pathlib import Path
import json
import numpy as np
from tdagreedy import greedy, tent, tent_norm_continuous

HERE = Path(__file__).resolve().parent


def main():
    T = 1.0
    eta = 1 / 192
    nodes = np.arange(193) * eta
    pairs = np.array([(b, d) for i, b in enumerate(nodes) for d in nodes[i + 1:]])
    # Every dictionary breakpoint (including every apex) lies on this grid.
    # Two Gauss points per cell integrate products of linear functions exactly.
    breaks = np.linspace(0, T, 385)
    h = np.diff(breaks)
    mid = (breaks[:-1] + breaks[1:]) / 2
    grid = np.column_stack([mid - h / (2*np.sqrt(3)), mid + h / (2*np.sqrt(3))]).ravel()
    weights = np.repeat(np.sqrt(h / 2), 2)
    atoms = weights[:, None] * np.maximum(0, np.minimum(grid[:, None] - pairs[:, 0], pairs[:, 1] - grid[:, None]))
    atoms /= tent_norm_continuous(pairs[:, 0], pairs[:, 1])
    assert np.max(np.abs(np.linalg.norm(atoms, axis=0) - 1)) < 1e-12
    out = {}
    for m in [1, 2, 4, 8, 16, 32]:
        N = 6*m
        bars = np.array([(i/N, (i+1)/N) for i in range(N)])
        f = (weights * sum(tent(grid, *bar) for bar in bars))[:, None]
        M = float(tent_norm_continuous(bars[:, 0], bars[:, 1]).sum())
        row = {"M": M, "upper_OGA": M/np.sqrt(1+m), "lower": M/(4*np.sqrt(3*m)),
               "norm": float(np.linalg.norm(f)), "inner_product": "exact-piecewise-Gauss-2"}
        for method in ["OGA", "COGA", "GAFR", "PGA", "RGA"]:
            r = greedy(f, atoms, method, m, M=np.array([M]))
            row[method] = float(r.errors[m, 0])
            if method == "OGA":
                row["first_atom"] = pairs[r.supports[0, 0]].tolist()
                row["bar_len"] = 1/N
            assert row[method] + 1e-12 >= row["lower"]
            if method in ("OGA", "COGA", "GAFR"):
                assert row[method] <= row["upper_OGA"] + 1e-12
        out[m] = row
        print(m, {k: v for k, v in row.items() if k in ("M", "OGA", "lower", "first_atom")}, flush=True)
    dest = HERE.parent / "results" / "sharp.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
