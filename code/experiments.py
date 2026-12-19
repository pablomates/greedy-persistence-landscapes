"""All experiments of the paper.  Usage:  python experiments.py [E1 E2 E3 E4 E5]

Outputs: results/*.json and diagnostic plots in results/diagnostics/.
The figures of the paper are drawn by journal_figures.py.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

import data
from tdagreedy import (tent, A1_bound, BlockDictionary, aggregate_landscape, clean_diagram, effective_bars,
                       fixed_width_tent_dictionary, greedy, landscape_layers, lattice_tent_dictionary,
                       snap_error, snapped_A1)

HERE = Path(__file__).parent
RES = HERE.parent / "results"; RES.mkdir(exist_ok=True)
FIG = RES / "diagnostics"; FIG.mkdir(exist_ok=True)

# validated categorical palette (fixed order) + markers as secondary encoding
COL = {"OGA": "#2a78d6", "WCGA": "#eb6834", "GAFR": "#1baf7a", "PGA": "#eda100", "WGA": "#e87ba4", "RGA": "#008300",
       "COGA": "#6250d6", "CGAFR": "#e34948"}
MRK = {"OGA": "o", "WCGA": "s", "GAFR": "^", "PGA": "D", "WGA": "v", "RGA": "P", "COGA": "*", "CGAFR": "X"}
INK, MUTED, GRID = "#2b2b29", "#6b6a64", "#e4e3de"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "savefig.bbox": "tight",
})
TAU = 0.7
SEED = 7


# ------------------------------------------------------------------ setup ---

class Blocks:
    """Per-dataset discretisation: a list of blocks (one per diagram type), each with its grid and eta."""

    def __init__(self, Ts, n_grid, n_eta):
        self.Ts = list(Ts)
        self.grids = [np.linspace(0.0, T, n_grid) for T in self.Ts]
        self.etas = [T / n_eta for T in self.Ts]
        self.n = n_grid

    def dictionary(self) -> BlockDictionary:
        parts = [lattice_tent_dictionary(g, 1, e) for g, e in zip(self.grids, self.etas)]
        nb = len(parts)
        P = sum(p.atoms.shape[1] for p in parts)
        A = np.zeros((self.n * nb, P)); params = []; norms = []; c = 0
        for i, p in enumerate(parts):
            k = p.atoms.shape[1]
            A[i * self.n:(i + 1) * self.n, c:c + k] = p.atoms
            pr = p.params.copy(); pr[:, 0] = i
            params.append(pr); norms.append(p.norms); c += k
        return BlockDictionary(A, np.vstack(params), np.concatenate(norms),
                               [slice(i * self.n, (i + 1) * self.n) for i in range(nb)], p.lattice_shape)

    def signals(self, blocks_dgms):
        """blocks_dgms: list over blocks of list over samples of diagrams -> X (n*nb, N), M (N,), cleaned dgms."""
        nb = len(blocks_dgms); N = len(blocks_dgms[0])
        X = np.zeros((self.n * nb, N)); M = np.zeros(N); cleaned = []
        for i, (dg, g, T) in enumerate(zip(blocks_dgms, self.grids, self.Ts)):
            dt = g[1] - g[0]
            cl = [clean_diagram(d, T) for d in dg]
            cleaned.append(cl)
            for j, d in enumerate(cl):
                X[i * self.n:(i + 1) * self.n, j] = np.sqrt(dt) * aggregate_landscape(d, g)
                M[j] += A1_bound(d, g)
        return X, M, cleaned

    def layers(self, cleaned, K):
        nb = len(cleaned); N = len(cleaned[0])
        Z = np.zeros((N, nb * K * self.n))
        for i, (cl, g) in enumerate(zip(cleaned, self.grids)):
            dt = g[1] - g[0]
            for j, d in enumerate(cl):
                Z[j, i * K * self.n:(i + 1) * K * self.n] = np.sqrt(dt) * landscape_layers(d, g, K).ravel()
        return Z


def finite_deaths(dgms):
    out = []
    for d in dgms:
        d = np.asarray(d, dtype=float).reshape(-1, 2)
        out.extend(d[np.isfinite(d[:, 1]), 1])
    return np.array(out)


def load(name):
    """Returns (block_dgms, y, Blocks)."""
    if name == "SHAPES":
        H0, H1, y, _ = data.shapes()
        T0 = float(np.quantile(finite_deaths(H0), 0.999)) * 1.05
        T1 = float(np.max(finite_deaths(H1))) * 1.02
        return [H0, H1], y, Blocks([T0, T1], 200, 40)
    if name == "ORBIT5K":
        H0, H1, y = data.orbit5k()
        T0 = float(np.quantile(finite_deaths(H0), 0.999)) * 1.05
        T1 = float(np.max(finite_deaths(H1))) * 1.02
        return [H0, H1], y, Blocks([T0, T1], 200, 40)
    if name == "MNIST":
        blocks, y = data.mnist()
        return blocks, y, Blocks([28.0] * len(blocks), 113, 28)
    raise ValueError(name)


def dump(name, obj):
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=1))


# --------------------------------------------------------------------- E1 ---
# Convergence rates on single H1 blocks versus the theory.

def E1():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, name in zip(axes, ["SHAPES", "ORBIT5K"]):
        dg, y, B = load(name)
        Bh1 = Blocks([B.Ts[1]], 200, 40)
        X, M, cl = Bh1.signals([dg[1]])
        keep = np.linalg.norm(X, axis=0) > 0
        X, M = X[:, keep], M[keep]
        cl1 = [d for d, k in zip(cl[0], keep) if k]
        Dn = Bh1.dictionary()
        fn = np.linalg.norm(X, axis=0)
        mmax = 60
        res = {}
        for meth in ["PGA", "WGA", "OGA", "WCGA", "RGA", "GAFR", "COGA", "CGAFR"]:
            t0 = time.time()
            r = greedy(X, Dn.atoms, meth, mmax, tau=TAU, M=M, seed=SEED)
            rel = r.errors / fn
            res[meth] = {"median": np.median(rel, 1).tolist(), "q25": np.quantile(rel, .25, 1).tolist(),
                         "q75": np.quantile(rel, .75, 1).tolist(), "time_s": time.time() - t0}
            if meth == "OGA":
                rel_oga = rel
        ms = np.arange(1, mmax + 1)
        # theoretical bound for the continuous dictionary (greedy rates): M/||f|| (1+m)^{-1/2}
        ratio = M / fn
        bound_med = np.median(ratio) / np.sqrt(1 + ms)
        # finite dictionary bound (rounded target): ||f-G_m||^2 <= delta^2 + 4C/(m+1), C = M_eta(2)(2 M_eta + 2 delta)
        g = Bh1.grids[0]; eta = Bh1.etas[0]; T = Bh1.Ts[0]
        delta = np.array([snap_error(d, g, eta, T) for d in cl1])
        Meta = np.array([snapped_A1(d, g, eta, T) for d in cl1])
        C = 2 * Meta * (2 * Meta + 2 * delta)
        fin_bound = np.sqrt(delta[None, :] ** 2 + 4 * C[None, :] / (ms[:, None] + 1)) / fn
        # Optimised updates also control the excess over the rounding error.
        additive_bound = (delta[None, :] + Meta[None, :] / np.sqrt(1 + ms[:, None])) / fn
        fin_bound = np.minimum(fin_bound, additive_bound)
        viol_fin = float(np.mean(rel_oga[1:] > fin_bound + 1e-12))
        viol_cont = float(np.mean(rel_oga[1:] > (ratio[None, :] / np.sqrt(1 + ms[:, None])) + 1e-12))
        neff = np.array([effective_bars(d) for d in cl1])
        # atoms needed by OGA for 5% / 10% relative error
        need5 = np.array([int(np.argmax(rel_oga[:, j] <= 0.05)) if np.any(rel_oga[:, j] <= 0.05) else mmax + 1 for j in range(X.shape[1])])
        need10 = np.array([int(np.argmax(rel_oga[:, j] <= 0.10)) if np.any(rel_oga[:, j] <= 0.10) else mmax + 1 for j in range(X.shape[1])])
        nbars = np.array([len(d) for d in cl1])
        out[name] = {"methods": res, "bound_median": bound_med.tolist(), "viol_finite_bound": viol_fin,
                     "viol_continuous_bound": viol_cont, "neff_median": float(np.median(neff)),
                     "neff_q": np.quantile(neff, [.1, .5, .9]).tolist(), "nbars_median": float(np.median(nbars)),
                     "ratio_M_over_norm_median": float(np.median(ratio)),
                     "delta_over_norm_median": float(np.median(delta / fn)),
                     "need5_median": float(np.median(need5)), "need10_median": float(np.median(need10)),
                     "corr_neff_need10": float(np.corrcoef(neff, need10)[0, 1]),
                     "kappa_q": np.quantile(ratio, [.1, .5, .9]).tolist(),
                     "sqrt_neff_q": np.quantile(np.sqrt(neff), [.1, .5, .9]).tolist(),
                     "corr_kappa_need10": float(np.corrcoef(ratio, need10)[0, 1]),
                     "corr_kappa_need5": float(np.corrcoef(ratio, need5)[0, 1]),
                     "n_signals": int(X.shape[1]), "atoms": int(Dn.atoms.shape[1]), "T": T, "eta": eta}
        for meth in ["PGA", "WGA", "RGA", "GAFR", "CGAFR", "WCGA", "OGA", "COGA"]:
            ax.plot(ms, res[meth]["median"][1:], color=COL[meth], marker=MRK[meth], markevery=6, label=meth)
        ax.plot(ms, bound_med, color=INK, ls="--", lw=1.1, label=r"Thm. bound $\kappa\,(1+m)^{-1/2}$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{'ORBIT-style' if name == 'ORBIT5K' else name} ($H_1$), median over {X.shape[1]} landscapes", color=INK)
        ax.set_xlabel("number of atoms $m$")
        if ax is axes[0]:
            ax.set_ylabel(r"relative error $\|L_D-G_m\|/\|L_D\|$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(FIG / "E1_rates.pdf"); plt.close(fig)
    # scatter N_eff vs atoms for 10%
    dump("E1", out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "methods"} for k, v in out.items()}, indent=1))


# --------------------------------------------------------------------- E2 ---
# Dictionary comparison (Table 2): first three H1 landscape layers of all SHAPES diagrams.
# The label "fixed-width (v1)" is kept as the key used in results/E2.json.

def E2():
    dg, y, B = load("SHAPES")
    T = B.Ts[1]; n = 180; grid = np.linspace(0, T, n); dt = grid[1] - grid[0]; K = 3
    cl = [clean_diagram(d, T) for d in dg[1]]
    Z = np.stack([np.sqrt(dt) * landscape_layers(d, grid, K).ravel() for d in cl], 1)
    keep = np.linalg.norm(Z, axis=0) > 0
    Z = Z[:, keep]; fn = np.linalg.norm(Z, axis=0)
    D_old = fixed_width_tent_dictionary(grid, K, num_centers=28, widths=tuple(np.array([0.04, 0.08, 0.12, 0.18]) * T / 1.5))
    D_new = lattice_tent_dictionary(grid, K, T / 40)
    rows = {}
    for lab, Dd in [("fixed-width (v1)", D_old), ("lattice tents", D_new)]:
        r = greedy(Z, Dd.atoms, "OGA", 40)
        rel = r.errors / fn
        floor = np.linalg.norm(Z - Dd.atoms @ np.linalg.lstsq(Dd.atoms, Z, rcond=None)[0], axis=0) / fn
        rows[lab] = {"atoms": int(Dd.atoms.shape[1]), "rank": int(np.linalg.matrix_rank(Dd.atoms)),
                     "mean_rel": {int(m): float(rel[m].mean()) for m in [4, 8, 12, 16, 20, 30, 40]},
                     "span_floor_mean": float(floor.mean())}
    # aggregate representation with lattice
    Xa = np.stack([np.sqrt(dt) * aggregate_landscape(d, grid) for d in cl], 1)[:, keep]
    Da = lattice_tent_dictionary(grid, 1, T / 40)
    ra = greedy(Xa, Da.atoms, "OGA", 40)
    rela = ra.errors / np.linalg.norm(Xa, axis=0)
    rows["aggregate, lattice tents"] = {"atoms": int(Da.atoms.shape[1]),
                                        "mean_rel": {int(m): float(rela[m].mean()) for m in [4, 8, 12, 16, 20, 30, 40]}}
    rows["n_ambient"] = int(Z.shape[0]); rows["n_signals"] = int(Z.shape[1])
    dump("E2", rows); print(json.dumps(rows, indent=1))


# --------------------------------------------------------------------- E3 ---
# Diagram decoding: are the dominant bars among the selected atoms?

def matched_fraction(bars, selected, tolerance):
    """Largest fraction matched within tolerance, using each atom at most once."""
    from scipy.optimize import linear_sum_assignment
    if not len(bars):
        return 1.0
    if not len(selected):
        return 0.0
    admissible = np.max(np.abs(bars[:, None, :] - selected[None, :, :]), axis=2) <= tolerance
    rows, cols = linear_sum_assignment(-admissible.astype(int))
    return float(admissible[rows, cols].sum() / len(bars))


def E3():
    dg, y, B = load("SHAPES")
    T = B.Ts[1]
    Bh1 = Blocks([T], 200, 40)
    Dn = Bh1.dictionary(); eta = Bh1.etas[0]
    want = {0: 1, 1: 2, 2: 2}
    sel = np.flatnonzero(np.isin(y, list(want)))
    X, M, cl = Bh1.signals([[dg[1][i] for i in sel]])
    cl = cl[0]; ys = y[sel]
    mmax = 10
    out = {"eta": eta}
    meths = ["COGA", "CGAFR", "OGA", "PGA"]
    codes = {}
    for meth in meths:
        r = greedy(X, Dn.atoms, meth, mmax, record=range(1, mmax + 1))
        codes[meth] = r.codes
        rec = np.zeros((mmax, len(sel))); coverage = np.zeros_like(rec); dist = np.zeros_like(rec)
        for m in range(1, mmax + 1):
            C = r.codes[m]
            for j in range(len(sel)):
                d = cl[j]; k = want[ys[j]]
                top = d[np.argsort(-(d[:, 1] - d[:, 0]))[:k]]
                row = C.getrow(j); idx = row.indices
                mult = row.data / Dn.norms[idx]
                pb = Dn.params[idx, 1:][mult >= 0.5]
                ds = [np.min(np.max(np.abs(pb - bar), axis=1)) if len(pb) else np.inf for bar in top]
                coverage[m - 1, j] = np.mean(np.array(ds) <= 2 * eta)
                rec[m - 1, j] = matched_fraction(top, pb, 2 * eta)
                dist[m - 1, j] = np.max(ds) / eta
        out[meth] = {"recovery": {int(c): rec[:, ys == c].mean(1).tolist() for c in want},
                     "coverage": {int(c): coverage[:, ys == c].mean(1).tolist() for c in want},
                     "median_dist_over_eta": {int(c): np.median(dist[:, ys == c], 1).tolist() for c in want}}
    # recovery of both bars versus the coherence of the two dominant tents (COGA, m = 10)
    C = codes["COGA"][10]; g = Bh1.grids[0]; coh = []; both = []; covered = []
    for j in np.flatnonzero(np.isin(ys, [1, 2])):
        d = cl[j]; top = d[np.argsort(-(d[:, 1] - d[:, 0]))[:2]]
        a, b = tent(g, *top[0]), tent(g, *top[1]); coh.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        row = C.getrow(j); idx = row.indices; mult = row.data / Dn.norms[idx]; pb = Dn.params[idx, 1:][mult >= 0.5]
        covered.append(all(np.min(np.max(np.abs(pb - bar), axis=1)) <= 2 * eta for bar in top) if len(pb) else False)
        both.append(matched_fraction(top, pb, 2 * eta) == 1.0)
    coh = np.array(coh); both = np.array(both); covered = np.array(covered)
    out["both_vs_coherence"] = {f"{lo}-{hi}": [int(((coh >= lo) & (coh < hi)).sum()), float(both[(coh >= lo) & (coh < hi)].mean()), float(covered[(coh >= lo) & (coh < hi)].mean())]
                                for lo, hi in [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)] if ((coh >= lo) & (coh < hi)).any()}
    bins = list(out["both_vs_coherence"].values())
    lines = ["samples & " + " & ".join(str(v[0]) for v in bins) + r" \\",
             "both bars covered & " + " & ".join(f"{100*v[2]:.0f}\\%" for v in bins) + r" \\",
             "both bars matched one to one & " + " & ".join(f"{100*v[1]:.0f}\\%" for v in bins) + r" \\"]
    (RES / "E3_coherence.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    titles = {0: "circle (1 dominant bar)", 1: "two circles (2 bars)", 2: "figure eight (2 bars)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, c in zip(axes, want):
        for meth in meths:
            ax.plot(range(1, mmax + 1), out[meth]["recovery"][c], color=COL[meth], marker=MRK[meth], label=meth)
        ax.plot(range(1, mmax + 1), out["COGA"]["coverage"][c], color=COL["COGA"], ls="--", label="COGA coverage")
        ax.set_title(titles[c], color=INK); ax.set_xlabel("number of atoms $m$"); ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(r"dominant bars recovered ($\leq 2\eta$)"); axes[2].legend(loc="lower right")
    fig.savefig(FIG / "E3_decoding.pdf"); plt.close(fig)
    # decoded diagrams: two examples
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    ex = [np.flatnonzero(ys == c)[1] for c in (0, 1, 2)]
    for ax, j in zip(axes, ex):
        d = cl[j]
        ax.scatter(d[:, 0], d[:, 1], s=10, color=MUTED, label="true diagram", zorder=2)
        row = codes["COGA"][6].getrow(j); idx = row.indices; mult = row.data / Dn.norms[idx]
        pb = Dn.params[idx, 1:]
        ax.scatter(pb[:, 0], pb[:, 1], s=40 * mult, facecolors="none", edgecolors=COL["COGA"], lw=1.3,
                   label="COGA atoms ($m=6$, area $\\propto$ weight)", zorder=3)
        for (bb, dd), w in zip(pb, mult):
            if w > 0.3:
                ax.annotate(f"{w:.1f}", (bb, dd), xytext=(4, -2), textcoords="offset points", fontsize=6.5, color=INK)
        hi = max(d[:, 1].max(), pb[:, 1].max()) * 1.1
        ax.plot([0, hi], [0, hi], color=MUTED, lw=0.7); ax.set_xlim(0, hi); ax.set_ylim(0, hi)
        ax.set_xlabel("birth"); ax.set_title(titles[ys[j]], color=INK)
    axes[0].set_ylabel("death")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(); fig.savefig(FIG / "E3_decoded_diagrams.pdf"); plt.close(fig)
    dump("E3", out); print(json.dumps(out, indent=1))


# --------------------------------------------------------------------- E4 ---
# Instability of greedy codes versus stability of approximation errors.

def E4():
    from ripser import ripser
    _, _, y, clouds = data.shapes()
    dg, _, B = load("SHAPES")
    T = B.Ts[1]; Bh1 = Blocks([T], 200, 40); Dn = Bh1.dictionary()
    rng = np.random.default_rng(3)
    idx = np.flatnonzero(y != 3)[:150]
    A, Bm, = [], []
    for i in idx:
        P = clouds[i]
        Pp = P + rng.normal(0, 1e-3, P.shape)
        A.append(ripser(P, maxdim=1)["dgms"][1]); Bm.append(ripser(Pp, maxdim=1)["dgms"][1])
    X1, _, _ = Bh1.signals([A]); X2, _, _ = Bh1.signals([Bm])
    m = 10
    r1 = greedy(X1, Dn.atoms, "OGA", m, record=[m]); r2 = greedy(X2, Dn.atoms, "OGA", m, record=[m])
    dL = np.linalg.norm(X1 - X2, axis=0) / np.linalg.norm(X1, axis=0)
    c1, c2 = r1.codes[m].toarray(), r2.codes[m].toarray()
    dC = np.linalg.norm(c1 - c2, axis=1) / np.linalg.norm(c1, axis=1)
    dE = np.abs(r1.errors[m] - r2.errors[m]) / np.linalg.norm(X1, axis=0)
    dG = np.linalg.norm(Dn.atoms @ (c1 - c2).T, axis=0) / np.linalg.norm(X1, axis=0)
    L = Dn.lattice_shape[0]

    def smooth(c):
        out = np.zeros_like(c)
        for j in range(c.shape[0]):
            Mx = np.zeros((L, L))
            pr = Dn.params
            ib = np.rint(pr[:, 1] / Bh1.etas[0]).astype(int); id_ = np.rint(pr[:, 2] / Bh1.etas[0]).astype(int)
            Mx[ib, id_] = c[j]
            Mx = gaussian_filter(Mx, 1.0)
            out[j] = Mx[ib, id_]
        return out
    s1, s2 = smooth(c1), smooth(c2)
    dS = np.linalg.norm(s1 - s2, axis=1) / np.linalg.norm(s1, axis=1)
    q = lambda v: np.quantile(v, [0.5, 0.9, 1.0]).tolist()
    out = {"n": len(idx), "m": m, "landscape_rel_change": q(dL), "code_rel_change": q(dC),
           "smoothed_code_rel_change": q(dS), "approximant_rel_change": q(dG), "error_change": q(dE),
           "frac_support_changed": float(np.mean([set(np.flatnonzero(a)) != set(np.flatnonzero(b)) for a, b in zip(c1, c2)]))}
    dump("E4", out); print(json.dumps(out, indent=1))


# --------------------------------------------------------------------- E5 ---
# Classification.

def smooth_codes(C: sp.csr_matrix, Dn: BlockDictionary, B: Blocks, sigma=1.0):
    pr = Dn.params
    nb = len(B.Ts); L = Dn.lattice_shape[0]
    blk = pr[:, 0].astype(int)
    ib = np.zeros(len(pr), int); id_ = np.zeros(len(pr), int)
    for i in range(nb):
        s = blk == i
        ib[s] = np.rint(pr[s, 1] / B.etas[i]).astype(int); id_[s] = np.rint(pr[s, 2] / B.etas[i]).astype(int)
    C = C.toarray(); out = np.zeros_like(C)
    for j in range(C.shape[0]):
        for i in range(nb):
            s = blk == i
            Mx = np.zeros((L, L)); Mx[ib[s], id_[s]] = C[j, s]
            out[j, s] = gaussian_filter(Mx, sigma)[ib[s], id_[s]]
    return out


def persistence_images(cleaned, B: Blocks, res=20):
    from gudhi.representations import PersistenceImage
    feats = []
    for cl, T in zip(cleaned, B.Ts):
        pi = PersistenceImage(bandwidth=T / 30, resolution=[res, res], im_range=[0, T, 0, T],
                              weight=lambda x: x[1])
        # GUDHI transforms (birth, death) to (birth, persistence) internally.
        feats.append(pi.fit_transform(cl))
    return np.hstack(feats)


def cv_acc(F, y, kind, n_comp=None):
    # Standardise all encoders in exactly the same way. Densification is only
    # for the downstream classifier; the stored raw code remains sparse.
    if sp.issparse(F):
        F = F.toarray()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    accs = []
    for tr, te in cv.split(F, y):
        if kind == "pca":
            clf = make_pipeline(StandardScaler(), PCA(n_comp, random_state=SEED), LogisticRegression(C=1.0, max_iter=5000))
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        for limit in (5000, 20000, 80000):
            clf.set_params(logisticregression__max_iter=limit)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    clf.fit(F[tr], y[tr])
                break
            except ConvergenceWarning:
                if limit == 80000:
                    raise
        accs.append(clf.score(F[te], y[te]))
    return float(np.mean(accs)), float(np.std(accs))


def E5(names=("SHAPES", "ORBIT5K", "MNIST")):
    ms = [5, 10, 20, 40]
    path = RES / "E5.json"
    allres = json.loads(path.read_text()) if path.exists() else {}
    # Never mix results from the old PI/scaling protocol with this run.
    if any(v.get("protocol") != "v4-common-centred-correct-pi" for v in allres.values()):
        allres = {}
    for name in names:
        t0 = time.time()
        dg, y, B = load(name)
        X, M, cl = B.signals(dg)
        Dn = B.dictionary()
        res = {"protocol": "v4-common-centred-correct-pi", "n": int(len(y)), "classes": int(len(np.unique(y))), "dim": int(X.shape[0]), "atoms": int(Dn.atoms.shape[1])}
        res["AL (full aggregate)"] = cv_acc(X.T, y, "dense")
        res["LS-5 (full landscape, 5 layers)"] = cv_acc(B.layers(cl, 5), y, "dense")
        res["PI (persistence image)"] = cv_acc(persistence_images(cl, B), y, "dense")
        print(name, "full representations complete", flush=True)
        for m in ms:
            res[f"PCA-{m}"] = cv_acc(X.T, y, "pca", m)
        for meth in ["OGA", "WCGA", "GAFR", "PGA", "RGA", "COGA"]:
            r = greedy(X, Dn.atoms, meth, max(ms), tau=TAU, M=M, record=ms, seed=SEED)
            fn = np.linalg.norm(X, axis=0); fn[fn == 0] = 1
            for m in ms:
                res[f"{meth}-{m}"] = cv_acc(r.codes[m], y, "sparse")
                res[f"{meth}-{m} relerr"] = float(np.mean(r.errors[m] / fn))
                if meth in ("OGA", "COGA"):
                    res[f"{meth}-{m} smoothed"] = cv_acc(smooth_codes(r.codes[m], Dn, B), y, "dense")
            print(name, meth, "complete", flush=True)
        res["time_s"] = time.time() - t0
        allres[name] = res
        dump("E5", allres)
        print(name, "complete in", round(res["time_s"], 1), "seconds", flush=True)


def E5_figure():
    allres = json.loads((RES / "E5.json").read_text())
    ms = [5, 10, 20, 40]
    names = [n for n in ["SHAPES", "ORBIT5K", "MNIST"] if n in allres]
    fig, axes = plt.subplots(1, len(names), figsize=(7.0, 2.5))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        r = allres[name]
        for meth in ["OGA", "COGA"]:
            ax.plot(ms, [r[f"{meth}-{m}"][0] for m in ms], color=COL[meth], marker=MRK[meth], label=f"{meth} codes")
            ax.plot(ms, [r[f"{meth}-{m} smoothed"][0] for m in ms], color=COL[meth], marker=MRK[meth], ls="--",
                    mfc="white", label=f"{meth} smoothed")
        ax.plot(ms, [r[f"PGA-{m}"][0] for m in ms], color=COL["PGA"], marker=MRK["PGA"], label="PGA codes")
        ax.plot(ms, [r[f"PCA-{m}"][0] for m in ms], color=MUTED, marker="x", ls=":", label="PCA-$m$")
        ax.axhline(r["AL (full aggregate)"][0], color=INK, ls="--", lw=1.0, label="full $L_D$")
        ax.axhline(r["PI (persistence image)"][0], color=MUTED, ls="-.", lw=1.0, label="pers. image")
        ax.set_xscale("log", base=2); ax.set_xticks(ms); ax.set_xticklabels(ms)
        ax.set_title("ORBIT-style" if name == "ORBIT5K" else name, color=INK); ax.set_xlabel("selection budget $m$")
    axes[0].set_ylabel("CV accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2))
    fig.savefig(FIG / "E5_classification.pdf"); plt.close(fig)


def E5_table():
    r = json.loads((RES / "E5.json").read_text())
    names = ["SHAPES", "ORBIT5K", "MNIST"]
    f = lambda v: f"${v[0]:.3f}\\pm{v[1]:.3f}$"
    lines = []
    for lab, key in [("full aggregate landscape $L_\\Dgm$", "AL (full aggregate)"), ("full landscape, 5 layers", "LS-5 (full landscape, 5 layers)"),
                     ("persistence image", "PI (persistence image)")]:
        cells = ["\\multicolumn{2}{c}{" + f(r[n][key]) + "}" for n in names]
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    rows = [("PCA, $m$ components", "PCA-{}"), ("OGA codes", "OGA-{}"), ("OGA codes, smoothed", "OGA-{} smoothed"),
            ("COGA codes", "COGA-{}"), ("COGA codes, smoothed", "COGA-{} smoothed"), ("PGA codes", "PGA-{}"),
            ("GAFR codes", "GAFR-{}"), ("RGA codes", "RGA-{}"), ("WCGA codes ($\\tau=0.7$)", "WCGA-{}")]
    for lab, key in rows:
        cells = []
        for n in names:
            for m in (10, 40):
                cells.append(f(r[n][key.format(m)]))
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    (RES / "E5_table.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    print("\n".join(lines))


def F_pipeline():
    """Illustration: point cloud -> diagram -> layers -> aggregate -> sparse approximation."""
    _, _, y, clouds = data.shapes()
    dg, _, B = load("SHAPES")
    i = int(np.flatnonzero(y == 2)[0])
    T = B.Ts[1]; g = B.grids[1]; dt = g[1] - g[0]
    d = clean_diagram(dg[1][i], T)
    Bh1 = Blocks([T], 200, 40); Dn = Bh1.dictionary()
    X, M, _ = Bh1.signals([[dg[1][i]]])
    r = greedy(X, Dn.atoms, "OGA", 4, record=[4])
    approx = (Dn.atoms @ r.codes[4].toarray().T)[:, 0] / np.sqrt(dt)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.9))
    P = clouds[i]
    ax[0].scatter(P[:, 0], P[:, 1], s=2, color=COL["OGA"]); ax[0].set_aspect("equal"); ax[0].set_title("point cloud", color=INK)
    ax[0].set_xticks([]); ax[0].set_yticks([])
    hi = d[:, 1].max() * 1.1
    ax[1].scatter(d[:, 0], d[:, 1], s=8, color=COL["OGA"]); ax[1].plot([0, hi], [0, hi], color=MUTED, lw=0.8)
    ax[1].set_xlim(0, hi); ax[1].set_ylim(0, hi)
    ax[1].set_title("$H_1$ diagram", color=INK); ax[1].set_xlabel("birth"); ax[1].set_ylabel("death")
    lay = landscape_layers(d, g, 3)
    for k in range(3):
        ax[2].plot(g, lay[k], color=list(COL.values())[k], lw=1.2, label=fr"$\lambda_{k+1}$")
    ax[2].set_title("landscape layers", color=INK); ax[2].legend(loc="upper right")
    ax[3].plot(g, aggregate_landscape(d, g), color=INK, lw=1.4, label="$L_D$")
    ax[3].plot(g, approx, color=COL["WCGA"], ls="--", lw=1.4, label="OGA, $m=4$")
    ax[3].set_title(r"aggregate $L_D=\sum_k\lambda_k$", color=INK); ax[3].legend(loc="lower center", fontsize=6.5)
    for a in ax[2:]:
        a.set_xlabel("$t$"); a.set_xlim(0, min(T, d[:, 1].max() * 1.1))
    fig.tight_layout(); fig.savefig(FIG / "F_pipeline.pdf"); plt.close(fig)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["F", "E1", "E2", "E3", "E4", "E5", "E5fig"]
    for t in todo:
        t0 = time.time()
        {"F": F_pipeline, "E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": E5, "E5fig": E5_figure, "E5tab": E5_table}[t]()
        print(f"== {t} done in {time.time() - t0:.1f}s", flush=True)
