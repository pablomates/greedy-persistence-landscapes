"""Greedy approximation of persistence landscapes over tent dictionaries.

Core library accompanying the paper
  "Greedy approximation of aggregate persistence landscapes:
   optimal rates and stability"  (P. M. Berna, A. Falco, D. Mondejar).

Conventions
-----------
* A function f on [0, T] is discretised on a uniform grid t_0 < ... < t_{n-1}
  with spacing dt and stored as the vector  sqrt(dt) * f(t_j); hence the
  Euclidean inner product of two stored vectors is a Riemann sum for the
  L^2[0, T] inner product.
* A signal may consist of several *blocks* (e.g. H0 and H1, or several
  filtrations).  The dictionary is the block-wise union of tent dictionaries.
* Signals are stored column-wise: X has shape (n, N).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

# ---------------------------------------------------------------------------
# Tent functions, landscapes and the aggregate landscape
# ---------------------------------------------------------------------------


def tent(grid: np.ndarray, b: float, d: float) -> np.ndarray:
    """Lambda_{b,d}(t) = max(0, min(t - b, d - t))."""
    return np.maximum(0.0, np.minimum(grid - b, d - grid))


def clean_diagram(dgm: np.ndarray, T: float, cap_infinite: bool = True) -> np.ndarray:
    """Keep finite bars with d > b; optionally cap infinite deaths at T; clip to [0, T]."""
    dgm = np.asarray(dgm, dtype=float).reshape(-1, 2)
    if dgm.size == 0:
        return np.empty((0, 2))
    dgm = dgm.copy()
    inf = ~np.isfinite(dgm[:, 1])
    if cap_infinite:
        dgm[inf, 1] = T
    else:
        dgm = dgm[~inf]
    dgm = np.clip(dgm, 0.0, T)
    return dgm[dgm[:, 1] > dgm[:, 0]]


def landscape_layers(dgm: np.ndarray, grid: np.ndarray, K: int) -> np.ndarray:
    """First K landscape layers lambda_1..lambda_K on the grid, shape (K, n)."""
    n = grid.size
    if len(dgm) == 0:
        return np.zeros((K, n))
    V = np.maximum(0.0, np.minimum(grid[None, :] - dgm[:, :1], dgm[:, 1:] - grid[None, :]))
    if V.shape[0] > K:
        V = -np.partition(-V, K - 1, axis=0)[:K]
    V = -np.sort(-V, axis=0)
    if V.shape[0] < K:
        V = np.vstack([V, np.zeros((K - V.shape[0], n))])
    return V


def aggregate_landscape(dgm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """L_D = sum_k lambda_k = sum over bars of Lambda_{b,d} (Theorem 3.1 of the paper)."""
    if len(dgm) == 0:
        return np.zeros(grid.size)
    return np.maximum(0.0, np.minimum(grid[None, :] - dgm[:, :1], dgm[:, 1:] - grid[None, :])).sum(0)


def tent_norm_continuous(b, d):
    """||Lambda_{b,d}||_{L^2} = (d-b)^{3/2} / sqrt(12)."""
    return np.power(np.maximum(np.asarray(d) - np.asarray(b), 0.0), 1.5) / np.sqrt(12.0)


def A1_bound(dgm: np.ndarray, grid: np.ndarray) -> float:
    """M_D in the *discrete* norm: sum_i ||Lambda_{b_i,d_i}||  (exact discrete analogue)."""
    if len(dgm) == 0:
        return 0.0
    dt = grid[1] - grid[0]
    V = np.maximum(0.0, np.minimum(grid[None, :] - dgm[:, :1], dgm[:, 1:] - grid[None, :]))
    return float(np.sqrt(dt) * np.linalg.norm(V, axis=1).sum())


def effective_bars(dgm: np.ndarray) -> float:
    """N_eff(D) = Pers_{3/2}(D)^2 / Pers_3(D)  in [1, |D|]."""
    l = dgm[:, 1] - dgm[:, 0]
    if l.size == 0:
        return 0.0
    return float((l ** 1.5).sum() ** 2 / (l ** 3).sum())


# ---------------------------------------------------------------------------
# Dictionaries
# ---------------------------------------------------------------------------


@dataclass
class BlockDictionary:
    """Union over blocks of normalised tent atoms.

    atoms  : (n_total, P) array with unit-norm columns
    params : (P, 3) array with (block, b, d) of each atom
    norms  : (P,) discrete norms of the *un-normalised* tents (to convert
             coefficients into bar multiplicities)
    """

    atoms: np.ndarray
    params: np.ndarray
    norms: np.ndarray
    block_slices: List[slice] = field(default_factory=list)
    lattice_shape: Optional[Tuple[int, int]] = None


def lattice_tent_dictionary(grid: np.ndarray, n_blocks: int, eta: float, T: Optional[float] = None) -> BlockDictionary:
    """Tents Lambda_{b,d} with b < d on the lattice {0, eta, 2 eta, ...} intersected with [0, T]."""
    T = grid[-1] if T is None else T
    nodes = np.arange(0.0, T + 1e-12, eta)
    pairs = [(b, d) for i, b in enumerate(nodes) for d in nodes[i + 1:]]
    dt = grid[1] - grid[0]
    n = grid.size
    cols, params, norms, slices = [], [], [], []
    for blk in range(n_blocks):
        for b, d in pairs:
            v = np.sqrt(dt) * tent(grid, b, d)
            nv = np.linalg.norm(v)
            if nv <= 0:
                continue
            full = np.zeros(n * n_blocks)
            full[blk * n:(blk + 1) * n] = v / nv
            cols.append(full)
            params.append((blk, b, d))
            norms.append(nv)
        slices.append(slice(blk * n, (blk + 1) * n))
    return BlockDictionary(np.column_stack(cols), np.array(params), np.array(norms), slices, (len(nodes), len(nodes)))


def fixed_width_tent_dictionary(grid: np.ndarray, n_blocks: int, num_centers: int = 28,
                                widths: Sequence[float] = (0.04, 0.08, 0.12, 0.18)) -> BlockDictionary:
    """Baseline of Table 2: normalised triangles of fixed half-widths at equally spaced centres."""
    dt = grid[1] - grid[0]
    n = grid.size
    centers = np.linspace(grid.min(), grid.max(), num_centers)
    cols, params, norms = [], [], []
    for blk in range(n_blocks):
        for c in centers:
            for w in widths:
                v = np.sqrt(dt) * np.maximum(0.0, 1.0 - np.abs(grid - c) / w)
                nv = np.linalg.norm(v)
                if nv <= 0:
                    continue
                full = np.zeros(n * n_blocks)
                full[blk * n:(blk + 1) * n] = v / nv
                cols.append(full)
                params.append((blk, c - w, c + w))
                norms.append(nv)
    return BlockDictionary(np.column_stack(cols), np.array(params), np.array(norms))


# ---------------------------------------------------------------------------
# Greedy algorithms (vectorised over signals)
# ---------------------------------------------------------------------------

METHODS = ("PGA", "WGA", "OGA", "WCGA", "RGA", "GAFR", "COGA", "CGAFR")
CONIC = ("COGA", "CGAFR")


@dataclass
class GreedyResult:
    errors: np.ndarray                  # (m_max + 1, N) absolute errors ||f - G_m||
    codes: Dict[int, sp.csr_matrix]     # m -> (N, P) coefficient matrix on the normalised atoms
    supports: np.ndarray                # (m_max, N) selected atom indices


def _select(C: np.ndarray, tau: float, rng: np.random.Generator, conic: bool = False) -> np.ndarray:
    """Greedy (tau = 1) or weak greedy (tau < 1, uniformly random admissible atom) selection.

    C : (P, N) correlations.  Returns indices (N,)."""
    A = np.maximum(C, 0.0) if conic else np.abs(C)
    if tau >= 1.0:
        return np.argmax(A, axis=0)
    mx = A.max(axis=0, keepdims=True)
    adm = A >= tau * mx - 1e-15
    # random admissible index: argmax of random keys restricted to admissible set
    keys = rng.random(A.shape) * adm
    return np.argmax(keys, axis=0)


def greedy(X: np.ndarray, D: np.ndarray, method: str, m_max: int, tau: float = 1.0,
           M: Optional[np.ndarray] = None, record: Sequence[int] = (), seed: int = 0,
           chunk: int = 400) -> GreedyResult:
    """Run a greedy algorithm on every column of X.

    method in {PGA, WGA, OGA, WCGA, RGA, GAFR}
      PGA  : pure greedy                        (tau forced to 1)
      WGA  : weak (pure) greedy with weakness tau
      OGA  : orthogonal greedy (= OMP)          (tau forced to 1)
      WCGA : weak Chebyshev / weak orthogonal greedy with weakness tau
      RGA  : relaxed greedy of DeVore--Temlyakov, G_m = (1-1/m) G_{m-1} + (M/m) s_m g_m,
             requires M (an upper bound for the A_1 norm of each signal)
      GAFR : greedy algorithm with free relaxation (Temlyakov), G_m = w G_{m-1} + c g_m
             with (w, c) chosen by least squares
      COGA : conic orthogonal greedy (non-negative OMP): selection by the largest *positive*
             correlation, coefficients by non-negative least squares on the support
      CGAFR: conic free relaxation: G_m = w G_{m-1} + c g_m with (w, c) >= 0 by least squares
    In the conic methods every iterate is a non-negative combination of tents, i.e. the
    aggregate landscape of a weighted diagram with at most m points.
    """
    from scipy.optimize import nnls
    method = method.upper()
    if method in ("PGA", "OGA", "RGA", "GAFR", "COGA", "CGAFR"):
        tau = 1.0
    n, N = X.shape
    P = D.shape[1]
    rng = np.random.default_rng(seed)
    errors = np.zeros((m_max + 1, N))
    supports = np.zeros((m_max, N), dtype=np.int64)
    rec = sorted(set(int(r) for r in record if 1 <= r <= m_max))
    codes_parts: Dict[int, List[sp.csr_matrix]] = {r: [] for r in rec}

    for s in range(0, N, chunk):
        F = X[:, s:s + chunk]
        Nc = F.shape[1]
        cols = np.arange(Nc)
        R = F.copy()
        G = np.zeros_like(F)
        coef = np.zeros((P, Nc))
        errors[0, s:s + Nc] = np.linalg.norm(R, axis=0)
        if method in ("OGA", "WCGA"):
            Q = np.zeros((m_max, n, Nc))
        Mc = None if M is None else np.asarray(M, dtype=float)[s:s + Nc]
        for k in range(1, m_max + 1):
            C = D.T @ R
            conic = method in CONIC
            idx = _select(C, tau, rng, conic)
            supports[k - 1, s:s + Nc] = idx
            g = D[:, idx]                                  # (n, Nc)
            corr = C[idx, cols]
            if conic:
                active = corr > 1e-14          # if no positive correlation, the conic step is void
            if method in ("PGA", "WGA"):
                R = R - g * corr
                coef[idx, cols] += corr
            elif method in ("OGA", "WCGA"):
                q = g.copy()
                if k > 1:
                    proj = np.einsum('kin,in->kn', Q[:k - 1], q)
                    q -= np.einsum('kin,kn->in', Q[:k - 1], proj)
                    proj = np.einsum('kin,in->kn', Q[:k - 1], q)   # re-orthogonalise
                    q -= np.einsum('kin,kn->in', Q[:k - 1], proj)
                nq = np.linalg.norm(q, axis=0)
                ok = nq > 1e-12
                q[:, ok] /= nq[ok]
                q[:, ~ok] = 0.0
                Q[k - 1] = q
                R = R - q * np.einsum('in,in->n', q, R)
            elif method == "COGA":
                for j in np.flatnonzero(active):
                    sup = supports[:k, s + j]
                    S = np.unique(sup[sup >= 0])
                    sol, _ = nnls(D[:, S], F[:, j])
                    coef[:, j] = 0.0
                    coef[S, j] = sol
                    G[:, j] = D[:, S] @ sol
                supports[k - 1, s + np.flatnonzero(~active)] = -1
                R = F - G
            elif method == "CGAFR":
                GG = np.einsum('in,in->n', G, G)
                Gg = np.einsum('in,in->n', G, g)
                fG = np.einsum('in,in->n', F, G)
                fg = np.einsum('in,in->n', F, g)
                det = GG - Gg ** 2
                good = det > 1e-10 * np.maximum(GG, 1e-300)
                w = np.ones(Nc); c = np.maximum(corr, 0.0)
                wu = np.where(good, (fG - Gg * fg) / np.where(good, det, 1), 0)
                cu = np.where(good, (GG * fg - Gg * fG) / np.where(good, det, 1), 0)
                cand = [(wu, cu), (np.zeros(Nc), np.maximum(fg, 0)),
                        (np.where(GG > 0, np.maximum(fG, 0) / np.where(GG > 0, GG, 1), 0), np.zeros(Nc)),
                        (w, c)]
                best = None
                for (ww, cc) in cand:
                    feas = (ww >= -1e-15) & (cc >= -1e-15)
                    if ww is wu:
                        feas &= good
                    val = np.linalg.norm(F - ww * G - cc * g, axis=0)
                    val = np.where(feas, val, np.inf)
                    if best is None:
                        best = (val, ww.copy(), cc.copy())
                    else:
                        upd = val < best[0]
                        best = (np.where(upd, val, best[0]), np.where(upd, ww, best[1]), np.where(upd, cc, best[2]))
                _, w, c = best
                w = np.where(active, w, 1.0); c = np.where(active, c, 0.0)
                G = np.maximum(w, 0) * G + np.maximum(c, 0) * g
                coef *= np.maximum(w, 0)
                coef[idx, cols] += np.maximum(c, 0)
                R = F - G
            elif method == "RGA":
                if Mc is None:
                    raise ValueError("RGA needs M")
                sgn = np.sign(corr)
                sgn[sgn == 0] = 1.0
                a = 1.0 / k
                G = (1 - a) * G + (a * Mc * sgn) * g
                coef *= (1 - a)
                coef[idx, cols] += a * Mc * sgn
                R = F - G
            elif method == "GAFR":
                GG = np.einsum('in,in->n', G, G)
                Gg = np.einsum('in,in->n', G, g)
                fG = np.einsum('in,in->n', F, G)
                fg = np.einsum('in,in->n', F, g)
                det = GG - Gg ** 2
                good = det > 1e-10 * np.maximum(GG, 1e-300)
                # degenerate case (G = 0 or g parallel to G): keep G and add the projection on g
                w = np.ones(Nc)
                c = corr.copy()
                w[good] = (fG[good] - Gg[good] * fg[good]) / det[good]
                c[good] = (GG[good] * fg[good] - Gg[good] * fG[good]) / det[good]
                G = w * G + c * g
                coef *= w
                coef[idx, cols] += c
                R = F - G
            else:
                raise ValueError(method)
            errors[k, s:s + Nc] = np.linalg.norm(R, axis=0)
            if k in codes_parts:
                if method in ("OGA", "WCGA"):
                    cm = np.zeros((P, Nc))
                    for j in range(Nc):
                        S = np.unique(supports[:k, s + j])
                        sol, *_ = np.linalg.lstsq(D[:, S], F[:, j], rcond=None)
                        cm[S, j] = sol
                    codes_parts[k].append(sp.csr_matrix(cm.T))
                else:
                    codes_parts[k].append(sp.csr_matrix(coef.T.copy()))
    codes = {r: sp.vstack(codes_parts[r]).tocsr() for r in rec}
    return GreedyResult(errors, codes, supports)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def snap_error(dgm: np.ndarray, grid: np.ndarray, eta: float, T: float) -> float:
    """delta = ||L_D - L_{D_eta}|| where D_eta snaps every bar to the eta-lattice (discrete norm)."""
    if len(dgm) == 0:
        return 0.0
    nodes = np.arange(0.0, T + 1e-12, eta)
    snap = lambda x: nodes[np.clip(np.rint(x / eta).astype(int), 0, len(nodes) - 1)]
    Ds = np.column_stack([snap(dgm[:, 0]), snap(dgm[:, 1])])
    Ds = Ds[Ds[:, 1] > Ds[:, 0]]
    dt = grid[1] - grid[0]
    return float(np.sqrt(dt) * np.linalg.norm(aggregate_landscape(dgm, grid) - aggregate_landscape(Ds, grid)))


def snapped_A1(dgm: np.ndarray, grid: np.ndarray, eta: float, T: float) -> float:
    nodes = np.arange(0.0, T + 1e-12, eta)
    snap = lambda x: nodes[np.clip(np.rint(x / eta).astype(int), 0, len(nodes) - 1)]
    Ds = np.column_stack([snap(dgm[:, 0]), snap(dgm[:, 1])]) if len(dgm) else np.empty((0, 2))
    Ds = Ds[Ds[:, 1] > Ds[:, 0]]
    return A1_bound(Ds, grid)
