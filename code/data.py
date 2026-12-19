"""Datasets and persistence diagrams (cached to ./cache/*.npz)."""
from __future__ import annotations

import gzip
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CACHE = Path(__file__).with_name("cache")
CACHE.mkdir(exist_ok=True)


# ----------------------------------------------------------------- SHAPES ---

def _circle(n, r, c, noise, rng):
    a = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)]) + rng.normal(0, noise, (n, 2))


def make_shape(label, n, rng):
    noise = rng.uniform(0.03, 0.10)
    if label == 0:                      # one circle
        return _circle(n, rng.uniform(0.6, 1.2), (0, 0), noise, rng)
    if label == 1:                      # two disjoint circles
        r1, r2 = rng.uniform(0.35, 0.7, 2)
        n1 = n // 2
        return np.vstack([_circle(n1, r1, (-0.9, 0), noise, rng), _circle(n - n1, r2, (0.9, 0), noise, rng)])
    if label == 2:                      # figure eight (two tangent loops)
        r1, r2 = rng.uniform(0.35, 0.7, 2)
        n1 = n // 2
        return np.vstack([_circle(n1, r1, (-r1, 0), noise, rng), _circle(n - n1, r2, (r2, 0), noise, rng)])
    if label == 3:                      # Gaussian blob
        s = rng.uniform(0.3, 0.6)
        return rng.normal(0, s, (n, 2))
    raise ValueError(label)


def _rips(P):
    from ripser import ripser
    d = ripser(P, maxdim=1)["dgms"]
    return d[0], d[1]


def shapes(n_per_class=100, n_points=200, seed=0):
    f = CACHE / f"shapes_{n_per_class}_{n_points}_{seed}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["H0"]), list(z["H1"]), z["y"], list(z["clouds"])
    rng = np.random.default_rng(seed)
    clouds, y = [], []
    for lab in range(4):
        for _ in range(n_per_class):
            clouds.append(make_shape(lab, n_points, rng))
            y.append(lab)
    with Pool(2) as p:
        out = p.map(_rips, clouds)
    H0 = [o[0] for o in out]
    H1 = [o[1] for o in out]
    y = np.array(y)
    np.savez(f, H0=np.array(H0, dtype=object), H1=np.array(H1, dtype=object), y=y,
             clouds=np.array(clouds, dtype=object))
    return H0, H1, y, clouds


# ---------------------------------------------------------------- ORBIT5K ---

R_VALUES = (2.5, 3.5, 4.0, 4.1, 4.3)


def _orbit(args):
    r, n, seed = args
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(), rng.uniform()
    P = np.empty((n, 2))
    for i in range(n):
        x = (x + r * y * (1 - y)) % 1.0
        y = (y + r * x * (1 - x)) % 1.0
        P[i] = (x, y)
    return _rips(P)


def orbit5k(n_per_class=200, n_points=1000, seed=0):
    f = CACHE / f"orbit_{n_per_class}_{n_points}_{seed}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["H0"]), list(z["H1"]), z["y"]
    args, y = [], []
    for lab, r in enumerate(R_VALUES):
        for i in range(n_per_class):
            args.append((r, n_points, seed * 100000 + lab * 10000 + i))
            y.append(lab)
    with Pool(2) as p:
        out = p.map(_orbit, args, chunksize=10)
    H0 = [o[0] for o in out]
    H1 = [o[1] for o in out]
    y = np.array(y)
    np.savez(f, H0=np.array(H0, dtype=object), H1=np.array(H1, dtype=object), y=y)
    return H0, H1, y


# ------------------------------------------------------------------ MNIST ---

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _mnist_diagrams(img):
    import gudhi
    im = img.reshape(28, 28)
    mask = im > 0.4
    ii, jj = np.mgrid[0:28, 0:28]
    out = []
    for (a, b) in DIRECTIONS:
        h = a * (jj - 13.5) + b * (13.5 - ii) + 14.0   # in [0.5, 27.5]
        filt = np.where(mask, h, 29.0)                 # background enters last
        cc = gudhi.CubicalComplex(top_dimensional_cells=filt)
        cc.compute_persistence()
        for dim in (0, 1):
            d = cc.persistence_intervals_in_dimension(dim)
            d = np.asarray(d, dtype=float).reshape(-1, 2)
            d[d >= 29.0] = np.inf                       # bars killed by the background are essential
            out.append(d)
    return out


def mnist(n_per_class=200, seed=0, path=None):
    f = CACHE / f"mnist_{n_per_class}_{seed}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return [list(b) for b in z["blocks"]], z["y"]
    path = path or Path(__file__).parent / "mnist.pkl.gz"  # from github.com/mnielsen/neural-networks-and-deep-learning (data/)
    tr, _, _ = pickle.load(gzip.open(path), encoding="latin1")
    X, Y = tr
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(Y == c), n_per_class, replace=False) for c in range(10)])
    with Pool(2) as p:
        out = p.map(_mnist_diagrams, list(X[idx]), chunksize=50)
    blocks = [[o[j] for o in out] for j in range(len(out[0]))]
    y = Y[idx]
    np.savez(f, blocks=np.array(blocks, dtype=object), y=y)
    return blocks, y
