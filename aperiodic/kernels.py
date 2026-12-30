"""The compiled inner loops (rust/), where they were built.

`loops` is the module, or None: then the callers do the same in NumPy, many times slower.
APERIODIC_KERNELS=off in the environment does without it, to compare the two. The loops use all
processors; RAYON_NUM_THREADS sets another number.
"""
import os
import warnings

import numpy as np

from . import __version__

try:
    if os.environ.get("APERIODIC_KERNELS", "").lower() in ("off", "0", "no"):
        raise ImportError
    from . import _kernels as loops
    if loops.__version__ != __version__:
        warnings.warn(f"the compiled loops are of version {loops.__version__}, not {__version__}, "
                      "and left out: install Aperiodic again")
        raise ImportError
except ImportError:
    loops = None


def times(A, v):
    """A @ v for a sparse A by columns and a dense v."""
    v = np.asarray(v, float)
    if loops is None or not hasattr(A, "indices") or A.indices.dtype != np.int32 \
            or A.format != "csc":
        return A @ v
    A.sort_indices()                     # which does nothing where they are in order
    out = np.empty((v.shape[1] if v.ndim > 1 else 1, A.shape[0]))
    columns = np.ascontiguousarray(v if v.ndim > 1 else v[:, None])
    loops.times(A.data, A.indices, A.indptr, columns, out)
    return out.T if v.ndim > 1 else out[0]


def normal_equations(D, w, r):
    """D^T diag(w) D and D^T (w r)."""
    if loops is None:
        return (D * w[:, None]).T @ D, D.T @ (w * r)
    N, g = np.empty((D.shape[1],) * 2), np.empty(D.shape[1])
    loops.normal_equations(np.ascontiguousarray(D, float), np.ascontiguousarray(w, float),
                           np.ascontiguousarray(r, float), N, g)
    return N, g


def wave_sums(K, c, X, start=None, slopes=False):
    """The sums of c exp(-2 pi i K.X) at points X: (points, groups), where a group ends in the rows
    of K where the next starts; or with `slopes` the real part of the sum of all, its gradient
    and its Hessian."""
    X = np.ascontiguousarray(X, float)
    n, d = X.shape
    start = [0, len(K)] if slopes or start is None else [*start, len(K)]
    if loops is not None:
        out = np.empty((n, 1 + d + d * d if slopes else 2 * len(start) - 2))
        loops.waves(np.ascontiguousarray(K, float),
                    np.ascontiguousarray(c, complex).view(float).reshape(-1, 2),
                    start, X, out, slopes)
        if slopes:
            return out[:, 0], out[:, 1:1 + d], out[:, 1 + d:].reshape(n, d, d)
        return out.view(complex)
    parts = []
    for k in range(0, n, step := max(1, int(4e6 // max(1, len(K))))):
        E = np.exp(-2j * np.pi * (X[k:k + step] @ K.T)) * c
        if slopes:
            parts.append((E.real.sum(1), 2 * np.pi * E.imag @ K,
                          -4 * np.pi**2 * np.einsum("nh,ha,hb->nab", E.real, K, K, optimize=True)))
        else:
            parts.append((np.add.reduceat(E, start[:-1], axis=1),))
    out = [np.concatenate(v) for v in zip(*parts)]
    return tuple(out) if slopes else out[0]
