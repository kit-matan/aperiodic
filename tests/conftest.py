"""cctbx must be imported before numpy: the other order crashes the interpreter."""
try:
    import cctbx.xray  # noqa: F401
    import smtbx.refinement  # noqa: F401
except ImportError:
    pass

import functools

import numpy as np
import scipy.linalg
from scipy.optimize._lsq import trf

# cctbx brings a LAPACK of its own, with which SciPy's usual routine for singular values fails;
# the program itself never loads cctbx. The older routine works beside it.
try:
    scipy.linalg.svd(np.eye(2))
except RuntimeError:
    trf.svd = functools.partial(scipy.linalg.svd, lapack_driver="gesvd")
