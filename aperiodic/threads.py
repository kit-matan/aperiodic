"""Imported before NumPy by the programs (__main__.py, app.py): BLAS on one processor. The matrices
are many and small, and its threads only wait for each other; the compiled loops have their own."""
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ.setdefault(name, "1")
