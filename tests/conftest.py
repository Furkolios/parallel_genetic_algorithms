"""Test setup: one BLAS thread, like the workers and the runner (D-019), so local and remote numerics match."""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
