"""CosChaos: Wiener chaos solver for stochastic differential equations driven by fractional Brownian motion."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # small dense matrices: threads only hurt

from .noise import gram, Driver, gauss_int  # noqa: F401
from .solver import ExpDrift, StraightSolver, NotIntegrable  # noqa: F401
__version__ = "2.0.0"
