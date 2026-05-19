__version__ = "1.0.0"
__author__ = "Aditya456"
__email__ = "adityaprakashpathak9702@gmail.com"
__license__ = "MIT"

# Import all public functions
from avlgmath.core import (
    # Interpolation
    nfd,
    nfd_interpolate,
    nfdfrom_csv,
    nbd,
    nbd_interpolate,
    nbdfrom_csv,
    lagrangian,
    # Numerical Integration
    ploytrap,
    polytrap_e,
    polysim,
    polysim_e,
    # Matrix Operations
    matrixmul,
    diagonalmul,
    rankm,
    eigenval,
    eigenvec,
    # Linear System Solving
    jacobi_iter,
    # Vector Analysis
    depvec,
    # Differential Equations
    Lde,
    # Taylor Series
    taylor_1var,
    taylor_2var,
)

__all__ = [
    # Interpolation
    "nfd",
    "nfd_interpolate",
    "nfdfrom_csv",
    "nbd",
    "nbd_interpolate",
    "nbdfrom_csv",
    "lagrangian",
    # Numerical Integration
    "ploytrap",
    "polytrap_e",
    "polysim",
    "polysim_e",
    # Matrix Operations
    "matrixmul",
    "diagonalmul",
    "rankm",
    "eigenval",
    "eigenvec",
    # Linear System Solving
    "jacobi_iter",
    # Vector Analysis
    "depvec",
    # Differential Equations
    "Lde",
    # Taylor Series
    "taylor_1var",
    "taylor_2var",
]
