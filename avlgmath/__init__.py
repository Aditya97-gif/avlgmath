"""
AVLGMath - Advanced Vector & Linear Algebra / Numerical Methods Library

A high-performance Python library for advanced linear algebra, numerical
interpolation, numerical integration, matrix operations, and linear system solving.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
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
]
