"""
Unit tests for AVLGMath library
"""

import pytest
import numpy as np
from avlgmath import (
    nfd, nfd_interpolate, nbd, nbd_interpolate,
    lagrangian, ploytrap, polysim,
    matrixmul, rankm, eigenval, jacobi_iter, depvec
)


class TestInterpolation:
    """Test interpolation methods"""
    
    def test_nfd_table(self):
        """Test Newton forward difference table creation"""
        X = np.array([0, 1, 2, 3])
        Y = np.array([1, 2, 5, 10])
        table = nfd(X, Y)
        assert table.shape == (4, 4)
        assert table[0, 0] == 1  # First Y value
    
    def test_nfd_interpolate(self):
        """Test Newton forward difference interpolation"""
        X = np.array([0, 1, 2, 3])
        Y = np.array([1, 2, 5, 10])
        y_interp = nfd_interpolate(X, Y, 1.5)
        assert isinstance(y_interp, (float, np.ndarray))
    
    def test_lagrangian_basic(self):
        """Test Lagrangian interpolation"""
        X = np.array([1, 2, 3])
        Y = np.array([2, 3, 5])
        result = lagrangian(X, Y)
        assert 'evaluate' in result
        assert 'polynomial' in result


class TestNumericalIntegration:
    """Test numerical integration methods"""
    
    def test_trapezoidal_basic(self):
        """Test trapezoidal rule"""
        coeffs = [1, 0, 1]  # x^2 + 1
        result = ploytrap(coeffs, a=0, b=2, n=100)
        assert isinstance(result, (float, np.floating))
        # Integral of x^2+1 from 0 to 2 = 2 + 2/3 ≈ 2.667
        assert 2.5 < result < 2.8
    
    def test_simpson_basic(self):
        """Test Simpson's 1/3 rule"""
        coeffs = [1, 0, 1]  # x^2 + 1
        result = polysim(coeffs, a=0, b=2, n=100)
        assert isinstance(result, (float, np.floating))


class TestMatrixOperations:
    """Test matrix operations"""
    
    def test_matrix_multiplication(self):
        """Test matrix multiplication"""
        A = np.array([[1, 2], [3, 4]], dtype=float)
        B = np.array([[5, 6], [7, 8]], dtype=float)
        C = matrixmul(A, B)
        expected = np.array([[19, 22], [43, 50]], dtype=float)
        np.testing.assert_array_almost_equal(C, expected)
    
    def test_matrix_rank(self):
        """Test matrix rank calculation"""
        A = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9]], dtype=float)
        rank = rankm(A)
        assert rank == 1
    
    def test_eigenvalues(self):
        """Test eigenvalue calculation"""
        A = np.array([[1, 0], [0, 2]], dtype=float)
        result = eigenval(A)
        assert result['type'] == 'eigenvalues'
        assert len(result['values']) == 2


class TestLinearSystems:
    """Test linear system solving"""
    
    def test_jacobi_iteration(self):
        """Test Jacobi iteration"""
        A = np.array([[4, -1], [-1, 3]], dtype=float)
        b = np.array([7, 5], dtype=float)
        result = jacobi_iter(A, b, n=50, tolerance=1e-6)
        assert 'solution' in result
        assert 'converged' in result
        # Solution should be approximately [2, 1]
        np.testing.assert_array_almost_equal(result['solution'], [2, 1], decimal=1)


class TestVectorAnalysis:
    """Test vector analysis"""
    
    def test_dependent_vectors(self):
        """Test dependence checking"""
        # Dependent vectors
        v = np.array([[1, 2], [2, 4]])
        result = depvec(v)
        assert result['dependent'] == 1
    
    def test_independent_vectors(self):
        """Test independence checking"""
        # Independent vectors
        v = np.array([[1, 0], [0, 1]])
        result = depvec(v)
        assert result['dependent'] == 0


class TestErrorHandling:
    """Test error handling"""
    
    def test_invalid_matrix_dimensions(self):
        """Test dimension mismatch error"""
        A = np.array([[1, 2, 3]])
        B = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError):
            matrixmul(A, B)
    
    def test_invalid_jacobi_input(self):
        """Test Jacobi with invalid input"""
        A = np.array([[1, 2], [3, 4]], dtype=float)
        b = np.array([1, 2, 3], dtype=float)
        with pytest.raises(ValueError):
            jacobi_iter(A, b)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
