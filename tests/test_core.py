import pytest
import numpy as np
from avlgmath import (
    nfd, nfd_interpolate, nfdfrom_csv, nbd, nbd_interpolate, nbdfrom_csv,
    lagrangian, ploytrap, polysim,
    matrixmul, rankm, eigenval, jacobi_iter, depvec
)


class TestInterpolation:
    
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
        assert y_interp == pytest.approx(3.25)

    @pytest.mark.parametrize("table", [nfd, nbd])
    def test_difference_layout(self, table):
        expected = [[1, 1, 2, 0], [2, 3, 2, 0], [5, 5, 0, 0], [10, 0, 0, 0]]
        np.testing.assert_array_equal(table(range(4), [1, 2, 5, 10]), expected)

    @pytest.mark.parametrize("load", [nfdfrom_csv, nbdfrom_csv])
    def test_csv(self, load, tmp_path):
        path = tmp_path / "points.csv"
        path.write_text("y,other,x\n1,a,0\n2,b,1\n5,c,2\n")
        np.testing.assert_array_equal(load(path), [[1, 1, 2], [2, 3, 0], [5, 0, 0]])

    @pytest.mark.parametrize("interpolate", [nfd_interpolate, nbd_interpolate])
    def test_newton_queries(self, interpolate):
        X = np.array([5., 3., 1., -1.])
        Y = X**3 - 2*X + 1
        original = Y.copy()
        points = np.array([0., 1., 1.5, 3.5, 5.])
        np.testing.assert_allclose(interpolate(X, Y, points), points**3 - 2*points + 1)
        np.testing.assert_array_equal(Y, original)
        assert interpolate(X, Y, 2.).shape == ()

    @pytest.mark.parametrize("interpolate", [nfd_interpolate, nbd_interpolate])
    @pytest.mark.parametrize("X,Y", [([1], [2]), ([1, 1], [2, 3]), ([0, 1], [0])])
    def test_invalid_newton_samples(self, interpolate, X, Y):
        with pytest.raises(ValueError):
            interpolate(X, Y, 1.5)
    
    def test_lagrangian_basic(self):
        """Test Lagrangian interpolation"""
        X = np.array([1, 2, 3])
        Y = np.array([2, 3, 5])
        result = lagrangian(X, Y)
        np.testing.assert_allclose(result['coefficients'], [0.5, -0.5, 2])
        np.testing.assert_allclose(result['polynomial'](X), Y)
        assert result['evaluate'](1.5) == pytest.approx(2.375)

    def test_lagrangian_irregular_points(self):
        X = np.array([3., -2., 0., 0.5])
        Y = 2*X**3 + X - 4
        result = lagrangian(X, Y)
        np.testing.assert_allclose(result['coefficients'], [2, 0, 1, -4], atol=1e-12)
        np.testing.assert_allclose(result['y_points'], 2*X**3 + X - 4)

    def test_lagrangian_repeated_points(self):
        with pytest.raises(ValueError, match="distinct"):
            lagrangian([1, 1], [1, 2])


class TestNumericalIntegration:
    """Test numerical integration methods"""
    
    def test_trapezoidal_basic(self):
        """Test trapezoidal rule"""
        coeffs = [1, 0, 1]  # x^2 + 1
        result = ploytrap(coeffs, a=0, b=2, n=100)
        assert isinstance(result, (float, np.floating))
        # Exact integral is 14/3. The trapezoidal error for x² is (b-a)h²/6.
        assert result == pytest.approx(14/3 + 2*(2/100)**2/6)
    
    def test_simpson_basic(self):
        """Test Simpson's 1/3 rule"""
        coeffs = [1, 0, 1]  # x^2 + 1
        result = polysim(coeffs, a=0, b=2, n=100)
        assert isinstance(result, (float, np.floating))
        assert result == pytest.approx(14/3)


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
        assert result['converged']
        np.testing.assert_allclose(result['solution'], np.linalg.solve(A, b), atol=1e-6)
        assert result['residual'] < 1e-6
        history = result['iterations_history']
        assert len(history) == result['num_iterations'] + 1
        np.testing.assert_allclose(history[1], [7/4, 5/3])
        assert not np.shares_memory(history[-1], result['solution'])
        np.testing.assert_array_equal(A, [[4, -1], [-1, 3]])


class TestVectorAnalysis:
    """Test vector analysis"""

    def test_list_input(self):
        assert depvec([[1, 0], [0, 1]])['rank'] == 2
    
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
