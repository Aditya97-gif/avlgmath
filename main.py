import pandas as pd
import numpy as np
import sympy as sp

def nfd(X, Y):
    X = np.asarray(X)
    Y = np.asarray(Y)
    n = len(Y)
    table = np.zeros((n, n))
    
    # First column is Y values
    table[:, 0] = Y
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = table[i+1, j-1] - table[i, j-1]
    
    return table


def nfd_interpolate(X, Y, x):
    
    X = np.asarray(X)
    Y = np.asarray(Y)
    table = nfd(X, Y)
    h = X[1] - X[0] 
    p = (x - X[0]) / h
    
    result = table[0, 0]
    for j in range(1, len(Y)):
        coeff = 1
        for k in range(j):
            coeff *= (p - k) / (k + 1)
        result += coeff * table[0, j]
    
    return np.asarray(result)


def nfdfrom_csv(path):
    df = pd.read_csv(path)
    X = np.array(df['x'])
    Y = np.array(df['y'])
    return nfd(X, Y)


def nbd(X, Y):
    X = np.asarray(X)
    Y = np.asarray(Y)
    n = len(Y)
    table = np.zeros((n, n))
    
   
    table[:, 0] = Y
    
    
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = table[i+1, j-1] - table[i, j-1]
    
    return table


def nbd_interpolate(X, Y, x):
    X = np.asarray(X)
    Y = np.asarray(Y)
    table = nbd(X, Y)
    n = len(Y)
    h = X[1] - X[0]  
    p = (x - X[n-1]) / h  
    
    result = table[n-1, 0]
    for j in range(1, n):
        
        coeff = 1
        for k in range(j):
            coeff *= (p + k) / (k + 1)
        result += coeff * table[n-1-j, j]
    
    return np.asarray(result)


def nbdfrom_csv(path):
    df = pd.read_csv(path)
    X = np.array(df['x'])
    Y = np.array(df['y'])
    n = len(Y)
    table = [[0 for _ in range(n)] for _ in range(n)]
    
    
    for i in range(n):
        table[i][0] = Y[i]
    
    
    for j in range(1, n):
        for i in range(n - j):
            table[i][j] = table[i+1][j-1] - table[i][j-1]
    
    return table



def matrixmul(A, B):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Both inputs must be 2D matrices")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"Incompatible dimensions: A is {A.shape} and B is {B.shape}")
    
    return np.dot(A, B)


def diagonalmul(A, diagonal=None):
    A = np.asarray(A, dtype=np.float64)
    
    if A.ndim != 2:
        raise ValueError("Input matrix A must be 2D")
    
    m, n = A.shape
    
    if diagonal is None:
        # Extract diagonal of A
        diag_elem = np.diag(A)
        result = A * diag_elem[:, np.newaxis]  # Multiply each row by diagonal element
        method = "Extract diagonal and multiply rows by diagonal elements"
        
    elif np.isscalar(diagonal):
        # Scalar multiplication
        result = A * diagonal
        diag_elem = np.full(m, diagonal)
        method = f"Scalar multiplication by {diagonal}"
        
    else:
        # Diagonal matrix multiplication: A @ D where D is diagonal
        diagonal = np.asarray(diagonal, dtype=np.float64)
        
        if diagonal.ndim != 1:
            raise ValueError("Diagonal must be 1D array")
        if len(diagonal) != n:
            raise ValueError(f"Diagonal length {len(diagonal)} must match matrix columns {n}")
        
        # Efficient: multiply each column by corresponding diagonal element
        result = A * diagonal[np.newaxis, :]  # Multiply each column by diagonal element
        diag_elem = diagonal
        method = "Multiply columns by diagonal elements (A @ diag(d))"
    
    return {
        'result': result,
        'method': method,
        'diagonal_elements': diag_elem,
        'original_shape': A.shape,
        'result_shape': result.shape
    }


def lagrangian(X, Y):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    
    if len(X) != len(Y):
        raise ValueError(f"X and Y must have same length, got {len(X)} and {len(Y)}")
    if len(X) < 2:
        raise ValueError("Need at least 2 points for interpolation")
    if len(np.unique(X)) != len(X):
        raise ValueError("X values must be distinct (no duplicates)")
    
    n = len(X)
    
    # Build polynomial using Lagrangian basis functions
    # L_i(x) = ∏(x - x_j)/(x_i - x_j) for j≠i
    # P(x) = Σ y_i * L_i(x)
    
    coeffs = np.zeros(n)
    
    for i in range(n):
        # Build basis polynomial L_i(x)
        L_i = np.poly1d([1])  # Start with 1
        
        for j in range(n):
            if i != j:
                # Multiply by (x - x_j) / (x_i - x_j)
                factor = np.poly1d([1, -X[j]]) / (X[i] - X[j])
                L_i = L_i * factor
        
        # Add y_i * L_i(x) to total polynomial
        if i == 0:
            poly = Y[i] * L_i
        else:
            poly = poly + Y[i] * L_i
    
    # Return polynomial object and coefficients
    return {
        'type': 'Lagrangian Interpolation',
        'polynomial': poly,
        'coefficients': poly.coefficients,
        'degree': n - 1,
        'x_points': X,
        'y_points': Y,
        'evaluate': lambda x: float(poly(x))  # Function to evaluate at any point
    }

def rankm(A):
    A = np.asarray(A, dtype=np.float64)
    
    if A.ndim != 2:
        raise ValueError("Input must be a 2D matrix")
    return np.linalg.matrix_rank(A)


def eigenval(A):
    A = np.asarray(A, dtype=np.complex128)
    
    if A.ndim != 2:
        raise ValueError("Input must be a 2D matrix")
    
    m, n = A.shape
    
    if m == n:
        eigenvalues = np.linalg.eigvals(A)
        return {'type': 'eigenvalues', 'values': eigenvalues}
    else:
        singular_values = np.linalg.svd(A, compute_uv=False)
        return {'type': 'singular_values', 'values': singular_values}


def eigenvec(A):
    A = np.asarray(A, dtype=np.complex128)
    
    if A.ndim != 2:
        raise ValueError("Input must be a 2D matrix")
    
    m, n = A.shape
    
    if m == n:
        eigenvalues, eigenvectors = np.linalg.eig(A)
    
        for i in range(eigenvectors.shape[1]):
            col = eigenvectors[:, i]
            for val in col:
                if np.abs(val) > 1e-10:
                    if np.real(val) < 0:
                        eigenvectors[:, i] *= -1
                    break
        
        idx = np.argsort(np.abs(eigenvalues))[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        return {
            'type': 'eigendecomposition',
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors
        }
    else:
        U, singular_values, Vt = np.linalg.svd(A, full_matrices=True)
        for i in range(U.shape[1]):
            col = U[:, i]
            for val in col:
                if np.abs(val) > 1e-10:
                    if np.real(val) < 0:
                        U[:, i] *= -1
                    break
        
        for i in range(Vt.shape[0]):
            row = Vt[i, :]
            for val in row:
                if np.abs(val) > 1e-10:
                    if np.real(val) < 0:
                        Vt[i, :] *= -1
                    break
        
        return {
            'type': 'svd',
            'singular_values': singular_values,
            'U': U,  
            'V': Vt.T 
        }
    

def ploytrap(coefficients, a, b, n=100):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    
    if len(coefficients) == 0:
        raise ValueError("Coefficients array cannot be empty")
    if a >= b:
        raise ValueError(f"Lower limit {a} must be less than upper limit {b}")
    if n < 1:
        raise ValueError("Number of intervals must be >= 1")
    poly = np.poly1d(coefficients[::-1])  
    
   
    h = (b - a) / n
    
    
    x = np.linspace(a, b, n + 1)
    
   
    y = poly(x)
    integral = h * (y[0] + y[-1]) / 2 + h * np.sum(y[1:-1])
    
    return integral


def polysim(coefficients, a, b, n=100):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    
    if len(coefficients) == 0:
        raise ValueError("Coefficients array cannot be empty")
    if a >= b:
        raise ValueError(f"Lower limit {a} must be less than upper limit {b}")
    if n < 2:
        raise ValueError("Number of intervals must be >= 2")
    if n % 2 != 0:
        n = n + 1
    
    # Create polynomial object for efficient evaluation
    poly = np.poly1d(coefficients[::-1])  # poly1d expects highest degree first
    
    # Calculate step size
    h = (b - a) / n
    
    # Generate x values
    x = np.linspace(a, b, n + 1)
    
    # Evaluate polynomial at all x values
    y = poly(x)
    
    # Simpson's 1/3 rule: (h/3) * [f(x0) + 4*sum(odd indices) + 2*sum(even indices) + f(xn)]
    # Odd indices have coefficient 4, even indices (except first and last) have coefficient 2
    integral = h / 3 * (y[0] + y[-1] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]))
    
    return integral


def polysim_e(coefficients, a, b, n=100):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    
    if len(coefficients) == 0:
        raise ValueError("Coefficients array cannot be empty")
    if a >= b:
        raise ValueError(f"Lower limit {a} must be less than upper limit {b}")
    if n < 2:
        raise ValueError("Number of intervals must be >= 2")
    
    # Ensure n is even
    if n % 2 != 0:
        n = n + 1
    
    # Create polynomial object
    poly = np.poly1d(coefficients[::-1])
    
    # Calculate fourth derivative
    poly_deriv4 = poly.deriv(4)  # Fourth derivative
    
    # Find maximum of |fourth derivative| in [a, b]
    # Evaluate at many points to find approximate maximum
    x_test = np.linspace(a, b, max(1000, n * 10))
    fourth_deriv_values = np.abs(poly_deriv4(x_test))
    max_fourth_deriv = np.max(fourth_deriv_values)
    
    # Error bound formula: E = -((b-a)⁵ / (180n⁴)) * f⁽⁴⁾(ξ)
    # We use max|f⁽⁴⁾(ξ)| to get the error bound
    error_bound = abs((b - a)**5 / (180 * n**4) * max_fourth_deriv)
    
    return {
        'error_bound': error_bound,
        'max_fourth_derivative': max_fourth_deriv,
        'formula': f'E = -((b-a)⁵ / (180n⁴)) * f⁽⁴⁾(ξ) = -({(b-a)**5:.6f} / {180*n**4}) * {max_fourth_deriv:.6f}'
    }


def polytrap_e(coefficients, a, b, n=100):
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if len(coefficients) == 0:
        raise ValueError("Coefficients array cannot be empty")
    if a >= b:
        raise ValueError(f"Lower limit {a} must be less than upper limit {b}")
    if n < 1:
        raise ValueError("Number of intervals must be >= 1")
    
   
    poly = np.poly1d(coefficients[::-1])
    
    # Calculate second derivative
    poly_deriv2 = poly.deriv(2)  # Second derivative
    
    # Find maximum of |second derivative| in [a, b]
    # Evaluate at many points to find approximate maximum
    x_test = np.linspace(a, b, max(1000, n * 10))
    second_deriv_values = np.abs(poly_deriv2(x_test))
    max_second_deriv = np.max(second_deriv_values)
    
    # Error bound formula: E = -((b-a)³ / (12n²)) * f''(ξ)
    # We use max|f''(ξ)| to get the error bound
    error_bound = abs((b - a)**3 / (12 * n**2) * max_second_deriv)
    
    return {
        'error_bound': error_bound,
        'max_second_derivative': max_second_deriv,
        'formula': f'E = -((b-a)³ / (12n²)) * f"(ξ) = -({(b-a)**3:.6f} / {12*n**2}) * {max_second_deriv:.6f}'
    }


def taylorfor1():
    pass
def taylorfor2():
    pass
def poly2maxmin():
    pass


def Lde(p_coeffs, q_coeffs, y0=0):
    p_coeffs = np.asarray(p_coeffs, dtype=np.float64)
    q_coeffs = np.asarray(q_coeffs, dtype=np.float64)
    
    if len(p_coeffs) == 0 or len(q_coeffs) == 0:
        raise ValueError("Coefficient arrays cannot be empty")
    
    # Define symbolic variable
    x = sp.Symbol('x')
    
    # Create polynomial objects
    p_poly = np.poly1d(p_coeffs[::-1])
    q_poly = np.poly1d(q_coeffs[::-1])
    
    # Convert to sympy expressions
    p_expr = sp.Poly(p_coeffs[::-1], x).as_expr()
    q_expr = sp.Poly(q_coeffs[::-1], x).as_expr()
    
    # Calculate integrating factor: μ(x) = e^(∫p(x)dx)
    p_integral = sp.integrate(p_expr, x)
    integrating_factor = sp.exp(p_integral)
    
    # Solution formula: y = (1/μ(x)) * ∫[μ(x)*q(x)]dx + C*e^(-∫p(x)dx)
    # Compute ∫[μ(x)*q(x)]dx
    integrand = integrating_factor * q_expr
    integral_result = sp.integrate(integrand, x)
    
    # General solution
    C = sp.Symbol('C')
    y_general = (integral_result + C) / integrating_factor
    
    # Apply initial condition: y(0) = y0
    y_at_0 = y_general.subs(x, 0)
    C_value = sp.solve(y_at_0 - y0, C)
    
    if C_value:
        C_value = C_value[0]
        y_particular = y_general.subs(C, C_value)
    else:
        y_particular = y_general.subs(C, 0)
    
    return {
        'type': 'Linear ODE Solution',
        'equation': 'dy/dx + p(x)*y = q(x)',
        'p(x)': str(p_expr),
        'q(x)': str(q_expr),
        'integrating_factor': str(integrating_factor),
        'general_solution': str(y_general),
        'particular_solution': str(y_particular),
        'initial_condition': f'y(0) = {y0}'
    }


def depvec(vectors):
    s = np.asarray(vectors, dtype=np.float64)
    
    if vectors.ndim == 1:
        raise ValueError("Input must be 2D array (multiple vectors) or list of vectors")
    if vectors.ndim != 2:
        raise ValueError("Input must be a 2D array")
    
    num_vectors = vectors.shape[0]
    vector_dim = vectors.shape[1]
    
    # Calculate rank using efficient SVD-based method
    rank = np.linalg.matrix_rank(vectors)
    
    # Vectors are linearly dependent if rank < num_vectors
    # Vectors are linearly independent if rank == num_vectors
    is_dependent = 1 if rank < num_vectors else 0
    
    explanation = (
        f"Linearly dependent (rank {rank} < {num_vectors} vectors)" 
        if is_dependent else 
        f"Linearly independent (rank {rank} = {num_vectors} vectors)"
    )
    
    return {
        'dependent': is_dependent,
        'rank': rank,
        'num_vectors': num_vectors,
        'vector_dimension': vector_dim,
        'explanation': explanation
    }


def jacobi_iter(A, b, n=10, x0=None, tolerance=1e-6):
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    
    # Validate inputs
    if A.ndim != 2:
        raise ValueError("Coefficient matrix A must be 2D")
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square")
    if A.shape[0] != len(b):
        raise ValueError(f"Dimension mismatch: A is {A.shape} but b has length {len(b)}")
    
    m = A.shape[0]
    
    # Check for zero diagonal elements
    if np.any(np.abs(np.diag(A)) < 1e-10):
        raise ValueError("Matrix has zero diagonal elements - Jacobi method may not converge")
    
    # Initialize solution
    if x0 is None:
        x = np.zeros(m)
    else:
        x = np.asarray(x0, dtype=np.float64)
    
    # Extract diagonal, lower and upper parts for efficiency
    D = np.diag(np.diag(A))  # Diagonal
    L_U = A - D  # Lower + Upper parts
    D_inv = 1.0 / np.diag(A)  # Inverse of diagonal elements
    
    # Storage for iteration history
    iterations = [x.copy()]
    
    # Jacobi iteration
    for iteration in range(n):
        x_new = (b - L_U @ x) * D_inv
        
        # Check convergence
        error = np.linalg.norm(x_new - x)
        iterations.append(x_new.copy())
        
        if error < tolerance:
            x = x_new
            converged = True
            break
        
        x = x_new
    else:
        converged = False
    
    # Calculate final residual
    residual = np.linalg.norm(A @ x - b)
    
    return {
        'solution': x,
        'iterations_history': iterations,
        'converged': converged,
        'num_iterations': len(iterations) - 1,
        'residual': residual,
        'method': 'Jacobi Iteration'
    }



