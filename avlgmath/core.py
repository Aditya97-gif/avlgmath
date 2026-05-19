import pandas as pd
import numpy as np
import sympy as sp
import math

def nfd(X, Y):
    X = np.asarray(X)
    Y = np.asarray(Y)
    n = len(Y)
    table = np.zeros((n, n))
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
    return nbd(X, Y)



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
        diag_elem = np.diag(A)
        result = A * diag_elem[:, np.newaxis]
        method = "Extract diagonal and multiply rows by diagonal elements"
        
    elif np.isscalar(diagonal):
        result = A * diagonal
        diag_elem = np.full(m, diagonal)
        method = f"Scalar multiplication by {diagonal}"
        
    else:
        diagonal = np.asarray(diagonal, dtype=np.float64)
        
        if diagonal.ndim != 1:
            raise ValueError("Diagonal must be 1D array")
        if len(diagonal) != n:
            raise ValueError(f"Diagonal length {len(diagonal)} must match matrix columns {n}")
        
        
        result = A * diagonal[np.newaxis, :]  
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
    
    coeffs = np.zeros(n)
    
    for i in range(n):
        L_i = np.poly1d([1])
        
        for j in range(n):
            if i != j:
                factor = np.poly1d([1, -X[j]]) / (X[i] - X[j])
                L_i = L_i * factor
        
        if i == 0:
            poly = Y[i] * L_i
        else:
            poly = poly + Y[i] * L_i
    
    
    return {
        'type': 'Lagrangian Interpolation',
        'polynomial': poly,
        'coefficients': poly.coefficients,
        'degree': n - 1,
        'x_points': X,
        'y_points': Y,
        'evaluate': lambda x: float(poly(x)) 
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
    
   
    poly = np.poly1d(coefficients[::-1]) 
    
   
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = poly(x)
    
    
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
    
    
    if n % 2 != 0:
        n = n + 1
    
    
    poly = np.poly1d(coefficients[::-1])
    
    
    poly_deriv4 = poly.deriv(4)  
    
    
    x_test = np.linspace(a, b, max(1000, n * 10))
    fourth_deriv_values = np.abs(poly_deriv4(x_test))
    max_fourth_deriv = np.max(fourth_deriv_values)
    
    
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
    
    poly_deriv2 = poly.deriv(2)  
    x_test = np.linspace(a, b, max(1000, n * 10))
    second_deriv_values = np.abs(poly_deriv2(x_test))
    max_second_deriv = np.max(second_deriv_values)
    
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

def Lde(p_coeffs, q_coeffs, y0=0):
    p_coeffs = np.asarray(p_coeffs, dtype=np.float64)
    q_coeffs = np.asarray(q_coeffs, dtype=np.float64)
    
    if len(p_coeffs) == 0 or len(q_coeffs) == 0:
        raise ValueError("Coefficient arrays cannot be empty")
    
    
    x = sp.Symbol('x')
    
    
    p_poly = np.poly1d(p_coeffs[::-1])
    q_poly = np.poly1d(q_coeffs[::-1])
    
    
    p_expr = sp.Poly(p_coeffs[::-1], x).as_expr()
    q_expr = sp.Poly(q_coeffs[::-1], x).as_expr()
    
   
    p_integral = sp.integrate(p_expr, x)
    integrating_factor = sp.exp(p_integral)
    
    
    integrand = integrating_factor * q_expr
    integral_result = sp.integrate(integrand, x)
    
    
    C = sp.Symbol('C')
    y_general = (integral_result + C) / integrating_factor
    
    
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
    
   
    rank = np.linalg.matrix_rank(vectors)
    
    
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
    
    
    if A.ndim != 2:
        raise ValueError("Coefficient matrix A must be 2D")
    if A.shape[0] != A.shape[1]:
        raise ValueError("Coefficient matrix A must be square")
    if A.shape[0] != len(b):
        raise ValueError(f"Dimension mismatch: A is {A.shape} but b has length {len(b)}")
    
    m = A.shape[0]
    
    
    if np.any(np.abs(np.diag(A)) < 1e-10):
        raise ValueError("Matrix has zero diagonal elements - Jacobi method may not converge")
    
    
    if x0 is None:
        x = np.zeros(m)
    else:
        x = np.asarray(x0, dtype=np.float64)
    
   
    D = np.diag(np.diag(A))  
    L_U = A - D 
    D_inv = 1.0 / np.diag(A) 
    
   
    iterations = [x.copy()]
    
   
    for iteration in range(n):
        x_new = (b - L_U @ x) * D_inv
        error = np.linalg.norm(x_new - x)
        iterations.append(x_new.copy())
        
        if error < tolerance:
            x = x_new
            converged = True
            break
        
        x = x_new
    else:
        converged = False
    
    
    residual = np.linalg.norm(A @ x - b)
    
    return {
        'solution': x,
        'iterations_history': iterations,
        'converged': converged,
        'num_iterations': len(iterations) - 1,
        'residual': residual,
        'method': 'Jacobi Iteration'
    }


def taylor_1var(f_expr, x0, n, x_eval=None):
    """
    Taylor series expansion for single variable function.
    
    Approximates f(x) around point x0 using Taylor polynomial of degree n.
    f(x) ≈ f(x0) + f'(x0)(x-x0) + f''(x0)(x-x0)²/2! + ... + f^(n)(x0)(x-x0)^n/n!
    
    Parameters:
    -----------
    f_expr : str or sympy expression
        Function expression as string (e.g., "x**2 + sin(x)") or sympy expression
    x0 : float
        Point around which to expand
    n : int
        Degree of Taylor polynomial
    x_eval : float, optional
        Point at which to evaluate Taylor polynomial. If None, returns symbolic form
    
    Returns:
    --------
    dict with keys:
        'series': sympy expression for Taylor polynomial
        'value': float, value of Taylor approximation at x_eval (if provided)
        'actual_value': float, actual function value at x_eval (if provided)
        'error': float, approximation error (if x_eval provided)
        'center': float, expansion point x0
        'degree': int, degree of polynomial
        'terms': list of symbolic terms in the series
    """
    x = sp.Symbol('x')
    
    # Parse function expression
    if isinstance(f_expr, str):
        f = sp.sympify(f_expr)
    else:
        f = f_expr
    
    # Compute Taylor series
    taylor_series = f.series(x, x0, n + 1).removeO()
    
    # Extract individual terms
    if taylor_series.is_Add:
        terms = list(taylor_series.as_ordered_terms())
    else:
        terms = [taylor_series]
    
    result = {
        'series': taylor_series,
        'center': x0,
        'degree': n,
        'terms': terms,
        'method': 'Taylor Series (1 Variable)'
    }
    
    # Evaluate if requested
    if x_eval is not None:
        taylor_value = float(taylor_series.subs(x, x_eval))
        actual_value = float(f.subs(x, x_eval))
        error = abs(taylor_value - actual_value)
        
        result['value'] = taylor_value
        result['actual_value'] = actual_value
        result['error'] = error
    
    return result


def taylor_2var(f_expr, x0, y0, n, x_eval=None, y_eval=None):
    """
    Taylor series expansion for two-variable function.
    
    Approximates f(x,y) around point (x0, y0) using Taylor polynomial of degree n.
    f(x,y) ≈ f(x0,y0) + fx(x0,y0)(x-x0) + fy(x0,y0)(y-y0) 
             + fxx(x0,y0)(x-x0)²/2 + 2fxy(x0,y0)(x-x0)(y-y0)/2 
             + fyy(x0,y0)(y-y0)²/2 + ...
    
    Parameters:
    -----------
    f_expr : str or sympy expression
        Function expression as string (e.g., "x**2 + y**2 + x*y") or sympy expression
    x0 : float
        Center point x-coordinate
    y0 : float
        Center point y-coordinate
    n : int
        Degree of Taylor polynomial
    x_eval : float, optional
        Point at which to evaluate Taylor polynomial (x-coordinate)
    y_eval : float, optional
        Point at which to evaluate Taylor polynomial (y-coordinate)
    
    Returns:
    --------
    dict with keys:
        'series': sympy expression for Taylor polynomial
        'value': float, value of Taylor approximation at (x_eval, y_eval) (if provided)
        'actual_value': float, actual function value (if provided)
        'error': float, approximation error (if evaluation points provided)
        'center': tuple, expansion point (x0, y0)
        'degree': int, degree of polynomial
        'terms': list of symbolic terms with degrees
        'partial_derivatives': dict of computed partial derivatives
    """
    x, y = sp.symbols('x y')
    
    # Parse function expression
    if isinstance(f_expr, str):
        f = sp.sympify(f_expr)
    else:
        f = f_expr
    
    # Build Taylor series manually for 2 variables
    taylor_series = 0
    partial_derivs = {}
    term_list = []
    
    # Generate all partial derivatives up to degree n
    for total_degree in range(n + 1):
        for i in range(total_degree + 1):
            j = total_degree - i
            if i + j <= n:
                # Compute partial derivative ∂^i ∂^j f / ∂x^i ∂y^j
                deriv = sp.diff(f, x, i, y, j)
                deriv_at_center = deriv.subs([(x, x0), (y, y0)])
                
                # Compute factorial term
                factorial = math.factorial(i) * math.factorial(j)
                
                # Build term: (1/(i!j!)) * f_ij(x0,y0) * (x-x0)^i * (y-y0)^j
                term = (deriv_at_center / factorial) * (x - x0)**i * (y - y0)**j
                taylor_series += term
                
                # Store for reference
                partial_derivs[f'f_{"x"*i}{"y"*j}'] = float(deriv_at_center)
                if i + j > 0:
                    term_list.append({
                        'expression': term,
                        'degree': (i, j),
                        'coefficient': float(deriv_at_center / factorial)
                    })
    
    taylor_series = sp.simplify(taylor_series)
    
    result = {
        'series': taylor_series,
        'center': (x0, y0),
        'degree': n,
        'terms': term_list,
        'partial_derivatives': partial_derivs,
        'method': 'Taylor Series (2 Variables)'
    }
    
    # Evaluate if requested
    if x_eval is not None and y_eval is not None:
        taylor_value = float(taylor_series.subs([(x, x_eval), (y, y_eval)]))
        actual_value = float(f.subs([(x, x_eval), (y, y_eval)]))
        error = abs(taylor_value - actual_value)
        
        result['value'] = taylor_value
        result['actual_value'] = actual_value
        result['error'] = error
    
    return result
