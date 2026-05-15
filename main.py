import pandas as pd
import numpy as np

def nfd(X, Y):
    X = np.asarray(X)
    Y = np.asarray(Y)
    n = len(Y)
    table = np.zeros((n, n))
    
    # First column is Y values
    table[:, 0] = Y
    
    # Calculate differences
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
    
    # First column is Y values
    table[:, 0] = Y
    
    # Calculate differences
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = table[i+1, j-1] - table[i, j-1]
    
    return table


def nbd_interpolate(X, Y, x):
    X = np.asarray(X)
    Y = np.asarray(Y)
    table = nbd(X, Y)
    n = len(Y)
    h = X[1] - X[0]  # step size
    p = (x - X[n-1]) / h  # distance from last point
    
    result = table[n-1, 0]
    for j in range(1, n):
        # Calculate coefficient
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
    
    # First column is Y values
    for i in range(n):
        table[i][0] = Y[i]
    
    # Calculate differences
    for j in range(1, n):
        for i in range(n - j):
            table[i][j] = table[i+1][j-1] - table[i][j-1]
    
    return table



def matrixmul(A,B):
    pass
def diagonalmul(A):
    pass
def lagrangian(X,Y):
    pass
def rankm(A):
    pass
def eigenval(A):
    pass
def eigenvec(A):
    pass
def ploytrap():
    pass
def polysim():
    pass
def polysim_e():
    pass
def polytrap_e():
    pass
def taylorfor1():
    pass
def taylorfor2():
    pass
def poly2maxmin():
    pass
def Lde():
    pass
def depvec():
    pass
def jacobi_iter():
    pass



