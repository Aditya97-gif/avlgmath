import pandas as pd
import numpy as np
def nfd(X,Y):
    result = np.array()
    xc = X.copy()
    x = len(X)
    y = len(Y)
    for i in range (0,y):
        result.append(xc[1]-xc[0])
        xc.transform(xc[i+1]-xc[i])
    return result
def nfdfrom_csv(path):
    df = pd.read_csv(path)
    X = np.array(df['x'])
    Y = np.array(df['y'])
    result = np.array()
    xc = X.copy()
    x = len(X)
    y = len(Y)
    for i in range (0,y):
        result.append(xc[1]-xc[0])
        xc.transform(xc[i+1]-xc[i])
    return result
def nbd(X,Y):
    pass
def matrixmul(A,B):
    pass
def nbdfrom_csv(path):
    df = pd.read_csv(path)
    X = np.array(df['x'])
    Y = np.array(df['y'])
    result = np.array()
    xc = X.copy()
    x = len(X)
    y = len(Y)
    for i in range (0,y):
        result.append(xc[1]-xc[0])
        xc.transform(xc[i+1]-xc[i])
    return result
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



