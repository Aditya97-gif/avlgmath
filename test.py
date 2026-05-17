import numpy as np
import pandas as pd
from main import nfd, nfd_interpolate, nfdfrom_csv, nbd,matrixmul,eigenvec
A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
result = eigenvec(A)
print(result)
# {
#   'type': 'svd',
#   'singular_values': array([...]),
#   'U': array(...),  # Left singular vectors (2x2)
#   'V': array(...)   # Right singular vectors (3x3)
# }