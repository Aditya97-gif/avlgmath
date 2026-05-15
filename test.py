import numpy as np
import pandas as pd
from main import nfd, nfd_interpolate, nfdfrom_csv, nbd
X = [1,2,3,4,5]
Y = [2,3,4,5,6]
print(nfd(X,Y))
print(nfd_interpolate(X,Y,2.5))