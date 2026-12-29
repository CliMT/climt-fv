import numpy as np
from try_ import *
def threshold(P,c,between=(260.,360.)):
    lo,hi=between
    for _ in range(5):
        T=np.linspace(lo,hi,21); o=olr(T,P,c); i=int(np.argmax(o))
        if i in (0,20): return "edge",T[i],o[i]
        lo,hi=T[i-1],T[i+1]
    return T[i],o[i]
