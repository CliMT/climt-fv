import numpy as np, time
from climt_fv.column.model import *
from climt_fv.column.model import _solved
from climt_fv.planet import Planet
from climt_fv.grey import Grey
P=Planet.earth()._replace(g0=9.8); G=Grey(.1,1.2,5.670374e-8)
def par(dry,**k): return Params(P,G,3533.,dry,1.,1.,4.)._replace(**k)
if __name__=="__main__":
    for dry in (1e4,1e3,62.1,1.,1e-3):
        t=time.time(); T=np.arange(260.,431.,10.); x,h=_solved(T,par(dry),Config()); o=olr(T,par(dry)); i=np.argmax(o)
        print(dry,"peak",o.max().round(2),"at",T[i],"hot",o[-1].round(2),"newton",[float(np.abs(a).max().round(14)) for a in h],round(time.time()-t,2),"s",flush=True)
    for n in (120,240,480,960): print(n,olr(np.array([300.,320.]),par(1e4),Config(n)),olr(np.array([280.]),par(62.1),Config(n)))
