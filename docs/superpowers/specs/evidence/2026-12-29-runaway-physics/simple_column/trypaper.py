import numpy as np
import tryunits_f as u
from try_ import *
pl=Planet.earth()._replace(g0=9.8,t_ref=273.16,latent_ref=2.5e6)
def pp(dry,**k): return Params(pl,G,611.66,dry,1.,1.,4.)._replace(**k)
for dry in (1e4,3e3,1e3,62.1): print(dry,[float(x) for x in u.threshold(pp(dry),Config(240))],"hot 420/500 K",olr(np.array([420.,500.]),pp(dry),Config(240)),flush=True)
print("rh .6",u.threshold(pp(1e4,humidity=.6),Config(240)),u.threshold(pp(62.1,humidity=.6),Config(240)))
print("paper states",olr(np.array([279.89]),pp(62.1),Config(240)),olr(np.array([306.29]),pp(1e4),Config(240)),"steam",olr(np.array([300.,420.]),pp(.1),Config(240)))
print("rounding",[[float(x) for x in u.threshold(pp(1e4,rounding=r),Config(240))] for r in (1.,2.,8.)])
