import numpy as np, warnings; warnings.filterwarnings("ignore")
from try_ import *
from climt_fv.column.model import _solved,_air
pl=Planet.earth()._replace(g0=9.8,t_ref=273.16,latent_ref=2.5e6)
def pp(dry,h): return Params(pl,G,611.66,dry,h,1.,4.)
c=Config(240)
def both(T,P):
    x,_=_solved(T,P,c); a,o,d=_air(np.asarray(T,float),x,P,c); return o,d/P.dry_mass
for T in (280.,285.,300.,360.): o,d=both(np.array([T]),pp(62.1,.6)); print("60%",T,o.round(2),"held/asked",d.round(3))
for dry,h in ((62.1,.95),(62.1,.9),(62.1,.8),(62.1,.6),(1e3,.6),(3e3,.6),(1e4,.6),(1e4,.9),(1e4,1.),(62.1,1.)):
    T=np.arange(260.,420.,1.); o,d=both(T,pp(dry,h)); ok=abs(d-1)<1e-6; last=T[ok].max(); i=np.argmax(np.where(ok,o,-1)); print(dry,h,"exists to",last,"highest",o[i].round(2),"at",T[i],"peak inside" if T[i]<last else "at the END","contiguous",bool(ok[:ok.sum()].all()),flush=True)
