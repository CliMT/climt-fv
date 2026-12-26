"""Does the split step conserve E + dtau/2 C, C the work of the pressure force on the horizontal winds (W/m2)?
Then a step changes E by -dtau/2 (C after - C before). No free constant."""
import sys, numpy as np
from in_box import PLANET, PARAMS, slice_of_air, slowly
from cloud import adjust
from climt_fv import dycore
from climt_fv.dycore.config import face_mean
from climt_fv.dycore.energy import slopes
from climt_fv.dycore.motion import _pressure_force
from climt_fv.dycore.thermo import pressure_temperature
def work(a, c, col):
    lat=c.geometry; s=slopes(a,c,PLANET,col); p,_=pressure_temperature(a.mass,a.entropy,a.water,a.z[:-1]-a.z[1:],PLANET)
    fm=[face_mean(a.mass,sh) for sh in lat.shifts]
    F=_pressure_force(p,a.mass,a.z,s,fm,lat,col)
    return sum(-np.sum(m*u*f)/lat.distance for m,u,f in zip(fm,a.wind,F))*lat.weight/a.mass[0].size
def go(name, dt, n=4, tau=None, bubble=2., wet=True, T=360., cells=20, spacing=400., **kw):
    c,col,a=slice_of_air(cells,spacing,lambda z:299.-7.5e-3*z,.8 if wet else 0.,bubble=bubble,n_acoustic=n,limiter=(None,"monotone"),**kw)
    q=[]; jumps=0.
    for _ in range(round(T/dt)):
        e0,c0=dycore.totals(a,c,PLANET,col).energy,work(a,c,col)
        a,_=dycore.step(a,c,PLANET,col,dt,None if tau is None else slowly(a,tau))
        c1=work(a,c,col); q.append((dycore.totals(a,c,PLANET,col).energy-e0, -.5*dt/(n or 1)*(c1-c0)*(n is not None)))
        if tau is None and wet: a,_=adjust(a,c,PARAMS,col); jumps+=work(a,c,col)-c1
    q=np.array(q); g,p=q.sum(0)/T
    print(f"{name:26} dt {dt:.2f}: gain {g:+.3f}, predicted {p:+.3f} W/m2; per step r {np.corrcoef(q.T)[0,1]:.3f}, slope {np.polyfit(q[:,1],q[:,0],1)[0]:.2f}; C at the end {work(a,c,col):+.0f}, sum of its jumps by condensation {jumps:+.0f} W/m2; w {a.w.max():.0f}",flush=True)
V={"a":lambda:go("4 sub-steps",1.5),"b":lambda:go("4, off-centring 0",1.5,off_centring=0.),"c":lambda:go("8, off-centring 0",1.5,8,off_centring=0.),
   "d":lambda:go("tau 20, off-centring 0",1.5,tau=20.,off_centring=0.),"e":lambda:go("explicit",.5,None,T=120.)}
if __name__=="__main__": V[sys.argv[1]]()
