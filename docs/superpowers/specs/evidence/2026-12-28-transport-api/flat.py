"""The two-dimensional version of 1-1 in Kent et al. (2014), Sect. 3.2: u = ua, v = va, w = 0, the 3-D bells; exact after 12 days.
CAM-FV: 0.0849 0.0728 0.1379; MCore 0.0909 0.0798 0.1517. flat.py LIMITER SCHEME DT. Only the 10 levels that hold the bells."""
import sys, numpy as np
from climt_fv import LatLonGrid
from climt_fv.transport import ffsl_sweep
from validation.cases.dcmip2012 import A, TAU_11, density, levels, tracers_1_1
from validation.diagnostics import normalised_norms
from validation.run import grid_L
lim,sch,dt=sys.argv[1],sys.argv[2],float(sys.argv[3]); lim=None if lim=="none" else lim
g=LatLonGrid.from_sampling("gl",grid_L(1.),radius=A,nlev=5); z=levels(60); zc=.5*(z[1:]+z[:-1])
zc=zc[(zc>5000)&(zc<6000)][:,None,None]                       # the bells are symmetric about 5000 m
lon,lat=g.lon[None,None,:],g.lat[None,:,None]; one=np.ones((5,g.nlat,g.nlon))
q=tracers_1_1(lon,lat,zc)["q1"]*one; q0=q; V=g.cell_measure*one; m=V.copy(); n1=round(TAU_11/dt)
for n in range(n1):
    t=(n+.5)*dt; lp=lon-2*np.pi*t/TAU_11; s=np.cos(np.pi*t/TAU_11)
    u=10*A/TAU_11*np.sin(lp)**2*np.sin(2*lat)*s+2*np.pi*A/TAU_11*np.cos(lat); v=10*A/TAU_11*np.sin(2*lp)*np.cos(lat)*s
    ux,vy=g.faces_from_centres(u*one,v*one,order=4); cx,cy=g.courant_x(ux,dt),g.courant_y(vy,dt)
    H=lambda m,q,ax,c: ffsl_sweep(m,q,g,ax,courant=c,scheme=sch,limiter=lim)[:2]
    m,q=H(*H(m,q,-2,cy),-1,cx) if n%2 else H(*H(m,q,-1,cx),-2,cy)
e=normalised_norms(q,q0,V); print("%-15s %s dt %4.0f  l1 %.4f l2 %.4f linf %.4f min %.4f max %.4f"%(lim,sch,dt,e["l1"],e["l2"],e["linf"],q.min(),q.max()))
