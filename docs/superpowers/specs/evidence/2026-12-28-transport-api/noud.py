import numpy as np, exact
from climt_fv import LatLonGrid
from validation.cases.dcmip2012 import *
from validation.run import grid_L
from validation.diagnostics import normalised_norms as N
full=exact.winds_1_1
def noud(lon,lat,z,t):
    u,v,w=full(lon,lat,z,t); lp=lon-2*np.pi*t/TAU_11
    return 10*A/TAU_11*np.sin(lp)**2*np.sin(2*lat)*np.cos(np.pi*t/TAU_11)+2*np.pi*A/TAU_11*np.cos(lat),v,w
g=LatLonGrid.from_sampling("gl",47,radius=A,nlev=30); z=levels(30); zc=.5*(z[1:]+z[:-1])
Z,La,Lo=np.meshgrid(zc,g.lat,g.lon,indexing="ij"); V=g.cell_measure*np.ones(Z.shape); q0=tracers_1_1(Lo,La,Z)["q1"]
for name,w in (("all winds",full),("without the divergent wind u_d",noud)):
    exact.winds_1_1=w; a=exact.move(Lo,La,Z,TAU_11,0,288); e=N(tracers_1_1(*a)["q1"],q0,V); print(name,"truth against initial: l1 %.4f l2 %.4f linf %.4f"%(e["l1"],e["l2"],e["linf"]))
