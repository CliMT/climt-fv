"""Where the error of the full 1-1 runs sits at day 12: displacement of the two bells, shape, height, latitude."""
import sys, numpy as np
from scipy.optimize import minimize
from climt_fv import LatLonGrid
from validation.cases.dcmip2012 import A, Z_TOP, levels, tracers_1_1
from validation.run import grid_L
g=LatLonGrid.from_sampling("gl",grid_L(1.),radius=A,nlev=60)
z=levels(60); zc=(.5*(z[1:]+z[:-1]))[:,None,None]; lon=g.lon[None,None,:]; lat=g.lat[None,:,None]
one=np.ones((60,g.nlat,g.nlon)); V=(g.cell_measure*np.ones((60,1,1)))*one
D=np.pi/180
print("grid",g.nlat,g.nlon,"dz",z[1]-z[0], z[-1]-z[0])
for tr in ("q1",):
  for lab in ("now-lin","A-A-free"):
    with np.load(f"out/{tr}-{lab}-latest.npz") as f: q=f["q"]
    q0=tracers_1_1(lon,lat,zc)[tr]*one; n0=np.sqrt((V*q0**2).sum())
    for name,x in zip(lab.split("-",1),q):
        e=x-q0; E=V*e**2
        print("\n==",tr,name,"l2 %.4f"%(np.sqrt(E.sum())/n0),"var ratio %.4f"%((V*x**2).sum()/(V*q0**2).sum()))
        west=(g.lon<np.pi)
        for side,s in (("west",west),("east",~west)):
            w=V[:,:,s]; a=x[:,:,s]; b=q0[:,:,s]
            c=lambda f,y:(w*f*y).sum()/(w*f).sum()
            lo=np.broadcast_to(lon[:,:,s],a.shape)/D; la=np.broadcast_to(lat,a.shape)/D; zz=np.broadcast_to(zc,a.shape)
            print(side,"max %.3f (%.3f)"%(a.max(),b.max()),"mass ratio %.4f"%((w*a).sum()/(w*b).sum()),"centroid shift lon %.3f lat %.3f z %.1f m"%(c(a,lo)-c(b,lo),c(a,la)-c(b,la),c(a,zz)-c(b,zz)))
            sd=lambda f,y:np.sqrt(c(f,y**2)-c(f,y)**2)
            print("   widths lon %.2f/%.2f lat %.2f/%.2f z %.0f/%.0f"%(sd(a,lo),sd(b,lo),sd(a,la),sd(b,la),sd(a,zz),sd(b,zz)))
        # exact field displaced as a whole by (lon, lat, z), least squares
        f=lambda p:(V[:, ::2, ::2]*(x-tracers_1_1(lon-p[0]*D,lat-p[1]*D,zc-p[2]*100)[tr]*one)[:, ::2, ::2]**2).sum()
        r=minimize(f,[0,0,0],method="Nelder-Mead",options=dict(xatol=.01,fatol=1e-4*f([0,0,0]),maxiter=80))
        y=tracers_1_1(lon-r.x[0]*D,lat-r.x[1]*D,zc-r.x[2]*100)[tr]
        print("best shift lon %.2f lat %.2f z %.0f m -> l2 %.4f"%(r.x[0],r.x[1],r.x[2]*100,np.sqrt((V*(x-y)**2).sum())/n0))
        h=E.sum((1,2))/E.sum(); print("share by 1.2 km:",np.round(h.reshape(6,10).sum(1) if len(h)==60 else h,3))
        h=E.sum((0,2))/E.sum(); print("share by lat 10 deg:",[(int(k),round(h[(g.lat/D>=k)&(g.lat/D<k+10)].sum(),3)) for k in range(-50,50,10)])
