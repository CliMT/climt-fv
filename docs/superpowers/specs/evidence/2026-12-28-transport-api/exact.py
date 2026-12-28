"""True solution of 1-1 at day 12: trajectories back in time through the analytic winds (RK4, 3-D Cartesian on the sphere), q = q0(departure).
Then the l1, l2, linf of the truth against the initial state, and of our runs against the truth."""
import sys, numpy as np
from climt_fv import LatLonGrid
from validation.cases.dcmip2012 import A, TAU_11, Z_TOP, density, levels, tracers_1_1, winds_1_1
from validation.run import grid_L
from validation.diagnostics import normalised_norms as N
D=np.pi/180
def rate(X,z,t):
    x,y,s=X; lon=np.arctan2(y,x)%(2*np.pi); h=np.hypot(x,y); lat=np.arctan2(s,h)
    u,v,w=winds_1_1(lon,lat,z,t); cl,sl=np.cos(lon),np.sin(lon); sp,cp=np.sin(lat),np.cos(lat)
    return np.stack([-u*sl-v*sp*cl,u*cl-v*sp*sl,v*cp])/A, w
def move(lon,lat,z,t0,t1,n):
    X=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]); h=(t1-t0)/n; t=t0
    for _ in range(n):
        a,wa=rate(X,z,t); b,wb=rate(X+h/2*a,z+h/2*wa,t+h/2); c,wc=rate(X+h/2*b,z+h/2*wb,t+h/2); d,wd=rate(X+h*c,z+h*wc,t+h)
        X=X+h/6*(a+2*b+2*c+d); X/=np.sqrt((X**2).sum(0)); z=z+h/6*(wa+2*wb+2*wc+wd); t+=h
    return np.arctan2(X[1],X[0])%(2*np.pi),np.arcsin(np.clip(X[2],-1,1)),z
if __name__=="__main__":
    # the bell centres and points around them, forward 12 days
    P=[(lo,la,5000.) for lo in (150.,210.) for la in (-20.,-10.,0.,10.,20.)]
    a=np.array(P).T
    for n in (288,576,1152):
        lo,la,zz=move(a[0]*D,a[1]*D,a[2]*1.,0,TAU_11,n)
        print("steps",n)
        if n!=576: print("  ",np.round(np.stack([lo/D-a[0],la/D-a[1],zz-a[2]]).T[2],5)); continue
        for p,r in zip(P,np.stack([lo/D-a[0],la/D-a[1],zz-a[2]]).T): print("  start",p,"end minus start: lon %.3f lat %.3f z %.1f m"%tuple(r))
    g=LatLonGrid.from_sampling("gl",grid_L(1.),radius=A,nlev=60); z=levels(60); zc=.5*(z[1:]+z[:-1])
    ks=np.flatnonzero((zc>3600)&(zc<6400)); js=np.flatnonzero(abs(g.lat)<70*D)
    Zg,La,Lo=np.meshgrid(zc,g.lat,g.lon,indexing="ij")
    T={k:tracers_1_1(Lo,La,Zg)[k] for k in ("q1","q3")}; Q0={k:v.copy() for k,v in T.items()}
    s=np.ix_(ks,js,np.arange(g.nlon)); lo,la,zz=move(Lo[s],La[s],Zg[s],TAU_11,0,144)
    back=tracers_1_1(lo,la,zz)
    V=g.cell_measure*np.ones((60,1,1))*np.ones(Zg.shape)
    for k in T:
        T[k][s]=back[k]; e=N(T[k],Q0[k],V); print("\n%s: truth against initial state: l1 %.4f l2 %.4f linf %.4f"%(k,e["l1"],e["l2"],e["linf"]))
        for lab in ("now-lin","A-A-free"):
            with np.load(f"out/{k}-{lab}-latest.npz") as f: q=f["q"]
            for name,x in zip(lab.split("-",1),q):
                e=N(x,T[k],V); i=N(x,Q0[k],V)
                print("  %-7s against the truth l1 %.4f l2 %.4f linf %.4f | against the initial state %.4f %.4f %.4f"%(name,e["l1"],e["l2"],e["linf"],i["l1"],i["l2"],i["linf"]))
    np.savez_compressed("out/truth-day12.npz",**{k:v.astype("f4") for k,v in T.items()})
