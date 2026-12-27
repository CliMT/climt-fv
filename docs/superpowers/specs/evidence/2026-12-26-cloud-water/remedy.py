"""The symmetric sub-step with its second push kept for the next sub-step: one more push per stage.
    remedy.py bubble CELLS now|new OFF_CENTRING [dry|half]     energy of the bubble (400 m x 20 in 6 min, 200 m x 40 in 8 min)
    remedy.py modes LATTICE N OFF_CENTRING                      largest |eigenvalue| of a step linearised about air at rest or in wind
    remedy.py cost                                              time per step, NumPy"""
import sys, time, numpy as np
from climt_fv.dycore import acoustic, model
from climt_fv._xp import tree_map
real=acoustic.sub_step; push=acoustic.wind_departure; kept=[None,None]
def symmetric(y, slow, frozen, dtau, config, planet, column):
    def first(*a):
        full=kept[1] if kept[0] is frozen else push(*a)
        return tuple(.5*f for f in full)
    acoustic.wind_departure=first
    try: new,moved=real(y,slow._replace(wind=tuple(.5*u for u in slow.wind)),frozen,dtau,config,planet,column)
    finally: acoustic.wind_departure=push
    d=tree_map(lambda a,b:a-b,new,frozen.state)
    more=push(frozen,d,acoustic._pressure_departure(frozen,d),config,planet,column)
    kept[:]=frozen,more
    return new._replace(wind=tuple(u+.5*dtau*(a+b) for u,a,b in zip(new.wind,slow.wind,more))),moved
def bubble(cells, which, off, kind=""):
    import shadow
    model.sub_step={"now":real,"new":symmetric}[which]; n=int(cells)
    dt,T=(1.5,360.) if n==20 else (60/78,480.)
    if kind=="half": dt/=2
    shadow.go(f"{which} {8000//n} m off {off} {kind}",dt,T=T,cells=n,spacing=8000./n,wet=kind!="dry",off_centring=float(off))
def modes(lattice, n, off, eps=1e-4):
    from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, step
    from tests.dycore_helpers import resting_state
    P=Planet.earth(); n=int(n); shape=(4,1,24) if lattice=="slice" else (4,6,6)
    c=DycoreConfig(shape,2e3,"squares" if lattice=="slice" else lattice,n_acoustic=n,off_centring=float(off))
    for wind in (0.,20.):
        s,col=resting_state(c,P,(.01,)); s=s._replace(wind=(s.wind[0]+wind,*s.wind[1:]))
        top=float(max_stable_dt(s,c,P,column=col,safety=1.))
        pack=lambda s: [*s.wind,s.mass,s.entropy,*s.water,s.z[:-1],s.w]
        scales=[1.]*len(s.wind)+[s.mass.mean()/340,s.entropy.mean()/340,s.water[0].mean()/340,20.,1.]
        base=pack(s); sizes=[a.size for a in base]; cuts=np.cumsum(sizes)[:-1]
        def unpack(v):
            f=[a+k*d.reshape(a.shape) for a,k,d in zip(base,scales,np.split(v,cuts))]; m=len(s.wind)
            return s._replace(wind=tuple(f[:m]),mass=f[m],entropy=f[m+1],water=(f[m+2],),z=np.concatenate([f[m+3],s.z[-1:]]),w=f[m+4])
        def flat(a): return np.concatenate([(x/k).ravel() for x,k in zip(pack(a),scales)])
        # the state repeats along x and y, so a column of cells is enough: the rest are shifts of it
        N=sum(sizes); eps=float(eps)
        for share in (.8,1.,1.1,1.25):
            out=[]
            for f in (real,symmetric):
                model.sub_step=f; J=np.zeros((N,N)); start=0
                nz,ny,nx=shape
                for size in sizes:
                    for k in range(nz):
                        j=start+k*ny*nx; e=np.zeros(N); e[j]=eps
                        r=(flat(step(unpack(e),c,P,col,share*top)[0])-flat(step(unpack(-e),c,P,col,share*top)[0]))/(2*eps)
                        parts=[x.reshape(nz,ny,nx) for x in np.split(r,cuts)]
                        for iy in range(ny):
                            for ix in range(nx):
                                J[:,j+iy*nx+ix]=np.concatenate([np.roll(x,(iy,ix),(1,2)).ravel() for x in parts])
                    start+=size
                out.append(abs(np.linalg.eigvals(J)).max()-1)
            print(f"{lattice:8} n {n} off {off} wind {wind:2.0f} share {share:.2f} (dt {share*top:.2f} s): largest |eigenvalue| - 1: now {out[0]:+.1e}, symmetric {out[1]:+.1e}",flush=True)
def cost():
    from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, step
    from tests.dycore_helpers import rough_state
    P=Planet.earth()
    for n in (4,8):
        c=DycoreConfig((32,48,48),2e3,"hexagons",n_acoustic=n); s,col=rough_state(c,P,1); dt=.3*float(max_stable_dt(s,c,P,column=col))
        t={"now":[],"new":[]}
        for _ in range(7):
            for k,f in (("now",real),("new",symmetric)):
                model.sub_step=f; a=time.process_time(); step(s,c,P,col,dt); t[k].append(time.process_time()-a)
        a,b=(min(t[k]) for k in ("now","new")); print(f"hexagons 32x48x48, {n} sub-steps: CPU time per step {a:.2f} s now, {b:.2f} s symmetric: {100*(b/a-1):+.0f} %",flush=True)
if __name__=="__main__": globals()[sys.argv[1]](*sys.argv[2:])
