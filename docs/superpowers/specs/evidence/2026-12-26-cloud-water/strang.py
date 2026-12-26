"""A symmetric sub-step: half the push of the winds before the rest and half after it, with the pressure then."""
import sys, numpy as np
from climt_fv.dycore import acoustic, model
from climt_fv._xp import tree_map
real=acoustic.sub_step; push=acoustic.wind_departure
def symmetric(y, slow, frozen, dtau, config, planet, column):
    half=lambda *a: tuple(.5*f for f in push(*a))
    acoustic.wind_departure=half
    try: new,moved=real(y,slow._replace(wind=tuple(.5*u for u in slow.wind)),frozen,dtau,config,planet,column)
    finally: acoustic.wind_departure=push
    d=tree_map(lambda a,b:a-b,new,frozen.state)
    more=push(frozen,d,acoustic._pressure_departure(frozen,d),config,planet,column)
    return new._replace(wind=tuple(u+.5*dtau*(a+b) for u,a,b in zip(new.wind,slow.wind,more))),moved
if __name__=="__main__":
    if sys.argv[1]=="bubble":
        import shadow
        model.sub_step=symmetric
        k={"0":{"off_centring":0.},"1":{}}[sys.argv[2]]
        shadow.go(f"symmetric, off-centring {sys.argv[2]}",1.5,**k)
    else:   # stability: noise in air at rest, wave energy after many steps, at shares of the longest step
        from dataclasses import replace
        from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, step
        from tests.dycore_helpers import rough_state
        P=Planet.earth()
        for lattice,shape in (("squares",(8,8,8)),("hexagons",(8,8,8))):
            for share in (.8,1.,1.1,1.25):
                out=[]
                for f in (real,symmetric):
                    model.sub_step=f; c=DycoreConfig(shape,2e3,lattice,n_acoustic=4); s,col=rough_state(c,P,1)
                    s=s._replace(wind=tuple(.01*u for u in s.wind),w=.01*s.w); dt=share*float(max_stable_dt(s,c,P,column=col,safety=1.))
                    with np.errstate(all="ignore"):
                        try:
                            for n in range(150):
                                s,_=step(s,c,P,col,dt)
                                if not np.isfinite(s.w).all(): break
                            out.append(f"w {np.sqrt(np.nanmean(s.w**2)):.2e} after {n+1}")
                        except Exception as e: out.append(type(e).__name__)
                print(lattice,"share",share,"now:",out[0],"| symmetric:",out[1],flush=True)
