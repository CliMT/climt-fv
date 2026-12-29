from rates import *
import sys
from climt_fv.dycore import sources as bs
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.state import DycoreState, Column
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.thermo import mixture, balanced_temperature, sigma
part=sys.argv[1]
if part=="waters":
    for share in (.02,.6):
        config,state,column=random_state(water=2); k=np.random.default_rng(3)
        state=from_winds(state.mass,*winds(state,config,PLANET),air(state,PLANET,column).T,(share*state.mass,.3*share*state.mass),config,PLANET,column)
        rows,u,v,at,K=what(state,config,column); m=state.mass; dT=1e-4*k.standard_normal(config.shape)
        q=[w/m for w in state.water]; dq=[1e-8*k.standard_normal(config.shape) for _ in q]
        S=m*sum(dq)/(1-sum(q)); Sq=tuple(m*d+x*S for d,x in zip(dq,q)); h=enthalpies(at.T,PLANET)[1:]
        E=m*mixture(m,state.water,PLANET)[1]*dT+sum((hh+PLANET.g0*layer_mean(at.z)+K)*s for hh,s in zip(h,Sq))
        s=Src(S,Sq,(am.u_mass(S)*rows.R*(u+PLANET.omega*rows.R),am.v_mass(S*rows.area)*v/am.v_mass(rows.area+0*S)),E)
        r=sp.source_rates(s,state,config,PLANET,column)
        f=lambda t:balanced_temperature(m+t*S,state.entropy+t*r.entropy,tuple(w+t*x for w,x in zip(state.water,r.water)),at.p,PLANET)
        print("two waters",share,"miss of dT/dt %.0e"%(abs((f(1.)-f(-1.))/2-dT).max()/abs(dT).max()))
if part=="drain":
    for filt in ("winds","fluxes"):
        config,state,column=random_state(water=1,polar_filter=filt,limiter="monotone",wind=20.); dt=.3*sp.max_stable_dt(state,config,PLANET,column)
        for frac in (0.,.5,1.):
            low=[]; st=state
            for i in range(10):
                w=st.water[0]; s=Src(-frac*w/dt,(-frac*w/dt,),(am.u_mass(-frac*w/dt)*st.angular_momentum/am.u_mass(st.mass),0*st.v),0*w)
                st,_=sp.step(st,config,PLANET,column,dt,sources=s); low.append(st.water[0].min())
            print("drain",filt,"share taken per step",frac,"lowest vapour kg/m2 %.1e"%min(low), "largest at start %.1e"%state.water[0].max())
if part=="box":
    nz=6; shares=np.full((nz,1,1),1/nz); mass=np.full((nz,4,8),1.5e3); T=np.linspace(210,295,nz)[:,None,None]+0*mass; q=.3*mass
    config=SphereConfig(nz,4,8); column=SphereColumn(1e4,shares,0.); st=from_winds(mass,0*mass,np.zeros((nz,3,8)),T,(q,),config,PLANET._replace(omega=0.),column); P=PLANET._replace(omega=0.)
    at=air(st,P,column); rate=np.array([0,1,2,2,-1,0])[:,None,None]*1e-4+0*mass
    bc=DycoreConfig((nz,4,8),1e5,"squares",True); bcol=Column(1e4,shares); ent=mass*sigma(T,at.p,mass,(q,),P)
    b=DycoreState(wind=(0*mass,0*mass),mass=mass,entropy=ent,water=(q,),z=balanced_heights(mass,ent,(q,),np.zeros((4,8)),P,bcol),w=0*mass)
    s1,f1=raining(rate,st,config,column,P); s2,f2=bs.raining_out(rate,b,bc,P)
    r1=sp.source_rates(s1,st,config,P,column).entropy; r2=bs.source_rates(s2,b,slopes(b,bc,P,bcol),bc).entropy
    rel=lambda a,b:abs(a-b).max()/abs(b).max()
    print("box: energy %.0e, entropy rate %.0e, to the ground %.0e"%(rel(s1.energy,s2.energy),rel(r1,r2),rel(f1[1],f2.energy)))
if part=="jax":
    import jax; jax.config.update("jax_enable_x64",True); import jax.numpy as jnp
    config,state,column=random_state(water=1); j=lambda t:jax.tree_util.tree_map(jnp.asarray,t)
    k=np.random.default_rng(1); s=Src(1e-3*k.random(config.shape),(1e-3*k.random(config.shape),),(1e6*k.random(config.shape),k.random(state.v.shape)),100*k.random(config.shape))
    dt=20.; f=jax.jit(lambda st,s:sp.step(st,config,PLANET,j(column),dt,sources=s)[0])
    a,_=sp.step(state,config,PLANET,column,dt,sources=s); b=f(j(state),j(s))
    print("jax against numpy",max(float(abs(x-np.asarray(y)).max()/abs(x).max()) for x,y in zip((*a[:4],*a.water),(*b[:4],*b.water))))
    def out(x): 
        t=f(j(state),s._replace(mass=jnp.asarray(s.mass)*x,water=(jnp.asarray(s.water[0])*x,))); return (t.entropy**2).sum()/1e12
    e=1e-3; print("gradient against difference %.0e"%abs(float(jax.grad(out)(1.))/float((out(1+e)-out(1-e))/2/e)-1))
