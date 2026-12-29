import sys, time, numpy as np
from collections import namedtuple
from climt_fv.dycore.sphere import tendency
from climt_fv import angular_momentum as am
from climt_fv.dycore import sphere as sp
from climt_fv.dycore.thermo import enthalpies, gibbs, per_water
from climt_fv.dycore.motion import layer_mean
from tests.dycore_sphere_helpers import *
Src=namedtuple("Src","mass water momentum energy")
def add(a,b): return Src(a.mass+b.mass,tuple(x+y for x,y in zip(a.water,b.water)),tuple(x+y for x,y in zip(a.momentum,b.momentum)),a.energy+b.energy)
def what(state,config,column,planet=PLANET):
    rows=rows_of(config,planet); u,v=winds(state,config,planet); at=air(state,planet,column)
    K=sp._to_cells(.5*u**2,.5*v**2); return rows,u,v,at,K
def raining(rate,state,config,column,planet=PLANET):
    """rate condenses in each layer and falls to the ground within the step"""
    rows,u,v,at,K=what(state,config,column,planet); ar=rows.area+0*state.mass
    out=np.cumsum(rate,0); up=lambda c: np.concatenate([0*c[:1],c[:-1]])
    e=out*(enthalpies(at.T,planet)[2]+K+planet.g0*at.z[1:])
    a=am.u_mass(out)*rows.R*(u+planet.omega*rows.R); b=am.v_mass(out*ar)/am.v_mass(ar)*v
    s=Src(-rate,(-rate,*(0*w for w in state.water[1:])),(up(a)-a,up(b)-b),up(e)-e)
    return s,(out[-1],e[-1],a[-1],b[-1])
def evap(rate,T_g,state,config,column,planet=PLANET):
    """vapour from ground that turns with the planet"""
    rows=rows_of(config,planet); z=np.zeros_like(state.mass); m=z.copy(); m[-1]=rate
    h=enthalpies(T_g,planet)[1]+planet.g0*column.ground
    # rest relative to the ground still has the planet's rotation; its kinetic energy in the turning frame is 0
    e=z.copy(); e[-1]=rate*h
    return Src(m,(m,*(z for _ in state.water[1:])),(am.u_mass(m)*rows.R**2*planet.omega,np.zeros_like(state.v)),e)
def tot(s,c,col,planet=PLANET):
    t=sp.totals(s,c,planet,col); return t.mass,t.water[0],t.wind+t.rotation,t.kinetic+t.rest
if __name__=="__main__":
    print("A. rates in space: size of the error / sum of sizes; energy, angular momentum, mass, water")
    for filt in ("winds","fluxes"):
        for n in (1,2):
            for share in (.02,.98):
                config,state,column=random_state(water=n,polar_filter=filt); k=np.random.default_rng(5)
                if share>.5: state=from_winds(state.mass,*winds(state,config,PLANET),air(state,PLANET,column).T,(state.mass*(.97+.02*k.random(config.shape)),*state.water[1:]) ,config,PLANET,column)
                noise=lambda x:k.standard_normal(x.shape)
                s=Src(1e-3*noise(state.mass),tuple(1e-3*noise(w) for w in state.water),(1e6*noise(state.mass),noise(state.v)),1e3*noise(state.mass))
                area=rows_of(config,PLANET).area
                r,rep=tendency(state,config,PLANET,column,sources=s)
                whole,size=energy_rate(state,r,config,column); got=[abs(whole-(s.energy*area).sum())/size]
                t=r.angular_momentum*area; got.append(abs(t.sum()-rep.torque-(s.momentum[0]*area).sum())/abs(t).sum())
                got+= [abs(((a-b)*area).sum())/abs(a*area).sum() for a,b in ((r.mass,s.mass),(r.water[0],s.water[0]))]
                ps=r.mass.sum(0); shares=abs(r.mass-column.shares*ps).max()/abs(ps).max()
                print(filt,n,share,*("%.0e"%g for g in got),"shares %.0e"%shares)
    print("B. physics that gives dT/dt at fixed pressure, and dq/dt with the dry air kept: is dT/dt met?")
    from climt_fv.dycore.thermo import mixture, balanced_temperature, latent_heat
    for share in (.02,.9):
        config,state,column=random_state(water=1); k=np.random.default_rng(3)
        state=from_winds(state.mass,*winds(state,config,PLANET),air(state,PLANET,column).T,(share*state.mass,),config,PLANET,column)
        rows,u,v,at,K=what(state,config,column); dT=1e-4*k.standard_normal(config.shape); q=state.water[0]/state.mass
        dq=1e-8*k.standard_normal(config.shape); Sv=state.mass*dq/(1-q)
        cp=mixture(state.mass,state.water,PLANET)[1]
        E=state.mass*cp*dT+(enthalpies(at.T,PLANET)[1]+PLANET.g0*layer_mean(at.z)+K)*Sv
        s=Src(Sv,(Sv,),(am.u_mass(Sv)*rows.R*(u+PLANET.omega*rows.R),am.v_mass(Sv*rows.area)*v/am.v_mass(rows.area+0*Sv)),E)
        r=sp.source_rates(s,state,config,PLANET,column)
        f=lambda t:balanced_temperature(state.mass+t*Sv,state.entropy+t*r.entropy,(state.water[0]+t*r.water[0],),at.p,PLANET)
        print(share,"largest miss of dT/dt, relative: %.0e"%(abs((f(1.)-f(-1.))/2-dT).max()/abs(dT).max()))
