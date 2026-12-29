"""The runaway threshold of a column of prescribed structure, and its sensitivity to everything, from one gradient (JAX)."""
import jax, jax.numpy as jnp, numpy as np, time
jax.config.update("jax_enable_x64",True)
from typing import NamedTuple, Any
Rd,Rv,cpd,cpv,cl,L0,T0,sb,e0,g=287.,461.5,1004.,1860.,4186.,2.5e6,273.16,5.670374e-8,611.66,9.8
import os
N=int(os.environ.get('N',240)); W=float(os.environ.get('W',2.))   # K, over which the tropopause is rounded
class Par(NamedTuple):
    dry:Any; kappa:Any; tau0:Any; rh:Any     # kg/m2, m2/kg, 1, relative humidity at each of the N levels
L=lambda T:L0+(cpv-cl)*(T-T0)
es=lambda T:e0*jnp.exp((L0-(cpv-cl)*T0)/Rv*(1/T0-1/T)+(cpv-cl)/Rv*jnp.log(T/T0))
def slope(lt,lp):
    T,p=jnp.exp(lt),jnp.exp(lp); y=jnp.maximum(1-es(T)/p,1e-9); x=1-y; r=x/y*Rd/Rv; l=L(T)/(Rv*T); k=r*L(T)/T
    return (Rd+k)/y/(cpd+r*cpv+Rd*x*l/y-r*Rv*l+k*l/y)
def profile(Ts,pd,P,ptop=1.,strat=True):
    lp=jnp.linspace(jnp.log(pd+es(Ts)),jnp.log(ptop),N); dl=lp[1]-lp[0]
    def up(lt,l): k=slope(lt,l); n=lt+dl*slope(lt+dl*k/2,l+dl/2); return n,n
    _,lt=jax.lax.scan(up,jnp.log(Ts),lp[:-1]); p,T=jnp.exp(lp),jnp.exp(jnp.append(jnp.log(Ts),lt)); return p,T
def emit(p,T,P):
    x=P.rh*jnp.minimum(es(T)/p,1.); q=jax.lax.cummin(x*Rd/(x*Rd+(1-x)*Rv))       # above the cold trap its humidity
    f=P.kappa*q/g+P.tau0/p[0]; dt=-.5*(f[1:]+f[:-1])*jnp.diff(p); tau=f[-1]*p[-1]+jnp.append(jnp.cumsum(dt[::-1])[::-1],0.)
    B=sb*T**4; t=jnp.exp(-tau); dry=(-jnp.sum(.5*((1-q)[1:]+(1-q)[:-1])*jnp.diff(p))+(1-q[-1])*p[-1])/g
    return B[0]*t[0]+jnp.sum(.5*(B[1:]+B[:-1])*jnp.diff(t))+B[-1]*(1-t[-1]),dry
def full(Ts,pd,P):
    p,T=profile(Ts,pd,P); o,_=emit(p,T,P)
    for _ in range(3): skin=(o/2/sb)**.25; o,dry=emit(p,skin+W*jax.nn.softplus((T-skin)/W),P)      # no colder than the skin of a grey gas
    return o,dry
def olr(Ts,P):
    """OLR at the surface temperature Ts with the mass of dry air held: Newton for the dry pressure at the ground"""
    pd=jax.lax.stop_gradient(P.dry)*g
    dry=lambda x,P,Ts:jnp.log(full(Ts,jnp.exp(x),P)[1]/P.dry); x=jnp.log(pd); f0=jax.lax.stop_gradient
    def step(x,_): v,s=jax.jvp(lambda z:dry(z,f0(P),f0(Ts)),(x,),(1.,)); return x-jnp.clip(v/s,-1.,1.),None
    x,_=jax.lax.scan(step,x,None,length=12); x=f0(x); s=f0(jax.jvp(lambda z:dry(z,P,Ts),(x,),(1.,))[1])
    x=x-dry(x,P,Ts)/s                                                        # same value, exact first derivative
    return full(Ts,jnp.exp(x),P)[0]
val=jax.jit(jax.value_and_grad(olr,argnums=(0,1)))
if __name__=="__main__":
    t=time.time(); one=jnp.ones(N); P=Par(jnp.asarray(1e4),jnp.asarray(.1),jnp.asarray(1.2),one)
    v,(dT,dP)=val(300.,P); print("compiled",round(time.time()-t,1),"s; OLR(300)",float(v),flush=True)
    h=.01; print("dOLR/dTs",float(dT),"by differences",float((val(300+h,P)[0]-val(300-h,P)[0])/2/h))
    for k,hh in (("dry",1.),("kappa",1e-5),("tau0",1e-4)):
        a,b=(val(300.,P._replace(**{k:getattr(P,k)+s*hh}))[0] for s in (1,-1)); print("d/d",k,float(getattr(dP,k)),"by differences",float((a-b)/2/hh))
    for dry in (1e4,3e3,1e3,62.1):
        P=P._replace(dry=jnp.asarray(dry)); lo,hi=(255.,345.) if dry>500 else (255.,300.)
        for _ in range(26): mid=(lo+hi)/2; lo,hi=(mid,hi) if float(val(mid,P)[1][0])>0 else (lo,mid)
        S,(z,d)=val(mid,P); hot=float(val(420.,P)[0]); p,T=profile(mid,dry*g,P); r=-np.asarray(d.rh); c=np.cumsum(r[::-1])[::-1]; tot=r.sum()
        w=[float(np.interp(tot*f,c[::-1],np.asarray(p)[::-1]))/100 for f in (.1,.5,.9)]
        print(f"dry {dry:g}: threshold {float(S):.2f} W/m2 at {mid:.1f} K, hot limit {hot:.1f}; per doubling: kappa {float(d.kappa)*.1*np.log(2):.1f}, dry {float(d.dry)*dry*np.log(2):.1f}; tau0 +0.1 {float(d.tau0)*.1:.2f}; rh -0.1 everywhere {.1*tot:+.2f} W/m2, of which 10/50/90 % above {w[0]:.0f}/{w[1]:.0f}/{w[2]:.0f} hPa",flush=True)
    P=P._replace(dry=jnp.asarray(1e4)); print("slope and settling time (50 m of water):",*(f"{T}K {float(val(T,P)[1][0]):.2f} W/m2/K {4186*1e3*50/float(val(T,P)[1][0])/3.15e7:.1f} y;" for T in (290.,300.,310.,316.)))
    for dry,Ts in ((62.1,280.),(1e4,306.29)): print(f"paper's steady states: dry {dry:g} at {Ts} K emits {float(val(Ts,P._replace(dry=jnp.asarray(dry)))[0]):.1f}")
    P9=P._replace(rh=.6*one); a=[float(val(T,P9)[0]) for T in np.arange(300,360,2.)]; print("rh 0.6: peak",max(a),"at",300+2*int(np.argmax(a)))
