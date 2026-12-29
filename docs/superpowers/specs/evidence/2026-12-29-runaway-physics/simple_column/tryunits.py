import numpy as np, time
from try_ import *
from climt_fv.dycore import moist, thermo
from climt_fv import grey
pl=Planet.earth()
# box: same bits
from climt_fv.benard import physics
class B: planet=pl; e_ref=3533.
T=np.linspace(180.,420.,9001)
print("box ==",np.array_equal(physics.saturation_pressure(T,"full",B),moist.saturation_pressure(T,3533.,pl)),np.array_equal(physics.saturation_pressure(T,"dilute",B),moist.saturation_pressure(T,3533.,pl._replace(cp_cond=pl.cp_vap))))
# limits
T=np.array([220.,280.,340.]); es=moist.saturation_pressure(T,3533.,pl)
print("dry limit",np.abs(moist.pseudoadiabat(T,1e5,1e-20,pl)/(pl.r_dry/pl.cp_dry)-1).max(),"steam limit",np.abs(moist.pseudoadiabat(T,es,3533.,pl)/(pl.r_vap*T/thermo.latent_heat(T,pl))-1).max())
# entropy: cp_d dlnT - R_d dln p_d + r ds_v + (L/T) dr = 0
def s(T,p):
    e=moist.saturation_pressure(T,3533.,pl); r=e/(p-e)*pl.r_dry/pl.r_vap
    return pl.cp_dry*np.log(T)-pl.r_dry*np.log(p-e), pl.cp_vap*np.log(T)-pl.r_vap*np.log(e), r
worst=0
for T0,x in ((250.,.001),(290.,.02),(300.,.5),(330.,.99)):
    p0=moist.saturation_pressure(T0,3533.,pl)/x; k=moist.pseudoadiabat(T0,p0,3533.,pl); h=1e-4
    a,b=s(T0*np.exp(-k*h),p0*np.exp(-h)),s(T0*np.exp(k*h),p0*np.exp(h)); r=s(T0,p0)[2]; L=thermo.latent_heat(T0,pl)/T0
    terms=np.array([b[0]-a[0],r*(b[1]-a[1]),L*(b[2]-a[2])]); worst=max(worst,abs(terms.sum())/abs(terms).max()); print(T0,x,k,terms.sum()/abs(terms).max())
# grey: isothermal; linear source; order
g=Grey(.1,1.2,5.67e-8)
p=np.geomspace(1.,1e5,61); q=np.linspace(0.,.02,61); print("isothermal",grey.outgoing(np.full(61,270.),q,p,g,9.8)/(5.67e-8*270**4)-1)
for n in (41,81,161):
    p=np.linspace(0.,1e5,n); tau=1.2*p/1e5; src=100+150*tau; TT=(src/5.67e-8)**.25; print("linear",n,grey.outgoing(TT,0*p,p,g,9.8)-(100+150*(1-np.exp(-1.2))))
# threshold
def threshold(P,c,between=(260.,360.)):
    lo,hi=between
    for _ in range(5):
        T=np.linspace(lo,hi,21); o=olr(T,P,c); i=int(np.argmax(o))
        if i in (0,20): return "edge",T[i],o[i]
        lo,hi=T[i-1],T[i+1]
    return T[i],o[i]
for dry in (1e4,3e3,1e3,62.1,1.):
    t=time.time(); print(dry,threshold(par(dry),Config(240)),"rh .6",threshold(par(dry,humidity=.6),Config(240)),round(time.time()-t,1),"s",flush=True)
a=[olr(np.array([T]),par(d),Config(240))[0] for d,T in ((62.1,279.89),(1e4,306.29))]; print("paper states",a)
o=olr(np.arange(316.,324.,.05),par(1e4),Config(240)); print("noise: sign changes of slope",(np.diff(np.sign(np.diff(o)))!=0).sum())
print("steam",olr(np.array([290.,330.,370.,430.]),par(.1),Config(240)))
