"""Grey emission of a saturated column: OLR against the ground's temperature, for a given mass of dry air."""
import numpy as np
Rd,Rv,cpd,cpv,cl,L0,T0,sb=287.,461.5,1004.,1860.,4186.,2.5e6,273.16,5.670374e-8
e0=611.66
L=lambda T:L0+(cpv-cl)*(T-T0)
def es(T): # Clausius-Clapeyron with that L, exact
    a=(L0-(cpv-cl)*T0)/Rv; b=(cpv-cl)/Rv
    return e0*np.exp(a*(1/T0-1/T)+b*np.log(T/T0))
def slope(T,p):
    """dlnT/dlnp of the saturated pseudoadiabat, any share of vapour; r = mass of vapour per dry"""
    x=np.minimum(es(T)/p,1.); steam=x>=1-1e-12
    x1=np.where(steam,.5,x); r=x1/(1-x1)*Rd/Rv; l=L(T)/(Rv*T)
    # entropy of a parcel, condensate leaves: (cpd+r cpv) dlnT - Rd dln pd - r Rv dln e + (L/T) dr = 0, dr=r(dln e-dln pd)
    # dln e = l dlnT; pd=p-e: dln pd=(dln p - x l dlnT)/(1-x)
    A=cpd+r*cpv; k=r*L(T)/T
    # coefficients of dlnT and dlnp
    ct=A+Rd*x1*l/(1-x1)-r*Rv*l+k*(l+x1*l/(1-x1)); cp=(Rd+k)/(1-x1)
    return np.where(steam,Rv*T/L(T),cp/ct)
def column(Ts,pd,n=1500,ptop=1.,g=9.8,strat=None):
    """from the surface dry pressure pd up; returns p,T,q"""
    ps=pd+es(Ts); lp=np.linspace(np.log(ps),np.log(ptop),n); lt=np.empty(n); lt[0]=np.log(Ts); h=lp[1]-lp[0]
    for i in range(n-1):
        f=lambda a,b:float(slope(np.exp(a),np.exp(b)))
        k1=f(lt[i],lp[i]);k2=f(lt[i]+h*k1/2,lp[i]+h/2); lt[i+1]=lt[i]+h*k2
    p,T=np.exp(lp),np.exp(lt)
    if strat: T=np.maximum(T,strat)
    x=np.minimum(es(T)/p,1.); q=x*Rv**-1/(x/Rv+(1-x)/Rd)
    if strat:
        i=int(np.argmin(q)); q[i:]=q[i]
    return p,T,q
def olr(p,T,q,kap,tau0,g=9.8):
    f=kap*q/g+tau0/p[0]; dt=np.append(-.5*(f[1:]+f[:-1])*np.diff(p),0.); top=f[-1]*p[-1]
    tau=top+np.append(np.cumsum(dt[-2::-1])[::-1],0.)
    t=np.exp(-tau); B=sb*T**4
    return B[0]*t[0]+np.sum(.5*(B[1:]+B[:-1])*np.diff(t))+B[-1]*(1-t[-1]), tau[0]
def solve(Ts,Md,**k):
    if Md==0: return column(Ts,0.,**k)
    lo,hi=0.,Md*9.8*1.6
    for _ in range(18):
        pd=(lo+hi)/2; p,T,q=column(Ts,pd,n=250,**k); dry=-np.sum(.5*((1-q)[1:]+(1-q)[:-1])*np.diff(p))/9.8+(1-q[-1])*p[-1]/9.8
        lo,hi=(pd,hi) if dry<Md else (lo,pd)
    return column(Ts,pd,n=700,**k)
if __name__=="__main__":
    print("DP16: kappa .1, tau0 1.2; published 258 at 320 K, limit 210")
    for Md,strat in ((1e4,None),(1e4,200.),(62.1,None),(0,None)):
        row=[]
        for Ts in (270,280,290,300,310,320,330,350,380,420):
            p,T,q=solve(Ts,Md,strat=strat); o,ta=olr(p,T,q,.1,1.2); row.append(f"{Ts}:{o:.1f}")
        print(Md,strat,*row)
    print("PD16: kappa .01, no background")
    for Md in (1e4,300.,50.,0):
        row=[]
        for Ts in (270,280,285,287.8,290,295,300,310,330,360,400):
            p,T,q=solve(Ts,Md); o,ta=olr(p,T,q,.01,0.); row.append(f"{Ts}:{o:.1f}({p[0]/100:.0f}hPa,{ta:.1f})")
        print(Md,*row)
