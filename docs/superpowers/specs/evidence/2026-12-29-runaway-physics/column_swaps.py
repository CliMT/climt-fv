"""The trial column in NumPy; every array is (layers, columns), so a Jacobian by differences is one call."""
import numpy as np; np.set_printoptions(linewidth=170)
from types import SimpleNamespace as NS
Rd,Rv,cpd,cpv,cl,L0,T0,sb,g,e0=287.,461.5,1004.,1860.,4186.,2.5e6,273.16,5.670374e-8,9.8,611.66
DEF=dict(S=238.,dry=1e4,kappa=.1,tau0=1.2,CdU=.01,tau_c=1800.,tau_x=3600.,Cs=4.186e6,w=.003,wb=.1,rh=1.,source=.08,b0=.003,off=3.,wx=3e-4,flux="density")
def par(**k): d=dict(DEF); d.update(k); return NS(**d)
L=lambda T:L0+(cpv-cl)*(T-T0)
es=lambda T:e0*np.exp((L0-(cpv-cl)*T0)/Rv*(1/T0-1/T)+(cpv-cl)/Rv*np.log(T/T0))
hv=lambda T:cpv*T; hl=lambda T:cpv*T-L(T); h=lambda T,q:((1-q)*cpd+q*cpv)*T
gas=lambda q:(1-q)*Rd+q*Rv; xv=lambda q:q*Rv/gas(q); qof=lambda x:x*Rd/(x*Rd+(1-x)*Rv)
pos=lambda a,w:.5*(a+np.sqrt(a*a+w*w+1e-300))
sig=lambda x:1/(1+np.exp(-np.clip(x,-700,700)))
def excess(T,q,p,n=6):
    at=lambda d:((q-d)/(1-d),(h(T,q)+d*(L0-(cpv-cl)*T0))/((1-q)*cpd+(q-d)*cpv+d*cl)); d=0*T
    for _ in range(n):
        q1,T1=at(d); x=np.maximum(xv(q1),1e-30); dT=L(T1)/((1-q)*cpd+(q-d)*cpv+d*cl)
        d=np.clip(d-(np.log(x*p)-np.log(es(T1)))/(-(1-q1)/(1-d)*(1/np.maximum(q1,1e-30)-(Rv-Rd)/gas(q1))-L(T1)/(Rv*T1**2)*dT),-1.,q*.999999)
    return d,at
def shares(n,top=1e-5,power=1.8): return np.diff(np.append(0.,np.exp(np.log(top)*(1-np.linspace(0,1,n))**power)))
def cum(a): return np.concatenate([0*a[:1],np.cumsum(a,0)])
def geometry(q,T,M,s):
    m=s[:,None]*M; pi=g*cum(m); p=.5*(pi[1:]+pi[:-1]); dz=gas(q)*T/p*m; return m,pi,p,np.cumsum(dz[::-1],0)[::-1]-.5*dz
def radiation(q,T,Ts,M,m,pi,p,P):
    t=np.repeat((P.kappa*q*m+P.tau0*m/M)/2,2,0); lp=np.log(p); w=(np.log(pi[1:-1])-lp[:-1])/(lp[1:]-lp[:-1])
    Ti=np.concatenate([T[:1],T[:-1]+w*(T[1:]-T[:-1]),T[-1:]+(np.log(pi[-1:])-lp[-1:])*(T[-1:]-T[-2:-1])/(lp[-1:]-lp[-2:-1])])
    B=np.empty((2*len(T)+1,T.shape[1])); B[::2]=sb*Ti**4; B[1::2]=sb*T**4; e=np.exp(-t); u=-np.expm1(-t)/t
    up=np.empty_like(B); dn=np.empty_like(B); up[-1]=sb*Ts**4; dn[0]=0; us=B[:-1]-B[1:]*e+(B[1:]-B[:-1])*u; ds=B[1:]-B[:-1]*e+(B[:-1]-B[1:])*u
    for k in range(len(t)): dn[k+1]=dn[k]*e[k]+ds[k]
    for k in range(len(t)-1,-1,-1): up[k]=up[k+1]*e[k]+us[k]
    return up[::2],dn[::2]
def lift(T0_,q0,p):
    n=len(p); Tp,qp,dd=(np.empty_like(p) for _ in range(3)); T,q,pp=T0_,q0,p[-1]
    for k in range(n-1,-1,-1):
        Td=T*(p[k]/pp)**(gas(q)/((1-q)*cpd+q*cpv)); d,at=excess(Td,q,p[k]); dd[k]=pos(d,1e-4*q); q,T=at(dd[k]); pp=p[k]; Tp[k],qp[k]=T,q
    return Tp,qp,dd
def convection(T,q,m,p,gz,P):
    """Swaps: air of layer j and of a higher layer k change places, mass for mass, at the rate
    X = (m_j m_k / M) / tau_x * (relative excess of volume of the lifted air) / b0, if it stays lighter on the way.
    Returns what each layer gains, vapour W and heat HT, with sum W = 0 and sum (HT + W (hv + g z)) = 0."""
    n=len(T); st=h(T,q)+gz; W=0*T; H=0*T; M=m.sum(0); act=np.ones_like(T); Tj,qj=T.copy(),q.copy(); mass=0*T
    for k in range(n-2,-1,-1):
        J=slice(k+1,n); Td=Tj[J]*(p[k]/p[k+1])**(gas(qj[J])/((1-qj[J])*cpd+qj[J]*cpv)); d,at=excess(Td,qj[J],p[k:k+1]+0*Td,4); qj[J],Tj[J]=at(np.maximum(d,0.))
        x=Tj[J]*gas(qj[J])/(T[k]*gas(q[k]))-1; act[J]*=sig((x/P.wx+P.off)); X=act[J]*m[J]*m[k]/M/P.tau_x*pos(x,P.wx)/P.b0
        fq=X*(q[J]-q[k]); fs=X*(st[J]-st[k]); W[k]+=fq.sum(0); W[J]-=fq; H[k]+=fs.sum(0); H[J]-=fs; mass[k]+=X.sum(0)
    return W,H-W*(hv(T)+gz),0*W,mass,act
def rates(v,P,s,full=False):
    n=len(s); q,T,Ts,M=v[:n],v[n:2*n],v[-2],v[-1]; m,pi,p,z=geometry(q,T,M,s); gz=g*z
    up,dn=radiation(q,T,Ts,M,m,pi,p,P); rad=np.diff(up-dn,axis=0); d,_=excess(T,q,p/P.rh); C=m*pos(d,P.w*q)/P.tau_c
    ga=P.CdU*p[-1]/(gas(q[-1])*T[-1]); xs=np.minimum(es(Ts)/pi[-1],1-1e-9); qs=qof(xs)
    E=ga*(np.log1p(-q[-1])-np.log1p(-qs)) if P.flux=="film" else ga*(qs-q[-1]) if P.flux=="simple" else P.CdU*(es(Ts)-xv(q[-1])*p[-1])/(Rv*T[-1])
    cp=(1-q)*cpd+q*cpv; SH=ga*cp[-1]*(Ts-T[-1]); W,HT,Cc,Tp,act=convection(T,q,m,p,gz,P); S_=s[:,None]
    dM=E-C.sum(0)+W.sum(0); F=np.cumsum(S_*dM+C-W,0)[:-1]; sk=h(T,q)+gz; pick=lambda a:F*np.where(F>0,a[1:],a[:-1])
    conv=lambda f:np.concatenate([f,0*f[:1]])-np.concatenate([0*f[:1],f]); last=np.zeros((n,1)); last[-1]=1
    dq=(conv(pick(q))-C+W+E*last-q*S_*dM)/m
    dH=conv(pick(sk))-gz*conv(F)+m*gas(q)*T/M*dM+last*(E*(hv(Ts)-gz[-1])+SH)-C*hl(T)+W*hv(T)+HT+rad
    dT=(dH-h(T,q)*S_*dM-m*(cpv-cpd)*T*dq)/(m*cp)
    rain=((C+Cc)*(hl(T)+gz)).sum(0); G=P.S+dn[-1]-up[-1]-SH-E*hv(Ts)+rain+dM*hl(Ts); out=np.concatenate([dq,dT,[G/P.Cs],[dM]])
    if full: return out,NS(q=q,T=T,Ts=Ts,M=M,m=m,p=p,pi=pi,z=z,up=up,dn=dn,rad=rad,C=C,Cc=Cc,W=W,HT=HT,Tp=Tp,act=act,F=F,E=E,SH=SH,rain=C.sum(0)+Cc.sum(0),gap=dH.sum(0)+G-dM*hl(Ts)-(P.S-up[0]),dry=(m*((1-q)*dM/M-dq)).sum(0))
    return out
def residual(v,P,s):
    r=rates(v,P,s); r[-1]=((s[:,None]*(1-v[:len(s)])).sum(0)*v[-1]-P.dry)/max(P.dry,1.); return r
def linear(v,P,s,rel=1e-6):
    n=v.size; k=len(s); h_=rel*np.concatenate([np.maximum(v[:k],1e-9)*np.where(v[:k]>.5,-1,1),v[k:]]); R=residual(np.c_[v,v[:,None]+np.diag(h_),v[:,None]-np.diag(h_)],P,s)
    return R[:,0],(R[:,1:n+1]-R[:,n+1:])/(2*h_)
def start(Ts,P,s,rh=None,Tmin=200.):
    rh=rh or P.rh; M=np.array([P.dry+es(Ts)/g])
    for it in range(60):
        _,pi,p,_=geometry(np.full((len(s),1),.5),np.full((len(s),1),250.),M,s); qs=qof(min(.999*es(Ts-.5)/p[-1,0],.9999)); T,qp,_=lift(np.array([Ts-.5]),np.array([qs]),p)
        T=np.maximum(T,Tmin); q=qof(np.minimum(rh*es(T)/p,.9999)); i=int(np.argmin(q)); q[:i]=q[i]; M2=P.dry/(s[:,None]*(1-q)).sum(0) if P.dry else M
        if abs(M2/M-1)<1e-7: break
        M=.5*(M+M2)
    return np.concatenate([q[:,0],T[:,0],[Ts],M])
def settle(v,P,s,dt=600.,steps=400,tol=3e-6,verbose=False):
    n=len(s); t=0.; v=v.copy(); D=np.eye(v.size); D[-1,-1]=0
    for i in range(steps):
        r,A=linear(v,P,s); e=np.abs(r[n:2*n+1]).max()*86400
        if verbose and i%25==0: print(i,f"dt {dt:.1e} t {t/86400:.1f} d Ts {v[-2]:.3f} M {v[-1]:.2f} max {e:.1e} K/day",flush=True)
        if e<tol and dt>1e6: break
        dv=np.linalg.solve(D/dt-A,r); big=max(np.abs(dv[n:2*n+1]).max()/3,np.abs(dv[:n]).max()/.05,abs(dv[-1]/v[-1])/.1)
        if not np.isfinite(big) or big>2: dt/=4; continue
        v+=dv; v[:n]=np.clip(v[:n],1e-12,1-1e-9); t+=dt; dt=min(dt*1.7,1e12) if big<.5 else dt*.8
    return v,i,e
def show(v,P,s,step=2):
    r,d=rates(v[:,None],P,s,True)
    print(f"Ts {d.Ts[0]:.3f} ps {d.pi[-1,0]/100:.3f} hPa OLR {d.up[0,0]:.4f} rain {d.rain[0]:.3e} (in place {d.C.sum():.2e}) E {d.E[0]:.3e} SH {d.SH[0]:.2f} gap {d.gap[0]:.1e} W/m2 dry {d.dry[0]:.0e}")
    if step: print(np.array2string(np.c_[d.p/100,d.T,d.Tp,d.q,xv(d.q)*d.p/es(d.T),d.act,d.HT,d.Cc*1e5,d.C*1e5,np.append(d.F,0)*1e5][::step],precision=4,suppress_small=True))
    return d
