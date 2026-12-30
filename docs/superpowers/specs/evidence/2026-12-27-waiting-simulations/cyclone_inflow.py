"""Is the steep inflow of the lowest layer what the simple physics must give?
Ring means of day 5 and 9 against a steady linear boundary layer on the same 26 levels at one radius:
  (f + 2V/r)(v - V) + d/dz(K du/dz) - drag = 0 ;  -(f + zeta) u + d/dz(K dv/dz) - drag = 0
with K = C_d |v_a| z_a and drag C_d |v_a| / z_a on the lowest layer, as in Reed and Jablonowski (2012). No advection."""
import json, numpy as np
from climt_fv.dycore import sphere as S
from climt_fv.dycore.cases.sphere import tropical_cyclone
R='/Users/joymonteiro/github/climt-runs/cyclone/'; _,pl,col,_=tropical_cyclone(36); a=float(pl.radius); om=float(pl.omega); q=json.load(open(R+'analysis/scores.json'))['days']
for d in (5,9):
    e=q[d-1]; f=np.load(R+f'360-day{d:02d}.npz'); j0=int(round((e['lat']+89.75)*2))-12; i0=int(round((e['lon']-.25)*2))-12; n=25; L=[]
    for k in f.files[:5]:
        z=f[k]; J=slice(j0-1,j0+n) if z.shape[1]==359 else slice(j0,j0+n); L.append(z[:,J,i0:i0+n+1].astype(float))
    m,M,v,s,w=L; A=S.air(S.SphereState(m,M,v[:,1:],s,(w,)),pl,col); y=-89.75+.5*np.arange(j0,j0+n); x=.25+.5*np.arange(i0,i0+n+1); Rr=a*np.cos(np.radians(y))[None,:,None]
    uf=np.full(m.shape,np.nan); uf[:,:,1:]=M[:,:,1:]/(.5*(m[:,:,1:]+m[:,:,:-1])*Rr)-om*Rr; u=.5*(uf[:,:,1:-1]+uf[:,:,2:]); V=.5*(v[:,:-1]+v[:,1:])[:,:,1:-1]
    X=(x[1:-1]-e['lon'])[None]*np.cos(np.radians(y))[:,None]*111195.; Y=np.broadcast_to((y-e['lat'])[:,None]*111195.,X.shape); r=np.hypot(X,Y); vt=(V*X-u*Y)/r; vr=(u*X+V*Y)/r
    zc=(.5*(A.z[1:]+A.z[:-1]))[:,:,1:-1]; zi=A.z[:,:,1:-1]; p=A.p_i[:,:,1:-1]; fc=2*om*np.sin(np.radians(e['lat']))
    for rad in (100e3,150e3,200e3):
        g=abs(r-rad)<35e3; av=lambda F:F[:,g].mean(1); T,U_,Z,ZI,P=map(av,(vt,vr,zc,zi,p)); top=np.argmin(abs(Z-1500)); K0=len(Z)
        out=[vt[-6:,(abs(r-rad-h)<35e3)].mean(1).max() for h in(-3e4,3e4)]; VV=T[-6:].max(); zeta=VV/rad+(out[1]-out[0])/6e4
        k=slice(top,K0); zz,h=Z[k],(ZI[:-1]-ZI[1:])[k]; N=len(zz); sp=np.hypot(T[-1],U_[-1])
        for _ in range(200):
            cd=min(.0007+.000065*sp,.002); KK=cd*sp*zz[-1]; dec=np.where(P[1:-1]>=85000,1,np.exp(-((85000-P[1:-1])/10000)**2))[top:top+N-1]; B=np.zeros((2*N,2*N)); b=np.zeros(2*N)
            for i in range(N):
                for o in (0,N): 
                    if i>0: c=KK*dec[i-1]/(zz[i-1]-zz[i])/h[i]; B[o+i,o+i]-=c; B[o+i,o+i-1]+=c
                    if i<N-1: c=KK*dec[i]/(zz[i]-zz[i+1])/h[i]; B[o+i,o+i]-=c; B[o+i,o+i+1]+=c
                    if i==N-1: B[o+i,o+i]-=cd*sp/zz[-1]
                B[i,N+i]+=fc+2*VV/rad; b[i]+=(fc+2*VV/rad)*VV; B[N+i,i]-=fc+zeta
            sol=np.linalg.solve(B,b); sp=.5*sp+.5*np.hypot(sol[N-1],sol[-1])
        print(f'day {d} r {rad/1e3:.0f} km  K {KK:.1f} m2/s, 1/(f+zeta) {1/(fc+zeta)/60:.0f} min, drag time {zz[-1]/cd/sp/60:.0f} min')
        print('   z   ',Z[-5:].round()); print('   around: model',T[-5:].round(1),' balance',sol[N:][-5:].round(1)); print('   inward: model',(-U_[-5:]).round(1),' balance',(-sol[:N][-5:]).round(1))
        print('   lowest-layer angle: model %.0f, balance %.0f deg'%(np.degrees(np.arctan2(-U_[-1],T[-1])),np.degrees(np.arctan2(-sol[N-1],sol[-1]))))
