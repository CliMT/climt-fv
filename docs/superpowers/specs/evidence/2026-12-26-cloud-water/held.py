"""Condensation held over the step as a source: its error is that of T and g at the start of the step, not in its middle.
Then a step changes E by dt/2 (its heating with T and g after the step), beside -dtau/2 (C after - C before)."""
import sys, numpy as np
import shadow as S
from climt_fv import dycore
from climt_fv.dycore.sources import source_rates
c,col,a=S.slice_of_air(20,400.,lambda z:299.-7.5e-3*z,.8,bubble=2.,n_acoustic=4,limiter=(None,"monotone"),off_centring=0.)
q=[]; dt=1.5
for _ in range(240):
    s0=S.slopes(a,c,S.PLANET,col); src=S.slowly(a,20.); r=source_rates(src,a,s0,c)
    e0,c0=dycore.totals(a,c,S.PLANET,col).energy,S.work(a,c,col)
    a,_=dycore.step(a,c,S.PLANET,col,dt,src); s1=S.slopes(a,c,S.PLANET,col)
    held=.5*dt*np.mean(np.sum(s1.entropy*r.entropy+sum(g*w for g,w in zip(s1.water,r.water)),axis=0))
    q.append((dycore.totals(a,c,S.PLANET,col).energy-e0,-.5*dt/4*(S.work(a,c,col)-c0),held))
q=np.array(q); print("W/m2: gain %+.3f, by the split %+.3f, by the held source %+.3f; r of the sum %.4f"%(*(q.sum(0)/360),np.corrcoef(q[:,0],q[:,1]+q[:,2])[0,1]))
