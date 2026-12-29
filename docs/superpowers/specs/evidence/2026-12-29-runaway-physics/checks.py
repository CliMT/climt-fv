"""Budgets of the trial column in made-up states, and its steady states in thick air."""
from column import *
s=shares(36); rng=np.random.default_rng(1)
for name,qr in (("dilute",(1e-4,.02)),("half vapour",(.2,.8)),("nearly pure vapour",(.99,.9999))):
    v=np.concatenate([rng.uniform(*qr,36),rng.uniform(220,310,36),[300.],[2e3]]); r,d=rates(v[:,None],par(),s,True)
    print(f"{name}: energy gap {d.gap[0]:.1e} W/m2 of {(d.C*2.5e6).sum():.1e}; dry air {d.dry[0]:.1e}; rain {d.rain[0]:.1e} kg/m2/s")
for k in (dict(),dict(CdU=.0047),dict(tau_x=1800.),dict(tau_x=7200.),dict(S=230.),dict(S=245.)):
    P=par(**{**dict(S=238.),**k}); v,i,e=settle(start(300.,P,s),P,s,steps=160); r,d=rates(v[:,None],P,s,True)
    print(k,f"{i} steps, {e:.0e} K/day: ground {d.Ts[0]:.2f} K, lowest air {d.T[-1,0]:.2f} K, rain {d.rain[0]:.3e}, OLR {d.up[0,0]:.4f}",flush=True)
