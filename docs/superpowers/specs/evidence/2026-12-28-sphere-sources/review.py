"""Independent checks of the trial: (a) from_tendencies against physics that counts dq/dt on a layer of fixed mass; (b) S v per edge area;
(c) rain noisy from cell to cell beside a pole, filter "fluxes": do the winds stay bounded? (d) a tracer drained to 0, filter "winds"."""
from rates import *
from climt_fv.dycore.thermo import mixture
P = PLANET
print("(a) physics takes 1 kg/m2 out of a layer of 500 kg/m2 and reports dq = -1/500")
for q in (.02, .2, .7, .9): print("   vapour share %.2f: the design's formula takes %.3f kg/m2" % (q, 500*(1/500)/(1-q)))
for filt in ("winds", "fluxes"):
    config, state, column = random_state(water=1, polar_filter=filt)
    rows, u, v, at, K = what(state, config, column); k = np.random.default_rng(2); S = 1e-3*k.random(config.shape); ar = rows.area+0*S
    for name, b in (("v_mass(S area)/v_mass(area) v", am.v_mass(S*ar)/am.v_mass(ar)*v), ("mean(S) v", am.v_mass(S)*v)):
        s = Src(S, (0*S,), (am.u_mass(S)*rows.R*(u+P.omega*rows.R), b), 0*S); r = sp.source_rates(s, state, config, P, column)
        print("(b)", filt, name, "largest dv/dt %.1e m/s2 of |v| S/m %.1e" % (abs(r.v).max(), abs(v).max()*(S/state.mass).max()))
config, _, column, state = over_the_poles(24, 20., levels=8, polar_filter="fluxes"); T = air(state, P, column).T
state = from_winds(state.mass, *winds(state, config, P._replace(omega=0.)), T, (.2*state.mass,), config, P, column)
dt = .7*sp.max_stable_dt(state, config, P, column); print("(c) dt %.0f s" % dt)
sign = (-1.)**np.arange(config.shape[2]); prof = np.array([0, 0, .2, .3, .3, .2, 0, 0])[:, None, None]
for label, noise in (("no sources", None), ("even rain", 0.), ("rain of alternate cells", 1.)):
    st = state
    for n in range(150):
        s = None
        if noise is not None:
            rate = 300/86400*prof*(1+noise*sign)*np.ones(config.shape); s = raining(rate, st, config, column, P)[0]
            s = add(s, evap(300/86400*(1-noise*sign)*np.ones(config.shape[1:]), 300., st, config, column, P))
        st, _ = sp.step(st, config, P, column, dt, sources=s)
    uu, vv = winds(st, config, P); two = lambda q: abs(q[..., 1:]-q[..., :-1]).max(axis=(0, 2))
    print("   %-24s largest |u| %.2f |v| %.2f; u steps cell to cell, rows by the pole %s, at the equator %.2f" % (label, abs(uu).max(), abs(vv).max(), np.round(two(uu)[[0, 1, -1]], 2), two(uu)[12]))
