"""Rain noisy from cell to cell, only within 30 degrees of the poles, filter "fluxes": what it adds to the winds over a day."""
from rates import *
P = PLANET; config, _, column, state = over_the_poles(24, 20., levels=8, polar_filter="fluxes"); T = air(state, P, column).T
state = from_winds(state.mass, *winds(state, config, P._replace(omega=0.)), T, (.2*state.mass,), config, P, column)
dt = .7*sp.max_stable_dt(state, config, P, column); lat = config.latitudes[:, None]; near = 1.*(abs(lat) > np.pi/3)
sign = (-1.)**np.arange(config.shape[2]); prof = np.array([0, 0, .2, .3, .3, .2, 0, 0])[:, None, None]
def go(mm, noise, days=1.):
    st = state
    for n in range(round(days*86400/dt)):
        rate = mm/86400*near*(1+noise*sign); s = None
        if mm: s = add(raining(prof*rate, st, config, column, P)[0], evap(mm/86400*near*(1-noise*sign), 280., st, config, column, P))
        st, _ = sp.step(st, config, P, column, dt, sources=s)
    return winds(st, config, P)
osc = lambda q: abs((q*sign).mean(-1)).max(0)        # amplitude of the two-cell wave in each row, largest layer
print("amplitude of the two-cell wave in u, m/s, 5 mm/day alternating from cell to cell for a day, dt %.0f s" % dt)
real = sp.source_rates
def no_push(s, st, c, p, col):                # the sources leave the winds alone; mass arrives with the wind it finds
    r = real(s, st, c, p, col); R = rows_of(c, p).R; u = winds(st, c, p)[0]
    return r._replace(angular_momentum=am.u_mass(s.mass)*R*(u+p.omega*R), v=0*r.v)
for name, where in (("beyond 60 degrees", abs(lat) > np.pi/3), ("within 30 degrees of the equator", abs(lat) < np.pi/6)):
    near = 1.*where
    for push, f in (("as designed", real), ("without the push on the winds", no_push)):
        sp.source_rates = f; u, _ = go(5, 1.); w = osc(u)[np.flatnonzero(where[:, 0])]; print("  %-34s %-30s %s" % (name, push, np.round(w[:6], 2)))
