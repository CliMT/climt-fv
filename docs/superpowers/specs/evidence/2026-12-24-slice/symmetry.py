"""Left-right symmetry of the density current with time: a directional error shows at once, round-off grows with the flow.

    python symmetry.py
"""

import numpy as np

import slice_runs as R

L, d, p = R.L, 400., R.L.Params(g=9.81, Rd=287., cpd=1004.)
nz, nx = 16, 128
top = float(1e5 * (1 - p.g * 6400 / (p.cpd * 300))**(p.cpd / p.Rd))
p = p._replace(p_top=top)
p_i = 1e5 * (1 - p.g * np.linspace(6400, 0, nz + 1) / (p.cpd * 300))**(p.cpd / p.Rd)
z, x = 6400 - (np.arange(nz) + .5) * d, (np.arange(nx) + .5) * d - 25600
r = np.minimum(np.sqrt((x / 4000)**2 + ((z[:, None] - 3000) / 2000)**2), 1)
T = 300 * (.5 * (p_i[1:] + p_i[:-1]) / 1e5)[:, None]**(p.Rd / p.cpd) - 7.5 * (1 + np.cos(np.pi * r))
b = R.jnp.asarray(np.diff(p_i) / (1e5 - top))[:, None, None]
for scheme in ("upwind", "centred"):
    s, m, dt = R.state(p_i[:, None, None], T[:, None], p), L.Setup(L.slab(d), False, scheme, moist=False), .533
    done = 0
    for n in (1, 10, 100, 400, 800, 1200, 1688):
        s = R.run(s, m, p, b, dt, n - done, 75.)
        done = n
        S = np.asarray(s.S / s.M)[:, 0]
        u = np.asarray(s.u)[0, :, 0]
        print(scheme, n, f"sigma {np.abs(S - S[:, ::-1]).max() / np.ptp(S):.1e}  u {np.abs(u + np.roll(u, -1, 1)[:, ::-1]).max() / np.abs(u).max():.1e}",
              flush=True)
