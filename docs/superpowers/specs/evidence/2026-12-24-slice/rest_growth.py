"""Isothermal air at rest over a mountain, non-hydrostatic: how the false wind grows, and with what it changes.

    python rest_growth.py 10 [repaired]      # number of layers; with the two repairs, and to 3 hours
"""

import sys

import numpy as np

import slice_runs as R

L = R.L
nz = int(sys.argv[1]) if len(sys.argv) > 1 else 10
nx, length, top = 6 * nz, 1.2e5, 2e4
d = length / nx
x = (np.arange(nx) + .5) * d
p = L.Params(g=9.81, Rd=287., cpd=1004.)._replace(p_top=top)
share = np.linspace(0, 1, nz + 1)[:, None, None]
b = R.jnp.full((nz, 1, 1), 1 / nz)
L.EXTRAPOLATE = L.BALANCED = "repaired" in sys.argv
print("mountain  model  faces    step s   largest |u| after 5, 15, 30, 60 (180) min;   where at the end (level, x km)")
for height, hydrostatic, scheme, factor in ((1000., True, "upwind", 1.), (1000., False, "upwind", 1.), (1000., False, "upwind", .5),
                                            (1000., False, "centred", 1.), (100., False, "upwind", 1.), (0., False, "upwind", 1.))[:6 if not L.BALANCED else 2]:
    ground = height / (1 + ((x - length / 2) / 1e4)**2)
    p_i = top + share * (1e5 * np.exp(-p.g * ground / p.Rd / 288) - top)
    s = R.state(p_i, 288. + 0 * p_i[1:], p, 0., ground)
    m = L.Setup(L.slab(d), hydrostatic, scheme, moist=False)
    dz = float(np.min(s.z[:-1] - s.z[1:]))
    n = int(300 / (factor * R.longest_step(d, dz, hydrostatic))) + 1
    out, done = [], 0
    for blocks in (1, 3, 6, 12) + ((36,) if L.BALANCED else ()):
        s = R.run(s, m, p, b, 300 / n, (blocks - done) * n)
        done = blocks
        out.append(float(np.abs(s.u).max()))
    k, i = np.unravel_index(np.abs(np.asarray(s.u)[0, :, 0]).argmax(), (nz, nx))
    print(f"{height:6.0f}   {'hyd ' if hydrostatic else 'full'}  {scheme:8s}{300 / n:7.2f}  ", *(f"{o:9.4f}" for o in out), f"   {k}, {i * d / 1e3:.0f}", flush=True)
