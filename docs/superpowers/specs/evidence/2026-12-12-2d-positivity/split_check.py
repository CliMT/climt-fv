# Mass-consistent split sweeps (Easter 1993) on the reviewer's cases: piecewise-constant FFSL
# for air mass m and tracer mass m*q with the same geometric Courant numbers, divide after each sweep.
import numpy as np
exec(open("lr_pos5.py").read().split("worst = 0.0")[0])  # ffsl_pc, donor, div (periodic)
def sweep_x(m, mq, cx):
    m1 = m - div(ffsl_pc(m, cx), 1); mq1 = mq - div(ffsl_pc(mq, cx), 1); return m1, mq1
def polar_case(U, seed, order):
    rng = np.random.default_rng(seed); N = 16; J = 6
    psi = np.zeros((J + 1, N)); prof = np.linspace(0, 1, J + 1)
    for jc in range(1, J):
        psi[jc] = -U * prof[jc] * (J - 1) / J * (1 + 0.15*np.sin(2*np.pi*(np.arange(N)/N + rng.uniform())))
    psi[J - 1] = -U * (1 + 0.15*np.sin(2*np.pi*(np.arange(N)/N + 0.3)))
    cx = psi[1:] - psi[:-1]
    cy = -(np.roll(psi, -1, 1) - psi); cy[0] = 0; cy[J] = 0
    def sweep_y(m, mq):
        def F(f):
            below = np.vstack([f[:1], f]); above = np.vstack([f, f[-1:]])
            return np.maximum(cy, 0)*below + np.minimum(cy, 0)*above
        return m - (F(m)[1:] - F(m)[:-1]), mq - (F(mq)[1:] - F(mq)[:-1])
    q = (rng.uniform(size=(J, N)) < 0.3).astype(float); m = np.ones_like(q); mq = m*q
    if order == "xy": m, mq = sweep_x(m, mq, cx); m, mq = sweep_y(m, mq)
    else:             m, mq = sweep_y(m, mq); m, mq = sweep_x(m, mq, cx)
    qn = mq/m
    return qn.min(), qn.max(), m.min(), abs((mq.sum() - (q).sum()))
for U in [0.6, 1.5, 2.5]:
    for order in ["xy", "yx"]:
        r = [polar_case(U, s, order) for s in range(300)]
        print(f"polar U={U} {order}: q in [{min(x[0] for x in r):+.2e}, {max(x[1] for x in r):.15f}], "
              f"min m={min(x[2] for x in r):.3f}, max tracer-mass error={max(x[3] for x in r):.1e}")
# divergent random flows (reviewer's lr_pos6 regime), per-sweep 1-D condition only
rng = np.random.default_rng(7); N = 16; lo, hi, ran = 1.0, 0.0, 0
for t in range(3000):
    U = rng.uniform(0.1, 3.5)
    cx = U*(1 + rng.uniform(0, .25)*np.sin(2*np.pi*(np.arange(N)[None,:]/N + rng.uniform()))*np.cos(2*np.pi*(np.arange(N)[:,None]/N + rng.uniform())))*np.ones((N,N))
    cy = rng.uniform(0.05, 0.6)*np.sin(2*np.pi*(np.arange(N)[:,None]/N + rng.uniform()))*np.ones((N,N))
    if (div(cx,1) <= -1).any() or (div(cy,0) <= -1).any(): continue
    q = (rng.uniform(size=(N,N)) < 0.3).astype(float); m = np.ones_like(q)
    m1, mq1 = sweep_x(m, m*q, cx)
    if (m1 <= 0).any(): continue
    # y-sweep: geometric Courant applied to the intermediate air mass
    m2 = m1 - div(donor(m1, cy, 0), 0); mq2 = mq1 - div(donor(mq1, cy, 0), 0)
    if (m2 <= 0).any(): continue
    ran += 1; qn = mq2/m2; lo = min(lo, qn.min()); hi = max(hi, qn.max())
print(f"divergent: {ran} cases, q in [{lo:+.2e}, {hi:.15f}]")
