# LR with piecewise-constant FFSL in x allowing |c|>1 (polar-row-like), donor in y (|c|<1).
import numpy as np
rng = np.random.default_rng(7); N = 16
def ffsl_pc(q, c, axis=1):
    # flux at face k (between k-1 and k) for piecewise-constant q, periodic, any |c|
    q = np.moveaxis(q, axis, -1); c = np.moveaxis(c, axis, -1)
    n = q.shape[-1]; F = np.zeros_like(q); k = np.arange(n)
    nw = np.floor(np.abs(c)).astype(int); a = np.abs(c) - nw
    for j in range(q.shape[0]):
        for kk in range(n):
            if c[j, kk] >= 0:
                cells = [(kk - 1 - p) % n for p in range(nw[j, kk])]; part = (kk - 1 - nw[j, kk]) % n
                F[j, kk] = sum(q[j, cc] for cc in cells) + a[j, kk] * q[j, part]
            else:
                cells = [(kk + p) % n for p in range(nw[j, kk])]; part = (kk + nw[j, kk]) % n
                F[j, kk] = -(sum(q[j, cc] for cc in cells) + a[j, kk] * q[j, part])
    return np.moveaxis(F, -1, axis)
def donor(q, c, axis):
    qm = np.roll(q, 1, axis); return np.maximum(c, 0) * qm + np.minimum(c, 0) * q
def div(F, axis): return np.roll(F, -1, axis) - F
worst = 0.0; ran = 0
for trial in range(3000):
    U = rng.uniform(0.1, 0.9)
    cx = U * (1 + rng.uniform(0.0, 0.25) * np.sin(2*np.pi*(np.arange(N)[None,:]/N + rng.uniform())) * np.cos(2*np.pi*(np.arange(N)[:,None]/N + rng.uniform()))) * np.ones((N,N))
    cy = rng.uniform(0.05,0.6) * np.sin(2*np.pi*(np.arange(N)[:,None]/N + rng.uniform())) * np.ones((N,N))
    if (div(cx, 1) <= -1).any() or (div(cy, 0) <= -1).any(): continue
    if ((1 - div(cx, 1) - div(cy, 0)) <= 0).any(): continue
    ran += 1
    q = (rng.uniform(size=(N, N)) < 0.3).astype(float)
    qx = q + 0.5 * (-div(ffsl_pc(q, cx), 1) + q * div(cx, 1))
    qy = q + 0.5 * (-div(donor(q, cy, 0), 0) + q * div(cy, 0))
    mq = q - div(ffsl_pc(qy, cx), 1) - div(donor(qx, cy, 0), 0)
    worst = min(worst, mq.min())
print("trials", ran, "worst min tracer mass (q in [0,1]):", worst)
