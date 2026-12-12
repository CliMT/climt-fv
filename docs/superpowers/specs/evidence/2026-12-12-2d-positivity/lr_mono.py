# Non-divergent (discrete, from a streamfunction on corners) flow; donor-cell LR; check bounds [0,1].
import numpy as np
def donor(q, c, axis):
    qm = np.roll(q, 1, axis); return np.maximum(c, 0) * qm + np.minimum(c, 0) * q
def div(F, axis): return np.roll(F, -1, axis) - F
rng = np.random.default_rng(3); N = 16
res = {"LR96": [0, 1], "FV3": [0, 1]}; ran = 0
for trial in range(20000):
    psi = rng.normal(size=(N, N)) * rng.uniform(0.05, 0.6)   # psi at cell corners (j-1/2, i-1/2)
    cx = np.roll(psi, -1, 0) - psi      # face (j, i-1/2): psi(j+1/2) - psi(j-1/2)
    cy = -(np.roll(psi, -1, 1) - psi)   # face (j-1/2, i)
    assert abs((div(cx, 1) + div(cy, 0))).max() < 1e-12
    if np.abs(cx).max() > 1 or np.abs(cy).max() > 1: continue
    if (div(cx, 1) <= -1).any() or (div(cy, 0) <= -1).any(): continue
    ran += 1
    q = (rng.uniform(size=(N, N)) < 0.4).astype(float)
    for form in res:
        if form == "LR96":
            qx = q + 0.5 * (-div(donor(q, cx, 1), 1) + q * div(cx, 1))
            qy = q + 0.5 * (-div(donor(q, cy, 0), 0) + q * div(cy, 0))
        else:
            qx = 0.5 * (q + (q - div(donor(q, cx, 1), 1)) / (1 - div(cx, 1)))
            qy = 0.5 * (q + (q - div(donor(q, cy, 0), 0)) / (1 - div(cy, 0)))
        qn = q - div(donor(qy, cx, 1), 1) - div(donor(qx, cy, 0), 0)   # m stays 1 exactly
        res[form][0] = min(res[form][0], qn.min()); res[form][1] = max(res[form][1], qn.max())
print("trials", ran, res)
