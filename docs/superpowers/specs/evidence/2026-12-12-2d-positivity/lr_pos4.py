import numpy as np
rng = np.random.default_rng(5); N = 12
def donor(q, c, axis):
    qm = np.roll(q, 1, axis); return np.maximum(c, 0) * qm + np.minimum(c, 0) * q
def div(F, axis): return np.roll(F, -1, axis) - F
worst = {"LR96": 0.0, "FV3": 0.0}; ran = 0; worst_div = {}
for trial in range(400000):
    s = rng.uniform(0.05, 0.8)
    cx = np.clip(s * rng.uniform(-1, 1, (N, N)) + rng.uniform(-0.4, 0.4), -1, 1)
    cy = np.clip(s * rng.uniform(-1, 1, (N, N)) + rng.uniform(-0.4, 0.4), -1, 1)
    # 2-D outflow condition: sum of outgoing Courant fractions per cell <= 1
    out = (np.maximum(np.roll(cx, -1, 1), 0) + np.maximum(-cx, 0)
           + np.maximum(np.roll(cy, -1, 0), 0) + np.maximum(-cy, 0))
    if (out > 1).any(): continue
    ran += 1
    q = (rng.uniform(size=(N, N)) < 0.3).astype(float)
    if q.max() == 0: continue
    for form in worst:
        if form == "LR96":
            qx = q + 0.5 * (-div(donor(q, cx, 1), 1) + q * div(cx, 1))
            qy = q + 0.5 * (-div(donor(q, cy, 0), 0) + q * div(cy, 0))
        else:
            qx = 0.5 * (q + (q - div(donor(q, cx, 1), 1)) / (1 - div(cx, 1)))
            qy = 0.5 * (q + (q - div(donor(q, cy, 0), 0)) / (1 - div(cy, 0)))
        mq = q - div(donor(qy, cx, 1), 1) - div(donor(qx, cy, 0), 0)
        if mq.min() < worst[form]:
            worst[form] = mq.min(); worst_div[form] = float(np.abs(div(cx,1)+div(cy,0)).max())
print("trials with sum(outgoing c)<=1:", ran, worst, "max |2-D div| in worst case:", worst_div)
