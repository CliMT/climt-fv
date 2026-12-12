# Discretely NON-divergent flow next to a closed wall ("polar row"), zonal Courant >1 there.
# Piecewise-constant FFSL in x (any |c|), donor in y; LR inner advective forms; one step.
import numpy as np
exec(open("lr_pos5.py").read().split("worst = 0.0")[0])  # ffsl_pc, donor, div
def run(U, amp, form, seed):
    rng = np.random.default_rng(seed); N = 16; J = 6
    i = np.arange(N + 1)
    # psi at corners: rows of corners jc = 0..J (jc=0 bottom wall, jc=J top wall, psi=0 on both walls)
    psi = np.zeros((J + 1, N))
    prof = np.linspace(0, 1, J + 1)
    for jc in range(1, J):
        psi[jc] = -U * prof[jc] * (J - 1) / J * (1 + amp * np.sin(2*np.pi*(np.arange(N)/N + rng.uniform())))
    psi[J - 1] = -U * (1 + amp * np.sin(2*np.pi*(np.arange(N)/N + 0.3)))
    cx = psi[1:] - psi[:-1]                       # (J, N): face (j, i-1/2)
    cyfull = -(np.roll(psi, -1, 1) - psi)         # (J+1, N): face (j-1/2, i); walls rows 0 and J
    cyfull[0] = 0; cyfull[J] = 0
    q = (rng.uniform(size=(J, N)) < 0.3).astype(float)
    def ydiv(F): return F[1:] - F[:-1]           # F has J+1 rows
    def yflux(qq, c):
        qpad_below = np.vstack([qq[:1], qq])      # upwind for c>0 is cell j-1
        qpad_above = np.vstack([qq, qq[-1:]])
        return np.maximum(c, 0) * qpad_below + np.minimum(c, 0) * qpad_above
    dcx = div(cx, 1); dcy = ydiv(cyfull)
    assert np.abs(dcx + dcy).max() < 1e-12
    if form == "LR96":
        qx = q + 0.5 * (-div(ffsl_pc(q, cx), 1) + q * dcx)
        qy = q + 0.5 * (-ydiv(yflux(q, cyfull)) + q * dcy)
    else:
        qx = 0.5 * (q + (q - div(ffsl_pc(q, cx), 1)) / (1 - dcx))
        qy = 0.5 * (q + (q - ydiv(yflux(q, cyfull))) / (1 - dcy))
    qn = q - div(ffsl_pc(qy, cx), 1) - ydiv(yflux(qx, cyfull))
    return qn.min(), qn.max(), np.abs(cx[-1]).max(), np.abs(cyfull).max()
for U in [0.6, 1.5, 2.5]:
    for form in ["LR96", "FV3"]:
        r = [run(U, 0.15, form, s) for s in range(300)]
        print(f"U={U} {form}: min q={min(x[0] for x in r):+.3f} max q={max(x[1] for x in r):.3f} "
              f"max|cx| top row={max(x[2] for x in r):.2f} max|cy|={max(x[3] for x in r):.2f}")
