"""A moist layer below dry air, lifted by about 1 km and brought back in a day; whatever exceeds saturation rains out at once.
Many columns: 16 heights of the moist layer's top, sharp or 500 m thick. Runge-Kutta and level_value as in the sphere model.
Air enters or leaves through the sides with the q of the cell, so the mass of a layer stays.
case "false": scaled so that the exact solution only reaches 97 % of saturation: all rain is false.
case "true":  the exact solution reaches 130 %: rain against that of 1920 levels."""
import sys, numpy as np

import rk12                                                    # puts "lin" into level_value
import climt_fv.dycore.config as CF
from climt_fv.integrate import ws_rk3
H, T, LIFT = 15000., 86400., 1000.
rho = lambda z: 1.17*np.exp(-z/8500.)
def qsat(z):
    t = np.maximum(300-6.5e-3*z, 200.); p = 1e5*np.exp(-z/8000.); return .622*611*np.exp(17.27*(t-273.16)/(t-35.86))/p
tops = np.linspace(2500., 3500., 16); thick = np.array([1., 500.])
def profile(z):                                                # (..., thick, tops): share of the 'moist' value
    x = np.clip((z[..., None, None]-tops)/thick[:, None]+.5, 0, 1); return 1-.8*x
W = lambda z: np.pi*LIFT/T*np.sin(np.pi*np.minimum(z/8000., 1.))
def lifted(z, back):                                           # height a quarter... half period earlier, by RK4 in tau=int cos
    n = 200; h = back/n
    for _ in range(n):
        a = -W(z); b = -W(z+h/2*a); c = -W(z+h/2*b); d = -W(z+h*c); z = z+h/6*(a+2*b+2*c+d)
    return z
zf = np.linspace(0, 9000, 9001)
PEAK = max((profile(lifted(zf, s*T/np.pi))*qsat(lifted(zf, s*T/np.pi))[:, None, None]/qsat(zf)[:, None, None]).max() for s in np.linspace(0, 1, 21))
def run(nz, scheme, lim, case, dt, even=False):
    s = np.linspace(0, 1, nz+1); ze = H*(s if even else .35*s+.65*s**2.2)
    dz = np.diff(ze); f = 20 if not even else 2                # cell means by sampling
    zs = ze[:-1, None]+dz[:, None]*(np.arange(f)+.5)/f; w = rho(zs)/rho(zs).sum(1, keepdims=True)
    m = (rho(zs).mean(1)*dz)[:, None, None]; qs = (w*qsat(zs)).sum(1)[:, None, None]
    q0 = (w[..., None, None]*profile(zs)*qsat(zs)[..., None, None]).sum(1)*({"false": .97, "true": 1.3}[case]/PEAK)
    F0 = (rho(ze)*W(ze))[1:-1, None, None]*np.ones_like(q0[0])
    def rates(a, t):
        c = a/m; F = F0*np.cos(2*np.pi*t/T) if False else F0*np.cos(np.pi*t/T)
        v = CF.level_value(c, F, scheme, lim, positive_ends=lim is not None, tapered_ends=False)
        end = lambda f: np.pad(f, ((1, 1), (0, 0), (0, 0)))
        return -np.diff(end(F*v), axis=0)+c*np.diff(end(F), axis=0)
    a = m*np.minimum(q0, qs); start = a.sum(0); rain = start*0; lo = 0.
    for k in range(round(T/dt)):
        times = iter((k*dt, k*dt+dt/3, k*dt+dt/2)); a, _ = ws_rk3(a, lambda x: (rates(x, next(times)), 0.), dt)
        over = np.maximum(a-m*qs, 0); a = a-over; rain += over.sum(0); lo = min(lo, (a/m).min())
    q = a/m; dry = m*np.minimum(q0, qs)
    return rain, start, np.sqrt((m*(q-dry/m)**2).sum(0)/(m*(dry/m)**2).sum(0)), lo
if __name__ == "__main__":
    print("largest relative humidity of the unscaled exact solution %.3f" % PEAK)
    ref = run(960, "upwind3", "monotone", "true", 100., True)[0]
    r2 = run(960, "centred6", "lin", "true", 100., True)[0]
    fr = run(960, "upwind3", "monotone", "false", 100., True)
    print("reference rain mm: sharp %.3f thick %.3f | other scheme %.3f %.3f | false rain at 960 levels %.4f %.4f of %.1f mm" % (*ref.mean(1), *r2.mean(1), *fr[0].mean(1), fr[1].mean()))
    for nz in (30, 60):
        print(nz, "levels             false rain mm, sharp, thick (worst top) | l2, sharp, thick | true rain minus reference mm, sharp, thick | least q g/kg")
        for sch, lim in (("upwind3","monotone"),("upwind3","colella_sekora"),("upwind5","monotone"),("upwind5","colella_sekora"),("centred6","monotone"),("centred6","colella_sekora"),("upwind5","lin"),("centred6","lin"),("centred6","lin+"),("centred6",None)):
            r, s, e, lo = run(nz, sch, lim, "false", 600.); t = run(nz, sch, lim, "true", 600.)[0]-ref
            print("%-9s %-15s %.4f %.4f (%.4f) | %.4f %.4f | %+.3f %+.3f | %.1e" % (sch, lim, *r.mean(1), r.max(), *e.mean(1), *t.mean(1), lo*1e3), flush=True)
