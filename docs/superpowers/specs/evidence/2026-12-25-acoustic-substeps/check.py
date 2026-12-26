"""Do the fast terms hold all of the linearised model at rest, and does the sub-step converge to it?"""

import numpy as np

import amplify as Q

for name, p in (("10 of equal mass", np.linspace(1000., 1e5, 11)), ("28 of climt", Q.climt())):
    m = Q.Modes(p, 1e3)
    wave, one = 2 * np.pi / 6, np.eye(5 * m.nz)
    J = m.rate(wave)
    print(name)
    for dtau in (1e-2, 1e-3, 1e-4):
        own, at, _ = [q[:5 * m.nz] for q in m.sub(wave, dtau, 0., 0.)]
        off = np.abs((own - one) / dtau - J).max() / np.abs(J).max()
        print(f"  dtau {dtau}: (sub-step - 1)/dtau differs from the model by {off:.1e}, "
              f"weight of the stage's state {np.abs(at).max() / np.abs(own - one).max():.1e}")
    whole = m.amplification(wave, 6., 4, .1, 0.)
    four = np.linalg.matrix_power(m.sub(wave, 1.5, .1, 0.)[0][:5 * m.nz], 4)
    print(f"  a step of 6 s and its 4 sub-steps grow by {Q.largest(whole, 6., 0)[0]:.1e} and "
          f"{Q.largest(four, 6., 0)[0]:.1e} per hour")
