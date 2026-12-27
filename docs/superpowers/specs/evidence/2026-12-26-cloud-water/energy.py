"""Where the energy of the cloudy bubble that the budget misses comes from: the dycore's step or the condensation step.

    python energy.py      with the root of the repository in PYTHONPATH"""

from in_box import PARAMS, PLANET, slice_of_air, slowly
from cloud import adjust
from climt_fv import dycore

T = 360.    # s


def gains(name, dt, n_acoustic=4, tau=None, limiter=(None, "monotone")):
    config, column, air = slice_of_air(20, 400., lambda z: 299. - 7.5e-3 * z, .8, bubble=2., n_acoustic=n_acoustic,
                                       limiter=limiter)
    motion = condensing = 0.
    for _ in range(round(T / dt)):
        start = dycore.totals(air, config, PLANET, column).energy
        air, _ = dycore.step(air, config, PLANET, column, dt, None if tau is None else slowly(air, tau))
        moved = dycore.totals(air, config, PLANET, column).energy
        motion += moved - start
        if tau is None:
            air, _ = adjust(air, config, PARAMS, column)
            condensing += dycore.totals(air, config, PLANET, column).energy - moved
    print(f"{name:42} dt {dt:.4f} s: dycore's step {motion / T:+.3f}, condensation step {condensing / T:+.1e} W/m2",
          flush=True)


gains("to saturation, 4 sub-steps", 1.5)
gains("to saturation, 4 sub-steps", .75)
gains("to saturation, 4 sub-steps, no limiter", 1.5, limiter=None)
gains("tau = 20 s, 4 sub-steps", 1.5, tau=20.)
gains("to saturation, explicit sound", .375, None)
gains("to saturation, explicit sound", .1875, None)
