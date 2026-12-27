"""The adjustment inside the dycore's box, in a slice. The condensate is cloud, which does not fall.
Run with the root of the repository in PYTHONPATH.

    python in_box.py rest [4]          noise in saturated air at rest [acoustic sub-steps]
    python in_box.py bubble VARIANT    a warm, saturated bubble: straight to saturation, or slowly"""

import dataclasses
import sys

import numpy as np
from cloud import adjust
from climt_fv import dycore
from climt_fv.benard import earth_rain
from climt_fv.benard.box import BoxConfig
from climt_fv.benard.cases import _balanced_air, _pressure, compressible_box
from climt_fv.benard.physics import saturation, saturation_pressure
from climt_fv.dycore import DycoreConfig, thermo

PARAMS = compressible_box("full", cells=(4, 4, 4))[1]
PLANET = PARAMS.planet


def slice_of_air(n, spacing, temperature, humidity, cloud=0., bubble=0., **options):
    """(config, column, air) of n x n cells; ``temperature`` (K) is a function of height, ``cloud`` kg/kg."""
    config = DycoreConfig((n, 1, n), spacing, **options)
    z = np.linspace(n * spacing, 0., n + 1)
    fine = np.linspace(0., z[0], 2001)
    T = temperature(fine)
    p = np.interp(z, fine, _pressure(fine, T, humidity * saturation_pressure(T, "full", PARAMS), PLANET))
    middle = .5 * (z[1:] + z[:-1])
    x = (np.arange(n) + .5 - .5 * n) * spacing
    r = np.minimum(np.hypot(x[None], middle[:, None] - 2000.) / 1500., 1.)[:, None]
    shape = np.cos(.5 * np.pi * r)**2
    warm = temperature(middle)[:, None, None] + bubble * shape
    wet = np.where(r < 1, 1., humidity) if bubble else humidity
    air, column = _balanced_air(p, warm, wet * saturation_pressure(warm, "full", PARAMS),
                                BoxConfig(config, kind="full", cloud=earth_rain.EARTH), PLANET)
    if cloud:
        water = (air.water[0], cloud * air.mass)
        mid = .5 * (p[1:] + p[:-1])[:, None, None]
        entropy = air.mass * thermo.sigma(warm, mid, air.mass, water, PLANET)
        z = dycore.balanced_heights(air.mass, entropy, water, air.z[-1], PLANET, column)
        air = air._replace(water=water, entropy=entropy, z=z)
    return config, column, air


def slowly(air, tau):
    """The held source of today, for cloud: the excess, or as much of the deficit as there is cloud, over ``tau``."""
    p, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], PLANET)
    excess = air.water[0] - air.mass * saturation(p, T, air.mass, air.water, "full", PARAMS)
    return dycore.sources.condensation(np.maximum(excess, -np.maximum(air.water[1], 0.)) / tau, air)


def run(config, column, air, dt, steps, tau=None, watch=None):
    for n in range(steps):
        air, _ = dycore.step(air, config, PLANET, column, dt, None if tau is None else slowly(air, tau))
        if tau is None:
            air, _ = adjust(air, config, PARAMS, column)
        if watch:
            watch(n, air)
    return air


def settled(config, column, air):
    """The same air saturated in its own discrete balance, so that the first adjustment does nothing."""
    still = dataclasses.replace(config, hydrostatic=True, n_acoustic=None)
    for _ in range(20):
        air, x = adjust(air, still, PARAMS, column)
    assert abs(x).max() < 1e-12
    return air


def rest(sub=None, steps=400):
    """Stable air of 285 K with noise in w; the cloudy air must not feed it."""
    sub = int(sub) if sub else None
    for name, humidity, cloud, noise in (("clear, noise", .5, 0., 1e-3), ("cloud 1 g/kg, no noise", 1., 1e-3, 0.),
                                         ("cloud 1 g/kg, noise", 1., 1e-3, 1e-3)):
        config, column, air = slice_of_air(24, 250., lambda z: 285. + 0 * z, humidity, cloud, n_acoustic=sub)
        air = settled(config, column, air) if cloud else air
        air = air._replace(w=noise * np.random.default_rng(0).standard_normal(air.w.shape))
        dt = float(dycore.max_stable_dt(air, config, PLANET, column=column))
        sizes = []
        run(config, column, air, dt, steps, watch=lambda n, a: sizes.append(np.sqrt((a.w**2).mean())))
        print(f"sub-steps {str(sub):4} dt {dt:.2f} s  {name:24} rms w (mm/s) after 1, 100, 200, 400 steps "
              + ", ".join(f"{1e3 * sizes[n]:.2g}" for n in (0, 99, 199, 399)), flush=True)


VARIANTS = {"now": ("straight to saturation", None, 1), "half": ("the same, half the step", None, 2),
            "20": ("tau = 20 s", 20., 1), "5": ("tau = 5 s", 5., 1), "1": ("tau = 1 s", 1., 1)}


def bubble(which, n=40, spacing=200., minutes=8):
    """2 K warmer than air of 80 % humidity that cools by 7.5 K/km."""
    config, column, air = slice_of_air(n, spacing, lambda z: 299. - 7.5e-3 * z, .8, bubble=2., n_acoustic=4,
                                       limiter=(None, "monotone"))
    dt = .6 * float(dycore.max_stable_dt(air, config, PLANET, column=column))
    dt = 60 / np.ceil(60 / dt)
    before = dycore.totals(air, config, PLANET, column)
    for name, tau, finer in [VARIANTS[which]]:
        h = dt / finer
        most, low = [], []

        def watch(_, a):
            most.append(a.w.max())
            low.append((a.water[1] / a.mass).min())

        end = run(config, column, air, h, round(60 * minutes / h), tau, watch)
        after = dycore.totals(end, config, PLANET, column)
        p, T = thermo.pressure_temperature(end.mass, end.entropy, end.water, end.z[:-1] - end.z[1:], PLANET)
        cloudy = end.water[1] > 1e-5 * end.mass
        excess = (end.water[0] / end.mass / saturation(p, T, end.mass, end.water, "full", PARAMS))[cloudy]
        top = (.5 * (end.z[1:] + end.z[:-1]))[cloudy].max() if cloudy.any() else 0.
        print(f"{name:25} dt {h:.2f} s largest w {max(most):6.2f} m/s; "
              f"cloud {after.water[1]:.4f} kg/m2, top {top:.0f} m; "
              f"humidity in cloud {excess.min():.3f} to {excess.max():.3f}; lowest cloud {1e3 * min(low):.1e} g/kg; "
              f"energy {(after.energy - before.energy) / (60 * minutes):+.2f} W/m2", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
