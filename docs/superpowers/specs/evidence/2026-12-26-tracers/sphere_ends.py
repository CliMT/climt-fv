"""What the choice of the end layers costs a tracer on the hydrostatic sphere: a smooth overturning flow over one day.

    PYTHONPATH=../../../../.. python sphere_ends.py [levels ...]

Air at rest at 280 K is given a smooth wind, u and v largest near the ground and opposite aloft, so that air rises and
sinks through the lowest interface. The tracer decays upward from the ground, exp(-height in mass / 0.15), with a smooth
pattern along the ground. The truth is the same flow with three times as many levels and no limiter, averaged over
the thick layers. Printed: rms error of each choice in the lowest layer, in the top layer and over all."""

import sys

import numpy as np

from climt_fv.dycore import sphere
from climt_fv.dycore.cases.sphere import PLANET
from climt_fv.dycore.config import level_value

ROWS, HOURS = 16, 24


def start(levels, limiter):
    config = sphere.SphereConfig(levels, ROWS, tracer_limiter=limiter)
    column = sphere.SphereColumn(2e4, np.full((levels, 1, 1), 1 / levels), 0.)
    mass = np.full(config.shape, 8e4 / PLANET.g0 / levels)
    lat, lon = np.meshgrid(config.latitudes, config.longitudes, indexing="ij")
    edge = np.meshgrid(config.latitude_edges, config.longitudes, indexing="ij")
    down = ((np.arange(levels) + .5) / levels)[:, None, None]           # share of the mass above, 1 at the ground
    turn = -np.cos(np.pi * down)
    u = 20 * turn * np.cos(lat) * np.sin(2 * lon - 2 * np.pi / config.columns)
    v = 20 * turn * np.sin(2 * edge[0]) * np.cos(edge[0])
    state = sphere.from_winds(mass, u, v, np.full(config.shape, 280.), (), config, PLANET, column)
    c = np.exp(-(1 - down) / .15) * (1 + .5 * np.cos(lat) * np.cos(lon))
    return config, state._replace(tracers=(c * mass)[None]), column


def ratio(levels, limiter, dt):
    config, state, column = start(levels, limiter)
    for _ in range(round(HOURS * 3600 / dt)):
        state, _ = sphere.step(state, config, PLANET, column, dt)
    return state


def constant_ends(c, flux, scheme, limiter):
    """What leaves the top or the lowest layer has its mean: the library's first rule, up to commit 461abb8."""
    faces = level_value(c, flux, scheme, limiter)
    top = np.where(flux[:1] > 0, c[:1], faces[:1])
    bottom = np.where(flux[-1:] < 0, c[-1:], faces[-1:])
    return np.concatenate([top, faces[1:-1], bottom])


def main(levels):
    dt = 400.
    fine = ratio(3 * levels, None, dt)
    truth = [q.reshape(levels, 3, *q.shape[1:]).sum(1) for q in (fine.tracers[0], fine.mass)]
    truth = truth[0] / truth[1]
    weight = np.cos(sphere.SphereConfig(levels, ROWS).latitudes)[:, None] * np.ones(2 * ROWS)
    weight = weight / weight.sum()
    first = start(levels, None)[1]
    print(f"{levels} levels; the lowest layer changed by {rms(truth - first.tracers[0] / first.mass, weight)[-1]:.4f}")
    library = sphere.tracer_levels
    for name, limiter, ends in ((None, None, library), ("monotone, extrapolated ends", "monotone", level_value),
                                ("monotone, constant ends", "monotone", constant_ends),
                                ("monotone, tapered ends (the library)", "monotone", library)):
        sphere.tracer_levels = ends
        end = ratio(levels, limiter, dt)
        sphere.tracer_levels = library
        error = rms(end.tracers[0] / end.mass - truth, weight)
        mean = ((end.tracers[0] / end.mass - truth) * weight).sum((1, 2))
        print(f"  {str(name):37} lowest {error[-1]:.4f} (mean {mean[-1]:+.4f})  next {error[-2]:.4f}  "
              f"top {error[0]:.4f}  all {np.sqrt((error**2).mean()):.4f}")


def rms(x, weight):
    return np.sqrt((x**2 * weight).sum((1, 2)))


if __name__ == "__main__":
    for n in map(int, sys.argv[1:] or (10, 20)):
        main(n)
