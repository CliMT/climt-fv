"""The one energy function of the dycore, its derivatives and the heights in hydrostatic balance.

The energy per unit area is that of the air and its condensate, kinetic, potential (g0 times the mean height of the
layer) and internal, plus the work against the lid, p_top times its height. The pressure force, the balance and the
budgets are all taken from it. ``config`` is a :class:`climt_fv.dycore.config.DycoreConfig`.
"""

from typing import NamedTuple

from .._xp import namespace
from .config import ahead
from .state import interface_mass
from .thermo import balanced_temperature, enthalpies, gibbs, mixture, per_water, pressure_temperature


class Slopes(NamedTuple):
    """Derivatives of the energy of a column per unit area, the winds held fixed."""

    mass: object    # at fixed entropy, water and z: kinetic + potential + g_dry, J/kg
    entropy: object  # temperature, K
    water: tuple    # g_vapour - g_dry for the first water, g_condensate - g_dry for each other one, J/kg
    z: object       # on the nz + 1 interfaces, Pa; the last is the ground pressure


def kinetic(state, config):
    """Kinetic energy per unit mass of the layers, J/kg; a hydrostatic run leaves w out."""
    xp = namespace(*state.wind, state.w)
    lattice = config.geometry
    energy = sum(.25 * lattice.weight * (u**2 + ahead(u, shift)**2)
                 for u, shift in zip(state.wind, lattice.shifts))
    if not config.hydrostatic:
        w = xp.concatenate([state.w, xp.zeros_like(state.w[:1])])
        energy = energy + .25 * (w[:-1]**2 + w[1:]**2)
    return energy


def _potential(z, planet):
    """Potential energy per unit mass of the layers, J/kg."""
    return planet.g0 * .5 * (z[:-1] + z[1:])


def total_energy(state, config, planet, column):
    """Box mean of the energy per unit area plus the work against the lid, J/m2."""
    mass, water, z = state.mass, state.water, state.z
    xp = namespace(mass, state.entropy, *water, z, state.w, *state.wind, column.p_top, *planet)
    _, T = pressure_temperature(mass, state.entropy, water, z[:-1] - z[1:], planet)
    R, _ = mixture(mass, water, planet)
    h_dry, *h_water = enthalpies(T, planet)
    enthalpy = mass * h_dry + sum(m * (h - h_dry) for m, h in zip(water, per_water(*h_water, water), strict=True))
    layers = mass * (kinetic(state, config) + _potential(z, planet) - R * T) + enthalpy
    return xp.mean(xp.sum(layers, axis=0) + column.p_top * z[0])


def slopes(state, config, planet, column):
    """The :class:`Slopes` of the energy: ``total_energy``'s gradient times the number of columns."""
    mass, water, z = state.mass, state.water, state.z
    xp = namespace(mass, state.entropy, *water, z, column.p_top, *planet)
    p, T = pressure_temperature(mass, state.entropy, water, z[:-1] - z[1:], planet)
    g_dry, *g_water = gibbs(T, p, planet)
    zero = xp.zeros_like(mass[:1])
    p_below = xp.concatenate([p, zero])
    p_above = xp.concatenate([zero + column.p_top, p])
    weight = planet.g0 * xp.concatenate([interface_mass(mass), .5 * mass[-1:]])
    return Slopes(mass=kinetic(state, config) + _potential(z, planet) + g_dry,
                  entropy=T,
                  water=tuple(g - g_dry for g in per_water(*g_water, water)),
                  z=weight + p_above - p_below)


def balanced_heights(mass, entropy, water, ground, planet, column):
    """Heights (m) of the nz + 1 interfaces in hydrostatic balance over ``ground``, a scalar or (ny, nx).

    The pressure of a layer is the mean of those of its two interfaces, p_top plus the weight of the layers above.
    """
    xp = namespace(mass, entropy, *water, ground, column.p_top, *planet)
    zero = xp.zeros_like(mass[:1])
    interfaces = column.p_top + planet.g0 * xp.concatenate([zero, xp.cumsum(mass, axis=0)])
    p = .5 * (interfaces[:-1] + interfaces[1:])
    T = balanced_temperature(mass, entropy, water, p, planet)
    R, _ = mixture(mass, water, planet)
    thickness = R * T / p * mass
    above_ground = xp.concatenate([xp.cumsum(thickness[::-1], axis=0)[::-1], zero])
    return above_ground + ground
