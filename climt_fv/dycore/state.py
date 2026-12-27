"""The dycore's state and its column.

Arrays are (level, y, x), level 0 at the top. Per layer and unit area: the mass of everything (kg/m2), the entropy
mass * sigma (J/K/m2), the masses of water (kg/m2) and the amounts of the passive tracers.
"""

from typing import NamedTuple

from .. import tracers
from .._xp import namespace


class DycoreState(NamedTuple):
    """The state on nz layers; traced under JAX.

    When the run is hydrostatic ``w`` is 0 and ``z`` a diagnostic that the step refreshes.
    """

    wind: tuple     # one array per lattice direction: on the face behind the cell, positive ahead, m/s
    mass: object
    entropy: object
    water: tuple    # () dry, (vapour,) or (vapour, *condensates), such as (vapour, cloud, rain)
    z: object       # heights of the nz + 1 interfaces, the last one the ground, m
    w: object       # on interfaces 0 ... nz - 1, positive up, m/s; 0 at the ground
    tracers: object = ()    # mass x mixing ratio of n passive tracers, (n, nz, ny, nx); () without


class Column(NamedTuple):
    """The column the layers lie in; traced under JAX."""

    p_top: float    # pressure at the lid, Pa
    shares: object  # share of each layer in a change of the column's mass, (nz, 1, 1), summing to 1


def interface_mass(mass):
    """Mass of the interfaces 0 ... nz - 1, kg/m2: half the top layer, then the means of neighbouring layers."""
    xp = namespace(mass)
    return .5 * xp.concatenate([mass[:1], mass[1:] + mass[:-1]])


def per_dry_air(state):
    """Amounts of the tracers over the mass of dry air, that is of all but water; for the box and the sphere.

    The model moves amounts per total mass. That ratio changes where vapour or rain comes or goes, this one does not.
    It is for water that is part of ``mass``: where vapour has no weight, as in the "dilute" air of the Bénard box, take
    ``tracers / mass``."""
    if tracers.none(state.tracers):
        return state.tracers
    return state.tracers / (state.mass - sum(state.water))
