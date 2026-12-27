"""The box's budgets: what the air holds, per unit area."""

from typing import NamedTuple

from .. import tracers
from .._xp import namespace
from .config import face_mean
from .energy import total_energy


class Totals(NamedTuple):
    """Box means per unit area."""

    mass: object        # kg/m2
    water: tuple        # per water of the state, kg/m2
    momentum: tuple     # per lattice direction, mass on the faces x wind, kg/m/s
    energy: object      # J/m2, with the work against the lid
    tracers: object = ()    # of each passive tracer, amount/m2, (n,); () without


def totals(state, config, planet, column):
    """The :class:`Totals` of ``state``, with the energy of ``energy.total_energy``.

    A run without sources keeps the mass, the waters and the tracers exactly. Momentum, over flat ground, and energy
    are exact in space and change in time by the error of the time scheme. w momentum is not among them.
    """
    xp = namespace(state.mass, state.entropy, *state.water, *state.wind, state.z, state.w,
                   *state.tracers, *column, *planet)

    def box(c):
        return xp.mean(xp.sum(c, axis=0))

    momentum = tuple(box(face_mean(state.mass, shift) * u)
                     for u, shift in zip(state.wind, config.geometry.shifts, strict=True))
    return Totals(box(state.mass), tuple(box(w) for w in state.water), momentum,
                  total_energy(state, config, planet, column), tracers.each(box, state.tracers))
