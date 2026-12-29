"""Emission to space of a grey gas: a vapour that absorbs and a well-mixed background.

Arrays are (level, ...), level 0 at the top; p rises downwards and its last level is the ground.
"""

from typing import Any, NamedTuple

from climt_fv._xp import namespace


class Grey(NamedTuple):
    """What a grey gas absorbs and emits. Traced under JAX."""

    kappa_vap: Any          # m2 per kg of vapour
    tau_background: Any     # optical depth of the background over the whole column
    stefan_boltzmann: Any   # W/m2/K4


def optical_depth(q, p, grey, g0):
    """Optical depth at each level from the top of the air: int kappa_vap q dp / g0 + tau_background p / p[-1].

    ``q`` is the mass share of vapour and ``p`` in Pa. Above level 0 the vapour has the share it has there."""
    xp = namespace(q, p, *grey, g0)
    vapour = .5 * (q[1:] + q[:-1]) * (p[1:] - p[:-1])
    vapour = xp.cumsum(xp.concatenate([(q[0] * p[0])[None], vapour]), axis=0)
    return grey.kappa_vap / g0 * vapour + grey.tau_background * p / p[-1]


def outgoing(T, q, p, grey, g0):
    """Emission to space, W/m2: sigma T_g^4 exp(-tau_g) + int sigma T^4 exp(-tau) dtau.

    The ground is black and has the temperature ``T[-1]``; the air above level 0 has ``T[0]``. Second order in the
    thickness of the layers, and exact where the temperature is uniform."""
    xp = namespace(T, q, p, *grey, g0)
    through = xp.exp(-optical_depth(q, p, grey, g0))
    black = grey.stefan_boltzmann * T**4
    layers = .5 * (black[1:] + black[:-1]) * (through[:-1] - through[1:])
    return black[0] * (1 - through[0]) + layers.sum(axis=0) + black[-1] * through[-1]
