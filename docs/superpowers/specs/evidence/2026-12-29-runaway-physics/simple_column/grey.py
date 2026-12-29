from typing import NamedTuple
from climt_fv._xp import namespace


class Grey(NamedTuple):
    kappa_vap: float
    tau_background: float
    stefan_boltzmann: float


def optical_depth(q, p, grey, g0):
    xp = namespace(q, p, *grey)
    layers = .5 * grey.kappa_vap / g0 * (q[1:] + q[:-1]) * (p[1:] - p[:-1]) + grey.tau_background * (p[1:] - p[:-1]) / p[-1]
    top = (grey.kappa_vap * q[0] / g0 + grey.tau_background / p[-1]) * p[0]
    return top + xp.concatenate([0 * layers[:1], xp.cumsum(layers, axis=0)])


def outgoing(T, q, p, grey, g0):
    xp = namespace(T, q, p, *grey)
    through = xp.exp(-optical_depth(q, p, grey, g0))
    source = grey.stefan_boltzmann * T**4
    return (source[0] * (1 - through[0]) + (.5 * (source[1:] + source[:-1]) * (through[:-1] - through[1:])).sum(axis=0)
            + source[-1] * through[-1])
