"""The dycore's configuration, its square and hexagonal lattices and the values on their faces.

Arrays are (level, y, x), level 0 at the top, periodic in y and x. A neighbour lies in one of the lattice's
directions, each a shift of the last two axes. A face value at index i belongs to the face between cell i and the
cell behind it in that direction; a positive flux goes from the cell behind into cell i.
"""

import math
import numbers
from dataclasses import dataclass
from typing import NamedTuple

from .._xp import namespace
from ..limiters import apply_limiter, positive_parabola
from ..reconstruct import HALO, SCHEMES, edge_pairs
from ..tracers import check_options

_LATTICES = ("squares", "hexagons")
_SCHEMES = tuple(s for s in SCHEMES if s != "weno5js")  # weno5js needs an eps, which the configuration lacks
_LIMITERS = (None, "monotone", "colella_sekora")  # "positive" would not suit the entropy, which has either sign
_LEAST_STEP = 1e-150    # between layers; the square of a smaller one, in the gradient of a ratio, underflows


class Lattice(NamedTuple):
    """A uniform periodic lattice of cells, of side or centre distance ``distance`` in m."""

    shifts: tuple  # (y, x) index steps to the neighbour ahead, one per direction
    normals: tuple  # unit (x, y) vectors towards that neighbour
    per_area: float  # length of a face over area of a cell, 1/m
    distance: float  # between cell centres, m
    weight: float  # share of a face in the kinetic energy of the cells beside it


def _squares(d):
    return Lattice(((0, 1), (1, 0)), ((1., 0.), (0., 1.)), 1 / d, d, 1.)


def _slice(d):
    """Squares with one row: the x direction only."""
    return Lattice(((0, 1),), ((1., 0.),), 1 / d, d, 1.)


def _hexagons(d):
    """The periodic domain is a rhombus with an angle of 60 degrees."""
    h = 3**.5 / 2
    return Lattice(((0, 1), (1, 0), (1, -1)), ((1., 0.), (.5, h), (-.5, h)), 2 / (3 * d), d, 2 / 3)


@dataclass(frozen=True)
class DycoreConfig:
    """Shapes and scheme choices of a dycore run; hashable, so static under ``jit``.

    ``shape`` is (nz, ny, nx) and ``spacing`` the distance between cell centres in m. ``lattice`` is "squares"
    (with ny = 1 a slice in x and height) or "hexagons". The schemes are those of ``reconstruct.SCHEMES`` except
    "weno5js". ``limiter`` is None, "monotone" or "colella_sekora", which spares smooth peaks but lets water become
    slightly negative, or a pair of these: one for entropy and one for water. It does not act on momentum. Without a
    limiter for entropy a warm bubble becomes warmer than it was.
    In the layers next to the lid and the ground "monotone" keeps water from becoming negative, but not entropy or
    water from passing the largest value around: the values beyond the ends are extrapolated linearly, so an extremum
    there is not seen as one.

    ``n_acoustic`` is the number of acoustic sub-steps in the last stage of a step, an even number of at least 2;
    None is the explicit step, without sub-steps. It is for the non-hydrostatic model only. 4 is the recommended
    number: more do not lengthen the step. ``off_centring``, from 0 to 1, weights the new against the old values in the
    implicit vertical part of a sub-step: 0 is the trapezoidal rule and 1 backward Euler. With 0 sound grows in wind,
    by 25 e-foldings per hour on climt's 28 layers with cells of 1 km, steps of 6 s and a wind of 60 m/s.
    ``sound_damping``, from 0 to 1, is the share of a sub-step's change of pressure that is added to the pressure which
    pushes the winds. With 0 sound grows in wind with shear, by 15 e-foldings per hour with 80 m/s over the depth, cells
    of 1 km and the default step. 0.05 and 0.1 stop it; with 0.2 long waves grow slowly.

    ``tracer_limiter``, one of the limiters' names, is for all passive tracers. With "monotone" they keep their range,
    except beside a sharp edge next to the lid or the ground, where they can leave it by up to about 0.15 of it
    (:func:`tracer_levels`). ``tracer_positive`` keeps them from falling below 0: no cell gives away more than it held
    at the start of the step.
    """

    shape: tuple
    spacing: float
    lattice: str = "squares"
    hydrostatic: bool = False
    scalar_scheme: str = "upwind3"
    momentum_scheme: str = "upwind3"
    limiter: str | tuple = ("colella_sekora", "monotone")
    n_acoustic: int | None = None
    off_centring: float = .1
    sound_damping: float = .05
    tracer_limiter: str | None = "monotone"
    tracer_positive: bool = False

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 3 or not all(n >= 1 and n == int(n) for n in shape):
            raise ValueError(f"shape must be three positive integers (nz, ny, nx), got {self.shape!r}")
        object.__setattr__(self, "shape", tuple(int(n) for n in shape))
        if self.shape[0] < 3:
            raise ValueError(f"shape needs nz >= 3, got nz = {self.shape[0]}")
        if not (self.spacing > 0 and math.isfinite(self.spacing)):
            raise ValueError(f"spacing must be a positive distance in m, got {self.spacing!r}")
        object.__setattr__(self, "spacing", float(self.spacing))
        if self.lattice not in _LATTICES:
            raise ValueError(f"lattice must be one of {_LATTICES}, got {self.lattice!r}")
        if self.lattice == "hexagons" and self.shape[1] == 1:
            raise ValueError("shape needs ny > 1 on hexagons; use lattice='squares' for a slice")
        if not isinstance(self.hydrostatic, bool):
            raise ValueError(f"hydrostatic must be True or False, got {self.hydrostatic!r}")
        for field in ("scalar_scheme", "momentum_scheme"):
            scheme = getattr(self, field)
            if scheme == "weno5js":
                raise ValueError(f"{field}: weno5js needs an eps, which DycoreConfig does not have; use weno5z")
            if scheme not in _SCHEMES:
                raise ValueError(f"{field} must be one of {_SCHEMES}, got {scheme!r}")
        if isinstance(self.limiter, list):
            object.__setattr__(self, "limiter", tuple(self.limiter))
        if len(self.limiters) != 2 or any(name not in _LIMITERS for name in self.limiters):
            raise ValueError(f"limiter must be one of {_LIMITERS} or a pair of them, for entropy and for water, got "
                             f"{self.limiter!r}")
        n = self.n_acoustic
        if n is not None:
            if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 2 or n % 2:
                raise ValueError(f"n_acoustic must be None (the explicit step) or an even number of at least 2 "
                                 f"sub-steps, got {n!r}")
            if self.hydrostatic:
                raise ValueError(f"n_acoustic = {n} needs hydrostatic = False: sub-steps are for the non-hydrostatic "
                                 "model; use n_acoustic=None")
            object.__setattr__(self, "n_acoustic", int(n))
        if not 0 <= self.off_centring <= 1:
            raise ValueError(f"off_centring must be from 0 (trapezoidal rule) to 1 (backward Euler), got "
                             f"{self.off_centring!r}")
        object.__setattr__(self, "off_centring", float(self.off_centring))
        if not 0 <= self.sound_damping <= 1:
            raise ValueError(f"sound_damping must be from 0 (none) to 1, got {self.sound_damping!r}")
        object.__setattr__(self, "sound_damping", float(self.sound_damping))
        check_options(self.tracer_limiter, self.tracer_positive, _LIMITERS)
        object.__setattr__(self, "tracer_positive", bool(self.tracer_positive))

    @property
    def limiters(self):
        """The names of the limiters of (entropy, water)."""
        return self.limiter if isinstance(self.limiter, tuple) else (self.limiter, self.limiter)

    @property
    def geometry(self):
        """The ``Lattice`` of this configuration."""
        if self.lattice == "hexagons":
            return _hexagons(self.spacing)
        return (_slice if self.shape[1] == 1 else _squares)(self.spacing)


def ahead(c, shift):
    """c of the neighbour ahead in the direction ``shift``."""
    return namespace(c).roll(c, (-shift[0], -shift[1]), (-2, -1))


def behind(c, shift):
    """c of the neighbour behind in the direction ``shift``."""
    return namespace(c).roll(c, shift, (-2, -1))


def _edges(padded, scheme, limiter):
    """(Limited) edge pairs of ``padded``, padded by ``HALO`` along the last axis."""
    qL, qR = edge_pairs(padded, scheme)
    return apply_limiter(padded, qL, qR, limiter)


def _upwind(below, above, flux):
    """``below`` where the flux is positive, ``above`` where negative, their mean where it is 0."""
    xp = namespace(below, above, flux)
    return xp.where(flux > 0, below, xp.where(flux < 0, above, 0.5 * (below + above)))


def face_value(c, flux, shift, scheme, limiter=None):
    """c on the faces of the direction ``shift``, upwinded by the sign of ``flux``.

    On squares these are the values of ``transport.face_value``."""
    xp = namespace(c, flux)
    stencil = xp.stack([ahead(c, (k * shift[0], k * shift[1])) for k in range(-HALO, HALO + 1)], axis=-1)
    qL, qR = _edges(stencil, scheme, limiter)
    return _upwind(behind(qR[..., 0], shift), qL[..., 0], flux)


def _kept_slope(step, next_step):
    """min(1, max(0, 2 next_step / step)): how much of its extrapolated slope an end layer keeps. ``step`` is the change
    of c from the neighbour to the end layer, ``next_step`` that to the neighbour from the layer beyond it.

    The ratio is taken only where it is below 1 and its gradient cannot overflow; a smaller ``step`` counts as 0."""
    xp = namespace(step, next_step)
    goes_on = xp.sign(step) * xp.sign(next_step) > 0
    full = goes_on & (xp.abs(step) <= 2 * xp.abs(next_step))
    part = goes_on & ~full & (xp.abs(step) > _LEAST_STEP)
    return xp.where(part, 2 * next_step / xp.where(part, step, 1.), xp.where(full, 1., 0.))


def level_value(c, flux, scheme, limiter=None, *, positive_ends=False, tapered_ends=False):
    """c on the n - 1 interior interfaces of its n >= 3 levels, upwinded by ``flux``, positive downward.

    Three layers beyond each end are extrapolated linearly, which keeps the values next to the lid and the
    ground second order. The limiter does not see a minimum or maximum in the end layers then. ``positive_ends``
    is for a c that must not become negative: in the two end layers it also shrinks the parabola of the layer
    until it is nowhere below 0 (``limiters.positive_parabola``). ``tapered_ends`` shrinks the parabola of each end
    layer by ``_kept_slope``: whole in a smooth profile, constant where the profile turns or is flat beside it."""
    xp = namespace(c, flux)
    q = xp.moveaxis(c, 0, -1)
    top, bottom = q[..., :1], q[..., -1:]
    top_step, bottom_step = top - q[..., 1:2], bottom - q[..., -2:-1]
    padded = xp.concatenate([top + m * top_step for m in range(HALO, 0, -1)] + [q]
                            + [bottom + m * bottom_step for m in range(1, HALO + 1)], axis=-1)
    qL, qR = _edges(padded, scheme, limiter)
    n = q.shape[-1]
    end = (xp.arange(n) == 0) | (xp.arange(n) == n - 1)
    if positive_ends:
        qL, qR = (xp.where(end, positive, edge) for positive, edge in zip(positive_parabola(q, qL, qR), (qL, qR)))
    if tapered_ends:
        kept = xp.concatenate([_kept_slope(top_step, q[..., 1:2] - q[..., 2:3]), xp.ones_like(q[..., 1:-1]),
                               _kept_slope(bottom_step, q[..., -2:-1] - q[..., -3:-2])], axis=-1)
        qL, qR = (xp.where(end, q + kept * (edge - q), edge) for edge in (qL, qR))
    return _upwind(xp.moveaxis(qR[..., :-1], -1, 0), xp.moveaxis(qL[..., 1:], -1, 0), flux)


def tracer_levels(c, flux, scheme, limiter=None):
    """``level_value`` for the mixing ratio c of a passive tracer: with tapered ends under the limiter "monotone".

    Nothing beside the lid or the ground tells whether an end layer is an extreme. Tapered ends keep second order where
    the profile is smooth, and a tracer and its complement add up. The price: beside a sharp edge a tracer can leave its
    range there, by up to about 0.15 of it, half of what extrapolated ends allow."""
    return level_value(c, flux, scheme, limiter, tapered_ends=limiter == "monotone")


def with_ends(c):
    """c on the interior interfaces with zeros added at the lid and the ground."""
    xp = namespace(c)
    zero = xp.zeros_like(c[:1])
    return xp.concatenate([zero, c, zero])


def face_mean(c, shift):
    """Mean of c and its neighbour behind: the value on the faces of the direction ``shift``."""
    return .5 * (c + behind(c, shift))


def layer_mean(c):
    """Layer means of c on all interfaces; of an amount per interior interface, half to each layer beside it."""
    return .5 * (c[1:] + c[:-1])


def with_ground(c):
    """c on the interfaces without the ground, with the ground's 0 appended."""
    xp = namespace(c)
    return xp.concatenate([c, xp.zeros_like(c[:1])])


def to_layers(c):
    """An amount per interface without the ground, given to the layers that hold w's kinetic energy: the lid's to the
    top layer, the others half to each layer beside them."""
    xp = namespace(c)
    return layer_mean(with_ground(xp.concatenate([2 * c[:1], c[1:]])))
