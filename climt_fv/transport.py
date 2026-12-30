"""Transport operators: method-of-lines tendency (spec §5.7.1) and the 1-D
FFSL sweep with its two-field update (spec §5.6.2, §5.7.2). ``Transport``
says how a model carries a field."""

from dataclasses import dataclass, field

import numpy as np

from climt_fv._xp import namespace
from climt_fv.flux import (
    check_courant,
    check_mass_flux,
    flux_divergence,
    swept_flux_courant,
    swept_flux_mass,
    upwind_flux,
    upwind_value,
)
from climt_fv.integrate import ssp_rk3, ws_rk3
from climt_fv.limiters import apply_limiter
from climt_fv.positivity import renormalise_outflow
from climt_fv.reconstruct import SCHEMES, edge_pairs


WALLS = ("lower_order", "extrapolate")
_LIMITERS = (None, "positive", "monotone", "colella_sekora")     # the names of ``limiters.apply_limiter``


@dataclass(frozen=True)
class Transport:
    """How a model carries a field; its configuration takes one for each. Hashable, so static under ``jit``.

    ``scheme`` is one of ``reconstruct.SCHEMES`` but "weno5js", which needs an eps, and ``limiter`` one of the names of
    ``limiters.apply_limiter``. With ``positive`` no cell gives away more in a step than it held at the start, so that
    the field does not fall below 0. A model refuses what it cannot do with a field.

    Ready-made: ``BOUNDED`` for tags, sharp edges, and a tracer beside its complement; ``SMOOTH``, which spares smooth
    peaks, for entropy and long-lived gases; ``UNLIMITED`` for anomalies, momentum and studies of waves."""

    scheme: str = "upwind3"
    limiter: str | None = "monotone"
    positive: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if self.scheme == "weno5js":
            raise ValueError("scheme 'weno5js' needs an eps, which Transport does not hold; use 'weno5z'")
        for name, names in (("scheme", tuple(s for s in SCHEMES if s != "weno5js")), ("limiter", _LIMITERS)):
            if getattr(self, name) not in names:
                raise ValueError(f"{name} must be one of {names}, got {getattr(self, name)!r}")
        if not isinstance(self.positive, (bool, np.bool_)):
            raise ValueError(f"positive must be True or False, got {self.positive!r}")
        object.__setattr__(self, "positive", bool(self.positive))

    def __repr__(self):
        """The shortest call that makes it."""
        given = [] if self.scheme == "upwind3" and self.limiter == "monotone" else [repr(self.scheme)]
        if self.limiter != "monotone":
            given.append(repr(self.limiter))
        if self.positive:
            given.append("positive=True")
        return f"Transport({', '.join(given)})"


BOUNDED = Transport()
SMOOTH = Transport("upwind3", "colella_sekora")
UNLIMITED = Transport("upwind3", None)


def _check_limiter(limiter, q, grid, *air):
    """Refuse a tuple of limiters unless ``q`` has one axis more than the air, one tracer per name.

    The air has as many axes as the grid, or more if one of ``air``, its mass and fluxes, has: a flux may have fewer,
    being the same on all levels, and levels must not be taken for tracers."""
    if not isinstance(limiter, (tuple, list)):
        return
    ndim = max(len(getattr(grid, "shape", ())), *(np.ndim(a) for a in air))
    if np.ndim(q) != ndim + 1 or q.shape[0] != len(limiter):
        raise ValueError(f"limiter must be one name, or have one name for each tracer along one leading axis of q: "
                         f"got {len(limiter)} names {tuple(limiter)} and q of shape {np.shape(q)}, where the air has "
                         f"{ndim} axes")


def _wet(grid):
    """The mask of wet cells of a grid that has coasts, else None."""
    return getattr(grid, "wet", None)


def _divisor(mass, grid):
    """``mass`` with 1 on land, where a layer may have none."""
    wet = _wet(grid)
    return mass if wet is None else namespace(mass).where(wet, mass, 1.0)


def _limited_edges(q, grid, axis, scheme, limiter, eps, p, walls):
    """Edge pair ``(qL, qR)`` of ``q`` along ``axis``: pad, reconstruct, limit."""
    if walls not in WALLS:
        raise ValueError(f"walls must be one of {WALLS}, got {walls!r}")
    if walls == "extrapolate" and not grid.is_periodic(axis):
        if _wet(grid) is not None:
            raise ValueError('walls="extrapolate" cannot be used on a bounded axis of a grid with coasts, which it '
                             'would reach across; use "lower_order"')
        qp, open_cells = grid.pad(q, axis, extrapolate=True), None
    else:
        qp, open_cells = grid.pad(q, axis), grid.open_cells(axis)
    qL, qR = edge_pairs(qp, scheme, axis=axis, open_cells=open_cells, eps=eps, p=p)
    return apply_limiter(qp, qL, qR, limiter, axis=axis, open_cells=open_cells)


def face_value(q, mass_flux, grid, *, axis, scheme, limiter=None, eps=None, p=2, walls="lower_order"):
    """The value of ``q`` on the faces that ``mol_tendency`` advects.

    The upwind selection (``flux.upwind_value``) of the (limited) edge pair of
    ``q`` along ``axis``, so that ``mass_flux`` times it is the flux of
    ``mol_tendency`` with the same arguments. Where ``mass_flux`` is 0 it is
    the mean of the two edge values, and on the walls of a bounded axis it is
    0. ``q`` is the mixing ratio, not the tracer mass.

    Beside a coast (``CartesianGrid(wet=...)``) the order falls as at a wall
    with "lower_order", and ``q`` on land does not matter but must be finite.
    The value on a closed face means nothing: ``mass_flux`` must be 0 there.

    ``limiter`` is one name of ``limiters.apply_limiter`` or, if ``q`` has one
    leading axis of tracers besides those of ``grid``, a tuple or list with
    one name for each tracer. **Tracers whose sum matters, such as the
    species of a chemical family, must share "monotone" or None;** the code
    cannot check this.

    ``walls`` says how the order is kept, or not, next to the walls of a
    bounded axis:

    - "lower_order": the stencil shrinks to the cells between the walls. An
      upwind or WENO scheme is first order where the flow leaves the cell at a
      wall: the face gets that cell's mean, half a cell away. The bounds
      of "monotone" and "positive" hold.
    - "extrapolate": three cells beyond the wall lie on the straight line
      through the last two, and the stencil stays. Second order next to the
      wall, but for "upwind1", which always takes a cell's mean. **The
      limiter's bounds do not hold in the cells at the walls:** a minimum or
      maximum there goes on beyond the wall and is no longer seen as one. Do
      not use it for a tracer that must not become negative;
      ``positive=True`` of ``mol_step`` restores the lower bound 0 only.
      A grid with coasts refuses it."""
    _check_limiter(limiter, q, grid, mass_flux)
    qL, qR = _limited_edges(q, grid, axis, scheme, limiter, eps, p, walls)
    return upwind_value(qL, qR, mass_flux, axis=axis, periodic=grid.is_periodic(axis))


def mol_tendency(tracer_mass, mass, mass_fluxes, grid, *, axes, scheme, limiter=None, eps=None, p=2,
                 walls="lower_order"):
    """Unsplit method-of-lines tendency of tracer mass.

    q = tracer_mass/mass; for each axis in ``axes`` the face flux is the
    upwind selection of the (limited) edge pair times the face mass flux
    (per second, ``mass_fluxes`` in the order of ``axes``). ``mass`` is held
    fixed over the step. Returns ``(−Σ flux_divergence, fluxes)`` with
    ``fluxes`` a tuple in the order of ``axes``. ``limiter`` and ``walls`` are
    those of ``face_value``. On land ``mass`` may be 0."""
    q = tracer_mass / _divisor(mass, grid)
    tendency = 0.0
    fluxes = []
    _check_limiter(limiter, q, grid, mass, *mass_fluxes)
    for axis, M in zip(axes, mass_fluxes):
        periodic = grid.is_periodic(axis)
        qL, qR = _limited_edges(q, grid, axis, scheme, limiter, eps, p, walls)
        F = upwind_flux(qL, qR, M, axis=axis, periodic=periodic)
        fluxes.append(F)
        tendency = tendency - flux_divergence(F, axis=axis, periodic=periodic)
    return tendency, tuple(fluxes)


_INTEGRATORS = {"ssp_rk3": ssp_rk3, "ws_rk3": ws_rk3}


def mol_step(tracer_mass, mass, mass_fluxes, grid, dt, *, axes, scheme, limiter=None,
             integrator="ssp_rk3", positive=False, eps=None, p=2, walls="lower_order"):
    """One method-of-lines step of tracer mass with an RK3 ``integrator``.

    With ``positive=True`` the integrator's step flux is renormalised
    (``positivity.renormalise_outflow``, Skamarock 2006) against the tracer
    mass at the start of the step, and the result is
    old − dt·Σ flux_divergence(renormalised). ``limiter`` and ``walls`` are
    those of ``face_value``."""
    def rhs(s):
        return mol_tendency(s, mass, mass_fluxes, grid, axes=axes, scheme=scheme,
                            limiter=limiter, eps=eps, p=p, walls=walls)

    new, step_flux = _INTEGRATORS[integrator](tracer_mass, rhs, dt)
    if not positive:
        return new
    periodic = tuple(grid.is_periodic(a) for a in axes)
    fluxes = renormalise_outflow(tracer_mass, step_flux, dt, axes=axes, periodic=periodic)
    out = tracer_mass
    for F, axis, per in zip(fluxes, axes, periodic):
        out = out - dt * flux_divergence(F, axis=axis, periodic=per)
    return out


def two_field_update(mass, tracer_mass, mass_flux, tracer_flux, *, axis=-1, periodic):
    """Advance air mass and tracer mass with the same fluxes, then divide (spec §5.7.3).

    m⁺ = m − flux_divergence(F^m), (mq)⁺ = mq − flux_divergence(F^q),
    q⁺ = (mq)⁺/m⁺. Returns ``(m⁺, (mq)⁺, q⁺)``; ``m⁺`` keeps the shape of
    ``mass`` even when the tracer arrays carry leading tracer axes."""
    m = mass - flux_divergence(mass_flux, axis=axis, periodic=periodic)
    mq = tracer_mass - flux_divergence(tracer_flux, axis=axis, periodic=periodic)
    return m, mq, mq / m


def ffsl_sweep(mass, q, grid, axis, *, courant=None, mass_flux=None, scheme="centred4",
               limiter="positive", eps=None, p=2, max_whole_cells=0, check=True):
    """One 1-D FFSL sweep of air mass and tracers along ``axis`` (spec §5.6.2).

    Give exactly one of:

    - ``courant`` (mode 1): geometric Courant numbers on the faces. The
      air-mass flux is ``swept_flux_courant`` applied to δp = mass/cell_measure,
      whose edges come from ``edge_pairs(scheme)`` followed by
      ``positive_parabola``. Whole cells: floor(|c|) on a periodic axis, 0 on a
      bounded one (where |c| < 1).
    - ``mass_flux`` (mode 2): the air-mass flux itself (mass per step). Whole
      cells are found by searching up to the static ``max_whole_cells``.
      Bounded end faces are set to exactly 0.

    The tracer edges are ``edge_pairs(scheme)`` and ``apply_limiter(limiter)``;
    the tracer flux is ``swept_flux_mass``; the step ends with
    ``two_field_update``. ``q`` may carry leading tracer axes that broadcast
    against ``mass``; with exactly one, ``limiter`` may be a tuple or list with
    one name for each tracer, as in ``face_value``. The air mass always has
    "positive". With ``scheme="weno5js"`` the same ``eps`` is used for
    δp and q, although its units are those of the field squared.

    Returns ``(mass⁺, q⁺, mass_flux)``, the last being the air-mass flux used.
    On land, where the drive must be 0 on all faces, ``mass`` may be 0, and
    ``mass`` and ``q`` stay as they are.

    Checks: on NumPy inputs with ``check=True`` this runs ``check_courant``
    (mode 1) or ``check_mass_flux`` (mode 2) first and raises ``ValueError``
    on a sweep it cannot do (crossed departure points, too many whole cells,
    a swept region leaving a bounded domain). Under JAX it never checks, as
    a traced function cannot raise on values: JAX callers should run those
    check functions on the host, on NumPy copies of their inputs."""
    if (courant is None) == (mass_flux is None):
        raise ValueError("give exactly one of courant and mass_flux")
    drive = courant if mass_flux is None else mass_flux
    _check_limiter(limiter, q, grid, mass, drive)
    xp = namespace(mass, q, drive)
    periodic = grid.is_periodic(axis)
    given, mass = mass, _divisor(mass, grid)
    if xp is np and check:
        if courant is not None:
            check_courant(courant, axis=axis, periodic=periodic)
        else:
            check_mass_flux(mass, mass_flux, axis=axis, periodic=periodic,
                            max_whole_cells=max_whole_cells)
    open_cells = grid.open_cells(axis)

    def edges(field, lim):
        padded = grid.pad(field, axis)
        qL, qR = edge_pairs(padded, scheme, axis=axis, open_cells=open_cells, eps=eps, p=p)
        return apply_limiter(padded, qL, qR, lim, axis=axis, open_cells=open_cells)

    if courant is not None:
        courant = xp.asarray(courant)
        mu = grid.cell_measure
        dL, dR = edges(mass / mu, "positive")
        # swept_flux_courant(δp, δp edges, c, μ) written as (m, μ·δp edges, c, 1):
        # equal algebraically (q̂ is linear in the parabola), but the whole-cell
        # part is then bitwise the sum of m that swept_flux_mass subtracts, so
        # an empty partial cell (integer c) gives |F^m| − Σ m = 0 exactly.
        Fm = swept_flux_courant(mass, dL * mu, dR * mu, courant, 1.0, axis=axis,
                                periodic=periodic)
        # whole cells: floor(|c|) on a periodic axis; none on a bounded one (|c| < 1)
        kw = ({"whole_cells": xp.floor(xp.abs(courant)).astype(int)} if periodic
              else {"max_whole_cells": 0})
    else:
        Fm = xp.asarray(mass_flux)
        if not periodic:
            k = xp.arange(Fm.shape[axis]).reshape((-1,) + (1,) * (-1 - axis))
            Fm = xp.where((k == 0) | (k == Fm.shape[axis] - 1), 0.0, Fm)
        kw = {"max_whole_cells": max_whole_cells}
    qL, qR = edges(q, limiter)
    Fq = swept_flux_mass(q, qL, qR, mass, Fm, axis=axis, periodic=periodic, **kw)
    m, _, q_new = two_field_update(mass, mass * q, Fm, Fq, axis=axis, periodic=periodic)
    wet = _wet(grid)
    if wet is not None:
        m, q_new = xp.where(wet, m, given), xp.where(wet, q_new, q)
    return m, q_new, Fm


def vertical_ffsl(mass, q, grid, vertical_mass_flux, *, axis=-3, scheme="centred4",
                  limiter="positive", eps=None, p=2, max_whole_cells=1):
    """One vertical FFSL sweep (spec §5.7.3): a mode-2 ``ffsl_sweep`` on the
    bounded ``axis`` (default −3) with closed top and bottom.

    ``vertical_mass_flux`` has shape (nlev+1, …) along ``axis``, is an amount
    of air mass per step, is positive toward increasing level index and must
    be 0 on both end faces. Up to the static ``max_whole_cells`` whole cells
    are swept. A walled 1-D grid with ``axis=-1`` works the same way. On NumPy
    it runs ``check_mass_flux`` and raises ``ValueError``; under JAX it never
    checks. ``limiter`` is that of ``ffsl_sweep``. Returns ``(mass, q)``."""
    mass, q, _ = ffsl_sweep(mass, q, grid, axis, mass_flux=vertical_mass_flux, scheme=scheme,
                            limiter=limiter, eps=eps, p=p, max_whole_cells=max_whole_cells)
    return mass, q


def split_sweeps(mass, q, grid, *, courant_x, courant_y, reverse=False, scheme="centred4",
                 limiter="positive", eps=None, p=2, vertical_mass_flux=None,
                 max_whole_cells_z=1):
    """One 2-D step of mass-consistent split sweeps (Easter 1993; spec §5.7.2).

    An x-sweep (axis −1) then a y-sweep (axis −2), each a mode-1
    ``ffsl_sweep`` finished by its two-field update; ``reverse=True`` does y
    then x. The second sweep starts from the air mass and q the first one
    produced, so its geometric Courant numbers act on that intermediate air
    mass. Each sweep is a 1-D update with ordered departure points, so q stays
    ≥ 0 (``limiter="positive"``) or within the upstream range
    (``"monotone"``), and uniform q stays uniform, in any 2-D flow, divergent
    or not, whose Courant numbers pass ``check_courant`` on each axis.

    The caller alternates ``reverse`` between steps, which makes the splitting
    error O(Δt²) over a pair of steps. ``courant_x`` lives on the x-faces and
    ``courant_y`` on the y-faces (index direction, 0 on closed faces), as the
    grid's ``courant`` methods give them. ``q`` may carry leading tracer axes,
    and with exactly one ``limiter`` may name one limiter for each tracer:
    ``limiter=("monotone", "monotone", "colella_sekora")`` for two species of a
    chemical family and a passive tracer (see ``face_value``). The returned
    mass keeps the shape of ``mass``. On NumPy each sweep runs
    ``check_courant`` and raises ``ValueError``; under JAX the caller runs it on
    the host (see ``ffsl_sweep``).

    With ``vertical_mass_flux`` (see ``vertical_ffsl``) a vertical sweep on
    axis −3 follows: the order is x, y, z, or z, y, x with ``reverse=True``.
    Returns ``(mass, q)``."""
    sweeps = [(-1, courant_x), (-2, courant_y)]
    if vertical_mass_flux is not None:
        sweeps.append((-3, None))
    if reverse:
        sweeps.reverse()
    for axis, courant in sweeps:
        if axis == -3:
            mass, q = vertical_ffsl(mass, q, grid, vertical_mass_flux, scheme=scheme,
                                    limiter=limiter, eps=eps, p=p,
                                    max_whole_cells=max_whole_cells_z)
        else:
            mass, q, _ = ffsl_sweep(mass, q, grid, axis, courant=courant, scheme=scheme,
                                    limiter=limiter, eps=eps, p=p)
    return mass, q
