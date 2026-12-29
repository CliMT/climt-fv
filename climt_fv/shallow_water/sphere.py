"""Shallow water on a rotating sphere with ground, in the form that conserves angular momentum.

    dh/dt     = -div(h u)
    d(h a)/dt = -div(h a u) - g h d(h + b)/dlambda,   a = R (u + Omega R),   R = r cos(phi)
    dv/dt     = -u.grad(v) - u^2 tan(phi)/r - 2 Omega u sin(phi) - (g/r) d(h + b)/dphi

h is the depth, b the height of the ground, r the planet's radius. The operators are those of
:mod:`climt_fv.angular_momentum`, with the depth times the area of a cell as its mass. The planet turns about the axis
of the grid.

In space the volume, the angular momentum (but for the push of the ground) and the energy with the reported loss of the
upwind part close to round-off, with the polar filter on. Over a time step volume and angular momentum still do; the
energy changes at the third order of RK3. The energy that the upwind part removes is lost: shallow water has no heat.

Any number of passive tracers can go along. ``state.tracers`` holds depth x concentration; each moves with the flux of
the depth times a face value of its concentration, so a uniform tracer stays uniform and the total of each is kept.

Integrals over the globe are per unit density: energies in m5/s2, angular momenta in m5/s.
"""

import functools
from dataclasses import InitVar, dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv import angular_momentum as am
from climt_fv import cgrid, driver, tracers
from climt_fv import latlon_transport as latlon
from climt_fv._transport_options import Allowed, OldName, scheme_edit, settle, tracer_options
from climt_fv._xp import namespace
from climt_fv.grids import LatLonGrid
from climt_fv.integrate import ws_rk3
from climt_fv.transport import BOUNDED, Transport


@functools.lru_cache(maxsize=32)
def _grid(rows, columns):
    """The grid of radius 1. One object per shape: the polar filter keeps its response by the grid's identity."""
    lat = -np.pi / 2 + (np.arange(rows) + .5) * np.pi / rows
    return LatLonGrid.from_latitudes(np.degrees(lat), columns, radius=1.)


@functools.lru_cache(maxsize=32)
def _metrics(grid):
    return cgrid.CGridMetrics.latlon(grid)


@dataclass(frozen=True)
class SphereConfig:
    """Shape and scheme choices of a run; hashable, so static under ``jit``.

    ``rows`` of equal width lie between the poles, the first one in the south; ``columns`` is 2 ``rows`` if None.
    ``upwind``, from 0 (centred) to 1 (third order), scales the part of the face values that damps grid-scale waves;
    centred runs fill with noise. ``lat_cut`` (radians) is where the polar filter starts.

    ``tracers``, a ``climt_fv.Transport`` or a tuple with one for each tracer, says how the passive tracers are carried;
    None is ``BOUNDED``. The limiters
    are None, "monotone" and "colella_sekora", which spares smooth peaks. With ``positive=True`` no tracer falls below
    0: a step takes no more out of a cell than was there. Shallow, fast water can carry more than its own depth out of
    a cell in one step, and then even a uniform tracer is cut. Tracers need an even number of columns.
    ``scalar_scheme``, ``tracer_limiter`` and ``tracer_positive`` are old names, for one release: they can be given and
    not read."""

    rows: int
    columns: int = None
    upwind: float = 1.
    lat_cut: float = np.pi / 4
    scalar_scheme: InitVar[str] = OldName("scalar_scheme", "config.tracers.scheme")
    tracer_limiter: InitVar[str | None] = OldName("tracer_limiter", "config.tracers.limiter")
    tracer_positive: InitVar[bool] = OldName("tracer_positive", "config.tracers.positive")
    tracers: Transport = None

    def __post_init__(self, scalar_scheme, tracer_limiter, tracer_positive):
        settle(self, {"tracers": BOUNDED}, {"tracers": Allowed(latlon.SCHEMES, latlon.LIMITERS, True)},
               {"scalar_scheme": (scalar_scheme, scheme_edit("scalar_scheme", ("tracers",), latlon.SCHEMES)),
                **tracer_options(tracer_limiter, tracer_positive, latlon.LIMITERS)})
        if self.columns is None:
            object.__setattr__(self, "columns", 2 * self.rows)
        for name in ("rows", "columns"):
            value = getattr(self, name)
            if isinstance(value, bool) or value != int(value) or value < 4:
                raise ValueError(f"{name} must be an integer of at least 4, got {value!r}")
            object.__setattr__(self, name, int(value))
        if not 0 <= self.upwind <= 1:
            raise ValueError(f"upwind must lie between 0 (centred) and 1 (third-order upwind), got {self.upwind!r}")
        if not 0 < self.lat_cut <= np.pi / 2:
            raise ValueError(f"lat_cut must lie in (0, pi/2] radians, got {self.lat_cut!r}")
        object.__setattr__(self, "upwind", float(self.upwind))
        object.__setattr__(self, "lat_cut", float(self.lat_cut))

    @property
    def grid(self):
        """The ``LatLonGrid`` of radius 1."""
        return _grid(self.rows, self.columns)

    @property
    def latitudes(self):
        """Latitudes of the centres of the cells, where h and u are, radians."""
        return self.grid.lat

    @property
    def latitude_edges(self):
        """Latitudes of the row edges between the poles, where v is, radians."""
        return self.grid.lat_edges[1:-1]

    @property
    def longitudes(self):
        """Longitudes of the centres, where h and v are, radians. u is half a cell further west."""
        return self.grid.lon


class SphereState(NamedTuple):
    """The state; traced under JAX. ``from_winds`` makes it, ``winds`` gives the winds back."""

    h: Any                  # depth of the cells, (rows, columns), m
    angular_momentum: Any   # depth of a u-cell times its angular momentum per unit mass, on the west faces, m3/s
    v: Any                  # northward wind on the row edges between the poles, (rows - 1, columns), m/s
    tracers: Any = ()       # depth x concentration of passive tracers, (n, rows, columns)


class StepFlux(NamedTuple):
    """What crossed the faces and what was lost."""

    x: Any          # eastward through the west faces, (rows, columns), m3/s
    y: Any          # northward through all row edges, 0 at the poles, (rows + 1, columns), m3/s
    removed: Any    # kinetic energy that the upwind part removed, per cell and unit density, m5/s3


# ------------------------------------------------------------------ state


def _rows(config, planet):
    return am.Rows.of(config.grid, planet.radius, config.lat_cut)


def _check_shapes(config, **fields):
    """Refuse fields whose shapes are not those of ``config``. Reads shapes only, so tracers pass."""
    for name, field in fields.items():
        wanted = (config.rows - (name == "v"), config.columns)
        if np.shape(field) != wanted and not (name == "ground" and np.shape(field) == ()):
            raise ValueError(f"{name} has shape {np.shape(field)}, but a config of {config.rows} rows and "
                             f"{config.columns} columns needs {wanted}")


def _check_state(state, config):
    _check_shapes(config, h=state.h, angular_momentum=state.angular_momentum, v=state.v)
    if tracers.none(state.tracers):
        return
    tracers.prepared(state.tracers, (config.rows, config.columns))      # for its message
    if config.columns % 2:
        raise ValueError(f"with tracers the number of columns must be even, so that a row goes on half way around "
                         f"beyond a pole; got {config.columns}")


def from_winds(h, u, v, config, planet):
    """The state for a depth h at the centres, u on the west faces and v on the row edges between the poles."""
    xp = namespace(h, u, v, planet.radius, planet.omega)
    h, u, v = (xp.asarray(q, dtype=xp.float64) for q in (h, u, v))
    _check_shapes(config, h=h, u=u, v=v)
    R = _rows(config, planet).R
    return SphereState(h, am.u_mass(h) * R * (u + planet.omega * R), v)


def winds(state, config, planet):
    """(u, v) in m/s, on the west faces and on the row edges between the poles."""
    _check_state(state, config)
    namespace(*state[:3], *planet)      # refuses single precision, which the products below would hide
    R = _rows(config, planet).R
    return state.angular_momentum / (am.u_mass(state.h) * R) - planet.omega * R, state.v


# ------------------------------------------------------------------ time


def _carried(rows, mass, q):
    """``mass`` q with the polar filter on q and again on the product, which holds the short waves of the mass too.

    The winds go into the mass fluxes this way and the accelerations into the forces. The map is its own transpose, so
    the pressure takes from the winds the energy that the fluxes bring to the depth."""
    return rows.smooth(mass * rows.smooth(q))


def tendency(state, config, planet, ground=0., *, tracer_room=None):
    """(rates, flux): the rates of change, a ``SphereState`` per second, and the :class:`StepFlux` of the state.

    ``ground`` is the height of the ground in m, a scalar or one value per cell. ``tracer_room``, an array like
    ``state.tracers``, is the most that may leave a cell per second; :func:`step` sets it. None is no bound, and it
    counts only for a tracer whose ``Transport`` in ``config.tracers`` has ``positive=True``."""
    _check_shapes(config, ground=ground)
    namespace(ground)
    u, v = winds(state, config, planet)
    rows = _rows(config, planet)
    mass = state.h * rows.area
    mass_u, mass_v = am.u_mass(mass), am.v_mass(mass)
    F, G = _carried(rows, mass_u, u) / rows.dx, am.with_zeros(_carried(rows, mass_v, v) / rows.dy)
    flow = am.advect(mass, u, v, F, G, planet.omega, rows, config.upwind)
    torque, force = am.push(mass, planet.g0 * (state.h + ground), rows)

    def tracer_rates(how, amounts, *room):
        def rate(amount, *room):
            c, choice = amount / state.h, (how.scheme, how.limiter)
            x, y = F * latlon.face_x(c, F, *choice), G * latlon.face_y(c, G, *choice)
            if room:
                cut = latlon.no_more_than(room[0] * rows.area, x, y)
                x, y = x * cut[0], y * cut[1]
            return -am.outflow(x, y) / rows.area

        return tracers.each(rate, amounts, *(room if how.positive else ()))

    moved = tracers.by_choice(tracer_rates, config.tracers, state.tracers,
                              *(() if tracer_room is None else (tracer_room,)))
    rates = SphereState(-am.outflow(F, G) / rows.area,
                        (flow.angular_momentum + _carried(rows, mass_u, torque / mass_u)) / rows.area,
                        (flow.v_momentum + _carried(rows, mass_v, (flow.turning + force) / mass_v)) / mass_v, moved)
    return rates, StepFlux(F, G, flow.removed)


def step(state, config, planet, dt, ground=0.):
    """(state, flux) after one Wicker-Skamarock RK3 step of ``dt`` seconds.

    ``flux`` is that of the last stage, so the depth changes by -dt times the net outflow of ``flux`` over the area of a
    cell, r^2 cos(phi) dphi dlambda, to round-off."""
    if not tracers.none(state.tracers):
        state = state._replace(tracers=tracers.prepared(state.tracers, (config.rows, config.columns)))
    cut = np.any(tracers.positive(config.tracers)) and not tracers.none(state.tracers)
    room = state.tracers / dt if cut else None
    return ws_rk3(state, lambda stage: tendency(stage, config, planet, ground, tracer_room=room), dt)


def max_stable_dt(state, config, planet, *, safety=.8):
    """``safety`` times an estimate of the longest stable RK3 step for ``state``, s.

    The limit is sqrt(3) over the largest sum, over the cells, of the frequencies of the wind, |u|/dx + |v|/dy, and of
    gravity waves on the turning planet, sqrt((2 Omega)^2 + 4 g h (1/dx^2 + 1/dy^2)). The polar filter holds the waves
    to their dx at ``lat_cut``, or in the last row if that comes first. It lets the broad flow over a pole pass, so u,
    filtered, counts with the dx of its own row: with a wind W over a pole the step falls as the square of the spacing,
    to r dphi dlambda sqrt(3) / (2 W). Tracers feel the wind alone, but their scheme may allow less than sqrt(3)
    (``latlon_transport.COURANT``); if the state has any, the step suits them too. An estimate, not a guarantee."""
    u, v = winds(state, config, planet)
    xp = namespace(state.h, *planet)
    rows = _rows(config, planet)
    dx_cut = planet.radius * np.cos(min(config.lat_cut, abs(config.latitudes).max())) * rows.dlam
    speed_v = am.with_zeros(abs(v)) / rows.dy
    wind = abs(rows.smooth(u)) / rows.dx + xp.maximum(speed_v[1:], speed_v[:-1])
    wave = xp.sqrt((2 * planet.omega)**2 + 4 * planet.g0 * xp.max(state.h) * (1 / dx_cut**2 + 1 / rows.dy**2))
    frequency = (xp.max(wind) + wave) / 3**.5
    if not tracers.none(state.tracers):
        strictest = min(latlon.COURANT[how.scheme]
                        for how in tracers.choices(config.tracers, len(state.tracers)))
        frequency = xp.maximum(frequency, xp.max(wind) / strictest)
    return safety / frequency


def _step(state, t, dt, traced, static):
    planet, ground = traced
    return step(state, *static, planet, dt, ground)


def _health(xp, state):
    healthy = xp.all(state.h > 0)
    for field in state[:3]:
        healthy = healthy & xp.all(xp.isfinite(field))
    # Without tracers the same value again: a constant True would not be traced under vmap, where the guard is skipped.
    return healthy, healthy if tracers.none(state.tracers) else tracers.finite(state.tracers)


def _guard(n, dt, healthy, tracers_finite):
    if bool(healthy) and bool(tracers_finite):
        return
    if bool(healthy):
        raise FloatingPointError(f"step {n}: a tracer is not finite, but the water is (t = {n * dt:.6g} s); correct "
                                 "the initial tracers")
    if n == 0:
        raise FloatingPointError("step 0: the initial state has a field that is not finite or a cell without water; "
                                 "correct the state (does the ground reach above the surface?)")
    raise FloatingPointError(f"step {n}: a field is no longer finite or a cell ran dry (t = {n * dt:.6g} s). The run "
                             "became unstable: reduce dt, or raise upwind if it is below 1.")


def _text(x):
    """``x`` for a message; a tracer has no float."""
    try:
        return f"{float(x):.6g}"
    except Exception:  # a JAX tracer
        return str(x)


def run(state, config, planet, dt, nsteps, *, ground=0., save_every=None, check_every=200, snapshot=None):
    """Advance ``state`` by ``nsteps`` steps of ``dt`` seconds; returns ``climt_fv.driver.RunResult``.

    A NumPy state runs a Python loop, a JAX state a jitted scan with ``config`` static and ``planet`` and ``ground``
    traced. Snapshots are the states after steps save_every, 2 save_every, ..., passed through ``snapshot``. The
    result's ``flux`` is the :class:`StepFlux` of the last step.

    Raises ValueError before stepping if a shape is not that of ``config`` or if ``dt`` exceeds
    ``max_stable_dt(..., safety=1)`` of the initial state, and FloatingPointError("step n: ...") if a check, at step 0
    and at least every ``check_every`` steps, finds a field that is not finite or a cell without water."""
    driver.check_schedule(nsteps, save_every, check_every)
    _check_state(state, config)
    _check_shapes(config, ground=ground)
    namespace(*state[:3], ground, *planet)
    state = SphereState(*state)._replace(
        tracers=tracers.prepared(state.tracers, (config.rows, config.columns),
                                 positive=tracers.positive(config.tracers)))
    _guard(0, dt, *_health(namespace(*state), state))
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_text(dt)}")
    limit = max_stable_dt(state, config, planet, safety=1.)
    if not dt <= limit:
        raise ValueError(f"dt = {_text(dt)} s exceeds the stability limit max_stable_dt(state, config, planet, "
                         f"safety=1) = {_text(limit)} s; use a shorter step, dt <= {_text(.8 * limit)} s")
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, ground),
                      static=(config,), save_every=save_every, check_every=check_every, snapshot=snapshot)


# ------------------------------------------------------------------ diagnostics


def energy(state, config, planet, ground=0.):
    """(kinetic, potential) energy of the globe per unit density, m5/s2."""
    u, v = winds(state, config, planet)
    _check_shapes(config, ground=ground)
    mass = state.h * _rows(config, planet).area
    xp = namespace(*state, ground, *planet)
    kinetic = .5 * (xp.sum(am.u_mass(mass) * u**2) + xp.sum(am.v_mass(mass) * v**2))
    return kinetic, planet.g0 * xp.sum(mass * (.5 * state.h + ground))


def total_angular_momentum(state, config, planet):
    """(of the winds, of the planet's rotation) of the globe per unit density, m5/s."""
    u, _ = winds(state, config, planet)
    rows = _rows(config, planet)
    xp, mass = namespace(*state, *planet), am.u_mass(state.h * rows.area)
    return xp.sum(mass * rows.R * u), planet.omega * xp.sum(mass * rows.R**2)


def tracer_totals(state, config, planet):
    """The amount of each tracer on the globe, the unit of the concentration x m3; ``()`` without tracers."""
    _check_state(state, config)
    area = _rows(config, planet).area
    return tracers.each(lambda amount: namespace(amount, *planet).sum(amount * area), state.tracers)


def vorticity(state, config, planet):
    """Relative vorticity at the corners, (rows + 1, columns), 1/s: the first and last rows are the poles."""
    u, v = winds(state, config, planet)
    return cgrid.corner_vorticity(u, am.with_zeros(v), _metrics(config.grid)) / planet.radius


def potential_enstrophy(state, config, planet):
    """Potential enstrophy of the globe per unit density, m/s2. h goes to the corners by area."""
    m, h_u = _metrics(config.grid), am.u_mass(state.h)
    xp = namespace(*state, *planet)
    share = m.area * h_u
    h_corner = xp.concatenate([h_u[:1], (share[1:] + share[:-1]) / (m.area[1:] + m.area[:-1]), h_u[-1:]])
    absolute = vorticity(state, config, planet) + 2 * planet.omega * np.sin(config.grid.lat_edges)[:, None]
    return .5 * planet.radius**2 * xp.sum(m.corner_area * absolute**2 / h_corner)
