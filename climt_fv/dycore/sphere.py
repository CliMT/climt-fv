"""The hydrostatic dynamical core on a rotating sphere; docs/dycore_sphere.md says how to use it.

One layer of shallow water per level, coupled by pressure and by the exchange of mass between layers. The transport of
mass and momentum along the ground is that of :mod:`climt_fv.angular_momentum`, the column that of the box
(:mod:`climt_fv.dycore`). Shallow atmosphere, explicit steps, NumPy and JAX. Level 0 is at the top, row 0 in the south.

In space mass, water, angular momentum (but for the push of the ground) and energy close to round-off, with the polar
filter and any limiter on. For energy that is because all the work that a flux does and no force pays for, and all that
the upwind faces take from the winds, goes back to the air as heat. Over a time step mass, water and angular momentum
still close; energy changes at the third order of RK3. Potential vorticity and entropy are not conserved.
"""

import functools
from dataclasses import InitVar, dataclass, replace
from typing import Any, NamedTuple

import numpy as np

from .. import angular_momentum as am
from .. import driver
from .. import latlon_transport as latlon
from .. import tracers
from .._transport_options import Allowed, OldName, changed, scheme_edit, settle, tracer_options
from .._xp import namespace
from ..grids import LatLonGrid
from ..integrate import ws_rk3
from ..transport import BOUNDED, UNLIMITED, Transport
from .config import _LIMITERS, _SCHEMES, layer_mean, level_value, limiter_pair, tracer_levels, with_ends
from .model import _text
from .motion import by_height, by_mass
from .sources import (Sources, _check_directions, _check_fields, _check_is_sources, _check_tracers, _check_waters,
                      _tracer_rate, heat_left)
from .thermo import balanced_temperature, enthalpies, gibbs, mixture, per_water, sigma

#: What the polar filter smooths, see :class:`SphereConfig`.
POLAR_FILTERS = ("winds", "fluxes")

# The schemes that the faces of the sphere take.
_SPHERE_SCHEMES = tuple(s for s in _SCHEMES if s in latlon.SCHEMES)
# Of less than this a cell may keep up to 1e-150 below 0, which ``latlon_transport`` counts as nothing.
_LEAST_HELD = 1e-136


@functools.lru_cache(maxsize=32)
def _grid(rows, columns):
    """The grid of radius 1. One object per shape: the polar filter keeps its response by the grid's identity."""
    lat = -np.pi / 2 + (np.arange(rows) + .5) * np.pi / rows
    return LatLonGrid.from_latitudes(np.degrees(lat), columns, radius=1.)


def _limit(fields, limiter):
    """The old option ``limiter``. One for the waters also kept them at or above 0."""
    fields = limiter_pair("the waters")(fields, limiter)
    return changed(fields, ("water",), positive=fields["water"].limiter is not None)


@dataclass(frozen=True)
class SphereConfig:
    """Shape and scheme choices of a run; hashable, so static under ``jit``.

    ``rows`` of equal width lie between the poles, the first one in the south. ``columns`` is 2 ``rows`` if None, and
    even, because beyond a pole a row goes on half way around the globe. ``upwind``, from 0 (centred) to 1 (third
    order), scales the part of the winds' face values that damps grid-scale waves. ``lat_cut`` (radians) is where the
    polar filter starts.

    ``polar_filter`` says what the filter smooths besides the pressure force. "winds": the winds that carry the mass. A
    broad wind over a pole passes it, and the time in which that crosses the narrow cells bounds the step. "fluxes": the
    fluxes of mass, entropy, waters and tracers, and the whole acceleration, so that the step falls with the spacing and
    not with its square. The work that it withholds from the winds is spread along each row as heat. The filter can
    then carry a tracer out of its range near the poles, whatever its limiter; it does not make water negative.

    ``entropy``, ``water`` and ``tracers``, each a ``climt_fv.Transport``, say how these are carried; None is
    ``UNLIMITED``, ``replace(BOUNDED, positive=True)`` and ``BOUNDED``. ``tracers`` can also be a tuple with one for
    each tracer. The limiters are None, "monotone" and "colella_sekora", which spares smooth peaks. With
    ``positive=True``, for water and tracers, a step takes no more out of a cell than was there at its start, so that
    none becomes negative; a ``water`` of your own needs it too: ``replace(BOUNDED, scheme="upwind5", positive=True)``.
    Under "monotone" the top and the lowest layer keep the slope of a tracer only where the profile goes on beside them
    (``config.tracer_levels``), so that beside sharp edges a tracer can leave its range there.

    ``scalar_scheme`` (of all three), ``limiter`` (of entropy and the waters, or a pair with one for each; one for the
    waters also sets their ``positive``), ``tracer_limiter`` and ``tracer_positive`` are old names, for one release.
    They can be given and not read."""

    levels: int
    rows: int
    columns: int = None
    upwind: float = 1.
    scalar_scheme: InitVar[str] = OldName("scalar_scheme", "config.entropy, .water and .tracers")
    limiter: InitVar[str | tuple | None] = OldName("limiter", "config.entropy.limiter and config.water.limiter")
    lat_cut: float = np.pi / 4
    tracer_limiter: InitVar[str | None] = OldName("tracer_limiter", "config.tracers.limiter")
    tracer_positive: InitVar[bool] = OldName("tracer_positive", "config.tracers.positive")
    polar_filter: str = "winds"
    entropy: Transport = None
    water: Transport = None
    tracers: Transport = None

    def __post_init__(self, scalar_scheme, limiter, tracer_limiter, tracer_positive):
        scheme = scheme_edit("scalar_scheme", ("entropy", "water", "tracers"), _SPHERE_SCHEMES)
        settle(self, {"entropy": UNLIMITED, "water": replace(BOUNDED, positive=True), "tracers": BOUNDED},
               {"entropy": Allowed(_SPHERE_SCHEMES, _LIMITERS, False, "it has either sign"),
                "water": Allowed(_SPHERE_SCHEMES, _LIMITERS, True),
                "tracers": Allowed(_SPHERE_SCHEMES, _LIMITERS, True)},
               {"scalar_scheme": (scalar_scheme, scheme), "limiter": (limiter, _limit),
                **tracer_options(tracer_limiter, tracer_positive, _LIMITERS)})
        if self.columns is None:
            object.__setattr__(self, "columns", 2 * self.rows)
        for name in ("levels", "rows", "columns"):
            value = getattr(self, name)
            if isinstance(value, bool) or value != int(value) or value < 4:
                raise ValueError(f"{name} must be an integer of at least 4, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.columns % 2:
            raise ValueError("columns must be even, so that a row goes on half way around beyond a pole; got "
                             f"{self.columns}")
        if not 0 <= self.upwind <= 1:
            raise ValueError(f"upwind must lie between 0 (centred) and 1 (third-order upwind), got {self.upwind!r}")
        if not 0 < self.lat_cut <= np.pi / 2:
            raise ValueError(f"lat_cut must lie in (0, pi/2] radians, got {self.lat_cut!r}")
        if self.polar_filter not in POLAR_FILTERS:
            raise ValueError(f"polar_filter must be one of {POLAR_FILTERS}, got {self.polar_filter!r}")
        object.__setattr__(self, "upwind", float(self.upwind))
        object.__setattr__(self, "lat_cut", float(self.lat_cut))

    @property
    def grid(self):
        """The ``LatLonGrid`` of radius 1."""
        return _grid(self.rows, self.columns)

    @property
    def latitudes(self):
        """Latitudes of the centres of the cells, where all but v is, radians."""
        return self.grid.lat

    @property
    def latitude_edges(self):
        """Latitudes of the row edges between the poles, where v is, radians."""
        return self.grid.lat_edges[1:-1]

    @property
    def longitudes(self):
        """Longitudes of the centres, where all but u is, radians. u is half a cell further west."""
        return self.grid.lon

    @property
    def shape(self):
        """(levels, rows, columns)."""
        return self.levels, self.rows, self.columns


class SphereColumn(NamedTuple):
    """What the layers lie in; traced under JAX."""

    p_top: Any      # pressure at the lid, Pa
    shares: Any     # share of each layer in a change of the column's mass, (levels, 1, 1), summing to 1
    ground: Any     # height of the ground, m, () or (rows, columns)


class SphereState(NamedTuple):
    """The state per unit area; traced under JAX. ``from_winds`` makes it; ``winds`` and ``air`` read it."""

    mass: Any               # of everything, (levels, rows, columns), kg/m2
    angular_momentum: Any   # mass of a u-cell times R (u + Omega R), on the west faces, kg/s
    v: Any                  # on the row edges between the poles, (levels, rows - 1, columns), m/s
    entropy: Any            # mass x sigma, J/K/m2
    water: tuple = ()       # (), (vapour,) or (vapour, *condensates), kg/m2
    tracers: Any = ()       # mass x mixing ratio of passive tracers, (n, levels, rows, columns)


class Air(NamedTuple):
    """What hydrostatic balance gives."""

    p: Any      # in the layers, Pa
    p_i: Any    # on the levels + 1 interfaces, Pa
    T: Any      # K
    z: Any      # of the interfaces, m


class Report(NamedTuple):
    """What a tendency knows besides the rates."""

    F: Any          # eastward mass flux through the west faces, kg/s
    G: Any          # northward through all row edges, kg/s
    down: Any       # downward through the interfaces, kg/m2/s
    heat: Any       # returned to the air, W/m2 per layer, without that of sources
    removed: Any    # the part of it that is kinetic energy removed by the upwind faces, W/m2 per layer
    torque: Any     # push of the ground on the air, N m


# ------------------------------------------------------------------ state


def rows_of(config, planet):
    """The :class:`climt_fv.angular_momentum.Rows` of the grid on ``planet``. Make them inside a jitted function."""
    return am.Rows.of(config.grid, planet.radius, config.lat_cut)


def _check_shapes(config, column=None, **fields):
    """Refuse fields and a column whose shapes are not those of ``config``. Reads shapes only, so tracers pass."""
    nz, ny, nx = config.shape
    wanted = {"v": [(nz, ny - 1, nx)]}
    if column is not None:
        fields.update({"column.shares": column.shares, "column.ground": column.ground})
        wanted.update({"column.shares": [(nz, 1, 1)], "column.ground": [(ny, nx), ()]})
    for name, field in fields.items():
        shapes = wanted.get(name, [config.shape])
        if np.shape(field) not in shapes:
            raise ValueError(f"{name} has shape {np.shape(field)}, but a config of {nz} levels, {ny} rows and {nx} "
                             f"columns needs {shapes[0]}")


def _check(state, config, column=None):
    _check_shapes(config, column, **dict(zip(state._fields[:4], state)),
                  **{f"water[{n}]": water for n, water in enumerate(state.water)})
    tracers.prepared(state.tracers, config.shape)       # for its message


def from_winds(mass, u, v, T, water, config, planet, column):
    """The state of layers of ``mass`` (kg/m2) with the ``water`` in them, winds u on the west faces and v on the row
    edges between the poles (m/s), and temperatures ``T`` (K) at the pressures that the mass gives."""
    xp = namespace(mass, u, v, T, *water, *planet)
    mass, u, v, T, *water = (xp.asarray(q, dtype=xp.float64) for q in (mass, u, v, T, *water))
    _check_shapes(config, column, mass=mass, u=u, v=v, T=T, **{f"water[{n}]": q for n, q in enumerate(water)})
    R = rows_of(config, planet).R
    p_i = interface_pressure(mass, planet, column)
    s = sigma(T, .5 * (p_i[1:] + p_i[:-1]), mass, water, planet)
    return SphereState(mass, am.u_mass(mass) * R * (u + planet.omega * R), v, mass * s, tuple(water))


def winds(state, config, planet):
    """(u, v) in m/s, on the west faces and on the row edges between the poles."""
    R = rows_of(config, planet).R
    return state.angular_momentum / (am.u_mass(state.mass) * R) - planet.omega * R, state.v


def interface_pressure(mass, planet, column):
    """Pressure on the interfaces, Pa: that at the lid and the weight above."""
    xp = namespace(mass, column.p_top, planet.g0)
    return column.p_top + planet.g0 * xp.concatenate([xp.zeros_like(mass[:1]), xp.cumsum(mass, axis=0)])


def air(state, planet, column):
    """The :class:`Air` of ``state``: pressure, temperature and heights in hydrostatic balance, without iteration."""
    xp = namespace(state.mass, state.entropy, *state.water, column.p_top, column.ground, *planet)
    p_i = interface_pressure(state.mass, planet, column)
    p = .5 * (p_i[1:] + p_i[:-1])
    T = balanced_temperature(state.mass, state.entropy, state.water, p, planet)
    depth = mixture(state.mass, state.water, planet)[0] * T / p * state.mass
    z = xp.concatenate([xp.cumsum(depth[::-1], axis=0)[::-1], xp.zeros_like(depth[:1])]) + column.ground
    return Air(p, p_i, T, z)


# ------------------------------------------------------------------ helpers


def _west(q):
    return namespace(q).roll(q, 1, -1)


def _east(q):
    return namespace(q).roll(q, -1, -1)


def _north(q):
    """Differences between neighbouring rows, on the edges between them."""
    return q[..., 1:, :] - q[..., :-1, :]


def _to_cells(x, y):
    """Amounts on the west faces and on the row edges between the poles, half to each cell beside."""
    y = am.with_zeros(y)
    return .5 * (x + _east(x) + y[..., 1:, :] + y[..., :-1, :])


def kinetic(state, config, planet):
    """Kinetic energy of the winds in the layers, J/kg: of each wind half to each cell beside its face."""
    return _kinetic(*winds(state, config, planet))


def _kinetic(u, v):
    return _to_cells(.5 * u**2, .5 * v**2)


# ------------------------------------------------------------------ sources


class _Slopes(NamedTuple):
    """Energy that a layer gains per kg that arrives, at its own temperature, wind and height, J/kg."""

    mass: Any
    water: tuple


def _known_not_zero(field):
    """Whether ``field`` is not 0 somewhere; no if JAX does not know its values yet."""
    try:
        return bool(np.any(np.asarray(field) != 0))
    except Exception:       # a tracer
        return False


def _fitted(sources, state, config):
    """``sources`` with every field in full shape and ``force_w`` 0; refuses those that do not fit ``state``."""
    _check_is_sources(sources)
    _check_waters(state.water, sources.water, "the state", "the sources")
    faces = config.shape, (config.levels, config.rows - 1, config.columns)
    _check_directions(faces, sources.momentum, "the state", "the sources")
    _check_fields(sources, config.shape, faces)
    _check_tracers(state.tracers, sources.tracers, "the state", "sources.tracers")
    if _known_not_zero(sources.force_w):
        raise ValueError("sources.force_w must be 0 on the sphere: it is hydrostatic, so there is no w to push")
    along_x, along_v = sources.momentum
    namespace(state.mass, sources.mass, *sources.water, along_x, along_v, sources.energy, *sources.tracers)
    layers = 0 * state.mass
    return Sources(sources.mass + layers, tuple(water + layers for water in sources.water),
                   (along_x + layers, along_v + 0 * state.v), sources.energy + layers, 0.,
                   _tracer_rate(sources.tracers, state))


def _pushed_and_heated(sources, state, at, u, g, config, planet, rows):
    """(rate of v, m/s2, heat, W/m2) by ``sources``, already fitted, in the air ``at`` with the Gibbs energies ``g``.

    Mass that arrives brings a wind of 0 unless the source gives it momentum, so ``momentum`` less what the mass has at
    the wind it finds pushes the wind, and this does work."""
    area, v = rows.area, state.v
    arrives = sources.mass * area
    along_x, along_v = sources.momentum
    torque = along_x * area - am.u_mass(arrives) * rows.R * (u + planet.omega * rows.R)
    push = along_v * am.v_mass(area + 0 * arrives) - am.v_mass(arrives) * v
    g_dry, *g_water = g
    slopes = _Slopes(planet.g0 * layer_mean(at.z) + g_dry + _kinetic(u, v),
                     tuple(each - g_dry for each in per_water(*g_water, state.water)))
    heat = heat_left(sources, slopes, _to_cells(u * torque / rows.R, v * push) / area)
    return push / am.v_mass(state.mass * area), heat


# ------------------------------------------------------------------ motion


def _exchange(F, G, area, column, arrives=0.):
    """(mass that each cell loses along the ground, less what ``arrives`` from sources; mass that sinks through the
    interfaces), kg/m2/s: what keeps each layer's share of a change of the column's mass."""
    lost = am.outflow(F, G) / area - arrives
    xp = namespace(lost, column.shares)
    uneven = lost - column.shares * xp.sum(lost, axis=0)
    return lost, with_ends(-xp.cumsum(uneven, axis=0)[:-1])


def _mass_fluxes(cell, u, v, rows, config):
    """((F, G), (F, G) after the filter of the fluxes, the filters of flows through the west faces and through the row
    edges), kg/s. With ``polar_filter="winds"`` the fluxes are those of filtered winds and nothing more is filtered."""
    if config.polar_filter == "winds":
        fluxes = am.mass_fluxes(cell, u, v, rows)
        return fluxes, fluxes, (lambda q: q, lambda q: q)

    def smooth_y(q):
        return am.with_zeros(rows.smooth(q[..., 1:-1, :]))
    F, G = am.u_mass(cell) * u / rows.dx, am.with_zeros(am.v_mass(cell) * v / rows.dy)
    return (F, G), (rows.smooth(F), smooth_y(G)), (rows.smooth, smooth_y)


def tendency(state, config, planet, column, sources=None, *, room=None, tracer_room=None, return_heat=True):
    """(rates, report): the rates of change by the motion and by ``sources``, a ``SphereState`` per second, and the
    :class:`Report`.

    ``sources`` is None or a :class:`climt_fv.dycore.sources.Sources` whose ``momentum`` is (angular momentum per area
    on the west faces, kg/s2, momentum per area on the row edges between the poles, N/m2) and whose ``force_w`` is 0
    (one whose value JAX does not know yet is ignored); :mod:`climt_fv.dycore.sphere_sources` makes them. The energy
    changes by ``sources.energy``: a layer warms by what is left of it
    (:func:`climt_fv.dycore.sources.heat_left`). The polar filter does not act on what they do to the winds.

    ``room`` holds, for each water, the most that may leave a cell, kg/m2/s; :func:`step` sets it. None is no bound, and
    it counts only with ``config.water.positive``. ``tracer_room`` is the same for the tracers, one array like
    ``state.tracers``, and counts for those whose ``Transport`` has ``positive=True``. ``return_heat=False`` leaves the
    returned heat out of the entropy: then energy is not conserved. It is for negative controls only."""
    _check(state, config, column)
    xp = namespace(*state[:4], *state.water, *state.tracers, *column, *planet)
    if sources is not None:
        sources = _fitted(sources, state, config)
    arrives = 0. if sources is None else sources.mass
    rows = rows_of(config, planet)
    area, mass, v = rows.area, state.mass, state.v
    at = air(state, planet, column)
    depth = at.z[:-1] - at.z[1:]
    u, cell = winds(state, config, planet)[0], mass * area

    # mass
    (F_0, G_0), (F, G), (smooth_x, smooth_y) = _mass_fluxes(cell, u, v, rows, config)
    G_in = G[..., 1:-1, :]
    lost, down = _exchange(F, G, area, column, arrives)
    mass_rate = -lost - (down[1:] - down[:-1])

    # entropy and water, with the energy that their fluxes and that of the mass climb
    g_dry, *g_water = g = gibbs(at.T, at.p, planet)
    static = planet.g0 * layer_mean(at.z) + g_dry
    paid_x, paid_y, climb_z = F * (static - _west(static)), G_in * _north(static), static[1:] - static[:-1]
    rates = []

    def carry(c, how):
        """What the air carries of c, as ``how`` says, through the west faces and the row edges, kg/s times the unit
        of c."""
        broad = smooth_x(c)
        return (smooth_x(F_0 * latlon.face_x(broad, F_0, how.scheme, how.limiter)),
                smooth_y(G_0 * latlon.face_y(broad, G_0, how.scheme, how.limiter)))

    def moved(on_x, on_y, levels):
        """The rate of change of what flows like this through the sides and has these values between the layers."""
        sinking = with_ends(down[1:-1] * levels)
        return -am.outflow(on_x, on_y) / area - (sinking[1:] - sinking[:-1])

    def cut_to(room, on_x, on_y, levels):
        """The same flows, cut so that no cell loses more than ``room``, kg/m2/s."""
        sink = down[1:-1] * levels * area
        if config.polar_filter == "winds":
            cut = latlon.no_more_than(room * area, on_x, on_y, sink)
            return on_x * cut[0], on_y * cut[1], levels * cut[2]
        # Air may cross several of the narrow cells in a step. So there the bound along a row is not for each cell but
        # for the row, and a flow along it mends the cells that would lose too much.
        narrow = (abs(config.latitudes) > config.lat_cut)[:, None]
        cut = latlon.no_more_than(room * area, xp.where(narrow, 0., on_x), on_y, sink)
        on_x, on_y, levels = xp.where(narrow, on_x, on_x * cut[0]), on_y * cut[1], levels * cut[2]
        left = (room + moved(on_x, on_y, levels)) * area
        return on_x + xp.where(narrow, latlon.mending(left), 0.), on_y, levels

    slopes = (at.T, *(g - g_dry for g in per_water(*g_water, state.water)))
    for n, (total, slope) in enumerate(zip((state.entropy, *state.water), slopes, strict=True)):    # 0 is entropy
        c, how = total / mass, config.water if n else config.entropy
        on_x, on_y = carry(c, how)
        levels = level_value(c, down[1:-1], how.scheme, how.limiter, positive_ends=n > 0 and how.limiter is not None)
        if n == 0:
            levels = by_height(levels, c, depth, how.limiter)
        elif how.positive and room is not None:
            # before the energy is counted, so that the budget closes with the flows as they are
            on_x, on_y, levels = cut_to(room[n - 1], on_x, on_y, levels)
        paid_x = paid_x + on_x * (slope - _west(slope))
        paid_y = paid_y + on_y[..., 1:-1, :] * _north(slope)
        climb_z = climb_z + levels * (slope[1:] - slope[:-1])
        rates.append(moved(on_x, on_y, levels))

    def rates_of_tracers(how, amounts, *room):
        def rate(amount, *room):
            c = amount / mass
            values = (*carry(c, how), tracer_levels(c, down[1:-1], how.scheme, how.limiter))
            return moved(*(cut_to(*room, *values) if room else values))

        return tracers.each(rate, amounts, *(room if how.positive else ()))

    tracer_rates = tracers.by_choice(rates_of_tracers, config.tracers, state.tracers,
                                     *(() if tracer_room is None else (tracer_room,)))

    # advection of the winds
    flow = am.advect(cell, u, v, F, G, planet.omega, rows, config.upwind)
    a_rate, removed_u = _carry_u_down(u, am.u_mass(down * area)[1:-1], planet.omega, rows, config)
    v_force, removed_v = _carry_down(v, am.v_mass(down * area)[1:-1], config)
    removed = flow.removed + _to_cells(layer_mean(with_ends(removed_u)), layer_mean(with_ends(removed_v)))

    # pressure: a difference of face values, so that only the ground exerts a torque
    column_force = at.p * depth
    m_u, m_v = am.u_mass(mass), am.v_mass(mass)
    on_slope = .5 * (at.p_i + _west(at.p_i)) * (at.z - _west(at.z))
    force_x = (column_force - _west(column_force) + on_slope[1:] - on_slope[:-1]) / m_u
    on_slope_y = am.v_mass(at.p_i) * _north(at.z)
    force_y = (_north(column_force) + on_slope_y[1:] - on_slope_y[:-1]) / m_v
    torque = -am.u_mass(cell) * force_x / rows.dlam
    push_v = flow.turning - am.v_mass(cell) * force_y / rows.dy

    moved_a, moved_v = flow.angular_momentum + a_rate, flow.v_momentum + v_force
    if config.polar_filter == "winds":
        new_a, new_v, held = moved_a + rows.smooth(torque), moved_v + rows.smooth(push_v), 0.
    else:
        # All of the acceleration is filtered, but not what a change of mass brings at the same wind. What the mass of
        # the sources brings is in their own momentum, so it does not count here.
        with_mass = rows.R * (u + planet.omega * rows.R) * am.u_mass((mass_rate - arrives) * area)
        new_a = rows.smooth(moved_a + torque - with_mass) + with_mass
        new_v = rows.smooth(moved_v + push_v)
        # The work withheld from the winds. Left in the cells beside, it would be moved by no filter and shorten the
        # step, so it goes to the whole row, by mass.
        held = _to_cells(u * (moved_a - new_a) / rows.R - F * force_x,
                         v * (moved_v - new_v) + G_in * rows.dy / am.v_mass(cell) * push_v)
        held = xp.sum(held, axis=-1, keepdims=True) * cell / xp.sum(cell, axis=-1, keepdims=True)

    unpaid = _to_cells(paid_x - F * force_x, paid_y - G_in * force_y)
    heat = (removed + held - unpaid) / area - by_mass(down[1:-1] * climb_z, mass)
    if return_heat:
        rates[0] = rates[0] + heat / at.T
    new = SphereState(mass_rate, new_a / area, new_v / am.v_mass(cell), rates[0], tuple(rates[1:]), tracer_rates)
    if sources is not None:
        push, warming = _pushed_and_heated(sources, state, at, u, g, config, planet, rows)
        new = SphereState(new.mass, new.angular_momentum + sources.momentum[0], new.v + push,
                          new.entropy + warming / at.T,
                          tuple(rate + brought for rate, brought in zip(new.water, sources.water, strict=True)),
                          new.tracers if tracers.none(state.tracers) else new.tracers + sources.tracers)
    return new, Report(F, G, down, heat, removed / area, -xp.sum(on_slope[-1] * area) / rows.dlam)


def _carry_down(c, flux, config):
    """(force, energy removed on the interfaces) of c on layers moved by ``flux`` (kg/s, down) between them."""
    step, extra = _extra(c, flux, config)
    centred, beyond = with_ends(flux * step), with_ends(extra)
    return -layer_mean(centred) - (beyond[1:] - beyond[:-1]), -extra * step


def _carry_u_down(u, flux, omega, rows, config):
    """The same for the angular momentum per unit mass, in flux form, from the wind u: R is that of the row."""
    step, extra = _extra(u, flux, config)
    carried = with_ends(rows.R * (.5 * flux * (u[1:] + u[:-1]) + extra) + flux * omega * rows.R**2)
    return -(carried[1:] - carried[:-1]), -extra * step


def _extra(c, flux, config):
    """(difference of the layers, flux x (face value - mean))."""
    mean = .5 * (c[1:] + c[:-1])
    return c[1:] - c[:-1], config.upwind * flux * (level_value(c, flux, "upwind3") - mean)


# ------------------------------------------------------------------ time


def step(state, config, planet, column, dt, sources=None):
    """(state, report) after one Wicker-Skamarock RK3 step of ``dt`` seconds. The :class:`Report` is that of the last
    stage, so the mass changes by -dt times the divergence of its fluxes to round-off, and by dt times that of
    ``sources``.

    ``sources``, as in :func:`tendency`, are held over the step: mass, waters, tracers and, with the torque of the
    ground, angular momentum change by exactly ``dt`` times what they bring. The heat that is left of their energy
    depends on the state and is computed at every stage, so the energy follows theirs to second order in ``dt``. The cut
    of waters and tracers with ``positive=True`` leaves room for what sources take; those that take more than there is
    leave less than nothing."""
    if not tracers.none(state.tracers):
        state = state._replace(tracers=tracers.prepared(state.tracers, config.shape))
    # every stage starts from here and goes no further than dt
    room = tuple(water / dt for water in state.water)
    cut = np.any(tracers.positive(config.tracers)) and not tracers.none(state.tracers)
    tracer_room = state.tracers / dt if cut else None
    if sources is not None:                 # the flows get what these leave
        sources = _fitted(sources, state, config)
        least = namespace(state.mass, sources.mass).minimum
        room = tuple(most + least(taken, 0.) for most, taken in zip(room, sources.water, strict=True))
        tracer_room = None if tracer_room is None else tracer_room + least(sources.tracers, 0.)
    new, report = ws_rk3(
        state, lambda stage: tendency(stage, config, planet, column, sources, room=room, tracer_room=tracer_room), dt)
    if config.polar_filter == "fluxes":     # the mending of a row leaves rounding, of either sign, in emptied cells
        if config.water.positive:
            new = new._replace(water=tuple(map(_without_rounding, new.water, state.water)))
        new = new._replace(tracers=tracers.mended(config.tracers, new.tracers, state.tracers, _without_rounding))
    if sources is not None and tracer_room is not None:     # a source that takes all leaves rounding too
        held = namespace(state.tracers).maximum(state.tracers, _LEAST_HELD)
        new = new._replace(tracers=tracers.mended(config.tracers, new.tracers, held))
    return new, report


def _without_rounding(after, before):
    """``after`` with 0 where it is below 0 by no more than rounding of the largest amount in the row."""
    xp = namespace(after, before)
    most = xp.max(xp.maximum(abs(after), abs(before)), axis=-1, keepdims=True)
    return tracers.without_rounding(after, 10 * most)


def max_stable_dt(state, config, planet, column, *, safety=.8, sources=None):
    """``safety`` times an estimate of the longest stable RK3 step for ``state``, s:

        1 / dt = (largest wind + waves) / sqrt(3) + max(|mass sinking per second| / mass of the lighter layer beside)

    with |u|/dx + |v|/dy for the wind and, for waves at the speed of sound c on a planet that turns with Omega, sqrt((2
    Omega)^2 + 4 c^2 (1/dx^2 + 1/dy^2)). Entropy, water and tracers feel the wind alone, but their scheme may allow less
    than sqrt(3) (``latlon_transport.COURANT``); the first term is at least that of those there are. The thickness of
    the layers does not matter to the waves; the last term counts where air rushes through a thin layer, also the air
    that ``sources`` make sink or rise by taking mass from one layer or bringing it to another. The polar filter holds
    the waves to their dx at ``lat_cut``. With ``polar_filter="winds"`` it lets the broad flow over a pole pass: a wind
    W over a pole alone allows radius dphi dlambda sqrt(3) / (2 W). So a climate run takes its step from the winds to
    come, not from air at rest. With "fluxes" the wind too is held, to 2 |u| / dx at ``lat_cut``. The 2 is there because
    the filter lets broad waves pass, which the wind carries faster than the shortest ones. An estimate, not a
    guarantee: cautious for wind over a pole, but air at rest blows up at 1.1 to 1.2 times it."""
    _check(state, config, column)
    u, v = winds(state, config, planet)
    xp = namespace(*state[:4], *state.water, *column, *planet)
    rows = rows_of(config, planet)
    R, cp = mixture(state.mass, state.water, planet)
    sound = xp.max(xp.sqrt(cp / (cp - R) * R * air(state, planet, column).T))
    narrowest = np.cos(min(config.lat_cut, np.abs(config.latitudes).max()))     # that the filter leaves alone
    dx_cut = planet.radius * narrowest * rows.dlam
    speed_v = am.with_zeros(abs(v)) / rows.dy
    if config.polar_filter == "winds":
        wind = abs(rows.smooth(u)) / rows.dx
    else:
        # a wave of n cells moves at u sin(2 pi / n) / dx, and the filter leaves no more than 2 / dx_cut of sin / dx
        wind = abs(u) * xp.minimum(1 / rows.dx, 2 / dx_cut)
    wind = xp.max(wind + xp.maximum(speed_v[..., 1:, :], speed_v[..., :-1, :]))
    waves = 2 * xp.sqrt(planet.omega**2 + sound**2 * (1 / dx_cut**2 + 1 / rows.dy**2))
    used = [config.entropy] + [config.water] * bool(state.water)
    used += tracers.choices(config.tracers, len(state.tracers))
    along = xp.maximum((wind + waves) / 3**.5, wind / min(latlon.COURANT[how.scheme] for how in used))
    arrives = 0. if sources is None else _fitted(sources, state, config).mass
    down = _exchange(*_mass_fluxes(state.mass * rows.area, u, v, rows, config)[1], rows.area, column, arrives)[1][1:-1]
    return safety / (along + xp.max(abs(down) / xp.minimum(state.mass[1:], state.mass[:-1])))


def _step(state, t, dt, traced, static):
    config, processes, forcing = static
    planet, column = traced
    sources = None if processes is None else processes(state, t, config, planet, column)
    new, report = step(state, config, planet, column, dt, sources)
    if forcing is None:
        return new, report
    forced = forcing(new, dt, config, planet, column)
    # so that a run can start from here again
    return forced._replace(tracers=tracers.mended(config.tracers, forced.tracers, new.tracers)), report


def _health(xp, state):
    """One number, since one per field can break ``jax.vmap`` (see ``driver.run``): 0 if all fields are finite and every
    layer has mass, 1 if only a tracer is not finite, else 2."""
    healthy = xp.all(state.mass > 0)
    for field in (*state[:4], *state.water):
        healthy = healthy & xp.all(xp.isfinite(field))
    return (xp.where(healthy, xp.where(tracers.finite(state.tracers), 0, 1), 2),)


def _guard(n, dt, wrong):
    wrong = int(wrong)
    if wrong == 0:
        return
    if wrong == 1:
        raise FloatingPointError(f"step {n}: a tracer is not finite, but the air is (t = {n * dt:.6g} s); correct "
                                 "the initial tracers or what the processes or the forcing do to them")
    if n == 0:
        raise FloatingPointError("step 0: the initial state has a field that is not finite or a layer without mass; "
                                 "correct the state")
    raise FloatingPointError(f"step {n}: a field is no longer finite or a layer has no mass (t = {n * dt:.6g} s). The "
                             "run became unstable, or a process took more than there was: reduce dt. Wind over a pole "
                             "shortens the longest step, and so does air that rushes through a thin layer; "
                             "max_stable_dt of a state shortly before, with its sources, says by how much.")


def run(state, config, planet, column, dt, nsteps, *, processes=None, forcing=None, save_every=None, check_every=200,
        snapshot=None):
    """Advance ``state`` by ``nsteps`` steps of ``dt`` seconds; returns ``climt_fv.driver.RunResult``.

    ``processes(state, t, config, planet, column) -> Sources`` gives what arrives in the step that starts at ``t``, as
    in :func:`step`; None is nothing. ``forcing(state, dt, config, planet, column) -> state`` acts after each step; None
    is none. What it leaves of a tracer with ``positive=True`` below 0 by rounding becomes 0. A NumPy state runs a
    Python loop, a JAX state a jitted scan with ``config``, ``processes`` and ``forcing`` static (compared by identity:
    a function made anew compiles anew) and ``planet`` and ``column`` traced. Snapshots are the states after steps
    save_every, 2 save_every, ..., passed through ``snapshot``. The result's ``flux`` is the :class:`Report` of the last
    step.

    Raises ValueError before stepping if a shape is not that of ``config``, if the column's shares do not sum to 1 or if
    ``dt`` exceeds ``max_stable_dt(..., safety=1)`` of the initial state and its sources, for which ``processes`` is
    called once more before the first step (so ``jax.vmap`` of ``run`` over something they use fails; ``vmap`` over
    :func:`step` works), and FloatingPointError("step n: ...") if a check, at step 0 and at least every ``check_every``
    steps, finds a field that is not finite or a layer without mass."""
    driver.check_schedule(nsteps, save_every, check_every)
    _check(state, config, column)
    state = SphereState(*state)._replace(
        tracers=tracers.prepared(state.tracers, config.shape, positive=tracers.positive(config.tracers)))
    _guard(0, dt, *_health(namespace(*state[:4], *state.water), state))
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_text(dt)}")
    whole = column.shares.sum()
    if not abs(whole - 1) < 1e-6:
        raise ValueError(f"the column's shares must sum to 1, got {_text(whole)}: divide them by their sum")
    first = None if processes is None or nsteps == 0 else processes(state, 0., config, planet, column)
    limit = max_stable_dt(state, config, planet, column, safety=1., sources=first)
    if dt > limit:
        given = "" if first is None else ", sources=..."
        raise ValueError(f"dt = {_text(dt)} s exceeds the stability limit max_stable_dt(state, config, planet, column, "
                         f"safety=1{given}) = {_text(limit)} s; use a shorter step, dt <= {_text(.8 * limit)} s")
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, column),
                      static=(config, processes, forcing), save_every=save_every, check_every=check_every,
                      snapshot=snapshot)


# ------------------------------------------------------------------ budgets


class Totals(NamedTuple):
    """Sums over the globe."""

    mass: Any               # kg
    water: tuple            # kg
    wind: Any               # angular momentum of the winds, kg m2/s
    rotation: Any           # and of the planet's rotation
    kinetic: Any            # J
    rest: Any               # internal and potential energy with the work against the lid, J
    tracers: Any = ()       # of each, the unit of the ratio x kg


def totals(state, config, planet, column):
    """The :class:`Totals` of ``state``. Without forcing the mass, the waters and the tracers stay to round-off, and
    over flat ground so does the sum of the two angular momenta; the energy, ``kinetic + rest``, changes by the error of
    the time scheme."""
    xp = namespace(*state[:4], *state.water, *state.tracers, *column, *planet)
    rows, at = rows_of(config, planet), air(state, planet, column)
    u, m_u, m_v = winds(state, config, planet)[0], am.u_mass(state.mass) * rows.area, am.v_mass(state.mass * rows.area)
    gas = mixture(state.mass, state.water, planet)[0]
    h_dry, *h_water = enthalpies(at.T, planet)
    rest = state.mass * (planet.g0 * layer_mean(at.z) + h_dry - gas * at.T)
    rest = rest + sum(m * (h - h_dry) for m, h in zip(state.water, per_water(*h_water, state.water), strict=True))
    return Totals(xp.sum(state.mass * rows.area), tuple(xp.sum(w * rows.area) for w in state.water),
                  xp.sum(m_u * rows.R * u), planet.omega * xp.sum(m_u * rows.R**2),
                  .5 * (xp.sum(m_u * u**2) + xp.sum(m_v * state.v**2)),
                  xp.sum(rest * rows.area) + column.p_top * xp.sum(at.z[0] * rows.area),
                  tracers.each(lambda amount: xp.sum(amount * rows.area), state.tracers))
