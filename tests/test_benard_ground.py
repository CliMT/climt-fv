"""The ground under the compressible Bénard box: a slab, a fixed ground or plates."""

import functools

import numpy as np
import pytest

from climt_fv.benard.physics import Ground, Slab, air_planet, saturation_pressure, slab_at, slab_temperature
from climt_fv.dycore import DycoreConfig, Sources, ahead, behind, energy, sources, tendency, thermo
from tests.benard_box_helpers import KINDS, LATTICES, MOIST, PARAMS as BOX_PARAMS, SPECIES, diagnostics, in_air, physics
from tests.benard_box_helpers import make as make_air
from tests.dycore_helpers import resting_state

# (kind, surface): plates are for dry air only.
CASES = [(kind, surface) for kind in KINDS for surface in ("slab", "fixed")] + [("dry", "plates")]
PARAMS = BOX_PARAMS._replace(viscosity=10., prandtl=.7, t_lid=230.)
make = functools.partial(make_air, params=PARAMS)


def rough_slab(state, kind, water=None, params=PARAMS):
    """A slab near 300 K, uneven, with ``water`` kg/m2, or 100 if moist."""
    T = 300. + 5. * np.random.default_rng(1).uniform(-1, 1, state.mass.shape[1:])
    if water is None:
        water = np.full_like(T, 0. if kind == "dry" else 100.)
    return slab_at(T, water, kind, params)


def vapour_pressure(state, kind, params=PARAMS):
    """Vapour pressure (Pa) of the lowest layer."""
    planet = params.planet
    _, p, _, _ = diagnostics(state, kind, params)
    R = planet.r_dry if kind == "dilute" else thermo.mixture(state.mass, state.water, planet)[0]
    return (state.water[0] / state.mass * p * planet.r_vap / R)[-1]


@pytest.mark.parametrize("kind", KINDS)
def test_slab_temperature_inverts_slab_at(kind):
    T = np.linspace(230., 340., 12).reshape(3, 4)
    for water in (0., 100.):
        slab = slab_at(T, np.full_like(T, water), kind, PARAMS)
        assert isinstance(slab, Slab) and slab.energy.shape == slab.water.shape == T.shape
        np.testing.assert_allclose(slab_temperature(slab, kind, PARAMS), T, rtol=1e-13)


def test_slab_water_has_the_enthalpy_of_the_condensate():
    T, water = np.full((1, 1), 290.), np.full((1, 1), 100.)
    enthalpy = water * thermo.enthalpies(T, PARAMS.planet)[2]
    np.testing.assert_allclose(slab_at(T, water, "full", PARAMS).energy, PARAMS.slab_heat * T + enthalpy, rtol=1e-14)
    for kind in ("dry", "dilute"):
        np.testing.assert_array_equal(slab_at(T, water, kind, PARAMS).energy, PARAMS.slab_heat * T)


def ratio(terms):
    """|sum of the terms| over the sum of their sizes."""
    return abs(sum(np.sum(t) for t in terms)) / sum(np.sum(np.abs(t)) for t in terms)


@pytest.mark.parametrize("hydrostatic", (True, False))
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("kind,surface", CASES)
def test_nothing_is_created(kind, surface, lattice, hydrostatic):
    state, column, config = make(kind, lattice, hydrostatic)
    planet = air_planet(kind, PARAMS.planet)
    out, ground = physics(state, rough_slab(state, kind), 1., kind, surface, config, PARAMS)
    assert isinstance(ground, Ground) and all(f.shape == state.mass.shape[1:] for f in ground)
    assert np.all(ground.energy != 0.)
    assert np.any(ground.lid_heat != 0.) == (surface == "plates")
    rates, _ = tendency(state, config, planet, column, sources.add(*out.values()))

    slope = energy.slopes(state, config, planet, column)
    terms = [slope.mass * rates.mass, slope.entropy * rates.entropy,
             *(a * b for a, b in zip(slope.water, rates.water))]
    for u, u_t, shift in zip(state.wind, rates.wind, config.geometry.shifts):
        on_face = .5 * (state.mass + behind(state.mass, shift))
        terms.append(config.geometry.weight * on_face * u * u_t)
    if not hydrostatic:
        mass = .5 * np.concatenate([state.mass[:1], state.mass[1:] + state.mass[:-1]])
        terms += [mass * state.w * rates.w, slope.z * rates.z]
    terms += [ground.energy, -out["radiation"].energy, -ground.lid_heat]
    if kind == "dilute":
        terms.append(PARAMS.planet.latent_ref * rates.water[0])
    assert ratio(terms) < 1e-14

    # Dilute water has no weight, and dry air has none.
    assert ratio([rates.mass] + ([ground.water] if kind == "full" else [])) < 1e-14
    if kind == "dry":
        assert np.all(ground.water == 0.) and np.all(ground.rain == 0.) and np.all(ground.evaporation == 0.)
    else:
        assert np.all(ground.evaporation != 0.) and np.all(ground.rain >= 0.) and ground.rain.max() > 0.
        np.testing.assert_allclose(ground.water, ground.rain - ground.evaporation, rtol=1e-14)
        assert ratio([*rates.water, ground.water]) < 1e-14


@pytest.mark.parametrize("kind,surface", CASES)
def test_the_processes_in_the_air_are_kept(kind, surface):
    state, _, config = make(kind)
    out, ground = physics(state, rough_slab(state, kind), 1., kind, surface, config, PARAMS)
    alone, fallen = in_air(state, kind, config, PARAMS)
    added = {"sensible heat", "friction"} | (set() if kind == "dry" else {"evaporation"})
    assert set(out) == set(alone) | added
    for name, one in alone.items():
        np.testing.assert_array_equal(out[name].energy, one.energy)
    np.testing.assert_array_equal(ground.rain, fallen.mass)


@pytest.mark.parametrize("surface", ("slab", "fixed"))
@pytest.mark.parametrize("kind", KINDS)
def test_bulk_heat_and_evaporation(kind, surface):
    state, _, config = make(kind)
    slab = rough_slab(state, kind)
    out, ground = physics(state, slab, 1., kind, surface, config, PARAMS)
    T_s = slab_temperature(slab, kind, PARAMS) if surface == "slab" else np.full(state.mass.shape[1:], 300.)
    depth, _, T, cp = diagnostics(state, kind)
    exchange = state.mass[-1] / depth[-1] * PARAMS.exchange
    heat = exchange * cp[-1] * (T_s - T[-1])
    np.testing.assert_allclose(out["sensible heat"].energy[-1], heat, rtol=1e-13)
    assert np.all(out["sensible heat"].energy[:-1] == 0.)
    assert np.all(ground.lid_heat == 0.)
    if kind == "dry":
        np.testing.assert_allclose(ground.energy, -heat, rtol=1e-13)
        return
    evaporation = (PARAMS.exchange * (saturation_pressure(T_s, kind, PARAMS) - vapour_pressure(state, kind))
                   / (PARAMS.planet.r_vap * T[-1]))
    np.testing.assert_allclose(ground.evaporation, evaporation, rtol=1e-12)
    np.testing.assert_allclose(out["evaporation"].water[0][-1], evaporation, rtol=1e-12)
    assert np.all(out["evaporation"].water[0][:-1] == 0.)


@pytest.mark.parametrize("surface", ("slab", "fixed"))
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("kind", KINDS)
def test_friction_states_no_energy(kind, lattice, surface):
    state, _, config = make(kind, lattice)
    state = state._replace(wind=tuple(np.full_like(u, 3.) for u in state.wind))
    out, _ = physics(state, rough_slab(state, kind), 1., kind, surface, config, PARAMS)
    one = out["friction"]
    assert np.all(one.energy == 0.) and np.all(one.mass == 0.) and np.all(one.force_w == 0.)
    depth = state.z[:-1] - state.z[1:]
    exchange = state.mass[-1] / depth[-1] * PARAMS.exchange
    for force, shift in zip(one.momentum, config.geometry.shifts):
        np.testing.assert_allclose(force[-1], -.5 * (exchange + behind(exchange, shift)) * 3., rtol=1e-13)
        assert np.all(force[:-1] == 0.)


@pytest.mark.parametrize("kind", MOIST)
def test_vapour_leaves_the_ground_at_rest_at_its_temperature(kind):
    state, _, config = make(kind)
    state = state._replace(water=(.1 * state.water[0], *state.water[1:]))       # so dry that there is no dew
    slab = rough_slab(state, kind)
    out, ground = physics(state, slab, 1., kind, "slab", config, PARAMS)
    assert np.all(ground.evaporation > 0)
    one = out["evaporation"]
    if kind == "full":
        expected = sources.from_ground(ground.evaporation, slab_temperature(slab, kind, PARAMS), state, config,
                                       PARAMS.planet)
        for got, want in zip(_fields(one), _fields(expected)):
            np.testing.assert_array_equal(got, want)
    else:       # dilute vapour has no weight, and the air's energy counts latent_ref per kg of it
        assert np.all(one.mass == 0.) and np.all(one.energy == 0.)
        assert all(np.all(m == 0.) for m in one.momentum)


def _fields(one):
    return (one.mass, *one.water, *one.momentum, one.energy, one.force_w)


@pytest.mark.parametrize("kind", MOIST)
def test_a_nearly_dry_slab_never_goes_negative(kind):
    params = PARAMS._replace(exchange=1.)
    state, _, config = make(kind, params=params)
    vapour = 1e-4 * state.mass                              # dry enough that nothing condenses
    state = state._replace(water=(vapour, 0 * vapour)[:SPECIES[kind]])     # and no rain
    dt = 49.                                                # 1 / 49 * 49 < 1 < ... rounds both ways
    water = np.random.default_rng(2).uniform(0., 2e-3, state.mass.shape[1:])
    water[0, :3] = 0., 1e-3, 5e-324
    assert np.any(water / dt * dt > water)                  # water / dt does not round back everywhere
    slab = rough_slab(state, kind, water, params)
    _, ground = physics(state, slab, dt, kind, "slab", config, params)
    assert np.all(ground.rain == 0.)
    assert np.all(slab.water + dt * ground.water >= 0)
    np.testing.assert_allclose(ground.evaporation, water / dt, rtol=1e-14, atol=1e-300)

    _, free = physics(state, slab, dt, kind, "fixed", config, params)      # a fixed ground never runs dry
    assert np.all(free.evaporation > water / dt)


@pytest.mark.parametrize("dt", (10., 49.))
@pytest.mark.parametrize("kind", MOIST)
def test_a_slab_that_stays_dry_never_goes_negative(kind, dt):
    params = PARAMS._replace(exchange=1.)
    state, _, config = make(kind, params=params)
    vapour = 1e-4 * state.mass
    state = state._replace(water=(vapour, 0 * vapour)[:SPECIES[kind]])
    water = np.random.default_rng(2).uniform(0., 1e-3, state.mass.shape[1:])
    for step in range(40):      # what is left of the water becomes subnormal after some 20 steps
        _, ground = physics(state, rough_slab(state, kind, water, params), dt, kind, "slab", config, params)
        water = water + dt * ground.water
        assert np.all(water >= 0), step
    # Water that is slightly negative from elsewhere is not evaporated, nor made up from the air.
    _, ground = physics(state, rough_slab(state, kind, water - 1e-18, params), dt, kind, "slab", config, params)
    assert np.all(ground.evaporation[water < 1e-18] == 0.) and np.any(water < 1e-18)


@pytest.mark.parametrize("kind", MOIST)
def test_dew_settles_on_a_cold_dry_slab(kind):
    state, _, config = make(kind)
    T = np.full(state.mass.shape[1:], 220.)
    slab = slab_at(T, 0 * T, kind, PARAMS)
    _, ground = physics(state, slab, 10., kind, "slab", config, PARAMS)
    assert np.all(ground.evaporation < 0.)


@pytest.mark.parametrize("kind", MOIST)
def test_no_evaporation_at_equal_vapour_pressure(kind):
    state, _, config = make(kind)
    e = vapour_pressure(state, kind)
    low, high = np.full_like(e, 150.), np.full_like(e, 400.)
    for _ in range(60):
        mid = .5 * (low + high)
        low = np.where(saturation_pressure(mid, kind, PARAMS) < e, mid, low)
        high = np.where(saturation_pressure(mid, kind, PARAMS) < e, high, mid)
    _, _, T, _ = diagnostics(state, kind)
    scale = PARAMS.exchange * e / (PARAMS.planet.r_vap * T[-1])
    _, ground = physics(state, rough_slab(state, kind), 1., kind, "fixed", config, PARAMS._replace(t_ground=low))
    assert np.all(np.abs(ground.evaporation) <= 1e-12 * scale)


@pytest.mark.parametrize("kind", MOIST)
def test_plates_refuse_moist_air(kind):
    state, _, config = make(kind)
    with pytest.raises(ValueError, match='surface="plates"'):
        physics(state, rough_slab(state, kind), 1., kind, "plates", config, PARAMS)


def test_an_unknown_surface_is_refused():
    state, _, config = make("dry")
    with pytest.raises(ValueError, match="surface must be one of"):
        physics(state, rough_slab(state, "dry"), 1., "dry", "sea", config, PARAMS)


def test_conduction_through_resting_air_between_plates():
    planet = PARAMS.planet
    config = DycoreConfig((6, 4, 4), 2000.)
    state, _ = resting_state(config, planet)                # isothermal at 288 K
    params = PARAMS._replace(t_ground=300., t_lid=280.)
    out, ground = physics(state, rough_slab(state, "dry"), 1., "dry", "plates", config, params)
    depth = state.z[:-1] - state.z[1:]
    conductivity = params.viscosity * planet.cp_dry / params.prandtl
    floor = 2 * conductivity * (300. - 288.) / depth[-1]
    lid = 2 * conductivity * (280. - 288.) / depth[0]
    heat = out["sensible heat"].energy
    np.testing.assert_allclose(heat[-1], floor, rtol=1e-12)
    np.testing.assert_allclose(heat[0], lid, rtol=1e-12)
    np.testing.assert_allclose(heat[1:-1], 0., atol=1e-10 * floor.max())
    np.testing.assert_allclose(ground.energy, -floor, rtol=1e-12)
    np.testing.assert_allclose(ground.lid_heat, lid, rtol=1e-12)


def test_no_slip_at_both_plates():
    planet = PARAMS.planet
    config = DycoreConfig((6, 4, 4), 2000.)
    state, _ = resting_state(config, planet)
    state = state._replace(wind=(np.full(config.shape, 3.), np.full(config.shape, -2.)))
    out, _ = physics(state, rough_slab(state, "dry"), 1., "dry", "plates", config, PARAMS)
    one = out["friction"]
    depth = state.z[:-1] - state.z[1:]
    assert np.all(one.energy == 0.) and np.all(one.mass == 0.)
    for force, u in zip(one.momentum, (3., -2.)):
        for k in (0, -1):
            np.testing.assert_allclose(force[k], -2 * PARAMS.viscosity * u / depth[k], rtol=1e-12)
        np.testing.assert_allclose(force[1:-1], 0., atol=1e-12)


@pytest.mark.parametrize("lattice", LATTICES)
def test_air_turned_by_half_a_turn_has_its_friction_turned(lattice):
    """In layers of uneven depth. The wind lies on the faces, the depth in the cells."""
    config = DycoreConfig((6, 8, 8), 2000., lattice=lattice)
    state, _ = resting_state(config, PARAMS.planet)
    rng = np.random.default_rng(3)
    depth = (state.z[:-1] - state.z[1:]) * rng.uniform(.8, 1.2, config.shape)
    heights = np.concatenate([np.cumsum(depth[::-1], axis=0)[::-1], 0 * depth[:1]])
    state = state._replace(z=heights, wind=tuple(rng.standard_normal(config.shape) for _ in state.wind),
                           w=rng.standard_normal(config.shape))

    def turned(cells):
        return np.roll(cells[..., ::-1, ::-1], (1, 1), axis=(-2, -1))       # cell c goes to -c

    def turned_faces(faces):        # the face between c - shift and c goes to the one between -c and -c + shift
        return tuple(-turned(ahead(f, shift)) for f, shift in zip(faces, config.geometry.shifts, strict=True))

    def friction(air):
        return physics(air, rough_slab(air, "dry"), 1., "dry", "plates", config, PARAMS)[0]["friction"]

    there = state._replace(mass=turned(state.mass), entropy=turned(state.entropy), z=turned(state.z),
                           w=turned(state.w), wind=turned_faces(state.wind))
    one, other = friction(state), friction(there)
    for got, want in zip(other.momentum, turned_faces(one.momentum), strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
    np.testing.assert_allclose(other.force_w, turned(one.force_w), rtol=0, atol=1e-12 * np.abs(one.force_w).max())


@pytest.mark.parametrize("lattice", LATTICES)
def test_viscosity_and_conduction_damp_what_varies(lattice):
    planet = PARAMS.planet
    config = DycoreConfig((6, 8, 8), 2000., lattice=lattice)
    state, _ = resting_state(config, planet)
    wave = np.cos(2 * np.pi * np.arange(8) / 8) + 0 * state.mass
    params = PARAMS._replace(t_ground=288., t_lid=288.)
    slab = rough_slab(state, "dry")

    warm = state._replace(entropy=state.entropy + 3. * state.mass * wave)
    heat = physics(warm, slab, 1., "dry", "plates", config, params)[0]["sensible heat"]
    assert isinstance(heat, Sources)
    _, _, T, _ = diagnostics(warm, "dry")
    assert np.all(np.sum(heat.energy[1:-1] * (T - T.mean(axis=-1, keepdims=True))[1:-1], axis=(1, 2)) < 0.)

    stirred = state._replace(wind=tuple(wave for _ in state.wind), w=wave)
    drag = physics(stirred, slab, 1., "dry", "plates", config, params)[0]["friction"]
    for force, u in zip(drag.momentum, stirred.wind):
        assert np.sum(u[1:-1] * force[1:-1]) < 0.
    assert np.sum(stirred.w * drag.force_w) < 0.


def test_a_wind_that_grows_downward_between_plates_is_pulled_on_w():
    planet = PARAMS.planet
    config = DycoreConfig((6, 4, 4), 2000.)
    state, _ = resting_state(config, planet)
    depth = state.z[:-1] - state.z[1:]
    w = np.zeros(config.shape)
    w[2] = 1.
    out, _ = physics(state._replace(w=w), rough_slab(state, "dry"), 1., "dry", "plates", config, PARAMS)
    force = out["friction"].force_w
    np.testing.assert_allclose(force[2], -PARAMS.viscosity * (1 / depth[1] + 1 / depth[2]), rtol=1e-12)
    np.testing.assert_allclose(force[1], PARAMS.viscosity / depth[1], rtol=1e-12)
    np.testing.assert_allclose(force[3], PARAMS.viscosity / depth[2], rtol=1e-12)


def test_hydrostatic_plates_do_not_force_w():
    state, _, config = make("dry", hydrostatic=True)
    out, _ = physics(state, rough_slab(state, "dry"), 1., "dry", "plates", config, PARAMS)
    assert np.all(out["friction"].force_w == 0.)


@pytest.mark.jax
@pytest.mark.parametrize("kind,surface", CASES)
def test_traced_parameters_with_a_numpy_state_over_the_ground(kind, surface):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    state, _, config = make(kind)
    slab = rough_slab(state, kind)

    def run(params):
        return physics(state, slab, 1., kind, surface, config, params)

    for one, other in zip(jax.tree.leaves(jax.jit(run)(PARAMS)), jax.tree.leaves(run(PARAMS))):
        # Conduction and viscosity are small differences of large fluxes: compare with the size of the field.
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-11 * np.max(np.abs(other)))


@pytest.mark.jax
@pytest.mark.parametrize("name", ("entropy", "z"))
@pytest.mark.parametrize("kind,surface", CASES)
def test_one_traced_field_of_a_numpy_state(kind, surface, name):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    state, _, config = make(kind)
    slab = rough_slab(state, kind)

    def run(field):
        return physics(state._replace(**{name: field}), slab, 1., kind, surface, config, PARAMS)

    field = getattr(state, name)
    for one, other in zip(jax.tree.leaves(jax.jit(run)(field)), jax.tree.leaves(run(field))):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-11 * np.max(np.abs(other)))
