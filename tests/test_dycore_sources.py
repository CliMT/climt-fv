"""What processes bring to the dycore: the one rule (equation set, section 5) and the table's rows."""

import numpy as np
import pytest

from climt_fv.dycore import sources as S
from climt_fv.dycore.config import DycoreConfig, face_mean, layer_mean
from climt_fv.dycore.energy import kinetic, slopes
from climt_fv.dycore.motion import motion
from climt_fv.dycore.model import step, tendency
from climt_fv.dycore.thermo import latent_heat, mixture, pressure_temperature, sigma
from climt_fv.planet import Planet
from tests.dycore_helpers import rough_state

PLANET = Planet.earth()
T0 = 288.
CONFIGS = [DycoreConfig((5, 6, 7), 2e3, lattice, hydrostatic)
           for lattice in ("squares", "hexagons") for hydrostatic in (False, True)]


def name(config):
    return f"{config.lattice}-{'hydrostatic' if config.hydrostatic else 'nonhydrostatic'}"


every_config = pytest.mark.parametrize("config", CONFIGS, ids=name)


def rough(config, species=2, seed=0):
    return rough_state(config, PLANET, species, hills=200., seed=seed)


def at_rest(config, species=2):
    """An isothermal state at rest over hills: the winds 0, T = T0, every layer's mass and depth kept."""
    state, column = rough(config, species)
    R, _ = mixture(state.mass, state.water, PLANET)
    p = state.mass * R * T0 / (state.z[:-1] - state.z[1:])
    entropy = state.mass * sigma(T0, p, state.mass, state.water, PLANET)
    zero = np.zeros(config.shape)
    return state._replace(wind=tuple(zero for _ in state.wind), entropy=entropy, w=zero), column


def rates_of(sources, state, column, config):
    return S.source_rates(sources, state, slopes(state, config, PLANET, column), config)


def warming(sources, state, column, config):
    """M cp dT/dt (W/m2) at fixed pressure: from the rates of S and the water, and the mass that arrives."""
    rates = rates_of(sources, state, column, config)
    p, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    M, dM = state.mass, sources.mass
    R_more = (PLANET.r_vap - PLANET.r_dry, -PLANET.r_dry)
    cp_more = (PLANET.cp_vap - PLANET.cp_dry, PLANET.cp_cond - PLANET.cp_dry)
    M_dR = sum(more * (rate - w / M * dM) for more, rate, w in zip(R_more, rates.water, state.water))
    M_dcp = sum(more * (rate - w / M * dM) for more, rate, w in zip(cp_more, rates.water, state.water))
    M_dsigma = rates.entropy - state.entropy / M * dM
    return T * (M_dsigma - np.log(T / PLANET.t_ref) * M_dcp + np.log(p / PLANET.p_ref) * M_dR)


def kinetic_rate(state, wind_rate, w_rate, config):
    """Rate of the layers' kinetic energy per unit mass; exact, as the kinetic energy is quadratic."""
    def shifted(sign):
        return kinetic(state._replace(wind=tuple(u + sign * r for u, r in zip(state.wind, wind_rate)),
                                      w=state.w + sign * w_rate), config)

    return .5 * (shifted(1) - shifted(-1))


def random_sources(state, config, seed=1):
    rng = np.random.default_rng(seed)

    def noise(amplitude):
        return rng.uniform(-amplitude, amplitude, config.shape)

    return S.Sources(noise(1e-3), tuple(noise(1e-3) for _ in state.water), tuple(noise(.1) for _ in state.wind),
                     noise(100.), noise(.1))


@every_config
@pytest.mark.parametrize("species", (0, 1, 2))
def test_the_energy_changes_by_what_is_stated(species, config):
    state, column = rough(config, species)
    sources = random_sources(state, config)
    slope = slopes(state, config, PLANET, column)
    rates = S.source_rates(sources, state, slope, config)
    terms = [slope.entropy * rates.entropy, slope.mass * sources.mass,
             state.mass * kinetic_rate(state, rates.wind, rates.w, config)]
    terms += [s * r for s, r in zip(slope.water, rates.water, strict=True)]
    total = sum(t.sum() for t in terms) - sources.energy.sum()
    assert abs(total) < 1e-13 * (sum(np.abs(t).sum() for t in terms) + np.abs(sources.energy).sum())
    assert np.all(rates.mass == 0) and np.all(rates.z == 0)
    assert np.any(rates.w != 0) != config.hydrostatic


@every_config
def test_force_w_does_nothing_in_a_hydrostatic_run(config):
    state, column = rough(config)
    force = S.Sources.zero(state)._replace(force_w=np.ones(config.shape))
    rates = rates_of(force, state, column, config)
    assert np.any(rates.w != 0) != config.hydrostatic
    assert np.any(rates.entropy != 0) != config.hydrostatic


@every_config
@pytest.mark.parametrize("treatment", ("stays", "falls to the ground", "leaves"))
def test_condensation_warms_by_the_latent_heat(treatment, config):
    state, column = at_rest(config)
    rate = np.random.default_rng(2).uniform(1e-5, 1e-3, config.shape)
    drag = 0.
    if treatment == "stays":
        sources = S.condensation(rate, state)
    elif treatment == "leaves":
        sources = S.leaving(rate, state, config, PLANET)
    else:
        sources, _ = S.raining_out(rate, state, config, PLANET)
        from_above = np.cumsum(rate, axis=0) - rate  # falls the whole layer; what condensed here, half of it
        drag = PLANET.g0 * (state.z[:-1] - state.z[1:]) * (from_above + .5 * rate)
    expected = latent_heat(T0, PLANET) * rate + drag
    np.testing.assert_allclose(warming(sources, state, column, config), expected, rtol=1e-10)


@pytest.mark.parametrize("species", (1, 2))
def test_condensate_removed_needs_only_vapour(species):
    config = CONFIGS[0]
    state, column = at_rest(config, species)
    rate = np.full(config.shape, 1e-4)
    for sources in (S.leaving(rate, state, config, PLANET), S.raining_out(rate, state, config, PLANET)[0]):
        assert len(sources.water) == species
        np.testing.assert_allclose(sources.water[0], -rate, rtol=1e-14)  # a difference of the fluxes of rain
        assert all(np.all(w == 0) for w in sources.water[1:])
    leaves = warming(S.leaving(rate, state, config, PLANET), state, column, config)
    np.testing.assert_allclose(leaves, latent_heat(T0, PLANET) * rate, rtol=1e-10)


@every_config
def test_falling_rain_warms_by_g_per_metre(config):
    state, column = at_rest(config)
    J = 2e-3
    flux = np.full((config.shape[0] + 1, *config.shape[1:]), J)
    flux[0] = 0
    sources, _ = S.falling(flux, state, config, PLANET)
    expected = PLANET.g0 * J * (state.z[:-1] - state.z[1:])
    expected[0] *= .5  # rain that starts in the top layer falls from its middle
    np.testing.assert_allclose(warming(sources, state, column, config), expected, rtol=1e-10)


@every_config
@pytest.mark.parametrize("how", ("falling", "raining_out one water", "raining_out"))
def test_nothing_is_lost_on_the_way_down(how, config):
    state, column = rough(config, 1 if how.endswith("one water") else 2)
    rng = np.random.default_rng(3)
    if how == "falling":
        flux = rng.uniform(0, 1e-2, (config.shape[0] + 1, *config.shape[1:]))
        flux[0] = 0
        sources, fallen = S.falling(flux, state, config, PLANET)
        np.testing.assert_allclose(fallen.mass, flux[-1], rtol=1e-15)
        np.testing.assert_array_equal(sources.water[1], sources.mass)
        assert np.all(sources.water[0] == 0)
    else:
        rate = rng.uniform(-1e-4, 1e-3, config.shape)
        sources, fallen = S.raining_out(rate, state, config, PLANET)
        np.testing.assert_allclose(fallen.mass, rate.sum(axis=0), rtol=1e-13)
    pairs = [(sources.mass, fallen.mass), (sources.energy, fallen.energy), *zip(sources.momentum, fallen.momentum)]
    for brought, ground in pairs:
        assert np.abs(ground).max() > 0
        total = brought.sum(axis=0) + ground
        assert np.all(np.abs(total) <= 1e-13 * (np.abs(brought).sum(axis=0) + np.abs(ground)))


@every_config
def test_rain_moves_momentum_from_the_layer_it_leaves(config):
    state, _ = rough(config)
    flux = np.zeros((config.shape[0] + 1, *config.shape[1:]))
    flux[2] = np.random.default_rng(4).uniform(0, 1e-2, config.shape[1:])  # out of layer 1 into layer 2
    sources, _ = S.falling(flux, state, config, PLANET)
    for momentum, u, shift in zip(sources.momentum, state.wind, config.geometry.shifts, strict=True):
        moved = face_mean(flux[2], shift) * u[1]
        np.testing.assert_allclose(momentum[1], -moved, rtol=1e-15)
        np.testing.assert_allclose(momentum[2], moved, rtol=1e-15)


def carried_by_rain(state, config):
    """h_condensate + K (J/kg) of the layers, the enthalpy written out from the constants."""
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    latent = PLANET.latent_ref + (PLANET.cp_vap - PLANET.cp_cond) * (T - PLANET.t_ref)
    return PLANET.cp_vap * T - latent + kinetic(state, config)


@every_config
@pytest.mark.parametrize("interface", (1, 3, 5))
def test_rain_takes_its_energy_from_the_layer_it_leaves(interface, config):
    state, _ = rough(config)
    J = np.random.default_rng(10).uniform(1e-3, 1e-2, config.shape[1:])
    flux = np.zeros((config.shape[0] + 1, *config.shape[1:]))
    flux[interface] = J
    sources, fallen = S.falling(flux, state, config, PLANET)
    moved = J * (carried_by_rain(state, config)[interface - 1] + PLANET.g0 * state.z[interface])
    expected = np.zeros(config.shape)
    expected[interface - 1] = -moved
    if interface < config.shape[0]:
        expected[interface] = moved
        assert np.all(fallen.energy == 0)
    else:
        np.testing.assert_allclose(fallen.energy, moved, rtol=1e-14)
    np.testing.assert_allclose(sources.energy, expected, rtol=1e-14)


@every_config
def test_the_work_on_a_face_goes_to_the_cells_beside_it(config):
    state, column = rough(config)
    k, j, i, F = 2, 0, 0, .3  # a face at the edge of the domain: the cell behind is across it
    lattice = config.geometry
    for a, (dy, dx) in enumerate(lattice.shifts):
        zero = S.Sources.zero(state)
        momentum = [m.copy() for m in zero.momentum]
        momentum[a][k, j, i] = F
        sources = zero._replace(momentum=tuple(momentum))
        work = np.zeros(config.shape)
        for cell in ((k, j, i), (k, (j - dy) % config.shape[1], (i - dx) % config.shape[2])):
            work[cell] = .5 * lattice.weight * state.wind[a][k, j, i] * F
        T = slopes(state, config, PLANET, column).entropy
        rates = rates_of(sources, state, column, config)
        np.testing.assert_allclose(T * rates.entropy, -work, rtol=1e-14)


@every_config
@pytest.mark.parametrize("interface", (0, 2))
def test_the_work_of_force_w_goes_to_the_layers_beside_the_interface(interface, config):
    state, column = rough(config)
    j, i, F = 1, 2, .3
    force = np.zeros(config.shape)
    force[interface, j, i] = F
    work = np.zeros(config.shape)
    if not config.hydrostatic:
        power = state.w[interface, j, i] * F
        assert power != 0
        if interface == 0:
            work[0, j, i] = power  # the lid's interface moves with the top layer alone
        else:
            work[interface - 1, j, i] = work[interface, j, i] = .5 * power
    T = slopes(state, config, PLANET, column).entropy
    rates = rates_of(S.Sources.zero(state)._replace(force_w=force), state, column, config)
    np.testing.assert_allclose(T * rates.entropy, -work, rtol=1e-14)


@pytest.mark.parametrize("shape", ((5,), (6, 7)))
def test_a_rate_that_is_not_scalar_or_three_dimensional_is_refused(shape):
    config = CONFIGS[0]
    state, _ = rough(config)
    rate = np.zeros(shape)
    for call in (lambda: S.condensation(rate, state), lambda: S.raining_out(rate, state, config, PLANET),
                 lambda: S.leaving(rate, state, config, PLANET)):
        with pytest.raises(ValueError, match=r"scalar or three-dimensional.*\(5, 6, 7\)"):
            call()
    for flux in (np.zeros((6,)), np.zeros(shape), 0.):
        with pytest.raises(ValueError, match=r"flux must be three-dimensional.*\(6, 6, 7\)"):
            S.falling(flux, state, config, PLANET)
    np.testing.assert_allclose(S.condensation(1e-4, state).water[1], 1e-4)


FIELDS = ("mass", "energy", "force_w", "water", "momentum")


def with_field(sources, field, value):
    """``sources`` with ``value`` in ``field``, or in its last member if it is a tuple."""
    old = getattr(sources, field)
    return sources._replace(**{field: (*old[:-1], value) if isinstance(old, tuple) else value})


@every_config
@pytest.mark.parametrize("field", FIELDS)
def test_a_source_that_would_arrive_in_every_layer_is_refused(field, config):
    state, column = rough(config)
    nz, ny, nx = config.shape
    for shape in ((ny, nx), (nx,), (1, ny, nx), (nz, 1, 1), (nz + 1, ny, nx)):
        sources = with_field(S.Sources.zero(state), field, np.full(shape, 1e-3))
        message = rf"sources\.{field}.*\({shape[0]}.*\(5, 6, 7\).*lowest layer"
        for call in (lambda: rates_of(sources, state, column, config),
                     lambda: tendency(state, config, PLANET, column, sources),
                     lambda: step(state, config, PLANET, column, .1, sources),
                     lambda: S.add(S.Sources.zero(state), sources)):     # before it broadcasts in the sum
            with pytest.raises(ValueError, match=message):
                call()


@every_config
@pytest.mark.parametrize("field", FIELDS)
def test_a_scalar_source_arrives_in_every_layer(field, config):
    state, column = rough(config)
    zero = S.Sources.zero(state)
    full = with_field(zero, field, np.full(config.shape, 1e-3))
    for scalar in (1e-3, np.float64(1e-3), np.array(1e-3)):
        sources = with_field(zero, field, scalar)
        for got, want in ((tendency(state, config, PLANET, column, s)[0], tendency(state, config, PLANET, column,
                                                                                   full)[0])
                          for s in (sources, S.add(zero, sources), S.add(sources, zero))):
            for a, b in zip((*got.wind, got.entropy, got.mass, *got.water, got.w),
                            (*want.wind, want.entropy, want.mass, *want.water, want.w), strict=True):
                np.testing.assert_array_equal(a, b)
        assert all(c.shape == config.shape for c in rates_of(sources, state, column, config).water)


def test_a_flux_at_the_ground_warms_the_lowest_layer_alone():
    config = CONFIGS[0]
    state, column = rough(config)
    flux = np.full(config.shape[1:], 100.)
    energy = np.concatenate([np.zeros_like(state.mass[:-1]), flux[None]])
    sources = S.Sources.zero(state)._replace(energy=energy)
    heat = slopes(state, config, PLANET, column).entropy * rates_of(sources, state, column, config).entropy
    np.testing.assert_allclose(heat[-1], 100., rtol=1e-14)
    assert np.all(heat[:-1] == 0)


def test_rates_that_would_spread_wrongly_are_refused():
    config = CONFIGS[0]
    nz, ny, nx = config.shape
    state, _ = rough(config)
    for shape in ((ny, nx), (nx,), (1, ny, nx), (nz + 1, ny, nx), (nz, ny, 2), (2, ny, nx)):
        rate = np.full(shape, 1e-4)
        for call in (lambda: S.condensation(rate, state), lambda: S.raining_out(rate, state, config, PLANET),
                     lambda: S.leaving(rate, state, config, PLANET), lambda: S.with_local_wind(rate, state, config)):
            with pytest.raises(ValueError, match=r"scalar or three-dimensional.*\(5, 6, 7\)"):
                call()
    for shape in ((2, ny, nx), (nz, ny, nx), (1, ny, nx), (nz + 1, 2, nx)):
        with pytest.raises(ValueError, match=r"flux must be three-dimensional.*\(6, 6, 7\)"):
            S.falling(np.zeros(shape), state, config, PLANET)
    for shape in ((nx,), (ny, 1), (1, ny, nx), (nz, ny, nx)):
        given = np.full(shape, 1.)
        with pytest.raises(ValueError, match=r"^rate must be a scalar.*\(6, 7\)"):
            S.from_ground(1e-4 * given, 300., state, config, PLANET)
        with pytest.raises(ValueError, match=r"^t_ground must be a scalar.*\(6, 7\)"):
            S.from_ground(1e-4, 300. * given, state, config, PLANET)
    with pytest.raises(ValueError, match="scalar or three-dimensional"):
        S.condensation([1e-4] * nz, state)


@pytest.mark.parametrize("wide", (False, True))
def test_a_profile_is_a_rate_of_one_column(wide):
    config = CONFIGS[0]
    nz, ny, nx = config.shape
    state, _ = rough(config)
    profile = np.linspace(1e-5, 1e-4, nz + 1)[:, None, None] * np.ones((1, ny if wide else 1, 1))
    full = profile * np.ones((1, ny, nx))
    for got, want in ((S.condensation(profile[1:], state), S.condensation(full[1:], state)),
                      (S.falling(profile, state, config, PLANET)[0], S.falling(full, state, config, PLANET)[0])):
        for a, b in zip((got.mass, *got.water, got.energy), (want.mass, *want.water, want.energy), strict=True):
            assert a.shape == config.shape
            np.testing.assert_array_equal(a, b)


@every_config
def test_what_leaves_has_the_wind_it_finds(config):
    state, _ = rough(config)
    rate = np.random.default_rng(5).uniform(0, 1e-3, config.shape)
    sources = S.leaving(rate, state, config, PLANET)
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    carried = PLANET.cp_vap * T - latent_heat(T, PLANET)
    carried = carried + kinetic(state, config) + PLANET.g0 * layer_mean(state.z)
    np.testing.assert_allclose(sources.energy, -rate * carried, rtol=1e-14)
    np.testing.assert_array_equal(sources.mass, -rate)
    for momentum, expected in zip(sources.momentum, S.with_local_wind(-rate, state, config), strict=True):
        np.testing.assert_allclose(momentum, expected, rtol=1e-15)


@every_config
def test_with_local_wind_changes_no_wind(config):
    state, column = rough(config)
    mass = np.random.default_rng(6).uniform(-1e-3, 1e-3, config.shape)
    sources = S.Sources.zero(state)._replace(mass=mass, momentum=S.with_local_wind(mass, state, config))
    for rate in rates_of(sources, state, column, config).wind:
        assert np.all(rate == 0)


@every_config
@pytest.mark.parametrize("as_array", (False, True))
def test_vapour_from_the_ground_slows_the_wind_and_brings_its_warmth(as_array, config):
    state, column = rough(config, 1)
    horizontal = config.shape[1:]
    E, t_ground = 1e-4, 300.
    if as_array:
        E = np.random.default_rng(7).uniform(1e-5, 2e-4, horizontal)
        t_ground = np.random.default_rng(8).uniform(280., 310., horizontal)
    sources = S.from_ground(E, t_ground, state, config, PLANET)
    E, t_ground = E * np.ones(horizontal), t_ground * np.ones(horizontal)
    for brought in (sources.mass, sources.water[0]):
        np.testing.assert_array_equal(brought[-1], E)
        assert np.all(brought[:-1] == 0)
    np.testing.assert_allclose(sources.energy[-1], E * (PLANET.cp_vap * t_ground + PLANET.g0 * state.z[-1]),
                               rtol=1e-15)
    assert np.all(sources.energy[:-1] == 0) and all(np.all(m == 0) for m in sources.momentum)
    rates = rates_of(sources, state, column, config)
    for rate, u, shift in zip(rates.wind, state.wind, config.geometry.shifts, strict=True):
        assert np.all(rate[:-1] == 0)
        np.testing.assert_allclose(rate[-1], -face_mean(E, shift) * u[-1] / face_mean(state.mass[-1], shift),
                                   rtol=1e-14)

    state, column = at_rest(config, 1)
    sources = S.from_ground(E, t_ground, state, config, PLANET)
    depth = state.z[-2] - state.z[-1]
    expected = E * (PLANET.cp_vap * (t_ground - T0) - PLANET.g0 * .5 * depth)
    np.testing.assert_allclose(warming(sources, state, column, config)[-1], expected, rtol=1e-10)


def test_add_and_zero():
    config = CONFIGS[2]
    state, _ = rough(config)
    zero = S.Sources.zero(state)
    assert len(zero.water) == 2 and len(zero.momentum) == len(state.wind)
    a, b = random_sources(state, config, 1), random_sources(state, config, 2)
    total = S.add(zero, a, b)
    np.testing.assert_array_equal(total.mass, a.mass + b.mass)
    np.testing.assert_array_equal(total.energy, a.energy + b.energy)
    np.testing.assert_array_equal(total.force_w, a.force_w + b.force_w)
    for got, x, y in zip(total.water + total.momentum, a.water + a.momentum, b.water + b.momentum, strict=True):
        np.testing.assert_array_equal(got, x + y)


def test_mismatched_waters_are_refused():
    config = CONFIGS[0]
    dry, column = rough(config, 0)
    moist, _ = rough(config, 1)
    both, _ = rough(config, 2)
    with pytest.raises(ValueError, match=r"0.*1|1.*0"):
        rates_of(S.Sources.zero(moist), dry, column, config)
    with pytest.raises(ValueError, match=r"2.*1|1.*2"):
        rates_of(S.Sources.zero(moist), both, column, config)
    with pytest.raises(ValueError, match="1.*2"):
        S.add(S.Sources.zero(moist), S.Sources.zero(both))
    zero = S.Sources.zero(moist)
    one_direction = zero._replace(momentum=zero.momentum[:1])
    with pytest.raises(ValueError, match="directions differ: 2 in the state, 1 in the sources"):
        rates_of(one_direction, moist, column, config)
    with pytest.raises(ValueError, match="directions differ: 2.*1"):
        S.add(zero, one_direction)
    rate = np.full(config.shape, 1e-4)
    flux = np.zeros((config.shape[0] + 1, *config.shape[1:]))
    with pytest.raises(ValueError, match="condensation.*condensate.*vapour"):
        S.condensation(rate, moist)
    with pytest.raises(ValueError, match="falling.*condensate.*vapour"):
        S.falling(flux, moist, config, PLANET)
    for call in (lambda: S.raining_out(rate, dry, config, PLANET), lambda: S.leaving(rate, dry, config, PLANET),
                 lambda: S.from_ground(1e-4, 300., dry, config, PLANET)):
        with pytest.raises(ValueError, match="needs vapour.*dry"):
            call()


@every_config
def test_the_box_changes_by_what_is_stated(config):
    """The constructors together with motion: mass, water and energy of the box."""
    state, column = rough(config)
    rng = np.random.default_rng(9)
    rate = rng.uniform(0, 1e-3, config.shape)
    flux = rng.uniform(0, 1e-2, (config.shape[0] + 1, *config.shape[1:]))
    flux[0] = 0
    sources = S.add(S.condensation(rate, state), S.falling(flux, state, config, PLANET)[0],
                    S.raining_out(.3 * rate, state, config, PLANET)[0], S.leaving(.2 * rate, state, config, PLANET),
                    S.from_ground(1e-3, 300., state, config, PLANET))
    slope = slopes(state, config, PLANET, column)
    mine = S.source_rates(sources, state, slope, config)
    moved, _ = motion(state, slope, sources.mass, config, PLANET, column)
    mass = moved.mass + mine.mass
    water = [a + b for a, b in zip(moved.water, mine.water, strict=True)]
    wind = tuple(a + b for a, b in zip(moved.wind, mine.wind, strict=True))
    for got, stated in zip((mass, *water), (sources.mass, *sources.water), strict=True):
        assert abs(got.sum() - stated.sum()) < 1e-14 * (np.abs(got).sum() + np.abs(stated).sum())
    terms = [slope.mass * mass, slope.entropy * (moved.entropy + mine.entropy), slope.z * (moved.z + mine.z),
             state.mass * kinetic_rate(state, wind, moved.w + mine.w, config)]
    terms += [s * r for s, r in zip(slope.water, water, strict=True)]
    total = sum(t.sum() for t in terms) - sources.energy.sum()
    assert abs(total) < 1e-14 * (sum(np.abs(t).sum() for t in terms) + np.abs(sources.energy).sum())


def test_rain_column_loses_what_reaches_the_ground():
    k = np.random.default_rng(3)
    out, carried = k.random((5, 3, 4)), 1e5 * k.standard_normal((5, 3, 4))
    z = 1e3 * np.cumsum(k.random((6, 3, 4)), axis=0)[::-1]
    mass, energy, to_ground = S.rain_column(out, carried, z, PLANET.g0)
    assert abs(mass.sum(0) + out[-1]).max() <= 1e-13 * abs(mass).sum(0).max()
    assert abs(energy.sum(0) + to_ground).max() <= 1e-13 * abs(energy).sum(0).max()
    np.testing.assert_array_equal(to_ground, out[-1] * (carried[-1] + PLANET.g0 * z[-1]))


def test_fields_on_faces_may_have_a_shape_of_their_own():
    config = DycoreConfig((5, 6, 7), 2e3)
    zero = S.Sources.zero(rough(config)[0])
    on_faces = zero._replace(momentum=(zero.mass, zero.mass[:, 1:]))
    S._check_fields(on_faces, (5, 6, 7), ((5, 6, 7), (5, 5, 7)))
    for faces in (None, ((5, 6, 7), (5, 6, 7))):
        with pytest.raises(ValueError, match=r"momentum\[1\] has shape \(5, 5, 7\)"):
            S._check_fields(on_faces, (5, 6, 7), faces)
