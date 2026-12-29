"""Air at rest in stable stratification should have no growing mode in the discrete model either.

Eigenvalues of the dycore's rates, linearised about isothermal air at rest over flat ground (docs/vertical_slice.md,
section 3): not in even layers, nor where the thickness jumps. Below a deep top layer some gravity waves of the
non-hydrostatic model still do, from a cause that is not fully known: a known limitation, held by expected failures."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore import motion as M  # noqa: E402
from climt_fv.dycore.config import DycoreConfig  # noqa: E402
from climt_fv.dycore.energy import balanced_heights, slopes  # noqa: E402
from climt_fv.dycore.state import Column, DycoreState, interface_mass  # noqa: E402
from climt_fv.dycore.thermo import pressure_temperature, sigma  # noqa: E402
from climt_fv.planet import Planet  # noqa: E402

PLANET = Planet.earth()
P_TOP, P_GROUND = 2e4, 1e5
LAYERS = (("mass", 10, 2e3), ("mass", 20, 500.), ("depth", 10, 500.), ("depth", 20, 500.))
layers_of = pytest.mark.parametrize("layers", LAYERS, ids=lambda x: f"{x[0]}-{x[1]}-{x[2]:.0f}m")


def growth(layers, hydrostatic, rates_of, columns=8, p_top=None, split=1, split_top=1):
    """Largest real part of the eigenvalues, 1/s, of ``rates_of(state, config, column)`` for a slice of columns.

    ``layers``: of equal "mass" or "depth" or, as climt has them, with a mass that goes as a "sine", their number and
    the cells' width in m. A tuple of the interfaces' pressures in hPa in place of the name gives any layers.
    ``p_top``: at the lid, Pa; P_TOP if None. ``split``: the number of layers of equal depth that the lowest one is
    split into. ``split_top``: the number of layers of equal mass that the highest one is.
    """
    equal, nz, spacing = layers
    p_top = P_TOP if p_top is None else p_top
    share = np.linspace(0, 1, nz + 1)
    if equal == "sine":
        share = np.concatenate([[0.], np.cumsum(np.sin(np.linspace(.1, np.pi - .1, nz)))])
        share = share / share[-1]
    p = P_GROUND * (p_top / P_GROUND)**(1 - share) if equal == "depth" else p_top + share * (P_GROUND - p_top)
    if isinstance(equal, tuple):
        p = 100. * np.array(equal)
        p_top = p[0]
    p = np.concatenate([p[:-1], p[-2] * (p[-1] / p[-2])**(np.arange(1, split + 1) / split)])
    p = np.concatenate([p[0] + (p[1] - p[0]) * np.arange(split_top) / split_top, p[1:]])
    nz = p.size - 1
    config = DycoreConfig((nz, 1, columns), spacing, "squares", hydrostatic, "centred2", "centred2", limiter=None)
    column = Column(p_top, (np.diff(p) / (P_GROUND - p_top))[:, None, None])
    mass = np.diff(p)[:, None, None] / PLANET.g0 * np.ones(config.shape)
    entropy = mass * sigma(288., (.5 * (p[1:] + p[:-1]))[:, None, None], mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    zero = np.zeros(config.shape)

    # each field scaled so that the matrix is well conditioned; a hydrostatic z and w do not evolve
    fields = [(zero, 1.), (mass, mass), (entropy, 1e3 * mass)]
    if not hydrostatic:
        fields += [(z[:-1], 1e3), (zero, 1.)]
    scales = [scale * np.ones(config.shape) for _, scale in fields]
    start = jnp.concatenate([(field / scale).ravel() for (field, _), scale in zip(fields, scales)])

    def rate(y):
        parts = [part.reshape(config.shape) * scale for part, scale in zip(jnp.split(y, len(fields)), scales)]
        if not hydrostatic:
            heights, w = jnp.concatenate([parts[3], jnp.zeros((1, 1, columns))]), parts[4]
        else:
            heights, w = balanced_heights(parts[1], parts[2], (), 0., PLANET, column), jnp.zeros(config.shape)
        r = rates_of(DycoreState((parts[0],), parts[1], parts[2], (), heights, w), config, column)
        moved = (r.wind[0], r.mass, r.entropy, r.z[:-1], r.w)
        return jnp.concatenate([(c / scale).ravel() for c, scale in zip(moved, scales)])

    if not np.abs(rate(start)).max() < 1e-10:           # not an assertion, which an expected failure would hide
        raise RuntimeError("the state to linearise about is not at rest")
    return np.linalg.eigvals(np.asarray(jax.jit(jax.jacfwd(rate))(start))).real.max()


def whole_motion(state, config, column):
    return M.motion(state, slopes(state, config, PLANET, column), 0 * state.mass, config, PLANET, column)[0]


@layers_of
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_no_mode_grows_at_rest(layers, hydrostatic):
    assert growth(layers, hydrostatic, whole_motion) * 3600 < 1e-8


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("split", (4, 10))
def test_no_mode_grows_at_rest_with_thin_layers_at_the_ground(split, hydrostatic):
    """10 layers of equal mass, the lowest split, lid at 200 hPa, 8 cells of 1 km, centred2."""
    assert growth(("mass", 10, 1e3), hydrostatic, whole_motion, split=split) * 3600 < 1e-8


@pytest.mark.parametrize("hydrostatic, spacing", ((False, 4e3), (True, 1e3)))
def test_no_mode_grows_at_rest_in_climts_layers(hydrostatic, spacing):
    """The 28 layers of ``climt.get_grid``, thin at the lid and the ground, with the lid at 0.2 hPa."""
    assert growth(("sine", 28, spacing), hydrostatic, whole_motion, p_top=20.) * 3600 < 1e-8


def test_uneven_layers_grow_with_the_plain_mean_of_the_pressure(monkeypatch):
    """Negative control: the pressure between two layers as their mean, whatever their masses."""
    def plain(p, mass, p_top, p_ground):
        return jnp.concatenate([jnp.zeros_like(p[:1]) + p_top, .5 * (p[1:] + p[:-1]), p_ground[None]])

    monkeypatch.setattr(M, "_interface_pressure", plain)
    assert growth(("mass", 10, 1e3), True, whole_motion, split=4) * 3600 > 1.


@pytest.mark.parametrize("layers, p_top, split_top", ((("mass", 10, 1e3), 1e3, 1), (("sine", 28, 1e3), 20., 1),
                                                      (("mass", 10, 1e3), 1e3, 4)),
                         ids=("equal-mass-10hPa", "climt-0.2hPa", "equal-mass-10hPa-top-split"))
def test_no_mode_grows_at_rest_below_a_deep_top_layer(layers, p_top, split_top):
    """8 cells of 1 km, centred2, non-hydrostatic."""
    assert growth(layers, False, whole_motion, p_top=p_top, split_top=split_top) * 3600 < 1e-8


# random thicknesses; 126.9 hPa lies on 10.7 hPa
EXTREME = (2., 56.7, 94.2, 173.1, 198.6, 247.5, 288.7, 353.8, 405.9, 671.2, 798.3, 925.2, 935.9, 970.9, 1000.)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known limitation: a wave three cells long, faster "
                   "than gravity waves, grows between extremely uneven layers (docs/vertical_slice.md, section 3)")
def test_no_mode_grows_at_rest_in_extremely_uneven_layers():
    """12 cells of 1 km, centred2, non-hydrostatic; 8 cells hold no wave three cells long."""
    assert growth((EXTREME, 14, 1e3), False, whole_motion, columns=12) * 3600 < 1e-8


def test_a_deep_top_layer_grows_with_the_plain_mean_of_the_entropy(monkeypatch):
    """Negative control: the entropy between two layers as their mean, whatever their depths."""
    monkeypatch.setattr(M, "by_height", lambda levels, c, depth, limiter: levels)
    assert growth(("mass", 10, 1e3), False, whole_motion, p_top=1e3) * 3600 > .1


def test_a_split_top_layer_grows_with_the_heat_of_the_exchange_halved(monkeypatch):
    """Negative control: half of the heat to each of the two layers, whatever their masses."""
    monkeypatch.setattr(M, "by_mass", lambda heat, mass: M.layer_mean(M.with_ends(heat)))
    assert growth(("mass", 10, 1e3), False, whole_motion, p_top=1e3, split_top=4) * 3600 > .05


def test_the_hydrostatic_model_does_not_grow_under_a_lid_at_10_hpa():
    assert growth(("mass", 10, 1e3), True, whole_motion, p_top=1e3) * 3600 < 1e-8


@layers_of
def test_the_linear_growth_test_can_fail(layers):
    """Negative control: layers that exchange mass move their interfaces with the mass, not as in balance."""
    def naive_motion(state, config, column):
        rates = whole_motion(state, config, column)
        fluxes, _ = M._mass_fluxes(state, 0 * state.mass, config.geometry, column)
        carried = [M._transport(state.entropy, state.mass, fluxes, config, config.entropy,
                                depth=state.z[:-1] - state.z[1:])]
        p, T = pressure_temperature(state.mass, state.entropy, (), state.z[:-1] - state.z[1:], PLANET)
        lift = slopes(state, config, PLANET, column).z[:-1] / interface_mass(state.mass)
        balanced, with_the_mass = M._exchange_of_heights(state, fluxes, carried, p, T, lift, PLANET)
        lift = with_the_mass - balanced
        return rates._replace(z=rates.z + jnp.concatenate([lift, jnp.zeros_like(lift[:1])]))

    assert growth(layers, False, naive_motion) * 3600 > 1.
