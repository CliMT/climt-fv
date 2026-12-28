"""The compressible box between plates with acoustic sub-steps: cases on every lattice, the step with conduction and
viscosity held (the negative control, which the package does not have), and the growth of small disturbances."""

from dataclasses import replace

import numpy as np

from climt_fv import dycore
from climt_fv._xp import tree_map
from climt_fv.benard import box, cases
from climt_fv.benard.physics import physics
from climt_fv.dycore import DycoreConfig

LATTICES = ("slice", "squares", "hexagons")


def layer(ra, lattice="slice", cells=8, n_acoustic=4, contrast=.1, **options):
    """(config, params, column, state) of ``cases.thin_layer`` with ``cells`` in every direction; on "squares" and
    "hexagons" the slice is repeated along y."""
    config, params, column, state = cases.thin_layer(ra, contrast=contrast, cells=cells)
    slab = lattice == "slice"
    grid = DycoreConfig((cells, 1 if slab else cells, cells), config.dycore.spacing,
                        lattice="squares" if slab else lattice, scalar_scheme="centred2", momentum_scheme="centred2",
                        limiter=None, n_acoustic=n_acoustic, **options)
    config = replace(config, dycore=grid)
    if not slab:
        wide = tree_map(lambda a: np.repeat(a, cells, axis=-2), (state.air._replace(wind=()), state.slab))
        winds = tuple(0 * wide[0].mass for _ in grid.geometry.shifts)
        state = state._replace(air=wide[0]._replace(wind=winds), slab=wide[1])
    return config, params, column, state


def held_step(state, config, params, column, dt):
    """The air after a step with all sources evaluated once, at its start, and held."""
    out, _ = physics(state.air, state.slab, dt, config.kind, config.surface, config.dycore, params)
    return dycore.step(state.air, config.dycore, params.planet, column, dt, dycore.sources.add(*out.values()))[0]


def box_step(state, config, params, column, dt):
    """The air after ``box.step``."""
    return box.step(state, config, params, column, dt).air


def growth(advance, case, dt, h=1e-4):
    """ln of the largest amplification by one step ``advance`` of any wave of the box, about air at rest.

    From the step's matrix by central differences, one column disturbed at a time, and a Fourier transform along x and
    y. Round-off gives about 1e-12/``h``.
    """
    config, params, column, state = case
    air = state.air
    still = tree_map(lambda a: a.mean(axis=(1, 2), keepdims=True) + 0 * a, air)
    nz, ny, nx = config.dycore.shape
    # disturbances of about the same energy: 1 m/s, and the share 1/347 of a layer's mass, entropy and depth
    mass = still.mass[:, :1, :1]
    depth = (still.z[:-1] - still.z[1:])[:, :1, :1]
    units = (*(1. for _ in air.wind), mass / 347., 700. * mass / 347., depth / 347., 1.)

    def pack(s):
        return np.concatenate([a / u for a, u in zip((*s.wind, s.mass, s.entropy, s.z[:-1], s.w), units)])

    def disturbed(n, size):
        v = np.zeros((len(units) * nz, ny, nx))
        v[n, 0, 0] = size
        *wind, m, entropy, z, w = (a * u for a, u in zip(np.split(v, len(units)), units, strict=True))
        s = still._replace(wind=tuple(a + b for a, b in zip(still.wind, wind)), mass=still.mass + m,
                           entropy=still.entropy + entropy, w=still.w + w,
                           z=still.z + np.concatenate([z, 0 * z[:1]]))
        return pack(advance(state._replace(air=s), config, params, column, dt))

    columns = [(disturbed(n, h) - disturbed(n, -h)) / (2 * h) for n in range(len(units) * nz)]
    waves = np.fft.fft2(np.array(columns), axes=(2, 3)).transpose(2, 3, 1, 0)       # (wave y, wave x, out, in)
    return float(np.log(np.abs(np.linalg.eigvals(waves)).max()))
