"""How the split step changes small disturbances to a uniform wind over flat ground, one Fourier mode along x at a time.

The matrices are central differences of the package's own functions, and the stages are put together by its own
``ws_rk3``. The air is dry. There is no limiter: a limited scheme is not linear, so it has no such matrix.
"""

import numpy as np

from climt_fv._xp import tree_map
from climt_fv.dycore import acoustic
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.motion import motion_and_parts
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma
from climt_fv.integrate import ws_rk3
from climt_fv.planet import Planet

PLANET = Planet.earth()
H = 1e-5        # size of the disturbances, in the units of Modes.scale


def climts_layers(nz=28, lid=20.):
    """The pressures (Pa) of the nz + 1 interfaces of ``climt.get_grid``: thin layers at the lid and the ground."""
    below_lid = np.concatenate([[0.], np.cumsum(np.sin(np.linspace(.1, np.pi - .1, nz)))])
    return lid + below_lid / below_lid[-1] * (1e5 - lid)


def stage_terms(state, config, planet, column):
    """(rates, frozen) of a stage at ``state`` without sources, as ``model.step`` takes them."""
    slope = slopes(state, config, planet, column)
    rates, heat, parts = motion_and_parts(state, slope, 0 * state.mass, config, planet, column)
    return rates, acoustic.frozen(state, parts, heat, slope, planet)


class Modes:
    """Matrices of one basic state on the disturbances exp(i ``wave`` x), x in cells.

    The basic state is dry air of temperature ``T`` (K) in balance on the interfaces ``p`` (Pa), in the uniform
    ``wind`` (m/s), in cells of ``spacing`` m. A disturbance is the vector (wind, mass, entropy, z, w) of nz numbers
    each, in units of about their size. ``wave`` must fit the ``columns`` cells of the box.
    """

    def __init__(self, p, spacing, wind=0., *, T=288., scheme="upwind3", columns=12, off_centring=.1,
                 sound_damping=.05):
        p = np.asarray(p, float)
        self.nz, self.columns = p.size - 1, columns
        self.config = DycoreConfig((self.nz, 1, columns), spacing, scalar_scheme=scheme, momentum_scheme=scheme,
                                   limiter=None, off_centring=off_centring, sound_damping=sound_damping)
        self.column = Column(p[0], (np.diff(p) / (p[-1] - p[0]))[:, None, None])
        zero = np.zeros(self.config.shape)
        mass = np.diff(p)[:, None, None] / PLANET.g0 + zero
        entropy = mass * sigma(T, .5 * (p[1:] + p[:-1])[:, None, None], mass, (), PLANET)
        z = balanced_heights(mass, entropy, (), 0., PLANET, self.column)
        self.state = DycoreState((zero + wind,), mass, entropy, (), z, zero)
        self.scale = (1., mass[:, :, :1], 1e3 * mass[:, :, :1], 100., 1.)

    def _disturbed(self, wave, sign):
        """The basic state with ``sign`` x every unit disturbance, cosine and sine.

        They lie side by side along y, which a slice does not couple, so one call takes them all."""
        x, size = np.arange(self.columns), 5 * self.nz
        shapes = np.stack([np.cos(wave * x), np.sin(wave * x)])
        units = sign * H * np.einsum("ij,sx->ijsx", np.eye(size), shapes).reshape(size, 2 * size, -1)
        wind, mass, entropy, z, w = [unit * scale for unit, scale in zip(np.split(units, 5), self.scale)]
        s = self.state
        return DycoreState((s.wind[0] + wind,), s.mass + mass, s.entropy + entropy, (),
                           s.z + np.concatenate([z, 0 * z[:1]]), s.w + w)

    def _matrix(self, function, wave):
        """The derivative of ``function``, from states to states or rates, on the disturbances."""
        def vectors(sign):
            s = function(self._disturbed(wave, sign))
            return np.concatenate([a / scale for a, scale in zip(
                (s.wind[0], s.mass, s.entropy, s.z[:-1], s.w), self.scale)])
        at_the_first_cell = ((vectors(1) - vectors(-1)) / (2 * H))[:, :, 0].reshape(5 * self.nz, -1, 2)
        return at_the_first_cell[..., 0] + 1j * at_the_first_cell[..., 1]

    def rate(self, wave):
        """Matrix of the whole rate of change, 1/s."""
        return self._matrix(lambda s: stage_terms(s, self.config, PLANET, self.column)[0], wave)

    def sub_step(self, wave, dtau):
        """(own, from_stage): a sub-step of ``dtau`` s makes own @ (what it starts from) + from_stage @ (the stage's
        state)."""
        def one(y, stage):
            return acoustic.sub_step(y, *stage_terms(stage, self.config, PLANET, self.column), dtau, self.config,
                                     PLANET, self.column)[0]
        return (self._matrix(lambda s: one(s, self.state), wave),
                self._matrix(lambda s: one(tree_map(lambda a, b: a + 0 * b, self.state, s), s), wave))

    def step(self, wave, dt, n):
        """Matrix of a step of ``dt`` s with ``n`` sub-steps in the last stage."""
        made = {}

        def fast_step(y, stage, _, dtau):
            if dtau not in made:
                made[dtau] = self.sub_step(wave, dtau)
            own, from_stage = made[dtau]
            return own @ y + from_stage @ stage, 0.
        return ws_rk3(np.eye(5 * self.nz, dtype=complex), lambda stage: (stage, None), dt, fast_step=fast_step,
                      n_substeps=n)[0]

    def growth(self, dt, n):
        """(e-foldings per hour, wavelength in cells, frequency in rad/s) of the mode that a step amplifies most, over
        all waves that fit the box."""
        def largest(m):
            values = np.linalg.eigvals(self.step(2 * np.pi * m / self.columns, dt, n))
            value = values[np.argmax(np.abs(values))]
            return np.log(np.abs(value)) / dt * 3600, self.columns / m, abs(np.angle(value)) / dt
        return max(largest(m) for m in range(1, self.columns // 2 + 1))
