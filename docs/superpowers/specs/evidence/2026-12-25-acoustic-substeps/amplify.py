"""How much one split step amplifies each Fourier mode along x of a small disturbance to a uniform wind.

The ground is flat and the air dry.
"""

import numpy as np

import acoustic as A
from climt_fv._xp import tree_map
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma
from climt_fv.integrate import ws_rk3_substeps
from climt_fv.planet import Planet

COLUMNS = 12
EARTH = Planet.earth()


def climt(nz=28, lid=20.):
    s = np.concatenate([[0.], np.cumsum(np.sin(np.linspace(.1, np.pi - .1, nz)))])
    return lid + s / s[-1] * (1e5 - lid)


def basic(p, dx, wind, T=288., scheme="upwind3", columns=COLUMNS):
    """(config, column, state) of air in balance on the interfaces ``p`` (Pa); T is a number or a function of p."""
    p = np.asarray(p, float)
    config = DycoreConfig((p.size - 1, 1, columns), dx, "squares", False, scheme, scheme)
    column = Column(p[0], (np.diff(p) / (p[-1] - p[0]))[:, None, None])
    mass = np.diff(p)[:, None, None] / EARTH.g0 * np.ones(config.shape)
    middle = (.5 * (p[1:] + p[:-1]))[:, None, None]
    entropy = mass * sigma(T(middle) if callable(T) else T, middle, mass, (), EARTH)
    z = balanced_heights(mass, entropy, (), 0., EARTH, column)
    zero = np.zeros(config.shape)
    return config, column, DycoreState((zero + wind,), mass, entropy, (), z, zero)


def largest(matrix, dt, cells):
    values = np.linalg.eigvals(matrix)
    i = np.argmax(np.abs(values))
    return np.log(np.abs(values[i])) / dt * 3600, cells, abs(np.angle(values[i])) / dt


class Modes:
    """The matrices of one basic state on the disturbances exp(i wave x), x in cells, by central differences.

    A disturbance is the vector (u, mass, entropy, z, w) of nz numbers each, in units of about their size. All unit
    disturbances, cosine and sine, go through the scheme at once along y, which a slice does not couple.
    """

    H = 1e-5

    def __init__(self, p, dx, wind=0., **kw):
        self.config, self.column, self.state = basic(p, dx, wind, **kw)
        self.nz, _, self.columns = self.config.shape
        m = self.state.mass[:, :, :1]
        self.scale = (1., m, 1e3 * m, 100., 1.)

    def _disturbed(self, wave, sign):
        x, size = np.arange(self.columns), 5 * self.nz
        shape = np.stack([np.cos(wave * x), np.sin(wave * x)])
        v = sign * self.H * np.einsum("ij,sx->ijsx", np.eye(size), shape).reshape(size, 2 * size, -1)
        u, m, e, z, w = [a * b for a, b in zip(np.split(v, 5), self.scale)]
        s = self.state
        return DycoreState((s.wind[0] + u,), s.mass + m, s.entropy + e, (),
                           s.z + np.concatenate([z, 0 * z[:1]]), s.w + w)

    def _pack(self, s):
        return np.concatenate([a / b for a, b in zip((s.wind[0], s.mass, s.entropy, s.z[:-1], s.w), self.scale)])

    def _matrix(self, function, wave):
        up, down = [function(self._disturbed(wave, sign)) for sign in (1, -1)]
        r = ((up - down) / (2 * self.H))[:, :, 0].reshape(up.shape[0], -1, 2)
        return r[..., 0] + 1j * r[..., 1]

    def rate(self, wave):
        return self._matrix(lambda s: self._pack(A.whole_rate(s, self.config, EARTH, self.column)), wave)

    def sub(self, wave, dtau, offcentre, damping):
        """Matrices of a sub-step: new (y, p) from old y, the stage's state and the p of the sub-step before."""
        args = (dtau, self.config, EARTH, self.column, offcentre, damping)

        def one(y, at, before):
            y, p, _ = A.sub_step(y, before, A.whole_rate(at, self.config, EARTH, self.column),
                                 A.frozen(at, self.config, EARTH, self.column), *args)
            return np.concatenate([self._pack(y), np.broadcast_to(p, y.mass.shape)])
        still = self.state
        own = self._matrix(lambda s: one(s, still, 0 * s.mass), wave)
        at = self._matrix(lambda s: one(tree_map(lambda a, b: a + 0 * b, still, s), s, 0 * s.mass), wave)
        # p enters only as damping x (p - before) in the push on the wind: take its matrix from the mass, whose
        # disturbance j < nz is a pressure of 1

        def before(s):
            unit = (s.mass - self.state.mass) / self.scale[1]
            return one(tree_map(lambda a, b: a + 0 * b, still, s), still, unit)
        return own, at, self._matrix(before, wave)[:, self.nz:2 * self.nz]

    def start(self, wave):
        """The pressure departure p'(y) - p'(y*) of a disturbance y - y*."""
        f = A.frozen(self.state, self.config, EARTH, self.column)
        return self._matrix(lambda s: A.pressure_departure(f, A.minus(s, self.state)), wave)

    def at_rest(self, dtau, offcentre, damping, waves=None):
        """Growth at rest, where a step is its sub-steps: (per hour, wavelength in cells, frequency in rad/s)."""
        best = (-np.inf, 0, 0)
        for m in (waves or range(1, self.columns // 2 + 1)):
            own, _, before = self.sub(2 * np.pi * m / self.columns, dtau, offcentre, damping)
            best = max(best, largest(np.hstack([own, before]), dtau, self.columns / m))
        return best

    def amplification(self, wave, dt, n, offcentre=.1, damping=.1):
        """Matrix of a whole step."""
        size = 5 * self.nz
        start = self.start(wave)
        at = np.eye(size, dtype=complex)
        made = {}
        for count, fraction in ws_rk3_substeps(n):
            if fraction not in made:
                made[fraction] = self.sub(wave, fraction * dt, offcentre, damping)
            own, from_at, from_p = made[fraction]
            v, before = np.eye(size, dtype=complex), start @ (np.eye(size) - at)
            for _ in range(count):
                both = own @ v + from_p @ before + from_at @ at
                v, before = both[:size], both[size:]
            at = v
        return at

    def growth(self, dt, n, offcentre=.1, damping=.1, waves=None):
        """(largest growth per hour, its wavelength in cells, its frequency in rad/s) over the waves of the box."""
        best = (-np.inf, 0, 0)
        for m in (waves or range(1, self.columns // 2 + 1)):
            matrix = self.amplification(2 * np.pi * m / self.columns, dt, n, offcentre, damping)
            best = max(best, largest(matrix, dt, self.columns / m))
        return best
