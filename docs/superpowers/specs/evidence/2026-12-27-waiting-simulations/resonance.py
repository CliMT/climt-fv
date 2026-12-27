"""Issue 46: the growth of every wave under one whole step, in wind with shear, from the package's step itself.

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/resonance.py "KEY=VALUE ..." ...

From the root of the repository. The setting of shear.py (words top, bottom, rows, columns, nz, lattice, scheme, dx, n) with off=0.1, the off-centring,
and share=0.4,0.5,...: the steps to try, as shares of the limit of max_stable_dt (safety 1). The step is differentiated about the wind, one cell
and field at a time; the flow is the same in every column, so a Fourier transform splits the result into one small matrix per wave. Its largest
eigenvalue is the growth per step. Prints, per step, the fastest growth per hour in e-foldings, its wave (waves along x, along y in the box) and
the angle through which that eigenvalue and the wave's sound on the lattice (on squares 2 c sqrt(sin2 / dx2 + sin2 / dy2) dt) turn per step, in units of pi.
cross (m/s) is a uniform wind along y. With cross=0 nothing flows through the faces along y; there the upwinded face value has no derivative, and
jax.jvp takes that of the mean of both sides, without damping. So check a slow growth with cross=1: runs from noise (shear.py) may not grow."""
import sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.model import max_stable_dt, step
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma
from climt_fv.planet import Planet

PLANET = Planet.earth()


def scan(top="60", bottom="-20", rows="24", columns="24", nz="10", lattice="squares", scheme="upwind3", dx="1000", n="4", off=".1", cross="0",
         share=".3,.4,.5,.6,.7,.8,.9,1"):
    shape = (int(nz), int(rows), int(columns))
    config = DycoreConfig(shape, float(dx), lattice, n_acoustic=int(n) or None, off_centring=float(off), scalar_scheme=scheme, momentum_scheme=scheme)
    edges = np.linspace(1e3, 1e5, shape[0] + 1)[:, None, None]
    middle, zero = .5 * (edges[1:] + edges[:-1]), np.zeros(shape)
    mass = np.diff(edges, axis=0) / PLANET.g0 + zero
    column = Column(1e3, np.full((shape[0], 1, 1), 1 / shape[0]))
    entropy = mass * sigma(288., middle, mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    u = zero + np.linspace(float(top), float(bottom), shape[0])[:, None, None]
    winds = tuple(a * u + b * float(cross) for a, b in config.geometry.normals)
    base = jax.tree.map(jnp.asarray, DycoreState(winds, mass, entropy, (), z, zero))
    limit = float(max_stable_dt(base, config, PLANET, safety=1., column=column))
    # Scales that make the fields alike: wind, share of mass, share of entropy, height in units of c / g, w.
    layers, directions = shape[0], len(base.wind)
    scales = jnp.asarray(np.concatenate([np.ones(directions * layers), mass[:, 0, 0] / 340, np.asarray(entropy)[:, 0, 0] / 340, np.full(layers, 30.), np.ones(layers)]))
    fields = directions + 4

    def pack(s):
        return jnp.concatenate([*s.wind, s.mass, s.entropy, s.z[:-1], s.w])

    def unpack(q):
        q = q.reshape(fields, *shape)
        return DycoreState(tuple(q[:directions]), q[-4], q[-3], (), jnp.concatenate([q[-2], base.z[-1:]]), q[-1])

    @jax.jit
    def responses(dt):
        start = pack(base)

        def one(k):
            nudge = jnp.zeros(start.shape).at[k, 0, 0].set(scales[k])
            return jax.jvp(lambda q: pack(step(unpack(q), config, PLANET, column, dt)[0]), (start,), (nudge,))[1] / scales[:, None, None]
        return jax.lax.map(one, jnp.arange(fields * layers), batch_size=10)

    for part in share.split(","):
        dt = float(part) * limit
        matrices = np.moveaxis(np.fft.fft2(np.asarray(responses(dt))), 0, -1)              # (out, ky, kx, in)
        matrices = np.moveaxis(matrices, 0, 2)[:, :shape[2] // 2 + 1]                       # (ky, kx, out, in)
        values = np.linalg.eigvals(matrices)
        size = abs(values).max(-1)
        ky, kx = np.unravel_index(size.argmax(), size.shape)
        value = values[ky, kx][abs(values[ky, kx]).argmax()]
        cells = config.geometry
        waves = sum(np.sin(np.pi * (kx * along / shape[2] + ky * up / shape[1]))**2 for up, along in cells.shifts)
        turn = 2 * 340.2 * np.sqrt(waves * cells.per_area / cells.distance) * dt / np.pi
        grows = np.log(size.max()) / dt * 3600
        many = int((np.log(size) / dt * 3600 > .1).sum())
        print(f"  {part:>4s} x limit, {dt:6.3f} s: {grows:+9.4f} per hour; wave ({kx}, {ky if ky <= shape[1] // 2 else ky - shape[1]}), turns {np.angle(value) / np.pi:+.2f} pi, "
              f"its sound {turn:.2f} pi; {many} of {size.size} waves grow by more than 0.1 per hour", flush=True)


for words in sys.argv[1:]:
    print(words, flush=True)
    scan(**dict(word.split("=") for word in words.split()))
