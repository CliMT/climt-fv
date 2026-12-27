"""Rates of the prototype (repair.py) for the library's test of ``SphereConfig(polar_filter="fluxes")``.

    PYTHONPATH=<this repository> python golden.py OUTPUT.npz

Rough states over rough ground, without a bound on the water that may leave a cell: there the library differs on purpose,
because it no longer cuts the flows along the filtered rows by the share of the cell to their east."""

import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from repair import tendency  # noqa: E402
from tests.dycore_sphere_helpers import PLANET, random_state  # noqa: E402

CASES = {"dry": (0, {}), "moist": (2, {}), "centred": (1, dict(upwind=0., scalar_scheme="centred2", limiter=None)),
         "limited": (1, dict(limiter="monotone"))}
out = {}
for name, (water, options) in CASES.items():
    config, state, column = random_state(5, 8, 10, water=water, **options)
    rates, report = tendency(jax.tree.map(jnp.asarray, state), config, PLANET, column)
    out.update({f"{name}.shares": column.shares, f"{name}.ground": column.ground, f"{name}.heat": report.heat})
    for kind, fields in (("state", state), ("rate", rates)):
        out.update({f"{name}.{kind}.{field}": getattr(fields, field) for field in fields._fields[:4]})
        out.update({f"{name}.{kind}.water{n}": q for n, q in enumerate(fields.water)})
np.savez_compressed(sys.argv[1], **{key: np.asarray(value) for key, value in out.items()})
