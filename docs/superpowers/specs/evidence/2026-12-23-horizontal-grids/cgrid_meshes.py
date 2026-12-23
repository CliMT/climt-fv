"""C-grids of any shape on the sphere, and the shallow-water budgets on them. Evidence for docs/horizontal_grids.md, not
library code.

A grid is three things (section 2 of the page): the divergence D, one symmetric matrix M_i per cell, and the
antisymmetric turning operator N. ``CGrid`` builds them from cell centres, corners and polygons; ``icosahedral`` and
``cubed_sphere`` make those. NumPy only."""

import numpy as np


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def arc(a, b):
    """Angle between unit vectors."""
    return 2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1))


def triangle_area(a, b, c):
    """Signed area of a spherical triangle, positive if a, b, c run counter-clockwise."""
    triple = np.einsum("...i,...i", a, np.cross(b, c))
    return 2 * np.arctan2(triple, 1 + (a * b).sum(-1) + (b * c).sum(-1) + (c * a).sum(-1))


# ------------------------------------------------------------------ meshes: (centres, corners, polygons)


def icosahedral(level, smoothing=100):
    """Hexagons and 12 pentagons, 10·4^level + 2 cells: the Voronoi cells of a subdivided icosahedron. ``smoothing``
    moves each centre to its cell's centroid that many times (Lloyd's algorithm)."""
    p = (1 + 5**.5) / 2
    x = unit(np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p],
                       [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]]))
    t = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(level):
        sides = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        sides, inverse = np.unique(sides, axis=0, return_inverse=True)
        a, b, c = (inverse.ravel() + len(x)).reshape(3, -1)
        x = np.concatenate([x, unit(x[sides[:, 0]] + x[sides[:, 1]])])
        t = np.concatenate([np.stack(k, 1) for k in ([t[:, 0], a, c], [t[:, 1], b, a], [t[:, 2], c, b], [a, b, c])])
    clockwise = triangle_area(*(x[t[:, k]] for k in range(3))) < 0
    t[clockwise] = t[clockwise][:, ::-1]

    after = {}                                  # around centre i, triangle n leads from neighbour j to neighbour k
    for n, (i, j, k) in enumerate(t.tolist()):
        after[i, j], after[j, k], after[k, i] = (k, n), (i, n), (j, n)
    start = {}
    for i, j in after:
        start.setdefault(i, j)
    polygons = []
    for i in range(len(x)):
        j, polygon = start[i], []
        while not polygon or j != start[i]:
            j, n = after[i, j]
            polygon.append(n)
        polygons.append(polygon)

    def circumcentres():
        return unit(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]))

    groups = [np.array([i for i, q in enumerate(polygons) if len(q) == k]) for k in (5, 6)]
    groups = [(i, np.array([polygons[n] for n in i])) for i in groups if len(i)]
    for _ in range(smoothing):
        corners, centroid = circumcentres(), np.zeros_like(x)
        for i, polygon in groups:
            a, b = corners[polygon], corners[np.roll(polygon, -1, 1)]
            centroid[i] = (triangle_area(x[i, None], a, b)[..., None] * (x[i, None] + a + b)).sum(1)
        x = unit(centroid)
    return x, circumcentres(), polygons


def cubed_sphere(n):
    """The equiangular cubed sphere, 6 n² cells."""
    def face(a, b, k):
        p, q = np.tan(a), np.tan(b)
        o = np.ones_like(p)
        return unit(np.stack([(o, p, q), (-p, o, q), (-o, -p, q), (p, -o, q), (-q, p, o), (q, p, -o)][k], -1))

    e = np.linspace(-np.pi / 4, np.pi / 4, n + 1)
    m = .5 * (e[1:] + e[:-1])
    x = np.concatenate([face(*np.meshgrid(m, m, indexing="ij"), k).reshape(-1, 3) for k in range(6)])
    corners = np.concatenate([face(*np.meshgrid(e, e, indexing="ij"), k).reshape(-1, 3) for k in range(6)])
    _, index, inverse = np.unique(np.round(corners, 9) + 0., axis=0, return_index=True, return_inverse=True)
    c = inverse.ravel().reshape(6, n + 1, n + 1)
    polygons = np.stack([c[:, :-1, :-1], c[:, 1:, :-1], c[:, 1:, 1:], c[:, :-1, 1:]], -1).reshape(-1, 4)
    corners = corners[index]
    clockwise = triangle_area(*(corners[polygons[:, k]] for k in range(3))) < 0
    polygons[clockwise] = polygons[clockwise][:, ::-1]
    return x, corners, polygons.tolist()


# ------------------------------------------------------------------ the operators


class CGrid:
    """D, M_i and N for a mesh on a sphere of radius ``r``.

    Edge e points from cell ``c1`` to cell ``c2``, with corner ``v1`` on its right and ``v2`` on its left. If
    centre-to-centre lines cross the edges at right angles, M_i is diagonal, ½·length/d. Otherwise it is a full
    symmetric matrix that is exact for a uniform wind; with ``balanced`` rigid rotation also has its exact flux."""

    def __init__(self, x, corners, polygons, r=1., balanced=True):
        self.r, self.x, self.corners = r, x, corners
        side, ends = {}, []
        for i, polygon in enumerate(polygons):
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                if (b, a) in side:
                    ends[side[b, a]][1] = i
                else:
                    side[a, b] = len(ends)
                    ends.append([i, -1, a, b])
        self.c1, self.c2, self.v1, self.v2 = np.array(ends).T
        self.n_cells, self.n_edges, self.n_corners = len(x), len(ends), len(corners)
        a, b, p, q = x[self.c1], x[self.c2], corners[self.v1], corners[self.v2]
        self.d, self.length = r * arc(a, b), r * arc(p, q)
        crossing = unit(np.cross(np.cross(a, b), np.cross(p, q)))
        self.crossing = crossing * np.sign((crossing * a).sum(-1, keepdims=True))
        self.orthogonal = np.abs((unit(b - a) * unit(q - p)).sum(-1)).max() < 1e-9

        self.area = np.zeros(self.n_cells)
        turn, mass, kites = [], [], []
        for k in sorted({len(polygon) for polygon in polygons}):
            cells = np.array([i for i, polygon in enumerate(polygons) if len(polygon) == k])
            first = np.array([polygons[i] for i in cells])
            second = np.roll(first, -1, 1)
            edges = np.array([[side[p] if p in side else side[p[::-1]] for p in zip(*row)]
                              for row in zip(first.tolist(), second.tolist())])
            self._add_cells(cells, first, second, edges, turn, mass, kites)
        self.pair_e, self.pair_f, self.weight = (np.concatenate(z) for z in zip(*turn))
        self.mass_i, self.mass_e, self.mass_f, self.mass = (np.concatenate(z) for z in zip(*mass))
        self.kite_i, self.kite_v, self.kite = (np.concatenate(z) for z in zip(*kites))
        self.corner_area = np.bincount(self.kite_v, self.kite, self.n_corners)

        # Rigid rotation about the axis, wind r cos(phi) eastward: flux through each edge, and circulation along each d.
        self.arm2 = r**2 * (x[:, 0]**2 + x[:, 1]**2)
        self.rotation_flux = r**2 * (q[:, 2] - p[:, 2])
        if self.orthogonal:
            self.rotation = self.rotation_flux * self.d / self.length
        else:
            normal = np.cross(a, b)
            self.rotation = r * self.d * normal[:, 2] / np.linalg.norm(normal, axis=1)
            if balanced:
                self._balance_rotation()

    def _add_cells(self, cells, first, second, edges, turn, mass, kites):
        """Areas and matrix entries of the cells with k sides. Side s runs from corner ``first`` to ``second``."""
        k, r = first.shape[1], self.r
        x, a, b = self.x[cells][:, None], self.corners[first], self.corners[second]
        sign = np.where(self.c1[edges] == cells[:, None], 1., -1.)
        here, there = self.crossing[edges], np.roll(self.crossing[edges], -1, 1)
        kite = r**2 * (triangle_area(x, here, b) + triangle_area(x, b, there))         # the cell's share of each corner
        self.area[cells] = kite.sum(1)
        kites.append((np.repeat(cells, k), second.ravel(), kite.ravel()))
        share = kite / kite.sum(1, keepdims=True)
        for m in range(k):
            passed = 0.
            for n in range(m + 1, k):
                passed = passed + share[:, n - 1]
                turn.append((edges[:, m], edges[:, n], sign[:, m] * sign[:, n] * (.5 - passed)))
        if self.orthogonal:
            for m in range(k):
                mass.append((cells, edges[:, m], edges[:, m], (.5 * self.length / self.d)[edges[:, m]]))
            return
        # Outward vectors to the neighbours (dist) and outward normals times length (face), in the tangent plane.
        dist = r * (np.where(sign[..., None] > 0, self.x[self.c2[edges]], self.x[self.c1[edges]]) - x)
        dist = dist - (dist * x).sum(-1, keepdims=True) * x
        face = r * np.cross(b - a, x)
        radial = np.einsum("ci,cj->cij", x[:, 0], x[:, 0])
        cross = np.einsum("cei,cej->cij", dist, face)
        middle = np.linalg.inv(.5 * (cross + cross.transpose(0, 2, 1)) + radial)
        exact = np.einsum("cei,cij,cfj->cef", face, middle, face)
        gram = np.einsum("cei,cej->cij", dist, dist) + radial
        rest = np.eye(k) - np.einsum("cei,cij,cfj->cef", dist, np.linalg.inv(gram), dist)
        matrix = .5 * (exact + (self.length / self.d)[edges].mean(1)[:, None, None] * rest)
        for m in range(k):
            for n in range(k):
                mass.append((cells, edges[:, m], edges[:, n], sign[:, m] * sign[:, n] * matrix[:, m, n]))

    def _balance_rotation(self):
        """The smallest symmetric rank-two change of each M_i after which M_i X = ½L on every edge of the cell."""
        X, i, e, f = self.rotation, self.mass_i, self.mass_e, self.mass_f
        keys, first, inverse = np.unique(i * self.n_edges + e, return_index=True, return_inverse=True)
        miss = .5 * self.rotation_flux[e[first]] - np.bincount(inverse, self.mass * X[f])
        miss_e, miss_f = miss[inverse], miss[np.searchsorted(keys, i * self.n_edges + f)]
        size = np.bincount(i[first], X[e[first]]**2, self.n_cells)
        size = np.where(size > 1e-12 * size.max(), size, np.inf)[i]       # a cell centred on a pole has X = L = 0
        along = np.bincount(i[first], miss * X[e[first]], self.n_cells)[i]
        self.mass = self.mass + (miss_e * X[f] + X[e] * miss_f) / size - along * X[e] * X[f] / size**2

    def div(self, F):
        """D F: net outflow of every cell."""
        return np.bincount(self.c1, F, self.n_cells) - np.bincount(self.c2, F, self.n_cells)

    def diff(self, B):
        """Difference of a cell value along every edge; equal to −Dᵀ B."""
        return B[self.c2] - B[self.c1]

    def curl(self, U):
        """Circulation around every corner."""
        return np.bincount(self.v2, U, self.n_corners) - np.bincount(self.v1, U, self.n_corners)

    def flux(self, h, U):
        """Σ_i h_i M_i U: the mass flux through every edge."""
        return np.bincount(self.mass_e, h[self.mass_i] * self.mass * U[self.mass_f], self.n_edges)

    def product(self, U, V):
        """Uᵀ M_i V in every cell."""
        return np.bincount(self.mass_i, self.mass * U[self.mass_e] * V[self.mass_f], self.n_cells)

    def turn(self, S, F):
        """N F, where N_ef = w_ef S_ef = −N_fe and S has one value per pair of edges."""
        N = self.weight * S
        return (np.bincount(self.pair_e, N * F[self.pair_f], self.n_edges)
                - np.bincount(self.pair_f, N * F[self.pair_e], self.n_edges))

    def to_pairs(self, q):
        """Corner values averaged to edges, then to pairs of edges."""
        q_edge = .5 * (q[self.v1] + q[self.v2])
        return .5 * (q_edge[self.pair_e] + q_edge[self.pair_f])

    def to_corners(self, h):
        return np.bincount(self.kite_v, self.kite * h[self.kite_i], self.n_corners) / self.corner_area


class ShallowWater:
    """Energy-conserving shallow water on a ``CGrid``. State: h per cell and U = wind × distance along every d.

    ``correct`` changes the potential-vorticity factors by the smallest amount that cancels the spurious torque."""

    def __init__(self, grid, omega, g, correct=False):
        self.grid, self.omega, self.g, self.correct = grid, omega, g, correct
        self.f = 2 * omega * grid.corners[:, 2]

    def parts(self, h, U):
        """dh/dt, and dU/dt split into its pressure, planetary and advection parts."""
        G = self.grid
        F, h_corner = G.flux(h, U), G.to_corners(h)
        dh = -G.div(F) / G.area
        zeta = G.curl(U) / G.corner_area
        return dh, {"pressure": -self.g * G.diff(h),
                    "planetary": G.turn(G.to_pairs(self.f / h_corner), F),
                    "advection": G.turn(G.to_pairs(zeta / h_corner), F) - G.diff(.5 * G.product(U, U) / G.area)}

    def torques(self, h, U):
        """Rate of change of angular momentum by each part; all three are 0 in the exact equations."""
        G = self.grid
        dh, dU = self.parts(h, U)
        T = {name: G.flux(h, G.rotation) @ value for name, value in dU.items()}
        T["planetary"] += self.omega * (G.area * G.arm2) @ dh
        T["advection"] += dh @ G.product(G.rotation, U)
        return T

    def correction(self, h, U):
        """dS per pair of edges: its torque is minus the total of ``torques``, and it does no work."""
        G = self.grid
        F, Y = G.flux(h, U), G.flux(h, G.rotation)
        lever = G.weight * (Y[G.pair_e] * F[G.pair_f] - Y[G.pair_f] * F[G.pair_e])
        return -sum(self.torques(h, U).values()) * lever / (lever @ lever)

    def tendency(self, h, U):
        dh, dU = self.parts(h, U)
        total = sum(dU.values())
        if self.correct:
            total = total + self.grid.turn(self.correction(h, U), self.grid.flux(h, U))
        return dh, total

    def energy(self, h, U):
        G = self.grid
        return .5 * U @ G.flux(h, U), .5 * self.g * G.area @ h**2

    def angular_momentum(self, h, U):
        """Relative and planetary parts."""
        G = self.grid
        return G.rotation @ G.flux(h, U), self.omega * (G.area * G.arm2) @ h

    def energy_rate(self, h, U):
        """dE/dt over the sum of the sizes of its terms."""
        G = self.grid
        dh, dU = self.tendency(h, U)
        F, B = G.flux(h, U), .5 * G.product(U, U) + self.g * G.area * h
        return (F @ dU + B @ dh) / (np.abs(F) @ np.abs(dU) + np.abs(B) @ np.abs(dh))
