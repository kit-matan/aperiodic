"""The magnetic part of a pair distribution function: how the moments of two atoms at the distance r
are turned to each other, and so also order that reaches only a few neighbours.

Moments m (Bohr magnetons) of all pairs of atoms i of a cell and j around them scatter, summed over all
directions of Q,

    I(Q) = p^2 [ sum over i, j of f_i f_j ( A sin x / x + B (sin x / x^3 - cos x / x^2) )
                 + 2/3 sum over i of mu_i^2 f_i^2 ] ,      x = Q r_ij ,
    A = m_i.m_j - (m_i.u)(m_j.u) ,   B = 3 (m_i.u)(m_j.u) - m_i.m_j ,   u along r_ij ,

p = 2.695 fm, mu the effective moment of an atom, by which it scatters alone. Its sine transform is

    d(r) = 2/pi  integral of Q I(Q) sin(Q r)
         = p^2 [ sum of A delta(r - r_ij) / r_ij + B r / r_ij^3 (for r < r_ij) - 4 pi r rho 2/3 M^2 ] ,

folded with the form factors; the last term is that of a net moment M. A neutron measurement holds
d(r) N / (sum b)^2 beside the G(r) of the nuclei. Divided by the form factors and by 2/3 p^2 sum of
mu^2, without the scattering of single atoms, d(r) is the normalised function f(r).
(Blech & Averbach, Physics 1, 31 (1964); Frandsen, Yang & Billinge, Acta Cryst. A70, 3 (2014);
Frandsen & Billinge, Acta Cryst. A71, 325 (2015).)

Correlations that fade are A and B times exp(-r/xi), with a second length along one direction if they
are those of layers or chains, and a third across it. Without any order `correlations` give m_i.m_j / mu^2
shell by shell.
"""
from __future__ import annotations

import numpy as np

from .scattering import MAGNETIC_LENGTH, magnetic_form_factor

MODES = (True, False, "only", "normalised")
END = 20.0               # 1/Angstrom, where nothing is left of any form factor
BEYOND = 12.0, 60.0      # Angstrom beyond the last point, in which the sum over pairs fades out:
#                          as long as the longest period of the moments, within these limits
SAME_SHELL = 0.15        # Angstrom between the distance of a shell as given and as it is
LANTHANIDES = "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()


def effective_moment(ion, g=2.0):
    """In Bohr magnetons: of the spins alone for the first row of transition metals, of the ground state
    by Hund's rules for lanthanides. None for others."""
    from .magcalc import free_spin, neutral, valence
    element, charge = neutral(ion), valence(ion)
    if element in LANTHANIDES and charge >= 2:
        n = LANTHANIDES.index(element) + 3 - charge
        if not 0 < n < 14:
            return None
        S = min(n, 14 - n) / 2
        filled = n % 7
        L = sum(range(3, 3 - filled, -1))
        J = abs(L - S) if n < 7 else L + S
        if not J:
            return None
        lande = 1.5 + (S * (S + 1) - L * (L + 1)) / (2 * J * (J + 1))
        return lande * np.sqrt(J * (J + 1))
    S = free_spin(ion)
    return None if S is None else g * np.sqrt(S * (S + 1))


class Moments:
    """The magnetic atoms around each magnetic atom of the asymmetric unit."""

    def __init__(self, of, own, name="phase"):
        """`of` are the `Neighbours` of the same structure, `own` the `InPairs`."""
        st = self.structure = of.structure
        self.name, self.start = name, of.start
        self.sites = [i for i, a in enumerate(st.atoms) if a.magnetic]
        self.images = [(i, op) for i, op, _ in of.images if st.atoms[i].magnetic]
        self.U = [S for i, _, S in of.images if st.atoms[i].magnetic]
        self.count, self.volume = of.count.astype(float), st.cell.volume
        self.kinds, self.kind = [], {}
        given = dict(own.mu_eff or {})
        self.mu = {}
        for i in self.sites:
            a = st.atoms[i]
            key = a.ion, a.g
            if key not in self.kinds:
                self.kinds.append(key)
            self.kind[i] = self.kinds.index(key)
            mu = next((given[k] for k in (a.label, a.ion, a.element) if k in given), None)
            self.mu[i] = effective_moment(a.ion, a.g) if mu is None else float(mu)
        unknown = set(given) - {k for i in self.sites
                                for a in [st.atoms[i]] for k in (a.label, a.ion, a.element)}
        if unknown:
            raise ValueError(f"{name}: mu_eff names {', '.join(sorted(map(str, unknown)))}, which is no "
                             "magnetic atom, ion or element")
        n = 1 + 2 * max(len(st.atoms[i].moment_mod) for i in self.sites)
        self.rows = {}                       # of the moments of an atom among its parameters
        for i in self.sites:
            names = st.atoms[i].names
            at = names.index("mx")
            self.rows[i] = np.arange(at, at + 3 + st.atoms[i].moment_mod.size)
        self.size = n
        self.beyond = self._longest_period()

    def _longest_period(self):
        st = self.structure
        H = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        waves = [np.zeros(3)]
        if self.size > 1:
            for m in st.group.harmonics((self.size - 1) // 2):
                waves.append(m @ np.atleast_2d(st.group.q))
        q = np.linalg.norm(np.concatenate([H + k for k in waves]) @ np.linalg.inv(st.cell.direct).T, axis=1)
        return float(np.clip(5 * np.ceil(1 / q[q > 1e-6].min() / 5), *BEYOND))

    def effective(self):
        """The effective moment of each magnetic atom of the asymmetric unit."""
        for i in self.sites:
            if self.mu[i] is None:
                a = self.structure.atoms[i]
                raise ValueError(f"{self.name}: the effective moment of {a.ion} is not known; give it "
                                 f"in Bohr magnetons, mu_eff: {{{a.ion}: ..}}, or 'magnetic: false' to "
                                 "leave the moments out")
        return np.array([self.mu[i] for i in self.sites])

    def alone(self, q, keep=()):
        """2/3 sum of mu^2 f^2 at each q, the same without f, and the slopes of both by the parameters."""
        mu, occ = self.effective(), np.array([self.structure.atoms[i].occ for i in self.sites])
        one = 2 / 3 * mu**2 * self.count[self.sites]
        f2 = np.stack([self.form(self.kind[i], q) ** 2 for i in self.sites], axis=1)
        whole, slopes = one @ occ, np.zeros(len(keep))
        curve, bends = f2 @ (one * occ), np.zeros((len(q), len(keep)))
        for c, k in enumerate(keep):
            for m, i in enumerate(self.sites):
                if k == self.start[i]:
                    slopes[c], bends[:, c] = one[m], one[m] * f2[:, m]
        return curve, whole, bends, slopes

    def form(self, kind, q):
        return magnetic_form_factor(self.kinds[kind][0], q / (4 * np.pi), self.kinds[kind][1])

    # The moments -----------------------------------------------------------------------------
    def vectors(self):
        """Of every image: its waves (images, waves, 3) along unit vectors on the edges of the cell, and
        what each becomes with the parameters of its atom."""
        st = self.structure
        out, slopes = np.zeros((len(self.images), self.size, 3)), []
        own = np.zeros((len(st.atoms), self.size, 3))
        for i in self.sites:
            p = st.atoms[i].get()[self.rows[i]].reshape(-1, 3)
            own[i, :len(p)] = p
        for k, (i, op) in enumerate(self.images):
            a, rows = st.atoms[i], self.rows[i]
            p = st.transform(a, a.get(), op)[rows].reshape(-1, 3)
            out[k, :len(p)] = p
            slopes.append(st.image_slopes(i, op)[rows])
        return own, out, slopes

    # The pairs -------------------------------------------------------------------------------
    def find(self, reach):
        """Their atoms, images and vectors in the cell, up to the distance `reach`."""
        from .pairs import NEAREST
        st = self.structure
        cell = st.cell
        places = np.array([op.R3 @ st.atoms[i].x + op.v[:3] for i, op in self.images])
        size = np.ceil(reach * cell.reciprocal_lengths + 0.5).astype(int)
        T = np.stack(np.meshgrid(*[np.arange(-s, s + 1) for s in size], indexing="ij"),
                     axis=-1).reshape(-1, 3)
        shift, out = T @ cell.direct, []
        for i in self.sites:
            d = places - st.atoms[i].x
            whole = np.round(d)
            d -= whole
            for k in range(len(places)):
                v = shift + d[k] @ cell.direct
                r2 = (v * v).sum(1)
                near = np.flatnonzero((r2 < reach**2) & (r2 > NEAREST**2))
                out.append((np.full(len(near), i), np.full(len(near), k), d[k] + T[near], r2[near]))
        i, k, vector, r2 = (np.concatenate(v) for v in zip(*out))
        order = np.argsort(r2, kind="stable")
        return i[order], k[order], vector[order]


class _Some:
    """Some of the magnetic pairs: what depends on their vectors and moments."""

    def __init__(self, of, own, i, k, vector, end, moments):
        self.of, self.own, self.i, self.k, self.vector = of, own, i, k, vector
        self.end = end
        st = of.structure
        atoms = st.atoms
        self.j = np.array([j for j, _ in of.images])[k]
        self.mine, self.theirs, self.turned = moments
        iso = np.array([a.isotropic for a in atoms])
        U = [np.array([a.U[0], 0, 0, 0, 0, 0]) if a.isotropic else a.U for a in atoms]
        self.iso_i, self.iso_j = iso[i], iso[self.j]
        self.U_i = np.array(U)[i]
        self.U_k = np.array([U[j] if atoms[j].isotropic else S @ U[j]
                             for (j, _), S in zip(of.images, of.U)])[k]
        occ = np.array([a.occ for a in atoms])
        self.occ_i, self.occ_j, self.n = occ[i], occ[self.j], of.count[i]
        cell, group = st.cell, st.group
        self.turns = None
        if of.size > 1:
            self.turns = group.harmonics((of.size - 1) // 2)
        self.__dict__.update(self.measure(cell.direct, cell.reciprocal_lengths, group.q))
        a, b = (np.array([of.kind.get(m, 0) for m in range(len(atoms))])[x] for x in (i, self.j))
        self.kinds = np.minimum(a, b) * len(of.kinds) + np.maximum(a, b)

    def tensor(self, unit, q):
        """(pairs, 3, 3): the average of m_i times m_j, and, for its slopes, how the waves of both go
        together, (pairs, waves, waves), and the same as the phase of each wave grows."""
        n = len(self.i)
        size = self.of.size
        C, turning = np.zeros((n, size, size)), []
        C[:, 0, 0] = 1
        if self.turns is not None:
            Q = self.turns @ np.atleast_2d(q)
            for w, phase in enumerate((2 * np.pi * self.vector @ Q.T).T):
                s, c = 1 + 2 * w, 2 + 2 * w
                cos, sin = np.cos(phase) / 2, np.sin(phase) / 2
                C[:, s, s] = C[:, c, c] = cos
                C[:, s, c], C[:, c, s] = -sin, sin
                D = np.zeros((n, size, size))
                D[:, s, s] = D[:, c, c] = -sin
                D[:, s, c], D[:, c, s] = -cos, cos
                turning.append((D, 2 * np.pi * Q[w]))
        a, b = self.mine[self.i] @ unit, self.theirs[self.k] @ unit
        return np.einsum("nab,nax,nby->nxy", C, a, b), C, turning, a, b

    def measure(self, direct, reciprocal, q):
        from .pairs import _Pairs
        v = self.vector @ direct
        r = np.sqrt((v * v).sum(1))
        u = v / r[:, None]
        t = u @ direct.T * reciprocal
        msd = _Pairs.along(self.U_i, self.iso_i, t) + _Pairs.along(self.U_k, self.iso_j, t)
        unit = direct / np.linalg.norm(direct, axis=1)[:, None]
        T, C, turning, a, b = self.tensor(unit, q)
        dot = np.trace(T, axis1=1, axis2=2)
        L = np.einsum("nx,nxy,ny->n", u, T, u)
        fade, steep, by_xi = self.fading(v, r, direct)
        away = np.pi * np.clip((r - self.end) / self.of.beyond, 0, 1)     # where the sum fades out
        taper = (1 + np.cos(away)) / 2
        steep = taper[:, None] * steep - (np.pi / 2 / self.of.beyond * np.sin(away))[:, None] * u
        steep, fade, front = fade[:, None] * steep, fade * taper, self.n
        return {"v": v, "r": r, "u": u, "t": t, "msd": msd, "unit": unit, "T": T, "C": C, "a": a,
                "b": b, "turning": turning, "dot": dot, "L": L, "fade": fade, "steep": steep,
                "by_xi": by_xi, "front": front, "A": front * self.occ_i * self.occ_j * fade * (dot - L),
                "B": front * self.occ_i * self.occ_j * fade * (3 * L - dot)}

    def fading(self, v, r, direct):
        """exp(-r/xi), and its slopes by the vector and by the lengths, over itself."""
        own = self.own
        if own.xi is None:
            return np.ones(len(r)), np.zeros((len(r), 3)), {}
        if own.xi_axial is None:
            return np.exp(-r / own.xi), -v / (r * own.xi)[:, None], {"xi": r / own.xi**2}
        axis, side = _axes(own, direct)
        z = v @ axis
        across = v - np.outer(z, axis)
        y = 0 * z if side is None else v @ side
        rest = across if side is None else across - np.outer(y, side)
        along = own.xi if side is None else own.xi_side
        e = np.sqrt((rest**2).sum(1) / own.xi**2 + z**2 / own.xi_axial**2 + y**2 / along**2)
        steep = rest / own.xi**2 + np.outer(z, axis) / own.xi_axial**2
        if side is not None:
            steep += np.outer(y, side) / along**2
        return np.exp(-e), -steep / e[:, None], {
            "xi": (rest**2).sum(1) / own.xi**3 / e, "xi_axial": z**2 / own.xi_axial**3 / e,
            "xi_side": y**2 / along**3 / e}

    def slopes(self, keep, steps):
        """(pairs, parameters): of the distance, its mean square change, A and B."""
        from .pairs import _squares
        from .structure import u_matrix
        of, st = self.of, self.of.structure
        cell, D = st.cell, st.cell.direct
        n = len(self.r)
        dr, dm, dA, dB = np.zeros((4, n, len(keep) + len(steps)))
        by_x = self.u @ D.T
        U = np.where(self.iso_i, 0, 1)[:, None] * self.U_i \
            + np.where(self.iso_j, 0, 1)[:, None] * self.U_k
        g = 2 * np.einsum("nab,nb->na", u_matrix(U), self.t) * cell.reciprocal_lengths @ D
        g -= (g * self.u).sum(1)[:, None] * self.u
        turn = g @ D.T / self.r[:, None]
        squares = _squares(self.t)
        still = self.front * self.occ_i * self.occ_j
        whole = still * self.fade
        # A and B as the vector moves, with the moments as they are: turning of u, fading, waves
        both = self.T + self.T.transpose(0, 2, 1)
        gL = (np.einsum("nxy,ny->nx", both, self.u) - 2 * self.L[:, None] * self.u) / self.r[:, None]
        moving_A = (-whole[:, None] * gL + (still * (self.dot - self.L))[:, None] * self.steep) @ D.T
        moving_B = (3 * whole[:, None] * gL + (still * (3 * self.L - self.dot))[:, None] * self.steep) @ D.T
        for E, Q in self.turning:
            dT = np.einsum("nab,nax,nby->nxy", E, self.a, self.b)
            dot = np.trace(dT, axis1=1, axis2=2)
            L = np.einsum("nx,nxy,ny->n", self.u, dT, self.u)
            moving_A += np.outer(whole * (dot - L), Q)
            moving_B += np.outer(whole * (3 * L - dot), Q)
        # and by the waves of the moments, along the edges of the cell
        Cb = np.einsum("nab,nby->nay", self.C, self.b) @ self.unit.T
        Ca = np.einsum("nab,nax->nbx", self.C, self.a) @ self.unit.T
        ub = np.einsum("nab,nby,ny->na", self.C, self.b, self.u)[..., None] \
            * (self.u @ self.unit.T)[:, None]
        ua = np.einsum("nab,nax,nx->nb", self.C, self.a, self.u)[..., None] \
            * (self.u @ self.unit.T)[:, None]
        by_i = Cb - ub, 3 * ub - Cb
        by_k = Ca - ua, 3 * ua - Ca
        place = {k: c for c, k in enumerate(keep)}
        for a in of.sites:
            atom, at = st.atoms[a], of.start[a]
            own = [(place[at + m], m) for m in range(len(atom.names)) if at + m in place]
            if not own:
                continue
            centre = np.flatnonzero(self.i == a)
            others = [(np.flatnonzero(self.k == k), op, S, turned) for k, ((j, op), S, turned)
                      in enumerate(zip(of.images, of.U, self.turned)) if j == a]
            size = len(of.rows[a]) // 3
            for c, m in own:
                if m == 0:
                    for out, value in (dA, self.dot - self.L), (dB, 3 * self.L - self.dot):
                        value = value * self.front * self.fade
                        out[centre, c] += (value * self.occ_j)[centre]
                        for rows, *_ in others:
                            out[rows, c] += (value * self.occ_i)[rows]
                    continue
                if m < 4:
                    dr[centre, c] -= by_x[centre, m - 1]
                    dm[centre, c] -= turn[centre, m - 1]
                    dA[centre, c] -= moving_A[centre, m - 1]
                    dB[centre, c] -= moving_B[centre, m - 1]
                    for rows, op, *_ in others:
                        R = op.R3[:, m - 1]
                        dr[rows, c] += by_x[rows] @ R
                        dm[rows, c] += turn[rows] @ R
                        dA[rows, c] += moving_A[rows] @ R
                        dB[rows, c] += moving_B[rows] @ R
                elif m < 4 + len(atom.U):
                    if atom.isotropic:
                        dm[centre, c] += 1
                        for rows, *_ in others:
                            dm[rows, c] += 1
                    else:
                        dm[centre, c] += squares[centre, m - 4]
                        for rows, _, S, _ in others:
                            dm[rows, c] += squares[rows] @ S[:, m - 4]
                    continue
                e = np.zeros((size, 3))
                if m >= of.rows[a][0]:
                    e.flat[m - of.rows[a][0]] = 1
                    for out, by in zip((dA, dB), by_i):
                        out[centre, c] += whole[centre] * np.einsum(
                            "nax,ax->n", by[centre, :size], e)
                for rows, _, _, turned in others:
                    e = turned[:, m].reshape(-1, 3)
                    if e.any():
                        for out, by in zip((dA, dB), by_k):
                            out[rows, c] += whole[rows] * np.einsum(
                                "nax,ax->n", by[rows, :size], e)
        for c, (h, up, down) in enumerate(steps, len(keep)):
            up, down = self.measure(*up), self.measure(*down)
            for out, key in (dr, "r"), (dm, "msd"), (dA, "A"), (dB, "B"):
                out[:, c] = (up[key] - down[key]) / (2 * h)
        return dr, dm, dA, dB


class _Steps:
    """x / r^3 below each distance r, its edge as wide as a Gaussian of variance v, and slopes."""

    def __init__(self, x, r, v, slopes):
        from scipy.sparse import csc_matrix, csr_matrix
        from scipy.special import ndtr

        from .pairs import REACH
        s = np.sqrt(v)
        half = REACH * s
        lo, hi = np.searchsorted(x, r - half), np.searchsorted(x, r + half)
        count = np.maximum(hi - lo, 0)
        ends = np.r_[0, np.cumsum(count)]
        rows = np.arange(ends[-1]) + np.repeat(lo - ends[:-1], count)
        z = (np.repeat(r, count) - x[rows]) / np.repeat(s, count)
        front = x[rows] / np.repeat(r**3, count)

        def matrix(values):
            return csc_matrix((values, rows, ends), shape=(len(x), len(r)))
        cdf = ndtr(z)
        self.x, self.r = x, r
        self.below = csr_matrix((np.ones(len(r)), (lo, np.arange(len(r)))),
                                shape=(len(x) + 1, len(r)))
        self.edge = matrix(front * cdf)
        if slopes:
            pdf = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
            self.edge_r = matrix(front * (pdf / np.repeat(s, count) - 3 * cdf / np.repeat(r, count)))
            self.edge_v = matrix(-0.5 * front * pdf * z / np.repeat(v, count))

    def _far(self, w):
        sums = self.below @ w
        after = np.cumsum(sums[::-1], axis=0)[::-1][1:]
        return after * (self.x if w.ndim == 1 else self.x[:, None])

    def _over(self, w, power):
        by = self.r**-power
        return w * (by if w.ndim == 1 else by[:, None])

    def value(self, w):
        return self.edge @ w + self._far(self._over(w, 3))

    def by_r(self, w):
        return self.edge_r @ w - 3 * self._far(self._over(w, 4))

    def by_v(self, w):
        return self.edge_v @ w


def magnetic_curve(pat, own, neighbours, wanted, cells, name="phase"):
    """(curve, {name: slope}) at the points of a `PairPattern`, for a scale of 1: d(r) N / (sum b)^2, or
    f(r) if the pattern is normalised. `cells` are (name, step, two of (direct, reciprocal, q))."""
    from .pairs import CHUNK, _alike, _gaussians
    if neighbours.moments is None:
        neighbours.moments = Moments(neighbours, own, name)
    of, st = neighbours.moments, neighbours.structure
    keep = [k for k, n in enumerate(neighbours.names) if n in wanted]
    steps = [(h, up, down) for _, h, (up, down) in cells]
    columns = keep + steps
    normalised = pat.magnetic == "normalised"
    grid = pat.magnetic_grid()
    x, q, forward, back, unit_step = grid
    own_names = [k for k in own.names if k in wanted]
    widths = [k for k in ("delta1", "delta2", "sratio", "qbroad") if k in wanted]
    lengths = [k for k in ("xi", "xi_axial", "xi_side") if k in own_names]
    shells = [k for k in own_names if k.startswith("corr")]
    sloping = bool(wanted or steps)
    extra = widths + lengths + shells
    nk = len(of.kinds)
    curves = {}                              # of each pair of kinds: (points, 1 + slopes)

    def add(kinds, chosen, part, dA, dB, more, by):
        """Curves of pairs with one pair of form factors."""
        A, B, r, msd = part["A"][chosen], part["B"][chosen], part["r"][chosen], part["msd"][chosen]
        group, first = _alike(r, msd)
        R, V = r[first], msd[first]
        f, bend, by_own = pat.narrowing(own, R)
        if (V <= 0).any():
            raise ValueError("the magnetic atoms leave no width to the distance "
                             f"{R[V.argmin()]:.2f} A: their U must be positive")

        def summed(w):
            if w.ndim == 1:
                return np.bincount(group, w, len(first))
            return np.stack([np.bincount(group, c, len(first)) for c in w.T], axis=1) \
                if w.shape[1] else np.zeros((len(first), 0))
        peaks, tails = _gaussians(x, R, V * f, sloping), _Steps(x, R, V * f, sloping)
        a, b = summed(A), summed(B)
        out = curves.setdefault(kinds, np.zeros((len(x), 1 + len(columns) + len(extra))))
        out[:, 0] += peaks[0] @ a + tails.value(b)
        if not sloping:
            return
        n = 1 + len(columns)
        if columns:
            dr, dm = by[0][chosen], by[1][chosen]
            for w, which in (A, 0), (B, 1):
                wr, wm = summed(w[:, None] * dr), summed(w[:, None] * dm)
                wide = (V * bend)[:, None] * wr + f[:, None] * wm
                out[:, 1:n] += peaks[1] @ wr + peaks[2] @ wide if which == 0 else \
                    tails.by_r(wr) + tails.by_v(wide)
            out[:, 1:n] += peaks[0] @ summed(dA[chosen]) + tails.value(summed(dB[chosen]))
        for c, k in enumerate(extra, n):
            if k in widths:
                wide = V * by_own[k]
                out[:, c] += peaks[2] @ (a * wide) + tails.by_v(b * wide)
            else:
                wa, wb = more[k]
                out[:, c] += peaks[0] @ summed(wa[chosen]) + tails.value(summed(wb[chosen]))

    reach = x[-1] + of.beyond
    i, k, vector = of.find(reach)
    moments = of.vectors()
    shell_of = _shells(of, own, i, k, vector) if own.correlations else None
    for start in range(0, len(i), CHUNK // 2):
        s = slice(start, start + CHUNK // 2)
        some = _Some(of, own, i[s], k[s], vector[s], x[-1], moments)
        more = {k_: (some.A * some.by_xi[k_], some.B * some.by_xi[k_]) for k_ in lengths}
        dA = dB = by = None
        if columns:
            *by, dA, dB = some.slopes(keep, steps)
        part = {"A": some.A, "B": some.B, "r": some.r, "msd": some.msd}
        if shell_of is not None:             # 2/3 mu_i mu_j c for all the pairs of a shell
            mu = np.zeros(len(st.atoms))
            mu[of.sites] = of.effective()
            c = np.r_[[v for _, v in own.correlations], 0.0]
            front = 2 / 3 * some.front * mu[some.i] * mu[some.j]
            weight = front * some.occ_i * some.occ_j
            part["A"] = some.A + weight * c[shell_of[s]]
            for n_, k_ in enumerate(own.correlation_names):
                if k_ in shells:
                    more[k_] = weight * (shell_of[s] == n_), np.zeros(len(weight))
            for col, k_ in enumerate(keep):
                for a in of.sites:
                    if k_ == of.start[a]:
                        dA[:, col] += front * c[shell_of[s]] * (
                            (some.i == a) * some.occ_j + (some.j == a) * some.occ_i)
        for kinds in np.unique(some.kinds):
            add(int(kinds), np.flatnonzero(some.kinds == kinds), part, dA, dB, more, by)

    # a net moment: the density of moments around each, which only a peak at Q = 0 would show
    by_kind, dby = _net_by_kind(of, *moments[1:], keep)
    K, dK = _density(own, x, of.beyond)

    def together(D):
        """m_a.m_b, and that along each axis of the correlations, over the volume, of all kinds."""
        m = by_kind @ (D / np.linalg.norm(D, axis=1)[:, None])
        parts = [m] + [np.outer(m @ e, e) for e in _axes(own, D) if e is not None]
        return np.stack([v @ v.T for v in parts], -1) / abs(np.linalg.det(D))
    D, V = st.cell.direct, st.cell.volume
    unit = D / np.linalg.norm(D, axis=1)[:, None]
    metrics = [unit @ unit.T] + [np.outer(unit @ e, unit @ e) for e in _axes(own, D) if e is not None]
    now, sides = together(D), [(together(up[0]) - together(down[0])) / (2 * h) for h, up, down in steps]
    for a in range(nk):
        for b in range(a, nk):
            both = 1 if a == b else 2
            out = curves.setdefault(a * nk + b, np.zeros((len(x), 1 + len(columns) + len(extra))))
            out[:, 0] += both * K @ now[a, b]
            for c in range(len(keep)):
                out[:, 1 + c] += both / V * K @ [
                    dby[a, c] @ G @ by_kind[b] + by_kind[a] @ G @ dby[b, c] for G in metrics]
            for c, slope in enumerate(sides, 1 + len(keep)):
                out[:, c] += both * K @ slope[a, b]
            for k_ in lengths:
                out[:, 1 + len(columns) + extra.index(k_)] += both * dK[k_] @ now[a, b]

    # what the resolution and the size of the particles leave, then the form factors
    E, dE = pat.envelope(own, x)
    damps = [k for k in dE if k in wanted]
    names = [neighbours.names[k] for k in keep] + [n for n, *_ in cells] + extra + damps
    total = np.zeros((len(q) if q is not None else len(x), 1 + len(names)))
    for kinds, C in curves.items():
        full = np.concatenate([E[:, None] * C, *[(dE[k] * C[:, 0])[:, None] for k in damps]], axis=1)
        if forward is None:
            total += full
            continue
        a, b = divmod(kinds, nk)
        f = 1.0 if normalised else (of.form(a, q) * of.form(b, q))[:, None]
        total += f * (forward @ full)
    if normalised:
        _, whole, _, dwhole = of.alone(np.zeros(1), keep)
        total[:, 1:1 + len(keep)] -= np.outer(total[:, 0] / whole, dwhole)
        total /= whole
    else:
        single, _, bends, _ = of.alone(q, keep)
        front, para = q * unit_step, 1.0 if own.para is None else own.para
        total[:, 0] += para * front * single
        total[:, 1:1 + len(keep)] += para * front[:, None] * bends
        if "para" in wanted:
            names.append("para")
            total = np.concatenate([total, (front * single)[:, None]], axis=1)
        N, B, dN, dB_ = neighbours.amounts(keep)
        if not B:
            raise ValueError(f"{name}: no nucleus scatters, so the size of its G(r) is not known; put "
                             "all atoms of the magnetic cell into the phase")
        total[:, 1:1 + len(keep)] = N / B**2 * total[:, 1:1 + len(keep)] \
            + np.outer(total[:, 0], dN / B**2 - 2 * N * dB_ / B**3)
        total[:, 0] *= N / B**2
        total[:, 1 + len(keep):] *= N / B**2
        total *= MAGNETIC_LENGTH**2
    out = total if back is None else back @ total
    return out[:, 0], dict(zip(names, out[:, 1:].T))


def _axes(own, direct):
    """Unit vectors along xi_axis and, across it, towards xi_side_axis: None for lengths not given."""
    if own.xi_axis is None:
        return None, None
    axis = np.asarray(own.xi_axis, float) @ direct
    axis = axis / np.linalg.norm(axis)
    if own.xi_side_axis is None:
        return axis, None
    side = np.asarray(own.xi_side_axis, float) @ direct
    across = side - (side @ axis) * axis
    if np.linalg.norm(across) < 1e-3 * np.linalg.norm(side):
        raise ValueError("xi_side_axis must point away from xi_axis")
    return axis, across / np.linalg.norm(across)


def _density(own, x, beyond):
    """What moments spread evenly over space would give, as a peak at Q = 0 that no measurement sees,
    and which is taken away: for m_i.m_j = 1, and beside it for 1 along each axis of `_axes`. `beyond` is
    the length in which the sum over pairs fades out after x."""
    if own.xi_axial is None:
        fade = np.exp(-x / own.xi) if own.xi else np.ones(len(x))
        K = (-8 / 3 * np.pi * x * fade)[:, None]
        return K, {"xi": K * (x / own.xi**2)[:, None]} if own.xi else {}
    from scipy.special import exp1
    c, w = np.polynomial.legendre.leggauss(60)
    turn = np.array([np.pi / 4]) if own.xi_side is None else (np.arange(24) + 0.5) * np.pi / 48
    zz = np.repeat(c**2, len(turn))
    yy = np.outer(1 - c**2, np.sin(turn)**2).ravel()
    xx, w = 1 - zz - yy, np.repeat(w, len(turn))[:, None] / 2 / len(turn)
    lengths = {"xi": (own.xi, xx), "xi_axial": (own.xi_axial, zz), "xi_side": (own.xi_side, yy)}
    if own.xi_side is None:
        lengths["xi"] = own.xi, xx + yy
        del lengths["xi_side"]
    e = np.sqrt(sum(v / length**2 for length, v in lengths.values()))
    end, (c, wide) = x[-1], np.polynomial.legendre.leggauss(24)
    c, wide = (c + 1) / 2, wide / 4 * beyond                 # of the part in which the sum fades out
    last = wide * (1 + np.cos(np.pi * c)) * np.exp(-np.outer(e, end + c * beyond))
    near = np.exp(-np.outer(x, e))
    far = exp1(np.outer(x, e)) - exp1(end * e) + last @ (1 / (end + c * beyond))
    by_e = -(near - np.exp(-end * e)) / e - last.sum(1)
    # (m.u)^2 of the moment, averaged over what is alike in all eight octants
    along = np.stack([xx, zz - xx] + ([] if own.xi_side is None else [yy - xx]), 1)
    one = np.zeros(along.shape[1])
    one[0] = 1
    A, B, front = w * (one - along), w * (3 * along - one), -4 * np.pi * x[:, None]
    dK = {}
    for name, (length, v) in lengths.items():
        de = -v / length**3 / e
        dK[name] = front * (-x[:, None] * (near @ (de[:, None] * A)) + by_e @ (de[:, None] * B))
    return front * (near @ A + far @ B), dK


def _net_by_kind(of, theirs, turned, keep):
    """The moments of a cell summed over the atoms of each kind, along the edges, and the slopes."""
    st = of.structure
    M, dM = np.zeros((len(of.kinds), 3)), np.zeros((len(of.kinds), len(keep), 3))
    for (i, _), w, S in zip(of.images, theirs, turned):
        a = of.kind[i]
        M[a] += st.atoms[i].occ * w[0]
        for c, k in enumerate(keep):
            m = k - of.start[i]
            if m == 0:
                dM[a, c] += w[0]
            elif 0 < m < S.shape[1]:
                dM[a, c] += st.atoms[i].occ * S[:3, m]
    return M, dM


def _shells(of, own, i, k, vector):
    """Which of the shells of `correlations` each pair belongs to; their number for none."""
    at = np.array([d for d, _ in own.correlations], float)
    r = np.linalg.norm(vector @ of.structure.cell.direct, axis=1) \
        * (of.volume / of.structure.cell.volume) ** (1 / 3)        # as in the cell of the start
    near = abs(r[:, None] - at).argmin(1)
    out = np.where(abs(r - at[near]) < SAME_SHELL, near, len(at))
    empty = set(range(len(at))) - set(out.tolist())
    if empty:
        close = ", ".join(f"{v:.3f}" for v in np.unique(np.round(r, 3))[:8])
        raise ValueError(f"{of.name}: no two magnetic atoms are {at[min(empty)]} A apart; their "
                         f"distances are {close} ... A")
    return out
