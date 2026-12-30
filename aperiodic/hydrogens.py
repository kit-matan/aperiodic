"""Hydrogens where chemistry puts them, for data that do not show them, such as a powder's.

How many an atom carries follows from the lengths of its bonds and the angles between them, or from
the formula, which is then met at the least cost. Those that can turn (O-H, N-H3, methyl, water)
are turned one group after the other towards the nearest acceptors, away from other atoms, and to
where the difference density, if there is one, shows them.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import cKDTree

from .complete import CARRY, WORST, Site, riding_hydrogens
from .geometry import Geometry, element
from .riding import _turn
from .scattering import scattering_factor

STEP = 10                            # degrees between the orientations tried
ACCEPTORS = {"O": 1.0, "N": 1.0, "F": 0.7, "Cl": 0.5, "Br": 0.4, "S": 0.4}
BOND, WIDTH = 1.85, 0.4              # A: H...A of a good hydrogen bond, and how fast it fades
TOUCH = {"H": 2.2, "O": 2.5, "N": 2.6}                # A: closer than this atoms repel a hydrogen
SEEN = 3.0                           # density over its noise that counts as much as a hydrogen bond
APART = 0.8                          # A: beyond this from every hydrogen the density is noise
HARD = 0.25                          # A: closer by this costs as much as half a hydrogen bond


class Hydrogens:
    """The hydrogens that the atoms of a structure lack. `contents` {element: number} is the
    formula, `labels` the atoms to look at; without them all those of C, N, O and B. `density`
    is a difference map without the hydrogens."""

    def __init__(self, structure, contents=None, labels=None, hydrogen="H", density=None):
        st = self.structure = structure
        if st.magnetic or st.group.modulated or st.subsystems:
            raise ValueError("only structures without waves and moments get hydrogens this way")
        self.hydrogen = hydrogen
        self.elements = [element(a) for a in st.atoms]
        self.old = {i for i, e in enumerate(self.elements) if e.name in ("H", "D")}
        self.heavy = [i for i in range(len(st.atoms)) if i not in self.old]
        geometry = Geometry(st)
        has = {b.image.atom for i in self.old for b in geometry.neighbours(i)}
        names = {a.label: i for i, a in enumerate(st.atoms)}
        if set(labels or ()) - set(names):
            raise ValueError("no atom " + ", ".join(sorted(set(labels) - set(names))))
        some = [names[v] for v in labels] if labels else \
            [i for i in self.heavy if self.elements[i].name in CARRY and i not in has]
        self.sites = [Site(st, geometry, i, self.old) for i in some]
        self.weight = [st.multiplicity(s.i) * s.atom.occ for s in self.sites]
        self.wanted = None
        if contents:
            weight = sum(st.multiplicity(i) * st.atoms[i].occ for i in self.heavy)
            units = max(round(weight / sum(v for k, v in contents.items() if k not in "HD")), 1)
            self.wanted = units * sum(contents.get(k, 0) for k in "HD") \
                - sum(st.multiplicity(i) * st.atoms[i].occ for i in self.old)
        self.chosen = self._counted([s.choices([self.elements[s.i].name], self.elements, True,
                                               st.radiation) for s in self.sites])
        self._place(density)

    @property
    def found(self):
        """The number placed in the cell."""
        return float(sum(w * c.count for w, c in zip(self.weight, self.chosen)))

    def _counted(self, choices):
        """The cheapest choices, of those that come closest to the formula if there is one."""
        if self.wanted is None:
            return [min(some, key=lambda c: c.cost) for some in choices]
        best = {0.0: (0.0, ())}
        for w, some in zip(self.weight, choices):
            after = {}
            for (n, (cost, taken)), c in itertools.product(best.items(), some):
                key, value = round(n + w * c.count, 3), cost + c.cost
                if c.cost < WORST and (key not in after or value < after[key][0]):
                    after[key] = value, (*taken, c)
            best = after or best
            if not after:                            # no choice is sensible: leave it alone
                best = {n: (cost, (*taken, some[0])) for n, (cost, taken) in best.items()}
        return list(best[min(best, key=lambda n: (abs(n - self.wanted), best[n][0]))][1])

    # Orientations -------------------------------------------------------------------------
    def _orientations(self, site, choice):
        """Positions of the hydrogens (orientation, H, 3), Cartesian."""
        direct = self.structure.cell.direct
        x = choice.starts @ direct
        if len(site.rays) != 1 or len(x) == 1:
            return x
        home, axis = site.atom.x @ direct, site.rays[0]
        v = x[0] - home
        along = np.outer(v @ axis, axis)
        flat = self._flat(site) if choice.shape == "planar" else None
        if flat is not None:                         # both groups in one plane, as in an amide
            side = np.cross(flat, axis) * np.linalg.norm((v - along)[0])
            return home + along + np.array([[side, -side][:len(v)], [-side, side][:len(v)]])
        return np.array([home + along + [_turn(u, axis, np.radians(a)) for u in v - along]
                         for a in range(0, 360, STEP)])

    def _flat(self, site):
        """Of an atom with one bond, the normal of the plane of the bonds of its partner, if that
        has three in a plane."""
        direct = self.structure.cell.direct
        home = site.atom.x @ direct
        partner = home + site.rays[0] * site.lengths[0]
        shift = np.floor(partner @ np.linalg.inv(direct)) @ direct
        heavy = np.array([self.structure.atoms[i].x for i in self.heavy])
        rays = self._images(heavy) + shift - partner
        far = np.linalg.norm(rays, axis=1)
        rays = rays[(far > 0.5) & (far < 1.9)] / far[(far > 0.5) & (far < 1.9), None]
        if len(rays) != 3 or np.linalg.norm(rays.sum(axis=0)) > 0.2:
            return None
        return np.linalg.svd(rays)[2][2]

    def _images(self, x):
        """Cartesian positions of all images of the fractional `x` (n, 3) near the cell."""
        ops = self.structure.group.operations
        out = np.concatenate([x @ np.asarray(op.R3).T + np.asarray(op.v, float)[:3] for op in ops])
        out -= np.floor(out)
        cells = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
        return ((out[None] + cells[:, None]).reshape(-1, 3)) @ self.structure.cell.direct

    def _energy(self, site, trial):
        """Of each orientation (m, H, 3): hydrogen bonds count -1, contacts more than 0."""
        cell = self.structure.cell.direct
        home = site.atom.x @ cell
        middle = np.floor(site.atom.x) @ cell        # the images surround the cell at the origin
        places = self._images(np.array(self.x)) + middle
        rows = np.tile(np.arange(len(self.x)), len(places) // len(self.x))
        near = np.linalg.norm(places - home, axis=1) < 5.0
        places, rows = places[near], rows[near]
        together = [site.atom.meets(self.of[k]) for k in rows]
        places, rows = places[together], rows[together]
        names = np.array(self.names)[rows]
        # atoms bound to this one keep their distance by themselves
        away = np.linalg.norm(places - home, axis=1)
        bound = away < 0.01
        for r, d in zip(site.rays, site.lengths):
            bound |= np.linalg.norm(places - home - r * d, axis=1) < 0.05
        own = np.array([self.on[k] == site.i for k in rows])
        bound |= own & (away < 1.3)
        places, names = places[~bound], names[~bound]
        delta = places - trial[:, :, None]           # (m, H, images, 3)
        d = np.linalg.norm(delta, axis=-1)
        arm = home - trial
        cosine = -np.einsum("mhk,mhik->mhi", arm, delta) / np.maximum(
            d * np.linalg.norm(arm, axis=-1)[..., None], 1e-9)
        polar = self.elements[site.i].name in ("N", "O")
        accepts = np.array([ACCEPTORS.get(str(v), 0.0) if polar else 0.0 for v in names])
        bonds = accepts * np.clip(cosine, 0, 1) ** 2 * np.exp(-((d - BOND) / WIDTH) ** 2 / 2)
        touch = np.array([TOUCH.get(str(v), 2.7) for v in names])
        touch = np.where(accepts > 0, BOND - 0.15, touch)
        contacts = (np.clip(touch - d, 0, None) / HARD) ** 2 / 2
        return (contacts.sum(axis=2) - bonds.max(axis=2, initial=0.0)).sum(axis=1)

    def _noise(self, density, places):
        """The rms of the density away from the `places` (n, 3) where hydrogens may be."""
        x = np.random.default_rng(0).random((3000, 3))
        images = cKDTree(self._images(places))
        far = images.query(x @ self.structure.cell.direct)[0] > APART
        some = density.at(x[far] if far.sum() > 100 else x)
        return max(float(np.std(some)), 1e-9)

    def _shown(self, density, noise, some):
        """What the density says for each orientation of `some` (m, H, 3)."""
        f = scattering_factor(self.hydrogen, np.zeros(1), self.structure.radiation,
                              self.structure.wavelength)[0].real
        rho = density.at(some.reshape(-1, 3)).reshape(some.shape[:2]) / noise
        return np.sign(f) * rho.sum(axis=1) / SEEN

    def _place(self, density):
        st = self.structure
        inverse = np.linalg.inv(st.cell.direct)
        self.x = [a.x for a in st.atoms]
        self.names = [e.name for e in self.elements]
        self.on = [-1] * len(self.x)
        self.of = list(st.atoms)                     # the atom itself, or the one it is on
        self.placed, turning = {}, []
        for k, (site, c) in enumerate(zip(self.sites, self.chosen)):
            if not c.count:
                continue
            some = self._orientations(site, c) @ inverse
            allowed = [x for x in some if self._built(site, c, x)]
            if not allowed:
                raise ValueError(f"{site.atom.label}: no place for its hydrogens beside the "
                                 "elements of symmetry")
            self.placed[k] = [len(self.x) + j for j in range(c.count)]
            self.x += list(allowed[0])
            self.names += [self.hydrogen] * c.count
            self.on += [site.i] * c.count
            self.of += [site.atom] * c.count
            if len(allowed) > 1:
                turning.append([k, np.array(allowed), 0.0])
        if density is not None and turning:
            noise = self._noise(density, np.concatenate(
                [np.array(self.x)[sum(self.placed.values(), [])],
                 *[some.reshape(-1, 3) for _, some, _ in turning]]))
            for t in turning:
                t[2] = self._shown(density, noise, t[1])
        # each in turn with the others where they are, until none turns any more
        for _ in range(10):
            moved = False
            for k, some, shown in turning:
                rows = self.placed[k]
                energy = self._energy(self.sites[k], some @ st.cell.direct) - shown
                best = some[int(energy.argmin())]
                moved |= bool(abs(best - np.array([self.x[j] for j in rows])).max() > 1e-6)
                for j, x in zip(rows, best):
                    self.x[j] = x
            if not moved:
                break

    def _built(self, site, choice, x):
        try:
            return riding_hydrogens(self.structure, site, choice, x, self.hydrogen)
        except ValueError:
            return None

    # The project --------------------------------------------------------------------------
    def added(self, block):
        """The project or phase `block` with the hydrogens as riding atoms, and lines that tell
        which atom got how many."""
        taken = {a["label"] for a in block["atoms"]}
        atoms, riding, told = [], [], []
        for k, rows in self.placed.items():
            site, c = self.sites[k], self.chosen[k]
            new, spec = self._built(site, c, np.array([self.x[j] for j in rows]))
            letters = "ABC"[:c.count] if c.count > 1 else [""]
            own = site.atom.label
            names = [f"{self.hydrogen}{own}{v}" for v in letters]
            while taken & set(names):
                names = [n + "'" for n in names]
            taken |= set(names)
            U = float(np.mean(np.atleast_1d(site.atom.U)[:3])) * spec["U"]
            for name, a in zip(names, new):
                atoms.append({"label": name, "element": self.hydrogen,
                              "x": [round(float(v), 6) for v in a.x], "U": round(U, 5),
                              **({"occ": round(float(a.occ), 6)} if a.occ != 1 else {}),
                              **({"part": a.part} if a.part else {})})
            riding.append({**spec, "atoms": names})
            told.append(f"{own}H{c.count if c.count > 1 else ''}")
        return {**block, "atoms": [*block["atoms"], *atoms],
                "riding": [*(block.get("riding") or []), *riding]}, told
