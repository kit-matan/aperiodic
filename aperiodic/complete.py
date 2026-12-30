"""Completing a molecular structure: which light atom is which element, and its hydrogens.

Each atom that is not a metal has a list of choices: an element, the number of hydrogens it
carries, and how they sit. A choice costs what it adds to chi^2, once the parameters of the model
have followed (to first order), and what chemistry says against it: the bond orders that the bond
lengths imply, with the hydrogens, should add up to the valence. The cheapest set of choices is
sought that keeps the number of atoms of every element and comes to the hydrogens of the formula.
The model is then refined and everything judged anew, until nothing changes.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Geometry, element
from .project import Project, bonds_without, relabelled
from .riding import _unit, atom_name
from .structure import U_NAMES, Atom, Structure

SINGLE = {"CC": 1.54, "CN": 1.47, "CO": 1.43, "CS": 1.81, "CP": 1.84, "CF": 1.36, "CCl": 1.75,
          "NN": 1.45, "NO": 1.40, "OO": 1.47, "OS": 1.60, "OP": 1.60, "NS": 1.70, "NP": 1.68,
          "BC": 1.60, "BN": 1.55, "BO": 1.47, "BrC": 1.91, "CI": 2.10}
SOFT = 0.3                           # A: the bond order grows by e when a bond is this shorter
VALENCES = {"C": [(4, 0.0)], "N": [(3, 0.0), (4, 0.5)], "O": [(2, 0.0), (1, 1.0)],
            "S": [(2, 0.0), (4, 0.0), (6, 0.0)], "P": [(3, 0.0), (5, 0.0)],
            "B": [(3, 0.0), (4, 0.5)], "Si": [(4, 0.0)], "Se": [(2, 0.0), (4, 0.0), (6, 0.0)]}
SPREAD = {"C": 0.35, "N": 0.5, "O": 0.4}             # of the sum of bond orders
CARRY = {"C": 4, "N": 4, "O": 2, "B": 1}             # elements that get hydrogens, at most
ALIKE = 3                            # elements this close in atomic number may be exchanged
WORST = 12.0                         # no chemical argument counts for more
MISSING = 6.0                        # cost of each hydrogen by which the formula is missed
TRUST = 0.5                          # share of chi^2 that counts: errors are not only random
STEPS = 12                           # orientations of a group that can turn


def bond_order(a, b, distance):
    """Pauling's bond order of elements a and b; 0 with a metal, which only accepts."""
    if a.is_metal or b.is_metal:
        return 0.0
    single = SINGLE.get("".join(sorted((a.name, b.name))), a.covalent_r + b.covalent_r)
    return min(float(np.exp((single - distance) / SOFT)), 3.3)


def bond_length(name, count, neighbours, planar, radiation):
    """From an atom to its hydrogen: for X-rays to the density, which is drawn into the bond."""
    if radiation == "xray":
        if name == "C":
            return 0.93 if planar or neighbours < 2 and count == 1 else \
                {1: 0.98, 2: 0.97}.get(count, 0.96)
        return {"N": 0.87, "O": 0.83, "B": 1.10}[name]
    return {"C": 1.08 if planar else 1.09, "N": 1.02, "O": 0.97, "B": 1.19}[name]


@dataclass
class Choice:
    element: str
    count: int = 0                                  # hydrogens
    shape: str | None = None
    cost: float = 0.0                               # what chemistry says against it
    starts: np.ndarray = field(default=None, repr=False)   # positions (orientation, H, 3)
    spec: dict = field(default=None, repr=False)    # what `riding` needs beyond the labels
    present: bool = False                           # it is what the model has now

    @property
    def what(self):
        return self.element, self.count, self.shape


class Site:
    """An atom, its bonds to atoms other than hydrogen, and its choices."""

    def __init__(self, structure, geometry, i, skip):
        self.i, self.atom = i, structure.atoms[i]
        bonds = [b for b in geometry.neighbours(i) if b.image.atom not in skip]
        cell = structure.basis(self.atom)[0]
        self.names, rays = [], []
        for b in bonds:
            j = b.image
            home = b.home.x
            rays.append((j.x + b.n - home) @ cell.direct)
            self.names.append((j.atom, j.op, b.n))
        self.rays = _unit(np.array(rays).reshape(-1, 3))
        self.lengths = [b.distance[1][0] for b in bonds]
        self.partners = [b.image.atom for b in bonds]
        self.direct = cell.direct

    def shapes(self, name):
        """(hydrogens, shape, orientations of their directions, penalty) that fit the bonds."""
        rays, n = self.rays, len(self.rays)
        most = CARRY.get(name, 0)
        yield 0, None, None, self.bent(name, 0)
        if not most:
            return
        rng = np.random.default_rng(0)
        if n == 0:
            count = {"O": 2, "N": 4}.get(name)
            if count:
                half = np.radians(104.5) / 2
                body = np.array([[np.cos(half), np.sin(half), 0], [np.cos(half), -np.sin(half), 0]]) \
                    if count == 2 else _unit(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1],
                                                       [-1, -1, 1.0]]))
                turns = np.linalg.qr(rng.normal(size=(20 * STEPS, 3, 3)))[0]
                yield count, "given", body @ turns, 0.0
        elif n == 1:
            axis = rays[0]
            side = _unit(np.cross(axis, np.eye(3)[abs(axis).argmin()]))
            up = np.cross(axis, side)

            def around(opening, count, step, period):
                phi = np.arange(0, 2 * np.pi / period, 2 * np.pi / STEPS)[:, None] \
                    + step * np.arange(count)
                return (np.cos(opening) * axis + np.sin(opening)
                        * (np.cos(phi)[..., None] * side + np.sin(phi)[..., None] * up))
            for count in range(1, min(most, 3) + 1):
                if name == "C" and count == 1:
                    yield 1, "apical", -axis[None, None], 0.0
                elif name == "C" and count == 2 or name == "N" and count < 3:
                    yield count, "planar", around(np.radians(120), count, np.pi, count), 0.0
                if name != "C" or count == 3:
                    yield (count, "tetrahedral", around(np.radians(109.47), count, 2 * np.pi / 3,
                                                        3 if count == 3 else 1), 0.0)
        elif n == 2 and name != "B":
            back, normal = -rays.sum(0), np.cross(*rays)
            if np.linalg.norm(back) < 0.3:                       # a straight line
                return
            back, normal = _unit(back), _unit(normal)
            yield 1, "planar", back[None, None], self.bent(name, 1)
            if name == "N":
                yield 1, "tetrahedral", np.array([[back + s * normal] for s in (1, -1)]), \
                    self.bent(name, 2)
            if name != "O":
                yield 2, "tetrahedral", np.array([[back + normal, back - normal]]), \
                    self.bent(name, 2)
        elif name != "O" and np.linalg.norm(rays.sum(0)) > 0.35:
            if n == 3 or name in "BC" and n > 4 and (rays @ rays.sum(0) > 0).all():
                yield 1, "tetrahedral" if n == 3 else "apical", \
                    -_unit(rays.sum(0))[None, None], self.bent(name, 1)

    def bent(self, name, count):
        """What the angles between the bonds say against `count` hydrogens."""
        n = len(self.rays)
        if n == 2 and count:
            angle = np.degrees(np.arccos(np.clip(self.rays[0] @ self.rays[1], -1, 1)))
            return min(((angle - (120 if count == 1 else 112)) / 5) ** 2 / 2, 4)
        if n == 3 and name == "C":
            return min(((np.linalg.norm(self.rays.sum(0)) - count) / 0.3) ** 2 / 2, 4)
        return 0.0

    def valence(self, name, count, elements):
        import gemmi
        if name not in VALENCES:
            return 0.0 if not count else WORST
        if name in "BC" and len(self.rays) > 4:                  # a cage
            return 0.0
        own = gemmi.Element(name)
        total = count + sum(bond_order(own, elements[j], d)
                            for j, d in zip(self.partners, self.lengths))
        return min(min((total - v) ** 2 / 2 / SPREAD.get(name, 0.6) ** 2 + extra
                       for v, extra in VALENCES[name]), WORST)

    def choices(self, names, elements, hydrogen, radiation):
        out = []
        for name in names:
            for count, shape, rays, cost in self.shapes(name):
                if count and not hydrogen:
                    continue
                cost += self.valence(name, count, elements)
                if len(self.rays) > {"O": 2, "F": 1, "N": 4, "C": 4}.get(name, 12) \
                        and not any(elements[j].is_metal for j in self.partners) \
                        and not (name == "C" and len(self.rays) > 4):
                    cost += WORST
                choice = Choice(name, count, shape, cost)
                if count:
                    length = bond_length(name, count, len(self.rays), shape == "planar", radiation)
                    choice.starts = self.atom.x + length * _unit(rays) @ np.linalg.inv(self.direct)
                    turning = count > 2 or name == "O" or not len(self.rays)
                    choice.spec = {"shape": shape, "distance": length, "U": 1.5 if turning else 1.2}
                out.append(choice)
        return out


def without_hydrogens(block):
    """The project or phase `block` without its hydrogens and what names them; those of rigid
    bodies stay."""
    held = {n for b in block.get("rigid") or [] for n in sum(b.get("copies") or [],
                                                             list(b["atoms"]))}
    gone = {a["label"] for a in block["atoms"] if a["label"] not in held
            and element(Atom(a["label"], a["element"], [0, 0, 0], 0.0)).name in ("H", "D")}

    def names(part):
        if isinstance(part, dict):
            return any(names(v) for v in part.values())
        if isinstance(part, (list, tuple)):
            return any(names(v) for v in part)
        return isinstance(part, str) and part.split(" ")[0].split(".")[0] in gone
    out = {**block, "atoms": [a for a in block["atoms"] if a["label"] not in gone]}
    for key in ("riding", "restraints"):
        out[key] = [b for b in block.get(key) or [] if not names(b)]
        if not out[key]:
            del out[key]
    if out.get("bonds"):
        out["bonds"] = bonds_without(out["bonds"], gone)
    settings = dict(block.get("refine") or {})
    for key in ("fix", "free", "links"):
        if isinstance(settings.get(key), list):
            settings[key] = [b for b in settings[key] if not names(b)]
    if settings:
        out["refine"] = settings
    return out


def riding_hydrogens(st, site, choice, x, hydrogen="H"):
    """The hydrogens of a choice at the positions x as atoms, and their block of `riding`."""
    labels = [f"H{k + 1}@{site.i}" for k in range(choice.count)]
    pivot = st.atoms[site.i]
    atoms = []
    for label, at in zip(labels, x):
        probe = Structure(st.cell, st.group, [Atom(label, hydrogen, at, 0.05)],
                          st.radiation, st.wavelength, subsystems=st.subsystems)
        share = min(st.multiplicity(site.i) / probe.multiplicity(0), 1.0)
        atoms.append(Atom(label, hydrogen, at, 0.05, occ=pivot.occ * share,
                          subsystem=pivot.subsystem, part=pivot.part))
    spec = {"atoms": labels, "on": pivot.label, **choice.spec}
    if len(site.names) and choice.shape != "given":
        spec["neighbours"] = [atom_name(st, j, op, n) for j, op, n in site.names]
    return atoms, spec


class Data:
    """The misfit of a refinement, and how changes of the model alter it once the parameters
    have followed.

    What the model lacks as yet scatters by some unknown D, which adds 2 Re(F* D) + |D|^2 to an
    intensity. Its mean square, the same for all reflections, is taken such that the misfit is as
    large as expected, and joins the errors: otherwise the weak reflections, where |D|^2 counts,
    would rule out every change that is not yet the whole answer. For that reason a change is
    judged to first order in D."""

    def __init__(self, r):
        C, _ = r.constraints()
        Ic, J = r.calculate(True)
        self.parts, plain, start, H = [], np.zeros(len(Ic)), 0, []
        for _, share, rows, whole in r.domains():
            unique, back = np.unique(whole, axis=0, return_inverse=True)
            self.parts.append([share, rows, start + back.ravel()])
            start += len(unique)
            H.append(unique)
        self.H = np.concatenate(H)
        self.F = r.structure.structure_factors(self.H)[0]
        for share, rows, back in self.parts:
            np.add.at(plain, rows, share * abs(self.F[back]) ** 2)
        # scale, extinction and batches as they are now
        scale = np.divide(Ic, plain, out=np.zeros(len(Ic)), where=plain > 0)
        design, variance = J @ C, 1 / r._weights(Ic)
        left = max(len(Ic) - design.shape[1], 1)

        def misfit(lacking):
            w = (variance + 2 * scale * Ic * lacking + (scale * lacking) ** 2) ** -0.5
            return ((w * (r.y - Ic)) ** 2).sum() / left, w
        low, high = 0.0, float((abs(self.F) ** 2).mean())
        for _ in range(40 if misfit(0)[0] > 1 else 0):
            middle = (low + high) / 2
            low, high = (middle, high) if misfit(middle)[0] > 1 else (low, middle)
        self.lacking = high if low else 0.0
        self.unit, w = misfit(self.lacking)
        self.Q = np.linalg.qr(w[:, None] * design)[0]
        self.factor = w * scale
        self.rest = self.follow(w * (r.y - Ic))

    def follow(self, v):
        return v - self.Q @ (self.Q.T @ v)

    def change(self, dF):
        """The weighted change of the intensities that the parameters cannot take up."""
        out = np.zeros(len(self.rest))
        for share, rows, back in self.parts:
            d = dF[back]
            np.add.at(out, rows, 2 * share * (self.F[back].conj() * d).real)
        return self.follow(self.factor * out)

    def gain(self, change):
        return float(2 * self.rest @ change - change @ change)


class Completion:
    """`contents`: {element: number} of the formula unit, `units` of which are in the cell; the
    hydrogens it names are looked for."""

    def __init__(self, project, contents=None, log=None):
        self.project, self.log = project, log or (lambda line: None)
        st = project.structure
        if project.experiment:
            raise ValueError("dynamical diffraction: complete the structure with a kinematical "
                             "project of the same data, then go on")
        if st.magnetic or st.bodies:
            raise ValueError("only structures without moments and rigid bodies can be completed")
        self.hydrogen = "D" if contents and "D" in contents and "H" not in contents else "H"
        self.atoms = [i for i, a in enumerate(st.atoms) if not self._light(a)]
        weight = [st.multiplicity(i) * st.atoms[i].occ for i in self.atoms]
        self.wanted = None
        if contents:
            heavy = sum(v for k, v in contents.items() if k not in "HD")
            self.units = max(round(sum(weight) / heavy), 1)
            self.wanted = self.units * contents.get(self.hydrogen, 0)
        self.weight = np.array(weight)
        self.doubt = []

    @staticmethod
    def _light(atom):
        return element(atom).name in ("H", "D")

    def start(self):
        """The project without its hydrogens."""
        doc = without_hydrogens(copy.deepcopy(self.project.doc))
        settings = doc.setdefault("refine", {})
        fix = settings.get("fix") or []
        fix = [fix] if isinstance(fix, str) else fix
        settings["fix"] = [f for f in fix if not f.startswith("H")]
        return doc

    def refined(self, doc, cycles=10, settle=False):
        """With `settle` the extinction is held at first: a rough model would drive it to zero,
        from where it does not return."""
        settle = settle and doc["refine"].get("extinction") is not None
        for hold in [True, False][not settle:]:
            fix = doc["refine"]["fix"]
            doc = {**doc, "refine": {**doc["refine"], "fix": [
                *fix, *self.waves, *["extinction"] * hold]}}
            p = Project(doc, self.project.folder)
            r = p.refinement(self.data)
            r.refine(cycles=cycles, tolerance=0.2)
            doc = p.updated(r)
            doc["refine"]["fix"] = fix
        return doc, r

    def average(self, data):
        """The main reflections of a modulated crystal if they are enough: they tell elements
        and hydrogens as well, and are far quicker to calculate. The waves are held then."""
        st = self.project.structure
        self.waves = []
        if not st.group.modulated or st.subsystems:
            return data
        main = np.zeros(len(data), bool)
        for _, _, rows, whole in self.project.refinement(data).domains():
            main[rows[~whole[:, 3:].any(axis=1)]] = True
        if main.sum() < 90 * len(self.atoms):
            return data
        plain = {"occ", "x", "y", "z", "Uiso", *U_NAMES}
        self.waves = [f"{st.atoms[i].label}.{n}" for i in self.atoms
                      for n in st.atoms[i].names if n not in plain]
        self.log("the main reflections decide; the waves are held")
        return data[main]

    def run(self, rounds=6, anisotropic=True):
        self.data = self.average(self.project.reflections()[0])
        doc = self.start()
        carried = [Choice(element(self.project.structure.atoms[i]).name) for i in self.atoms]
        doc, r = self.refined(doc, settle=True)
        first = r.statistics(r.calculate()[0])["R1"]
        self.log(f"R1 {first:.4f} without hydrogen")
        stages = [False] + [True] * bool(anisotropic)
        for tensor in stages:
            if tensor:
                parameters = 9 * len(self.atoms)
                if len(self.data) < 6 * parameters:
                    self.log("too few reflections for anisotropic atoms")
                    break
                for a in doc["atoms"][:len(self.atoms)]:
                    if np.ndim(a["U"]) == 0:
                        a["U"] = _tensor(a["U"], r.structure.cell)
                doc, r = self.refined(doc)
            seen = set()
            for _ in range(rounds):
                chosen = self.judged(r, carried)
                new = [c.what for c in chosen]
                changed = sum(a != b.what for a, b in zip(new, carried))
                if not changed:
                    break
                doc = self.rebuilt(doc, chosen, r.structure)
                doc, r = self.refined(doc, settle=any(a[0] != b.element for a, b in
                                                      zip(new, carried)))
                carried = chosen
                R = r.statistics(r.calculate()[0])["R1"]
                self.log(f"{changed} atoms changed, "
                         f"{sum(c.count for c in chosen)} hydrogens: R1 {R:.4f}")
                if tuple(new) in seen:
                    break
                seen.add(tuple(new))
        self.chosen, self.R = carried, r.statistics(r.calculate()[0])["R1"]
        self.found = float(sum(w * c.count for w, c in zip(self.weight, carried)))
        return self.named(doc, r.structure)

    # One judgement --------------------------------------------------------------------
    def judged(self, r, carried):
        """The best choice for every atom."""
        st, n = r.structure, len(self.atoms)
        skip = set(range(n, len(st.atoms)))
        geometry, data = Geometry(st), Data(r)
        elements = [element(a) for a in st.atoms]
        kinds = {elements[i].name: elements[i].atomic_number for i in range(n)
                 if not elements[i].is_metal}
        hydrogens = [[k for k in range(n, len(st.atoms)) if st.atoms[k].label.endswith(f"@{i}")]
                     for i in range(n)]
        sites, choices, changes = [], [], []
        for i in range(n):
            site = Site(st, geometry, i, skip)
            own = elements[i]
            names = [own.name] + [k for k, z in kinds.items() if k != own.name
                                  and not own.is_metal and abs(z - own.atomic_number) <= ALIKE]
            some = site.choices(names, elements, self.wanted != 0, st.radiation)
            least = min(c.cost for c in some)
            now = carried[i]
            some = [c for c in some if c.cost < least + WORST or c.what == now.what]
            if all(c.what != now.what for c in some):    # the bonds have changed since
                some.append(replace(now, cost=least + WORST))
            before = st.structure_factors(self.whole(data), only=[i, *hydrogens[i]])[0]
            scattering = {}
            for c in some:
                if c.what == now.what:
                    c.present, c.starts = True, None
                    change = np.zeros(len(data.rest))
                else:
                    if c.element not in scattering:
                        scattering[c.element] = self.replaced(st, i, c.element, data)
                    dF = scattering[c.element] - before
                    change = self.placed(st, site, c, data, dF)
                sites.append(i)
                choices.append(c)
                changes.append(change)
        sites = np.array(sites)
        D = np.array(changes)
        G = D @ D.T
        g = D @ data.rest
        cost = np.array([c.cost for c in choices])
        count = np.array([c.count for c in choices]) * self.weight[sites]
        kind = np.array([c.element for c in choices])
        rows = [np.flatnonzero(sites == i) for i in range(n)]
        now = np.array([next(k for k in rows[i] if choices[k].present) for i in range(n)])
        share = TRUST / (2 * data.unit)
        least = max(self.weight.min(), 1)

        def missed(total):
            return 0 if self.wanted is None else MISSING * abs(total - self.wanted) / least

        def best_pair(i, j):
            """(gain, choices) of the best change of atoms i and j together."""
            a, b = rows[i], rows[j]
            others = np.delete(now, [i, j]) if i != j else np.delete(now, i)
            left = data_term(others)
            if i == j:
                value = share * (G[a, a] - 2 * g[a] + 2 * left[a]) + cost[a]
                value = value + missed(count[others].sum() + count[a])
                value[kind[a] != kind[now[i]]] = np.inf
                k = int(value.argmin())
                return value[list(a).index(now[i])] - value[k], (a[k], a[k])
            va = share * (G[a, a] - 2 * g[a] + 2 * left[a]) + cost[a]
            vb = share * (G[b, b] - 2 * g[b] + 2 * left[b]) + cost[b]
            value = va[:, None] + vb + 2 * share * G[np.ix_(a, b)] \
                + missed(count[others].sum() + count[a][:, None] + count[b])
            ka, kb = kind[a][:, None], kind[b]
            old = kind[now[i]], kind[now[j]]
            fits = (ka == old[0]) & (kb == old[1])
            if self.weight[i] == self.weight[j]:
                fits |= (ka == old[1]) & (kb == old[0])
            value = np.where(fits, value, np.inf)
            k = np.unravel_index(value.argmin(), value.shape)
            here = value[list(a).index(now[i]), list(b).index(now[j])]
            return here - value[k], (a[k[0]], b[k[1]])

        def data_term(others):
            return G[:, others].sum(1)

        def rotated(some, wanted):
            """Whether three atoms fit better with the elements `wanted`; they get them then."""
            if len(set(self.weight[list(some)])) > 1:
                return False
            left = data_term(np.delete(now, some))
            each = share * (G.diagonal() - 2 * g + 2 * left) + cost
            rest = count[np.delete(now, some)].sum()

            def total(rows):
                value = missed(rest + sum(count[np.ix_(r)].reshape(np.roll([-1, 1, 1], k))
                                          for k, r in enumerate(rows)))
                for k, r in enumerate(rows):
                    value = value + each[r].reshape(np.roll([-1, 1, 1], k))
                for (k, a), (m, b) in itertools.combinations(enumerate(rows), 2):
                    value = value + 2 * share * np.expand_dims(G[np.ix_(a, b)], 3 - k - m)
                return value
            tried = [rows[i][kind[rows[i]] == name] for i, name in zip(some, wanted)]
            if not all(map(len, tried)):
                return False
            value = total(tried)
            if value.min() > total([now[[i]] for i in some]).item() - 1e-6:
                return False
            for i, r, k in zip(some, tried, np.unravel_index(value.argmin(), value.shape)):
                now[i] = r[k]
            return True
        pairs = [(i, i) for i in range(n)] + list(itertools.combinations(range(n), 2))
        for _ in range(20):
            moved = False
            for i, j in pairs:
                if len(rows[i]) == 1 and len(rows[j]) == 1:
                    continue
                gain, (a, b) = best_pair(i, j)
                if gain > 1e-6:
                    now[i], now[j], moved = a, b, True
            for some in itertools.combinations(range(n), 3):
                if len({kind[now[i]] for i in some}) == 3:
                    for turn in (1, 2):
                        moved |= rotated(some, [kind[now[some[(k + turn) % 3]]]
                                                for k in range(3)])
            if not moved:
                break
        self.doubt = self.doubtful(rows, now, kind, count, cost, G, g, share, missed)
        return [choices[k] for k in now]

    def doubtful(self, rows, now, kind, count, cost, G, g, share, missed):
        """Pairs of atoms whose elements could as well be exchanged."""
        out = []
        for i, j in itertools.combinations(range(len(rows)), 2):
            old = kind[now[i]], kind[now[j]]
            if old[0] == old[1] or self.weight[i] != self.weight[j]:
                continue
            others = np.delete(now, [i, j])
            left = G[:, others].sum(1)
            a = rows[i][kind[rows[i]] == old[1]]
            b = rows[j][kind[rows[j]] == old[0]]
            if not len(a) or not len(b):
                continue

            def total(a, b):
                va = share * (G[a, a] - 2 * g[a] + 2 * left[a]) + cost[a]
                vb = share * (G[b, b] - 2 * g[b] + 2 * left[b]) + cost[b]
                return va[:, None] + vb + 2 * share * G[np.ix_(a, b)] \
                    + missed(count[others].sum() + count[a][:, None] + count[b])
            margin = total(a, b).min() - total(now[[i]], now[[j]])[0, 0]
            if margin < 3:
                out.append((i, j, float(margin)))
        return sorted(out, key=lambda v: v[2])

    @staticmethod
    def whole(data):
        return data.H

    def replaced(self, st, i, name, data):
        atom = st.atoms[i]
        before, atom.element = atom.element, name if name != element(atom).name else atom.element
        try:
            return st.structure_factors(data.H, only=[i])[0]
        finally:
            atom.element = before

    def placed(self, st, site, choice, data, dF):
        """The change with the hydrogens in their best orientation, which is kept."""
        if not choice.count:
            return data.change(dF)
        best = None
        for x in choice.starts:
            hydrogens, spec = riding_hydrogens(st, site, choice, x, self.hydrogen)
            own = [site.i, *dict.fromkeys(site.partners)]
            some = [copy.deepcopy(st.atoms[k]) for k in dict.fromkeys(own)]
            try:
                small = Structure(st.cell, st.group, some + hydrogens, st.radiation, st.wavelength,
                                  st.grid, [spec], subsystems=st.subsystems)
            except ValueError:                       # too close to an element of symmetry
                continue
            only = range(len(some), len(small.atoms))
            change = data.change(dF + small.structure_factors(data.H, only=only)[0])
            gain = data.gain(change)
            if best is None or gain > best[0]:
                best = gain, change, np.array([small.atoms[k].x for k in only]), \
                    [small.atoms[k].occ for k in only], spec
        if best is None:
            choice.cost += 10 * WORST
            return data.change(dF)
        _, change, choice.starts, choice.occ, choice.spec = best
        return change

    def rebuilt(self, doc, chosen, st):
        """The project with these choices."""
        n = len(self.atoms)
        old = {a["label"]: a for a in doc["atoms"][n:]}
        blocks = {b["on"]: b for b in doc.get("riding") or [] if "@" in str(b["atoms"])}
        atoms, new = [], []
        light = []
        for a, c in zip(doc["atoms"], chosen):
            a = dict(a)
            if c.element != a["element"] and not a["element"].startswith(c.element):
                a["element"] = c.element
                a.pop("dispersion", None)
            atoms.append(a)
            if not c.count:
                continue
            if c.present:
                spec = blocks[a["label"]]
                light += [old[label] for label in spec["atoms"]]
            else:
                spec = c.spec
                light += [{"label": label, "element": self.hydrogen, "x": x.tolist(),
                           "U": 0.05, "occ": float(o), **({"subsystem": a["subsystem"]}
                                                         if "subsystem" in a else {})}
                          for label, x, o in zip(spec["atoms"], c.starts, c.occ)]
            new.append(spec)
        others = [b for b in doc.get("riding") or [] if "@" not in str(b["atoms"])]
        doc = {**doc, "atoms": atoms + light, "riding": others + new}
        if not doc["riding"]:
            del doc["riding"]
        settings = dict(doc["refine"])
        if any(a["element"] != b["element"] for a, b in zip(atoms, doc["atoms"])):
            # what the wrong elements have done to U and to these is no good start
            U = float(np.median([np.mean(np.atleast_1d(a["U"])[:3]) for a in doc["atoms"][:n]]))
            for a, b in zip(atoms, doc["atoms"]):
                if a["element"] != b["element"]:
                    a["U"] = U if np.ndim(a["U"]) == 0 else _tensor(U, st.cell)
            for key in ("scale", "extinction", "twin", "batches"):
                settings.pop(key, None)
                if key in self.project.settings and key != "scale":
                    settings[key] = self.project.settings[key]
        fix = [f for f in settings["fix"] if "@" not in f]
        doc["refine"] = {**settings, "fix": fix + ["H?@*.occ"] * bool(light)}
        return doc

    def named(self, doc, st):
        """Labels by element: an atom keeps its own if that names its element."""
        import re
        n = len(self.atoms)
        taken, names = set(), {}
        wrong = []
        for a in doc["atoms"][:n]:
            head = element(Atom(a["label"], a["element"], [0, 0, 0], 0.0)).name
            own = re.match(r"[A-Za-z]*", a["label"]).group(0)
            if own.lower() == head.lower() or own[:len(head)] == head:
                taken.add(a["label"])
            else:
                wrong.append((a["label"], head))
        for label, head in wrong:
            k = next(k for k in itertools.count(1) if f"{head}{k}" not in taken)
            names[label] = f"{head}{k}"
            taken.add(names[label])
        self.renamed = dict(names)
        heavy = [names.get(a["label"], a["label"]) for a in doc["atoms"][:n]]
        for a in doc["atoms"][n:]:
            head, i = a["label"].split("@")
            names[a["label"]] = f"{head}{heavy[int(i)]}"
        out = dict(doc)
        out["atoms"] = [{**a, "label": names.get(a["label"], a["label"])} for a in doc["atoms"]]
        for key in ("riding", "restraints", "bonds"):
            if key in out:
                out[key] = relabelled(out[key], names)
        settings = {k: relabelled(v, names) if k in ("fix", "free", "links", "equations", "bounds") else v
                    for k, v in out["refine"].items()}
        settings["fix"] = [f for f in settings["fix"] if "@" not in f]
        every = any(f == "*.occ" for f in settings["fix"])
        if not every:
            settings["fix"] += [f"{a['label']}.occ" for a in out["atoms"][n:]]
        out["refine"] = settings
        self.labels = heavy
        return out


def _tensor(U, cell):
    """The U_ij of an isotropic U."""
    star = cell.reciprocal
    cosine = star @ star.T / np.outer(*[np.linalg.norm(star, axis=1)] * 2)
    i, j = [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]
    return [round(float(U * cosine[a, b]), 6) for a, b in zip(i, j)]
