"""Crystals built of layers that do not stack regularly: stacking faults, twins, polytypes.

A layer of kind i is followed by one of kind j with the probability p_ij, shifted by R_ij: a chain
with no longer memory (a longer one is made with more kinds of the same layer). Along a rod (h, k)
of reciprocal space the intensity for each layer of a column of N layers is

    I = sum_i g_i [2 Re F_i* (S F)_i - |F_i|^2],   S = sum_{n=0}^{N-1} (1 - n/N) T^n,

with T_ij = p_ij exp(2 pi i Q.R_ij) and g_i the share of the kind i. The sum is built up by
doubling, so it needs no inverse and holds for perfect order as well, where it gives the Bragg peaks of a
crystal N layers thick. Such an intensity, sampled in steps of 1/N along the rod, is integrated
exactly by its sum; those points are what a powder pattern is made of.
(For N without end: M. M. J. Treacy, J. M. Newsam, M. W. Deem, Proc. R. Soc. A 433, 499 (1991).)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import kernels
from .cell import Cell
from .neutrons import atomic_weight
from .powder import Phase
from .scattering import scattering_factor
from .symmetry import SuperspaceGroup

# The Laue class of a crystal of such layers, and a space group with that cell: c is normal to them.
LAUE = {"-1": "P 1 1 2/m", "2/m": "P 1 1 2/m", "mmm": "P m m m", "4/m": "P 4/m",
        "4/mmm": "P 4/m m m", "-3": "P -3", "-3m": "P -3 m 1", "6/m": "P 6/m",
        "6/mmm": "P 6/m m m"}
THICKNESS = 200                      # layers in a column
ATOM = {"label", "element", "x", "U", "occ", "dispersion"}
LAYER = {"name", "atoms", "centre", "like"}
STEP = {"from", "to", "p", "shift"}
AXES = "xyz"


@dataclass
class LayerAtom:
    label: str
    element: str
    x: np.ndarray
    U: float = 0.0
    occ: float = 1.0
    dispersion: tuple | None = None

    names = ("x", "y", "z", "Uiso", "occ")

    def get(self):
        return [*self.x, self.U, self.occ]

    def set(self, p):
        self.x, self.U, self.occ = np.array(p[:3], float), float(p[3]), float(p[4])


@dataclass
class Layer:
    """One kind of layer. `like` is the kind whose atoms it shares, if it has none of its own."""
    name: str
    atoms: list = field(default_factory=list)
    centre: bool = False
    like: str | None = None

    def images(self, atom):
        """The places of an atom and the share of each: half on a centre of symmetry."""
        if not self.centre:
            return [(1, 1.0)]
        away = 2 * atom.x
        on = abs(away[2]) < 1e-6 and abs(away[:2] - np.round(away[:2])).max() < 1e-6
        return [(1, 1.0)] if on else [(1, 1.0), (-1, 1.0)]


@dataclass
class Step:
    """From a layer of the kind `start` to one of the kind `end` above it."""
    start: int
    end: int
    p: float
    shift: np.ndarray


def shares(P):
    """How much there is of each kind of layer. Kinds that never meet get equal parts."""
    mean, power = np.eye(len(P)), np.asarray(P, float)
    for _ in range(50):              # the mean over 2^50 steps from each kind
        mean = (mean + power @ mean) / 2
        power = power @ power
        power /= power.sum(1, keepdims=True)
    g = mean.mean(0)
    return g / g.sum()


def layer_of(structure):
    """A cell of an ordinary structure as one layer parallel to a and b: the cell with c normal to
    them, the atoms, and the shift that puts the next layer where the next cell is."""
    from .riding import equivalent_u
    from .rmc import cell_atoms
    c = structure.cell
    direct = c.direct
    normal = np.cross(direct[0], direct[1])
    normal /= np.linalg.norm(normal)
    height = direct[2] @ normal
    shift = np.append(np.linalg.lstsq(direct[:2].T, direct[2] - height * normal, rcond=None)[0], 1)
    cell = Cell(*c.parameters[:2], abs(height), 90, 90, c.parameters[5])
    places = [(i, np.mod(np.round(x, 7), 1)) for i, _, x in cell_atoms(structure)]
    # the layer begins above the widest gap between atoms
    z = np.sort([x[2] for _, x in places])
    gaps = np.diff(np.append(z, z[0] + 1))
    begin = np.append(z, z[0] + 1)[np.argmax(gaps) + 1] - 1e-5
    atoms, count = [], {}
    many = {i: sum(j == i for j, _ in places) for i, _ in places}
    for i, x in places:
        a = structure.atoms[i]
        x = x + [0, 0, np.ceil(begin - x[2])]
        x[:2] += x[2] * shift[:2]
        count[i] = count.get(i, 0) + 1
        label = f"{a.label}_{count[i]}" if many[i] > 1 else a.label
        atoms.append(LayerAtom(label, a.element, x, equivalent_u(a.U, c), a.occ, a.dispersion))
    return cell, atoms, shift


class Stacked:
    """What the layers scatter; it takes the place of a Structure in a powder refinement.

    `steps` are the transitions that are possible, `laue` the symmetry of the cell, and
    `thickness` the number of layers in a column."""

    lead = 6
    subsystems, restraints, riders, ridden, bodies = (), (), (), frozenset(), ()

    def __init__(self, cell, layers, steps, laue="2/m", thickness=THICKNESS):
        if laue not in LAUE:
            raise ValueError(f"laue: '{laue}' is none of {', '.join(LAUE)}")
        if abs(np.array(cell.parameters[3:5]) - 90).max() > 1e-6:
            raise ValueError("the cell of stacked layers has c normal to them: alpha and beta are "
                             "90, and a shift says how the next layer lies")
        self.cell, self.layers, self.steps, self.laue = cell, list(layers), list(steps), laue
        self.group = SuperspaceGroup.from_symbol(LAUE[laue])
        self.thickness = int(thickness)
        if self.thickness != thickness or self.thickness < 1:
            raise ValueError("thickness: how many layers there are in a column")
        self.radiation, self.wavelength, self.sine = "xray", None, None
        self._kept = None, {}
        self.wanted = None                  # names whose derivatives are needed, or None for all
        names = [la.name for la in self.layers]
        if len(set(names)) < len(names):
            raise ValueError("two kinds of layers have the same name")
        for name in names:
            if not re.fullmatch(r"\w+", name):
                raise ValueError(f"layer '{name}': letters, digits and _ only")
        self.source = []                    # which layer holds the atoms of each
        for k, la in enumerate(self.layers):
            if la.like is None:
                if not la.atoms:
                    raise ValueError(f"layer {la.name} has no atoms")
                labels = [a.label for a in la.atoms]
                if len(set(labels)) < len(labels):
                    raise ValueError(f"layer {la.name}: two atoms have the same label")
                self.source.append(k)
                continue
            if la.atoms or la.centre:
                raise ValueError(f"layer {la.name} is like {la.like} and has nothing of its own")
            if la.like not in names or self.layers[names.index(la.like)].like is not None:
                raise ValueError(f"layer {la.name} is like '{la.like}', which has no atoms")
            self.source.append(names.index(la.like))
        pairs = [(s.start, s.end) for s in self.steps]
        if len(set(pairs)) < len(pairs):
            raise ValueError("a step from one layer to another is given twice")
        P = self.probabilities(False)
        for name, row in zip(names, P):
            if min(row) < 0 or abs(row.sum() - 1) > 1e-3:
                raise ValueError(f"the probabilities of what follows layer {name} add up to "
                                 f"{row.sum():.4g}, not 1")

    @classmethod
    def read(cls, block):
        """From the keys `cell`, `layers`, `stacking`, `laue` and `thickness` of a phase."""
        from .project import _known
        layers = []
        for la in block["layers"]:
            _known(la, LAYER, f"layer {la.get('name', '?')}")
            atoms = []
            for a in la.get("atoms") or []:
                _known(a, ATOM, f"layer {la.get('name', '?')}, atom {a.get('label', '?')}")
                if np.size(a.get("U", 0)) != 1:
                    raise ValueError(f"atom {a['label']}: a layer has isotropic U only")
                if np.size(a["x"]) != 3:
                    raise ValueError(f"atom {a['label']}: x needs three numbers")
                atoms.append(LayerAtom(a["label"], a["element"], np.array(a["x"], float),
                                       float(a.get("U", 0)), float(a.get("occ", 1)),
                                       a.get("dispersion")))
            layers.append(Layer(str(la["name"]), atoms, bool(la.get("centre")), la.get("like")))
        names = [la.name for la in layers]
        steps, given = [], block.get("stacking") or []
        for s in given:
            _known(s, STEP, "stacking")
            for end in "from", "to":
                if str(s.get(end)) not in names:
                    raise ValueError(f"stacking: '{end}: {s.get(end)}' is not a layer")
            if np.size(s.get("shift", ())) != 3:
                raise ValueError("stacking: 'shift' needs three numbers, the last one 1 for the "
                                 "next layer")
            alone = sum(str(t.get("from")) == str(s["from"]) for t in given) == 1
            if "p" not in s and not alone:
                raise ValueError("stacking: give the probability p of each step")
            steps.append(Step(names.index(str(s["from"])), names.index(str(s["to"])),
                              float(s.get("p", 1.0)), np.array(s["shift"], float)))
        return cls(Cell(*block["cell"]), layers, steps, str(block.get("laue", "2/m")),
                   block.get("thickness", THICKNESS))

    def block(self, name):
        """The phase of a project that read() makes this from."""
        def r(v):
            return float(f"{float(v):.7g}")
        return {"name": name, "cell": [r(v) for v in self.cell.parameters], "laue": self.laue,
                "layers": [{"name": la.name, **({"centre": True} if la.centre else {}),
                            **({"like": la.like} if la.like else {"atoms": [
                                {"label": a.label, "element": a.element,
                                 "x": [r(v) for v in a.x], "U": r(a.U),
                                 **({"occ": r(a.occ)} if a.occ != 1 else {}),
                                 **({"dispersion": list(a.dispersion)} if a.dispersion else {})}
                                for a in la.atoms]})} for la in self.layers],
                "stacking": [{"from": self.layers[s.start].name, "to": self.layers[s.end].name,
                              "p": r(s.p), "shift": [r(v) for v in s.shift]}
                             for s in self.steps], "thickness": self.thickness}

    def updated(self, block):
        """The block of the project with the present values."""
        def r(v):
            return float(f"{float(v):.8g}")
        layers = []
        for old, la in zip(block["layers"], self.layers):
            new = dict(old)
            if la.like is None:
                new["atoms"] = []
                for before, a in zip(old["atoms"], la.atoms):
                    after = {**before, "x": [r(v) for v in a.x]}
                    if "U" in before or a.U:
                        after["U"] = r(a.U)
                    if "occ" in before or a.occ != 1:
                        after["occ"] = r(a.occ)
                    new["atoms"].append(after)
            layers.append(new)
        steps = [{**old, **({"p": r(s.p)} if "p" in old else {}), "shift": [r(v) for v in s.shift]}
                 for old, s in zip(block["stacking"], self.steps)]
        return {**block, "layers": layers, "stacking": steps}

    # Parameters -----------------------------------------------------------------------
    @property
    def atoms(self):
        return [a for la in self.layers for a in la.atoms]

    def step_name(self, s):
        return f"{self.layers[s.start].name}>{self.layers[s.end].name}"

    @property
    def names(self):
        out = [f"{self.step_name(s)}.{n}" for s in self.steps for n in ("p", "dx", "dy", "dz")]
        return out + [f"{la.name}.{a.label}.{n}" for la in self.layers for a in la.atoms
                      for n in a.names]

    def get(self):
        return np.array([v for s in self.steps for v in (s.p, *s.shift)]
                        + [v for a in self.atoms for v in a.get()])

    def set(self, p):
        p = np.asarray(p, float)
        for s in self.steps:
            s.p, s.shift, p = float(p[0]), p[1:4].copy(), p[4:]
        for a in self.atoms:
            a.set(p[:5])
            p = p[5:]

    def relations(self):
        """What follows a layer is something: its probabilities add up to 1."""
        rows = np.zeros((len(self.layers), self.lead + len(self.names)))
        for k, s in enumerate(self.steps):
            rows[s.start, self.lead + 4 * k] = 1
        return rows, [], []

    def floating(self):
        """The origin, where no layer has a centre: all atoms move together."""
        n, at = len(self.names), 4 * len(self.steps)
        free = not any(la.centre for la in self.layers)
        moves = np.zeros((3 if free else 0, n))
        for k in range(len(moves)):
            moves[k, at + k::5] = 1
        return moves, moves.copy(), np.zeros_like(moves, bool)

    # The chain ------------------------------------------------------------------------
    def probabilities(self, whole=True):
        """p_ij, with rows that add up to 1 if `whole`."""
        P = np.zeros((len(self.layers),) * 2)
        for s in self.steps:
            P[s.start, s.end] = s.p
        return P / P.sum(1, keepdims=True) if whole else P

    def shares(self):
        return shares(self.probabilities())

    def runs(self):
        """How many layers of a kind follow each other on the average."""
        stay = np.diag(self.probabilities())
        return np.divide(1, 1 - stay, out=np.full(len(stay), np.inf), where=stay < 1)

    def sequence(self, count, rng):
        """The kinds of `count` layers from the bottom up."""
        P = self.probabilities()
        kinds = [int(rng.choice(len(P), p=self.shares()))]
        for _ in range(count - 1):
            kinds.append(int(rng.choice(len(P), p=P[kinds[-1]])))
        return kinds

    def places(self, kinds):
        """Where each layer of a sequence lies."""
        shift = {(s.start, s.end): s.shift for s in self.steps}
        out = [np.zeros(3)]
        for a, b in zip(kinds, kinds[1:]):
            if (a, b) not in shift:
                raise ValueError(f"no step leads from {self.layers[a].name} to "
                                 f"{self.layers[b].name}")
            out.append(out[-1] + shift[a, b])
        return np.array(out)

    def set_probability(self, names, value):
        """Give the steps `names`, such as A>A, the probability `value`, and share the rest among
        the others that leave the same layer as before, or equally if they had none."""
        known = {self.step_name(s): s for s in self.steps}
        for name in names:
            if name not in known:
                raise ValueError(f"there is no step {name}: " + ", ".join(known))
        chosen = [known[n] for n in names]
        for start in {s.start for s in chosen}:
            own = [s for s in chosen if s.start == start]
            others = [s for s in self.steps if s.start == start and s not in own]
            left = 1 - value * len(own)
            if not 0 <= value <= 1 or left < -1e-9 or left > 1e-9 and not others:
                raise ValueError(f"{value:g} is no probability for "
                                 + ", ".join(self.step_name(s) for s in own))
            total = sum(s.p for s in others)
            for s in others:
                s.p = max(left, 0) * (s.p / total if total else 1 / len(others))
            for s in own:
                s.p = value

    def along(self, h, k, top, width=0.0):
        """l from -top to top and the intensity there for each layer, on the rod (h, k); `width` is
        the FWHM of what each point is smeared with, at least that which hides the ripples of a
        column of so few layers."""
        N = self.thickness
        width = max(width, 2 / N) * 2 * N                       # in points
        pad = int(np.ceil(1.5 * width))
        n = np.arange(-int(round(2 * N * top)) - pad, int(round(2 * N * top)) + pad + 1)
        H = np.column_stack([np.full(len(n), h), np.full(len(n), k), n / (2 * N),
                             np.zeros(len(n))])
        smear = np.exp(-4 * np.log(2) * (np.arange(-pad, pad + 1) / width) ** 2)
        value = np.convolve(self.intensity(H)[0], smear / smear.sum(), "valid")
        return n[pad:-pad] / (2 * N), value

    def report(self, title):
        """Lines that describe the model."""
        g, runs = self.shares(), self.runs()
        yield (f"{title}: layers with faults, {self.cell.parameters[2]:.4f} A apart, columns of "
               f"{self.thickness}; cell of the layers {np.round(self.cell.parameters, 5).tolist()}")
        for k, la in enumerate(self.layers):
            what = f"like {la.like}" if la.like else f"{len(la.atoms)} atoms" \
                + (" and those opposite a centre" if la.centre else "")
            yield (f"  layer {la.name}: {what}; {100 * g[k]:.1f} % of all"
                   + (f", {runs[k]:.3g} in a row on the average" if len(g) > 1 else ""))
        for s in self.steps:
            yield (f"  {self.step_name(s)}: probability {s.p:.4f}, shift "
                   f"{np.round(s.shift, 5).tolist()}")

    def mass(self):
        """Atomic mass units in one layer, on the average."""
        def weight(la):
            return sum(a.occ * len(la.images(a)) * atomic_weight(a.element) for a in la.atoms)
        own = [weight(la) for la in self.layers]
        return float(self.shares() @ [own[k] for k in self.source])

    # Scattering -----------------------------------------------------------------------
    def rods(self, low, high, sharpest=None):
        """Points (h, k, l, 0) in half of reciprocal space with low <= 1/d <= high, and the number
        of reflections each stands for. Along l they are 1/N apart, which has the right sum, or an
        m-th of that, so that a peak whose FWHM (in 1/d) is `sharpest` or more gets the right shape:
        the points repeat the column every m N layers, and its correlations, N layers long, must
        not reach the next one before such a peak has damped them to 2 thousandths."""
        N, c = self.thickness, self.cell
        if sharpest:
            N *= 1 + int(np.ceil(2 / (N * c.lengths[2] * sharpest)))
        reach = [int(high * v) for v in c.lengths[:2]]
        H = []
        for h in range(reach[0] + 1):
            for k in range(-reach[1] if h else 0, reach[1] + 1):
                flat = float(np.linalg.norm(c.cartesian_q([h, k, 0])))
                if flat > high:
                    continue
                top = int(np.sqrt(high**2 - flat**2) * c.lengths[2] * N)
                n = np.arange(-top if h or k else 1, top + 1)
                H.append(np.column_stack([np.full(len(n), h), np.full(len(n), k), n / N]))
        H = np.vstack(H) if H else np.zeros((0, 3))
        H = np.pad(H[2 * c.stol(H) >= low], ((0, 0), (0, 1)))
        return H, np.full(len(H), 2.0 / N)

    def _waves(self, H, la, a, turned=False):
        """exp(2 pi i H.x) summed over the images of an atom, or its derivative by H.x."""
        key = tuple(a.x), la.centre, turned
        if self._kept[0] is not H:       # while only the cell and the like change, H stays
            self._kept = H, {}
        kept = self._kept[1]
        if key not in kept:
            if len(kept) > 4 * len(self.atoms):
                kept.clear()
            angle = 2 * np.pi * (H[:, :3] @ a.x)
            if la.centre:
                kept[key] = len(la.images(a)) * (-2 * np.pi * np.sin(angle) if turned
                                                 else np.cos(angle))
            else:
                kept[key] = (2j * np.pi if turned else 1) * np.exp(1j * angle)
        return kept[key]

    def _amplitudes(self, H, derivatives=()):
        """The amplitude of each layer, (points, 2, layers), and the slopes of single atoms as
        (layer, number of the parameter, slope) for those numbers in `derivatives`. The second of
        the two is the conjugate one at -H, which differs by f''."""
        stol = self.cell.stol(H[:, :3])
        F = np.zeros((len(H), 2, len(self.layers)), complex)
        slopes, factors, first = [], {}, 4 * len(self.steps)
        beam = self.wavelength if self.sine is None else self.sine / np.maximum(stol, 1e-9)
        for k, la in enumerate(self.layers):
            for a in la.atoms:
                kind = a.element, str(a.dispersion), a.U
                if kind not in factors:
                    f = scattering_factor(a.element, stol, self.radiation, beam,
                                          a.dispersion if self.radiation == "xray" else None)
                    f = f * np.exp(-8 * np.pi**2 * a.U * stol**2)
                    factors[kind] = f, bool(np.any(f.imag))
                f, uneven = factors[kind]
                own = [n - first for n in derivatives if first <= n < first + 5]
                first += 5
                wave = self._waves(H, la, a)
                each = a.occ * f * wave
                F[:, 0, k] += each
                F[:, 1, k] += a.occ * f.conj() * wave if uneven else each
                for c in own:
                    turn = (a.occ * self._waves(H, la, a, True) * H[:, c] if c < 3 else
                            -8 * np.pi**2 * stol**2 * a.occ * wave if c == 3 else wave)
                    slopes.append((k, first - 5 + c, np.stack([turn * f, turn * f.conj()], 1)))
        return F[:, :, self.source], slopes

    def _chain(self, H):
        """T, (points, layers, layers), and the shares g."""
        P = self.probabilities()
        T = np.zeros((len(H), *P.shape), complex)
        for s in self.steps:
            T[:, s.start, s.end] = P[s.start, s.end] * np.exp(2j * np.pi * (H[:, :3] @ s.shift))
        return T, shares(P)

    def _sum(self, T, F):
        """S F for vectors F, (points, 2, layers), by doubling: W is the sum of the powers up to
        n - 1 and V that of n T^n, both applied to F."""
        N = self.thickness
        if kernels.loops is not None and len(self.layers) <= 32:
            out = np.empty(F.shape, complex)
            kernels.loops.columns(np.ascontiguousarray(T), np.ascontiguousarray(F), N, out)
            return out
        step = T.transpose(0, 2, 1)                  # F are rows
        W, V, n = F, np.zeros_like(F), 1             # of 2^k layers
        done, left, m = None, None, 0                # of the lowest bits of N
        bits = N
        while True:
            if bits & 1:
                if m:
                    done, left = W + done @ step, V + (n * done + left) @ step
                else:
                    done, left = W, V
                m += n
            bits >>= 1
            if not bits:
                return done - left / N
            W, V = W + W @ step, V + (n * W + V) @ step
            step, n = step @ step, 2 * n

    @staticmethod
    def _total(F, SF, g):
        """The intensity for each layer, the mean of those at H and -H."""
        return ((F.conj() * (2 * SF - F)).real @ g).mean(axis=1)

    def intensity(self, H, derivatives=False):
        """For each layer, and the derivatives by `names`: those of the stacking by differences,
        and only of the parameters in `wanted` unless that is None."""
        names = self.names
        wanted = [k for k, n in enumerate(names) if self.wanted is None or n in self.wanted]
        F, slopes = self._amplitudes(H, wanted if derivatives else ())
        T, g = self._chain(H)
        SF = self._sum(T, F)
        value = self._total(F, SF, g)
        if not derivatives:
            return value, None
        grad = np.zeros((len(H), len(names)))
        for k in wanted:
            if k >= 4 * len(self.steps):
                break
            s, c = self.steps[k // 4], k % 4
            before, ends = (s.p, s.shift), []
            for by in (1e-5, -1e-5):
                if c:
                    s.shift = before[1] + by * np.eye(3)[c - 1]
                else:
                    s.p = min(max(before[0] + by, 0.0), 1.0)
                    by = s.p - before[0]
                T, share = self._chain(H)
                ends.append((by, self._total(F, self._sum(T, F), share)))
                s.p, s.shift = before
            grad[:, k] = (ends[0][1] - ends[1][1]) / (ends[0][0] - ends[1][0])
        if slopes:
            T, _ = self._chain(H)
            v = g * (SF - F) + self._sum(T.conj().transpose(0, 2, 1), g * F)
            for layer, k, slope in slopes:
                w = v[:, :, np.array(self.source) == layer].sum(2)
                grad[:, k] = 2 * (slope.conj() * w).real.mean(axis=1)
        return value, grad

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise ValueError("this phase is stacked of layers; that is for ordinary structures")


class StackedPhase(Phase):
    """A phase of a powder whose structure is Stacked."""

    stacked = True

    def __init__(self, name, structure):
        super().__init__(name, structure)

    def mass(self):
        return self.structure.mass()
