"""Vibrations against what is published of well-known crystals, phonopy's character tables, and
force constants made at random: the frequencies, their degeneracy and what neutrons see."""
from itertools import product

import gemmi
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.export import write_model
from aperiodic.modes import Modes
from aperiodic.phonons import Followed, Vibrations, mulliken
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import Operation, SuperspaceGroup


def crystal(cell, group, *atoms):
    out = []
    for text in atoms:
        label, *x = text.split()
        out.append(Atom(label, gemmi.Element(label.rstrip("0123456789")).name,
                        x=[float(eval(v)) for v in x]))
    return Structure(Cell(*cell), SuperspaceGroup.from_symbol(group), out)


HEX, CUBE = (90, 90, 120), (90, 90, 90)
CRYSTALS = {
    "Si": crystal((5.43, 5.43, 5.43), "F d -3 m:2", "Si 1/8 1/8 1/8"),
    "TiO2": crystal((4.59, 4.59, 2.96), "P 42/m n m", "Ti 0 0 0", "O .305 .305 0"),
    "quartz": crystal((4.91, 4.91, 5.4, *HEX), "P 31 2 1", "Si .47 0 1/3", "O .413 .267 .214"),
    "SrTiO3": crystal((3.9, 3.9, 3.9), "P m -3 m", "Sr 0 0 0", "Ti .5 .5 .5", "O .5 .5 0"),
    "LaMnO3": crystal((5.7, 7.7, 5.5), "P n m a", "La .05 .25 .99", "Mn 0 0 .5",
                      "O1 .49 .25 .07", "O2 .3 .04 .72"),
    "Al2O3": crystal((4.76, 4.76, 12.99, *HEX), "R -3 c:H", "Al 0 0 .352", "O .306 0 .25"),
    "ZnO": crystal((3.25, 3.25, 5.2, *HEX), "P 63 m c", "Zn 1/3 2/3 0", "O 1/3 2/3 .382"),
    "CaWO4": crystal((5.24, 5.24, 11.38), "I 41/a:2", "Ca 0 1/4 5/8", "W 0 1/4 1/8",
                     "O .15 .0086 .21"),
    "GaAs": crystal((5.65, 5.65, 5.65), "F -4 3 m", "Ga 0 0 0", "As .25 .25 .25"),
    "FeS2": crystal((5.42, 5.42, 5.42), "P a -3", "Fe 0 0 0", "S .385 .385 .385"),
}


@pytest.mark.parametrize("name, infrared, raman, silent", [
    ("Si", "", "1T2g", ""),
    ("TiO2", "1A2u 3Eu", "1A1g 1B1g 1B2g 1Eg", "1A2g 2B1u"),
    ("quartz", "4A2 8E", "4A1 8E", ""),
    ("SrTiO3", "3T1u", "", "1T2u"),
    ("LaMnO3", "9B1u 7B2u 9B3u", "7Ag 5B1g 7B2g 5B3g", "8Au"),
    ("Al2O3", "2A2u 4Eu", "2A1g 5Eg", "2A1u 3A2g"),
    ("ZnO", "1A1 1E1", "1A1 1E1 2E2", "2B1"),
    ("CaWO4", "4Au 4Eu", "3Ag 5Bg 5Eg", "3Bu"),
    ("GaAs", "1T2", "1T2", ""),
    ("FeS2", "5Tu", "1Ag 1Eg 3Tg", "2Au 2Eu")])
def test_modes_of_well_known_crystals(name, infrared, raman, silent):
    """Published counts, for example Porto's for rutile, corundum and scheelite."""
    def text(families):
        return " ".join(sorted(f"{f.count - f.acoustic}{f.symbol}" for f in families))
    v = Vibrations(CRYSTALS[name])
    left = [f for f in v.families if f.count > f.acoustic]
    assert text(f for f in left if f.infrared).split() == sorted(infrared.split())
    assert text(f for f in left if f.raman).split() == sorted(raman.split())
    assert text(f for f in left if not f.raman and not f.infrared).split() == sorted(silent.split())
    assert sum(f.acoustic * f.dimension for f in v.families) == 3


def test_raman_tensors():
    """Loudon's, of 4/mmm, 32 and m-3m."""
    def tensors(name, symbol):
        v = Vibrations(CRYSTALS[name])
        f = next(f for f in v.families if f.symbol == symbol)
        return [[" ".join(row) for row in t] for t in v.tensor_text(f)]
    assert tensors("TiO2", "A1g") == [["a 0 0", "0 a 0", "0 0 b"]]
    assert tensors("TiO2", "B1g") == [["a 0 0", "0 -a 0", "0 0 0"]]
    assert tensors("TiO2", "Eg") == [["0 0 a", "0 0 0", "a 0 0"], ["0 0 0", "0 0 a", "0 a 0"]]
    assert ["a 0 0", "0 -a b", "0 b 0"] in tensors("quartz", "E")
    assert sorted(sum(row.count("a") for row in t) for t in tensors("Si", "T2g")) == [2, 2, 2]


def test_signs_do_not_depend_on_the_library(monkeypatch):
    """An eigenvector may come with either sign, and does on other processors."""
    def texts():
        return [[t.tolist() for t in v.tensor_text(f)] for name in ("TiO2", "quartz", "Si")
                for v in [Vibrations(CRYSTALS[name])] for f in v.families if f.raman]
    before, eigh, rng = texts(), np.linalg.eigh, np.random.default_rng(0)

    def either(m):
        value, vector = eigh(m)
        return value, vector * rng.choice([-1, 1], vector.shape[-1])
    monkeypatch.setattr(np.linalg, "eigh", either)
    assert all(texts() == before for _ in range(4))


def test_symbols_against_phonopy():
    """Mulliken's symbols of all 32 point groups."""
    table = pytest.importorskip("phonopy.phonon.character_table").character_table
    seen = 0
    for name, entries in table.items():
        for entry in entries or ():
            classes, mapping = entry["rotation_list"], entry["mapping_table"]
            ops = [(np.array(R), c) for c in classes for R in mapping[c]]
            hexagonal = any(abs(R).sum() == 4 for R, _ in ops)
            frame = Cell(1, 1, 1.3, *HEX if hexagonal else CUBE).direct.T
            for symbol, chi in entry["character_table"].items():
                chi = dict(zip(classes, np.ravel(chi)))
                values = [np.sum(chi[c]).real for _, c in ops]
                ours = mulliken([Operation(np.pad(R, (0, 1)) + np.diag([0, 0, 0, 1]), np.zeros(4))
                                 for R, _ in ops], values, frame)
                assert ours == symbol, (name, symbol, ours)
                seen += 1
    assert seen > 100


# Force constants at random ---------------------------------------------------------------------
class Springs:
    """Every pair of atoms nearer than `reach` is joined by a matrix of random numbers, averaged
    over the space group."""

    def __init__(self, vibrations, reach, seed=3):
        A, st = vibrations.analysis, vibrations.structure
        self.x = np.vstack([A.sites[label] for label in vibrations.labels])
        of = [label for label in vibrations.labels for _ in A.sites[label]]
        self.b, self.m = np.array([vibrations._weight(label) for label in of]).T
        L, rng = st.cell.direct, np.random.default_rng(seed)
        self.L, F = L, {}
        n = np.ceil(reach / np.diag(L)).astype(int) + 1
        cells = np.unique([np.array(c) + t for c in product(*[range(-k, k + 1) for k in n])
                           for t in A.centring], axis=0)
        # what each operation does to an atom: number and translation
        moved = []
        for op in st.group.operations:
            where = []
            for x in self.x:
                d = op.R3 @ x + op.v[:3] - self.x
                hit = next((i, T) for i, row in enumerate(d) for T in A.centring + np.round(
                    row - A.centring) if np.linalg.norm((row - T) @ L) < .02)
                where.append(hit)
            moved.append((op.R3, L.T @ op.R3 @ np.linalg.inv(L.T), where))
        for i, j in product(range(len(self.x)), repeat=2):
            for T in cells[np.linalg.norm((self.x[j] + cells - self.x[i]) @ L, axis=1) < reach]:
                f = rng.normal(size=(3, 3))
                for R3, R, where in moved:
                    (a, Ta), (b, Tb) = where[i], where[j]
                    D = R3 @ T + Tb - Ta
                    D, g = np.round(24 * D).astype(int), R @ f @ R.T
                    for key, h in (((a, b, *D), g), ((b, a, *-D), g.T)):
                        F[key] = F.get(key, 0) + h
        self.F = F

    def waves(self, k):
        """(squared frequencies, eigenvectors) with e exp(2 pi i k.T) at the translation T."""
        n = len(self.x)
        D = np.zeros((n, 3, n, 3), complex)
        for (a, b, *T), f in self.F.items():
            D[a, :, b] += f * np.exp(2j * np.pi * (np.array(T) / 24 @ k)) \
                / np.sqrt(self.m[a] * self.m[b])
        D = D.reshape(3 * n, -1)
        assert np.allclose(D, D.conj().T)
        return np.linalg.eigh(D)

    def intensity(self, Q, e):
        """|F|^2 of each eigenvector."""
        q = np.linalg.inv(self.L) @ Q                          # x y z, without 2 pi
        weight = self.b / np.sqrt(self.m) * np.exp(-2j * np.pi * self.x @ Q)
        return abs(np.einsum("a,x,axn->n", weight, q, e.reshape(len(self.x), 3, -1)))**2


POINTS = [("Si", (0, 0, 0)), ("Si", (0, 0, 1)), ("Si", (0, 0, .3)), ("Si", (.5, .5, .5)),
          ("Si", (.5, 1, 0)), ("TiO2", (.5, .5, .5)), ("TiO2", (0, .5, 0)), ("TiO2", (0, .5, .5)),
          ("TiO2", (.2, .2, 0)), ("TiO2", (0, 0, .5)), ("quartz", (1/3, 1/3, 0)),
          ("quartz", (1/3, 1/3, .5)), ("quartz", (0, 0, .2)), ("quartz", (0, 0, .5)),
          ("ZnO", (0, 0, .5)), ("ZnO", (1/3, 1/3, .5)), ("ZnO", (.5, 0, .5)), ("ZnO", (.1, 0, .5)),
          ("ZnO", (0, 0, .2)), ("GaAs", (.5, 1, 0)), ("GaAs", (.3, 0, 0)), ("GaAs", (0, 0, 1)),
          ("FeS2", (.5, .5, .5)), ("FeS2", (0, .5, 0)), ("FeS2", (.5, .5, 0)),
          ("LaMnO3", (.5, 0, 0)), ("LaMnO3", (.5, .5, .5)), ("LaMnO3", (0, .3, 0)),
          ("CaWO4", (.5, .5, .5)), ("CaWO4", (0, 0, 1)), ("CaWO4", (0, 0, .4))]


@pytest.fixture(scope="module")
def springs():
    made = {}

    def give(name):
        if name not in made:
            reach = {"LaMnO3": 2.6, "CaWO4": 3.0}.get(name, 4.5)
            made[name] = Springs(Vibrations(CRYSTALS[name]), reach)
        return made[name]
    return give


def _levels(value):
    order = np.argsort(value)
    cut = np.flatnonzero(np.diff(value[order]) > 1e-6 * np.ptp(value)) + 1
    return np.split(order, cut)


@pytest.mark.parametrize("name, k", POINTS)
def test_random_forces(name, k, springs):
    """As many frequencies as counted, each as often as said, and the intensity of the neutrons
    in every representation, zero where it is extinct."""
    v, s = Vibrations(CRYSTALS[name], k), springs(name)
    value, e = s.waves(np.array(k, float))
    levels = _levels(value)
    want = sorted(d for f in v.families for d in [f.dimension] * f.count)
    assert sorted(map(len, levels)) == want
    # to which family does each level belong?
    A = v.analysis
    lengths = np.tile(v.structure.cell.lengths, len(s.x))
    turn_ = np.kron(np.eye(len(s.x)), v.structure.cell.direct.T) / lengths     # to x y z
    projectors = []
    for f in v.families:
        blocks = [A.complex_projector(label, f.irreps) for label in v.labels]
        P, at = np.zeros((len(value),) * 2, complex), 0
        for b in blocks:
            P[at:at + len(b), at:at + len(b)] = b
            at += len(b)
        projectors.append(turn_ @ P @ np.linalg.inv(turn_))
    G = [np.array(g, float) for g in ((0, 0, 0), (1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1),
                                     (0, 0, 4), (1, 1, 2), (2, 1, 3))]
    G = [g for g in G if v.reachable(g + k) and (g + k).any()]
    for g in G:
        F = s.intensity(g + k, e)
        parts = np.zeros(len(v.families))
        for level in levels:
            own = [np.trace(e[:, level].conj().T @ P @ e[:, level]).real / len(level)
                   for P in projectors]
            n = int(np.argmax(own))
            assert own[n] == pytest.approx(1)
            parts[n] += F[level].sum()
        assert v.neutron(g + k) * F.sum() == pytest.approx(parts, abs=1e-9 * F.sum())
    assert len(G) > 1




# Transitions and the command -------------------------------------------------------------------
TILTED = crystal((3.9 * 2**.5, 3.9 * 2**.5, 7.8), "I 4/m c m", "Sr 0 .5 .25", "Ti 0 0 0",
                 "O1 0 0 .25", "O2 .26 .76 0")
POLAR = crystal((3.9, 3.9, 3.95), "P 4 m m", "Sr 0 0 0", "Ti .5 .5 .51", "O1 .5 .5 -.02",
                "O2 .5 0 .49")
PNMA = crystal((5.5, 7.8, 5.5), "P n m a", "Sr .05 .25 .99", "Ti 0 0 .5", "O1 .49 .25 .07",
               "O2 .29 .04 .72")
# three cells of a layer, by k = (1/3 1/3 0), which is not its own opposite
LAYER = crystal((3.5, 3.5, 6, *HEX), "P 6/m m m", "Ti 0 0 0", "O 1/3 2/3 .2")
THREE = crystal((3.5 * 3**.5, 3.5 * 3**.5, 6, *HEX), "P 6 m m", "Ti1 0 0 0", "Ti2 1/3 2/3 .01",
                "O1 .34 0 .2", "O2 .33 0 .8")


def followed(parent, child):
    f = Followed(Modes(parent, child))
    total = sum(np.array(c) * f.stars[n][0].families[m].count for (n, m), c in f.table.items())
    assert total.tolist() == [g.count for g in f.child.families]        # nothing lost
    return f, {(f.stars[n][0].k.tolist() == [0, 0, 0], f.stars[n][0].families[m].name): " ".join(
        g.symbol for g, times in zip(f.child.families, c) for _ in range(times))
        for (n, m), c in f.table.items()}


def test_strontium_titanate():
    """Below 105 K seven frequencies appear in the Raman spectrum (Fleury, Scott, Worlock 1968):
    A1g + B1g + 2 B2g + 3 Eg, and the soft modes, of the turned octahedra, are A1g + Eg."""
    f, into = followed(CRYSTALS["SrTiO3"], TILTED)
    raman = {g.symbol: g.count for g in f.child.families if g.raman}
    assert raman == {"A1g": 1, "B1g": 1, "B2g": 2, "Eg": 3}
    soft = [v for (zero, _), v in into.items() if "A1g" in v]
    assert soft == ["A1g Eg"]
    assert sorted(v for (zero, _), v in into.items() if zero) == ["A2u Eu", "B1u Eu"]


def test_other_transitions():
    _, into = followed(CRYSTALS["SrTiO3"], POLAR)
    assert sorted(into.values()) == ["A1 E", "B1 E"]
    f, _ = followed(CRYSTALS["SrTiO3"], PNMA)
    assert len(f.stars) == 4
    f, _ = followed(LAYER, THREE)
    assert len(f.stars) == 2


def test_weights():
    """Isotopes by hand: 2H 6.671 fm; and a place that two elements share."""
    st = crystal((4, 4, 4), "P m -3 m", "Na .5 .5 .5", "K .5 .5 .5", "Cl 0 0 0")
    st.atoms[0].occ, st.atoms[1].occ = .25, .75
    v = Vibrations(st)
    b, m = v._weight("Na")
    assert b == pytest.approx(.25 * 3.63 + .75 * 3.67, abs=.01)
    assert m == pytest.approx(.25 * 22.99 + .75 * 39.098, abs=.01)
    assert v._weight("Na", {"Na": 10., "K": 2.})[0] == pytest.approx(4)
    assert sum(f.count for f in v.families) == 2


@pytest.fixture
def cif(tmp_path):
    def give(structure, name="a"):
        write_model(structure, str(tmp_path / f"{name}.cif"), name)
        return str(tmp_path / f"{name}.cif")
    return give


def test_the_command(cif, capsys):
    quartz = cif(CRYSTALS["quartz"])
    assert main(["phonons", quartz, "--porto", "z(xx)-z", "z(xy)-z", "x(zy)-x"]) == 0
    out = capsys.readouterr().out
    assert "infrared: 4 A2 + 8 E\nRaman: 4 A1 + 8 E\nsilent: none" in out
    assert "  z(xy)-z\n    E TO         a^2\n  x(zy)-x\n    E LO         b^2\n" in out
    assert main(["phonons", cif(CRYSTALS["SrTiO3"]), "--to", cif(TILTED, "b")]) == 0
    out = capsys.readouterr().out
    assert "A1g + Eg   now Raman" in out and "Raman: 1 A1g + 1 B1g + 2 B2g + 3 Eg" in out


def test_neutrons_from_the_command(cif, capsys):
    """Silicon along (0 0 q): longitudinal acoustic waves show at (0 0 4+q), optic ones at
    (0 0 2+q), and neither of the transverse ones at either."""
    si = cif(CRYSTALS["Si"])
    assert main(["phonons", si, "--neutron", "0,0,4.3", "0,0,2.3", "2,2,.3"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines() if line[2:3] == "("]
    assert [r[4:] for r in rows[:2]] == [["100.0", "0", "0"], ["0", "100.0", "0"]]
    assert main(["phonons", si, "-k", "0,0,1", "--qmax", "3"]) == 0
    out = capsys.readouterr().out
    assert "(1 1 0)                   1.6364      0 100.0     0      4" in out
    assert "nowhere" not in out
    assert main(["phonons", si, "-k", "0,0,.3", "--qmax", "1"]) == 0
    assert "nowhere in this list: 4, 5" in capsys.readouterr().out


@pytest.mark.parametrize("words, message", [
    (["--porto", "z(zx)z"], "across its direction"), (["--porto", "zz"], "such as"),
    (["-k", "1/2,0"], "three numbers"), (["-k", "1/2,0,0", "--neutron", "1,1,1"], "reflection"),
    (["--axes", "a,b,c"], "for --to"), (["-k", "1/2,0,0", "--porto", "z(xx)z"], "leave out"),
    (["--qmax", "9", "--porto", "z(xx)z"], "one at a time"), (["--qmax", "900"], "too many")])
def test_what_the_command_refuses(cif, capsys, words, message):
    assert main(["phonons", cif(CRYSTALS["Si"]), *words]) == 2
    assert message in capsys.readouterr().err
