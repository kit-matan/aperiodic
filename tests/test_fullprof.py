"""The .pcr file for FullProf. FullProf does not run here, so a reader written apart from the writer
takes the numbers of the file as FullProf's manual means them and calculates the intensities."""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.export import write_model
from aperiodic.fullprof import write_pcr
from aperiodic.magnetic_groups import identify, named
from aperiodic.neutrons import scattering_length
from aperiodic.powder import Phase, average_cell
from aperiodic.project import Project
from aperiodic.scattering import magnetic_form_factor
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

PBSO4 = Path(__file__).parents[1] / "examples" / "pbso4"
IONS = {"MCU2": ("Cu2+", 2.0), "MMN2": ("Mn2+", 2.0), "JHO3": ("Ho3+", 1.25)}


def matrix(text):
    """W and w of x-y,x,z+1/2."""
    W, w = np.zeros((3, 3)), np.zeros(3)
    for i, part in enumerate(text.split(",")[:3]):
        for term in part.replace("-", "+-").split("+"):
            if not term:
                continue
            if term[-1] in "xyz":
                W[i, "xyz".index(term[-1])] = -1 if term[0] == "-" else 1
            else:
                w[i] += float(Fraction(term))
    return W, w


class Pcr:
    """The first phase of a file with one pattern."""

    def __init__(self, path):
        text = Path(path).read_text().splitlines()
        self.lines = iter([ln for ln in text[1:] if ln.strip() and not ln.startswith("!")])
        self.head = [int(v) for v in self.row()]
        assert len(self.head) == 19
        self.flags = self.row(17)
        self.beam, self.control = self.row(9), self.row(11)
        self.excluded = [self.row(2) for _ in range(self.head[4])]
        self.refined = int(self.row()[0])
        self.zero = float(self.row(9)[0])
        self.background = self.row(6), self.row(6)
        self.name = next(self.lines)
        phase = self.row(15)
        self.jbt, self.isy, self.weight = int(phase[6]), int(phase[8]), float(phase[11])
        self.group(next(self.lines))
        self.atoms = [self.atom() for _ in range(int(phase[0]))]
        self.scale, self.scale_codes = self.row(7), self.row(6)
        self.widths = self.row(8), self.row(7)
        self.cell = Cell(*(float(v) for v in self.row(6)))
        self.row(6)
        self.shape = self.row(8), self.row(8)

    def row(self, n=None):
        out = next(self.lines).split("<-")[0].split()
        assert n is None or len(out) == n, out
        return out

    def group(self, line):
        self.symbol = line.split("<--")[0].strip()
        if self.isy == 0:
            import gemmi
            group = gemmi.SpaceGroup(self.symbol)
            assert self.symbol == group.hm
            self.operations = [(*matrix(op.triplet()), 1) for op in group.operations()]
        elif self.isy == 1:
            n, centre, laue, matrices = (int(v) for v in self.row(4))
            assert (self.symbol, centre, laue, matrices) == ("P -1", 1, 1, 0)
            rows = [self.row(2) for _ in range(n)]
            assert all(r[0] == "SYMM" for r in rows)
            self.operations = [(*matrix(r[1]), 1) for r in rows]
        else:
            n, centre, plain, primed = (int(v) for v in self.row(4))
            assert centre == 0
            shifts = [(np.zeros(3), 1)]
            shifts += [(np.array(self.row(3), float), 1) for _ in range(plain)]
            shifts += [(np.array(self.row(3), float), -1) for _ in range(primed)]
            self.operations = []
            for k in range(n):
                number, text = self.row(2)
                assert int(number) == k + 1
                W, w = matrix(text)
                self.operations += [(W, w + t, int(text.split(",")[3]) * time)
                                    for t, time in shifts]

    def atom(self):
        row = self.row(11)
        first = 4 if self.isy == 2 else 2
        values = [float(v) for v in row[first:first + 5]]
        kind = int(row[9])
        self.row(5)
        moment, beta = np.zeros(3), np.zeros(6)
        if kind in (1, 3):
            assert self.jbt == 10 and row[2] == "1"
            moment = np.array(self.row(7), float)[:3]
            self.row(7)
        if kind in (2, 3):
            beta = np.array(self.row(6), float)
            self.row(6)
        return row[0], row[1], values, moment, beta

    def intensity(self, H):
        """Nuclear and magnetic |F|^2 of one cell, in fm squared."""
        lengths = np.array(self.cell.parameters[:3])
        s = np.linalg.norm(H @ self.cell.reciprocal, axis=1) / 2
        F, M = np.zeros(len(H), complex), np.zeros((len(H), 3), complex)
        for _, kind, (x, y, z, B, occ), moment, beta in self.atoms:
            element = kind[1:3] if kind in IONS else kind
            b = scattering_length(element.capitalize()).real
            f = 2.695 * magnetic_form_factor(IONS[kind][0], s, IONS[kind][1]) \
                if kind in IONS else 0
            for W, w, time in self.operations:
                h = H @ W
                damp = np.exp(-B * s**2 - (h**2 @ beta[:3] + 2 * h[:, 0] * h[:, 1] * beta[3]
                                           + 2 * h[:, 0] * h[:, 2] * beta[4]
                                           + 2 * h[:, 1] * h[:, 2] * beta[5]))
                wave = occ * damp * np.exp(2j * np.pi * (h @ [x, y, z] + H @ w))
                F += b * wave
                turned = time * np.linalg.det(W) * (W @ (moment / lengths)) @ self.cell.direct
                M += (f * wave)[:, None] * turned
        q = H @ self.cell.reciprocal
        q /= np.linalg.norm(q, axis=1)[:, None]
        M -= (M * q).sum(1)[:, None] * q
        return abs(F)**2, (abs(M)**2).sum(1)


def crystal(group, atoms, seed=0, cell=(6.1, 7.3, 8.9, 81, 97, 104), **more):
    rng = np.random.default_rng(seed)
    cell = Cell(*average_cell(group, np.array(cell, float)))
    out = Structure(cell, group, [Atom(**a) for a in atoms], radiation="neutron", **more)
    for a in out.atoms:
        if a.magnetic:
            a.moment = rng.normal(size=3)
    for i in range(len(out.atoms)):
        out.symmetrise(i)
    return out


H = np.array([h for h in np.ndindex(7, 7, 7)]) - 3
H = H[H.any(axis=1)]
ATOMS = [dict(label="Cu1", element="Cu", ion="Cu2+", x=[0.13, 0.27, 0.38], U=0.01,
              moment=[1, 0, 0]),
         dict(label="O1", element="O", x=[0.41, 0.09, 0.22], occ=0.7,
              U=[0.012, 0.015, 0.011, 0.002, -0.001, 0.003])]


def compared(structure, path, tolerance=2e-3):
    pcr = Pcr(path)
    nuclear, magnetic = pcr.intensity(H)
    expected = structure.intensity(H)
    expected = np.asarray(expected[0] if isinstance(expected, tuple) else expected)
    ratio = (nuclear + magnetic) @ expected / (expected @ expected)
    assert np.allclose(nuclear + magnetic, ratio * expected, rtol=tolerance,
                       atol=1e-5 * ratio * expected.max())
    return pcr


# triclinic with primes; a primed lattice; centred with both; hexagonal; cubic; an inversion that
# turns time; orthorhombic
@pytest.mark.parametrize("number", ["1.3", "2.6", "9.41", "14.79", "62.448", "84.58", "148.19",
                                    "185.201", "166.101", "205.33", "227.131"])
def test_a_magnetic_group_gives_the_same_crystal(number, tmp_path):
    group = named(number).group()
    st = crystal(group, ATOMS)
    files, notes = write_pcr([Phase("magnet", st)], tmp_path / "a", "test")
    assert files == [f"{tmp_path / 'a'}.pcr"]
    pcr = compared(st, tmp_path / "a.pcr")
    assert (pcr.jbt, pcr.isy, pcr.head[0]) == (10, 2, 3)
    assert f'number: "{number}"' in pcr.symbol
    assert len(pcr.operations) == len(group)
    assert pcr.intensity(H)[1].max() > 0


def test_a_setting_without_a_symbol(tmp_path):
    """The operators come from the structure, whatever axes it has."""
    text = ["-x1+1/4,x2+1/2,-x3,-1", "x1,x2,x3+1/2,-1"]
    st = crystal(SuperspaceGroup(text), ATOMS)
    write_pcr([Phase("magnet", st)], tmp_path / "a", "test")
    pcr = compared(st, tmp_path / "a.pcr")
    assert identify(st.group.operations, st.cell.direct).number in pcr.symbol


def test_special_places_and_a_rare_earth(tmp_path):
    atoms = [dict(label="Ho1", element="Ho", ion="Ho3+", g=1.25, x=[0, 0, 0], U=0.005,
                  moment=[1, 1, 1]),
             dict(label="Mn1", element="Mn", ion="Mn2+", x=[0, 0, 0.5], U=0.004, moment=[1, 1, 1]),
             dict(label="O1", element="O", x=[0.05, 0.25, 0.07], U=0.007)]
    st = crystal(named("62.448").group(), atoms)
    _, notes = write_pcr([Phase("magnet", st)], tmp_path / "a", "test")
    pcr = compared(st, tmp_path / "a.pcr")
    assert [a[1] for a in pcr.atoms] == ["JHO3", "MMN2", "O"]
    assert [a[2][4] for a in pcr.atoms] == [0.5, 0.5, 0.5]
    assert not any("g =" in n for n in notes)


def test_displacements_in_a_magnetic_file_are_isotropic(tmp_path):
    atoms = [dict(ATOMS[0], U=[0.012, 0.015, 0.011, 0.002, -0.001, 0.003])]
    st = crystal(named("9.41").group(), atoms)
    _, notes = write_pcr([Phase("magnet", st)], tmp_path / "a", "test")
    assert any("Cu1" in n and "isotropic" in n for n in notes)
    assert Pcr(tmp_path / "a.pcr").atoms[0][2][3] > 0.5


# with a symbol: triclinic, monoclinic, centred, hexagonal, rhombohedral, cubic; without: another
# origin, and axes no table lists
@pytest.mark.parametrize("symbol", ["P -1", "P 1 21/n 1", "C 1 2/c 1", "P n m a", "P 63/m m c",
                                    "R -3 m", "P a -3", "F d -3 m:1", "F d -3 m:2", None])
def test_an_ordinary_crystal(symbol, tmp_path):
    group = SuperspaceGroup.from_symbol(symbol) if symbol else \
        SuperspaceGroup(["-x1+1/4,x2+1/2,-x3", "x1,x2+1/2,x3+1/2"])
    atoms = [{k: v for k, v in a.items() if k not in ("moment", "ion")} for a in ATOMS]
    atoms.append(dict(label="Pb1", element="Pb", x=[0, 0, 0], U=0.02))
    st = crystal(group, atoms)
    _, notes = write_pcr([Phase("salt", st)], tmp_path / "a", "test")
    pcr = compared(st, tmp_path / "a.pcr")
    listed = symbol is None or ":" in symbol
    assert (pcr.jbt, pcr.isy) == (0, int(listed))
    assert (pcr.symbol == "P -1") == (listed or symbol == "P -1")
    assert pcr.weight == pytest.approx(sum(
        {"Cu": 63.546, "O": 15.999, "Pb": 207.2}[a.element] * a.occ * st.multiplicity(i)
        for i, a in enumerate(st.atoms)), rel=1e-3)


def export(capsys, *args):
    main(["export", *(str(a) for a in args)])
    return capsys.readouterr().out


def test_the_command_writes_a_powder_with_its_data(tmp_path, capsys):
    out = export(capsys, PBSO4 / "joint.yaml", "pcr", "-o", tmp_path / "salt.pcr")
    assert "the pattern is d1a" in out and "salt.dat" in out
    pcr = Pcr(tmp_path / "salt.pcr")
    assert pcr.head[0] == 1 and pcr.symbol == "P n m a" and pcr.name == "PbSO4"
    codes = [float(v) for v in (*pcr.background[1], *pcr.scale_codes)]
    assert sorted(int(c // 10) for c in codes if c) == list(range(1, pcr.refined + 1))
    text = (tmp_path / "salt.dat").read_text().splitlines()
    assert [ln[:1] for ln in text[:7]] == ["#"] * 6 + [text[6][0]] and text[6][0] != "#"
    x, y, sigma = np.loadtxt(tmp_path / "salt.dat").T
    assert float(pcr.control[6]) == pytest.approx(x[0], abs=1e-3)
    assert float(pcr.control[8]) == pytest.approx(x[-1], abs=1e-3)
    assert float(pcr.control[7]) == pytest.approx(np.diff(x).mean(), rel=1e-4)
    d1a = Project.load(PBSO4 / "joint.yaml").patterns()[0]
    keep = (d1a.x >= d1a.limits[0]) & (d1a.x <= d1a.limits[1])
    assert np.allclose(np.c_[x, y, sigma], np.c_[d1a.x, d1a.y, d1a.sigma][keep], rtol=1e-5)
    out = export(capsys, PBSO4 / "joint.yaml", "pcr", "-o", tmp_path / "x", "--pattern", "cu")
    assert "the pattern is" not in out
    assert Pcr(tmp_path / "x.pcr").head[0] == 0


def test_excluded_regions(tmp_path):
    project = Project.load(PBSO4 / "joint.yaml")
    pattern = project.patterns()[0]
    pattern.exclude = [(0, 25), (100, 102.5), (170, 180)]
    write_pcr(project.phases, tmp_path / "a", "test", pattern)
    pcr = Pcr(tmp_path / "a.pcr")
    assert [[float(v) for v in row] for row in pcr.excluded] == [
        [pytest.approx(pattern.limits[0], abs=0.05), 25], [100, 102.5]]


def test_the_command_takes_a_magnetic_cif(tmp_path, capsys):
    st = crystal(named("9.41").group(), ATOMS)
    write_model(st, tmp_path / "m.mcif", "test")
    out = export(capsys, tmp_path / "m.mcif", "pcr", "-o", tmp_path / "m")
    assert "a wavelength" in out
    compared(st, tmp_path / "m.pcr", 5e-3)


def test_x_rays_do_not_see_the_moments(tmp_path):
    st = crystal(named("9.41").group(), ATOMS)
    pattern = Project.load(PBSO4 / "joint.yaml").patterns()[1]
    _, notes = write_pcr([Phase("magnet", st)], tmp_path / "a", "test", pattern)
    assert Pcr(tmp_path / "a.pcr").jbt == 0
    assert any("moment" in n for n in notes)


def test_a_modulated_structure_is_refused(tmp_path):
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4"], q=[0.21, 0, 0])
    st = Structure(Cell(5, 6, 7, 90, 90, 90), group, [Atom("Fe1", "Fe", [0.1, 0.2, 0.3], 0.01)])
    with pytest.raises(ValueError, match="commensurate"):
        write_pcr([Phase("a", st)], tmp_path / "a", "test")
    assert not (tmp_path / "a.pcr").exists()
