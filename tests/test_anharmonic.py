"""The Gram-Charlier expansion against split atoms, for which no expansion is needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from aperiodic import anharmonic
from aperiodic.cell import Cell
from aperiodic.commensurate import supercell_indices, superstructure
from aperiodic.data import Reflections
from aperiodic.project import Project, dump, structure_from, write_cif
from aperiodic.refine import Refinement
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

U = [.021, .034, .027, .004, .006, -.005]
CELL = Cell(7.3, 8.1, 9.7, 82, 104, 97)
MONO = Cell(7.3, 8.1, 9.7, 90, 104, 90)
H = np.array([[1, 0, 0], [2, -1, 3], [-3, 4, 1], [0, 5, -2], [4, 3, -5], [-6, 1, 4]])
SIZES = {3: 10, 4: 25, 5: 46, 6: 74}


def split(seed, n, size):
    """Displacements d and weights w (some negative) without a first or a second moment, so that
    the higher moments are the coefficients: sum w exp(2 pi i h.d) = 1 + sum (2 pi i)^n/n! <d^n>."""
    d = np.random.default_rng(seed).normal(0, size, (n, 3))
    rows = [np.ones(n), *d.T / size,
            *(d[:, i] * d[:, j] / size**2 for i, j in anharmonic.components(2))]
    return d, np.linalg.lstsq(np.array(rows), np.eye(10)[0], rcond=None)[0]


def coefficients(d, w, order):
    return np.concatenate([[10.0**n * np.sum(w * np.prod(d[:, c], axis=1))
                            for c in anharmonic.components(n)] for n in range(3, order + 1)])


def crystal(atoms, cell=MONO, group=None, radiation="xray"):
    return Structure(cell, group or SuperspaceGroup(["-x,y+1/2,-z+1/2"]), atoms,
                     radiation, .71)


@pytest.mark.parametrize("order", SIZES)
def test_split_atoms(order):
    """In a group with an axis, so that the tensors have to turn. What is left out is of the
    next order, and falls by that power when the displacements are halved."""
    x, left = np.array([.12, .31, .27]), []
    for size in (.008, .004):
        d, w = split(1, 14, size)
        c = coefficients(d, w, order)
        assert len(c) == SIZES[order]
        parts = crystal([Atom(f"Ag{k}", "Ag", x + v, U, occ) for k, (v, occ) in
                         enumerate(zip(d, w))])
        one = crystal([Atom("Ag1", "Ag", x, U, anharmonic=c)])
        plain = crystal([Atom("Ag1", "Ag", x, U)])
        want = parts.structure_factors(H)[0]
        left.append(abs(one.structure_factors(H)[0] - want).max())
        assert left[-1] < .3 * abs(plain.structure_factors(H)[0] - want).max()
    assert left[0] / left[1] == pytest.approx(2 ** (order + 1), rel=.35)


def test_the_density_is_the_transform_of_the_factor():
    st = crystal([Atom("Ag1", "Ag", [.1, .2, .3], U,
                       anharmonic=np.random.default_rng(3).normal(0, 1, 74) * np.repeat(
                           [2e-3, 4e-4, 7e-5, 1e-5], [10, 15, 21, 28]))], CELL)
    a, rec = st.atoms[0], CELL.reciprocal_lengths
    S = np.array([[a.U[0], a.U[3], a.U[4]], [a.U[3], a.U[1], a.U[5]], [a.U[4], a.U[5], a.U[2]]])
    S = S * np.outer(rec, rec)
    axis = np.linspace(-8, 8, 49)
    z = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    p, L = anharmonic.density(z, S, a.anharmonic)
    p = p * np.exp(-.5 * (z**2).sum(1)) * ((axis[1] - axis[0]) / np.sqrt(2 * np.pi)) ** 3
    assert p.sum() == pytest.approx(1)
    for h in H:
        want = np.exp(-2 * np.pi**2 * h @ S @ h) * (1 + anharmonic.terms(h[None], 74)[0]
                                                    @ a.anharmonic)
        assert abs(p @ np.exp(2j * np.pi * z @ L.T @ h) - want) < 1e-9
    assert 0 < st.negative_share(0) < .5
    a.anharmonic = a.anharmonic * 0
    assert st.negative_share(0) == 0


# Free components of C and D: the invariants of a polar tensor in the point group of the site
@pytest.mark.parametrize("symbol, x, cell, third, fourth", [
    ("P 1", (.1, .2, .3), CELL, 10, 15),
    ("P -1", (0, 0, 0), CELL, 0, 15),
    ("P 1 2 1", (0, .2, 0), MONO, 4, 9),
    ("P 1 m 1", (.1, 0, .3), MONO, 6, 9),
    ("P 2 2 2", (0, 0, 0), Cell(5, 6, 7, 90, 90, 90), 1, 6),
    ("P 3", (0, 0, .1), Cell(7, 7, 8, 90, 90, 120), 4, 5),
    ("P 4 m m", (0, 0, .1), Cell(6, 6, 8, 90, 90, 90), 2, 4),
    ("P 2 3", (0, 0, 0), Cell(6, 6, 6, 90, 90, 90), 1, 2),
    ("P m -3 m", (0, 0, 0), Cell(6, 6, 6, 90, 90, 90), 0, 2)])
def test_site_symmetry(symbol, x, cell, third, fourth):
    st = Structure(cell, SuperspaceGroup.from_symbol(symbol), [
        Atom("Ag1", "Ag", x, U, anharmonic=np.random.default_rng(2).normal(0, .005, 25))])
    P = st.site_projector(0)[10:, 10:]
    assert np.linalg.matrix_rank(P[:10, :10], tol=1e-6) == third
    assert np.linalg.matrix_rank(P[10:, 10:], tol=1e-6) == fourth
    # and what is left has the symmetry: equivalent reflections stay equivalent
    F = abs(st.structure_factors(H)[0])
    for op in st.group.operations:
        assert np.allclose(abs(st.structure_factors(H @ op.R3)[0]), F)


def modulated(locked=False, radiation="xray"):
    rng = np.random.default_rng(7)
    group = SuperspaceGroup(["-x1,x2+1/2,-x3,-x4+1/4"], (1 / 3, 0, .5) if locked else
                            (.317, 0, .5), *([.13] if locked else []))
    spin = dict(ion="Ag2", moment=[1, .5, -2]) if radiation == "neutron" else {}
    return crystal([
        Atom("Ag1", "Ag", [.11, .07, .23], U, disp=rng.normal(0, .01, (2, 2, 3)),
             U_mod=rng.normal(0, .001, (1, 2, 6)), occ_mod=[[.1, .05]],
             anharmonic=rng.normal(0, .004, 25), **{**spin, **({"ion": "Fe3"} if spin else {})}),
        Atom("S1", "S", [.61, .17, .07], U, crenel=(.32, .45), disp=rng.normal(0, .01, (1, 2, 3)),
             legendre=True, anharmonic=rng.normal(0, .004, 10))], MONO, group, radiation)


HM = np.hstack([H, [[0], [1], [-1], [2], [0], [-2]]])


@pytest.mark.parametrize("radiation", ["xray", "neutron"])
@pytest.mark.parametrize("locked", [False, True])
def test_derivatives(locked, radiation):
    st = modulated(locked, radiation)
    p, grad = st.get(), st.intensity(HM, True)[1]
    size = abs(grad).max()
    for k, name in enumerate(st.names):
        if locked and name.endswith((".x40", ".delta")):
            continue                                     # held: a few points do not tell them
        e = np.zeros(len(p))
        e[k] = 1e-5
        value = []
        for s in (1, -1):
            for a, n in zip(st.atoms, (0, len(st.atoms[0].names))):
                a.set((p + s * e)[n:n + len(a.names)])   # without the site average
            value.append(st.intensity(HM)[0])
        assert np.allclose((value[0] - value[1]) / 2e-5, grad[:, k], atol=2e-6 * size), name


def test_commensurate_is_its_supercell():
    st = modulated(True)
    plain = superstructure(st)
    assert all(len(a.anharmonic) for a in plain.atoms)
    want = plain.intensity(supercell_indices(st, HM))[0]
    assert np.allclose(st.intensity(HM)[0] * st.group.period**2, want, rtol=1e-9)


DOC = {"cell": [7.3, 8.1, 9.7, 90, 104, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
       "radiation": "xray", "wavelength": .71073,
       "atoms": [{"label": "Ag1", "element": "Ag", "x": [.12, .31, .27], "U": U,
                  "anharmonic": {"C": [.01, .02, -.015, .01, .012, -.02, .03, .01, -.02, .015]}},
                 {"label": "S1", "element": "S", "x": [.41, .62, .14], "U": .02}]}


def test_refinement_finds_the_tensor(tmp_path):
    truth, rng = structure_from(DOC), np.random.default_rng(5)
    h = np.array([v for v in np.ndindex(11, 11, 21) if any(v)]) - [0, 0, 10]
    h = np.unique(truth.group.representative(np.pad(h, ((0, 0), (0, 1))))[:, :3], axis=0)
    h = h[(truth.cell.stol(h) < .7) & ~truth.absent(np.pad(h, ((0, 0), (0, 1)))) & h.any(1)]
    I = truth.intensity(h)[0]
    sigma = .01 * I + .001 * I.mean()
    data = Reflections(np.pad(h, ((0, 0), (0, 1))).astype(int), rng.normal(I, sigma), sigma,
                       np.ones(len(h), int))
    st = structure_from(DOC)
    st.atoms[0].anharmonic = np.zeros(10)
    r = Refinement(st, data, scale=1.0)
    result = r.refine()
    assert .85 < result.goof < 1.15
    want = DOC["atoms"][0]["anharmonic"]["C"]
    pull = [(result.values[f"Ag1.{n}"] - c) / result.esds[f"Ag1.{n}"]
            for n, c in zip(anharmonic.NAMES, want)]
    assert max(map(abs, pull)) < 3.5
    assert max(result.esds[f"Ag1.{n}"] for n in anharmonic.NAMES[:10]) < .003

    write_cif(tmp_path / "a.cif", st, result)                # the CIF has them without 10^3
    lines = (tmp_path / "a.cif").read_text().splitlines()
    row = lines[lines.index("_atom_site_anharm_GC_C_333") + 1].split()
    assert row[0] == "Ag1" and len(row) == 11
    assert float(row[1].split("(")[0]) == pytest.approx(result.values["Ag1.C111"] / 1000, rel=.1)


def test_project_file(tmp_path):
    atom = {**DOC["atoms"][0], "anharmonic": {"C": list(np.arange(10) / 100.0),
                                              "D": list(np.arange(15) / 50.0)}}
    st = structure_from({**DOC, "atoms": [atom]})
    assert np.allclose(st.atoms[0].anharmonic, [*np.arange(10) / 100, *np.arange(15) / 50])
    path = tmp_path / "a.yaml"
    dump(Project({**DOC, "atoms": [atom]}).updated(
        SimpleNamespace(extra={"scale": 1.0}, twin=None, batches={}, local=())), path)
    again = Project.load(path).doc["atoms"][0]["anharmonic"]
    assert again == atom["anharmonic"]


@pytest.mark.parametrize("change, message", [
    ({"anharmonic": {"D": [0] * 15}}, "those before it"),
    ({"anharmonic": {"C": [0] * 9}}, "C needs 10 numbers"),
    ({"anharmonic": {"G": [0]}}, "unknown key"),
    ({"U": .02}, "anisotropic U")])
def test_refusals(change, message):
    with pytest.raises(ValueError, match=message):
        structure_from({**DOC, "atoms": [{**DOC["atoms"][0], **change}]})
