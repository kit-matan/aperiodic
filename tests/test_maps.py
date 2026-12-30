"""Fourier maps against cctbx, direct sums, exact identities and structures that are known."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate, write_free
from aperiodic.fourier import Map, crystal_amplitudes, powder_amplitudes, write_map
from aperiodic.geometry import displacement
from aperiodic.pattern import InPattern, Pattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import dump
from aperiodic.refine import Refinement, Twin
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup


def molecule(*without):
    atoms = [Atom("S1", "S", [.12, .21, .34], [.02, .015, .022, .002, -.001, .003]),
             Atom("O1", "O", [.31, .27, .29], .02), Atom("C1", "C", [.07, .44, .41], .025)]
    return Structure(Cell(6.1, 7.3, 8.2, 90, 104, 90), SuperspaceGroup.from_symbol("P 21/c"),
                     [a for a in atoms if a.label not in without], "xray", 0.71)


def modulated(radiation="xray"):
    return Structure(
        Cell(5.1, 6.3, 7.7, 90, 103, 90),
        SuperspaceGroup(["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"], (0, 0.2871, 0)),
        [Atom("Fe1", "Fe", [.12, .23, .37], .012, disp=[[[.03, -.02, .02], [.01, .025, -.011]]]),
         Atom("O1", "O", [.41, .62, .14], .015, disp=[[[.02, .01, -.015], [-.008, .014, .01]]])],
        radiation, 0.71)


def measured(st, stol=0.7, mmax=0, noise=0.0, **extra):
    H = generate(st, stol, mmax)
    r = Refinement(st, Reflections.make(H, np.ones(len(H)), np.ones(len(H))), scale=1.7, **extra)
    I = r.calculate()[0]
    sigma = 0.02 * I + 0.002 * I.mean()
    return Reflections.make(H, I + noise * np.random.default_rng(3).normal(0, sigma), sigma)


def test_difference_map_is_that_of_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import crystal, maptbx, miller
    from cctbx.array_family import flex
    st = molecule()
    data = measured(st, noise=1.0)
    A = crystal_amplitudes(Refinement(st, data, scale=1.7))
    m = Map(st, A, "difference")
    shape = m.shape(0.3)
    for a in st.atoms:                      # a density has no anomalous dispersion
        a.dispersion = (0.0, 0.0)
    F = st.structure_factors(A.H)[0]
    sym = crystal.symmetry(unit_cell=st.cell.parameters, space_group_symbol="P 21/c")
    coefficients = miller.array(
        miller.set(sym, flex.miller_index([tuple(map(int, h[:3])) for h in A.H]), False),
        flex.complex_double(list((A.Fo - A.Fc) * F / abs(F))))
    fft = miller.fft_map(maptbx.crystal_gridding(
        sym.unit_cell(), space_group_info=sym.space_group_info(),
        pre_determined_n_real=shape), coefficients)
    fft.apply_volume_scaling()
    want = fft.real_map_unpadded().as_numpy_array()
    assert abs(want).max() > 0.05
    assert np.allclose(m.grid(shape), want, atol=1e-10 * abs(want).max())


def test_a_missing_atom_is_the_highest_difference_peak():
    data = measured(molecule(), noise=1.0)
    model = molecule("O1")
    m = Map(model, crystal_amplitudes(Refinement(model, data, scale=1.7)))
    first, second = m.peaks(2)
    ops = model.group.operations
    d = np.array([op.R3 @ np.array([.31, .27, .29]) + op.v[:3] for op in ops]) - first["x"]
    assert np.linalg.norm((d - np.round(d)) @ model.cell.direct, axis=1).min() < 0.05
    assert first["height"] > 3 * second["height"]


@pytest.mark.parametrize("radiation", ["xray", "neutron", "electron"])
def test_every_way_to_evaluate_a_map_agrees(radiation):
    st = modulated(radiation)
    m = Map(st, crystal_amplitudes(Refinement(st, measured(st, 0.5, 2), scale=1.7)), "observed")
    shape = m.shape(0.4)
    rho = m.grid(shape)
    assert rho.std() == pytest.approx(m.rms, rel=1e-9)
    where = np.random.default_rng(0).integers(0, shape, (40, 4))
    want = rho[tuple(where.T)]
    size = abs(rho).max()
    assert np.allclose(m.at(where / np.array(shape)), want, atol=1e-10 * size)
    # one cell of physical space is the cut x4 = q.x + t
    t, box = 0.37, m.physical(shape, 0.37)
    k = where[:, :3]
    x = k / np.array(shape[:3])
    assert np.allclose(box[tuple(k.T)], m.at(np.column_stack([x, x @ st.q + t])),
                       atol=1e-10 * size)
    a, b = np.array([0, .1, .3]), np.array([.2, .7])
    origin, u, v = np.array([.1, .2, .3, .4]), np.array([1, 0, 0, .5]), np.array([0, 0, 1, 1.])
    points = origin + a[:, None, None] * u + b[None, :, None] * v
    assert np.allclose(m.section(origin, u, v, a, b).ravel(), m.at(points.reshape(-1, 4)),
                       atol=1e-10 * size)
    # and the map has the superspace symmetry
    X = where[:9] / np.array(shape)
    for op in st.group.operations:
        assert np.allclose(m.at(X @ op.R.T + op.v), m.at(X), atol=1e-9 * size)


def test_observed_maxima_follow_the_modulated_atoms():
    st = modulated()
    m = Map(st, crystal_amplitudes(Refinement(st, measured(st, 0.8, 3), scale=1.7)), "observed")
    peaks = m.peaks(2)
    assert [p["atom"] for p in peaks] == ["Fe1", "O1"]
    assert max(p["distance"] for p in peaks) < 0.03


def test_nothing_is_left_of_perfect_data():
    law = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    st = Structure(Cell(5, 5, 9), SuperspaceGroup.from_symbol("P 4/m"), [
        Atom("Fe1", "Fe", [.13, .29, 0], .01, ion="Fe3+", moment=[1, 2, 0]),
        Atom("O1", "O", [0, 0, .2], .012)], "neutron", 1.2)
    extra = dict(extinction=0.4, twin=Twin([law], [0.3]))
    A = crystal_amplitudes(Refinement(st, measured(st, **extra), scale=1.7, **extra))
    assert len(A.H) > 200 and np.allclose(A.Fo, A.Fc, rtol=1e-9)
    assert np.allclose(A.Fc, abs(st.structure_factors(A.H)[0]))


def test_patterson_peaks_are_the_vectors_between_heavy_atoms():
    st = molecule("O1", "C1")
    m = Map(st, crystal_amplitudes(Refinement(st, measured(st), scale=1.7)), "patterson")
    x, y, z = st.atoms[0].x
    # Harker vectors of P 21/c; the first two have twice the weight of the inversion's
    want = np.array([[0, .5 + 2 * y, .5], [2 * x, .5, .5 + 2 * z], [2 * x, 2 * y, 2 * z]])
    want = np.vstack([want, -want, want * [1, -1, 1], want * [-1, 1, -1]])
    for p in m.peaks(3):
        d = want - p["x"]
        assert np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=1).min() < 0.02


def powder(atoms, y=None):
    st = Structure(Cell(5.4312, 5.4312, 5.4312), SuperspaceGroup.from_symbol("F d -3 m:1"),
                   atoms, "neutron", 1.54)
    x = np.arange(10, 140, .05)
    pat = Pattern(x, np.ones(len(x)) if y is None else y, np.ones(len(x)),
                  radiation="neutron", wavelength=1.54,
                  profile={"U": 1e-3, "V": -1e-3, "W": 4e-3}, background=[5.0],
                  phases={"Si": InPattern(scale=1.0)})
    return PowderRefinement([Phase("Si", st, not atoms)], [pat], ["b0"])


def test_powder_map():
    silicon = [Atom("Si1", "Si", [0, 0, 0], 0.006)]
    r = powder(silicon)
    r = powder(silicon, r.calculate()[0])
    A = powder_amplitudes(r, 0, r.phases[0])
    assert np.allclose(A.Fo, A.Fc, rtol=1e-6)
    peak, = Map(r.phases[0].structure, A, "observed").peaks(1)
    assert peak["atom"] == "Si1" and peak["distance"] < 1e-3
    empty = powder([])
    with pytest.raises(ValueError, match="no atoms"):
        powder_amplitudes(empty, 0, empty.phases[0])


@pytest.mark.parametrize("suffix", ["xsf", "ccp4"])
def test_map_files(tmp_path, suffix):
    st = modulated()
    m = Map(st, crystal_amplitudes(Refinement(st, measured(st, 0.4, 1), scale=1.7)), "observed")
    shape, path = m.shape(0.5), tmp_path / f"map.{suffix}"
    write_map(path, m, shape, 0.2)
    want = m.physical(shape, 0.2)
    if suffix == "ccp4":
        gemmi = pytest.importorskip("gemmi")
        got = gemmi.read_ccp4_map(str(path))
        got.setup(0.0)
        assert np.allclose(got.grid.unit_cell.parameters, st.cell.parameters, atol=1e-4)
        assert np.allclose(np.array(got.grid, copy=False), want[:-1, :-1, :-1], atol=1e-5)
        return
    lines = path.read_text().split("\n")
    start = lines.index("  BEGIN_DATAGRID_3D_observed")
    n = [int(v) for v in lines[start + 1].split()]
    assert np.allclose([[float(v) for v in s.split()] for s in lines[start + 3:start + 6]],
                       st.cell.direct, atol=1e-7)
    end = lines.index("  END_DATAGRID_3D")
    values = np.array(" ".join(lines[start + 6:end]).split(), float)
    assert np.allclose(values.reshape(n, order="F"), want, atol=1e-4 * abs(want).max())
    first = lines.index("PRIMCOORD") + 1
    assert int(lines[first].split()[0]) == 8                  # both atoms, four times each
    number, *xyz = lines[first + 1].split()
    u = displacement(st.atoms[0], st.atoms[0].get(), st.q @ st.atoms[0].x + 0.2)[0]
    assert number == "26" and np.allclose(np.array(xyz, float),
                                          (st.atoms[0].x + u) @ st.cell.direct, atol=1e-5)


@pytest.fixture
def project(tmp_path):
    st = modulated()
    write_free(tmp_path / "data.hkl", measured(st, 0.5, 1, noise=1.0))
    dump({"title": "map", "cell": list(st.cell.parameters), "q": st.q.tolist(),
          "symmetry": ["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"], "radiation": "xray",
          "wavelength": 0.71, "cell_esd": [.001, .001, .002, 0, .01, 0],
          "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                     "U": float(a.U[0]), "disp": [{"sin": s.tolist(), "cos": c.tolist()}
                                                  for s, c in a.disp]} for a in st.atoms],
          "data": {"file": "data.hkl", "format": "hklm"},
          "refine": {"fix": ["*.occ"], "scale": 1.7}}, tmp_path / "job.yaml")
    return tmp_path / "job.yaml"


def test_fourier_command(project, capsys):
    pytest.importorskip("matplotlib")
    folder = project.parent
    assert main(["fourier", str(project), "--type", "observed", "--peaks", "2", "--section",
                 "x2,x4", "--at", "Fe1", "--plane", "Fe1", "O1", "0,0,0", "--map",
                 str(folder / "m.xsf")]) == 0
    text = capsys.readouterr().out
    assert "Fe1 at 0.0" in text and "O1 at 0.0" in text
    assert {"job_observed_x2x4.png", "job_observed_plane.png", "m.xsf"} <= {
        p.name for p in folder.iterdir()}


@pytest.mark.parametrize("arguments, message", [
    (["--section", "x1,x5"], "two of x1"), (["--section", "x1,x4", "--at", "Zz"], "no atom"),
    (["--map", "m.txt"], ".xsf"), (["--plane", "Fe1", "Fe1", "O1"], "parallel"),
    (["--stol", "0.001"], "no reflections"), (["--grid", "-1"], "lengths")])
def test_mistakes_are_errors(project, arguments, message, capsys):
    assert main(["fourier", str(project), *arguments]) == 2
    assert message in capsys.readouterr().err
