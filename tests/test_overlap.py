"""Data that say what each spot of a twin is made of (HKLF 5), and their import."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.commensurate import superstructure
from aperiodic.data import (Components, Reflections, generate, merge, read_free, read_shelx,
                            transform, write_free)
from aperiodic.jana import convert
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import Project, dump, structure_from
from aperiodic.refine import Refinement, Twin
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_jana import FE, P21C, atom, crystal, numbers, reflections, write

SCALE, SECOND = 1.3, 0.3


def crystal_of(d=0.0):
    group = SuperspaceGroup(["-x1,x2+1/2,-x3+1/2", "-x1,-x2,-x3"])
    return Structure(Cell(5.1, 6.3, 7.7, 90, 103, 90), group, [
        Atom("Fe1", "Fe", [.13 + d, .29 - d, .08], [.01, .012, .015, .001, .002, 0]),
        Atom("O1", "O", [.41, .62 + d, .14 - d], .02)], "xray", .71073)


def spots(st, smax=.6):
    """Lines of a HKLF 5 file for a twin by a twofold axis along a: with l = 3n the two lattices
    share a spot, the others are measured on their own, some for each domain."""
    H = generate(st, smax).astype(int)[:, :3]
    F2 = st.intensity(H)[0]
    lines = []
    for k, (h, f) in enumerate(zip(H, F2)):
        if h[2] % 3 == 0:
            other = h * [1, -1, -1] + [h[2] // 3, 0, 0]
            I = SCALE**2 * ((1 - SECOND) * f + SECOND * st.intensity(other[None])[0][0])
            lines += [(*other, I, -2), (*h, I, 1)]
        else:
            n = 1 + k % 2
            lines.append((*h, SCALE**2 * (SECOND if n == 2 else 1 - SECOND) * f, n))
    return np.array(lines)


def shelx_file(path, lines, sigma):
    path.write_text("".join("%4d%4d%4d%8.2f%8.2f%4d\n" % (*r[:4], s, r[4])
                            for r, s in zip(lines, sigma)) + "   0   0   0    0.00    0.00   0\n")


def test_refinement_recovers_the_twin(tmp_path):
    truth, lines = crystal_of(), spots(crystal_of())
    lines[:, 3] *= 9999 / lines[:, 3].max()
    factor = np.sqrt(9999 / spots(truth)[:, 3].max())
    sigma = .02 * lines[:, 3] + 3
    noise = np.random.default_rng(3).normal(size=len(lines))
    for k in range(len(lines) - 1):                     # the lines of a spot repeat its intensity
        if lines[k, 4] < 0:
            noise[k] = noise[k + 1]
    lines[:, 3] += sigma * noise
    shelx_file(tmp_path / "a.hkl", lines, sigma)
    data = read_shelx(tmp_path / "a.hkl", overlapped=True)
    assert len(data) == (lines[:, 4] > 0).sum() < len(lines)
    r = Refinement(crystal_of(.004), data, scale=SCALE * factor * .9, twin=Twin(None, [.45]),
                   fix=["*.occ"])
    res = r.refine()
    assert res.converged and .8 < res.goof < 1.2
    assert res.values["twin2"] == pytest.approx(SECOND, abs=.01)
    assert res.values["scale"] == pytest.approx(SCALE * factor, rel=.01)
    for k, a in enumerate(truth.atoms):
        for c, x in zip("xyz", a.x):
            name = f"{a.label}.{c}"
            assert abs(res.values[name] - x) < 4 * res.esds[name]


def test_derivatives():
    st = crystal_of(.003)
    lines = spots(crystal_of(), .4)
    data = Reflections.overlapped(lines[:, :3], lines[:, 3], np.ones(len(lines)), lines[:, 4])
    r = Refinement(st, data, scale=1.1, twin=Twin(None, [.4]), extinction=.2)
    J, p = r.calculate(True)[1], r.get()
    for k, name in enumerate(r.names):
        out = []
        for h in (1e-6, -1e-6):
            r.set(p + h * (np.arange(len(p)) == k))
            out.append(r.calculate()[0])
        assert np.allclose((out[0] - out[1]) / 2e-6, J[:, k], rtol=1e-4,
                           atol=1e-6 * abs(J).max()), name


def test_written_and_read_again(tmp_path):
    lines = spots(crystal_of(), .4)
    data = Reflections.overlapped(lines[:, :3], lines[:, 3], np.ones(len(lines)), lines[:, 4])
    write_free(tmp_path / "a.hkl", data)
    again = read_free(tmp_path / "a.hkl", 4, overlapped=True)
    assert (again.H == data.H).all() and np.allclose(again.I, data.I, atol=1e-5)
    assert (np.c_[again.components.spot, again.components.domain, again.components.H]
            == np.c_[data.components.spot, data.components.domain, data.components.H]).all()
    assert isinstance(data[5:9].components, Components) and data[5:9].components.spot.max() == 3
    turned = transform(data, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert (turned.components.H[:, :3] == data.components.H[:, [1, 2, 0]]).all()


def test_merging_needs_the_same_domains():
    group = SuperspaceGroup(["-x1,x2,-x3"])
    H = [[1, 2, 3], [1, -2, 0],         # 1 2 3 of the first with 1 -2 0 of the second domain
         [-1, 2, -3], [1, 2, 0],        # equivalent, component by component
         [1, 2, 3],                     # the first domain on its own
         [1, 2, 3], [1, 2, 0]]          # again, the lines the other way round
    n = [-1, 2, -1, 2, 1, -1, 2]
    data = Reflections.overlapped(H, [10, 10, 14, 14, 7, 12, 12], np.ones(7), n)
    out, _ = merge(data, group)
    assert len(out) == 2 and sorted(out.I) == [7, 12]
    assert len(out.components.spot) == 3


@pytest.mark.parametrize("numbers_, message", [([1, -1], "not complete"), ([0, 1], "from 1")])
def test_broken_files_are_refused(numbers_, message):
    with pytest.raises(ValueError, match=message):
        Reflections.overlapped([[1, 0, 0], [0, 1, 0]], [1, 1], [1, 1], numbers_)


def test_shelx_job(tmp_path):
    lines = spots(crystal_of())
    f = 9999 / lines[:, 3].max()
    lines[:, 3] *= f
    turned = lines.copy()
    turned[:, :3] = lines[:, [1, 2, 0]]                 # HKLF 5 with a matrix that turns it back
    shelx_file(tmp_path / "a.hkl", turned, .01 * lines[:, 3] + .1)
    (tmp_path / "a.ins").write_text(f"""TITL t
CELL 0.71073 5.1 6.3 7.7 90 103 90
LATT 1
SYMM -X, 0.5+Y, 0.5-Z
SFAC Fe O
UNIT 4 4
BASF {SECOND}
FVAR {SCALE * f**.5:.6f}
Fe1 1 0.13 0.29 0.08 11.0 0.01 0.012 0.015 0 0.002 0.001
O1 2 0.41 0.62 0.14 11.0 0.02
HKLF 5 1 0 0 1 1 0 0 0 1 0
END
""")
    out = tmp_path / "a.yaml"
    assert main(["import-shelx", str(tmp_path / "a.ins"), str(tmp_path / "a.hkl"), str(out)]) == 0
    project = Project.load(out)
    assert project.doc["refine"]["twin"] == {"fractions": [SECOND]}
    r = project.refinement(project.reflections()[0])
    assert r.statistics(r.calculate()[0])["R1"] < 1e-3
    text = (tmp_path / "a.ins").read_text()
    (tmp_path / "a.ins").write_text(text.replace("HKLF 5 1", "HKLF 4 1"))
    assert main(["import-shelx", str(tmp_path / "a.ins"), str(tmp_path / "a.hkl"), str(out)]) == 0
    doc = Project.load(out).doc["refine"]
    assert doc["batches"] == {2: SECOND} and "twin" not in doc      # BASF now scales the batches


def test_jana_job(tmp_path):
    truth = structure_from({
        "cell": [5.1, 6.3, 7.7, 90, 103, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
        "radiation": "xray", "wavelength": .71073,
        "atoms": [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": FE},
                  {"label": "O1", "element": "O", "x": [.41, .62, .14], "U": .02}]})
    lines = spots(truth)
    m50 = [*P21C, "twin 2", "1 0 0", "0 -1 0", "0 0 -1"]
    base = write(tmp_path, m50, crystal((SCALE, 0, 0, 0, 0, SECOND)),
                 reflections(lines[:, :3].astype(int), lines[:, 3], .01 * lines[:, 3] + 1,
                             lines[:, 4].astype(int), "hklf5 1"))
    doc, _ = convert(base, tmp_path / "out.yaml")
    assert doc["data"]["format"] == "hkl5" and doc["refine"]["twin"] == {"fractions": [SECOND]}
    project = Project.load(tmp_path / "out.yaml")
    r = project.refinement(project.reflections()[0])
    assert len(r.y) == (lines[:, 4] > 0).sum() and r.statistics(r.calculate()[0])["R1"] < 1e-4


WAVE = [.012, -.02, .006, .004, .009, -.011]


def modulated_job(folder, q, *extra, data=None, refine=()):
    m50 = ["cell 5.1 6.3 7.7 90 103 90", "ndim 4 ncomp 1", f"qi {q}", "lattice P",
           "symmetry x1 x2 x3 x4", "symmetry -x1 x2 -x3+1/2 x4", "atom Fe atradius 1.24", *extra]
    m40 = ["    1    0    0    0", *numbers([1, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
           *atom("Fe1", 1, 2, 1, (.12, .23, .37), FE, "0111111111", "0  0  1  0"),
           *numbers(WAVE, "111111"), *numbers([0], "0")]
    return write(folder, m50, m40, data, refine=refine)


def test_jana_commensurate(tmp_path):
    matrix = ["commen 1 0 0", "commen 0 3 0", "commen 0 0 1", "tzero .125"]
    base = modulated_job(tmp_path, "0 0.333333 0", *matrix)
    convert(base, tmp_path / "out.yaml")
    st = Project.load(tmp_path / "out.yaml").structure
    assert st.group.period == 3 and st.group.t0 == .125
    plain = superstructure(st)
    assert np.allclose(plain.cell.parameters, [5.1, 18.9, 7.7, 90, 103, 90])
    # the atom of the cell at 0 n 0 is displaced by the wave at t = t0 + q.(x + n)
    want = []
    for n in range(3):
        phase = 2 * np.pi * (.125 + (.23 + n) / 3)
        x = np.array([.12, .23, .37]) + np.array(WAVE[:3]) * np.sin(phase) \
            + np.array(WAVE[3:]) * np.cos(phase)
        want.append((x + [0, n, 0]) / [1, 3, 1])
    found = [op.R3 @ a.x + op.v[:3] for a in plain.atoms for op in plain.group.operations]
    for x in want:
        assert min(abs((x - y + .5) % 1 - .5).max() for y in found) < 1e-6


def test_jana_commensurate_powder(tmp_path):
    """Imported, and refined back from a displaced start to the pattern of its supercell."""
    x = np.arange(8, 60, .04)
    m90 = ["datblock Block1", "radtype 1 dattype 2 lambda 1.5", "end", "Data Block1",
           *(f"{v:11.4f}{100:10.4f}{10:9.4f}" for v in x)]
    m41 = ["bckgtype 1 bckgnum 1 asymm 0", "proffun 2", "end", "*" * 79,
           "# Shift parameters - zero,sycos,sysin", *numbers([0, 0, 0], "000"),
           "# Background parameters", *numbers([100], "1"),
           "# Cell parameters - a,b,c,alpha,beta,gamma",
           " 5.100000 6.300000 7.700000 90.00000 103.0000 90.00000      000000",
           "# Modulation vector - q(1),q(2),q(3)", *numbers([0, .333333, 0], "010"),
           "# Lorentzian parameters - LX,LXe,LY,LYe", *numbers([10, 0, 5, 0], "0000"),
           "-" * 20 + "   s.u. block   " + "-" * 20]
    base = modulated_job(tmp_path, "0 0.333333 0", "commen 1 3 1", "tzero .125", data=m90)
    base.with_suffix(".m41").write_text("\n".join(m41) + "\n")
    doc, _ = convert(base, tmp_path / "out.yaml")
    phase, = doc["phases"]
    assert phase["commensurate"]["t0"] == .125 and "mmax" not in phase
    assert ":q" not in str(doc["refine"])
    project = Project.load(tmp_path / "out.yaml")
    st, pat = project.phases[0].structure, project.patterns()[0]
    plain = Phase(phase["name"], superstructure(st))
    own = pat.phases[phase["name"]]
    own.scale = 2 / 9
    pat.y = PowderRefinement([plain], [pat], []).calculate()[0]
    own.scale = 2
    before = st.atoms[0].disp.copy()
    st.atoms[0].disp = before + .004
    st.atoms[0].x = st.atoms[0].x + [.003, 0, -.004]
    result = PowderRefinement(project.phases, [pat], [f"{phase['name']}:Fe1.[xyz]*"]).refine()
    assert result.Rwp < 1e-9 and np.allclose(st.atoms[0].disp, before, atol=1e-4)
    assert np.allclose(st.q, [0, 1 / 3, 0], atol=1e-12)


def test_jana_satellites_that_coincide(tmp_path):
    """Jana's `overlap`: with q = b*/4 the satellites m and m - 4 are one spot."""
    st = Structure(Cell(5.1, 6.3, 7.7, 90, 103, 90),
                   SuperspaceGroup(["-x1,x2,-x3+1/2,x4"], [0, .25, 0]),
                   [Atom("Fe1", "Fe", [.12, .23, .37], FE,
                         disp=[[WAVE[:3], WAVE[3:]]])], "xray", .71073)
    H = generate(st, .4, 2).astype(int)
    H = H[H[:, 3] > -2]
    near = [H + [[0, -k, 0, 4 * k]] for k in (-1, 0, 1)]
    I = sum(st.intensity(K)[0] * (abs(K[:, 3]) <= 3) for K in near)     # up to the order given
    data = reflections(H, I, .01 * I + 1)
    base = modulated_job(tmp_path, "0 0.25 0", data=data, refine=["overlap 3 overdiff 0.5"])
    doc, notes = convert(base, tmp_path / "out.yaml")
    assert doc["data"]["format"] == "hklm5" and not any("overlap" in n for n in notes)
    project = Project.load(tmp_path / "out.yaml")
    r = project.refinement(project.reflections()[0])
    assert len(r.y) == len(H) and (r.data.H == H).all()
    assert r.statistics(r.calculate()[0])["R1"] < 1e-3
    alone = st.intensity(H)[0]
    assert abs(alone / I - 1).max() > .01               # it matters


def test_jana_overlap_within_an_angle(tmp_path):
    """q = 0.2433 b*: h k l m and h k+1 l m-4 are 0.0268 b*, or 0.17 degrees, apart."""
    H = np.array([[1, 0, 0, 1], [0, 1, 1, 0]])
    for angle, together in ((.05, False), (.1, True)):
        base = modulated_job(tmp_path, "0 0.2433 0", data=reflections(H, [1, 2], [1, 1]),
                             refine=[f"overlap 4 overdiff {angle}"])
        doc, notes = convert(base, tmp_path / "out.yaml")
        assert not any("overlap" in n for n in notes)
        assert doc["data"]["format"] == ("hklm5" if together else "hklm")
    data = Project.load(tmp_path / "out.yaml").reflections()[0]
    assert data.components.H.tolist() == [[1, 1, 0, -3], [1, 0, 0, 1],
                                          [0, 2, 1, -4], [0, 0, 1, 4], [0, 1, 1, 0]]


def test_the_commands(tmp_path, capsys):
    """A commensurate structure whose twin spots are listed one by one."""
    gemmi = pytest.importorskip("gemmi")
    base = modulated_job(tmp_path, "0 0.333333 0", "commen 1 0 0", "commen 0 3 0", "commen 0 0 1",
                         "tzero .125")
    doc, _ = convert(base, tmp_path / "start.yaml")
    st = Project.load(tmp_path / "start.yaml").structure
    H = np.array([h for h in np.ndindex(6, 6, 6, 3)]) - [0, 0, 3, 1]
    H = H[(st.cell.stol(H @ np.vstack([np.eye(3), st.q])) < .5) & H[:, :3].any(axis=1)]
    other = H * [1, -1, -1, 1]
    F2, G2 = st.intensity(H)[0], st.intensity(other)[0]
    I = .7 * F2 + .3 * G2
    measured = np.c_[I, .01 * I + .1, np.ones(len(H))]
    rows = np.stack([np.c_[other, measured * [1, 1, -2]], np.c_[H, measured]], 1)
    np.savetxt(tmp_path / "d.hkl", rows.reshape(-1, 7), fmt="%d %d %d %d %.5f %.5f %d")
    doc["data"] = {"file": "d.hkl", "format": "hklm5"}
    doc["refine"]["twin"] = {"fractions": [.35]}
    doc["atoms"][0]["x"][0] += .003
    dump(doc, tmp_path / "a.yaml")
    assert main(["check", str(tmp_path / "a.yaml")]) == 0
    assert "supercell" in capsys.readouterr().out
    assert main(["refine", str(tmp_path / "a.yaml")]) == 0
    refined = Project.load(tmp_path / "a_refined.yaml")
    assert refined.structure.group.t0 == .125
    assert np.allclose(refined.structure.atoms[0].x, [.12, .23, .37], atol=1e-3)
    assert refined.doc["refine"]["twin"]["fractions"] == pytest.approx([.3], abs=.01)
    block = gemmi.cif.read(str(tmp_path / "a_refined.cif")).sole_block()
    assert float(block.find_value("_cell_commen_t_section_1")) == .125
    assert [[int(block.find_value(f"_cell_commen_supercell_matrix_{i}_{j}")) for j in (1, 2, 3)]
            for i in (1, 2, 3)] == [[1, 0, 0], [0, 3, 0], [0, 0, 1]]
    capsys.readouterr()
    assert main(["fourier", str(tmp_path / "a_refined.yaml")]) == 0
    assert main(["distances", str(tmp_path / "a_refined.yaml")]) == 0
