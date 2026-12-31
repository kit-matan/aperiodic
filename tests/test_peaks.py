"""Cells and modulation vectors from peak lists, against crystals made here."""
import struct

import numpy as np
import pytest
import yaml

from aperiodic import peaks
from aperiodic.__main__ import main
from aperiodic.project import PowderProject, dump


def orientation(cell, seed=0):
    from scipy.spatial.transform import Rotation
    import gemmi
    B = np.array(gemmi.UnitCell(*cell).frac.mat).T
    return Rotation.random(random_state=seed).as_matrix() @ B


def crystal(cell, vectors=(), letter="P", reach=.9, error=4e-4, junk=.03, seed=1):
    """Peaks of a cell with first-order satellites, weaker than the main reflections."""
    rng = np.random.default_rng(seed)
    UB = orientation(cell, seed)
    n = np.array([int(reach * a) + 1 for a in cell[:3]])
    hkl = np.array(list(np.ndindex(*(2 * n + 1)))) - n
    hkl = hkl[peaks._allowed(hkl, letter)]
    sets = [(hkl, 1000)]
    for q in vectors:
        sets += [(hkl + s * np.array(q), 80) for s in (1, -1)]
    x = np.concatenate([h @ UB.T for h, _ in sets])
    I = np.concatenate([np.full(len(h), strong) for h, strong in sets]) * rng.exponential(size=len(x))
    r = np.linalg.norm(x, axis=1)
    seen = (r < reach) & (r > .02) & (I > 8)
    x, I = x[seen], I[seen]
    extra = rng.uniform(-reach / 2, reach / 2, (int(junk * len(x)), 3))
    x = np.r_[x + rng.normal(0, error, x.shape), extra]
    return x, np.r_[I, np.full(len(extra), 20.0)], UB


CELLS = [((5.4, 7.1, 9.3, 90, 90, 90), "P", "oP"), ((12.1, 6.3, 8.8, 90, 112.4, 90), "C", "mC"),
         ((9.7, 9.7, 9.7, 90, 90, 90), "F", "cF"), ((7.2, 7.2, 15.1, 90, 90, 120), "P", "hP"),
         ((6.1, 7.9, 9.4, 81, 98, 107), "P", "aP"), ((25.3, 8.1, 30.2, 90, 90, 90), "P", "oP")]


@pytest.mark.parametrize("cell, letter, lattice", CELLS)
def test_the_cell_is_found(cell, letter, lattice):
    x, I, UB = crystal(cell, letter=letter, reach=.6)
    found, name, _ = peaks.conventional(peaks.find_cell(x, I))
    assert name == lattice
    volume = 1 / abs(np.linalg.det(found))
    assert volume == pytest.approx(1 / abs(np.linalg.det(UB)), rel=.01)
    if lattice[0] in "oc":
        assert sorted(peaks.cell_of(found)[:3]) == pytest.approx(sorted(cell[:3]), rel=.003)


def test_satellites_do_not_hide_the_cell():
    x, I, _ = crystal((5.4, 7.1, 9.3, 90, 90, 90), [(0, 0, .383)])
    found, name, _ = peaks.conventional(peaks.find_cell(x, I))
    assert name == "oP"
    assert sorted(peaks.cell_of(found)[:3]) == pytest.approx([5.4, 7.1, 9.3], rel=.003)


def test_peaks_on_no_lattice_do_not_shrink_the_cell_for_ever():
    """All peaks lie on a cell that is small enough: dividing it has to end. A wrong axis of
    rotation gives such peaks."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    x *= (rng.uniform(.02, 1, 400)**(1 / 3) / np.linalg.norm(x, axis=1))[:, None]
    A = peaks._reduced(peaks._undivided(np.diag([7., 9, 11]), x, np.ones(400), 2.0))
    assert np.linalg.norm(A, axis=1).min() >= 2


@pytest.mark.parametrize("vectors", [[(0, 0, .383)], [(.271, 0, .5)], [(0, .3755, 0), (.31, 0, .47)],
                                     [(1 / 3, 1 / 3, .212)]])
def test_the_vectors_are_found(vectors):
    cell = (7.2, 7.2, 9.3, 90, 90, 120) if len(vectors) == 1 and vectors[0][0] == 1 / 3 \
        else (6.4, 7.1, 9.3, 90, 90, 90)
    x, I, UB = crystal(cell, vectors)
    _, found, n, ok = peaks.find_q(x, UB, I)
    assert len(found) == len(vectors)
    rotations = peaks.lattice_rotations(UB)
    for q in vectors:
        images = [s * (R @ q) for R in rotations for s in (1, -1)]
        miss = min(abs((d := v.q - i) - np.rint(d)).max() for v in found for i in images)
        assert miss < 1e-3
    assert ok.mean() > .95


def test_nothing_is_made_up():
    x, I, UB = crystal((6.4, 7.1, 9.3, 90, 90, 90), junk=.2)
    _, found, _, ok = peaks.find_q(x, UB, I)
    assert found == []
    assert ok.mean() == pytest.approx(1 / 1.2, abs=.01)


def test_the_centring_picks_between_vectors():
    """(0,0.3,0) and (1,0.3,0) differ on a C-centred cell."""
    for q in ((0, .3, 0), (1, .3, 0)):
        x, I, UB = crystal((12.1, 6.3, 8.8, 90, 112.4, 90), [q], "C")
        _, (v,), n, ok = peaks.find_q(x, UB, I)
        hkl = n[ok][:, :3]
        assert peaks._allowed(hkl, "C").all()
        d = v.q - q if v.q[1] * q[1] > 0 else v.q + q
        assert abs(d - np.rint(d)).max() < 1e-3
        assert peaks._allowed(np.rint(d)[None].astype(int), "C").all()


def test_the_refined_vector_has_honest_errors():
    q = np.array([.0, .0, .383])
    pulls = []
    for seed in range(12):
        x, I, UB = crystal((5.4, 7.1, 9.3, 90, 90, 90), [q], junk=0, seed=seed)
        _, v, s, *_ = peaks.refine(x, UB, [q + .004], [1])
        pulls.append((v[0] - q) / s[0])
    assert .6 < np.std(pulls) < 1.5


def test_symmetry_settles_a_vector():
    rotations = peaks.lattice_rotations(orientation((14.2, 6.7, 10.1, 90, 127.6, 90)))
    assert len(rotations) == 2
    q, fixed = peaks.settle([.0014, .3755, -.0005], [3e-5] * 3, rotations)
    assert fixed == [0, 2] and q.tolist() == [0, .3755, 0]
    q, fixed = peaks.settle([.3067, -.0007, .5084], [1e-4] * 3, rotations)
    assert fixed == [1] and q == pytest.approx([.3067, 0, .5084])
    q, fixed = peaks.settle([.31, .12, .4], [1e-4] * 3, rotations)
    assert fixed == [] and q == pytest.approx([.31, .12, .4])


def tabbin(path, x, I, UB, lam):
    """A table laid out as CrysAlis' own (see peaks._tabbin)."""
    with open(path, "wb") as f:
        f.write(b"*?\x02\x00".ljust(peaks.HEAD, b"\0"))
        for v, i in zip(x * lam, I):
            f.write(struct.pack("<4di", *v, np.linalg.norm(v), int(i)).ljust(peaks.RECORD, b"\0"))
        f.write((UB * lam).astype("<f8").tobytes() + bytes(500))


def test_tables_are_read(tmp_path):
    x, I, UB = crystal((5.4, 7.1, 9.3, 90, 90, 90), reach=.5)
    tabbin(tmp_path / "p.tabbin", x, I, UB, .71073)
    p = peaks.read(tmp_path / "p.tabbin", .71073)
    assert np.allclose(p.x, x) and np.allclose(p.I, I.astype(int)) and np.allclose(p.UB, UB)
    with pytest.raises(ValueError, match="wavelength"):
        peaks.read(tmp_path / "p.tabbin")
    np.savetxt(tmp_path / "p.txt", np.c_[x, I], header="x y z I")
    p = peaks.read(tmp_path / "p.txt")
    assert np.allclose(p.x, x) and np.allclose(p.I, I)
    (tmp_path / "e.txt").write_text("nothing here\n")
    with pytest.raises(ValueError, match="no line"):
        peaks.read(tmp_path / "e.txt")


def test_the_command(tmp_path, capsys):
    x, I, UB = crystal((12.1, 6.3, 8.8, 90, 112.4, 90), [(0, .3755, 0), (.31, 0, .47)], "C")
    tabbin(tmp_path / "p.tabbin", x, I, UB, .71073)
    assert main(["index", str(tmp_path / "p.tabbin"), "--wavelength", "Mo", "--plot"]) == 0
    text = capsys.readouterr().out
    assert "lattice mC" in text and "centring C" in text and "q2 =" in text and "q3" not in text
    assert (tmp_path / "p.index.png").stat().st_size > 10_000
    table = np.loadtxt(tmp_path / "p.index.txt")
    head = open(tmp_path / "p.index.txt").readlines()
    cell = [float(v) for v in head[0].split()[2:]]
    q = np.array([[float(v) for v in line.split()[2:]] for line in head[1:3]])
    B = np.array([float(v) for v in head[3].split()[3:]]).reshape(3, 3)
    assert peaks.cell_of(B) == pytest.approx(cell, abs=1e-3)
    assert np.allclose((table[:, :3] + table[:, 3:5] @ q) @ B.T, table[:, 6:], atol=.01)


def lines(cell, k, n, letter="P", seed=0, error=2e-4):
    import gemmi
    F = np.array(gemmi.UnitCell(*cell).frac.mat)
    hkl = np.array(list(np.ndindex(9, 9, 9))) - 4
    hkl = hkl[peaks._allowed(hkl, letter)]
    Q = np.unique(np.round(np.linalg.norm(np.r_[hkl + k, hkl - k] @ F, axis=1), 5))[:2 * n]
    rng = np.random.default_rng(seed)
    return 1 / (np.sort(rng.choice(Q, n, False)) + rng.normal(0, error, n))


@pytest.mark.parametrize("cell, k, letter", [
    ((4.80, 5.75, 4.98, 90, 90.95, 90), (-.209, .5, .454), "P"),
    ((5.2, 5.2, 8.14, 90, 90, 120), (0, 0, .165), "P"),
    ((4.1, 4.1, 4.1, 90, 90, 90), (.5, .5, .5), "F"),
    ((5.3, 5.3, 11.2, 90, 90, 90), (0, 0, 1), "I")])
def test_k_of_a_powder(cell, k, letter):
    d = lines(cell, np.array(k, float), 7, letter)
    merit, found, miss = peaks.find_k(d, cell, centring=letter)[0]
    rotations = peaks.lattice_rotations(orientation(cell))
    assert peaks._same(np.array(k), found, rotations, letter, .006)
    assert merit > 3


def test_the_powder_command(tmp_path, capsys):
    cell = (4.80, 5.75, 4.98, 90, 90.95, 90)
    np.savetxt(tmp_path / "d.txt", lines(cell, np.array([-.209, .5, .454]), 8))
    assert main(["find-k", str(tmp_path / "d.txt"), "--cell", *map(str, cell)]) == 0
    first = capsys.readouterr().out.splitlines()[2].split()
    assert [float(v) for v in first[1:4]] == pytest.approx([-.209, .5, .454], abs=.005)
    with pytest.raises((SystemExit, ValueError)):
        if main(["find-k", str(tmp_path / "d.txt")]):
            raise SystemExit


def test_lines_a_model_leaves_out():
    from types import SimpleNamespace
    x = np.arange(10, 60, .05)
    line = lambda p, h: h * np.exp(-4 * np.log(2) * ((x - p) / .3) ** 2)
    model = 100 + sum(line(p, h) for p, h in ((20, 5000), (28, 900), (41, 3000), (52, 400)))
    rng = np.random.default_rng(3)
    y = rng.poisson(model + line(17.3, 60) + line(33.2, 90)).astype(float)
    pat = SimpleNamespace(x=x, y=y, sigma=np.sqrt(y), background_curve=lambda: np.full(len(x), 100.))
    found, n = peaks.leftover(pat, model)
    assert n in (2, 3) and [p for p, _ in found] == pytest.approx([17.3, 33.2], abs=.05)


def test_reads_a_p4p(tmp_path):
    """Bruker's list, with the columns of a SAINT 8.38 file."""
    UB = np.array([[.0127701, .1165285, -.0084466], [-.1319355, .0111894, -.0037328],
                   [-.0021042, .0056132, .1827900]])
    lines = ["FILEID SAINT        V8.38A        4.00        09/09/19 17:08:30 test",
             "CELL      7.5433    8.5325    5.4638   90.0000   90.0000   90.0000    351.665 ",
             "CELLSD    0.0006    0.0007    0.0003    0.0000    0.0000    0.0000     0.069 ",
             *(f"ORT{k + 1}    " + " ".join(f"{v:.7e}" for v in row) for k, row in enumerate(UB)),
             "SOURCE MO     0.71073   0.70930   0.71359   2.00000   50.00    1.40 ",
             "BRAVAIS Orthorhombic          P  ", "QVEC      0.00000   0.10879   0.00000 "]
    H = np.array(list(np.ndindex(7, 7, 7))) - 3
    H = H[H.any(axis=1)]
    for n, h in enumerate(H):
        lines.append("REF1K {:3s}".format(["AC", "C", "CH"][n % 3]) + "{:4d}{:4d}{:4d}".format(*h)
                     + "   9.684  12.215 299.978 -40.319  463.74  429.50 {:7.2f}  14.18".format(n + 1)
                     + "".join(f" {v:9.6f}" for v in UB @ h) + "   0.000   0.000   0.000   0.000 ")
    (tmp_path / "a.p4p").write_bytes("\r\n".join(lines).encode())
    p = peaks.read(tmp_path / "a.p4p", .71073)         # these positions are in 1/A already
    assert np.allclose(p.x, H @ UB.T, atol=1e-6) and np.allclose(p.I, np.arange(1, len(H) + 1))
    assert np.allclose(p.UB, UB, atol=1e-7)
    assert p.notes == ("cell 7.5433 8.5325 5.4638 90.0000 90.0000 90.0000 +- 0.0006 0.0007 0.0003 "
                       "0.0000 0.0000 0.0000", "lattice Orthorhombic P", "q 0.00000 0.10879 0.00000",
                       "source Mo, wavelength 0.71073")
    cell = peaks.cell_of(peaks.conventional(peaks.find_cell(p.x, p.I))[0])
    assert np.allclose(sorted(cell[:3]), [5.4638, 7.5433, 8.5325], atol=.01)
    (tmp_path / "b.p4p").write_text("\n".join(lines[:8]))
    with pytest.raises(ValueError, match="no REF line"):
        peaks.read(tmp_path / "b.p4p")


CUBE = {"name": "p", "cell": [4.1, 4.1, 4.1, 90, 90, 90], "symmetry": "P m -3 m", "atoms": [
    {"label": "A", "element": "Cs", "x": [0, 0, 0], "U": .005},
    {"label": "B", "element": "Cl", "x": [.5, .5, .5], "U": .005}]}


def measured(folder, phase, **more):
    """Counts of a lopsided pattern with a zero, and a project that knows only the cube."""
    block = {"name": "d", "radiation": "neutron", "wavelength": 1.9, "zero": .15,
             "profile": {"U": .05, "V": -.03, "W": .06, "SHL": .06}, **more}
    x = np.arange(8, 120, .05)
    np.savetxt(folder / "d.xy", np.c_[x, 0 * x + 1, 0 * x + 1])
    doc = {"phases": [phase], "patterns": [{**block, "file": "d.xy", "format": "xy",
                                            "background": [60.], "phases": {"p": {"scale": 4.}}}],
           "refine": {"free": [["b*", "p:scale"]]}}
    y = PowderProject(doc, folder).refinement().calculate()[0]
    y = np.random.default_rng(2).poisson(y).astype(float)
    np.savetxt(folder / "d.xy", np.c_[x, y, np.sqrt(np.maximum(y, 1))])
    return doc


def test_the_vector_of_what_a_powder_model_leaves_out(tmp_path, capsys):
    """The cells of a cube shift their anion up and down in turn: k = (0 0 1/2). The lines are
    lopsided and off by a zero, which the positions allow for."""
    doc = measured(tmp_path, {"name": "p", "cell": [4.1, 4.1, 8.2, 90, 90, 90], "symmetry": "P 1",
                              "atoms": [{"label": f"{e}{n}", "element": e, "U": .005,
                                         "x": [w, w, (n + w) / 2 + w * s * .06]}
                                        for e, w in (("Cs", 0), ("Cl", .5))
                                        for n, s in ((0, 1), (1, -1))]})
    doc["phases"], doc["patterns"][0]["phases"] = [CUBE], {"p": {"scale": 16.}}
    dump(doc, tmp_path / "a.yaml")
    assert main(["refine", str(tmp_path / "a.yaml"), "-o", str(tmp_path / "b")]) == 0
    capsys.readouterr()
    refined = next(tmp_path.glob("b*.yaml"))
    assert main(["find-k", str(refined)]) == 0
    text = capsys.readouterr().out
    row = text.split("mean misfit in 1/A\n")[1].split("\n")[0].split()
    assert sorted(abs(float(v)) for v in row[1:4]) == pytest.approx([0, 0, .5], abs=.002)
    assert float(row[0]) > 3 and "k = (0 0 0) explains 1 of the 15" in text
    # the same as the second of two patterns
    doc = yaml.safe_load(refined.read_text())
    first, second = doc["patterns"][0], {**doc["patterns"][0], "name": "other"}
    first["limits"] = [first.get("limits", [20, 0])[0], 60]
    dump({**doc, "patterns": [first, second],
          "refine": {"free": [["*scale"]]}}, tmp_path / "c.yaml")
    assert main(["find-k", str(tmp_path / "c.yaml"), "--pattern", "other"]) == 0
    assert "explains 1 of the 15" in capsys.readouterr().out
    assert main(["fourier", str(tmp_path / "c.yaml"), "--pattern", "other", "-o",
                 str(tmp_path / "map")]) == 0


def test_lines_that_only_the_group_forbids(tmp_path, capsys):
    """A body-centred model of a primitive crystal: the lines are on the cell, at k = 0."""
    doc = measured(tmp_path, CUBE)
    both = {"label": "A", "element": "Cs", "x": [0, 0, 0], "U": .005}
    doc["phases"] = [{**CUBE, "symmetry": "I m -3 m", "atoms": [both]}]
    dump(doc, tmp_path / "a.yaml")
    assert main(["find-k", str(tmp_path / "a.yaml"), "--centring", "P"]) == 0
    text = capsys.readouterr().out
    assert "absent in the group" in text and "k = 0, or a lower symmetry" in text


def test_the_shortest_of_equal_vectors():
    G = np.diag([1 / 16, 1 / 16, 1 / 49])
    assert np.allclose(peaks._shortest(np.array([0, 0, 1.8]), G, "P"), [0, 0, -.2])
    assert np.allclose(peaks._shortest(np.array([-.5, 0, 0]), G, "P"), [.5, 0, 0])
    # in an I lattice (1 0 0) is none of the reciprocal lattice, and (0 0 1) is shorter
    assert np.allclose(peaks._shortest(np.array([1., 0, 0]), G, "I"), [0, 0, 1])
