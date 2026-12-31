"""find-k --profile: vectors that were drawn come back, with the scatter that the esds say, and
noise gives none."""
import json

import gemmi
import numpy as np
import pytest

from aperiodic import peaks
from aperiodic.__main__ import main
from aperiodic.project import PowderProject, dump
from aperiodic.satellites import Remainder, Search, simple

ORTHO, HEXA = (8.1, 5.9, 10.3, 90, 90, 90), (6.3, 6.3, 14.1, 90, 90, 120)


def drawn(cell, k, seed=0, letter="P", size=250., wavelength=2.4, ends=(4, 50)):
    """A pattern with main lines that the model has and satellites that it has not."""
    rng = np.random.default_rng(seed)
    x = np.arange(*ends, .05)

    def curves(length):
        at = 2 * np.degrees(np.arcsin(np.clip(wavelength * np.asarray(length, float) / 2, 0, .999)))
        return np.exp(-4 * np.log(2) * ((x[:, None] - at) / (.18 + .004 * at))**2)
    span = [2 * np.sin(np.radians(v / 2)) / wavelength for v in ends]
    F = np.array(gemmi.UnitCell(*cell).frac.mat)
    H = np.array(list(np.ndindex(17, 17, 17))) - 8
    H = H[peaks._allowed(H, letter)]

    def lengths(H):
        u = np.unique(np.round(np.linalg.norm(H @ F, axis=1), 6))
        return u[(u > .01) & (u < span[1])]
    main_lines = lengths(H)
    model = 400 + curves(main_lines) @ rng.exponential(4000, len(main_lines))
    y = model
    if k is not None:
        s = lengths(H + k)
        s = s[s > span[0]]
        y = model + curves(s) @ (rng.exponential(size, len(s)) * np.exp(-(s / .35)**2))
    y = rng.poisson(y).astype(float)
    return Remainder(x, y - model, np.sqrt(np.maximum(y, 1)), curves, span, main_lines)


def same(k, true, cell, letter="P"):
    """Whether k is the drawn vector, or an image of it with the same lengths of all lines."""
    F = np.array(gemmi.UnitCell(*cell).frac.mat)
    H = np.array(list(np.ndindex(9, 9, 9))) - 4
    H = H[peaks._allowed(H, letter)]

    def first(k):
        return np.sort(np.linalg.norm((H + k) @ F, axis=1))[:40]
    return np.abs(first(np.array(k)) - first(np.array(true))).max() < 8e-4


@pytest.mark.parametrize("cell,true,letter", [
    (ORTHO, (0, .313, 0), "P"), (HEXA, (1 / 3, 1 / 3, .21), "P"), (ORTHO, (0, 0, .27), "I")])
def test_a_drawn_vector_comes_back(cell, true, letter):
    s = Search([drawn(cell, np.array(true), letter=letter)], cell, letter)
    ks = s.special()
    merit, k, chi2, n, along = s.best(ks)[0]
    assert same(k, true, cell, letter) and merit > 100
    assert s.chance(chi2, n, len(ks)) < 1e-10
    assert .8 < chi2 / len(s.parts[0].x) < 1.15


def test_noise_has_no_vector():
    low = []
    for seed in range(4):
        s = Search([drawn(ORTHO, None, seed)], ORTHO, "P")
        ks = s.special()
        _, k, chi2, n, _ = s.best(ks)[0]
        low.append(s.chance(chi2, n, len(ks)))
    assert min(low) > .01


def test_chance_is_that_of_drawn_heights():
    """The law of chi^2 for heights that cannot be negative, against drawing them."""
    s = Search([drawn(ORTHO, None)], ORTHO, "P")
    z = np.random.default_rng(1).normal(size=(200_000, 6))
    gain = (np.maximum(z, 0)**2).sum(axis=1)
    for limit in (3., 6., 10.):
        share = (gain > limit).mean()
        assert s.chance(s.nothing - limit, 6, 1) == pytest.approx(share, rel=.06)


def test_errors_are_the_scatter():
    """The esd of k against how far 30 drawn patterns lie apart."""
    along, true = np.array([[0, 1., 0]]), np.array([0, .313, 0])
    pulls = []
    for seed in range(30):
        s = Search([drawn(ORTHO, true, seed)], ORTHO, "P")
        k = s.refine(true, along)[0]
        s.settle(k)
        pulls.append((k[1] - true[1]) / np.sqrt(s.errors(k, along)[0, 0]))
    assert abs(np.mean(pulls)) < .5 and .75 < np.std(pulls) < 1.25


def test_simple_fractions():
    near = simple(np.array([0, .3128, 0]), np.array([[0, 1., 0]]))
    assert [float(v) for v in near[0]] == pytest.approx([0, 1 / 3, 0])


def test_vectors_of_a_hexagonal_cell_are_all_tried():
    """A mesh whose points do not go into one another by the rotations must not lose any."""
    turn = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    group = [np.linalg.matrix_power(turn, i) * s for i in range(3) for s in (1, -1)]
    mesh = np.stack(np.meshgrid(np.arange(8) / 8, np.arange(6) / 6, [.21, .5],
                                indexing="ij"), -1).reshape(-1, 3)
    kept = peaks._asymmetric(mesh, group, True)
    images = np.concatenate([kept @ g.T for g in group])
    for k in mesh:
        d = images - k
        assert np.abs(d - np.rint(d)).max(axis=1).min() < 1e-6


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project without the wave of the moments that its simulated data have."""
    folder = tmp_path_factory.mktemp("k")
    x = np.arange(6, 60, .05)
    np.savetxt(folder / "d.xy", np.c_[x, 0 * x + 1, 0 * x + 1])
    iron = {"label": "Fe", "element": "Fe", "x": [.1, .2, .3], "U": .005, "ion": "Fe3+"}
    oxygen = {"label": "O", "element": "O", "x": [.4, .35, .1], "U": .006}
    phase = {"name": "p", "cell": list(ORTHO), "q": [0, .313, 0], "mmax": 1,
             "symmetry": ["x,y,z,t,1"],
             "atoms": [iron | {"moment_mod": [{"cos": [4., 0, 0], "sin": [0, 0, 4.]}]}, oxygen]}
    pattern = {"name": "d", "radiation": "neutron", "wavelength": 2.4, "zero": .05,
               "profile": {"U": .05, "V": -.03, "W": .05, "SHL": .03}, "file": "d.xy",
               "format": "xy", "background": [300., -20], "phases": {"p": {"scale": .01}}}
    doc = {"phases": [phase], "patterns": [pattern], "refine": {"free": [["b*", "p:scale"]]}}
    y = PowderProject(doc, folder).refinement().calculate()[0]
    y = np.random.default_rng(4).poisson(y).astype(float)
    np.savetxt(folder / "d.xy", np.c_[x, y, np.sqrt(np.maximum(y, 1))])
    doc["phases"] = [{"name": "p", "cell": list(ORTHO), "symmetry": "P 1", "atoms": [iron, oxygen]}]
    dump(doc, folder / "a.yaml")
    assert main(["refine", str(folder / "a.yaml")]) == 0
    return folder / "a_refined.yaml"


def test_the_command(project, capsys):
    capsys.readouterr()
    assert main(["find-k", str(project), "--profile", "--along", "0", "1", "0", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    best = answer["data"]["vectors"][0]
    assert best["k"][1] == pytest.approx(.313, abs=5 * best["esd"][1])
    assert best["esd"][1] < 3e-4 and answer["data"]["by_chance"] < 1e-10
    assert answer["data"]["commensurate"][0]["k"] == pytest.approx([0, 1 / 3, 0])
    assert answer["data"]["commensurate"][0]["chi2_higher"] > 100
    table = np.loadtxt(project.with_name("a_refined_k.txt"))
    assert table[table[:, 3].argmin(), 1] == pytest.approx(.313, abs=.001)
    assert project.with_name("a_refined_k.png").stat().st_size > 10_000


def test_a_line_that_starts_elsewhere(project, capsys):
    capsys.readouterr()
    assert main(["find-k", str(project), "--profile", "--along", "1", "0", "0", "--start", "0",
                 ".313", "0", "--end", ".1", "--json"]) == 0
    k = json.loads(capsys.readouterr().out)["data"]["vectors"][0]["k"]
    assert abs(k[0]) < .003 and k[1:] == pytest.approx([.313, 0])
    assert main(["find-k", str(project), "--profile", "--along", "0", "0", "0"]) != 0


def test_measured_data(tmp_path, capsys):
    """Mn3RhGe at 200 K: the magnetic peaks of another bank, 0.061 by hand, give the same vector.
    Remains of the profile near k = 0 come after it."""
    from pathlib import Path
    job = Path(__file__).parents[1] / "examples/papers/mn3rhge/nuclear_200K.yaml"
    capsys.readouterr()
    assert main(["find-k", str(job), "--profile", "--along", "0", "0", "1", "-o",
                 str(tmp_path / "k"), "--json"]) == 0
    best, *others = json.loads(capsys.readouterr().out)["data"]["vectors"]
    assert best["k"] == pytest.approx([0, 0, .061], abs=.001)
    assert [v["k"][2] < .004 for v in others] == [v["within_the_main_lines"] for v in others]


def test_a_crystal_is_refused(tmp_path):
    (tmp_path / "s.txt").write_text("3.1\n2.2\n")
    assert main(["find-k", str(tmp_path / "s.txt"), "--profile"]) != 0
