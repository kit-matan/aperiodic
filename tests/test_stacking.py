"""Layers with stacking faults: against ordinary structures, explicit sums and numerical slopes."""
import copy

import numpy as np
import pytest
import yaml

from aperiodic import views
from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.powder import Through, interpolation, nodes_between
from aperiodic.project import PowderProject, structure_from
from aperiodic.simulate import Simulation
from aperiodic.stacking import Layer, LayerAtom, Stacked, Step, layer_of, shares

CELL = Cell(5.1, 8.9, 7.1, 90, 90, 92)
THIRD = 1 / 3


def diamond(p, q=None, **more):
    """Diamond and lonsdaleite: p of A after A, q of B after B."""
    q = p if q is None else q
    atom = {"label": "C1", "element": "C", "U": 0.004}
    return {"name": "carbon", "cell": [2.522, 2.522, 2.059, 90, 90, 120], "laue": "6/mmm",
            "layers": [{"name": "A", "centre": True, "atoms": [{**atom, "x": [-THIRD, -.5 * THIRD,
                                                                              -.125]}]},
                       {"name": "B", "centre": True, "atoms": [{**atom, "x": [THIRD, .5 * THIRD,
                                                                              -.125]}]}],
            "stacking": [{"from": "A", "to": "A", "p": p, "shift": [2 * THIRD, THIRD, 1]},
                         {"from": "A", "to": "B", "p": 1 - p, "shift": [0, 0, 1]},
                         {"from": "B", "to": "A", "p": 1 - q, "shift": [0, 0, 1]},
                         {"from": "B", "to": "B", "p": q, "shift": [-2 * THIRD, -THIRD, 1]}],
            **more}


def project(*phases, limits=(35, 100), **pattern):
    return {"phases": list(phases), "patterns": [{
        "wavelength": 1.54, "profile": {"W": 0.02, "X": 0.03}, "limits": list(limits),
        "background": [20.0], "phases": {ph["name"]: {"scale": 1.0} for ph in phases}, **pattern}]}


def two_kinds(N, wavelength=1.54):
    """Two layers, one with a centre, and steps at random."""
    rng = np.random.default_rng(1)
    layers = [Layer("A", [LayerAtom("Si1", "Si", rng.random(3), .005),
                          LayerAtom("O1", "O", rng.random(3), .01, .7)]),
              Layer("B", [LayerAtom("C1", "C", rng.random(3), .005)], True)]
    P = [[.6, .4], [.1, .9]]
    model = Stacked(CELL, layers, [Step(i, j, P[i][j], np.r_[rng.random(2), 1])
                                   for i in range(2) for j in range(2)], "2/m", N)
    model.wavelength = wavelength
    return model


# The intensity of a rod ------------------------------------------------------------------------
def test_perfect_stacking_has_the_structure_factors_of_the_crystal():
    atoms = [LayerAtom("Si1", "Si", np.array([.1, .23, .31]), .005),
             LayerAtom("O1", "O", np.array([.7, .55, .12]), .01, .7)]
    model = Stacked(CELL, [Layer("A", atoms)], [Step(0, 0, 1.0, np.array([0, 0, 1.0]))], "2/m", 64)
    model.wavelength = 1.54
    st = structure_from({"cell": list(CELL.parameters), "symmetry": "P 1", "wavelength": 1.54,
                         "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                                    "U": a.U, "occ": a.occ} for a in atoms]})
    H = np.array([[1, 0, 2], [0, 1, -3], [2, 3, 1], [0, 0, 2]])
    F2 = np.mean([st.intensity(s * H)[0] for s in (1, -1)], axis=0)
    np.testing.assert_allclose(model.intensity(H)[0], 64 * F2, rtol=1e-6)
    between = model.intensity(H + [0, 0, 3 / 64])[0]           # nothing but at whole l
    assert between.max() < 1e-9 * F2.max()


@pytest.mark.parametrize("N", [1, 2, 5, 13])
def test_the_sum_by_doubling_is_the_sum_over_all_pairs_of_layers(N):
    model = two_kinds(N, None)
    H = np.random.default_rng(2).random((6, 3)) * 4
    H[:, :2] = np.round(H[:, :2])
    T, g = model._chain(H)
    F = model._amplitudes(H)[0][:, 0]
    total = 0
    for n in range(N):
        far = np.array([np.linalg.matrix_power(t, n) for t in T])
        pairs = np.einsum("pi,i,pij,pj->p", F.conj(), g, far, F).real
        total = total + (2 if n else 1) * (1 - n / N) * pairs
    np.testing.assert_allclose(model.intensity(H)[0], total, rtol=1e-10)


def test_random_columns_scatter_like_the_chain():
    """The mean over drawn columns, whose layers are added one by one."""
    model, rng = two_kinds(12, None), np.random.default_rng(5)
    H = np.array([[1, 0, .3], [0, 1, .8], [2, 1, 1.4]])
    F, total = model._amplitudes(H)[0][:, 0], np.zeros(3)
    for _ in range(20000):
        kinds = model.sequence(12, rng)
        waves = np.exp(2j * np.pi * H @ model.places(kinds).T)
        total += abs((F[:, kinds] * waves).sum(1)) ** 2 / 12
    np.testing.assert_allclose(model.intensity(H)[0], total / 20000, rtol=0.04)


def test_derivatives_of_the_intensity():
    model = two_kinds(13)
    H = np.random.default_rng(2).random((40, 3)) * 4
    H[:, :2] = np.round(H[:, :2])
    G, p = model.intensity(H, True)[1], model.get()
    for k, name in enumerate(model.names):
        ends = []
        for by in 1e-5, -1e-5:
            q = p.copy()
            q[k] += by
            model.set(q)
            ends.append(model.intensity(H)[0])
        model.set(p)
        slope = (ends[0] - ends[1]) / 2e-5
        assert abs(G[:, k] - slope).max() < 1e-6 * abs(G).max(), name


def test_shares():
    np.testing.assert_allclose(shares([[.6, .4], [.1, .9]]), [.2, .8])
    np.testing.assert_allclose(shares([[0, 1], [1, 0]]), [.5, .5])        # it never settles
    np.testing.assert_allclose(shares(np.eye(3)), [THIRD] * 3)


# Powder patterns -------------------------------------------------------------------------------
def alone(phase):
    s = Simulation(PowderProject(project(phase)), step=0.02)
    return s.curves[0] - 20


@pytest.mark.parametrize("p, cell, symmetry, x, atoms", [
    (1., [2.522 * 2**.5] * 3 + [90] * 3, "F d -3 m:2", [1 / 8] * 3, 8),
    (0., [2.522, 2.522, 2 * 2.059, 90, 90, 120], "P 63/m m c", [THIRD, 2 * THIRD, .0625], 4)])
def test_regular_stackings_give_the_patterns_of_diamond_and_lonsdaleite(p, cell, symmetry, x,
                                                                         atoms):
    height = 2.059 if p == 0 else 2.522 * (2 / 3) ** .5         # of three along 111 of the cube
    layers = diamond(p, cell=[2.522, 2.522, height, 90, 90, 120], thickness=20000)
    crystal = {"name": "whole", "cell": cell, "symmetry": symmetry,
               "atoms": [{"label": "C1", "element": "C", "x": x, "U": 0.004}]}
    curves = [alone(phase) for phase in (layers, crystal)]
    # as many reflections fewer, and each weaker, as there are fewer atoms in the cell
    np.testing.assert_allclose(curves[0] * (atoms / 2) ** 2, curves[1],
                               atol=0.01 * curves[1].max())


def test_a_pattern_through_nodes_is_that_of_every_peak():
    theta = np.sort(np.random.default_rng(0).uniform(.2, .8, 400))
    nodes = nodes_between(theta, np.array([.05]))
    W = interpolation(nodes, theta)
    np.testing.assert_allclose(np.asarray(W.sum(0)).ravel(), 1)
    np.testing.assert_allclose(W.T @ nodes, theta)
    from scipy.sparse import csc_matrix
    P = csc_matrix(np.exp(-((np.linspace(.2, .8, 90)[:, None] - nodes) / .05) ** 2))
    A, v = Through([(P, W), (P, 2 * W)]), np.random.default_rng(1).random(400)
    full = (P @ W).toarray() * 3
    np.testing.assert_allclose(A @ v, full @ v)
    np.testing.assert_allclose(A.sum(0), full.sum(0))
    np.testing.assert_allclose(A.back(full @ v), full.T @ (full @ v))
    at = np.random.default_rng(2).integers(0, 50, 400)
    placed = np.zeros((90, 50))
    np.add.at(placed.T, at, (full * v).T)
    np.testing.assert_allclose(A.placed(at, v, 50) @ np.arange(50.), placed @ np.arange(50.))


FREE = ["zero", "W", "X", "SHL", "carbon:scale", "carbon:r", "carbon:a", "carbon:c",
        "carbon:A>A.p", "carbon:A>B.dz", "carbon:A.C1.z", "carbon:A.C1.Uiso"]


@pytest.mark.parametrize("name", FREE)
def test_derivatives_of_the_pattern(name, _kept={}):
    if not _kept:
        doc = project(diamond(.7, .8, thickness=60), asymmetry={"SHL": 0.03})
        doc["patterns"][0]["profile"]["SHL"] = doc["patterns"][0].pop("asymmetry")["SHL"]
        doc["patterns"][0]["phases"]["carbon"].update(axis=[0, 0, 1], r=.9)
        r = Simulation(PowderProject(doc), step=0.05).refinement
        r.active = np.array([n in FREE for n in r.names])
        r.hold = False
        _kept.update(r=r, J=r.calculate(True)[1], p=r.get())
        r.hold = True
    r, J, p = _kept["r"], _kept["J"], _kept["p"]
    k = r.names.index(name)
    by, ends = max(1e-5 * abs(p[k]), 1e-6), []
    for step in by, -by:
        q = p.copy()
        q[k] += step
        r.set(q)
        ends.append(r.calculate(False)[0])
    r.set(p)
    slope = (ends[0] - ends[1]) / (2 * by)
    assert abs(slope).max() > 0
    assert abs(J[:, k] - slope).max() < 2e-3 * abs(slope).max()


def test_faults_are_found_again_in_a_pattern(tmp_path):
    doc = project(diamond(.75, thickness=100))
    s = Simulation(PowderProject(doc), step=0.05, peak=20000, seed=4)
    pat = s.patterns[0]
    np.savetxt(tmp_path / "carbon.xy", np.c_[pat.x, pat.y, pat.sigma])
    start = project(diamond(.6, thickness=100), file="carbon.xy")
    start["phases"][0]["cell"][2] = 2.061
    start["patterns"][0]["phases"]["carbon"]["scale"] = \
        .8 * float(pat.phases["carbon"].scale)
    start["refine"] = {
        "free": ["b0", "carbon:scale", "carbon:a", "carbon:c", "carbon:*>*.p"],
        "equations": ["{carbon:B>B.p} = {carbon:A>A.p}"]}
    (tmp_path / "start.yaml").write_text(yaml.safe_dump(start))
    assert main(["refine", str(tmp_path / "start.yaml"), "-o", str(tmp_path / "end")]) == 0
    end = yaml.safe_load((tmp_path / "end.yaml").read_text())
    p = {f"{t['from']}{t['to']}": t["p"] for t in end["phases"][0]["stacking"]}
    assert p["AA"] == pytest.approx(.75, abs=.01) and p["BB"] == pytest.approx(p["AA"])
    assert p["AA"] + p["AB"] == pytest.approx(1)               # what follows A is something
    assert end["phases"][0]["cell"][2] == pytest.approx(2.059, abs=2e-4)
    listed = np.loadtxt(tmp_path / "end_carbon.hkl.txt")
    assert abs(listed[:, 2] - 1).min() < 0.01 and len(listed) < 40


# A layer of an ordinary structure ----------------------------------------------------------------
def tilted():
    return structure_from({"cell": [5.15, 8.94, 7.4, 91.7, 104.9, 89.8], "symmetry": "P -1",
                           "atoms": [{"label": "Al1", "element": "Al", "x": [.29, .5, .47],
                                      "U": .01},
                                     {"label": "O1", "element": "O", "x": [.35, .35, .32],
                                      "U": .01}]})


def test_layers_cut_from_a_crystal_make_it_again():
    st = tilted()
    cell, atoms, shift = layer_of(st)
    model = Stacked(cell, [Layer("A", atoms)], [Step(0, 0, 1.0, shift)], "-1", 32)
    assert cell.volume == pytest.approx(st.cell.volume)
    H = np.array([[1, 0, 1], [0, 2, -1], [1, 1, 2], [-1, 3, 0]])
    q = H @ np.linalg.inv(st.cell.direct).T                       # the same vectors in both cells
    l = q @ cell.direct.T
    np.testing.assert_allclose(l[:, :2], H[:, :2], atol=1e-9)
    np.testing.assert_allclose(model.intensity(l)[0], 32 * st.intensity(H)[0], rtol=1e-6)


def test_a_project_of_stacked_layers_is_written_from_a_structure(tmp_path, capsys):
    doc = {"wavelength": 1.54, "cell": [5.15, 8.94, 7.4, 91.7, 104.9, 89.8], "symmetry": "P -1",
           "atoms": [{"label": "Al1", "element": "Al", "x": [.29, .5, .47], "U": .01}]}
    (tmp_path / "one.yaml").write_text(yaml.safe_dump(doc))
    assert main(["stacking", str(tmp_path / "one.yaml"), "-o", str(tmp_path / "many")]) == 0
    many = yaml.safe_load((tmp_path / "many.yaml").read_text())
    assert many["phases"][0]["laue"] == "-1" and len(many["phases"][0]["layers"][0]["atoms"]) == 2
    assert main(["simulate", str(tmp_path / "many.yaml"), "-o", str(tmp_path / "sim")]) == 0
    assert main(["stacking", str(tmp_path / "one.yaml")]) == 2          # says that -o is missing
    assert main(["stacking", str(tmp_path / "one.yaml"), "--area", "3"]) == 2
    assert "ordinary structure" in capsys.readouterr().err


# The command, the window ---------------------------------------------------------------------------
def test_probabilities_are_shared_out():
    model = Stacked.read(diamond(.7))
    model.set_probability(["A>A"], .2)
    np.testing.assert_allclose(model.probabilities(), [[.2, .8], [.3, .7]])
    model.set_probability(["A>A", "B>B"], 1.0)
    np.testing.assert_allclose(model.probabilities(), np.eye(2))
    model.set_probability(["A>A"], .5)                     # the other had nothing to go by
    np.testing.assert_allclose(model.probabilities(), [[.5, .5], [0, 1]])
    for names, value in (["A>C"], .5), (["A>A"], 1.5), (["A>A", "A>B"], .6), (["A>A", "A>B"], .3):
        with pytest.raises(ValueError):
            model.set_probability(names, value)


def test_the_command_draws_and_varies(tmp_path, capsys):
    path = tmp_path / "faults.yaml"
    path.write_text(yaml.safe_dump(project(diamond(.7, thickness=50))))
    assert main(["stacking", str(path), "--draw", "9", "--sequence", *"AABAB", "--area", "3",
                 "--rod", "1", "0", "--rod", "1", "1", "--top", "2", "--vary", "A>A", "B>B",
                 "--steps", "2", "--range", "38", "50", "--step", "0.05"]) == 0
    out = capsys.readouterr().out
    assert "layer A" in out and "50.0 % of all, 3.33 in a row" in out
    for ending in "layers.png", "area.png", "rods.png", "rods.txt", "series.png", "series.txt":
        assert (tmp_path / f"faults_{ending}").stat().st_size > 1000
    x, hexagonal, mixed, cubic = np.loadtxt(tmp_path / "faults_series.txt").T
    at = [np.argmin(abs(x - v)) for v in (41.3, 43.95, 47.0)]    # 100, 002 and 111, 101
    assert (hexagonal[at] > 5 * np.median(hexagonal)).all()
    assert cubic[at[1]] > 50 * max(cubic[at[0]] - 20, cubic[at[2]] - 20)
    l, rod, _ = np.loadtxt(tmp_path / "faults_rods.txt").T
    np.testing.assert_allclose(rod, rod[::-1], rtol=1e-6)       # the rod (1 0) of 6/mmm
    assert main(["stacking", str(path), "--sequence", "A", "X"]) == 2
    assert main(["stacking", str(path), "--vary", "A>C"]) == 2


def test_the_window_opens_a_project_of_layers(tmp_path):
    path = tmp_path / "faults.yaml"
    path.write_text(yaml.safe_dump(project(diamond(.7), file="none.xy")))
    seen = views.overview(path)
    assert seen["structures"] == []


def test_a_model_is_written_as_it_was_read():
    block = diamond(.7, laue="-3m")
    model = Stacked.read(block)
    again = Stacked.read(model.block("carbon"))
    np.testing.assert_allclose(again.get(), model.get(), atol=1e-6)
    model.set(model.get() + [0 if n.endswith(".p") else .001 for n in model.names])
    np.testing.assert_allclose(Stacked.read(model.updated(block)).get(), model.get(), atol=1e-7)


@pytest.mark.parametrize("change, words", [
    (lambda b: b.update(laue="432"), "is none of"),
    (lambda b: b["cell"].__setitem__(3, 95), "c normal"),
    (lambda b: b.update(thickness=0), "thickness"),
    (lambda b: b["stacking"][0].update(p=.9), "add up"),
    (lambda b: b["stacking"][0].pop("p"), "probability"),
    (lambda b: b["stacking"][0].update(to="C"), "not a layer"),
    (lambda b: b["stacking"][0].pop("shift"), "shift"),
    (lambda b: b["layers"].append(b["layers"][0]), "same name"),
    (lambda b: b["layers"][1].update(like="A"), "nothing of its own"),
    (lambda b: b["layers"].__setitem__(1, {"name": "B", "like": "C"}), "no atoms"),
    (lambda b: b["layers"].__setitem__(1, {"name": "B"}), "no atoms"),
    (lambda b: b["layers"][0].update(colour="red"), "colour"),
    (lambda b: b.update(symmetry="P 1"), "symmetry")])
def test_mistakes_are_named(change, words):
    doc = copy.deepcopy(project(diamond(.7)))
    change(doc["phases"][0])
    with pytest.raises(ValueError, match=words):
        PowderProject(doc)


def test_what_stacked_layers_cannot_have():
    for own in {"axis": [1, 0, 0], "r": .9}, {"texture": {"order": 4}}:
        doc = project(diamond(.7))
        doc["patterns"][0]["phases"]["carbon"].update(own)
        with pytest.raises(ValueError):
            Simulation(PowderProject(doc))
