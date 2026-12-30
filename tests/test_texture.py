"""Texture by spherical harmonics: the functions, the directions, and powder patterns with it."""
import math

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.pattern import Pattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.project import Project, structure_from
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.texture import Texture, directions, fit, harmonics, hemisphere, of_sample
from aperiodic.transform import transformed
from test_powder_corrections import derivatives, rutile


def sphere(n=24):
    """Points and weights that integrate polynomials up to 2 n - 1 over the sphere exactly."""
    z, w = np.polynomial.legendre.leggauss(n)
    a = np.arange(2 * n) * np.pi / n
    r = np.sqrt(1 - z * z)[:, None]
    v = np.stack([r * np.cos(a), r * np.sin(a), z[:, None] + 0 * a], -1).reshape(-1, 3)
    return v, np.repeat(w * np.pi / n, 2 * n)


def empty(symbol, *cell):
    return structure_from({"cell": list(cell), "symmetry": symbol, "atoms": []})


CUBIC = empty("P m -3 m", 3, 3, 3, 90, 90, 90)
MONOCLINIC = empty("P 1 1 21/m", 2.885, 4.635, 4.137, 90, 90, 96.82)


def filled(structure, seed=0, size=.6, **more):
    t = Texture(**more)
    t.settle(structure)
    t.assign(np.random.default_rng(seed).normal(0, size, len(t.names)))
    return t


# Functions -------------------------------------------------------------------------------------
def test_harmonics():
    v, w = sphere()
    tilt, turn = np.arccos(v[:, 2]), np.arctan2(v[:, 1], v[:, 0])
    Y = harmonics(v, 10)
    for l in (0, 1, 2, 5, 10):
        assert np.allclose(Y[l][:, 0], sph_harm_y(l, 0, tilt, turn).real)
        for m in range(1, l + 1):
            # scipy has the sign (-1)^m of Condon and Shortley
            want = math.sqrt(2) * (-1)**m * sph_harm_y(l, m, tilt, turn)
            assert np.allclose(Y[l][:, 2 * m - 1], want.real)
            assert np.allclose(Y[l][:, 2 * m], want.imag)
    every = np.hstack(Y)
    assert np.allclose((every * w[:, None]).T @ every, np.eye(121))


@pytest.mark.parametrize("structure, counts", [
    (CUBIC, [0, 1, 1, 1, 1, 2]),                        # Bunge's M(l) of the Laue groups
    (empty("P 63/m m c", 3, 3, 5, 90, 90, 120), [1, 1, 2, 2, 2, 3]),
    (empty("R -3 c:H", 4.76, 4.76, 12.99, 90, 90, 120), [1, 2, 3, 3, 4, 5]),
    (empty("P n m a", 5, 7, 6, 90, 90, 90), [2, 3, 4, 5, 6, 7]),
    (MONOCLINIC, [3, 5, 7, 9, 11, 13]),
    (empty("P -1", 5, 6, 7, 80, 95, 101), [5, 9, 13, 17, 21, 25])])
def test_functions_of_the_crystal(structure, counts):
    t = Texture(order=12)
    t.settle(structure)
    assert [len(t.crystal[l]) for l in range(2, 13, 2)] == counts
    assert len(t.names) == sum(counts)
    # all planes of a form are alike, and the functions orthonormal
    q = structure.cell.cartesian_q(np.array([h @ R[:3, :3] for h in ([1, 2, 4], [3, 0, 1])
                                             for R in structure.group.laue_rotations()]))
    A = t.functions(q, [[0, 0, 1]])
    n = len(A) // 2
    assert np.ptp(A[:n], axis=0).max() < 1e-9 and np.ptp(A[n:], axis=0).max() < 1e-9
    for rows in t.crystal.values():
        assert np.allclose(rows @ rows.T, np.eye(len(rows)))


def test_the_first_cubic_function():
    t = Texture(order=4)
    t.settle(CUBIC)
    v, w = sphere()
    want = (v**4).sum(1) - .6
    want /= math.sqrt(w @ want**2)
    # along its own axis: 4 pi / 9 K(h) sqrt(9 / 4 pi)
    got = t.functions(v, [[0, 0, 1.]])[:, 0] / math.sqrt(4 * math.pi / 9)
    assert np.allclose(abs(got), abs(want)) and np.allclose(got * want[0], want * got[0])


@pytest.mark.parametrize("structure", [CUBIC, MONOCLINIC])
def test_a_wire(structure):
    """All that a fibre texture is lies in one function: how often each direction c of the crystal
    is along the wire. Its square is the texture index; and planes h face a direction at the angle
    a from the wire as often as the c are that far from h."""
    t = filled(structure, order=8)
    z = [[0, 0, 1.]]
    v, w = sphere()
    along = t.density(v, z)
    assert w @ along == pytest.approx(4 * math.pi)
    assert w @ along**2 / (4 * math.pi) == pytest.approx(t.index()[0])
    turns = np.arange(40) * 2 * np.pi / 40
    for h, a in (([1, 1, 0], .4), ([0, 2, 1], 1.2), ([-1, 1, 1], 1.57)):
        q = structure.cell.cartesian_q(np.array([h]))[0]
        q /= np.linalg.norm(q)
        side = np.linalg.svd(q[None])[2][1:]
        ring = q * math.cos(a) + math.sin(a) * (np.outer(np.cos(turns), side[0])
                                               + np.outer(np.sin(turns), side[1]))
        got = t.density(q, [[math.sin(a) * .6, math.sin(a) * .8, math.cos(a)]])[0]
        assert got == pytest.approx(t.density(ring, z).mean())


def test_symmetry_of_the_sample():
    rng = np.random.default_rng(5)
    h, y = rng.normal(size=(2, 30, 3))
    y /= np.linalg.norm(y, axis=1)[:, None]
    for name, signs in (("mmm", [(1, 1, -1), (-1, 1, 1), (1, -1, 1)]), ("2/m", [(1, 1, -1)]),
                        ("none", [(-1, -1, -1)])):
        t = filled(MONOCLINIC, symmetry=name, order=4)
        for s in signs:
            assert np.allclose(t.density(h, y), t.density(h, y * s))
    assert not np.allclose(t.density(h, y), t.density(h, y * [1, 1, -1]))
    assert [len(of_sample(s, 4)) for s in ("cylindrical", "2/m", "mmm", "none")] == [1, 5, 3, 9]
    assert t.names[-1] == "odf4_5_9" and len(t.names) == 3 * 5 + 5 * 9


def test_index_with_all_terms():
    """<f^2> over all orientations, from the pole figures: the mean over h and y of A^2 is the sum
    of C^2 / (2 l + 1)^2."""
    t = filled(CUBIC, symmetry="mmm", order=6)
    v, w = sphere(8)
    w = w / (4 * math.pi)
    A = np.array([t.density(v, [y]) for y in v])
    want = 1 + sum(c * c / (2 * int(n[3:].split("_")[0]) + 1)**2 for n, c in t.terms.items())
    assert w @ A**2 @ w == pytest.approx(want)
    J, esd = t.index(np.eye(len(t.terms)) * .01)
    slope = np.array([2 * c / (2 * int(n[3:].split("_")[0]) + 1) for n, c in t.terms.items()])
    assert esd == pytest.approx(.1 * np.linalg.norm(slope))


# Directions ------------------------------------------------------------------------------------
def test_directions():
    theta = np.radians([5., 20., 50.])
    assert np.allclose(directions(theta, follows=True), [0, 0, 1])
    assert np.allclose(directions(theta, chi=90, azimuth=90, omega=0)[:, 2], np.cos(theta))
    azimuth, omega, chi, phi = 35., 12., 50., -70.
    # in the laboratory: azimuth 0, azimuth 90, beam
    a = math.radians(azimuth)
    q = np.stack([np.cos(theta) * math.cos(a), np.cos(theta) * math.sin(a), -np.sin(theta)], 1)
    home = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])  # x of the sample at azimuth 90 ...
    turn = [Rotation.from_euler(k, v, degrees=True).as_matrix()
            for k, v in (("y", omega), ("z", chi), ("z", phi))]
    sample = turn[0] @ turn[1] @ home @ turn[2]
    assert np.allclose(directions(theta, azimuth, omega, chi, phi), q @ sample)
    with pytest.raises(ValueError, match="orientation: azimuth, omega"):
        Pattern(np.arange(10, 20, .1), np.ones(100), np.ones(100), 1.5, orientation={"psi": 3},
                profile={"W": .1})


def test_fit_to_densities():
    t = filled(CUBIC, order=6, symmetry="mmm")
    rng = np.random.default_rng(2)
    h, y = rng.integers(-3, 4, (200, 3)) + .01, rng.normal(size=(200, 3))
    y /= np.linalg.norm(y, axis=1)[:, None]
    seen = t.density(h, y) + rng.normal(0, .02, 200)
    found = Texture("mmm", 6)
    found.settle(CUBIC)
    C, made = fit(found, h, y, seen, np.full(200, .02))
    assert np.sqrt(np.mean(((found.values - t.values)**2 / np.diag(C)))) < 2
    with pytest.raises(ValueError, match="not enough"):
        fit(found, h[:5], y[:5], seen[:5], np.ones(5))
    with pytest.raises(ValueError, match="take a lower order"):
        fit(found, h, y * 0 + [0, 0, 1], seen, np.ones(200))


def test_what_is_refused():
    for block, why in (({"terms": {}}, "a block with 'order'"), ({"order": 3}, "even number"),
                       ({"order": 4, "symmetry": "4/m"}, "symmetry of the sample is")):
        with pytest.raises(ValueError, match=why):
            Texture.read(block)
    with pytest.raises(ValueError, match="no symmetry of the sample"):
        Texture.read({"order": 4, "symmetry": "mmm"}, "po")
    with pytest.raises(ValueError, match="terms of this texture are odf4_1, not odf2_1"):
        Phase("A", Structure(CUBIC.cell, CUBIC.group, [Atom("X", "Fe", [0, 0, 0], .01)]),
              texture={"order": 4, "terms": {"odf2_1": 1}})
    with pytest.raises(ValueError, match="nothing of the texture"):
        Phase("A", rutile(), lebail=True, texture={"order": 4})
    with pytest.raises(ValueError, match="need no axis"):
        pattern(0, own=dict(axis=[0, 0, 1], texture={"order": 4}))
    with pytest.raises(ValueError, match="nothing of the texture"):
        PowderRefinement([Phase("R", rutile(), lebail=True)],
                         [pattern(0, own=dict(texture={"order": 4}))], ["*"])


# In powder patterns ----------------------------------------------------------------------------
def pattern(azimuth, own=None, name="", **more):
    x = np.arange(20, 100, .08)
    return Pattern(x, np.full(len(x), 1000.), np.full(len(x), 30.), 1.54, radiation="neutron",
                   profile=dict(W=.05, X=.05, SHL=.02), background=[50, 5], name=name,
                   phases={"R": {"scale": 1., **(own or {})}},
                   orientation={"azimuth": azimuth, "omega": 20, **more})


def test_derivatives():
    phase = Phase("R", rutile(), texture={"order": 4, "symmetry": "2/m"})
    own = dict(texture={"order": 2, "terms": {"po2_1": .3}})
    r = PowderRefinement([phase], [pattern(0, name="a"), pattern(50, own, "b", chi=30)], ["*"])
    phase.texture.assign(np.random.default_rng(1).normal(0, .5, len(phase.texture.names)))
    # a longer wavelength also turns the diffraction vectors in the sample: that is left out
    derivatives(r, {"R:odf2_1_3", "R:odf4_2_5", "b/R:po2_1", "R:c", "R:Ti.Uiso"},
                ["a/wavelength", "b/wavelength"])


def test_textures_multiply():
    """Harmonics on top of a March factor; and reflections with the factor that A(h, y) is."""
    phase = Phase("R", rutile(), texture={"order": 4, "terms": {"odf2_1": .8, "odf4_2": -.5}})
    own = dict(axis=[0, 0, 1], r=.8)
    pat = pattern(25., own)
    r = PowderRefinement([phase], [pat], ["*"])
    H = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [2, 1, 1, 0]])
    value, slope = r._orientation(pat, phase, pat.phases["R"], H)
    march, plain = r._march(phase, pat.phases["R"], H)
    q = H[:, :3] / [4.594, 4.594, 2.959]
    y = directions(np.arcsin(np.linalg.norm(q, axis=1) * .77), 25., 20.)
    A = phase.texture.density(q, y)
    assert np.allclose(value, march * A) and np.allclose(slope, plain * A)


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    """Five patterns of a wire at different azimuths, with noise, and the texture they have."""
    folder = tmp_path_factory.mktemp("wire")
    truth = {"odf2_1": .9, "odf4_1": .3, "odf4_2": -.5}
    angles = (0, 25, 45, 65, 90)
    pats = [pattern(a, name=f"p{a}") for a in angles]
    r = PowderRefinement([Phase("R", rutile(), texture={"order": 4, "terms": truth})], pats, ["*"])
    y = np.random.default_rng(4).poisson(r.calculate()[0]).reshape(len(pats), -1)
    for a, v in zip(angles, y):
        np.savetxt(folder / f"p{a}.xye", np.c_[pats[0].x, v, np.sqrt(np.maximum(v, 1))])
    doc = {"phases": [{"name": "R", "cell": [4.594, 4.594, 2.959, 90, 90, 90],
                       "symmetry": "P 42/m n m",
                       "atoms": [{"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": .005},
                                 {"label": "O", "element": "O", "x": [.305, .305, 0],
                                  "U": .007}]}],
           "patterns": [{"name": f"p{a}", "file": f"p{a}.xye", "radiation": "neutron",
                         "wavelength": 1.54, "profile": {"W": .05, "X": .05, "SHL": .02},
                         "background": [50., 5.], "orientation": {"azimuth": a, "omega": 20},
                         "phases": {"R": {"scale": 1.}}} for a in angles]}
    return folder, doc, truth


def test_texture_of_a_wire(wire, tmp_path, capsys):
    """Refined from all patterns together: the terms, the index and the pole figures."""
    folder, doc, truth = wire
    doc = {**doc, "phases": [{**doc["phases"][0], "texture": {"order": 4}}],
           "refine": {"free": ["*:scale", "*:b*", "*:odf*"]}}
    (folder / "joint.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(folder / "joint.yaml"), "-o", str(tmp_path / "j")]) == 0
    J = 1 + .9**2 / 5 + (.3**2 + .5**2) / 9
    said = capsys.readouterr().out
    assert float(said.split("texture index J")[1].split("(")[0]) == pytest.approx(J, abs=.06)
    project = Project.load(tmp_path / "j.yaml")
    block = project.doc["phases"][0]["texture"]
    assert block["symmetry"] == "cylindrical" and block["order"] == 4
    assert all(block["terms"][k] == pytest.approx(v, abs=.08) for k, v in truth.items())
    assert project.doc["patterns"][1]["orientation"] == {"azimuth": 25, "omega": 20}
    assert main(["texture", str(tmp_path / "j.yaml"), "--pole", "0", "0", "2", "--step", "5",
                 "-o", str(tmp_path / "t")]) == 0
    said = capsys.readouterr().out
    assert "poles of 0 0 2" in said and "planes that face z" in said
    assert (tmp_path / "t_texture.png").exists()
    # tilt, turn, poles of 002, planes that face z
    table = np.loadtxt(tmp_path / "t_R.poles.txt")
    model = Texture(order=4, terms=block["terms"])
    model.settle(rutile())
    tilt, turn, v = hemisphere(5)
    assert table.shape == (len(tilt) * len(turn), 4)
    assert np.allclose(table[:, 2], model.density([[0, 0, 1]], v.reshape(-1, 3)), rtol=2e-3,
                       atol=2e-3)
    assert np.allclose(table[:, 3], model.density(v.reshape(-1, 3), [[0, 0, 1]]), rtol=2e-3,
                       atol=2e-3)


def test_texture_from_single_patterns(wire, tmp_path, capsys):
    """Each pattern with harmonics of its own, and what texture they make together."""
    folder, doc, truth = wire
    doc = {**doc, "patterns": [{**b, "phases": {"R": {"scale": 1., "texture": {"order": 4}}}}
                               for b in doc["patterns"]],
           "refine": {"free": ["*:b*", "*:po*"]}}
    (folder / "single.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(folder / "single.yaml"), "-o", str(tmp_path / "s")]) == 0
    own = Project.load(tmp_path / "s.yaml").doc["patterns"][0]["phases"]["R"]["texture"]
    assert own["order"] == 4 and set(own["terms"]) == {"po2_1", "po4_1", "po4_2"}
    assert main(["texture", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "t")]) == 0
    assert "patterns, which it follows" in capsys.readouterr().out
    joint = Project.load(tmp_path / "t_joint.yaml").doc
    assert joint["refine"]["free"] == ["*:b*", "*:odf*"]
    terms = joint["phases"][0]["texture"]["terms"]
    assert all(terms[k] == pytest.approx(v, abs=.2) for k, v in truth.items())
    assert "texture" not in joint["patterns"][0]["phases"]["R"]
    assert main(["refine", str(tmp_path / "t_joint.yaml"), "-o", str(tmp_path / "u")]) == 0
    terms = Project.load(tmp_path / "u.yaml").doc["phases"][0]["texture"]["terms"]
    assert all(terms[k] == pytest.approx(v, abs=.08) for k, v in truth.items())


def test_what_the_command_refuses(wire, capsys):
    folder, doc, _ = wire
    (folder / "plain.yaml").write_text(yaml.safe_dump({**doc, "refine": {"free": ["*:scale"]}}))
    for more, why in (([], "no texture: give a phase"), (["--phase", "Q"], "no phase Q")):
        assert main(["texture", str(folder / "plain.yaml"), *more]) == 2
        assert why in capsys.readouterr().err


def test_other_axes(wire):
    """A new description of the crystal keeps the wish for a texture, not its terms."""
    _, doc, truth = wire
    doc = {**doc, "phases": [{**doc["phases"][0], "texture": {"order": 4, "terms": truth}}]}
    P = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    new, *_, notes = transformed(doc, P=P, phase="R")
    assert new["phases"][0]["texture"] == {"order": 4}
    assert any("texture" in line for line in notes)


def test_densities_stay_above_zero(wire, tmp_path, capsys):
    """A sharp fibre along c, described up to an order that is too low for it."""
    folder, doc, _ = wire
    truth = Texture(order=18)
    truth.settle(rutile())
    l = np.array([l for l, *_ in truth._each()])
    truth.assign(np.exp(-l * (l + 1) * np.radians(15) ** 2 / 2) * (2 * l + 1)
                 * truth.functions([0, 0, 1], [0, 0, 1])[0])
    seen = truth.density([0, 0, 1], hemisphere(2)[2][:, 0])
    assert seen.min() > -.01 and seen[0] > 14
    pats = [pattern(a, name=f"p{a}") for a in (0, 25, 45, 65, 90)]
    r = PowderRefinement([Phase("R", rutile(), texture=truth)], pats, ["*"])
    y = np.random.default_rng(3).poisson(r.calculate()[0]).reshape(len(pats), -1)
    for pat, v in zip(pats, y):
        np.savetxt(folder / f"sharp_{pat.name}.xye", np.c_[pat.x, v, np.sqrt(np.maximum(v, 1))])
    lowest = {}
    for positive in (False, True):
        block = {"order": 6, **({"positive": .001} if positive else {})}
        new = {**doc, "phases": [{**doc["phases"][0], "texture": block}],
               "patterns": [{**b, "file": f"sharp_{b['file']}"} for b in doc["patterns"]],
               "refine": {"free": ["*:scale", "*:b*", "*:odf*"]}}
        (folder / "above.yaml").write_text(yaml.safe_dump(new))
        main(["refine", str(folder / "above.yaml"), "-o", str(tmp_path / "a")])
        said = capsys.readouterr().out
        assert ("lowest density" in said) == positive
        block = Project.load(tmp_path / "a.yaml").doc["phases"][0]["texture"]
        assert block.pop("positive", None) == (.001 if positive else None)
        model = Texture(**block)
        model.settle(rutile())
        lowest[positive] = min(model.density(np.array(h) / [4.594, 4.594, 2.959],
                                             hemisphere(10)[2].reshape(-1, 3)).min()
                               for h in [(1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (2, 1, 1)])
    assert lowest[False] < -.09 and lowest[True] > -.02


def test_slopes_of_the_densities_below_zero():
    phase = Phase("R", rutile(), texture={"order": 4, "symmetry": "mmm", "positive": .1})
    own = dict(texture={"order": 4, "positive": True})
    r = PowderRefinement([phase], [pattern(0, own, name="a")], ["*"])
    rng = np.random.default_rng(1)
    phase.texture.assign(rng.normal(0, 4, len(phase.texture.names)))
    r.patterns[0].phases["R"].harmonics.assign([-8, 1, 1])
    delta, esd, J, share = r.restraints()
    assert share.sum() == pytest.approx(2)
    assert 0 < (delta > 0).sum() < len(delta)
    p = r.get()
    for k in np.flatnonzero(J.any(0)):
        r.set(p + 1e-7 * (np.arange(len(p)) == k))
        assert np.allclose((delta - r.restraints()[0]) / 1e-7, J[:, k], atol=1e-6)
    assert {r.names[k] for k in np.flatnonzero(J.any(0))} >= {"R:odf2_1_1", "R:po2_1"}
