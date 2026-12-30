"""The magnetic structures that a spin group allows against the published ones of Nomoto, Shinohara,
Watanabe and Arita (Phys. Rev. X 2026, doi 10.1103/8n3w-h2t1) and against what they must do: be
stationary for any energy with the symmetry of the crystal."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.magnetic_groups import identify
from aperiodic.project import Project, dump
from aperiodic.spin_groups import SpinGroup
from aperiodic.spin_models import (Family, about, distinct, of_vectors, primitive_cell,
                                   sublattices)
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

THIRD = 1 / 3
CRYSTALS = {
    "MnTe": ([4.15, 4.15, 6.71, 90, 90, 120], "P 63/m m c",
             {"Mn": [0, 0, 0], "Te": [THIRD, 2 * THIRD, .25]}),
    "Mn3Sn": ([5.67, 5.67, 4.53, 90, 90, 120], "P 63/m m c",
              {"Mn": [.8388, .6776, .25], "Sn": [THIRD, 2 * THIRD, .25]}),
    "CoTa3S6": ([5.75, 5.75, 11.9, 90, 90, 120], "P 63 2 2",
                {"Co": [THIRD, 2 * THIRD, .75], "Ta": [0, 0, 0]}),
    "MnO": ([4.44, 4.44, 4.44, 90, 90, 90], "F m -3 m", {"Mn": [0, 0, 0], "O": [.5, .5, .5]}),
    "LaMnO3": ([5.74, 7.69, 5.54, 90, 90, 90], "P n m a",
               {"Mn": [0, 0, .5], "La": [.05, .25, -.01]}),
    "CoSO4": ([8.6, 6.7, 4.74, 90, 90, 90], "P n m a", {"Co": [0, 0, 0], "S": [.18, .25, .45]}),
    "DyB4": ([7.1, 7.1, 4.0, 90, 90, 90], "P 4/m b m", {"Dy": [.319, .819, 0]}),
    "DyB4 lower": ([7.1, 7.1, 4.0, 90, 90, 90], "P b a m", {"Dy": [.319, .819, 0]}),
    "CsCoCl3": ([7.2, 7.2, 6.03, 90, 90, 120], "P 63/m m c", {"Co": [0, 0, 0]}),
    "two": ([6.1, 6.1, 9.3, 90, 90, 90], "P 4/m m m", {"Fe": [0, 0, 0], "Cr": [.5, .5, .2]}),
    "none": ([6.1, 7.2, 8.3, 81, 97, 104], "P -1", {"Fe": [.1, .2, .3]})}
HALVES = [[.5, 0, 0], [0, .5, 0]]


def crystal(name):
    cell, group, atoms = CRYSTALS[name]
    return Structure(Cell(*cell), SuperspaceGroup.from_symbol(group),
                     [Atom(n, n, x, .005) for n, x in atoms.items()], "neutron", 1.0)


def family(name, k=((0, 0, 0),), atoms=None):
    st = crystal(name)
    return Family(st, atoms or [next(iter(CRYSTALS[name][2]))], of_vectors(primitive_cell(st), k))


def number(turned):
    return identify(turned.group.operations,
                    turned.supercell @ turned.model.family.structure.cell.direct).number


def fixed(model):
    return sorted(number(t) for t in model.turned if not t.free)


# Published --------------------------------------------------------------------------------------
def published(model):
    """Their magnetic groups with the axis of the moments, or the normal of their plane."""
    out = []
    for t in model.published:
        axis = t.direction if model.dimension < 3 else None
        out.append((number(t), axis is not None and [tuple(v) for v in (
            [0, 0, 1], [0, 1, 0], [1, 2, 0]) if same_axis(model.family, axis, v)]))
    return sorted((n, a[0]) if a else n for n, a in out)


def same_axis(f, a, uvw):
    b = np.array(uvw, float) @ f.structure.cell.direct
    return any(abs(a @ R @ b) > (1 - 1e-6) * np.linalg.norm(b) for R in f.R)


def test_mnte():
    """Their section VI.A: two spin groups, each with moments along <001>, <010> and <120>."""
    antiferro, ferro = sorted(family("MnTe").models([1]), key=lambda m: m.net)
    assert (antiferro.net, antiferro.index, ferro.net, ferro.index) == (False, 2, True, 1)
    c, b, across = (0, 0, 1), (0, 1, 0), (1, 2, 0)
    assert published(antiferro) == [("194.268", c), ("63.457", b), ("63.462", across)]
    assert [n for n, _ in published(ferro)] == ["194.270", "63.463", "63.464"]


def test_mn3sn():
    """Their section VI.B: "three, three, eight, and eight", 22 together; the group with P2_1/m has
    63.463 and 63.464 of the measured structures and leaves four with an angle free."""
    f = family("Mn3Sn")
    assert [len(f.models([d])) for d in (1, 2, 3)] == [2, 3, 4]
    single = [m for d in (1, 2) for m in f.models([d]) if len(m.basis) == 1]
    assert [len(m.published) for m in single] == [3, 3, 8, 8]
    model, = [m for m in single if m.dimension == 2
              and any((f.operations[g][0] == -np.eye(3)).all() for g in m.kernel)]
    c, b, across = (0, 0, 1), (0, 1, 0), (1, 2, 0)
    assert published(model) == sorted([
        ("194.268", c), ("194.269", c), ("63.463", c), ("63.464", c),
        ("15.85", b), ("15.89", b), ("12.58", across), ("12.62", across)])
    assert fixed(model) == ["194.268", "194.269", "63.463", "63.464"]
    m = model.published[0].moments()
    assert np.allclose(np.linalg.norm(m, axis=1), 1)
    angles = m @ m.T
    assert np.allclose(np.sort(angles.ravel()), np.sort([1.] * 12 + [-.5] * 24))


def test_cota3s6():
    """Their section VI.C: in cells of four six spin groups that are not coplanar, P1 and P2_1 in
    2a, 2b, c and four with P3 in a, b, 4c; three directions of the second, 150.27 the measured."""
    st = crystal("CoTa3S6")
    flat = family("CoTa3S6", HALVES).models([3])
    assert sorted(len(m.kernel) for m in flat) == [1, 2]
    long = Family(st, ["Co"], np.diag([1., 1, 4])).models([3])
    assert [len(m.kernel) for m in long] == [3] * 4
    model = max(flat, key=lambda m: len(m.kernel))
    assert published(model) == ["149.23", "150.27", "20.33"]
    assert abs(model.pattern().sum(axis=0)).max() < 1e-9
    # Two patterns have 20.33: the second is named as such.
    twice, = [t for t in model.turned if not t.free and t.like]
    assert number(twice) == number(twice.like) == "20.33" and not twice.published


def test_structures_of_one_pattern():
    """Their figures 5 to 7: CoSO4 has four, the ferromagnet and three antiferromagnets; DyB4
    three, one of which turns by 90 degrees, and five with those of the lower group P b a m; CsCoCl3
    a helix with a cell of three and all rotations of the crystal."""
    def single(name, **more):
        f = family(name, **more)
        return [m for d in (1, 2, 3) for m in f.models([d]) if len(m.basis) == 1]
    cobalt = single("CoSO4")
    assert [(m.dimension, m.net) for m in sorted(cobalt, key=lambda m: m.net)] == \
        [(1, False)] * 3 + [(1, True)]
    high = single("DyB4")
    assert sorted((m.dimension, m.net) for m in high) == [(1, False), (1, True), (2, False)]
    signs = {tuple(np.round(m.pattern()[:, 0] * m.pattern()[0, 0]).astype(int))
             for m in high if m.dimension == 1}
    low = {tuple(np.round(m.pattern()[:, 0] * m.pattern()[0, 0]).astype(int))
           for m in single("DyB4 lower")}
    assert signs < low and len(high) + len(low - signs) == 5
    helix = [m for m in family("CsCoCl3", [[THIRD, THIRD, 0]]).models([2]) if len(m.basis) == 1]
    assert helix and all(len(m.family.operations) == 3 * 24 for m in helix)
    for m in helix:
        dots = np.round(m.pattern() @ m.pattern().T, 6)
        assert set(abs(dots).ravel()) <= {1, .5} and (dots == -.5).any()


def test_mno():
    """Moments along [111] or across it, the direction of the measured ones being free."""
    model, = family("MnO", [[.5, .5, .5]]).models([1])
    assert fixed(model) == ["12.63", "167.108"]
    free, = [t for t in model.turned if t.free]
    assert abs(free.direction @ np.ones(3)) < 1e-6 and number(free) == "15.90"


def test_the_order_of_lamno3():
    """Four spin groups with one magnetic atom in each orbit of four: F, A, C and G, each with
    three directions and a magnetic group for each."""
    models = family("LaMnO3").models([1])
    assert len(models) == 4 and sum(m.net for m in models) == 1
    for m in models:
        assert len(fixed(m)) == 3
        assert np.allclose(sorted(abs(t.direction).argmax() for t in m.turned if not t.free),
                           [0, 1, 2])


# Independent of the source ------------------------------------------------------------------------
ALL = [("MnTe", ((0, 0, 0),), None), ("Mn3Sn", ((0, 0, 0),), None), ("CoTa3S6", HALVES, None),
       ("MnO", ((.5, .5, .5),), None), ("LaMnO3", ((0, 0, 0),), None),
       ("two", ((0, 0, .5),), ["Fe", "Cr"]), ("none", ((0, 0, .5),), None)]


@pytest.mark.parametrize("name, k, atoms", ALL)
def test_every_direction_is_stationary(name, k, atoms):
    """Moments with any coupling m_i J_ij m_j, spin-orbit or not, that has the symmetry of the
    crystal: a small turn of all moments does not change the energy where no angle is free, and
    only about the named axis where one is."""
    f = family(name, k, atoms)
    n = len(f.x)
    rng = np.random.default_rng(3)
    J = rng.normal(size=(3 * n, 3 * n))
    axial = f.R * f.det[:, None, None]

    def field(m):                                        # gradient of the mean over the group
        out = np.zeros((n, 3))
        for S, to in zip(axial, f.k):
            moved = np.zeros((n, 3))
            moved[to] = m @ S.T
            out += ((J + J.T) @ moved.ravel()).reshape(n, 3)[to] @ S
        return out / len(axial)
    seen, moving = 0, 0
    for model in f.models():
        sizes = rng.uniform(.5, 1.5, len(model.basis))
        for t in model.turned:
            m = t.moments(sizes)
            torque = np.cross(m, field(m)).sum(axis=0)
            scale = np.linalg.norm(J) * (m**2).sum()
            if t.free == 1:
                torque, more = torque - torque @ t.about * t.about, abs(torque @ t.about)
                moving += more > 1e-6 * scale
            if t.free < 2:
                assert abs(torque).max() < 1e-12 * scale * n, (model.kind, number(t))
            seen += 1
        other = model.pattern(sizes) @ about([.36, .48, .8], 1.1)[:, :model.dimension].T
        assert abs(np.cross(other, field(other)).sum(axis=0)).max() > 1e-6 * np.linalg.norm(J)
    assert seen > 2 and (moving or name == "none")          # P -1 has no axis


@pytest.mark.parametrize("name, k, atoms", ALL[:6])
def test_the_structures_have_the_groups(name, k, atoms):
    """The spin group that is found from the finished structure has the dimension and the number
    of operations asked for, or more where the pattern has more than that."""
    f = family(name, k, atoms)
    for model in f.models():
        t = model.turned[0]
        st, rows = t.structure(2.0, {n: n for n in f.atom})
        g = SpinGroup.of(st, .05, .001)
        cells = len(st.group.operations) // len({op.R3.tobytes() for op in st.group.operations})
        assert g.dimension == model.dimension
        size = abs(np.linalg.det(t.supercell)) / abs(np.linalg.det(f.rows))
        assert len(g.operations) >= len(f.operations) * size - 1e-6, cells
        edges = st.cell.direct / np.linalg.norm(st.cell.direct, axis=1)[:, None]
        for i, *_ in rows:
            site = f.labels[f.site[f.find(np.asarray(st.atoms[i].x) @ t.supercell)]]
            assert np.linalg.norm(st.atoms[i].moment @ edges) == pytest.approx(
                2.0 if f.labels.index(site) in model.sites else 0)


def test_what_a_reflection_says():
    """Mn3Sn at 0 0 1: the structure factor of the moments added up by hand."""
    f = family("Mn3Sn")
    x = np.array(f.x)
    for model in f.models():
        for t in model.turned:
            m = np.einsum("i,ijk", [.7, 1.3, .4][:len(model.basis)], np.array(t.basis))
            F = np.exp(2j * np.pi * x[:, 2]) @ m
            assert (abs(F[:2]).max() < 1e-6) == bool(t.missing([[0, 0, 1]])) or t.free


def test_lattices():
    """The number of sublattices of index n is the sum of a b^2 over a b c = n (1, 7, 13, 35)."""
    assert [len(sublattices(np.eye(3), n)) for n in (1, 2, 3, 4)] == [1, 7, 13, 35]
    assert len(distinct(sublattices(np.eye(3), 2), crystal("two"))) == 5
    assert abs(np.linalg.det(of_vectors(np.eye(3), HALVES))) == pytest.approx(4)
    assert abs(np.linalg.det(of_vectors(np.eye(3), [[THIRD, THIRD, .5]]))) == pytest.approx(6)
    with pytest.raises(ValueError, match="longer than 48"):
        of_vectors(np.eye(3), [[.2137, 0, 0]])


# The command ------------------------------------------------------------------------------------
def project(folder, name, **more):
    cell, group, atoms = CRYSTALS[name]
    dump({"cell": cell, "symmetry": group, "radiation": "neutron", "wavelength": 1.0,
          "atoms": [{"label": n, "element": n, "x": list(x), "U": .005}
                    for n, x in atoms.items()], **more}, folder / "a.yaml")
    return str(folder / "a.yaml")


def moments(st):
    edges = st.cell.direct / np.linalg.norm(st.cell.direct, axis=1)[:, None]
    return np.array([a.moment @ edges for a in st.atoms if a.magnetic])


@pytest.mark.parametrize("angle", [0, 37])
def test_a_refinement_with_the_relations(tmp_path, angle):
    """Data of a structure turned by an angle about the free axis: the project finds the size and
    the angle, with one parameter for each."""
    out = tmp_path / "m"
    assert main(["spin-models", project(tmp_path, "Mn3Sn"), "--atoms", "Mn=Mn2+", "--kinds",
                 "coplanar", "--angles", "--moment", "2", "-o", str(out)]) == 0
    model = min((m for m in family("Mn3Sn").models([2]) if len(m.basis) == 1),
                key=lambda m: m.name)
    projects = [(n, Project.load(n)) for n in sorted(out.iterdir())]
    path, p, t = next((n, p, t) for n, p in projects for t in model.turned
                      if "refine" in p.doc and t.free == (angle > 0)
                      and same(p.structure, t, 2.0))
    names = set(p.doc["refine"]["parameters"])
    assert names == ({"M_Mn", "turn"} if angle else {"M_Mn"})
    truth = Project.load(path).structure
    Q = about(t.about, np.radians(angle)) if angle else np.eye(3)
    edges = truth.cell.direct / np.linalg.norm(truth.cell.direct, axis=1)[:, None]
    for a in truth.atoms:
        if a.magnetic:
            a.moment = 1.4 * a.moment @ edges @ Q.T @ np.linalg.inv(edges)
    H = generate(truth, .6)
    I = truth.intensity(H)[0]
    s = .01 * I + 1e-4 * I.max()
    I = I + s * np.random.default_rng(1).normal(size=len(I))
    r = p.refinement(Reflections(H, I, s, np.ones(len(H), int)))
    result = r.refine()
    assert result.converged and result.goof == pytest.approx(1, abs=.12)
    assert result.values["M_Mn"] == pytest.approx(2.8, abs=4 * result.esds["M_Mn"])
    if angle:
        assert result.values["turn"] == pytest.approx(37, abs=4 * result.esds["turn"])
    assert abs(moments(r.structure) - moments(truth)).max() < .1


def same(st, turned, moment):
    want, _ = turned.structure(moment, {"Mn": "Mn2+"})
    have = moments(st)
    return have.shape == moments(want).shape and np.allclose(have, moments(want), atol=1e-4)


def test_the_command(tmp_path, capsys):
    path, out = project(tmp_path, "Mn3Sn"), tmp_path / "m"
    base = ["spin-models", path, "--atoms", "Mn=Mn2+"]
    assert main([*base, "--kinds", "collinear", "coplanar", "--absent", "0,0,1", "--seen",
                 "1,0,1", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "BNS 63.463 Cmc'm', across [0 0 1]; explains the absence" in text
    assert "non-coplanar" not in text and "--angles" in text
    files = sorted(out.iterdir())
    assert files and f"wrote {len(files)} projects" in text
    for f in files:
        p = Project.load(f)
        assert np.allclose(np.linalg.norm(moments(p.structure), axis=1), 1, atol=1e-4)
    assert main([*base, "-o", str(out)]) != 0
    assert "exists" in "".join(capsys.readouterr())
    relaxed = tmp_path / "r"
    assert main([*base, "--kinds", "coplanar", "--relaxed", "-o", str(relaxed)]) == 0
    assert not any("equations" in (yaml.safe_load(open(f)).get("refine") or {})
                   for f in relaxed.iterdir())
    assert main([*base, "--times", "2", "--kinds", "collinear", "--seen", ".5,0,0"]) == 0
    assert "magnetic cell a, 2b, c: 2 primitive cells" in capsys.readouterr().out
    assert main([*base, "--kinds", "collinear", "--seen", "1/2,0,0"]) == 1
    assert "none of these" in capsys.readouterr().out


def test_two_sites_and_mistakes(tmp_path, capsys):
    path = project(tmp_path, "two")
    assert main(["spin-models", path, "--atoms", "Fe=Fe3+", "Cr=Cr3+", "-o",
                 str(tmp_path / "m"), "--kinds", "collinear"]) == 0
    assert "1 Fe, 1 Cr" in capsys.readouterr().out
    for more, what in [(["--atoms", "Co"], "no atom Co"), (["--atoms", "Fe", "-o", "x"], "ion"),
                       (["--atoms", "Fe", "--times", "20"], "up to 12"),
                       (["--atoms", "Fe", "--times", "2", "-k", "0", "0", "1/2"], "not both"),
                       (["--atoms", "Fe", "--moment", "0"], "length")]:
        assert main(["spin-models", path, *more]) != 0
        assert what in "".join(capsys.readouterr())


def test_a_powder(tmp_path):
    """The relations carry the name of the phase, and the nuclear pattern stays."""
    x = np.linspace(10, 90, 1601)
    np.savetxt(tmp_path / "a.xy", np.column_stack([x, 100 + 0 * x]))
    cell, group, atoms = CRYSTALS["CoTa3S6"]
    dump({"phases": [{"name": "A", "cell": cell, "symmetry": group, "atoms": [
        {"label": n, "element": n, "x": list(v), "U": .01} for n, v in atoms.items()]}],
        "patterns": [{"name": "N", "file": "a.xy", "radiation": "neutron", "wavelength": 1.8,
                      "profile": {"U": .02, "V": -.01, "W": .03}, "background": [1.0],
                      "phases": {"A": {"scale": 1.0}}}],
        "refine": {"free": [["*:scale"]]}}, tmp_path / "a.yaml")
    base = ["spin-models", str(tmp_path / "a.yaml"), "--atoms", "Co=Co2+", "--kinds",
            "non-coplanar", "-k", "1/2", "0", "0", "-k", "0", "1/2", "0"]
    assert main([*base, "--moment", "1e-4", "-o", str(tmp_path / "s")]) == 0
    assert main([*base, "--moment", "3", "-o", str(tmp_path / "m")]) == 0
    before = Project.load(tmp_path / "a.yaml").refinement().calculate()[0]
    for f in sorted((tmp_path / "s").iterdir()):
        p = Project.load(f)
        assert p.doc["refine"]["parameters"] == {"A:M_Co": pytest.approx(1e-4)}
        after = p.refinement().calculate()[0]
        assert abs(after - before).max() < 1e-3 * abs(before).max()
        magnetic = Project.load(tmp_path / "m" / f.name).refinement()
        y = magnetic.calculate()[0]
        assert abs(y - before).max() > 1e-3 * abs(before).max()
        y = y + np.random.default_rng(2).normal(size=len(y)) * 1e-3 * y.max()
        np.savetxt(tmp_path / "a.xy", np.column_stack([x, y, 0 * y + 1e-3 * y.max()]))
        start = Project.load(tmp_path / "m" / f.name)
        start.settings["parameters"] = {"A:M_Co": 2.0}
        result = start.refinement().refine()
        assert result.values["A:M_Co"] == pytest.approx(3, abs=4 * result.esds["A:M_Co"])
        break
