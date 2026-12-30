"""Restraints against cctbx's residuals and derivatives, and what they do to a refinement."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.refine import Refinement
from aperiodic.restraints import Restraints, from_mogul
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

from test_riding import CELL, CENTRE, crystal_data, wavy

NAMES = ["C1", "C2", "C3", "C4", "N1"]


def chain(restraints=(), iso=("N1",), group=("x,y,z", "-x,-y,-z")):
    rng = np.random.default_rng(4)
    inv = np.linalg.inv(Cell(*CELL).direct)
    x = np.array([[0, 0, 0], [1.4, .3, .1], [2.1, 1.5, -.2], [3.5, 1.6, .4], [4.2, 2.8, .2]])
    U = .04 + .01 * rng.normal(size=(5, 6))
    U[:, 3:] = .01 * rng.normal(size=(5, 3))
    return Structure(Cell(*CELL), SuperspaceGroup(list(group)), [
        Atom(n, n[0], CENTRE - .1 + v @ inv, .05 if n in iso else u)
        for n, v, u in zip(NAMES, x, U)], "xray", .71, restraints=list(restraints))


def cartesian(st):
    return [tuple(a.x @ st.cell.direct) for a in st.atoms]


def rows(st):
    delta, esd, J, share = Restraints(st).evaluate()
    if st.restraints[0].get("shear"):                 # its two axes across the bond are arbitrary
        delta, J = np.array([(delta**2).sum() / 2]), (delta @ J)[None]
        return delta, J, 0.0
    return delta, J, float((share * delta**2 / esd**2).sum())


SPECS = [
    {"distance": 1.5, "atoms": [["C1", "C2"], ["C2", "C3 2_665"]]},
    {"distance": "equal", "atoms": [["C1", "C2"], ["C2", "C3"], ["C3", "N1"]]},
    {"angle": 115, "atoms": [["C1", "C2", "C3"]]},
    {"angle": "equal", "atoms": [["C1", "C2", "C3"], ["C2", "C3", "C4"]]},
    {"torsion": 178, "atoms": [["C1", "C2", "C3", "C4"]]},
    {"chiral": 1.5, "atoms": [["C2", "C1", "C3", "N1"]]},
    {"planar": ["C1", "C2", "C3", "C4", "N1"]},
    {"similar_U": ["C*", "N1"], "within": 2.8}, {"rigid_bond": "*"},
    {"rigid_bond": ["C*"], "shear": True, "esd": .004}, {"isotropic_U": ["C2", "C4", "N1"]},
    {"sum": {"C1.occ": 1, "C2.occ": .5}, "value": 1.4}]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: " ".join(map(str, list(s.items())[0]))[:24])
@pytest.mark.parametrize("modulated", [False, True])
def test_derivatives(spec, modulated):
    st = chain([spec])
    if modulated:
        old = st
        rng = np.random.default_rng(2)
        for a in old.atoms:
            a.disp = .005 * rng.normal(size=(1, 2, 3))
            a.names = a._names()
        st = Structure(old.cell, SuperspaceGroup(["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"],
                                                 q=[.31, .12, .43]), old.atoms, "xray", .71,
                       restraints=[spec])
    delta, J, _ = rows(st)
    start, h = st.get(), 1e-6
    for k in range(len(st.names)):
        value = []
        for sign in (1, -1):
            p = start.copy()
            p[k] += sign * h
            st.set(p)
            value.append(-rows(st)[0])
        assert np.allclose((value[0] - value[1]) / 2 / h, J[:, 9 + k], atol=2e-4, rtol=1e-5)
        st.set(start)
    for k in range(6):
        value = []
        for sign in (1, -1):
            p = np.array(CELL, float)
            p[k] += sign * 1e-5
            st.cell = Cell(*p)
            value.append(-rows(st)[0])
        st.cell = Cell(*CELL)
        assert np.allclose((value[0] - value[1]) / 2e-5, J[:, k], atol=2e-4, rtol=1e-5)


def test_geometry_is_that_of_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import geometry_restraints as g
    from cctbx.array_family import flex
    x = cartesian(chain())
    n = {k: i for i, k in enumerate(NAMES)}

    def ours(spec):
        return rows(chain([spec]))[2]
    bond = g.bond([x[0], x[1]], 1.5, 1 / .02**2)
    assert ours({"distance": 1.5, "atoms": [["C1", "C2"]]}) == pytest.approx(bond.residual())
    angle = g.angle(x[:3], 115, 1 / 4)
    assert ours({"angle": 115, "atoms": [NAMES[:3]]}) == pytest.approx(angle.residual())
    torsion = g.dihedral(x[:4], 178, 1 / 25)
    assert ours({"torsion": 178, "atoms": [NAMES[:4]]}) == pytest.approx(torsion.residual())
    chiral = g.chirality([x[k] for k in (1, 0, 2, 4)], 1.5, False, 1 / .1**2)
    assert ours({"chiral": 1.5, "atoms": [["C2", "C1", "C3", "N1"]]}) == pytest.approx(chiral.residual())
    plane = g.planarity(flex.vec3_double(x), flex.double([1 / .02**2] * 5))
    assert ours({"planar": NAMES}) == pytest.approx(plane.residual())
    pairs = [("C1", "C2"), ("C2", "C3"), ("C3", "N1")]
    alike = g.bond_similarity(
        flex.vec3_double(x), g.bond_similarity_proxy([[n[a], n[b]] for a, b in pairs],
                                                     flex.double([1 / .02**2] * 3)))
    # cctbx divides by the sum of the weights
    assert ours({"distance": "equal", "atoms": pairs}) == pytest.approx(3 / .02**2 * alike.residual())


def test_displacement_is_that_of_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import adp_restraints as r
    from cctbx import adptbx, uctbx
    st = chain(iso=())
    cell = uctbx.unit_cell(CELL)
    U = [adptbx.u_cif_as_u_cart(cell, tuple(a.U)) for a in st.atoms]
    x = cartesian(st)

    def ours(spec):
        return rows(chain([spec], iso=()))[2]
    pairs = [(i, i + 1) for i in range(4)]
    assert ours({"similar_U": NAMES}) == pytest.approx(sum(
        r.adp_similarity([U[i], U[j]], 1 / .04**2).residual() for i, j in pairs))
    bonds = pairs + [(i, i + 2) for i in range(3)]
    rigid = {(i, j): r.rigid_bond([x[i], x[j]], [U[i], U[j]], 1 / .01**2) for i, j in bonds}
    assert ours({"rigid_bond": NAMES}) == pytest.approx(sum(v.residual() for v in rigid.values()))
    assert ours({"isotropic_U": NAMES}) == pytest.approx(sum(
        r.isotropic_adp(u, 1 / .1**2).residual() for u in U))


def test_a_shear_restraint_vanishes_for_a_rigid_body():
    """Zero for a body that only translates."""
    st = chain([{"rigid_bond": NAMES, "shear": True}], iso=())
    for a in st.atoms:
        a.U = st.atoms[0].U.copy()
    assert rows(st)[0][0] == pytest.approx(0, abs=1e-20)
    assert rows(chain([{"rigid_bond": NAMES, "shear": True}], iso=()))[0][0] > 1e-6


def test_a_restraint_counts_as_much_as_its_esd_says():
    """One bond, no information from the data on it apart from its own esd: the refined value is
    the weighted mean, and its variance the combined one."""
    truth = chain(group=("x,y,z", "-x,-y,-z"))
    data = crystal_data(truth, dmin=1.0, noise=1.0)
    from aperiodic.geometry import Geometry

    def refine(restraints):
        st = chain(restraints)
        r = Refinement(st, data, scale=1.0, fix=["*.occ"])
        out = r.refine(tolerance=1e-4)
        assert out.converged
        bond = [b for b in Geometry.of(r).neighbours(0, 1.8) if b.image.atom == 1][0]
        return out, bond.distance[1]
    free, (d0, s0) = refine([])
    out, (d1, s1) = refine([{"distance": d0 + s0, "esd": s0, "atoms": [["C1", "C2"]]}])
    assert d1 == pytest.approx(d0 + s0 / 2, abs=.02 * s0)
    assert s1 == pytest.approx(s0 / np.sqrt(2), rel=.02)
    (what, target, value, esd), = out.restraints
    assert what == "distance C1-C2" and value == pytest.approx(d1) and esd == s0
    tight, (d2, s2) = refine([{"distance": d0 + .05, "esd": 1e-5, "atoms": [["C1", "C2"]]}])
    assert d2 == pytest.approx(d0 + .05, abs=2e-5) and tight.wR2 > free.wR2


def test_a_modulated_distance_counts_once():
    st = wavy()
    st.restraints = [{"distance": 1.5, "atoms": [["C0", "N0"]]}]
    _, esd, J, share = Restraints(st).evaluate()
    assert len(share) == 24 and share.sum() == pytest.approx(1)
    st.restraints = [{"distance": "equal", "atoms": [["C0", "N0"], ["C0", "N1"]]}]
    assert Restraints(st).evaluate()[3].sum() == pytest.approx(2)


@pytest.mark.parametrize("bad, message", [
    ({"esd": .1}, "one of"), ({"distance": 1, "atoms": [["C1"]]}, "groups of 2"),
    ({"distance": 1, "atoms": [["C1", "C9"]]}, "no atom"),
    ({"distance": "equal", "atoms": [["C1", "C2"]]}, "more than one"),
    ({"planar": ["C1", "C2", "C3"]}, "plane"), ({"sum": {"C1.w": 1}, "value": 1}, "parameter"),
    ({"similar_U": ["X*"]}, "matches no atom"), ({"rigid_bond": ["C1", "C4"]}, "nothing"),
    ({"distance": 1, "atoms": [["C1", "C2"]], "esd": -1}, "positive"),
    ({"distance": 1, "atoms": [["C1", "C2"]], "within": 3}, "belong")])
def test_what_makes_no_sense_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        Restraints(chain([bad]))


MOGUL = """Type,Fragment,Classification,No. of hits,Query value,Mean,Std. dev.,|z-score|
bond,C1 C2,Not unusual (enough hits),210,1.43,1.520,0.012,2.1
bond,C2 C3,Not unusual (enough hits),180,1.42,1.520,0.012,2.0
"bond",C3 C4,"No hits, or too few",0,1.51,,,
bond,C1 X9,Not unusual (enough hits),180,1.42,1.520,0.012,2.0
bond,C1 N1,Not unusual (enough hits),180,1.42,1.470,0.012,2.0
angle,C2 C3 C4,Unusual (enough hits),75,118.2,112.10,2.4,2.5
torsion,C1 C2 C3 C4,Not unusual (enough hits),75,170,178,3,1
"""


def test_a_table_of_mogul(tmp_path, capsys):
    found, out = from_mogul(MOGUL, chain())
    assert found == [{"distance": 1.52, "esd": .012, "atoms": [["C1", "C2"], ["C2", "C3"]]},
                     {"angle": 112.1, "esd": 2.4, "atoms": [["C2", "C3", "C4"]]}]
    assert [line.split(":")[0] for line in out] == ["bond C3 C4", "bond C1 X9", "bond C1 N1",
                                                    "torsion C1 C2 C3 C4"]
    assert Restraints(chain(found)).report()[0][:2] == ("distance C1-C2", 1.52)
    with pytest.raises(ValueError, match="Mogul"):
        from_mogul("a,b\n1,2\n", chain())
    project = {"cell": list(CELL), "radiation": "xray", "wavelength": .71, "symmetry": "P -1",
               "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(), "U": .05}
                         for a in chain().atoms]}
    (tmp_path / "powder.yaml").write_text(yaml.safe_dump({
        "phases": [{"name": "A", **{k: project[k] for k in ("cell", "symmetry", "atoms")}}],
        "patterns": [{"file": "a.xy", "radiation": "xray", "wavelength": 1.54}]}))
    np.savetxt(tmp_path / "a.xy", np.c_[np.arange(10, 20, .1), np.ones(100)])
    (tmp_path / "m.csv").write_text(MOGUL)
    names = [str(tmp_path / n) for n in ("powder.yaml", "m.csv", "new.yaml")]
    assert main(["restrain", *names]) == 0
    assert "2 distances and 1 angles" in capsys.readouterr().out
    new = yaml.safe_load((tmp_path / "new.yaml").read_text())
    assert new["phases"][0]["restraints"] == found
