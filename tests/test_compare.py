"""Structures compared, described anew and brought to the standard setting. References: cctbx's
Euclidean normalisers; the example of COMPSTRU, two descriptions of Pb3(PO4)2 whose axes are known;
the operations of the tables; and that no description changes an intensity."""
import gemmi
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.likeness import compare, distortion, parts, strain
from aperiodic.magnetic_groups import _key, identify, named, standard, table
from aperiodic.normalizer import Normalizer
from aperiodic.project import Project, dump, structure_from
from aperiodic.symmetry import Operation, SuperspaceGroup, parse_operation
from aperiodic.transform import axes_name, difference, parse_axes, transformed

CELLS = {1: (5.1, 6.3, 7.7, 81, 97, 103), 3: (5.1, 6.3, 7.7, 90, 107, 90),
         16: (5.1, 6.3, 7.7, 90, 90, 90), 75: (5.1, 5.1, 7.7, 90, 90, 90),
         143: (5.1, 5.1, 7.7, 90, 90, 120), 195: (5.1, 5.1, 5.1, 90, 90, 90)}


def cell_of(number):
    return Cell(*CELLS[max(k for k in CELLS if k <= number)])


def atom(label, *x, **more):
    return {"label": label, "element": label.rstrip("0123456789"), "x": list(x), "U": .01, **more}


def random_structure(symmetry, number, atoms=("Fe", "O1", "O2"), moment=None, seed=3):
    rng = np.random.default_rng(seed)
    doc = {"cell": list(cell_of(number).parameters), "symmetry": symmetry, "radiation": "neutron",
           "atoms": [atom(a, *rng.uniform(.05, .95, 3).round(4).tolist()) for a in atoms]}
    if moment is not None:
        doc["atoms"][0] |= {"ion": "Fe3+", "moment": list(moment)}
    return doc


@pytest.mark.parametrize("part", range(5))
def test_the_descriptions_are_as_many_as_cctbx_finds(part):
    sgtbx = pytest.importorskip("cctbx.sgtbx")
    for number in range(1 + part, 231, 5):
        info = sgtbx.space_group_info(number)
        group = info.group()
        whole = sgtbx.space_group(group)
        for s in sgtbx.space_group_type(group).addl_generators_of_euclidean_normalizer(True, True):
            whole.expand_smx(s)
        shifts = np.prod([max(1, v.m) for v in info.structure_seminvariants()
                          .vectors_and_moduli()])
        ours = Normalizer(SuperspaceGroup([parse_operation(o.as_xyz()) for o in group]),
                          cell_of(number))
        want = shifts * whole.order_z() // group.order_z()
        # in these two one of cctbx's generators makes one of its shifts once more
        assert len(ours.descriptions) == want // (2 if number in (80, 198) else 1), number


def test_the_free_origins_and_the_mirror_images():
    def found(number):
        return Normalizer(SuperspaceGroup.from_symbol(gemmi.find_spacegroup_by_number(number).hm),
                          cell_of(number))
    assert found(1).free.shape == (3, 3) and found(26).free.shape == (3, 1)
    assert not found(62).free.size
    # P 21 21 21 has both hands in the same places, P 31 only one
    assert len(found(19)) * 2 == len(found(19).descriptions)
    assert not any(d.mirrored for d in found(144).descriptions)
    assert not any(d.mirrored for d in found(62).descriptions)


@pytest.mark.parametrize("symmetry, number", [
    ("P 21/c", 14), ("P n m a", 62), ("I 41/a", 88), ("R -3", 148), ("F d -3 m", 227),
    ("P 63 m c", 186)])
def test_every_description_gives_the_same_intensities(symmetry, number):
    doc = random_structure(symmetry, number)
    first = structure_from(doc)
    keys = {op.key() for op in first.group.operations}
    ours = [d for d in Normalizer(first.group, first.cell).descriptions if not d.mirrored]
    for d in ours[:6]:
        P, p = d.setting
        _, before, after, change, _ = transformed(doc, P, p)
        assert difference(before, after, change) < 1e-6
        assert {op.key() for op in after.group.operations} == keys


# The example of the workshops on COMPSTRU: the second is the first in the axes -a,-b,3a+c with the
# origin at 1/4,1/4,0, and distorted.
LEAD = [{"cell": [13.800, 5.691, 9.420, 90, 102.3, 90], "symmetry": "C 1 2/c 1",
         "atoms": [atom("Pb1", 0, .291, .25), atom("Pb2", .317, .309, .352),
                   atom("P1", .599, .241, .447), atom("O1", .643, .03, .392),
                   atom("O2", .634, .464, .374), atom("O3", .642, .28, .612),
                   atom("O4", .491, .222, .42)]}]


def test_a_known_change_of_axes_and_a_known_distortion_are_found():
    doc = LEAD[0]
    new, before, after, change, _ = transformed(doc, parse_axes("-a,-b,3a+c"), [.25, .25, 0])
    m = compare(before, after)
    assert m.largest < 1e-6 and m.distortion < 1e-6 and "the same space group" in m.symmetry
    _, _, back, second, _ = transformed(new, m.P, m.origin)
    assert np.allclose(back.cell.parameters, before.cell.parameters, atol=1e-4)
    # the atoms that are laid on each other lie at the same places
    assert all(np.allclose(p.x, p.y, atol=1e-6) for p in m.pairs)
    # a longer b, and one atom moved by 0.02 along b
    b = new["cell"][1]
    new["cell"][1] = b * 1.01
    i = [a["label"] for a in new["atoms"]].index("P1")
    new["atoms"][i]["x"][1] += .02
    m = compare(before, structure_from(new))
    e = np.sort(np.linalg.eigvalsh(m.strain))
    assert np.allclose(e, [0, 0, (1.01**2 - 1) / 2], atol=1e-5)
    assert m.distortion == pytest.approx((1.01**2 - 1) / 6, abs=1e-6)
    assert m.volume == pytest.approx(1.01, abs=1e-5)
    away = {p.first: p.away for p in m.pairs}
    assert away["P1"] == pytest.approx(.02 * b / 1, rel=.01)
    assert max(v for k, v in away.items() if k != "P1") < 1e-3
    assert m.mean == pytest.approx(.02 * b * 2 / 13, rel=.01)


@pytest.mark.parametrize("symmetry, number, axes", [
    ("P -1", 2, "a+b,b,c-a"), ("P 21/c", 14, "a,b,a+c"), ("P n m a", 62, "c,a,b"),
    ("R -3", 148, "2/3a+1/3b+1/3c,-1/3a+1/3b+1/3c,-1/3a-2/3b+1/3c"),
    ("I 41/a", 88, "a+b,b-a,c"), ("P 63 m c", 186, "b,-a-b,c")])
def test_a_disguised_structure_is_recognised(symmetry, number, axes):
    doc = random_structure(symmetry, number)
    free = [.125, .25, .0] if number != 186 else [0, 0, .137]
    _, first, second, _, _ = transformed(doc, parse_axes(axes), free)
    for a, b in ((first, second), (second, first)):
        m = compare(a, b)
        assert m.largest < 1e-4 and m.distortion < 1e-5 and not m.mirrored
        assert "the same space group" in m.symmetry


def test_the_mirror_image_is_told_from_the_structure():
    quartz = {"cell": [4.913, 4.913, 5.405, 90, 90, 120], "symmetry": "P 31 2 1",
              "atoms": [atom("Si", .4697, 0, 1 / 3), atom("O", .4135, .2669, .4524)]}
    other = {**quartz, "symmetry": "P 32 2 1",
             "atoms": [atom("Si", .4697, 0, 2 / 3), atom("O", .4135, .2669, .5476)]}
    a, b = structure_from(quartz), structure_from(other)
    assert not compare(a, a).mirrored
    m = compare(a, b)
    assert m.mirrored and m.largest < 1e-6
    doc = random_structure("P 21 21 21", 19)
    turned = {**doc, "atoms": [{**v, "x": [-x for x in v["x"]]} for v in doc["atoms"]]}
    m = compare(structure_from(doc), structure_from(turned))
    assert m.mirrored and m.largest < 1e-6
    turned = {**doc, "atoms": [{**v, "x": [.5 - v["x"][0], -v["x"][1], .5 + v["x"][2]]}
                               for v in doc["atoms"]]}
    assert not compare(structure_from(doc), structure_from(turned)).mirrored


def test_moments_go_with_the_atoms():
    symmetry = ["x,y,z,+1", "-x,-y,-z,+1", "-x,y+1/2,-z+1/2,+1", "x,-y+1/2,z+1/2,+1"]
    doc = random_structure(symmetry, 14, moment=(1.2, -.7, 2.5))
    new, first, second, change, _ = transformed(doc, parse_axes("a,-b,-a-c"), [0, .5, .5])
    assert difference(first, second, change) < 1e-6
    m = compare(first, second)
    assert m.largest < 1e-5 and m.moments < 1e-4 and not m.reversed_
    assert "the same magnetic group" in m.symmetry
    iron = next(a for a in new["atoms"] if "moment" in a)
    iron["moment"] = [-v for v in iron["moment"]]
    m = compare(first, structure_from(new))
    assert m.moments < 1e-4 and m.reversed_
    iron["moment"][1] += .3
    m = compare(first, structure_from(new))
    assert m.moments == pytest.approx(.3, abs=1e-4)
    iron = next(p for p in m.pairs if p.first == "Fe")
    assert iron.turned == pytest.approx(.3, abs=1e-4)
    del doc["atoms"][0]["moment"]
    # with 2' the turned moments are those of the crystal turned about b
    primed = random_structure([s.replace("+1/2,+1", "+1/2,-1") for s in symmetry], 14,
                              moment=(1.2, -.7, 2.5))
    other = {**primed, "atoms": [dict(a) for a in primed["atoms"]]}
    other["atoms"][0]["moment"] = [-1.2, .7, -2.5]
    m = compare(structure_from(primed), structure_from(other))
    assert m.moments < 1e-6 and not m.reversed_ and axes_name(m.P) == "-a,b,-c"
    with pytest.raises(ValueError, match="--nuclear"):
        compare(structure_from(doc), second)
    assert compare(structure_from(doc), second, moments=False).largest < 1e-5


def test_other_elements_and_what_cannot_be_compared():
    salt = {"cell": [5.64] * 3 + [90] * 3, "symmetry": "F m -3 m",
            "atoms": [atom("Na", 0, 0, 0), atom("Cl", .5, .5, .5)]}
    other = {**salt, "cell": [6.29] * 3 + [90] * 3, "atoms": [atom("K", 0, 0, 0),
                                                             atom("Cl", .5, .5, .5)]}
    m = compare(structure_from(salt), structure_from(other))
    assert m.taken == {"K": "Na"} and m.largest < 1e-9
    assert np.allclose(m.strain, np.eye(3) * ((6.29 / 5.64)**2 - 1) / 2)
    with pytest.raises(ValueError, match="no Rb"):
        compare(structure_from(salt), structure_from(other), replace={"Rb": "Na"})
    with pytest.raises(ValueError, match="different contents"):
        compare(structure_from(salt), structure_from(random_structure("P -1", 2)))
    zincblende = {**salt, "symmetry": "F -4 3 m", "atoms": [atom("Na", 0, 0, 0),
                                                            atom("Cl", .25, .25, .25)]}
    m = compare(structure_from(salt), structure_from(zincblende))
    assert m.largest > 1                                     # not the same type


def test_strain_by_hand():
    a, stretched = Cell(4, 4, 4), Cell(4.04, 3.96, 4.0, 90, 90, 89)
    e = strain(a.direct, stretched.direct)
    assert e[0, 0] == pytest.approx((1.01**2 - 1) / 2) and e[1, 1] == pytest.approx(
        (.99**2 - 1) / 2)
    assert e[0, 1] == pytest.approx(1.01 * .99 * np.cos(np.radians(89)) / 2)
    assert distortion(np.diag([.03, 0, 0])) == pytest.approx(.01)
    cubic = structure_from({"cell": [4] * 3 + [90] * 3, "symmetry": "P m -3 m",
                            "atoms": [atom("O", 0, 0, 0)]})
    keeps, breaks = parts(np.diag([.01, .01, .04]), cubic)
    assert np.allclose(keeps, .02 * np.eye(3)) and np.allclose(breaks, np.diag([-.01, -.01, .02]))


# Settings -----------------------------------------------------------------------------------
def test_every_listed_setting_goes_to_the_one_of_the_tables():
    from aperiodic.compare_commands import standard_setting
    settings = [s for s in gemmi.spacegroup_table() if s.number > 1][::9]
    for s in settings:
        reference = gemmi.get_spacegroup_reference_setting(s.number)
        # a cell of the lattice that belongs to this setting
        C = np.array(s.basisop.inverse().rot) / 24              # x(standard) = C x
        G = cell_of(s.number).direct
        there = Cell.from_reciprocal(np.linalg.inv(C.T @ G).T)
        doc = random_structure(s.xhm(), s.number)
        doc["cell"] = list(there.parameters)
        P, p = standard_setting(structure_from(doc))
        new, before, after, change, _ = transformed(doc, P, p)
        assert difference(before, after, change) < 1e-5, s.xhm()
        assert gemmi.find_spacegroup_by_name(new["symmetry"]).number == s.number
        want = SuperspaceGroup([o.triplet() for o in reference.operations()])
        same = {op.key() for op in after.group.operations} == {op.key() for op in want.operations}
        assert same or s.number in (48, 50, 59, 68, 70, 85, 86, 88, 125, 126, 129, 130, 133, 134,
                                    137, 138, 141, 142, 201, 203, 222, 224, 227, 228), s.xhm()


def test_the_symbols_of_known_magnetic_groups():
    # MnF2, Cr2O3 and NiO as in MAGNDATA (0.15, 0.59, 1.69)
    for number, name, og in (("136.499", "P4_2'/mnm'", "136.5.1156"),
                             ("167.106", "R-3'c'", "167.4.1337"), ("15.90", "C_c2/c", "12.8.73")):
        g = named(number)
        assert g.symbol == name and g.og_number == og and named(name) == g and named(og) == g
    assert named("C_c 2/c").number == "15.90" and named("Pnma").number == "62.441"
    assert named("62.999") is None and len(table()) == 1651
    assert {named(n).kind for n in ("62.441", "62.442", "62.448", "62.450")} == {1, 2, 3, 4}
    rutile = SuperspaceGroup([parse_operation(t) for t in (
        "-y+1/2,x+1/2,z+1/2,-1", "x+1/2,-y+1/2,-z+1/2,+1", "-x,-y,-z,+1")])
    assert identify(rutile.operations, np.diag([4.87, 4.87, 3.3])).number == "136.499"


@pytest.mark.parametrize("part", range(4))
def test_magnetic_groups_go_to_the_setting_of_the_tables(part):
    P0, p0 = parse_axes("c,a,b"), np.array([1 / 8, 1 / 4, 3 / 8])
    M = np.linalg.inv(P0)
    for g in table()[7 * part::29]:
        wanted = g.group().operations
        ops = []
        for op in wanted:                                    # the same in other axes
            R = np.eye(4, dtype=int)
            R[:3, :3] = np.round(M @ op.R3 @ P0)
            ops.append(Operation(R, np.append(M @ (op.v[:3] + op.R3 @ p0 - p0), 0) % 1.0, op.time))
        found, P, p = standard(ops, P0.T @ cell_of(g.family).direct)
        assert found.uni == g.uni and np.linalg.det(P) > 0
        back = np.linalg.inv(P)
        new = {_key(np.round(back @ op.R3 @ P), back @ (op.R3 @ p + op.v[:3] - p), op.time)
               for op in ops}
        assert new == {_key(op.R3, op.v[:3], op.time) for op in wanted}, str(g)


# Commands -----------------------------------------------------------------------------------
def test_the_commands(tmp_path, capsys):
    a, b, c = (str(tmp_path / f"{n}.yaml") for n in "abc")
    symmetry = ["x,y,z,+1", "-x,-y,-z,+1", "-x,y+1/2,-z+1/2,-1", "x,-y+1/2,z+1/2,-1"]
    dump(random_structure(symmetry, 14, moment=(1.2, -.7, 2.5)), a)
    assert main(["transform", a, "--axes=c,-b,a", "--origin", "1/2,0,0", "-o", b]) == 0
    assert "BNS 14.79" in capsys.readouterr().out
    assert main(["compare", a, b, "-o", c]) == 0
    out = capsys.readouterr().out
    assert "the same magnetic group" in out and "0.0000 A at most" in out
    first, third = Project.load(a).structure, Project.load(c).structure
    assert np.allclose(first.cell.parameters, third.cell.parameters, atol=1e-5)
    H = np.array([[1, 0, 2, 0], [0, 2, 1, 0], [1, -1, 3, 0], [2, 1, 1, 0]])
    assert np.allclose(first.intensity(H)[0], third.intensity(H)[0], rtol=1e-4)
    assert main(["transform", b, "--standard", "-o", c]) == 0
    capsys.readouterr()
    ops = {op.key() for op in Project.load(c).structure.group.operations}
    assert ops == {op.key() for op in named("14.79").group().operations}
    assert main(["transform", a, "--equivalent"]) == 0
    out = capsys.readouterr().out
    assert "16 equivalent descriptions" in out      # 8 origins, and the axes turned about b
    assert main(["transform", a, "--equivalent", "5", "-o", c]) == 0
    assert main(["compare", a, c]) == 0
    assert "0.0000 A at most" in capsys.readouterr().out
    assert main(["transform", a, "--equivalent", "17"]) != 0


def test_the_modes_say_how_the_cell_is_strained(tmp_path, capsys):
    a, b = (str(tmp_path / f"{n}.yaml") for n in "ab")
    dump({"cell": [3.97] * 3 + [90] * 3, "symmetry": "P m -3 m",
          "atoms": [atom("Pb", 0, 0, 0), atom("Ti", .5, .5, .5), atom("O", .5, .5, 0)]}, a)
    dump({"cell": [3.90, 3.90, 4.15, 90, 90, 90], "symmetry": "P 4 m m",
          "atoms": [atom("Pb", 0, 0, 0), atom("Ti", .5, .5, .54), atom("O1", .5, .5, .11),
                    atom("O2", .5, 0, .62)]}, b)
    assert main(["modes", b, a]) == 0
    out = capsys.readouterr().out
    e1, e3 = ((3.90 / 3.97)**2 - 1) / 2, ((4.15 / 3.97)**2 - 1) / 2
    assert f"e11 {e1:+.5f}" in out and f"e33 {e3:+.5f}" in out
    breaks = abs(e3 - e1) * (2 / 3)**.5
    assert f"{breaks:.5f} breaks it" in out
