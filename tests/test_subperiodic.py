"""Layer and rod groups: against spglib in random axes and on slabs cut from random crystals, against
published ones of two-dimensional crystals, chains and surfaces, and by hand."""
import itertools

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.lookup import suited
from aperiodic.subperiodic import (LAYERS, RODS, Lines, Planes, _operations, name_rod, named,
                                   of_slab)
from aperiodic.symmetry import Operation, SuperspaceGroup


def group(symbol):
    ops = SuperspaceGroup.from_symbol(symbol).operations
    return ops, suited(ops).direct


def moved(ops, U, origin):
    """The operations in the axes U (rows, in the old axes) and from another origin."""
    inv, new = np.linalg.inv(U).T, []
    for op in ops:
        R = np.eye(4, dtype=int)
        R[:3, :3] = np.round(inv @ op.R3 @ U.T)
        new.append(Operation(R, np.array([*inv @ (op.R3 @ origin + op.v[:3] - origin), 0])))
    return new


def standard(part, symbol):
    """Do the axes and the origin of a `Part` take its operations to those of the table?"""
    table, rows = {}, part.rows
    if part.kind == "rod":               # their first two axes are at right angles, of length 1
        B = suited(_operations(symbol)).direct
        rows = np.vstack([(B / np.linalg.norm(B, axis=1)[:, None])[:2], [0, 0, 1]]) @ rows
    P = rows.T
    for op in _operations(symbol):
        table.setdefault(op.R3.tobytes(), []).append(op.v[:3])
    free = [0, 1] if part.kind == "layer" else [2]       # translations along these only
    for W, w, _ in part.operations:
        R = np.linalg.solve(P, W @ P)
        v = np.linalg.solve(P, W @ part.origin + w - part.origin)
        near = np.round(R).astype(int)
        assert abs(R - near).max() < 1e-6 and near.tobytes() in table
        d = np.array(table[near.tobytes()]) - v
        d[:, free] -= np.round(d[:, free])
        assert abs(d).max(axis=1).min() < 1e-6
    assert len(part.operations) == len(table)


@pytest.mark.parametrize("number", range(1, 81))
def test_every_layer_group_in_other_axes(number):
    spglib = pytest.importorskip("spglib")
    rng = np.random.default_rng(number)
    ops = _operations(LAYERS[number - 1])
    U = np.eye(3, dtype=int)
    for _ in range(3):
        i = rng.integers(2)
        U[i] += rng.integers(-1, 2) * U[1 - i]
    U[2] *= rng.choice([1, -1])
    origin = np.array([*rng.uniform(size=2), 0.0])
    new, D = moved(ops, U, origin), U @ suited(ops).direct
    part = Planes(new, D, (0, 0, 1)).group(0)
    assert part.number == number
    standard(part, LAYERS[number - 1])
    D = np.array([D[0], D[1], 30 * np.cross(D[0], D[1]) / np.linalg.norm(np.cross(D[0], D[1]))])
    if number > 7:                       # an oblique cell only where the group has one
        D[:2] = (U @ suited(ops).direct)[:2]
    places, kinds = [], []
    for k in range(3):
        x = rng.uniform(size=3) * [1, 1, .1]
        places += [op.R3 @ x + op.v[:3] for op in new]
        kinds += [k] * len(new)
    found = spglib.get_layergroup((D, places, kinds), aperiodic_dir=2, symprec=1e-4)
    assert found.number == number


@pytest.mark.parametrize("number", range(1, 76))
def test_every_rod_group_in_its_own_axes(number):
    ops = _operations(RODS[number - 1])
    lines = Lines(ops, suited(ops).direct, (0, 0, 1))
    part = lines.group((0, 0, 0))
    assert part.number == number
    standard(part, RODS[number - 1])


def test_letters_of_the_positions_are_those_of_spglib():
    spglib = pytest.importorskip("spglib")
    rng = np.random.default_rng(1)
    count = 0
    for number in range(1, 81, 3):
        table = named(f"layer {number}")
        D = table.cell.direct.copy()
        D[2] = [0, 0, 40]
        general = table.positions[-1].points
        for p in table.positions:
            places, kinds = [], []
            for k in range(3):
                x = rng.uniform(size=3) * [1, 1, .2]
                places += [R @ x + v for R, v, _ in general]
                kinds += [k] * len(general)
            x = p.shift + np.array([.1134, .2718, .0537])[:len(p.rows)] @ p.rows
            first = len(places)
            places += [R @ x + v for R, v, _ in p.points]
            kinds += [9] * len(p.points)
            found = spglib.get_symmetry_layerdataset((D, places, kinds), aperiodic_dir=2,
                                                     symprec=1e-4)
            assert (found.number, found.wyckoffs[first]) == (number, p.letter), p.text
            count += 1
    assert count > 120


@pytest.mark.parametrize("symbol", ["P 1 21/c 1", "C 1 2/c 1", "P n m a", "F d d 2", "I 41/a m d:2",
                                    "P 42/m n m", "R -3 c:H", "P 63/m m c", "P a -3", "F d -3 m:2",
                                    "I -4 3 d"])
def test_planes_against_slabs_cut_from_a_crystal(symbol):
    """Atoms at random places in the space group; spglib names what lies near the plane."""
    spglib = pytest.importorskip("spglib")
    rng = np.random.default_rng(5)
    ops, D = group(symbol)
    cells = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    crystal = [np.array([op.R3 @ x + op.v[:3] for op in ops]) % 1
               for x in rng.uniform(size=(5, 3))]
    for h in [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)]:
        planes = Planes(ops, D, h)
        for s, part in planes.sections:
            standard(part, LAYERS[part.number - 1])
            s = .1234567 * planes.step if s is None else s
            named_so = []
            for half in (4.0, 5.3, 6.7):         # a thin slab may have more symmetry
                half, places, kinds = max(half, planes.spacing / 2), [], []
                for k, x in enumerate(crystal):
                    y = (x[:, None] + cells).reshape(-1, 3)
                    d = (y @ planes.h - s) * planes.spacing / planes.step
                    q = y[abs(d) < half] @ np.linalg.inv(planes.axes)
                    q = np.column_stack([q[:, :2] % 1 % (1 - 1e-7), d[abs(d) < half] / 60])
                    q = np.unique(q.round(7), axis=0)
                    places += list(q)
                    kinds += [k] * len(q)
                A = planes.axes @ D
                A[2] *= 60 / np.linalg.norm(A[2])
                found = spglib.get_layergroup((A, places, kinds), aperiodic_dir=2, symprec=1e-3)
                named_so.append(found and found.number)
                if part.number in named_so:
                    break
            assert part.number in named_so, (h, s)


@pytest.mark.parametrize("symbol", ["P 1 21/c 1", "P n m a", "I 41 2 2", "P 41 21 2", "P 43 21 2",
                                    "P 32 2 1", "P 61 2 2", "P 65 2 2", "I a -3 d", "F d -3 m:2"])
def test_axes_and_origin_of_every_line(symbol):
    ops, D = group(symbol)
    for u in [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)]:
        for _, part in Lines(ops, D, u).sections:
            standard(part, RODS[part.number - 1])
            assert np.linalg.det(part.rows @ D) > 0


@pytest.mark.parametrize("one, other", [("p 41", "p 43"), ("p 31 1 2", "p 32 1 2"),
                                        ("p 61", "p 65"), ("p 62 2 2", "p 64 2 2")])
def test_right_and_left_screws_stay_apart(one, other):
    assert named(f"rod {one}").number != named(f"rod {other}").number
    for symbol in (one, other):
        ops = _operations(symbol)
        U = np.diag([1, -1, -1])
        if symbol[2] != "4":                 # axes at 120 degrees
            U[1] = -1, -1, 0
        turned = moved(ops, U, np.zeros(3))                  # upside down: the same hand
        part = Lines(turned, U @ suited(ops).direct, (0, 0, 1)).group((0, 0, 0))
        assert part.symbol == symbol


def test_a_rod_group_that_is_none_is_refused():
    with pytest.raises(ValueError, match="rod group"):
        name_rod([(np.eye(2), 1, .3)])


# Published ones --------------------------------------------------------------------------------
HEAD = "radiation: xray\nwavelength: 1.54\n"
P1 = 'symmetry: ["x1,x2,x3,x4,+1"]\n'


def job(tmp_path, cell, symmetry, atoms):
    text = f"cell: {list(cell)}\n{symmetry}{HEAD}atoms:\n"
    for n, (element, place) in enumerate(atoms, 1):
        text += f"- {{label: {element}{n}, element: {element}, x: {list(place)}, U: 0.005}}\n"
    path = tmp_path / "job.yaml"
    path.write_text(text)
    return str(path)


def run(capsys, *words):
    assert not main([str(w) for w in words])
    return capsys.readouterr().out


HEXAGONAL = 90, 90, 120
T, S = 1 / 3, 2 / 3
FLAT = {
    "graphene": ((2.46, 2.46, 20, *HEXAGONAL), [("C", (T, S, .3)), ("C", (S, T, .3))],
                 "80 p 6/m m m"),
    "boron nitride": ((2.50, 2.50, 20, *HEXAGONAL), [("B", (T, S, .3)), ("N", (S, T, .3))],
                      "78 p -6 m 2"),
    "MoS2, 1H": ((3.16, 3.16, 20, *HEXAGONAL),
                 [("Mo", (.3334, .6666, .31)), ("S", (S, T, .3882)), ("S", (S, T, .2318))],
                 "78 p -6 m 2"),
    "TaS2, 1T": ((3.36, 3.36, 20, *HEXAGONAL),
                 [("Ta", (0, 0, .31)), ("S", (T, S, .386)), ("S", (S, T, .234))], "72 p -3 m 1"),
    "MoSSe, Janus": ((3.25, 3.25, 20, *HEXAGONAL),
                     [("Mo", (T, S, .31)), ("S", (S, T, .388)), ("Se", (S, T, .225))],
                     "69 p 3 m 1"),
    "FeSe": ((3.77, 3.77, 20, 90, 90, 90),
             [("Fe", (0, 0, .3)), ("Fe", (.5, .5, .3)), ("Se", (0, .5, .373)),
              ("Se", (.5, 0, .227))], "64 p 4/n m m"),
}


@pytest.mark.parametrize("name", FLAT)
def test_two_dimensional_crystals(name, tmp_path, capsys):
    cell, atoms, expected = FLAT[name]
    out = run(capsys, "section", job(tmp_path, cell, P1, atoms), "--slab")
    assert f"layer group {expected}: axes" in out
    assert ("faces are different" in out) == ("Janus" in name)
    assert "less than" not in out


PHOSPHORENE = ((4.38, 20, 3.31, 90, 90, 90),
               [("P", (.084, .553, 0)), ("P", (.416, .553, .5)), ("P", (.916, .447, 0)),
                ("P", (.584, .447, .5))])


def test_phosphorene_lies_across_b(tmp_path, capsys):
    path = job(tmp_path, PHOSPHORENE[0], P1, PHOSPHORENE[1])
    out = run(capsys, "section", path, "--slab", "--plane", "0,1,0")
    assert "layer group 42 p m a n" in out and "2.120 A thick" in out
    assert "a = 3.3100, b = 4.3800 A" in out


def test_a_slab_that_is_searched_stays_in_its_own_axes(tmp_path, capsys):
    """MoS2 at the height 0.31, in a cell twice as long as it need be."""
    cell, atoms, _ = FLAT["MoS2, 1H"]
    double = [(e, (x / 2 + t, y, z)) for e, (x, y, z) in atoms for t in (0, .5)]
    path = job(tmp_path, (2 * cell[0], *cell[1:]), P1, double)
    out = run(capsys, "section", path, "--slab", "--operations")
    assert "layer group 78 p -6 m 2" in out and "a = 3.1600, b = 3.1600 A" in out
    assert "0.31" in next(line for line in out.splitlines() if "origin" in line)
    assert "  x,y,-z+0.62   turned over" in out
    assert out.count("turned over") == 6 and "1/2*y" in out


def test_a_slab_without_a_search_keeps_the_group_that_is_given(tmp_path, capsys):
    cell, atoms, _ = FLAT["graphene"]
    out = run(capsys, "section", job(tmp_path, cell, P1, atoms), "--slab", "--shift", 0,
              "--operations")
    assert "layer group 1 p 1" in out and out.rstrip().endswith("x,y,z")


def test_a_slab_without_empty_space_is_reported(tmp_path, capsys):
    path = job(tmp_path, (4.594, 4.594, 2.959, 90, 90, 90), 'symmetry: "P 42/m n m"\n',
               [("Ti", (0, 0, 0)), ("O", (.305, .305, 0))])
    assert "less than 4 A" in run(capsys, "section", path, "--slab")


def test_rutile_110(tmp_path, capsys):
    """The planes through Ti and through the bridging O carry a slab with two equal faces."""
    path = job(tmp_path, (4.594, 4.594, 2.959, 90, 90, 90), 'symmetry: "P 42/m n m"\n',
               [("Ti", (0, 0, 0)), ("O", (.305, .305, 0))])
    out = run(capsys, "section", path, "--plane", "1,1,0")
    assert "x+y = s; after 1 in s, 3.2484 A" in out
    rows = [line.split() for line in out.splitlines()]
    assert [r[:6] for r in rows if r[:1] == ["0"]] == [["0", "37", "p", "m", "m", "m"]]
    assert any(line.split()[:1] == ["0"] and "Ti1 O2" in line for line in out.splitlines())
    assert any(r[:7] == ["any", "other", "23", "p", "m", "m", "2"] for r in rows)


def test_the_helix_of_selenium():
    """Chains of P 31 2 1 along c: 31 1 2 about the axis, and only the screw at 1/3,2/3."""
    ops, D = group("P 31 2 1")
    lines = Lines(ops, D, (0, 0, 1))
    assert lines.group((0, 0, 0)).number == 47
    part = lines.group((1 / 3, 2 / 3, 0))
    assert part.number == 43 and not part.turned_over and len(part.others) == 2


def test_the_layers_of_molybdenite():
    ops, D = group("P 63/m m c")
    planes = Planes(ops, D, (0, 0, 1))
    assert [round(s, 9) for s in planes.special] == [0, .25, .5, .75]
    assert planes.group(.25).number == 78        # one sandwich
    assert planes.group(0).number == 72          # two of them: the middle is a centre
    assert planes.group(.1).number == 69


def test_a_centred_lattice_repeats_earlier():
    ops, D = group("F m -3 m")
    assert Planes(ops, D, (0, 0, 1)).step == pytest.approx(.5)
    assert Planes(ops, D, (1, 1, 1)).step == pytest.approx(1)
    assert Lines(ops, D, (1, 1, 0)).u.tolist() == [.5, .5, 0]


def test_an_operation_through_the_middle_of_a_slab():
    """Two atoms related by a centre; the turned-over half counts only within the tolerance."""
    ops, D = group("P -1")
    places = [(.1, .2, .05), (.9, .8, .95)]
    assert of_slab(ops, D, places).part.number == 2
    assert of_slab(ops, D, [*places, (.3, .3, .4)]).part.number == 1


# As tables -------------------------------------------------------------------------------------
def test_a_layer_group_as_in_the_tables(capsys):
    out = run(capsys, "group", "layer 64", "--at", "0,0,1/2")
    assert "layer group 64, p 4/n m m" in out
    assert "  0,0,1/2" in out and "0,0,-1/2" in out       # z is not periodic
    table = named("layer p 4/n m m")
    assert table.number == 64 and sum(p.multiplicity == 8 for p in table.positions) == 3
    assert named("rod 38").number == 38


def test_properties_of_a_layer(capsys):
    """MoS2 is piezoelectric in its plane with one constant; graphene is not."""
    out = run(capsys, "tensor", "layer 78", "piezoelectric")
    assert "layer group 78, p -6 m 2" in out and "piezoelectric, 1 free" in out
    assert "d112 -d112     0     0     0     0" in out
    assert "piezoelectric, 0 free" in run(capsys, "tensor", "layer 80", "piezoelectric")


@pytest.mark.parametrize("words, message", [
    (["section", "14"], "give --plane"),
    (["section", "14", "--plane", "1,x,0"], "three numbers"),
    (["section", "14", "--plane", "0,0,0"], "three whole numbers"),
    (["section", "14", "--plane", "0,0,1", "--line", "0,0,1"], "give --plane"),
    (["section", "14", "--slab"], "with atoms"),
    (["section", "14", "--slab", "--line", "0,0,1"], "--slab"),
    (["group", "layer 81"], "1 to 80"),
    (["group", "rod p9"], "no rod group is called"),
])
def test_refusals(words, message, capsys):
    assert main(words)
    streams = capsys.readouterr()
    assert message in streams.out + streams.err
