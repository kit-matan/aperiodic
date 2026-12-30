"""Reverse Monte Carlo: boxes against direct sums, exact limits, and structures got back."""
import math

import numpy as np
import pytest
import yaml

from aperiodic import bigbox, kernels, rmc
from aperiodic.__main__ import main
from aperiodic.bigbox import Box
from aperiodic.scattering import scattering_factor

NACL = """data_nacl
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_occupancy
Na Na 0 0 0 0.01 1
Cl Cl 0.5 0 0 0.01 1
"""


@pytest.fixture
def salt(tmp_path):
    (tmp_path / "nacl.cif").write_text(NACL)
    return tmp_path


def project(folder, name="p.yaml", **doc):
    base = {"structure": "nacl.cif", "box": [3, 3, 3], "moves": {"Na": 0.1, "Cl": 0.1}, "copies": 1}
    base.update(doc)
    (folder / name).write_text(yaml.safe_dump(base))
    return folder / name


def some_box(n=60, seed=1, edge=9.0, step=0.01):
    rng = np.random.default_rng(seed)
    direct = np.array([[edge, 0, 0], [1.0, edge, 0], [-0.7, 0.9, edge]])
    return Box(direct, rng.random((n, 3)), rng.integers(0, 2, n), ["Na", "Cl"], step)


def test_the_histogram_holds_every_near_pair_once():
    box = some_box()
    h = box.histogram()
    d = box.x[:, None] - box.x[None]
    r = np.linalg.norm((d - np.round(d)) @ box.direct, axis=2)[np.triu_indices(len(box), 1)]
    assert h.sum() == (r < box.reach).sum()
    # half the smallest width: a sphere that never meets its own copies
    assert box.reach == pytest.approx(
        0.5 / np.linalg.norm(np.linalg.inv(box.direct), axis=0).max(), abs=box.step)


@pytest.mark.parametrize("radiation", ["neutron", "xray"])
def test_scattering_is_that_of_the_debye_formula(radiation):
    """F(Q) = 1/N sum b_i b_j sin(Qr)/(Qr) over the pairs within reach, less the even part."""
    box = some_box(step=0.005)
    q = np.linspace(0.8, 9, 23)
    matrix, rest = bigbox.reciprocal(box, q, radiation, np.zeros(2))
    got = matrix @ box.histogram().ravel() + rest
    b = np.array([[scattering_factor(e, np.array([v / 4 / np.pi]), radiation).real[0]
                   for v in q] for e in box.elements]) / (10 if radiation == "neutron" else 1)
    d = box.x[:, None] - box.x[None]
    r = np.linalg.norm((d - np.round(d)) @ box.direct, axis=2)
    np.fill_diagonal(r, np.inf)
    near = r < box.reach
    want = np.zeros(len(q))
    mean = box.shares @ b
    for k, v in enumerate(q):
        weight = np.outer(b[box.kind, k], b[box.kind, k])
        want[k] = (weight * near * np.sinc(np.where(near, v * r, 0) / np.pi)).sum() / len(box)
        t = np.linspace(0, box.reach, 20001)
        even = 4 * np.pi * t**2 * np.sinc(v * t / np.pi)
        want[k] -= len(box) / box.volume * mean[k] ** 2 * np.trapezoid(even, t)
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
    normal, even = bigbox.reciprocal(box, q, radiation, np.zeros(2), normal=True)
    assert normal @ box.histogram().ravel() + even == pytest.approx(got / mean**2)


def test_g_of_r_counts_atoms():
    """Around each atom of rock salt: 6 at a/2, 12 at a/sqrt 2, by the area of the peaks."""
    from aperiodic.project import structure_from
    cell = {"cell": [5.64, 5.64, 5.64, 90, 90, 90], "symmetry": "F m -3 m", "atoms": [
        {"label": "Na", "element": "Na", "x": [0, 0, 0], "U": 0.01},
        {"label": "Cl", "element": "Cl", "x": [0.5, 0, 0], "U": 0.01}]}
    crowd = rmc.fill(structure_from(cell), [3, 3, 3])
    box = crowd.box
    assert len(box) == 216 and (np.bincount(box.kind) == 108).all()
    r = np.arange(0.01, box.reach - 0.02, 0.01)
    matrix, rest = bigbox.real(box, r, "neutron", np.zeros(2))
    rho = len(box) / box.volume
    b = bigbox.lengths(box, "neutron")
    G = matrix @ box.histogram().ravel() + rest
    assert G[r < 2.5] == pytest.approx(-(box.shares @ b) ** 2)      # nothing is that near
    for low, high, many, weight in ((2.6, 3.0, 6, b[0] * b[1]),
                                    (3.8, 4.2, 12, (b[0]**2 + b[1]**2) / 2)):
        on = (r > low) & (r < high)
        area = np.sum(4 * np.pi * r[on]**2 * rho * (G[on] - rest[on])) * 0.01
        assert area == pytest.approx(many * weight, rel=0.01)
    D, less = bigbox.real(box, r, "neutron", np.zeros(2), normal=True)
    assert D @ box.histogram().ravel() + less == pytest.approx(
        4 * np.pi * r * rho * G / (box.shares @ b) ** 2)


def test_a_curve_within_the_box_is_the_one_the_box_can_have():
    """F(Q) of a sine that goes on for ever, cut at R by hand and by `within_box`."""
    q = np.arange(0.01, 40, 0.02)
    for r0, inside in ((3.0, 1.0), (14.0, 0.0)):
        F = np.sinc(q * r0 / np.pi) * np.exp(-0.005 * q**2)
        got = bigbox.within_box(q, F, 8.0)
        far = q > 1
        assert np.abs(got - inside * F)[far].max() < 0.02 * np.abs(F[far]).max()


def test_compressed_data_have_the_same_chi_square():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((300, 12)) @ rng.standard_normal((12, 80))
    y = rng.standard_normal(300)
    short = bigbox.compressed(np.column_stack([A, y]))
    assert short.shape[0] == 13
    for h in rng.standard_normal((3, 80)):
        assert np.sum((short[:, :-1] @ h - short[:, -1]) ** 2) == pytest.approx(
            np.sum((A @ h - y) ** 2))


def test_the_walk_keeps_its_books(salt):
    """After many moves histogram and curves are those of the atoms, and chi^2 has fallen."""
    r = np.arange(1, 8, 0.02)
    np.savetxt(salt / "g.txt", np.c_[r, 0.05 * np.sin(3 * r)])
    model = rmc.Reverse(rmc.load(project(salt, closest={"Na-Cl": 2.2}, data=[
        {"kind": "G", "file": "g.txt", "sigma": 0.05}])), salt)
    walk = model.walks[0]
    before = walk.costs.sum()
    walk.run(4000)
    assert 0 < walk.accepted < walk.tried
    h, m = walk.h.copy(), walk.m.copy()
    walk.reset()
    assert (h == walk.h).all()
    assert m == pytest.approx(walk.m, abs=1e-3)
    assert walk.costs.sum() < before
    # chi^2 of the few numbers is that of all points
    d = model.data[0]
    left = (d.y - d.curve(walk.h.reshape(3, -1))) / d.sigma
    assert walk.costs[0] == pytest.approx(left @ left, rel=1e-6)


def test_least_distances_and_bonds_hold(salt):
    np.savetxt(salt / "g.txt", np.c_[np.arange(1, 8, 0.1), np.zeros(70)])
    model = rmc.Reverse(rmc.load(project(
        salt, moves={"Na": 0.3, "Cl": 0.3}, closest={"Na-Na": 3.5}, bonds={"Na-Cl": [2.6, 3.0]},
        data=[{"kind": "G", "file": "g.txt", "sigma": 10.0}])), salt)
    walk = model.walks[0]
    assert len(walk.bonds.pairs) == 6 * 108
    walk.run(5000)
    r = model.bonds()["Na-Cl"]
    assert 2.6 <= r.min() < 2.65 and 2.95 < r.max() <= 3.0
    near = rmc.near(walk.box, 0, 0, 0, 3.5)
    assert not len(near) and walk.refused > 1000


def test_a_bond_moves_as_its_temperature_says(salt):
    """Two atoms on a stiff bond, no data: <(r - r0)^2> of the Boltzmann distribution."""
    box = Box(np.eye(3) * 20, [[0.5, 0.5, 0.5], [0.5, 0.5, 0.6]], [0, 0], ["Na"], 0.1)
    D, a, r0 = 40.0, 2.0, 2.0
    ties = bigbox.Bonds(np.array([[0, 1]]), np.array([[0, np.inf, D, a, r0]]))
    move = bigbox.Movers([np.array([0]), np.array([1])], np.array([0.15, 0.15]), np.zeros(2))
    walk = bigbox.Walk(box, [], move, bonds=ties, seed=3)
    seen = []
    many = 4000 if kernels.loops is None else 20000
    for _ in range(many):
        walk.run(5)
        seen.append(np.linalg.norm(box.between(0, 1)))
    r = np.linspace(1.2, 4, 4000)
    p = r**2 * np.exp(-D * (1 - np.exp(-a * (r - r0))) ** 2)
    p /= p.sum()
    mean = p @ r
    assert np.mean(seen) == pytest.approx(mean, abs=0.006)
    assert np.std(seen) == pytest.approx(math.sqrt(p @ (r - mean) ** 2), rel=0.06)


def test_molecules_stay_rigid_and_turn(salt):
    np.savetxt(salt / "g.txt", np.c_[np.arange(1, 8, 0.1), np.zeros(70)])
    dimer = NACL.replace("F m -3 m", "P 1").replace("Cl Cl 0.5 0 0", "Cl Cl 0.3 0.9 0.95")
    (salt / "nacl.cif").write_text(dimer)
    doc = rmc.load(project(salt, moves=None, molecules={"bonds": {"Na-Cl": 2.0}, "shift": 0.2,
                                                        "turn": 20},
                           data=[{"kind": "G", "file": "g.txt", "sigma": 10.0}]))
    model = rmc.Reverse(doc, salt)
    walk, crowd = model.walks[0], model.crowds[0]
    assert [len(m) for m in walk.movers.members] == [2] * 27
    ends = np.array(walk.movers.members)
    start = walk.box.between(*ends.T)
    walk.run(3000)
    now = walk.box.between(*ends.T)
    assert np.linalg.norm(now, axis=1) == pytest.approx(np.linalg.norm(start, axis=1))
    cos = (now * start).sum(1) / (start**2).sum(1)
    assert cos.min() < 0.5
    # in one piece across the faces of the box
    d = (crowd.x0[ends[:, 1]] - crowd.x0[ends[:, 0]]) @ walk.box.direct
    assert np.linalg.norm(d, axis=1).max() < 2.0


def test_order_is_found_by_swaps(salt):
    """Rock salt from the G(r) of rock salt, the atoms mixed up at the start."""
    np.savetxt(salt / "g.txt", np.c_[np.arange(1, 8.4, 0.02), np.zeros(370)])
    data = [{"kind": "G", "file": "g.txt", "sigma": 0.02, "limits": [1, 6.5]}]
    whole = rmc.Reverse(rmc.load(project(salt, data=data)), salt)
    box = whole.walks[0].box
    d = whole.data[0]
    np.savetxt(salt / "g.txt", np.c_[d.x, d.curve(box.histogram())])
    mixed = NACL.replace("Na Na 0 0 0 0.01 1\nCl Cl 0.5 0 0 0.01 1", "\n".join(
        f"{e}{k} {e} {x} 0 0 0.01 0.5" for k, x in ((1, 0), (2, 0.5)) for e in ("Na", "Cl")))
    (salt / "nacl.cif").write_text(mixed)
    model = rmc.Reverse(rmc.load(project(
        salt, moves={"Na": 0.0001}, swap={"between": ["Na", "Cl"], "share": 0.98}, data=data,
        seed=2)), salt)
    walk = model.walks[0]
    first = walk.costs[0]
    walk.run(3000 if kernels.loops is None else 40000)
    assert walk.costs[0] < 0.4 * first
    # next to each other are now different atoms, but for the walls between domains
    near = [len(rmc.near(walk.box, a, b, 2.5, 3.1)) for a, b in ((0, 0), (0, 1), (1, 1))]
    assert sum(near) == 648 and near[1] > 0.8 * 648
    assert (np.bincount(walk.box.kind) == 108).all()


def test_the_box_is_written_and_read(salt, tmp_path, capsys):
    r = np.arange(1, 8, 0.02)
    np.savetxt(salt / "g.txt", np.c_[r, 0.05 * np.sin(3 * r)])
    path = project(salt, bonds={"Na-Cl": [2.2, 3.4]}, data=[
        {"kind": "G", "file": "g.txt", "sigma": 0.05, "scale": [0.5, 2]}])
    out = tmp_path / "res"
    assert main(["rmc", str(path), "-o", str(out), "--tries", "10", "--copies", "2"]) == 0
    text = capsys.readouterr().out
    assert "216 atoms (Na 108, Cl 108)" in text and "2 copies" in text
    assert "Na-Cl: 1296 bonds" in text and "Cl-Na-Cl" in text and "around Na" in text
    for end in (".rmc6f", "_2.rmc6f", ".cif", "_cell.cif", ".png", "_distances.png",
                "_partials.txt", "_G_g.txt"):
        assert (tmp_path / f"res{end}").exists(), end
    model = rmc.Reverse(rmc.load(path), salt)
    crowd = model.crowds[0]
    rmc.read_box(tmp_path / "res.rmc6f", crowd)
    moved = (crowd.box.x - crowd.x0) @ crowd.box.direct
    assert 0.02 < np.abs(moved).max() < 1.5          # each next to its place, not a box away
    first = np.loadtxt(tmp_path / "res_partials.txt")
    assert first.shape == (crowd.box.bins, 4)
    # go on from both boxes
    assert main(["rmc", str(path), "-o", str(out), "--tries", "1", "--copies", "2", "--start",
                 str(tmp_path / "res.rmc6f"), str(tmp_path / "res_2.rmc6f")]) == 0
    # the box is a crystal: 216 atoms at the same distances
    import gemmi
    small = gemmi.read_small_structure(str(tmp_path / "res.cif"))
    assert len(small.sites) == 216 and small.cell.a == pytest.approx(3 * 5.64)
    cell = gemmi.read_small_structure(str(tmp_path / "res_cell.cif"))
    assert cell.cell.a == pytest.approx(5.64)
    assert cell.sites[0].occ == pytest.approx(1 / 27, abs=1e-4)


@pytest.mark.parametrize("change, message", [
    ({"box": [2, 2, 2], "reach": 9}, "too small"),
    ({"closest": {"Na-K": 2}}, "not a pair"),
    ({"bonds": {"Na-Cl": [1, 2]}}, "no Na-Cl between"),
    ({"moves": {"K": 1}}, "not one of"),
    ({"angles": {"Cl-Na-Cl": {"angle": 90, "strength": 1}}}, "no bonds"),
    ({"data": [{"kind": "X", "file": "g.txt"}]}, "kind is one of"),
    ({"data": [{"kind": "Bragg"}]}, "refined powder pattern"),
    ({"data": [{"kind": "G"}]}, "'file' is missing"),
    ({"data": [{"kind": "G", "file": "g.txt", "scale": [2, 1]}]}, "scale"),
    ({"temprature": 3}, "temprature"),
    ({"copies": 3, "start": ["a", "b"]}, "2 boxes for 3 copies"),
])
def test_mistakes_are_named(salt, capsys, change, message):
    np.savetxt(salt / "g.txt", np.c_[np.arange(1, 8, 0.1), np.zeros(70)])
    doc = {"data": [{"kind": "G", "file": "g.txt", "sigma": 1.0}], **change}
    assert main(["rmc", str(project(salt, **doc))]) == 2
    assert message in capsys.readouterr().err
