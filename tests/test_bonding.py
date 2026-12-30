"""Bond valences and hydrogen bonds against sums over a piece of the crystal and cctbx."""
from itertools import product

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.bonding import (Valences, _hydrogen_oxygen, hydrogen_bonds, instability, ion_charge,
                               valence_sums)
from aperiodic.cell import Cell
from aperiodic.geometry import Geometry
from aperiodic.project import structure_from, write_cif
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

from test_composite import SKEW, SWAP, crystal, document
from test_geometry import random_covariance

TABLE = """data_table
loop_
   _valence_param_atom_1
   _valence_param_atom_1_valence
   _valence_param_atom_2
   _valence_param_atom_2_valence
   _valence_param_Ro
   _valence_param_B
   _valence_param_ref_id
   _valence_param_details
Na 1    Cl -1    2.1500    0.370    a   ?
Na 1    Cl -1    2.9000    0.370    z   'not trusted as much'
Fe 2    O  -2    1.7340    0.370    a   ?
Fe 3    O  -2    1.7590    0.370    a   ?
Ti 9    S  -2    2.2400    0.370    b   ?
K  1    Cl -1    2.6000    0.370    e   unchecked
K  1    Cl -1    2.5190    0.370    a   ?
K  1    Br -1    2.6600    0.370    e   unchecked
"""


@pytest.fixture
def table(tmp_path):
    (tmp_path / "table.cif").write_text(TABLE)
    return Valences(tmp_path / "table.cif")


def rock_salt(a, metal, anion):
    return structure_from({"cell": [a, a, a, 90, 90, 90], "symmetry": "F m -3 m", "atoms": [
        {"label": "M1", "element": metal, "x": [0, 0, 0], "U": .01},
        {"label": "X1", "element": anion, "x": [.5, .5, .5], "U": .01}]})


def test_rock_salt_by_hand(table):
    g = Geometry(rock_salt(5.6402, "Na", "Cl"))
    metal, anion = valence_sums(g, table)
    # six neighbours, and eight at sqrt(3) times the distance, which stay below 0.01
    expected = 6 * np.exp((2.15 - 5.6402 / 2) / 0.37)
    assert metal.total[1][0] == pytest.approx(expected) == anion.total[1][0]
    assert (metal.charge, anion.charge, metal.assumed) == (1, -1, True)
    assert len(metal.bonds) == 6
    assert instability(g, [metal, anion]) == pytest.approx(1 - expected)


@pytest.mark.parametrize("a, charge", [(4.33, 2), (4.03, 3)])
def test_the_charge_that_fits_best(table, a, charge):
    iron, oxygen = valence_sums(Geometry(rock_salt(a, "Fe", "O")), table)
    assert iron.charge == charge and iron.assumed
    given, _ = valence_sums(Geometry(rock_salt(a, "Fe", "O")), table, {"M1": 2})
    assert given.charge == 2 and not given.assumed
    R0 = {2: 1.734, 3: 1.759}[charge]
    assert oxygen.total[1][0] == pytest.approx(6 * np.exp((R0 - a / 2) / 0.37))


def test_charges_as_they_are_written(table):
    assert [ion_charge(t) for t in ("3", "+3", "Fe3+", "-2", "O2-", "O-2", "Na+", "Cl-")] == \
        [3, 3, 3, -2, -2, -2, 1, -1]
    for text in ("Fe", "", "x+"):
        with pytest.raises(ValueError, match="not a charge"):
            ion_charge(text)
    with pytest.raises(ValueError, match="no atom or element 'Mn'"):
        valence_sums(Geometry(rock_salt(4.3, "Fe", "O")), table, {"Mn": 2})


def test_parameters_of_another_charge_are_named(table):
    iron, _ = valence_sums(Geometry(rock_salt(4.0, "Fe", "O")), table, {"Fe": 4})
    assert iron.charge == 4 and iron.other == [("Fe", 3, "O")]


def test_unchecked_parameters_come_last_and_are_named(table):
    potassium, _ = valence_sums(Geometry(rock_salt(6.293, "K", "Cl")), table)
    assert potassium.total[1][0] == pytest.approx(6 * np.exp((2.519 - 6.293 / 2) / 0.37))
    assert potassium.unchecked == []
    potassium, _ = valence_sums(Geometry(rock_salt(6.6, "K", "Br")), table)
    assert potassium.unchecked == [("K", 1, "Br")]


def test_strontium_titanate_with_the_table_of_the_program():
    a = 3.905
    st = structure_from({"cell": [a, a, a, 90, 90, 90], "symmetry": "P m -3 m", "atoms": [
        {"label": "Sr1", "element": "Sr", "x": [0, 0, 0], "U": .01},
        {"label": "Ti1", "element": "Ti", "x": [.5, .5, .5], "U": .01},
        {"label": "O1", "element": "O", "x": [.5, .5, 0], "U": .01}]})
    strontium, titanium, oxygen = valence_sums(Geometry(st), Valences())
    # Brown and Altermatt (1985): R0 2.118 for Sr-O and 1.815 for Ti-O, B 0.37
    sr, ti = np.exp((2.118 - a / 2 ** .5) / 0.37), np.exp((1.815 - a / 2) / 0.37)
    assert strontium.total[1][0] == pytest.approx(12 * sr)
    assert titanium.total[1][0] == pytest.approx(6 * ti)
    assert oxygen.total[1][0] == pytest.approx(4 * sr + 2 * ti)
    assert (strontium.charge, titanium.charge) == (2, 4)


def test_a_file_without_parameters(tmp_path):
    (tmp_path / "x.cif").write_text("data_x\n_cell_length_a 5\n")
    with pytest.raises(ValueError, match="no bond valence parameters"):
        Valences(tmp_path / "x.cif")


def test_hydrogen_to_oxygen_has_no_steps():
    d = np.linspace(0.9, 2.6, 1701)
    R0, B = _hydrogen_oxygen(d)
    s = np.exp((R0 - d) / B)
    assert abs(np.diff(s)).max() < 0.02 and (np.diff(s) < 0.005).all()
    # half a valence unit each in the symmetric bond O-H-O, about 2.4 A long
    assert np.interp(1.2, d, s) == pytest.approx(0.5, abs=0.02)


def modulated():
    return Structure(
        Cell(4.3, 4.4, 4.2, 90, 93, 90), SuperspaceGroup(["-x1,-x2,-x3,-x4"], (0, 0.2871, 0)),
        [Atom("Fe1", "Fe", [0, 0, 0], .012, disp=[[[.03, -.02, .02], [0, 0, 0]]]),
         Atom("O1", "O", [.5, .02, .01], .015, occ=0.8, disp=[[[.02, .01, -.015], [.01, 0, .01]]],
              occ_mod=[[[.1], [.05]]])], "xray", 0.71)


def test_modulated_sums_are_those_of_the_atoms_in_the_crystal(table):
    st = modulated()
    s = valence_sums(Geometry(st, steps=40), table, {"Fe": 3})[0]
    D, q = st.cell.direct, st.q
    iron, oxygen = st.atoms

    def wave(c, x4):
        return c[0][0] * np.sin(2 * np.pi * x4) + c[0][1] * np.cos(2 * np.pi * x4)
    for k in (0, 7, 23):
        t, total = k / 40, 0
        here = iron.x + wave(iron.disp, q @ iron.x + t)
        for n in product(range(-2, 3), repeat=3):
            for sign in (1, -1):
                x = sign * oxygen.x + n
                x4 = sign * (q @ x + t)            # in the atom at x0 itself
                d = np.linalg.norm((x + sign * wave(oxygen.disp, x4) - here) @ D)
                total += (0.8 + wave(oxygen.occ_mod, x4)[0]) * np.exp((1.759 - d) / 0.37) * (
                    np.exp((1.759 - d) / 0.37) > 0.004)
        assert s.along[k] == pytest.approx(total, abs=0.03)
    assert s.total[0][0] < s.total[1][0] < s.total[2][0]


def test_the_uncertainty_is_the_scatter_of_sampled_structures(table):
    st = modulated()
    V = random_covariance(st, 3, 1e-4)
    s = valence_sums(Geometry(st, V, steps=10), table, {"Fe": 3})[0]
    mean = np.array([*st.cell.parameters, *st.q, *np.concatenate([a.get() for a in st.atoms])])
    found = []
    for p in np.random.default_rng(2).multivariate_normal(mean, V, 300, method="eigh"):
        other = modulated()
        other.cell = Cell(*p[:6])
        n = len(other.atoms[0].names)
        other.atoms[0].set(p[9:9 + n])
        other.atoms[1].set(p[9 + n:])
        h = Geometry(other, steps=10)
        total = 0
        for b, _ in s.bonds:
            new = h._bond(b.home, b.image, b.n)
            total = total + np.exp((1.759 - new.along) / 0.37) * h.occupancy(new)
        found.append(total.mean())
    assert np.mean(found) == pytest.approx(s.total[1][0], rel=1e-3)
    assert np.std(found) == pytest.approx(s.total[1][1], rel=0.12)


@pytest.mark.parametrize("W", [SWAP, SKEW])
def test_a_row_that_slides_past_gives_every_bond(table, W):
    doc = document(W)
    st = structure_from(doc)
    s = valence_sums(Geometry(st, steps=100), table, {"Ti": 4})[0]
    seen = []
    for t in np.arange(20) / 20 / 13:
        parts = crystal(doc, t)
        half = len(parts) // 2
        ours = np.vstack([p[2] for p in parts[:half]])
        occ, theirs = (np.concatenate([p[k] for p in parts[half:]]) for k in (1, 2))
        for n in product((-1, 0, 1), (-1, 0, 1), (-13, 0, 13)):
            d = np.linalg.norm((ours[:, None] - theirs[None] - n) @ st.cell.direct, axis=2)
            seen.append((occ * np.exp((2.24 - d) / 0.37)).sum(axis=1))
    seen = np.reshape(seen, (20, 27, -1)).sum(axis=1)
    # with every weak bond too: a few hundredths more
    assert s.total[1][0] == pytest.approx(seen.mean(), abs=0.05)
    assert s.total[2][0] == pytest.approx(seen.max(), abs=0.06)
    assert s.total[0][0] == pytest.approx(seen.min(), abs=0.06)


def dimer():
    """A carboxylic acid across a centre, with a methyl group that is no donor."""
    atoms = [("C1", "C", [.08, .1, .17]), ("O1", "O", [.02, .22, .12]), ("O2", "O", [.18, .06, .3]),
             ("H1", "H", [-.02, .19, .02])]
    return Structure(Cell(7.8, 6.4, 5.2, 90, 101, 90), SuperspaceGroup.from_symbol("P 21/c"),
                     [Atom(n, e, x, .03) for n, e, x in atoms], "xray", 0.71)


def test_hydrogen_bonds_are_those_of_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import geometry, sgtbx, uctbx
    from cctbx.array_family import flex
    st = dimer()
    V = random_covariance(st, 5)
    g = Geometry(st, V)
    W = V.copy()
    W[:6, :6] = 0                    # cctbx leaves the cell out of the uncertainty of an angle
    still = Geometry(st, W)
    found = hydrogen_bonds(g)
    assert found
    cell = uctbx.unit_cell(st.cell.parameters)
    label = [a.label for a in st.atoms]
    O = np.array(cell.orthogonalization_matrix()).reshape(3, 3)
    ones = sgtbx.rt_mx()
    for b in found:
        d, h, a = b.donor.image.atom, b.donor.home.atom, b.acceptor.image.atom
        assert b.donor.image.op == 0
        op = st.group.operations[b.acceptor.image.op]
        s = sgtbx.rt_mx(sgtbx.rot_mx([int(v) for v in op.R3.ravel()]), sgtbx.tr_vec(
            [int(round(12 * v)) for v in op.v[:3] + b.acceptor.n], 12))
        site = [cell.orthogonalize(tuple(st.atoms[k].x)) for k in (d, h)]
        site.append(cell.orthogonalize(s * tuple(st.atoms[a].x)))

        def check(model, columns, matrices, value):
            index = [g.names.index(f"{label[k]}.{c}") for k in columns for c in "xyz"]
            T = np.kron(np.eye(len(columns)), O)
            M = T @ V[np.ix_(index, index)] @ T.T
            packed = flex.double([M[i, j] for i in range(len(M)) for j in range(i, len(M))])
            C = flex.double([V[i, j] for i in range(6) for j in range(i, 6)])
            assert value[1] == pytest.approx(np.sqrt(model[1](packed, C, matrices)), rel=1e-5)
            assert value[0] == pytest.approx(model[0], abs=1e-9)
        far = geometry.distance((site[0], site[2]))
        if d != a:
            check((far.distance_model, lambda p, C, m: far.variance(p, C, cell, m)), (d, a), s,
                  b.donor_acceptor[1])
        turn = geometry.angle(site)
        if len({d, h, a}) == 3:
            check((turn.angle_model, lambda p, C, m: turn.variance(p, C, cell, m)), (d, h, a),
                  (ones, ones, s), still.angle(b.donor, b.acceptor)[1])


def test_which_hydrogen_bonds_are_listed():
    def pair(distance, element="O", angle=180.0):
        # O-H along x at the origin and an acceptor at `distance` from H
        a = np.radians(180 - angle)
        x = [0.85 + distance * np.cos(a), distance * np.sin(a), 0]
        return Geometry(Structure(Cell(20, 20, 20), SuperspaceGroup([], None), [
            Atom("O1", "O", [0, 0, 0], .02), Atom("H1", "H", [0.85 / 20, 0, 0], .02),
            Atom("A1", element, np.array(x) / 20, .02)], "xray", 0.71))
    bond, = hydrogen_bonds(pair(1.9, angle=165))
    assert bond.angle[1][0] == pytest.approx(165)
    assert bond.acceptor.distance[1][0] == pytest.approx(1.9)
    # 1.20 + 1.52 - 0.12 = 2.60 A
    assert hydrogen_bonds(pair(2.59)) and not hydrogen_bonds(pair(2.61))
    assert not hydrogen_bonds(pair(2.2, angle=99)) and hydrogen_bonds(pair(2.2, angle=101))
    assert not hydrogen_bonds(pair(1.9, "C"))


def test_commands_and_cif(tmp_path, capsys):
    import yaml
    st = dimer()
    doc = {"cell": list(st.cell.parameters), "symmetry": "P 21/c", "atoms": [
        {"label": a.label, "element": a.element, "x": a.x.tolist(), "U": 0.03} for a in st.atoms]}
    path = tmp_path / "acid.yaml"
    path.write_text(yaml.safe_dump(doc))
    assert main(["distances", str(path), "--hydrogen"]) == 0
    out = capsys.readouterr().out
    assert "O1-H1...O2" in out

    class Result:
        values = {f"{a.label}.{n}": v for a in st.atoms for n, v in zip(
            (m.split(".")[-1] for m in a.names), a.get())}
        esds, R1, wR2, goof, n_data = {}, 0, 0, 1, 1
        n_parameters = n_restraints = max_shift = 0
    write_cif(tmp_path / "acid.cif", st, Result, geometry=Geometry(st))
    import gemmi
    block = gemmi.cif.read(str(tmp_path / "acid.cif")).sole_block()
    rows = block.find("_geom_hbond_", ["atom_site_label_D", "atom_site_label_H",
                                       "atom_site_label_A", "distance_HA", "angle_DHA"])
    assert {tuple(r)[:3] for r in rows} >= {("O1", "H1", "O2")}

    (tmp_path / "table.cif").write_text(TABLE)
    salt = {"cell": [5.6402] * 3 + [90] * 3, "symmetry": "F m -3 m", "atoms": [
        {"label": "Na1", "element": "Na", "x": [0, 0, 0], "U": .01},
        {"label": "Cl1", "element": "Cl", "x": [.5, .5, .5], "U": .01}]}
    path = tmp_path / "salt.yaml"
    path.write_text(yaml.safe_dump(salt))
    assert main(["distances", str(path), "--valence", "--parameters",
                 str(tmp_path / "table.cif"), "--atom", "Na1", "--ions", "Na1=Na+"]) == 0
    out = capsys.readouterr().out
    assert "+1  " in out and out.count("valence 0.1") == 6 and "instability index 0.0" in out


def test_drawing_against_t(tmp_path, capsys):
    import yaml
    (tmp_path / "table.cif").write_text(TABLE)
    path = tmp_path / "job.yaml"
    path.write_text(yaml.safe_dump({
        "cell": [4.3, 4.4, 4.2, 90, 93, 90], "q": [0, 0.2871, 0], "symmetry": ["-x1,-x2,-x3,-x4"],
        "atoms": [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": .01,
                   "disp": [{"sin": [.03, 0, 0], "cos": [0, 0, 0]}]},
                  {"label": "O1", "element": "O", "x": [.5, .02, .01], "U": .01}]}))
    assert main(["distances", str(path), "--valence", "--parameters", str(tmp_path / "table.cif"),
                 "--plot"]) == 0
    assert (tmp_path / "job_valence.png").stat().st_size > 5000
