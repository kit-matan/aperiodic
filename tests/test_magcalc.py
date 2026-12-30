"""Projects for pyMagCalc. They are read by pyMagCalc itself, which builds the crystal from its own space
group tables, and compared with what is known: the structure as pyMagCalc reads it from a magnetic
CIF, or written down by hand, and spin waves that have a formula."""
import os

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.export import write_model
from aperiodic.magcalc import free_spin, read_path, read_spins, write_magcalc
from aperiodic.project import Project

pytest.importorskip("spglib")

KAGOME = """
cell: [7, 7, 6, 90, 90, 120]
symmetry: ["x,y,z,1"]
atoms:
  - {label: K, element: K, x: [0, 0, 0.5]}
  - {label: O1, element: O, x: [0.3333333333, 0.6666666667, 0.2]}
  - {label: O2, element: O, x: [0.6666666667, 0.3333333333, 0.8]}
  - {label: Fa, element: Fe, ion: Fe3+, x: [0.5, 0, 0], moment: [4, 0, 0]}
  - {label: Fb, element: Fe, ion: Fe3+, x: [0, 0.5, 0], moment: [0, 4, 0]}
  - {label: Fc, element: Fe, ion: Fe3+, x: [0.5, 0.5, 0], moment: [-4, -4, 0]}
"""
# rock salt with the order of MnO, in the rhombohedral cell of the magnetic order: a-b, b-c, 2(a+b+c)
MNO = """
cell: [3.1112698372, 3.1112698372, 15.242046, 90, 90, 120]
symmetry: ["x,y,z,1", "x+2/3,y+1/3,z+1/6,-1", "x+1/3,y+2/3,z+1/3,1", "-x,-y,-z,1"]
atoms:
  - {label: Mn, element: Mn, ion: Mn2+, x: [0, 0, 0], moment: [4.5, 0, 0]}
  - {label: O, element: O, x: [0, 0, 0.25]}
"""
# a doubled cell of a tetragonal crystal, with moments that have no axis to turn about
FOUR = """
cell: [8, 4, 5, 90, 90, 90]
symmetry: ["x,y,z,1"]
atoms:
  - {label: O1, element: O, x: [0.25, 0.5, 0.1]}
  - {label: O2, element: O, x: [0.75, 0.5, 0.1]}
  - {label: Cu1, element: Cu, ion: Cu2+, x: [0, 0, 0], moment: [0.9, 0, 0]}
  - {label: Cu2, element: Cu, ion: Cu2+, x: [0.5, 0, 0], moment: [0, 0.9, 0]}
  - {label: Cu3, element: Cu, ion: Cu2+, x: [0.25, 0.5, 0.45], moment: [0, 0, 0.9]}
  - {label: Cu4, element: Cu, ion: Cu2+, x: [0.75, 0.5, 0.45], moment: [0.7, 0.4, -0.4]}
"""
CHAIN = """
cell: [6, 6, 4, 90, 90, 90]
symmetry: ["x1,x2,x3,x4"]
q: [0, 0, %s]
atoms:
  - {label: O, element: O, x: [0.5, 0.5, 0.5]}
  - {label: Cu, element: Cu, ion: Cu2+, x: [0, 0, 0], moment: %s, moment_mod: [{sin: %s, cos: %s}]}
"""


def structure(tmp_path, text, name="magnet"):
    path = tmp_path / f"{name}.yaml"
    path.write_text(text)
    return Project.load(path).structure


def pymagcalc(path):
    """What pyMagCalc makes of a project, or of a magnetic CIF: axes, places, directions of all spins."""
    pytest.importorskip("magcalc.check")
    from magcalc.check import check_config
    out = check_config(str(path))
    assert out["ok"], out["errors"]
    return out


def spins(path):
    """(axes, places, directions) of the magnetic cell that pyMagCalc has built."""
    model = pymagcalc(path)["model"]
    axes = np.array(model["lattice_vectors"])
    return axes, np.array([s["pos"] for s in model["sites"]]) @ axes, \
        np.array([s["direction"] for s in model["sites"]])


def pairs(axes, places, moment, reach):
    """What a structure is, apart from how it lies in space: for each distance the sums over pairs of m.m',
    (m.r)(m'.r) and r.(m x m') for one spin. The last one tells a structure from its mirror image. `moment`
    takes the number of the spin and the cell."""
    most = np.ceil(reach / np.linalg.norm(axes, axis=1)).astype(int) + 2
    n = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in most], indexing="ij"), -1).reshape(-1, 3)
    out = {}
    for i, x in enumerate(places):
        m = moment(i, np.zeros((1, 3), int))[0]
        for j, y in enumerate(places):
            r = y + n @ axes - x
            d = np.linalg.norm(r, axis=1)
            keep = (d < reach) & (d > .1)
            other, u = moment(j, n[keep]), r[keep] / d[keep][:, None]
            for size, *v in zip(d[keep], other @ m, (u @ m) * (u * other).sum(1),
                                (u * np.cross(m, other)).sum(1)):
                out[round(size, 2)] = out.get(round(size, 2), 0) + np.array([1, *v]) / len(places)
    return out


def alike(one, two, tolerance=2e-3):
    assert sorted(one) == sorted(two)
    for d in one:
        assert np.allclose(one[d], two[d], atol=tolerance), (d, one[d], two[d])


def plain(axes, places, n):
    return pairs(axes, places, lambda i, cells: np.repeat(n[i:i + 1], len(cells), 0), 9.0)


def from_cif(st, tmp_path):
    """The same as pyMagCalc reads it from our magnetic CIF."""
    from magcalc.mcif import read_mcif
    write_model(st, str(tmp_path / "m.mcif"), "m")
    read = read_mcif(str(tmp_path / "m.mcif"))
    axes = np.array(read["lattice_vectors"])
    return axes, np.array([s["pos"] for s in read["sites"]]) @ axes, \
        np.array([s["direction"] for s in read["sites"]])


def energies(path, tmp_path, points, **values):
    """The spin waves at points (r.l.u. of the project) by pyMagCalc's own run, guards and all."""
    pytest.importorskip("magcalc.runner")
    from magcalc.runner import run_calculation
    config = yaml.safe_load(path.read_text())
    config["parameters"].update(values)
    assert set(values) <= set(config["parameter_order"])
    rules = config["interactions"]["symmetry_rules"]
    rules[:] = [r for r in rules if config["parameters"][r["value"]]]        # zeros take time only
    config["q_path"] = {**{f"P{k}": [float(v) for v in q] for k, q in enumerate(points)},
                        "path": [f"P{k}" for k in range(len(points))], "points_per_segment": 2}
    config["tasks"] = {"dispersion": True}
    new = tmp_path / "run.yaml"
    new.write_text(yaml.safe_dump(config, sort_keys=False))
    before = os.getcwd()
    try:
        os.chdir(tmp_path)
        run_calculation(str(new))
    finally:
        os.chdir(before)
    data = np.load(tmp_path / config["output"]["disp_data_filename"], allow_pickle=True)
    return data["q_vectors"], np.sort(np.array(data["energies"], float), axis=1)


# Structures ------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, number, size", [
    (KAGOME, 164, None), (MNO, 225, [2, 2, 2]), (FOUR, 1, None)])
def test_the_structure_is_that_of_the_magnetic_cif(tmp_path, text, number, size):
    st = structure(tmp_path, text)
    write_magcalc(st, tmp_path / "sw.yaml", "t", within=5)
    crystal = yaml.safe_load((tmp_path / "sw.yaml").read_text())["crystal_structure"]
    assert crystal["lattice_parameters"].get("space_group", 1) == number
    assert crystal.get("magnetic_supercell") == size
    alike(plain(*spins(tmp_path / "sw.yaml")), plain(*from_cif(st, tmp_path)))


def test_every_bond_of_a_class_and_no_other(tmp_path):
    """The numbers of bonds that pyMagCalc makes of one bond of each class, counted by hand: rock
    salt has 12 neighbours at a/sqrt 2 and 6 at a."""
    said, _ = write_magcalc(structure(tmp_path, MNO), tmp_path / "sw.yaml", "t")
    model = pymagcalc(tmp_path / "sw.yaml")["model"]
    assert [(g["length_angstrom"], g["count"] / model["n_sites"]) for g in model["interactions"]] == [
        (pytest.approx(4.4 / 2**.5, abs=1e-3), 12), (pytest.approx(4.4, abs=1e-3), 6)]
    # neighbours at 3.1 A are half up and half down, those at 4.4 A all opposite
    assert list(yaml.safe_load((tmp_path / "sw.yaml").read_text())["parameters"].values()) == [0, 1]


def test_listed_bonds_are_those_within_the_distance(tmp_path):
    """Where the magnetic cell is written whole: against a count from the places alone."""
    write_magcalc(structure(tmp_path, FOUR), tmp_path / "sw.yaml", "t", within=6.5)
    model = pymagcalc(tmp_path / "sw.yaml")["model"]
    axes, x, _ = spins(tmp_path / "sw.yaml")
    n = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = np.linalg.norm(x[:, None, None] - x[None, :, None] - (n @ axes)[None, None], axis=-1)
    assert sum(g["count"] for g in model["interactions"]) == ((d > .1) & (d <= 6.5)).sum()


def test_a_refined_group_lower_than_that_of_the_crystal(tmp_path):
    """The magnetic order leaves one mirror of a tetragonal crystal; its four equal bonds stay one
    class, and with the moments alone in the model they are two."""
    text = """
cell: [4, 4, 6, 90, 90, 90]
symmetry: ["x,y,z,1", "-x,y,-z,1", "-x,y,z,-1", "-x,-y,-z,1"]
atoms:
  - {label: Cu, element: Cu, ion: Cu2+, x: [0, 0, 0], moment: [0, 0.8, 0]}
"""
    whole = text + "  - {label: O, element: O, x: [0.5, 0.5, 0.2]}\n"
    said, notes = write_magcalc(structure(tmp_path, whole), tmp_path / "a.yaml", "t", within=4.1)
    assert "P 4/m 2/m 2/m" in said[0] and len(yaml.safe_load(
        (tmp_path / "a.yaml").read_text())["parameters"]) == 1
    said, notes = write_magcalc(structure(tmp_path, text), tmp_path / "b.yaml", "t", within=4.1)
    assert len(yaml.safe_load((tmp_path / "b.yaml").read_text())["parameters"]) == 2
    assert any("only magnetic atoms" in n for n in notes)


def test_an_axis_of_the_project_is_kept(tmp_path):
    """P 21/n is no standard setting, but a tabulated one."""
    st = structure(tmp_path, """
cell: [7.889, 7.086, 10.562, 90, 97.717, 90]
symmetry: P 21/n
atoms:
  - {label: Cu1, element: Cu, ion: Cu2+, x: [0.5, 0, 0], moment: [0.3, 0, 0.4]}
  - {label: Cu2, element: Cu, ion: Cu2+, x: [0.754, 0.23, 0.258], moment: [0.1, 0.5, 0.2]}
  - {label: F, element: F, x: [0.11, 0.17, 0.39]}
""")
    write_magcalc(st, tmp_path / "sw.yaml", "t")
    cell = yaml.safe_load((tmp_path / "sw.yaml").read_text())["crystal_structure"]
    assert (cell["lattice_parameters"]["beta"], cell["lattice_parameters"]["space_group"]) == (97.717, 14)
    assert cell["atoms_uc"][0]["pos"] == [.5, 0, 0]
    alike(plain(*spins(tmp_path / "sw.yaml")), plain(*from_cif(st, tmp_path)))


# Waves -----------------------------------------------------------------------------------------
def helix(tmp_path, k, m0, one, two, text="t", **more):
    st = structure(tmp_path, CHAIN % (k, m0, one, two))
    said = write_magcalc(st, tmp_path / "sw.yaml", text, **more)
    return yaml.safe_load((tmp_path / "sw.yaml").read_text()), said


@pytest.mark.parametrize("one, two, m0", [
    ([0, .8, 0], [.8, 0, 0], [0, 0, 0]), ([0, -.8, 0], [.8, 0, 0], [0, 0, 0]),
    ([0, .6, 0], [.6, 0, 0], [0, 0, .5]), ([0, .6, 0], [.6, 0, 0], [0, 0, -.5]),
    ([0, 0, .8], [.8, 0, 0], [0, 0, 0])])
def test_a_helix_turns_as_it_was_refined(tmp_path, one, two, m0):
    """Moments one sin + two cos + m0 at x4 = k z, against S0 turned by 2 pi k n about the axis, as
    pyMagCalc's manual has it."""
    config, _ = helix(tmp_path, 0.21, m0, one, two, within=4.1)
    order = config["magnetic_structure"]
    pymagcalc(tmp_path / "sw.yaml")
    n = np.array(order["axis"])
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    for cell in range(6):
        a = 2 * np.pi * order["k"][2] * cell
        turned = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ order["S0"][0]
        x4 = 2 * np.pi * .21 * cell
        want = np.array(m0) + np.array(one) * np.sin(x4) + np.array(two) * np.cos(x4)
        assert np.allclose(turned, want / np.linalg.norm(want), atol=1e-6)
    if any(m0):
        assert order["cone_angle_deg"] == pytest.approx(np.degrees(np.arctan2(.6, .5)), abs=.01)


def test_waves_of_a_helix(tmp_path):
    """A chain with J1 = -1 and J2 = 0.8: cos 2 pi k = -J1/4 J2, and
    w(q) = S sqrt((J(q) - J(k)) ((J(k+q) + J(k-q))/2 - J(k))) with J(q) = sum J cos 2 pi q z."""
    k = np.arccos(1 / 3.2) / 2 / np.pi
    config, _ = helix(tmp_path, k, [0, 0, 0], [0, .8, 0], [.8, 0, 0], within=8.1)
    a = {d: next(n for n, line in zip(config["parameter_order"], [
        v["distance"] for v in config["interactions"]["symmetry_rules"]]) if abs(line - d) < .01)
        for d in (4.0, 6.0, 7.2111, 8.0)}
    points = [[0, 0, v] for v in (.05, .13, .31, .4, .5)]
    rest = {n: 0.0 for n in config["parameter_order"]}
    _, E = energies(tmp_path / "sw.yaml", tmp_path, points,
                    **{**rest, a[4.0]: -1.0, a[8.0]: .8})

    def J(q):
        return 2 * (-np.cos(2 * np.pi * q) + .8 * np.cos(4 * np.pi * q))
    q = np.array(points)[:, 2]
    want = .5 * np.sqrt((J(q) - J(k)) * ((J(k + q) + J(k - q)) / 2 - J(k)))
    assert np.allclose(E[:, 0], want, atol=2e-3)


def test_waves_of_a_doubled_cell(tmp_path):
    """k = 0,0,1/2 given as a wave: an antiferromagnetic chain, w = 2 J S |sin 2 pi q|, twice."""
    text = CHAIN % ("0.5", "[0, 0, 0]", "[0, 0, 0]", "[0.8, 0, 0]")
    st = structure(tmp_path, text + "commensurate: {t0: 0}\n")
    write_magcalc(st, tmp_path / "sw.yaml", "t")
    config = yaml.safe_load((tmp_path / "sw.yaml").read_text())
    assert config["crystal_structure"]["magnetic_supercell"] == [1, 1, 2]
    assert config["crystal_structure"]["lattice_parameters"]["c"] == 4
    J = {n: v if r["distance"] == 4 else 0.0 for (n, v), r in zip(
        config["parameters"].items(), config["interactions"]["symmetry_rules"])}
    assert sorted(J.values())[-1] == 1
    q = np.array([.03, .1, .25, .4])
    _, E = energies(tmp_path / "sw.yaml", tmp_path, [[0, 0, v] for v in q], **J)
    assert np.allclose(E, abs(np.sin(2 * np.pi * q))[:, None], atol=2e-3)


def test_waves_of_mno(tmp_path):
    """Order of the second kind in rock salt with J2 alone (180 degrees) is four simple cubic
    antiferromagnets: w = 6 J2 S sqrt(1 - g^2), g the mean of cos 2 pi h, k and l."""
    write_magcalc(structure(tmp_path, MNO), tmp_path / "sw.yaml", "t")
    points = np.array([[.1, .1, .1], [.25, 0, 0], [.1, .2, .3], [.25, .25, .25]])
    _, E = energies(tmp_path / "sw.yaml", tmp_path, points)
    g = np.cos(2 * np.pi * points).mean(axis=1)
    # the 32 spins fold q by the halves of the reciprocal axes, which only change signs of cosines
    assert (E <= 15 + 1e-6).all()
    want = 15 * np.sqrt(1 - g**2)
    assert all(abs(e - w).min() < 2e-3 for e, w in zip(E, want))


def test_waves_of_the_kagome_antiferromagnet(tmp_path):
    """The order with q = 0 (Harris, Kallin and Berlinsky, 1992): a flat mode at no energy and two equal
    ones, w = J S sqrt(2 (sin^2 q1 + sin^2 q2 + sin^2 q3)), with q_i the phases along the bonds a/2,
    b/2 and (a+b)/2."""
    write_magcalc(structure(tmp_path, KAGOME), tmp_path / "sw.yaml", "t")
    points = np.array([[.1, 0, 0], [.5, 0, 0], [.2, .1, 0], [1/3, 1/3, 0]])
    _, E = energies(tmp_path / "sw.yaml", tmp_path, points, J2=0.0)
    h, k = np.pi * points[:, 0], np.pi * points[:, 1]
    want = 2.5 * np.sqrt(2 * (np.sin(h)**2 + np.sin(k)**2 + np.sin(h + k)**2))
    assert np.allclose(E[:, 0], 0, atol=5e-3)
    assert np.allclose(E[:, 1:], want[:, None], atol=5e-3)


def test_starting_values_hold_the_refined_angles(tmp_path):
    """A distorted kagome layer whose triangles have two angles of 110 degrees and one of 140: the
    fields balance for J' = -J/(2 cos 110), and only then do the guards of pyMagCalc let it pass."""
    text = KAGOME.replace("[0.3333333333, 0.6666666667, 0.2]", "[0.3433333333, 0.6866666667, 0.2]").replace(
        "[0.6666666667, 0.3333333333, 0.8]", "[0.6566666667, 0.3133333333, 0.8]")
    for old, angle in (("[0, 4, 0]", 110), ("[-4, -4, 0]", -110)):
        b = 4 * np.sin(np.radians(angle)) / np.sqrt(.75)
        text = text.replace(old, f"[{4 * np.cos(np.radians(angle)) + b / 2:.6f}, {b:.6f}, 0]")
    said, _ = write_magcalc(structure(tmp_path, text), tmp_path / "sw.yaml", "t", within=3.6)
    config = yaml.safe_load((tmp_path / "sw.yaml").read_text())
    names = {r["value"]: set(n[:2] for n in r["ref_pair"])
             for r in config["interactions"]["symmetry_rules"]}
    assert len(names) == 2 and not any("no such values" in line for line in said)
    J = {("Fa" in pair): config["parameters"][name] for name, pair in names.items()}
    assert J[False] / J[True] == pytest.approx(-.5 / np.cos(np.radians(110)), abs=1e-3)
    _, E = energies(tmp_path / "sw.yaml", tmp_path, [[.1, 0, 0], [.2, .1, 0]])
    assert (E > -1e-3).all() and E.max() > 1
    said, _ = write_magcalc(structure(tmp_path, FOUR), tmp_path / "sw.yaml", "t")
    assert any("no such values" in line for line in said)


# What is refused, and the words ------------------------------------------------------------------
def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="changes its length .* 0.05 to 0.80 uB"):
        helix(tmp_path, .21, [0, 0, 0], [0, 0, 0], [.8, 0, 0])
    st = structure(tmp_path, KAGOME)
    with pytest.raises(ValueError, match="no magnetic Cu"):
        write_magcalc(st, tmp_path / "x.yaml", "t", ["Cu=1/2"])
    with pytest.raises(ValueError, match="moment"):
        write_magcalc(structure(tmp_path, KAGOME.replace("[4, 0, 0]", "[0, 0, 0]")), tmp_path / "x.yaml",
                      "t")
    with pytest.raises(ValueError, match="--spin Ir=1/2"):
        write_magcalc(structure(tmp_path, KAGOME.replace("Fe3+", "Ir4+")), tmp_path / "x.yaml", "t")
    assert not (tmp_path / "x.yaml").exists()


def test_spins():
    assert {i: free_spin(i) for i in ("Cu2+", "Ni2+", "Fe3+", "Fe2+", "Cr3+", "V4+", "Gd3+", "Mn3+")} == {
        "Cu2+": .5, "Ni2+": 1, "Fe3+": 2.5, "Fe2+": 2, "Cr3+": 1.5, "V4+": .5, "Gd3+": 3.5, "Mn3+": 2}
    assert free_spin("Ho3+") is None and free_spin("Zn2+") is None and free_spin("Ru3+") is None
    assert read_spins(["Cu=1/2", "Fe3+=2.5"]) == {"Cu": .5, "Fe3+": 2.5}
    for wrong in ("Cu", "Cu=0.3", "Cu=-1", "=1"):
        with pytest.raises(ValueError, match="--spin"):
            read_spins([wrong])
    assert read_path(["0,0,0", "X=-1/2,0,0"]) == [("Q1", [0, 0, 0]), ("X", [-.5, 0, 0])]
    with pytest.raises(ValueError, match="--path"):
        read_path(["0,0", "0,0,1"])


def test_command(tmp_path, capsys):
    path = tmp_path / "kagome.yaml"
    path.write_text(KAGOME)
    main(["export", str(path), "magcalc", "--spin", "Fe=1", "--within", "3.6", "--path", "0,0,0",
          "K=1/3,1/3,0"])
    out = capsys.readouterr().out
    config = yaml.safe_load((tmp_path / "kagome_magcalc.yaml").read_text())
    assert config["crystal_structure"]["atoms_uc"][0]["spin_S"] == 1
    assert config["q_path"]["path"] == ["Q1", "K"] and list(config["parameters"]) == ["J1"]
    assert "more than g S = 2 uB" in out and "not measured" in out and "not all spins are held" in out
    write_model(Project.load(path).structure, str(tmp_path / "k.mcif"), "k")
    main(["export", str(tmp_path / "k.mcif"), "magcalc", "-o", str(tmp_path / "two")])
    alike(plain(*spins(tmp_path / "two.yaml")), plain(*spins(tmp_path / "kagome_magcalc.yaml")))
