"""Wyckoff letters against cctbx, in standard and other settings."""
import gemmi
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.export import write_model
from aperiodic.project import Project, dump, structure_from
from aperiodic.wyckoff import letter, positions, setting, wyckoff_letters

CELLS = {"triclinic": (7, 8, 9, 80, 95, 105), "monoclinic": (7, 8, 9, 90, 105, 90),
         "orthorhombic": (7, 8, 9, 90, 90, 90), "tetragonal": (7, 7, 9, 90, 90, 90),
         "trigonal": (7, 7, 9, 90, 90, 120), "hexagonal": (7, 7, 9, 90, 90, 120),
         "cubic": (8, 8, 8, 90, 90, 90)}


@pytest.mark.parametrize("part", range(4))
def test_every_position_of_every_group(part):
    """A place on each of the 1731 positions, moved by one of the operations."""
    rng = np.random.default_rng(part)
    seen = 0
    for number in range(1 + part, 231, 4):
        group = gemmi.get_spacegroup_reference_setting(number)
        cell = Cell(*CELLS[group.crystal_system_str()])
        ops = list(group.operations())
        for name, m, P, p in positions(number):
            seen += 1
            for _ in range(20):          # a free coordinate may fall close to a special value
                y = P @ rng.random(3) + p
                op = ops[rng.integers(len(ops))]
                y = np.array(op.apply_to_xyz(y.tolist())) + rng.integers(-2, 3, 3)
                if letter(group, y, cell) == (name, m):
                    break
            else:
                raise AssertionError((group.xhm(), name))
    assert seen > 390


@pytest.mark.parametrize("name", ["P 1 1 21/b", "I 1 2/a 1", "P b n m", "A b m 2", "F d d d:1",
                                  "P 4/n m m:1", "R -3 m:R", "R 3 c:H", "F d -3 m:1", "P 1 2/m 1",
                                  "B 2 21 2", "C 1 2/c 1"])
def test_other_settings_against_cctbx(name):
    pytest.importorskip("cctbx")
    from cctbx import crystal, sgtbx
    group = gemmi.find_spacegroup_by_name(name)
    parameters = CELLS[group.crystal_system_str()]
    if name.startswith("P 1 1"):
        parameters = (7, 8, 9, 90, 90, 105)
    if name.endswith(":R"):
        parameters = (7, 7, 7, 80, 80, 80)
    symmetry = crystal.symmetry(
        parameters, space_group_info=sgtbx.space_group_info("Hall: " + group.hall))
    table = symmetry.space_group_info().wyckoff_table()
    rng, cell, checked = np.random.default_rng(1), Cell(*parameters), set()
    places = [*rng.random((3, 3)), *(np.array(list(np.ndindex(4, 4, 4))) / 4),
              *rng.integers(0, 8, (40, 3)) / 8]
    for x in places + [np.where(rng.random(3) < .5, rng.random(3), rng.integers(0, 4, 3) / 4)
                       for _ in range(40)]:
        site = symmetry.special_position_settings().site_symmetry(x.tolist())
        x = np.array(site.exact_site())
        expected = table.mapping(site).position()
        found = letter(group, x, cell)
        checked.add(found[0])
        assert found[0] == expected.letter()
    assert len(checked) == {"P 1 1 21/b": 5, "R 3 c:H": 2}.get(name, len(checked)) > 1


def test_settings_nobody_lists():
    moved = structure_from({"cell": [7, 8, 9, 80, 95, 105], "symmetry": ["-x+1/5,-y,-z"],
                            "radiation": "xray", "wavelength": 1, "atoms": [
                                {"label": "A", "element": "C", "x": [.1, 0, 0], "U": .01}]})
    assert setting(moved.group.operations) is None
    assert wyckoff_letters(moved) == [None]


def test_in_check_and_cif(tmp_path, capsys):
    """Rutile: Ti on 2a, O on 4f."""
    group = gemmi.find_spacegroup_by_name("P 42/m n m")
    path = tmp_path / "rutile.yaml"
    dump({"cell": [4.594, 4.594, 2.959, 90, 90, 90], "radiation": "xray", "wavelength": .71073,
          "symmetry": [op.triplet() for op in group.operations()], "atoms": [
              {"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": .01},
              {"label": "O", "element": "O", "x": [.3048, .3048, 0], "U": .01}]}, path)
    assert main(["check", str(path)]) == 0
    text = capsys.readouterr().out
    assert "multiplicity   2  Wyckoff a" in text and "multiplicity   4  Wyckoff f" in text
    write_model(Project.load(path).structure, tmp_path / "r.cif", "rutile")
    block = gemmi.cif.read(str(tmp_path / "r.cif")).sole_block()
    assert list(block.find_values("_atom_site_Wyckoff_symbol")) == ["a", "f"]
