"""The space between atoms: spheres in contact, by hand, and cctbx's solvent mask."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.project import dump, structure_from
from aperiodic.voids import Space, connected


def packed(symmetry, a=4.0, r=1.0, step=0.1, element="Ar", cell=None):
    st = structure_from({"cell": cell or [a, a, a, 90, 90, 90], "symmetry": symmetry, "atoms": [
        {"label": "A", "element": element, "x": [0, 0, 0]}]})
    return Space(st, step, {"A": r})


def test_close_packing():
    """The octahedral and tetrahedral holes of a face-centred lattice, and the triangle of atoms
    between them that a ball has to pass."""
    s = packed("F m -3 m", 8, 2)
    radius, x = s.largest()
    assert radius == pytest.approx(8 / 2 - 2, abs=1e-4)
    assert np.allclose(np.sort(np.minimum(x, 1 - x)), [0, 0, .5], atol=1e-3) or \
        np.allclose(x, .5, atol=1e-3)
    way, vectors = s.widest_way()
    assert way == pytest.approx(8 / np.sqrt(6) - 2, abs=.04) and len(vectors) == 3
    found, _ = s.cavities(1.3)
    assert [(c.alike, c.kind) for c in found] == [(4, "closed"), (8, "closed")]
    assert [c.radius for c in found] == pytest.approx([2, 8 * np.sqrt(3) / 4 - 2], abs=1e-4)


def test_a_simple_cube_of_atoms():
    s = packed("P m -3 m", 5, 2)
    assert s.largest()[0] == pytest.approx(5 * np.sqrt(3) / 2 - 2, abs=1e-4)
    assert s.widest_way()[0] == pytest.approx(5 / np.sqrt(2) - 2, abs=.03)
    # all that is not in an atom has room for a ball of no size
    whole = (s.room > 0).mean()
    assert whole == pytest.approx(1 - 4 / 3 * np.pi * 8 / 125, abs=.003)
    found, swept = s.cavities(0)
    assert found[0].volume == pytest.approx(whole * 125, abs=.1)
    assert (swept > 0).mean() == pytest.approx(whole, abs=.001)


def test_channels_and_layers():
    one = packed("P 4/m m m", r=1.9, cell=[6, 6, 3, 90, 90, 90])        # rods of atoms
    assert [c.kind for c in one.cavities(1.5)[0]] == ["channel along [0 0 1]"]
    two = packed("P 4/m m m", r=1.9, cell=[3, 3, 9, 90, 90, 90])
    assert [c.kind for c in two.cavities(1.4)[0]] == ["layer parallel to (0 0 1)"]
    slanted = packed("P -1", r=2.2, cell=[6, 6.5, 3, 75, 80, 95])
    assert [c.kind for c in slanted.cavities(1.2)[0]] == ["channel along [0 0 1]"]


def test_parts_that_touch_only_across_an_edge_of_the_cell():
    mask = np.zeros((6, 6, 6), bool)
    mask[0, 0, 0] = mask[5, 5, 0] = True
    label, ways = connected(mask)
    assert len(ways) == 1 and not len(ways[0])
    mask[range(6), range(6), 0] = True                       # a line along the diagonal
    assert connected(mask)[1][0].tolist() == [[1, 1, 0]]


def test_volume_is_that_of_cctbx():
    """Molecules of naphthalene-like shape, thinned until there is room between them."""
    pytest.importorskip("smtbx")
    from cctbx import crystal, xray
    from cctbx.array_family import flex
    from smtbx.masks import solvent_accessible_volume
    rng = np.random.default_rng(3)
    cell, x = [11, 12, 13, 90, 104, 90], rng.uniform(0, 1, (9, 3))
    st = structure_from({"cell": cell, "symmetry": "P 1 21/c 1", "atoms": [
        {"label": f"C{k}", "element": "C", "x": v.tolist()} for k, v in enumerate(x)]})
    s = Space(st, .2, {"C": 1.7})
    other = xray.structure(crystal_symmetry=crystal.symmetry(cell, "P 1 21/c 1"),
                           scatterers=flex.xray_scatterer([
                               xray.scatterer(f"C{k}", site=v.tolist(), scattering_type="C")
                               for k, v in enumerate(x)]))
    for probe in (1.2, 1.6):
        theirs = solvent_accessible_volume(other, probe, probe, grid_step=.2, atom_radii_table={
            "C": 1.7})
        share = (theirs.mask.data.as_1d() > 0).count(True) / theirs.mask.data.size()
        assert (s.cavities(probe)[1] > 0).mean() == pytest.approx(share, abs=.012)
        assert share > .03


def test_guests_left_out_and_the_map(tmp_path, capsys):
    import gemmi
    doc = {"title": "t", "cell": [8, 8, 8, 90, 90, 90], "symmetry": "P m -3 m", "atoms": [
        {"label": "O1", "element": "O", "x": [0, 0, 0]},
        {"label": "W", "element": "O", "x": [.5, .5, .5]}]}
    dump(doc, tmp_path / "a.yaml")
    job = [str(tmp_path / "a.yaml"), "--radii", "O=2", "--step", "0.25"]
    assert main(["voids", *job]) == 0
    full = capsys.readouterr().out
    assert main(["voids", *job, "--without", "W", "--map", str(tmp_path / "m.ccp4")]) == 0
    empty = capsys.readouterr().out
    assert f"diameter {2 * (4 * np.sqrt(3) - 2):.2f} A at 0.5000 0.5000 0.5000" in empty
    assert empty != full and "open in all directions" in empty
    m = gemmi.read_ccp4_map(str(tmp_path / "m.ccp4"))
    assert m.grid.get_value(16, 16, 16) == pytest.approx(4 * np.sqrt(3) - 2, abs=1e-5)
    assert main(["voids", *job, "--without", "Xx"]) != 0
    assert "no atom or element Xx" in capsys.readouterr().err
