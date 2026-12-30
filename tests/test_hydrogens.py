"""Hydrogens where chemistry puts them: counted, turned to their acceptors and to the density."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.hydrogens import Hydrogens
from aperiodic.project import Project
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_complete import alcohol, aminobenzyl_alcohol, packed  # noqa: F401 (a fixture)

CONTENTS = {"C": 7, "H": 9, "N": 1, "O": 1}


def truth():
    return packed(*aminobenzyl_alcohol(), Cell(8.4, 7.9, 10.6, 90, 103, 90),
                  SuperspaceGroup.from_symbol("P 1 21/c 1"))


def bare(st):
    return Structure(st.cell, st.group, [a for a in st.atoms if a.element != "H"])


def away(st, x):
    """Distance of each fractional x from the nearest hydrogen of the true structure."""
    d = np.array(x)[:, None] - np.array([a.x for a in st.atoms if a.element == "H"])
    return np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=2).min(axis=1)


@pytest.mark.parametrize("contents", [None, CONTENTS])
def test_as_many_as_the_shape_of_the_molecule_asks_for(contents):
    st = truth()
    h = Hydrogens(bare(st), contents)
    doc = {"atoms": [{"label": a.label} for a in bare(st).atoms]}
    block, told = h.added(doc)
    assert sorted(told) == ["C2H", "C3H", "C5H", "C6H", "C7H2", "N1H2", "O1H"]
    assert h.found == 36 and (h.wanted is None or h.wanted == 36)
    assert len(block["atoms"]) == 18 and sum(len(r["atoms"]) for r in block["riding"]) == 9
    new = [a for a in block["atoms"] if a.get("element") == "H" and a["label"] != "HO1"]
    # those that cannot turn are where they were
    assert away(st, [a["x"] for a in new]).max() < 0.2


def test_the_formula_decides_where_the_shape_does_not():
    """One hydrogen fewer than the shapes would have: it is taken where that costs the least."""
    h = Hydrogens(bare(truth()), {**CONTENTS, "H": 8})
    assert h.found == h.wanted == 32
    counts = {s.atom.label: c.count for s, c in zip(h.sites, h.chosen)}
    assert sum(counts.values()) == 8 and all(counts[f"C{k}"] == 1 for k in (2, 3, 5, 6))


def test_only_the_atoms_asked_for():
    st = bare(truth())
    h = Hydrogens(st, labels=["O1"])
    assert list(h.placed) == [0] and h.added({"atoms": []})[1] == ["O1H"]
    with pytest.raises(ValueError, match="no atom O7"):
        Hydrogens(st, labels=["O7"])


def test_a_hydroxyl_group_turns_to_its_acceptor():
    """Methanol with an oxygen beside it: O-H points at it, and the methyl hydrogens stagger."""
    cell = Cell(12, 12, 12, 90, 90, 90)
    group = SuperspaceGroup.from_symbol("P 1")
    for angle in (20, 135, 250):
        a = np.radians(angle)
        # 2.8 A from O1 at 109 degrees from the bond to C1
        w = np.array([np.sin(np.radians(109.5)) * np.cos(a),
                      np.sin(np.radians(109.5)) * np.sin(a), -np.cos(np.radians(109.5))])
        st = Structure(cell, group, [Atom("C1", "C", [.5, .5, .5 - 1.42 / 12], .03),
                                     Atom("O1", "O", [.5, .5, .5], .03),
                                     Atom("O2", "O", np.array([.5, .5, .5]) + 2.8 * w / 12, .03)])
        h = Hydrogens(st, labels=["C1", "O1"])
        x = {a["label"]: np.array(a["x"]) for a in h.added({"atoms": []})[0]["atoms"]}
        assert sorted(x) == ["HC1A", "HC1B", "HC1C", "HO1"]
        out = (x["HO1"] - .5) @ cell.direct
        assert out @ w / np.linalg.norm(out) > np.cos(np.radians(8))


def test_the_density_overrules_the_surroundings(alcohol, capsys):  # noqa: F811
    folder, st, doc = alcohol
    project = folder / "bare.yaml"
    project.write_text(yaml.safe_dump(doc))
    at = {}
    for more in ([], ["--no-map"]):
        out = folder / f"h{len(more)}.yaml"
        assert main(["hydrogens", str(project), "--contents", "C7H9NO", *more, "-o",
                     str(out)]) == 0
        assert "36 hydrogens in the cell, 36 in the formula" in capsys.readouterr().out
        doc = yaml.safe_load(out.read_text())
        at[len(more)] = {a["label"]: away(st, [a["x"]])[0] for a in doc["atoms"]
                         if a["element"] == "H"}
    p = Project.load(folder / "h0.yaml")
    assert p.refinement(p.reflections()[0]).refine(cycles=5).R1 < 0.04
    print(at)
    assert max(at[0].values()) < 0.25
    assert at[1]["HO1"] > 0.5                        # nothing around it says where it is
