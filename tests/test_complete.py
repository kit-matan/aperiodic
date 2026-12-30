"""Elements and hydrogens of a molecule that is made here, stripped of what is to be found."""
import copy

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.complete import Choice, Completion, bond_order
from aperiodic.dual import DualSpace, likely_groups, solve_dual
from aperiodic.project import Project
from aperiodic.solve import diffraction_groups, expanded, lattice_rotations, solve
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_solve import crystal, reflections


def at(degrees, length=1.0):
    a = np.radians(degrees)
    return length * np.array([np.cos(a), np.sin(a), 0])


def aminobenzyl_alcohol():
    """H2N-C6H4-CH2-OH: {label: position in Angstrom} and {label: its hydrogens}."""
    ring = {f"C{k + 1}": at(60 * k, 1.39) for k in range(6)}
    up = np.array([0, 0, 1.0])
    carbon = ring["C4"] + at(180, 1.51)
    out = at(180, np.cos(np.radians(70.5)))
    oxygen = carbon + 1.42 * (out + np.sin(np.radians(70.5)) * up)
    side = np.sin(np.radians(70.5)) * np.array([[0, .866, -.5], [0, -.866, -.5]])
    heavy = {**ring, "N1": ring["C1"] + at(0, 1.38), "C7": carbon, "O1": oxygen}
    hydrogens = {f"C{k}": [ring[f"C{k}"] + at(60 * k - 60, .93)] for k in (2, 3, 5, 6)}
    hydrogens["N1"] = [heavy["N1"] + at(s * 60, .87) for s in (1, -1)]
    hydrogens["C7"] = [carbon + .97 * (out + s) for s in side]
    # 109 degrees from the bond to carbon, turned away from the ring
    bond = (carbon - oxygen) / 1.42
    across = np.cross(bond, [0, 1.0, 0])
    hydrogens["O1"] = [oxygen + .83 * (np.cos(np.radians(109.5)) * bond
                                       + np.sin(np.radians(109.5)) * across)]
    return heavy, hydrogens


def packed(heavy, hydrogens, cell, group, seed=1):
    """The molecule where its images leave it room: structure with all atoms."""
    rng = np.random.default_rng(seed)
    names = list(heavy) + [f"H{k + 1}{a}" for a, some in hydrogens.items() for k in range(len(some))]
    X = np.array(list(heavy.values()) + [x for some in hydrogens.values() for x in some])
    inverse = np.linalg.inv(cell.direct)
    for _ in range(20000):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        x = (X @ turn) @ inverse + rng.random(3)
        close = 9.0
        for op in group.operations[1:]:
            d = x[:, None] - (x @ op.R3.T + op.v[:3])
            close = min(close, np.linalg.norm((d - np.round(d)) @ cell.direct, axis=2).min())
        if close > 2.2:
            break
    else:
        raise AssertionError("no room")
    U = {"H": 0.05}
    return Structure(cell, group, [Atom(n, n[0], p, U.get(n[0], 0.03)) for n, p in zip(names, x)])


@pytest.fixture(scope="module")
def alcohol(tmp_path_factory):
    folder = tmp_path_factory.mktemp("alcohol")
    group = SuperspaceGroup.from_symbol("P 1 21/c 1")
    st = packed(*aminobenzyl_alcohol(), Cell(8.4, 7.9, 10.6, 90, 103, 90), group)
    H = reflections(st.cell, 0.65)
    H = H[(H[:, 2] > 0) | (H[:, 2] == 0) & (H[:, 0] >= 0)]
    I = 0.7 * st.intensity(np.pad(H, ((0, 0), (0, 1))))[0]
    s = 0.02 * I + 0.02 * I.mean() ** .5
    I = I + s * np.random.default_rng(4).normal(size=len(I))
    lines = [f"{h:4d}{k:4d}{l:4d} {i:14.4f} {e:12.4f}" for (h, k, l), i, e in zip(H, I, s)]
    (folder / "a.hkl").write_text("\n".join(lines) + "\n")
    doc = {"title": "made up", "cell": [8.4, 7.9, 10.6, 90, 103, 90], "symmetry": "P 1 21/c 1",
           "radiation": "xray", "wavelength": 0.71073,
           "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(), "U": 0.03}
                     for a in st.atoms if a.element != "H"],
           "data": {"file": "a.hkl", "format": "hkl"},
           "refine": {"scale": 0.7, "fix": ["*.occ"]}}
    return folder, st, doc


def check(st, new, truth=None):
    """Every atom of `st` is in `new`, at its place and as what it is."""
    assert len(new.atoms) == len(st.atoms)
    for a in st.atoms:
        d = np.array([b.x for b in new.atoms]) - a.x
        far = np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=1)
        b = new.atoms[far.argmin()]
        assert b.element == a.element, a.label
        assert far.min() < (0.25 if a.element == "H" else 0.02), a.label


def test_hydrogens_and_exchanged_elements(alcohol):
    folder, st, doc = alcohol
    doc = copy.deepcopy(doc)
    kinds = [a["element"] for a in doc["atoms"]]
    for a, k in zip(doc["atoms"], np.roll(kinds, 3)):            # O, N and C at wrong places
        a["element"] = k
    c = Completion(Project(doc, folder), {"C": 7, "H": 9, "N": 1, "O": 1})
    new = c.run()
    check(st, Project(new, folder).structure)
    assert c.found == c.wanted == 36 and c.R < 0.04
    shapes = {name: (choice.element, choice.count) for name, choice in zip(c.labels, c.chosen)}
    assert sorted(shapes.values()) == [("C", 0)] * 2 + [("C", 1)] * 4 + [("C", 2), ("N", 2), ("O", 1)]
    # the names say what the atoms are, and nothing is lost
    assert all(name[0] == k for name, (k, _) in shapes.items())
    assert len({a["label"] for a in new["atoms"]}) == len(st.atoms)
    assert all(b["on"] in shapes for b in new["riding"])


def test_without_a_formula_the_data_and_the_bonds_tell(alcohol):
    folder, st, doc = alcohol
    c = Completion(Project(copy.deepcopy(doc), folder))
    check(st, Project(c.run(anisotropic=False), folder).structure)
    assert c.wanted is None


def test_what_an_atom_was_may_no_longer_fit_its_bonds(alcohol):
    """It stays among the choices, and loses to a better one."""
    folder, _, doc = alcohol
    c = Completion(Project(copy.deepcopy(doc), folder), {"C": 7, "H": 9, "N": 1, "O": 1})
    c.data = c.average(c.project.reflections()[0])
    r = c.refined(c.start(), settle=True)[1]
    carried = [Choice(a["element"]) for a in doc["atoms"]]
    k = [a["label"] for a in doc["atoms"]].index("C1")                             # three bonds in a ring, one to nitrogen
    carried[k] = Choice("C", 3, "a shape it cannot have")
    chosen = c.judged(r, carried)
    assert len(chosen) == len(carried) and chosen[k].count == 0


def test_the_command_and_a_refinement_after_it(alcohol, tmp_path, capsys):
    folder, st, doc = alcohol
    (folder / "p.yaml").write_text(yaml.safe_dump(doc))
    out = tmp_path / "done.yaml"
    assert main(["complete", str(folder / "p.yaml"), "--contents", "C7 H9 N O", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "36 hydrogens in the cell, 36 in the formula" in text and "NH2" in text
    assert main(["refine", str(out)]) == 0
    assert "converged" in capsys.readouterr().out
    check(st, Project.load(tmp_path / "done_refined.yaml").structure)


def test_what_cannot_be_completed_is_refused(alcohol):
    folder, _, doc = alcohol
    doc = copy.deepcopy(doc)
    doc["atoms"][0].update(element="Fe", ion="Fe3+", moment=[0, 0, 1.0])
    with pytest.raises(ValueError, match="moments"):
        Completion(Project(doc, folder))


def test_bond_orders():
    import gemmi
    C, O, Zn = (gemmi.Element(k) for k in ("C", "O", "Zn"))
    assert bond_order(C, C, 1.54) == pytest.approx(1)
    assert 1.4 < bond_order(C, C, 1.39) < 1.8 and 1.8 < bond_order(C, O, 1.21) < 2.3
    assert bond_order(Zn, O, 1.9) == 0


# Random atoms, recycled -----------------------------------------------------------------------
def light(noise):
    """Thirteen light atoms in P 21 21 21, and intensities with errors of `noise` of themselves."""
    st = crystal("P 21 21 21", (5.9, 7.3, 20.4, 90, 90, 90), [("O", 3), ("N", 1), ("C", 9)], 8, 1.35)
    H = reflections(st.cell, 0.58)
    H = H[(H[:, 2] > 0) | (H[:, 2] == 0) & (H[:, 0] >= 0)]
    I = st.intensity(np.pad(H, ((0, 0), (0, 1))))[0]
    return st, H, np.maximum(I * (1 + noise * np.random.default_rng(3).normal(size=len(I))), 0)


def away(st, x):
    """The largest distance of an atom of `st` from the images of the points x."""
    images = np.concatenate([x @ op.R3.T + op.v[:3] for op in st.group.operations])
    d = images[None] - np.array([a.x for a in st.atoms])[:, None]
    return np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=2).min(axis=1).max()


def test_light_atoms_from_poor_intensities():
    st, H, I = light(0.4)
    s = solve(st.cell, H, I, "C9 N O3", Z=4, name="P 21 21 21", tries=2)
    assert s.group.name == "P 21 21 21" and len(s.structure.atoms) == 13 and not s.missing
    # each atom at its place, for one of the origins and hands
    x = np.array([a.x for a in s.structure.atoms])
    assert min(away(st, hand * x + origin) for hand in (1, -1)
               for origin in np.stack(np.meshgrid(*[[0, .5]] * 3), -1).reshape(-1, 3)) < 0.25


def test_absent_reflections_name_the_group():
    st, H, I = light(0.1)
    rotations = [R[:3, :3] for R in lattice_rotations(st.cell)]
    laue, _ = diffraction_groups(H, I, rotations)
    names, gone, _ = likely_groups(st.cell, H, I, laue)[0]
    assert names == ["P 21 21 21"] and gone > 10


def test_point_atoms_and_their_density():
    """The density of the factors has its maxima at the atoms, on every operation's grid."""
    st, H, _ = light(0)
    every, mean = expanded(H, st.intensity(np.pad(H, ((0, 0), (0, 1))))[0],
                           [op.R3 * s for op in st.group.operations for s in (1, -1)])
    space = DualSpace(st.cell, st.group, every, np.sqrt(mean), 52)
    x = np.array([a.x for a in st.atoms])
    assert space.agreement(x) > 0.93
    F = space.factors(x, space.H[space.strong])
    found, _ = space.maxima(space.density(space.E[space.strong] * np.exp(1j * np.angle(F))), 13)
    assert away(st, found) < 0.25


def test_nothing_is_found_in_noise():
    st, H, _ = light(0)
    rng = np.random.default_rng(0)
    laue = [[op.R3 * s for op in st.group.operations for s in (1, -1)]]
    assert solve_dual(st.cell, H, rng.exponential(size=len(H)), laue, 52, rng, "P 21 21 21",
                      tries=3) is None
