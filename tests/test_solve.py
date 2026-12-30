"""Structure solution: crystals made here, forgotten, and found again from their intensities alone.

The space group is identified by spglib, the model by its fit to the intensities, and the phases
of the operations by their definition F(H R) = F(H) exp(-2 pi i H.v).
"""
import json
from itertools import product

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.crenels import Trials, finer
from aperiodic.data import Components, Reflections
from aperiodic.modulate import (Pattern, apart, from_the_pattern, lacking, likely_groups, merged,
                                settled, shared_sites, solve_modulated, superspace_groups,
                                with_missing)
from aperiodic.project import PowderProject, Project, solved_document
from aperiodic.single import halves
from aperiodic.solve import (Phases, Profile, Shared, diffraction_groups, equivalent, expanded,
                             extinctions, formula, lattice_rotations, powder_groups, solve,
                             space_groups, surplus, trimmed, twin_symmetry, units)
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from aperiodic.twinned import divided, fractions_from, with_fractions

spglib = pytest.importorskip("spglib")


def reflections(cell, stol, orders=((),)):
    """All in the sphere, by their main reflection."""
    n = [int(2 * stol * a) + 1 for a in cell.parameters[:3]]
    h = np.array(list(product(*[range(-k, k + 1) for k in n])))
    h = np.array([[*v, *m] for v in h for m in orders])
    return h[h.any(axis=1) & (cell.stol(h[:, :3]) <= stol)]


def crystal(symbol, parameters, contents, seed, apart):
    """Random atoms in general positions, none closer than `apart` to another."""
    rng, cell = np.random.default_rng(seed), Cell(*parameters)
    group = SuperspaceGroup.from_symbol(symbol)
    taken, atoms = np.zeros((0, 3)), []
    for element, n in contents:
        for k in range(n):
            for _ in range(20000):
                x = rng.random(3)
                images = np.array([op.R3 @ x + op.v[:3] for op in group.operations])
                every = np.vstack([taken, images[1:]]) - x
                every -= np.round(every)
                if np.linalg.norm(every @ cell.direct, axis=1).min(initial=9) > apart:
                    break
            else:
                raise AssertionError("no room")
            taken = np.vstack([taken, images])
            atoms.append(Atom(f"{element}{k + 1}", element, x, 0.02))
    return Structure(cell, group, atoms)


def measured(st, H, seed=0, noise=0.02):
    I = st.intensity(H)
    I = I[0] if isinstance(I, tuple) else I
    I = I * (1 + noise * np.random.default_rng(seed).normal(size=len(I)))
    return np.maximum(I, 0)


def number(structure):
    ops = structure.group.operations
    return spglib.get_spacegroup_type_from_symmetry(
        [op.R3 for op in ops], [op.v[:3] for op in ops],
        lattice=structure.cell.direct).number


def misfit(found, H, I):
    c = np.sqrt(found.intensity(H)[0] if isinstance(found.intensity(H), tuple)
                else found.intensity(H))
    o = np.sqrt(I)
    return abs(o - c * (o @ c) / (c @ c)).sum() / o.sum()


CASES = [("P -1", (7.1, 8.3, 9.2, 81, 97, 104), [("Cl", 1), ("O", 3), ("C", 6)], 2),
         ("P 1 21/c 1", (7.3, 9.1, 10.4, 90, 103, 90), [("S", 1), ("O", 2), ("C", 6)], 14),
         ("C 1 2/c 1", (14.1, 7.2, 11.3, 90, 109, 90), [("Cu", 1), ("O", 5)], 15),
         ("P 21 21 21", (7.2, 9.4, 11.8, 90, 90, 90), [("Cl", 1), ("N", 2), ("C", 6)], 19),
         ("P n a 21", (13.2, 8.1, 7.4, 90, 90, 90), [("S", 1), ("O", 3), ("C", 4)], 33),
         ("I 41/a", (13.1, 13.1, 8.7, 90, 90, 90), [("Zn", 1), ("O", 3)], 88),
         ("P -4 21 m", (11.2, 11.2, 7.1, 90, 90, 90), [("Mn", 1), ("O", 3)], 113),
         ("R -3 c:H", (13.4, 13.4, 14.8, 90, 90, 120), [("Fe", 1), ("O", 2)], 167),
         ("P 63/m", (11.7, 11.7, 8.2, 90, 90, 120), [("Ni", 1), ("O", 3)], 176),
         ("P a -3", (12.6, 12.6, 12.6, 90, 90, 90), [("Co", 1), ("O", 2)], 205)]


@pytest.mark.parametrize("symbol, parameters, contents, expected", CASES)
def test_the_group_and_every_atom_are_found_again(symbol, parameters, contents, expected):
    st = crystal(symbol, parameters, contents, expected, 1.35)
    assert number(st) == expected
    H = reflections(st.cell, 0.62)
    I = measured(st, H)
    s = solve(st.cell, H, I, dict(contents), Z=len(st.group))
    assert number(s.structure) == expected
    assert not s.missing and len(s.structure.atoms) == len(st.atoms)
    assert misfit(s.structure, H, I) < 0.12


def inside(structure):
    out = {}
    for i, a in enumerate(structure.atoms):
        out[a.element] = out.get(a.element, 0) + structure.multiplicity(i)
    return out


@pytest.mark.parametrize("symbol, parameters, contents, expected", [
    CASES[1], CASES[2], ("P 21 21 21", (7.2, 9.4, 11.8, 90, 90, 90), [("O", 2), ("N", 1), ("C", 8)], 19)])
def test_the_elements_alone_are_enough(symbol, parameters, contents, expected):
    st = crystal(symbol, parameters, contents, expected, 1.35)
    H = reflections(st.cell, 0.62)
    I = measured(st, H)
    s = solve(st.cell, H, I, ["H", *dict(contents)])
    assert number(s.structure) == expected
    assert inside(s.structure) == inside(st)         # how many atoms of each element there are
    assert misfit(s.structure, H, I) < 0.08


def test_what_the_elements_alone_cannot_do():
    st = crystal(*CASES[1][:3], 14, 1.35)
    H = reflections(st.cell, 0.4)
    I = measured(st, H)
    with pytest.raises(ValueError, match="--contents"):
        solve(st.cell, H, I, ["C", "H"], radiation="neutron")
    with pytest.raises(ValueError, match="no element but hydrogen"):
        solve(st.cell, H, I, ["H"])
    from aperiodic.__main__ import named_elements
    assert named_elements(["C,N", "O", "C"]) == ["C", "N", "O"]
    with pytest.raises(ValueError, match="only names"):
        named_elements(["C6", "O"])


def test_steps_of_the_single_crystal_search():
    from aperiodic.single import P1, Crystal, Model, alike, gauss_newton
    rng = np.random.default_rng(1)
    J, r = rng.normal(size=(200, 12)), rng.normal(size=200)
    exact = np.linalg.solve(J.T @ J, J.T @ r)
    assert np.allclose(gauss_newton(J, r, 0.0, 40, 1e-10), exact, atol=1e-8)
    st = crystal(*CASES[1][:3], 14, 1.35)
    H = reflections(st.cell, 0.4)
    F = st.structure_factors(H)[0]
    # all atoms of the cell without symmetry scatter as the crystal does
    everywhere = Model(None, st, 4, {}, 0.0).everywhere()
    assert np.allclose(Crystal(st.cell, H, abs(F)**2, None, "xray", None).structure(
        P1, everywhere).structure_factors(H)[0], F, atol=1e-6 * abs(F).max())
    many = [Atom(f"C{k}", "C", rng.random(3), 0.03) for k in range(1, 13)]
    labels = [a.label for a in Model(None, type(st)(st.cell, st.group, many), 4, {}, 0.0).everywhere()]
    assert len(set(labels)) == len(labels) == 48    # C1 and C11 must not meet
    # another origin and the other hand are the same structure, other phases are not
    H3 = H[:, :3].astype(int)
    moved = F.conj() * np.exp(2j * np.pi * H3 @ [0.25, 0.5, 0.125])
    assert alike(H3, F, moved) > 0.95
    assert alike(H3, F, abs(F) * np.exp(2j * np.pi * rng.random(len(F)))) < 0.4


def test_the_formula_units_come_from_the_data():
    st = crystal("P 1 21/c 1", (7.3, 9.1, 10.4, 90, 103, 90), [("S", 1), ("O", 2), ("C", 6)],
                 3, 1.35)
    H = reflections(st.cell, 0.6)
    s = solve(st.cell, H, measured(st, H), "S O2 C6 H9")
    assert s.formula_units == 4
    assert len(units(formula("S O2 C6 H9"), st.cell.volume, 4)) > 1


def test_the_operations_are_read_from_exact_phases():
    st = crystal("P 21 21 21", (7.2, 9.4, 11.8, 90, 90, 90), [("Cl", 1), ("C", 3)], 5, 1.4)
    H = reflections(st.cell, 0.4)
    F = st.structure_factors(H)[0]
    moved = np.array([0.13, 0.27, 0.41])             # an origin that nobody knows
    F = F * np.exp(2j * np.pi * H @ moved)
    rotations = [R[:3, :3] for R in lattice_rotations(st.cell)]
    best = max((c for c in space_groups(Phases(H, F, rotations))), key=lambda c: (c.order, c.mean))
    assert best.name == "P 21 21 21" and best.score > 0.999
    # and the true group is among those of the intensities, with the inversion added
    groups, R = diffraction_groups(H, abs(F) ** 2, rotations)
    assert len(groups[0]) == 8
    every, I = expanded(H, abs(F) ** 2, groups[0])
    assert len(every) >= len(H)


def modulated():
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2", "x1+1/2,x2+1/2,x3,x4"],
                            [0.182, 0, 0.318])
    wave = [[[0.04, 0, 0.024], [0, 0.06, 0]]]
    atoms = [Atom("Sr1", "Sr", [0.18, 0, 0.27], 0.01, disp=[[[0, 0.036, 0], [0, 0.012, 0]]]),
             Atom("P1", "P", [0.42, 0, 0.71], 0.01, disp=[[[0, 0.044, 0], [0, -0.02, 0]]]),
             Atom("O1", "O", [0.33, 0.24, 0.62], 0.015, disp=wave)]
    st = Structure(Cell(9.2, 6.1, 7.4, 90, 104, 90), group, atoms)
    for i in range(len(atoms)):
        st.symmetrise(i)
    return st


def test_a_modulated_structure_in_superspace():
    st = modulated()
    H = reflections(st.cell, 0.62, [(m,) for m in range(-2, 3)])
    I = measured(st, H)
    s = solve(st.cell, H, I, "Sr P O2", st.q, Z=4)
    assert number(s.structure) == number(st) == 12
    assert len(s.structure.group) == len(st.group)
    # reflections absent by the internal translation of the two-fold axis: h0l with odd m
    absent = s.structure.absent(np.array([[2, 0, 1, 1], [2, 0, 1, 2], [2, 0, 1, 0]]))
    assert (absent == st.absent(np.array([[2, 0, 1, 1], [2, 0, 1, 2], [2, 0, 1, 0]]))).all()
    assert [a.element for a in s.structure.atoms] == ["Sr", "P", "O"]
    for a, b in zip(s.structure.atoms, st.atoms):    # the size of the wave has no origin
        size = [np.sqrt(((np.array(k.disp[0]) @ st.cell.direct) ** 2).sum()) for k in (a, b)]
        assert size[0] == pytest.approx(size[1], rel=0.25)
    assert misfit(s.structure, H, I) < 0.2


def stepped(*partial):
    """The atoms of a modulated crystal, with some that are there for a part of x4 only."""
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2", "x1+1/2,x2+1/2,x3,x4"],
                            [0.182, 0, 0.318])
    atoms = [Atom("Sr1", "Sr", [0.18, 0, 0.27], 0.01, disp=[[[0, 0.02, 0], [0, 0.012, 0]]]),
             Atom("P1", "P", [0.42, 0, 0.71], 0.01, disp=[[[0, 0.02, 0], [0, -0.02, 0]]]),
             Atom("O1", "O", [0.33, 0.24, 0.62], 0.015, disp=[[[0.02, 0, 0.01], [0, 0.02, 0]]])]
    atoms = [a for a in atoms if a.label not in {b.label for b in partial}] + list(partial)
    st = Structure(Cell(9.2, 6.1, 7.4, 90, 104, 90), group, atoms)
    for i in range(len(atoms)):
        st.symmetrise(i)
    return st


@pytest.mark.parametrize("contents, widths, partial", [
    ("Sr P O2 F0.8", {"F": 0.4}, [Atom("F1", "F", [.05, .33, .45], .015, crenel=(.3, .4))]),
    ("Sr P O2 As1.2 N0.8", {"As": 0.6, "N": 0.4}, [
        Atom("As1", "As", [.05, .30, .55], .015, crenel=(.3, .6)),
        Atom("N1", "N", [.05, .30, .55], .015, crenel=(.8, .4))]),
    ("Sr P O2", {"O": 1.0}, [Atom("O1", "O", [.33, .24, .62], .015, crenel=(.35, 1.),
                                  disp=[[[.05, .02, .03], [0, 0, 0]]], legendre=True)])])
def test_atoms_that_come_and_go_or_jump(contents, widths, partial):
    st = stepped(*partial)
    H = reflections(st.cell, 0.6, [(m,) for m in range(-2, 3)])
    I = measured(st, H)
    I = I * (1 + 0.05 * np.random.default_rng(1).normal(size=len(I)))
    s = solve(st.cell, H, I, contents, st.q, Z=4)
    found = {a.element: a for a in s.structure.atoms}
    assert not s.missing and sorted(found) == sorted(a.element for a in st.atoms)
    assert {k for k, a in found.items() if a.crenel is not None} == set(widths)
    for name, width in widths.items():
        assert found[name].crenel[1] == pytest.approx(width, abs=0.01)
        assert found[name].label in s.steps
    if len(widths) == 2:                             # they take turns
        assert (found["As"].crenel[0] - found["N"].crenel[0]) % 1 == pytest.approx(0.5, abs=0.01)
    assert misfit(s.structure, H, I) < 0.06


@pytest.mark.parametrize("contents, width, atom, whole", [
    ("Sr P O2 F0.8", 0.4, Atom("F1", "F", [.05, .33, .45], .015, crenel=(.3, .4)), True),
    ("Sr P O2", 1.0, Atom("O1", "O", [.33, .24, .62], .015, crenel=(.35, 1.),
                          disp=[[[.05, .02, .03], [0, 0, 0]]], legendre=True), False),
    ("Sr P O2", None, None, True)])
def test_atoms_that_come_and_go_or_jump_in_a_twin(contents, width, atom, whole):
    """Of two domains, 0.7 and 0.3, that share all their spots or those with l = 3n."""
    st = stepped(*[atom] if atom else [])
    H = reflections(st.cell, 0.6, [(m,) for m in range(-2, 3)])
    law = np.diag([-1, 1, 1, 1] if whole else [-1, -1, 1, 1])
    other, both = H @ law, H[:, 2] % 3 == 0
    if whole:
        both[:] = True
    alone, n = np.count_nonzero(~both), len(H)
    spot = np.r_[np.arange(n), np.arange(n)[both], n + np.arange(alone)]
    domain = np.repeat([1, 2], n)
    parts = np.vstack([H, other[both], other[~both]])
    I = np.bincount(spot, np.where(domain == 1, 0.7, 0.3) * st.intensity(parts)[0])
    I = I * (1 + 0.05 * np.random.default_rng(1).normal(size=len(I)))
    refl = Reflections.make(np.vstack([H, other[~both]]), I, np.ones(len(I)))
    if not whole:
        refl.components = Components(spot, domain, parts)
    laws = [law] if whole else []
    laue, fractions = twin_symmetry(refl, laws, [0.3], st.group,
                                    [R[:4, :4] for R in lattice_rotations(st.cell, st.q)])
    s = solve(st.cell, refl.H, refl.I, contents, st.q, Z=4, laue=laue,
              shared=Shared.twin(refl, laws, fractions, st.group))
    assert len(s.structure.group) == len(st.group) and not s.missing and not s.doubt
    found = {a.element: a for a in s.structure.atoms}
    jumping = [k for k, a in found.items() if a.crenel is not None]
    assert jumping == ([atom.element] if atom else [])
    if atom:
        assert found[atom.element].crenel[1] == pytest.approx(width, abs=0.01)
    assert s.fractions == pytest.approx([0.3], abs=0.01) and s.reached < 0.04
    assert misfit(s.structure, H, st.intensity(H)[0]) < 0.02


@pytest.mark.parametrize("jumps", [True, False])
def test_a_small_jump_needs_a_finer_model(jumps):
    """0.18 A to both sides of a mirror plane, beside an atom that is described too coarsely."""
    P = Atom("P1", "P", [.42, .03, .71], .01, crenel=(.4, .5), disp=[[[.004, 0, 0], [0, 0, 0]]],
             legendre=True) if jumps else \
        Atom("P1", "P", [.42, 0, .71], .01, disp=[[[0, .02, 0], [0, -.01, 0]],
                                                  [[.004, 0, 0], [0, 0, .003]]])
    O = Atom("O1", "O", [.33, .24, .62], .015, crenel=(.35, 1.), legendre=True,
             disp=[[[.05, .02, .03], [0, 0, 0]], [[.02, -.02, .01], [.01, .02, 0]]])
    st = stepped(P, O)
    H = reflections(st.cell, 0.45, [(m,) for m in range(-3, 4)])
    I = measured(st, H) * (1 + 0.05 * np.random.default_rng(1).normal(size=len(H)))
    start = stepped(Atom("P1", "P", [.42, 0, .71], .01, disp=[[[0, .01, 0], [0, -.01, 0]]]),
                    Atom("O1", "O", [.33, .24, .62], .015, crenel=(.35, 1.), legendre=True,
                         disp=[[[.05, .02, .03], [0, 0, 0]]]))
    model, taken = finer(Trials(start, H, I), start, 3)
    assert set(taken) == ({"P1"} if jumps else set())
    if jumps:
        found = next(a for a in model.atoms if a.label == "P1")
        assert (found.crenel[0] - .4 + .25) % .5 == pytest.approx(.25, abs=.02)
        assert abs(found.x[1]) == pytest.approx(.03, abs=.006)     # its waves share in it


def test_the_command_writes_a_project_that_refines(tmp_path, capsys):
    st = crystal("P 1 21/c 1", (7.3, 9.1, 10.4, 90, 103, 90), [("S", 1), ("O", 2), ("C", 6)],
                 3, 1.35)
    H = reflections(st.cell, 0.6)
    I = measured(st, H)
    np.savetxt(tmp_path / "a.hkl", np.column_stack([H, I, 0.02 * I + 0.1]),
               fmt="%d %d %d %.4f %.4f")
    (tmp_path / "a.yaml").write_text(
        "cell: [7.3, 9.1, 10.4, 90, 103, 90]\ndata: {file: a.hkl, format: hkl}\n")
    assert main(["solve", str(tmp_path / "a.yaml"), "--contents", "S O2 C6 H9"]) == 0
    out = capsys.readouterr().out
    assert "space group P 1 21/c 1, 4 operations" in out and "4 formula units" in out
    p = Project.load(tmp_path / "a_solved.yaml")
    res = p.refinement(p.reflections()[0]).refine(cycles=30)
    assert res.converged and res.R1 < 0.03


def far(a, b):
    """The largest distance of an atom of `b` from the nearest of its element in `a`, with the
    origin and hand of `a` chosen to suit."""
    def every(st):
        out = [(at.element, op.R3 @ at.x + op.v[:3]) for at in st.atoms
               for op in st.group.operations]
        return [e for e, _ in out], np.array([x for _, x in out]) % 1
    (ea, xa), (eb, xb) = every(a), every(b)
    best = np.inf
    for hand in 1, -1:
        for shift in product((0, 0.25, 0.5, 0.75), repeat=3):
            d = xb[:, None] - (hand * xa + shift)[None]
            d = np.linalg.norm((d - np.round(d)) @ a.cell.direct, axis=2)
            d[np.array(eb)[:, None] != np.array(ea)[None]] = np.inf
            best = min(best, d.min(axis=1).max())
    return best


def test_a_twin_whose_spots_all_overlap(tmp_path, capsys):
    """Monoclinic with a right angle, both domains on every spot."""
    cell = (7.3, 9.1, 10.4, 90, 90, 90)
    st = crystal("P 1 21/c 1", cell, [("S", 1), ("O", 2), ("C", 6)], 3, 1.35)
    H = reflections(st.cell, 0.62)
    law = np.diag([1, -1, -1])
    I = 0.6 * measured(st, H) + 0.4 * measured(st, H @ law, 1)
    np.savetxt(tmp_path / "a.hkl", np.column_stack([H, I, 0.02 * I + 0.1]),
               fmt="%d %d %d %.4f %.4f")
    (tmp_path / "a.yaml").write_text(
        f"cell: {list(cell)}\ndata: {{file: a.hkl, format: hkl}}\n"
        "refine: {twin: {laws: [[[1, 0, 0], [0, -1, 0], [0, 0, -1]]], fractions: [0.4]}}\n")
    assert main(["solve", str(tmp_path / "a.yaml"), "--contents", "S O2 C6"]) == 0
    assert "twin of 2 domains" in capsys.readouterr().out
    p = Project.load(tmp_path / "a_solved.yaml")
    assert number(p.structure) == 14
    assert far(p.structure, st) < 0.5
    res = p.refinement(p.reflections()[0]).refine(cycles=30)
    assert res.R1 < 0.03 and res.values["twin2"] == pytest.approx(0.4, abs=0.02)


@pytest.mark.parametrize("known", [(), ("--group", "P n m a")])
def test_a_powder(tmp_path, capsys, known):
    """With the group left open, and with the one that the absent peaks show."""
    cell = [8.48, 5.398, 6.958, 90, 90, 90]
    atoms = [("Pb", "Pb", .188, .25, .167), ("S", "S", .063, .25, .686), ("O1", "O", -.095, .25, .6),
             ("O2", "O", .181, .25, .543), ("O3", "O", .085, .026, .806)]
    doc = {"phases": [{"name": "a", "cell": cell, "symmetry": "P n m a", "atoms": [
        {"label": n, "element": e, "x": [x, y, z], "U": .01} for n, e, x, y, z in atoms]}],
        "patterns": [{"file": "a.xy", "format": "xy", "radiation": "neutron", "wavelength": 1.6,
                      "background": [50.0], "profile": {"U": .05, "V": -.05, "W": .04}}],
        "refine": {"free": [["b*"]]}}
    tth = np.arange(10, 150, 0.05)
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    p = PowderProject(doc, tmp_path)
    r = p.refinement()
    y = r.calculate()[0]
    y -= y.min()
    y = np.random.default_rng(0).poisson(50 + y * (2e4 / y.max()))
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, y]))
    truth = p.phases[0].structure
    del doc["phases"][0]["atoms"], doc["phases"][0]["symmetry"]
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(doc))
    assert main(["solve", str(tmp_path / "a.yaml"), "--contents", "Pb S O4", *known]) == 0
    assert "peaks" in capsys.readouterr().out
    found = Project.load(tmp_path / "a_solved.yaml").phases[0].structure
    assert number(found) == 62
    assert far(found, truth) < 0.5
    if known:                                            # what was written refines as it is
        assert main(["refine", str(tmp_path / "a_solved.yaml")]) == 0
        better = Project.load(tmp_path / "a_solved_refined.yaml").phases[0].structure
        assert far(better, truth) < 0.02


@pytest.mark.parametrize("symbol, parameters", [
    ("I a -3", (10.6, 10.6, 10.6, 90, 90, 90)), ("P 1 21/n 1", (6.8, 7.1, 6.5, 90, 103.3, 90)),
    ("P n m a", (8.5, 5.4, 7.0, 90, 90, 90)), ("P 21 21 21", (7.0, 9.1, 11.3, 90, 90, 90))])
def test_the_empty_peaks_of_a_powder_name_the_group(symbol, parameters):
    """Heavy atoms alone look more symmetrical than the crystal, so the phases mislead; what is
    absent does not. One in 20 of the empty peaks is given intensity, as an impurity would."""
    st = crystal(symbol, parameters, [("Y", 2)], 5, 1.5)
    st.atoms.append(Atom("O1", "O", [0.391, 0.152, 0.38], U=0.01))
    st = Structure(st.cell, st.group, st.atoms, "xray", 0.7)
    rotations = lattice_rotations(st.cell)
    H = reflections(st.cell, 0.45)
    I = st.intensity(np.pad(H, ((0, 0), (0, 1))))[0]
    kinds, spot = np.unique(np.sort(np.array([H @ R[:3, :3] for R in rotations]) @ [10000, 100, 1],
                                    axis=0), axis=1, return_inverse=True)
    spot, n = spot.ravel(), kinds.shape[1]
    total = np.bincount(spot, I, n)
    rng = np.random.default_rng(3)
    esd = np.full(n, 0.01 * total.mean())
    fitted = total + esd * rng.normal(size=n)
    empty = np.flatnonzero(total < 1e-9 * total.max())
    fitted[empty[:len(empty) // 20]] += 30 * esd[0]
    shared = Shared(H, spot, np.ones(len(H)), total, True, fitted, esd)
    evidence, count, names = extinctions(st.cell, shared, rotations)[0]
    assert symbol in names and count == len(empty)


def powder_sums(st, stol=0.5, noise=0.01, apart=2e-4):
    """The peaks of a powder of a modulated crystal, first satellites included: what lies closer
    than `apart` in sin(theta)/lambda is one peak."""
    return powder_sums_of(st, stol, noise, apart, [(m,) for m in (-1, 0, 1)])


def powder_sums_of(st, stol=0.35, noise=0.01, apart=2e-4, orders=((0,),)):
    H = reflections(st.cell, stol, orders)
    I = st.intensity(H)[0]
    s = st.cell.stol(st.group.scattering(H))
    order = np.argsort(s)
    H, I, s = H[order], I[order], s[order]
    spot = np.r_[0, np.cumsum(np.diff(s) > apart)]
    total = np.bincount(spot, I)
    rng = np.random.default_rng(1)
    esd = noise * total + 1e-3 * total.mean()
    fitted = total + esd * rng.normal(size=len(total))
    return Shared(H, spot, np.ones(len(H)), fitted, True, fitted, esd)


def test_superspace_groups_of_an_average_group():
    st = modulated()
    rows = [(op.R3.astype(int), op.v[:3]) for op in st.group.operations]
    groups = superspace_groups(rows, st.cell, st.q)
    assert all(len(g) == len(st.group) for g in groups)
    kinds = {tuple(sorted(op.key() for op in g.operations)) for g in groups}
    assert len(kinds) == len(groups)
    assert tuple(sorted(op.key() for op in st.group.operations)) in kinds
    # q = (a, 0, c) has no group with a two-fold axis along c
    assert superspace_groups([(np.eye(3, dtype=int), np.zeros(3)),
                              (np.diag([-1, -1, 1]), np.zeros(3))], st.cell, st.q) == []


def test_the_empty_peaks_name_the_superspace_group():
    st = modulated()
    rotations = [R[:3, :3] for R in lattice_rotations(st.cell, st.q)]
    best = likely_groups(st.cell, st.q, powder_sums(st), rotations)[0]
    probe = np.array([[2, 0, 1, 1], [2, 0, 1, 0], [2, 1, 1, 1], [1, 1, 0, 1]])
    assert any(sg == "C 1 2/m 1" and (g.absent(probe) == st.group.absent(probe)).all()
               for sg, g in best[2])


def test_a_modulated_structure_from_the_peaks_of_a_powder():
    st = modulated()
    s = solve_modulated(st.cell, "Sr P O2", st.q, powder_sums(st), Z=4, name="C 1 2/m 1", tries=6)
    found = s.structure
    assert number(found) == number(st) == 12 and s.R < 0.1
    probe = np.array([[2, 0, 1, 1], [2, 0, 1, 2], [2, 0, 1, 0]])
    assert (found.absent(probe) == st.absent(probe)).all()
    size = [np.sqrt(((np.array(a.disp[0]) @ st.cell.direct) ** 2).sum())
            for k in (found, st) for a in k.atoms[:1]]
    assert size[0] == pytest.approx(size[1], rel=0.1)


def drawn(shared, st, width=0.0015, points=1500):
    """The same peaks as a pattern: Gaussians on a background that is not flat."""
    n = len(shared.fitted)
    place = np.zeros(n)
    place[shared.spot] = st.cell.stol(shared.H[:, :3] + shared.H[:, 3:] @ np.atleast_2d(st.q))
    x = np.linspace(place.min() - 0.01, place.max() + 0.01, points)
    shapes = np.exp(-0.5 * ((x[:, None] - place) / width) ** 2)
    basis = np.polynomial.chebyshev.chebvander(np.linspace(-1, 1, points), 3)
    esd = np.full(points, 0.002 * shared.I.max())
    y = shapes @ np.bincount(shared.spot, st.intensity(shared.H)[0], n) + esd[0] * (
        basis @ [90, -30, 10, 5] + np.random.default_rng(2).normal(size=points))
    return shapes, basis, y, esd


def test_the_pattern_as_a_function_of_the_sums():
    """Whatever the sums, it says what a fit of the background would leave."""
    st = modulated()
    shapes, basis, y, esd = drawn(powder_sums(st), st)
    p = Profile.of(shapes, basis, y, esd)
    S = np.random.default_rng(4).random(shapes.shape[1]) * y.max()
    left = (y - shapes @ S) / esd
    left = left - basis @ np.linalg.lstsq(basis, left, rcond=None)[0]
    assert ((p.target - p.factor @ S) ** 2).sum() + p.rest == pytest.approx(left @ left)
    assert p.points == len(y)


def test_light_atoms_found_from_the_pattern():
    """The oxygen starts at a wrong place, with the waves of nothing."""
    st, wrong = modulated(), modulated()
    shared = powder_sums(st)
    shared.profile = Profile.of(*drawn(shared, st))
    pattern = Pattern(st.cell, st.q, st.group, shared)
    light = [i for i, a in enumerate(st.atoms) if a.element == "O"]
    assert light
    for i in light:
        wrong.atoms[i].x = wrong.atoms[i].x + st.site_projector(i)[1:4, 1:4] @ [0.13, 0.17, 0.21]
        wrong.atoms[i].disp = wrong.atoms[i].disp * 0
    wrong.set(wrong.get())
    start = pattern.misfit(pattern.compare(wrong, 0.0)[0])
    found = from_the_pattern(pattern, [(0, 0.0, wrong, 0)], [], light, np.random.default_rng(0), 25)
    assert [t[0] for t in found] == sorted(t[0] for t in found)
    assert found[0][0] < 1.2 < start
    probe = reflections(st.cell, 0.4, [(m,) for m in (-1, 0, 1)])
    known, new = st.intensity(probe)[0], found[0][2].intensity(probe)[0]
    assert np.corrcoef(known, new)[0, 1] > 0.99


def test_a_missing_atom_found_from_the_pattern():
    """Without the oxygen: its place is looked for, as many atoms as the formula has."""
    st = modulated()
    shared = powder_sums(st)
    shared.profile = Profile.of(*drawn(shared, st))
    pattern = Pattern(st.cell, st.q, st.group, shared)
    gone = next(i for i, a in enumerate(st.atoms) if a.element == "O")
    want = st.multiplicity(gone)
    rest = Structure(st.cell, st.group, [a for i, a in enumerate(modulated().atoms) if i != gone],
                     st.radiation, st.wavelength)
    start = pattern.misfit(pattern.compare(rest, 0.0)[0])
    found = from_the_pattern(pattern, [(0, 0.0, rest, 0)], [], [], np.random.default_rng(0), 40,
                             missing={"O": want})
    assert found[0][0] < 1.2 < start
    best = found[0][2]
    assert not lacking(best, {"O": want}, len(rest.atoms))
    assert lacking(rest, {"O": want}, len(rest.atoms)) == {"O": want}
    probe = reflections(st.cell, 0.4, [(m,) for m in (-1, 0, 1)])
    assert np.corrcoef(st.intensity(probe)[0], best.intensity(probe)[0])[0, 1] > 0.99


def test_an_atom_too_close_to_its_images_settles_between_them():
    group = SuperspaceGroup(["-x1,-x2,-x3", "-x1,x2,-x3"])                      # 2/m
    st = Structure(Cell(6, 7, 8, 90, 100, 90), group, [Atom("Sr", "Sr", [0.25, 0.25, 0.3])])
    for x, where, count in (([.05, .04, .98], [0, 0, 1], 1), ([.52, .3, .04], [.5, .3, 0], 2),
                            ([.3, .46, .2], [.3, .5, .2], 2), ([.3, .3, .2], [.3, .3, .2], 4)):
        y, n = settled(st, np.array(x))
        assert y == pytest.approx(where, abs=1e-5) and n == count
    # two atoms fill a site, and nothing has room for a half of one
    more = with_missing(st, {"O": 2}, np.random.default_rng(0))
    assert sum(more.multiplicity(i) for i, a in enumerate(more.atoms) if a.element == "O") == 2
    assert with_missing(st, {}, np.random.default_rng(0)) is st


def test_an_atom_on_top_of_its_own_image_becomes_one():
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2"], [0.2, 0, 0.3])
    wave = [[[0.01, 0, 0], [0, 0.02, 0]]]
    st = Structure(Cell(6, 7, 8, 90, 100, 90), group, [
        Atom("Sr", "Sr", [0.25, 0.25, 0.3], disp=wave), Atom("O1", "O", [0.5, 0.47, 0.5], disp=wave),
        Atom("O2", "O", [0.0, 0.3, 0.0], disp=wave)])
    assert [st.multiplicity(i) for i in range(3)] == [4, 2, 2]
    one, moved = merged(st)
    assert moved == [1] and [one.multiplicity(i) for i in range(3)] == [4, 1, 2]
    assert one.atoms[1].x == pytest.approx([.5, .5, .5]) and not one.atoms[1].disp.any()
    assert merged(st, tied={1}) == (st, []) and merged(one) == (one, [])


def test_atoms_are_not_put_on_each_other():
    st = Structure(Cell(6, 7, 8, 90, 90, 90), SuperspaceGroup(["-x1,-x2,-x3"]),
                   [Atom("Sr", "Sr", [0.1, 0.2, 0.3]), Atom("O", "O", [0.5, 0.5, 0.5])])
    assert apart(st, 1, np.array([0.4, 0.7, 0.3]))
    assert not apart(st, 1, np.array([0.9, 0.85, 0.65]))        # beside the image of Sr
    assert not apart(st, 1, np.array([0.05, 0.0, 0.0]))         # beside its own


def test_two_elements_on_one_site(tmp_path):
    """Two Sm sites where the formula has one Sm and one K for them."""
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4"], [0, 0, 0.3])
    wave = [[[0.01, 0, 0], [0, 0.02, 0]]]
    atoms = [Atom("Sm1", "Sm", [0.1, 0.2, 0.3], disp=wave), Atom("O1", "O", [0.4, 0.1, 0.6], disp=wave)]
    plain = Structure(Cell(6, 7, 8, 90, 90, 90), group, atoms)
    both, pairs = shared_sites(atoms, {"Sm": 1, "K": 1, "O": 2}, plain)
    assert [a.element for a in both] == ["Sm", "O", "K"] and pairs == [(0, 2)]
    assert both[0].occ == both[2].occ == pytest.approx(0.5)
    assert shared_sites(atoms, {"Sm": 2, "O": 2}, plain) == (atoms, [])
    assert shared_sites(atoms, {"Sm": 1, "O": 2}, plain) == (atoms, [])      # nothing to put there

    for i, sign in ((0, 1), (2, -1)):
        both[i] = Atom(both[i].label, both[i].element, both[i].x, 0.01, occ=0.5, disp=wave,
                       occ_mod=[[0.1 * sign, 0.2 * sign]])
    doc = {"phases": [{"name": "a", "cell": [6, 7, 8, 90, 90, 90], "q": [0, 0, 0.3], "mmax": 1}],
           "patterns": [{"file": "a.xy", "background": [1.0]}], "refine": {"free": [["b*"]]}}
    new = solved_document(doc, Structure(plain.cell, group, both), phase="a", pairs=[("Sm1", "K1")])
    ties = {(t["target"], t["source"]): t["factor"] for t in new["refine"]["links"]}
    assert ties["a:K1.x", "a:Sm1.x"] == ties["a:K1.xs1", "a:Sm1.xs1"] == 1
    assert ties["a:K1.occs1", "a:Sm1.occs1"] == -1
    assert new["phases"][0]["q"] == [0, 0, 0.3] and new["phases"][0]["mmax"] == 1


def test_sites_that_the_formula_has_no_atoms_for_are_taken_away():
    """A general site too many and a special one: only one choice leaves what the formula has."""
    group = SuperspaceGroup(["-x1,-x2,-x3"])
    atoms = [Atom("Y", "Y", [0.1, 0.2, 0.3]), Atom("O1", "O", [0.3, 0.1, 0.4]),
             Atom("O2", "O", [0.6, 0.7, 0.2]), Atom("O3", "O", [0.2, 0.8, 0.9]),
             Atom("O4", "O", [0.5, 0.0, 0.0]), Atom("O5", "O", [0.0, 0.5, 0.5])]
    assert surplus(atoms, group, {"Y": 2, "O": 6}) == {"O": 2}
    seen = []

    def misfit(kept):
        seen.append({a.label for a in kept})
        return "O2" in {a.label for a in kept}           # the one that the data do not show
    left = trimmed(atoms, group, {"Y": 2, "O": 6}, misfit)
    assert [a.label for a in left] == ["Y", "O1", "O3", "O4", "O5"]
    assert {"Y", "O1", "O2", "O3"} in seen               # the two special sites together are 2 too
    assert trimmed(atoms, group, {"Y": 2, "O": 8}, misfit) is atoms
    assert len(trimmed(atoms, group, {"Y": 2, "O": 7}, misfit)) == 5      # one special site


def test_what_cannot_be_solved_is_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="cannot read"):
        formula("NaCl!")
    with pytest.raises(ValueError, match="no satellites"):
        solve((5, 5, 5, 90, 90, 90), np.array([[1, 0, 0, 0]]), np.ones(1), "Na Cl", [0.1, 0, 0])
    (tmp_path / "p.yaml").write_text("phases: []\npatterns: []\n")
    assert main(["solve", str(tmp_path / "p.yaml"), "--contents", "Na Cl"]) == 2
    assert "needs a phase" in capsys.readouterr().err


def test_neutrons_and_nuclei_that_scatter_with_the_other_sign():
    """Hydrogen and titanium are holes in the density, and take part in the search as such."""
    st = crystal("P 21/n", (7.4, 8.1, 9.6, 90, 101, 90),
                 [("Ti", 1), ("O", 3), ("C", 4), ("H", 5)], 3, 1.2)
    st = Structure(st.cell, st.group, st.atoms, "neutron", 1.0)
    H = reflections(st.cell, 0.7)
    s = solve(st.cell, H, measured(st, H), "Ti O3 C4 H5", radiation="neutron", wavelength=1.0, Z=4)
    assert number(s.structure) == number(st)
    assert far(s.structure, st) < 0.1


def test_a_model_that_explains_nothing_of_a_powder_is_doubted():
    """The sums dealt out anew at random belong to no structure."""
    st = crystal("P -1", (5.1, 6.3, 7.2, 81, 97, 104), [("Cl", 1), ("O", 3)], 2, 1.35)
    shared = powder_sums_of(st, 0.4)
    order = np.random.default_rng(0).permutation(len(shared.I))
    for name in ("I", "fitted", "esd"):
        setattr(shared, name, getattr(shared, name)[order])
    shared.profile = Profile(np.diag(1 / shared.esd), shared.fitted / shared.esd, 0.0,
                             len(shared.esd))
    laue = powder_groups([R[:3, :3] for R in lattice_rotations(st.cell)])
    s = solve(st.cell, None, None, {"Cl": 2, "O": 6}, Z=1, shared=shared, laue=laue, tries=3)
    assert "nearly as atoms anywhere would" in s.doubt


# Twins that nobody named, and symmetry that is lost or holds only nearly -----------------------
LAW = np.diag([1, -1, -1])


def twinned(st, H, f, noise=0.02):
    return (1 - f) * measured(st, H, 0, noise) + f * measured(st, H @ LAW, 1, noise)


@pytest.mark.parametrize("f", [0.0, 0.1, 0.4])
def test_a_twin_that_nobody_named(tmp_path, capsys, f):
    """A small second domain shows in the atoms; a large one hides them until the law is tried."""
    cell = (7.3, 9.1, 10.4, 90, 90, 90)
    st = crystal("P 1 21/c 1", cell, [("S", 1), ("O", 2), ("C", 6)], 3, 1.35)
    H = reflections(st.cell, 0.62)
    I = twinned(st, H, f)
    np.savetxt(tmp_path / "a.hkl", np.column_stack([H, I, 0.02 * I + 0.1]),
               fmt="%d %d %d %.4f %.4f")
    (tmp_path / "a.yaml").write_text(f"cell: {list(cell)}\ndata: {{file: a.hkl, format: hkl}}\n")
    assert main(["solve", str(tmp_path / "a.yaml"), "--contents", "S O2 C6", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert any("probably a twin" in w for w in answer["warnings"]) == (f > 0)
    assert answer["data"].get("twin_fractions", [0]) == pytest.approx([f], abs=0.01)
    p = Project.load(tmp_path / "a_solved.yaml")
    assert far(p.structure, st) < 0.1 and number(p.structure) == 14
    twin = p.settings.get("twin")
    if f == 0:
        assert twin is None
    else:
        assert twin["fractions"] == pytest.approx([f], abs=0.01)
        law = np.array(twin["laws"][0])
        assert (abs(law) == np.eye(3)).all() and law[0, 0] != law[2, 2]  # not one of 2/m


@pytest.mark.parametrize("words", [["--contents", "S O2 C6"], ["--elements", "S", "O", "C"]])
def test_a_twin_whose_spots_overlap_in_part(tmp_path, words):
    """As in HKLF 5: the data say which domains add to a spot, the project says nothing."""
    cell = (7.3, 9.1, 10.4, 90, 97, 90)
    st = crystal("P 1 21/c 1", cell, [("S", 1), ("O", 2), ("C", 6)], 3, 1.35)
    H = reflections(st.cell, 0.62)
    first, second = measured(st, H), measured(st, H @ LAW, 1)
    lines = []
    for k, h in enumerate(H):
        both = h[0] % 3 == 0
        I = 0.7 * first[k] + (0.3 * second[k] if both else 0)
        if both:
            lines.append("%d %d %d %.4f %.4f -2" % (*(h @ LAW), I, 0.02 * I + 0.1))
        lines.append("%d %d %d %.4f %.4f 1" % (*h, I, 0.02 * I + 0.1))
    (tmp_path / "a.hkl").write_text("\n".join(lines) + "\n")
    (tmp_path / "a.yaml").write_text(f"cell: {list(cell)}\ndata: {{file: a.hkl, format: hkl5}}\n")
    assert main(["solve", str(tmp_path / "a.yaml"), *words]) == 0
    p = Project.load(tmp_path / "a_solved.yaml")
    assert far(p.structure, st) < 0.1 and number(p.structure) == 14
    assert p.settings["twin"]["fractions"] == pytest.approx([0.3], abs=0.01)


def test_the_spots_divided_between_the_domains():
    """With exact data what comes out are the intensities of one domain."""
    st = crystal("P 1 21/c 1", (7.3, 9.1, 10.4, 90, 90, 90), [("S", 1), ("O", 3)], 3, 1.35)
    H = reflections(st.cell, 0.5)
    n = len(H)
    refl = Reflections(np.pad(H, ((0, 0), (0, 1))), twinned(st, H, 0.3, 0), np.full(n, 1e-2),
                       np.ones(n, dtype=int))
    shared = Shared.twin(refl, [LAW], [0.3], st.group)
    turns = [R[:3, :3] for R in st.group.laue_rotations(True)]
    h, I, esd, names = divided(shared, refl.sigma, turns, st.cell)
    assert np.allclose(I, measured(st, h, noise=0), rtol=1e-3, atol=0.05)
    assert len(names) == len(shared.H) and (esd > 0).all()
    F2 = abs(st.structure_factors(shared.H)[0])**2
    assert fractions_from(F2, with_fractions(shared, [0.5]), refl.sigma) == pytest.approx([0.3],
                                                                                          abs=1e-3)


def test_one_wrong_reflection_does_not_hide_the_group():
    """A screw axis is seen although one reflection that it forbids was measured as a strong one."""
    st = crystal("P 21 21 21", (6.1, 8.3, 11.9, 90, 90, 90), [("S", 1), ("O", 3), ("C", 5)], 5, 1.3)
    H = reflections(st.cell, 0.6)
    I = measured(st, H)
    I[(abs(H) == [0, 3, 0]).all(axis=1)] = 3 * I.mean()
    s = solve(st.cell, H, I, "S O3 C5", sigma=0.02 * I + 0.1)
    assert len(s.structure.group) == 4 and far(s.structure, st) < 0.1


def test_noise_is_not_a_lack_of_symmetry():
    H = reflections(Cell(6, 7, 8, 90, 90, 90), 0.5)
    rng, I = np.random.default_rng(1), np.full(len(H), 10.0)
    I, turns = I + rng.normal(0, 5, len(H)), [np.eye(3, dtype=int), np.diag([1, -1, -1])]
    assert equivalent(H, I, turns)[1] > 0.4
    assert equivalent(H, I, turns, np.full(len(H), 5.0))[1] < 0.06


def test_a_symmetry_that_holds_only_nearly():
    """Most atoms obey P 21/n, a few do not: the crystal is P 21."""
    whole = crystal("P 1 21/n 1", (7.1, 8.4, 12.2, 90, 99, 90), [("Zn", 1), ("O", 3), ("C", 4)], 11,
                    1.35)
    part = [g for g in halves(whole.group) if sum((op.R3 == -np.eye(3)).all()
            for op in g.operations) == 0 and any(np.trace(op.R3) == -1 for op in g.operations)]
    assert len(halves(whole.group)) == 2 and len(part) == 1
    centre = next(op for op in whole.group.operations if (op.R3 == -np.eye(3)).all())
    rng, atoms = np.random.default_rng(2), []
    for a in whole.atoms:
        for k, x in enumerate((a.x, centre.R3 @ a.x + centre.v[:3])):
            by = 0.35 * rng.normal(size=3) / whole.cell.lengths if a.element != "Zn" and k else 0
            atoms.append(Atom(f"{a.label}{'ab'[k]}", a.element, x + by, a.U))
    st = Structure(whole.cell, part[0], atoms, "xray", 0.71)
    H = reflections(st.cell, 0.65)
    I = measured(st, H)
    s = solve(st.cell, H, I, "Zn O3 C4", sigma=0.02 * I + 0.1)
    assert len(s.structure.group) == 2 and s.group.name == "P 1 21 1"
    assert far(s.structure, st) < 0.15
