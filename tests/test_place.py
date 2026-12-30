"""Molecules placed in a cell from a powder pattern: patterns made here from a known structure."""
import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.place import Molecule, Search, contacts, rotations, turning
from aperiodic.project import PowderProject, Project
from aperiodic.solve import Profile
from aperiodic.symmetry import SuperspaceGroup
from test_complete import aminobenzyl_alcohol, packed
from test_solve import powder_sums_of

CELL = [8.6, 8.2, 10.1, 90, 90, 90]


def molecule():
    heavy, _ = aminobenzyl_alcohol()
    return [k.rstrip("0123456789") for k in heavy], np.array(list(heavy.values()))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A pattern of the molecule with one water, and the molecule folded otherwise in a file."""
    path = tmp_path_factory.mktemp("place")
    heavy, _ = aminobenzyl_alcohol()
    group = SuperspaceGroup.from_symbol("P 21 21 21")
    st = packed(heavy, {}, Cell(*CELL), group)
    atoms = [{"label": a.label, "element": a.element, "x": a.x.tolist(), "U": .03}
             for a in st.atoms] + [{"label": "O9", "element": "O", "x": free_place(st), "U": .03}]
    tth = np.arange(6, 60, 0.02)
    np.savetxt(path / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    doc = {"phases": [{"name": "a", "cell": CELL, "symmetry": "P 21 21 21", "atoms": atoms}],
           "patterns": [{"file": "a.xy", "format": "xy", "wavelength": 1.54, "background": [50.0],
                         "profile": {"U": .01, "V": -.01, "W": .01}}],
           "refine": {"free": [["b*"]]}}
    y = PowderProject(doc, path).refinement().calculate()[0]
    y = np.random.default_rng(0).poisson(50 + (y - y.min()) * (2e4 / np.ptp(y)))
    np.savetxt(path / "a.xy", np.column_stack([tth, y]))
    del doc["phases"][0]["atoms"]
    (path / "a.yaml").write_text(yaml.safe_dump(doc))
    names, X = molecule()
    a, b, out = X[3], X[7], X[8]                     # the oxygen turned about C4-C7
    w = (b - a) / np.linalg.norm(b - a)
    X[8] = b + rotations(1.3 * w[None])[0] @ (out - b)
    (path / "m.xyz").write_text(f"{len(X)}\n\n" + "\n".join(
        f"{n} {' '.join(map(str, x))}" for n, x in zip(names, X)))
    return path


def free_place(st):
    """Fractional coordinates as far from the atoms as the cell allows."""
    grid = np.stack(np.meshgrid(*[np.arange(0, 1, .05)] * 3), axis=-1).reshape(-1, 3)
    every = np.concatenate([[op.R3 @ a.x + op.v[:3] for op in st.group.operations]
                            for a in st.atoms])
    d = grid[:, None] - every
    d = np.linalg.norm((d - np.round(d)) @ st.cell.direct, axis=2).min(axis=1)
    # and not next to its own image
    own = np.min([np.linalg.norm(((v := grid - (grid @ op.R3.T + op.v[:3])) - np.round(v))
                                 @ st.cell.direct, axis=1) for op in st.group.operations[1:]],
                 axis=0)
    return grid[int(np.minimum(d, own).argmax())].tolist()


def test_a_molecule_and_a_water_found_and_refined(folder, capsys):
    assert main(["place", str(folder / "a.yaml"), str(folder / "m.xyz"), "O", "--torsions", "all",
                 "--tries", "4000"]) == 0
    said = capsys.readouterr().out
    assert "bonds that can turn: C4-C8" in said
    doc = yaml.safe_load((folder / "a_placed.yaml").read_text())
    body, = doc["phases"][0]["rigid"]
    assert len(body["atoms"]) == 9 and body["torsions"] == [["C4", "C7"]]
    assert doc["phases"][0]["symmetry"] == "P 21 21 21"
    assert main(["refine", str(folder / "a_placed.yaml"), "-o", str(folder / "r")]) == 0
    p = Project.load(folder / "r.yaml")
    r = p.refinement()
    s = r.statistics(r.calculate()[0])

    assert s["Rwp"] < 1.1 * s["Rexp"]


def test_what_cannot_be_placed_is_refused(folder, capsys):
    project, xyz = str(folder / "a.yaml"), str(folder / "m.xyz")
    for given in (["oxygen"], [xyz, "--torsions", "1,2,3"], [xyz, "--torsions", "1,77"],
                  [xyz, "--take", "0"]):
        assert main(["place", project, *given, "--tries", "48", "-o", str(folder / "no.yaml")])
    capsys.readouterr()
    assert not (folder / "no.yaml").exists()


def measured(st):
    """The sums of the peaks with a profile in which they don't overlap."""
    shared = powder_sums_of(st)
    shared.profile = Profile(np.diag(1 / shared.esd), shared.fitted / shared.esd, 0.0,
                             len(shared.esd))
    return shared


def search(torsions=((3, 7),)):
    names, X = molecule()
    st = packed(aminobenzyl_alcohol()[0], {}, Cell(*CELL), SuperspaceGroup.from_symbol("P 21 21 21"))
    return st, Search(st, measured(st), [Molecule.make(names, X, torsions),
                                               Molecule.make(["O"], np.zeros((1, 3)))])


def test_the_gradient_is_that_of_chi_squared():
    _, s = search()
    p = s.random(np.random.default_rng(3), 4)
    r, J = s.residual(p, s.all, True, U=True)
    # J is that of the calculated sums, and leaves out what the best scale takes up: J^T r is right
    for k in range(J.shape[2]):
        step = np.zeros((4, J.shape[2]))
        step[:, k] = 1e-5
        up, down = (s.residual(s.moved(p, v), s.all)[0] for v in (step, -step))
        numeric = ((down * down).sum(axis=1) - (up * up).sum(axis=1)) / 4e-5
        analytic = np.einsum("kn,kn->k", J[:, :, k], r)
        assert np.allclose(analytic, numeric, rtol=1e-4, atol=1e-4 * abs(analytic).max())


def test_the_true_place_fits_and_the_intensities_are_the_structures():
    names, X = molecule()
    st, _ = search(())
    true = np.array([a.x for a in st.atoms]) @ st.cell.direct
    centre = true.mean(axis=0)
    U, _, V = np.linalg.svd((true - centre).T @ (X - X.mean(axis=0)))
    if np.linalg.det(U @ V) < 0:                     # the other hand has the same intensities
        true, centre = -true, -centre
        U, _, V = np.linalg.svd((true - centre).T @ (X - X.mean(axis=0)))
    s = Search(st, measured(st), [Molecule.make(names, X)], U=st.atoms[0].U[0])
    p = s.random(np.random.default_rng(0), 1)
    p.centre[0][0], p.turn[0][0] = centre, U @ V
    r, _ = s.residual(p, s.all)
    assert s.misfit((r * r).sum()) < 0.03


def test_the_bonds_that_turn():
    names, X = molecule()
    assert [tuple(sorted(b)) for b in turning(names, X)] == [(3, 7)]
    assert turning(["O"], np.zeros((1, 3))) == []
    heavy, light = aminobenzyl_alcohol()             # hydrogens alone turn nothing
    with_h = names + ["H"] * sum(map(len, light.values()))
    Y = np.array([*X, *[x for some in light.values() for x in some]])
    assert [tuple(sorted(b)) for b in turning(with_h, Y)] == [(3, 7)]


def test_distances_between_molecules():
    cell, group = Cell(10, 10, 10, 90, 90, 90), SuperspaceGroup.from_symbol("P -1")
    X = [np.array([[.1, 0, 0], [.2, 0, 0]]), np.array([[.5, .5, .3]])]
    near = contacts(cell, group, [["C", "N"], ["O"]], X)
    d, a, b = near[0]
    assert (round(d, 6), {a, b}) == (2.0, {(0, 0)})  # C at x and its image at -x
    assert all(x[0] <= y[0] for x, y in zip(near, near[1:]))
