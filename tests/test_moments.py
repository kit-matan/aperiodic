"""Magnetic structures found from data that were calculated here from a known one."""
import itertools
import json

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.moments import domain_laws, largest_moment
from aperiodic.project import PowderProject, Project, dump, relabelled
from aperiodic.symmetry import SuperspaceGroup

ATOMS = [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": .005},
         {"label": "O1", "element": "O", "x": [.1, .25, .45], "U": .008}]


def nuclear(folder, cell, symmetry, H, atoms=ATOMS, name="n"):
    """A project whose data are the nuclear intensities and nothing magnetic."""
    path = folder / f"{name}.yaml"
    np.savetxt(folder / f"{name}.hkl", [[*h, 1, 1] for h in H], fmt="%g")
    dump({"cell": cell, "symmetry": symmetry, "radiation": "neutron", "wavelength": 1.0,
          "atoms": atoms, "data": {"file": f"{name}.hkl", "format": "hkl"},
          "refine": {"fix": ["*.occ"], "scale": 1.0}}, path)
    return path


def measure(model, laws, seed=0):
    """(reflections, intensities, sigmas) of the model with equal amounts of all domains."""
    model.doc["data"]["merge"] = False
    data = model.reflections()[0]
    st = model.structure
    I = model.settings["scale"] ** 2 * np.mean([st.intensity(np.column_stack([data.H[:, :3] @ T, data.H[:, 3:]]))[0]
                 for T in [np.eye(3), *laws]], axis=0)
    rng = np.random.default_rng(seed)
    s = 0.01 * I + 0.002 * I.max()
    return data, I + s * rng.standard_normal(len(I)), s


def spots(n):
    return [h for h in itertools.product(range(-n, n + 1), repeat=3) if any(h)]


def solved(capsys, *args):
    assert main(["magnetic", *map(str, args)]) == 0
    out = capsys.readouterr().out
    return out, [ln.split()[0] for ln in out.split("the best first")[1].splitlines()[1:]
                 if ln.startswith("  ")]


def test_the_group_and_the_moments_of_a_single_crystal(tmp_path, capsys):
    path = nuclear(tmp_path, [5.3, 7.6, 5.1, 90, 90, 90], "P n m a", spots(4))
    ask = [path, "-k", 0, 0, 0, "--atoms", "Fe1=Fe3+"]
    assert main(["magnetic", *map(str, ask), "-o", str(tmp_path / "all")]) == 0
    capsys.readouterr()
    chosen = sorted((tmp_path / "all").iterdir())[2]
    truth = Project.load(chosen)
    for a in truth.structure.atoms:
        if a.magnetic:
            a.moment = a.moment * 3.1 / largest_moment(truth.structure)
    data, I, s = measure(truth, [])
    np.savetxt(tmp_path / "n.hkl", np.column_stack([data.H[:, :3], I, s]), fmt="%.6g")
    out, order = solved(capsys, *ask, "--solve", 4, "-o", tmp_path / "found")
    assert order[0] == chosen.stem.split("_")[1]
    p = Project.load(tmp_path / "found" / chosen.name)
    assert largest_moment(p.structure) == pytest.approx(3.1, abs=0.1)
    res = p.refinement(p.reflections()[0]).refine(cycles=20)
    assert res.wR2 < 0.03


def test_the_domains_that_an_order_forms(tmp_path, capsys):
    """Tetragonal, moments in the plane: two domains, without nuclear reflections, so that the
    scale is that of the project."""
    atoms = [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": .005}]
    H = [(h, k, l + .5) for h, k, l in itertools.product(range(-3, 4), range(-3, 4), range(-4, 4))]
    path = nuclear(tmp_path, [4.1, 4.1, 5.7, 90, 90, 90], "P 4/m m m", H, atoms)
    ask = [path, "-k", 0, 0, "1/2", "--atoms", "Fe1=Fe3+"]
    assert main(["magnetic", *map(str, ask), "-o", str(tmp_path / "all")]) == 0
    capsys.readouterr()
    chosen = next(f for f in sorted((tmp_path / "all").iterdir())
                  if abs(next(a for a in Project.load(f).structure.atoms
                              if a.magnetic).moment[:2]).max() > 0.5)
    truth = Project.load(chosen)
    rotations = [op.R3 for op in SuperspaceGroup.from_symbol("P 4/m m m").operations]
    laws = domain_laws(rotations, truth.structure.group)       # the axes are parallel
    assert len(laws) == 1
    size = largest_moment(truth.structure)
    data, I, s = measure(truth, laws)
    np.savetxt(tmp_path / "n.hkl", np.column_stack(
        [data.H[:, :3] / [1, 1, 2], I, s]), fmt="%.6g")
    out, order = solved(capsys, *ask, "--solve", 4, "-o", tmp_path / "found")
    assert "2 equal domains" in out and "no nuclear reflection" in out
    p = Project.load(tmp_path / "found" / chosen.name)
    assert largest_moment(p.structure) == pytest.approx(size, rel=0.05)
    figures = {ln.split()[0]: float(ln.split()[2]) for ln in out.splitlines() if " wR2 " in ln
               and ln.startswith("  ")}
    assert figures[chosen.stem.split("_")[1]] < 1.03 * min(figures.values())
    assert max(figures.values()) > 3 * min(figures.values())         # moments along c are worse


def test_a_powder_with_nuclear_and_magnetic_peaks(tmp_path, capsys):
    tth = np.arange(8, 100, 0.1)
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, np.full(len(tth), 1e3)]))
    doc = {"phases": [{"name": "a", "cell": [5.3, 7.6, 5.1, 90, 90, 90], "symmetry": "P n m a",
                       "atoms": ATOMS}],
           "patterns": [{"file": "a.xy", "format": "xy", "radiation": "neutron",
                         "wavelength": 1.9, "background": [100.0],
                         "profile": {"U": .1, "V": -.1, "W": .1}}],
           "refine": {"free": [["a:scale", "b*"]]}}
    dump(doc, tmp_path / "a.yaml")
    ask = [tmp_path / "a.yaml", "-k", 0, 0, 0, "--atoms", "Fe1=Fe3+", "--moment", 4]
    assert main(["magnetic", *map(str, ask), "-o", str(tmp_path / "all")]) == 0
    capsys.readouterr()
    chosen = sorted((tmp_path / "all").iterdir())[1]
    truth = PowderProject(Project.load(chosen).doc, chosen.parent)
    size = largest_moment(truth.phases[0].structure)
    y = truth.refinement().calculate()[0]
    y -= y.min()
    y = np.random.default_rng(0).poisson(100 + y * (1e4 / y.max()))
    np.savetxt(tmp_path / "a.xy", np.column_stack([tth, y]))
    out, order = solved(capsys, *ask, "--solve", 3, "-o", tmp_path / "found")
    assert order[0] == chosen.stem.split("_")[1]
    p = Project.load(tmp_path / "found" / chosen.name)
    assert largest_moment(p.phases[0].structure) == pytest.approx(size, rel=0.05)


def test_the_laws_of_the_domains():
    """An orthorhombic order in a cubic crystal has six domains, a monoclinic one in it twelve
    with the inversion not counted, as many as the index of its Laue group."""
    cubic = [op.R3 for op in SuperspaceGroup.from_symbol("P m -3 m").operations]
    for symbol, order in ("P m m m", 8), ("P 1 2/m 1", 4), ("P 4/m m m", 16), ("P 1", 2):
        assert len(domain_laws(cubic, SuperspaceGroup.from_symbol(symbol))) == 48 // order - 1


def test_labels_change_everywhere_but_not_inside_other_words():
    block = {"fix": ["Fe1.x", "Fe10.x", "*.occ"], "links": [{"set": "Fe1.U", "to": "O1.U"}]}
    assert relabelled(block, {"Fe1": "Fe1_1"}) == {
        "fix": ["Fe1_1.x", "Fe10.x", "*.occ"], "links": [{"set": "Fe1_1.U", "to": "O1.U"}]}


def test_what_the_fit_needs_is_said(tmp_path, capsys):
    path = nuclear(tmp_path, [5.3, 7.6, 5.1, 90, 90, 90], "P n m a", spots(1))
    doc = json.loads(json.dumps(Project.load(path).doc))
    del doc["data"]
    dump(doc, tmp_path / "bare.yaml")
    args = ["-k", "0", "0", "0", "--solve", "2", "--atoms"]
    assert main(["magnetic", str(tmp_path / "bare.yaml"), *args, "Fe1=Fe3+"]) == 2
    assert "no data" in capsys.readouterr().err
    assert main(["magnetic", str(path), *args, "Fe1"]) == 2
    assert "ion" in capsys.readouterr().err


def test_the_ranking_names_the_highest_symmetry_that_fits(capsys):
    from types import SimpleNamespace
    from aperiodic.__main__ import _ranking

    def fit(figure, n):
        return SimpleNamespace(figure=figure, n_moments=n, scale_held=False, hits=1, starts=3, off=0.0,
                               settled=True)

    _ranking([(fit(0.0582, 10), "low", 9.0, 1, 0.16, True), (fit(0.0589, 7), "high", 8.3, 1, 0.16, True),
              (fit(0.0670, 6), "other", 5.0, 1, 0.16, True)])
    out = capsys.readouterr().out
    assert "the data hardly tell low, high apart" in out
    assert "of these, high fits with the fewest moment parameters (7)" in out
    _ranking([(fit(0.0582, 7), "a", 9.0, 1, 0.16, True), (fit(0.0589, 7), "b", 8.3, 1, 0.16, True)])
    assert "of these" not in capsys.readouterr().out


def test_a_component_that_acts_only_by_its_square(tmp_path):
    """In Pnma the components of the moment at (0, 0, 0) belong to different reflections, so the
    intensities are sums of their squares, and chi^2 has no slope at a component of zero."""
    symmetry = ["x,y,z,+1", "-x+1/2,-y,z+1/2,+1", "-x,y+1/2,-z,+1", "x+1/2,-y+1/2,-z+1/2,+1"]
    symmetry += [",".join(turned(p) for p in op.split(",")[:3]) + ",+1" for op in symmetry]
    H = [h for h in spots(4) if min(h) >= 0]
    path = nuclear(tmp_path, [5.3, 7.6, 5.1, 90, 90, 90], symmetry, H)

    def model(moment, data=None):
        p = Project.load(path)
        p.doc["atoms"][0].update(moment=moment, ion="Fe3+")
        p.doc["refine"]["fix"] = ["*.occ", "O1.*"]
        if data is not None:
            np.savetxt(tmp_path / "n.hkl", np.column_stack([H, *data]), fmt="%.6g")
        dump(p.doc, tmp_path / "m.yaml")
        p = Project.load(tmp_path / "m.yaml")
        return p.refinement(p.reflections()[0])

    def measured(moment, seed=0):
        I = model(moment).calculate()[0]
        s = 0.01 * I + 0.01 * I.max()
        return I + s * np.random.default_rng(seed).standard_normal(len(I)), s

    zero = 0
    for seed in range(6):                     # the noise adds to the lines of mz, or takes away
        data, found = measured([3.0, 0, 0], seed), []
        for start in (0, 0.02, 0.7):
            res = model([2.5, 0, start], data).refine()
            assert res.converged and not res.singular
            assert res.values["Fe1.mx"] == pytest.approx(3, abs=4 * res.esds["Fe1.mx"])
            assert abs(res.values["Fe1.mz"]) < 0.8
            found.append("Fe1.mz" in res.by_square)
        assert len(set(found)) == 1
        if found[0]:
            zero += 1
            goof, esd = [], res.esds["Fe1.mz"]
            for m in (0, esd):                # held there, with the others following
                r = model([2.5, 0, m], data)
                r.fix = [*r.fix, "Fe1.mz"]
                goof.append(r.refine().goof ** 2)
            worse = (goof[1] / goof[0] - 1) * (len(H) - res.n_parameters)
            assert 0.05 < esd < 1 and worse == pytest.approx(1, abs=0.1)
    assert 0 < zero < 6
    r = model([2.5, 0, 0], measured([3.0, 0, 2.0]))
    res = r.refine()                          # from the top of the hill between both signs
    assert res.converged and abs(res.values["Fe1.mz"]) == pytest.approx(2, abs=0.3)


def turned(term):
    """-x+1/2 for x-1/2 and so on, up to whole numbers: inversion after an operation."""
    sign = "" if term.startswith("-") else "-"
    return sign + term.lstrip("-")
