"""Riding hydrogens against smtbx, sampled derivatives and refinements of made-up crystals."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import Reflections
from aperiodic.geometry import Geometry
from aperiodic.refine import Refinement, null_space
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

CELL = (8.1, 9.2, 10.3, 81, 97, 104)
Z = np.array([0, 0, 1.0])
CENTRE = np.array([.21, .26, .31])


def ray(degrees, length=1.5):
    a = np.radians(degrees)
    return length * np.array([np.cos(a), np.sin(a), 0])


CH2 = [ray(235, .5) + .8 * Z, ray(235, .5) - .8 * Z]
CH3 = [ray(121, .9), -.3 * ray(10) + .7 * Z + ray(-80, .4), -.3 * ray(10) - .7 * Z + ray(-80, .4)]
NH2 = [ray(140, .9) + .1 * Z, ray(260, .9) - .1 * Z]
SKEW = [ray(0) + .5 * Z, ray(112) + .4 * Z, ray(235) + .6 * Z]
GROUPS = {                         # neighbours, rough hydrogens, our words, smtbx's
    "CH2": ([ray(0), ray(110, 1.45)], CH2, {"angle": "shelx"}, ("secondary_xh2_sites", {})),
    "CH2 107": ([ray(0), ray(110)], CH2, {"angle": 107},
                ("secondary_xh2_sites", {"angle": np.radians(107)})),
    "CH": (SKEW, [-.9 * Z], {}, ("tertiary_xh_site", {})),
    "aromatic": ([ray(0), ray(122, 1.35)], [ray(240, .9)], {"shape": "planar"},
                 ("secondary_planar_xh_site", {})),
    "methyl": ([ray(10)], CH3, {}, ("terminal_tetrahedral_xh3_sites", {})),
    "hydroxyl": ([ray(10)], CH3[1:2], {}, ("terminal_tetrahedral_xh_site", {})),
    "acetylene": ([ray(10, 1.2)], [ray(188, .9)], {"shape": "apical"},
                  ("terminal_linear_ch_site", {})),
    "CH2 exact": ([ray(0), ray(110)], CH2, {}, None),
    "BH": ([*SKEW, ray(60)], [-.9 * Z], {"shape": "apical"}, None),
    "NH2": ([ray(20, 1.35)], NH2, {"shape": "planar"}, None),
    "free methyl": ([ray(10)], CH3, {"torsion": "free"}, None),
    "free length": (SKEW, [-.97 * Z], {"length": "free"}, None),
    "free torsion and length": ([ray(10)], CH3, {"torsion": "free", "length": "free"}, None),
    "two methyls": ([ray(10)], CH3 + [-v + .7 * ray(190) for v in CH3], {"torsion": "free"}, None),
    "given": ([], [[.3, .5, .7]], {"shape": "given", "length": "free"}, None),
    "given, turning": ([ray(10)], [[.3, .5, .7]], {"shape": "given", "torsion": "free"}, None),
}


def molecule(neighbours, hydrogens, spec, group=("x,y,z",), distance=.97):
    cell = Cell(*CELL)
    place = [("C0", np.zeros(3)), *((f"N{i}", v) for i, v in enumerate(neighbours)),
             *((f"H{i}", v) for i, v in enumerate(hydrogens))]
    atoms = [Atom(n, n[0], CENTRE + v @ np.linalg.inv(cell.direct),
                  [.03, .04, .05, .01, .005, .002] if n == "C0" else .03) for n, v in place]
    return Structure(cell, SuperspaceGroup(list(group)), atoms, "xray", .71, riding=[{
        "atoms": [f"H{i}" for i in range(len(hydrogens))], "on": "C0", "distance": distance,
        "neighbours": [f"N{i}" for i in range(len(neighbours))], **spec}])


@pytest.mark.parametrize("name", [n for n, g in GROUPS.items() if g[3]])
def test_positions_are_those_of_smtbx(name):
    pytest.importorskip("smtbx")
    import smtbx.refinement.constraints as core
    import smtbx.refinement.constraints.all as shapes
    import smtbx.utils
    from cctbx import crystal, xray
    neighbours, hydrogens, spec, (cls, kw) = GROUPS[name]
    st = molecule(neighbours, hydrogens, spec)
    theirs = xray.structure(crystal_symmetry=crystal.symmetry(CELL, "P1"))
    direct = np.linalg.inv(st.cell.direct)
    n = len(neighbours)
    for k, v in enumerate([np.zeros(3), *neighbours, *hydrogens]):
        s = xray.scatterer(f"X{k}", tuple(CENTRE + v @ direct), u=.03,
                           scattering_type="C" if k == 0 else "N" if k <= n else "H")
        s.flags.set_grad_site(True)
        theirs.add_scatterer(s)
    if name == "hydroxyl":
        theirs.scatterers()[0].scattering_type = "O"
    built = core.reparametrisation(theirs, [getattr(shapes, cls)(
        pivot=0, constrained_site_indices=tuple(range(n + 1, n + 1 + len(hydrogens))),
        bond_length=.97, **kw)], smtbx.utils.connectivity_table(theirs), temperature=20)
    built.linearise()
    built.store()
    sites = np.array([s.site for s in theirs.scatterers()])
    away = np.linalg.norm((np.array([a.x for a in st.atoms])[:, None] - sites)
                          @ st.cell.direct, axis=2)
    assert away.min(0).max() < 1e-12 and away.min(1).max() < 1e-12      # in whatever order


@pytest.mark.parametrize("name", GROUPS)
def test_derivatives_follow_the_construction(name):
    st = molecule(*GROUPS[name][:3])
    if name != "BH":
        st = molecule(*GROUPS[name][:2], {**GROUPS[name][2], "U": 1.2})
    rows, dependent, turning = st.relations()
    C, free = null_space(rows, 9 + len(st.names), dependent=[9 + k for k in dependent])
    ridden = {k for k, n in enumerate(st.names) if n in st.ridden}
    assert {f - 9 for f in free} & ridden == set(turning) and len(turning) \
        == sum(v == "free" for v in GROUPS[name][2].values())
    rng = np.random.default_rng(1)
    shift = rng.normal(0, 1, len(free))
    shift[[k for k, f in enumerate(free) if f < 9]] = 0             # the cell apart, below
    start, h = st.get(), 1e-5
    moved = []
    for sign in (1, -1):
        st.set(start + sign * h * (C @ shift)[9:])
        moved.append(st.get())
    assert np.allclose((moved[0] - moved[1]) / 2 / h, (C @ shift)[9:], atol=1e-5)
    st.set(start)
    for k in range(6):                                              # the cell
        moved = []
        for sign in (1, -1):
            p = np.array(CELL, float)
            p[k] += sign * 1e-4
            st.cell = Cell(*p)
            st.set(start)
            moved.append(st.get())
        d = (moved[0] - moved[1]) / 2e-4
        column = C[9:, free.index(k)]
        if turning:                                     # but for some turn or change of length
            turn = C[9:, [free.index(9 + k) for k in turning]]
            column = column + turn @ (d - column)[turning]
        assert np.allclose(d, column, atol=1e-6)
        st.cell = Cell(*CELL)
        st.set(start)


def test_two_methyls_are_sixty_degrees_apart():
    st = molecule(*GROUPS["two methyls"][:3])
    x = np.array([a.x for a in st.atoms]) @ st.cell.direct
    axis = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0])
    v = [_ - _ @ axis * axis for _ in x[2:] - x[0]]
    turns = np.sort([np.degrees(np.arctan2(np.cross(v[0], w) @ axis, v[0] @ w)) % 360 for w in v])
    np.testing.assert_allclose(np.diff(np.unwrap(np.radians(turns))), np.pi / 3, atol=1e-6)


def test_equal_angles_and_idempotence():
    for name, (neighbours, hydrogens, spec, _) in GROUPS.items():
        st = molecule(neighbours, hydrogens, spec)
        x = np.array([a.x for a in st.atoms]) @ st.cell.direct
        n = len(neighbours) + 1
        u, v = x[1:n] - x[0], x[n:] - x[0]
        assert np.allclose(np.linalg.norm(v, axis=1), st.riders[0].distance)
        angles = np.degrees(np.arccos(np.clip(
            v @ u.T / .97 / np.linalg.norm(u, axis=1), -1, 1)))
        if name in ("CH2 exact", "free methyl", "methyl", "CH2", "CH2 107", "hydroxyl", "NH2"):
            assert np.ptp(angles) < 1e-6
        p = st.get()
        st.set(p)
        assert np.allclose(st.get(), p, atol=1e-12)


@pytest.mark.parametrize("bad, message", [
    ({"on": "C9"}, "no atom"), ({"shape": "square"}, "shape"), ({"torsion": "free"}, "torsion"),
    ({"neighbours": ["N0", "N1 9_555"]}, "symmetry code"), ({"angle": "wide"}, "angle"),
    ({"neighbours": ["N0", "H1"]}, "twice"), ({"neighbours": ["N0"], "shape": "apical"}, "possible"),
])
def test_what_makes_no_sense_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        molecule(*GROUPS["CH2"][:2], bad)


def crystal_data(st, dmin=.8, noise=0.0, seed=0):
    r = np.arange(-14, 15)
    h = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T
    h = h[(st.cell.stol(h) < .5 / dmin) & (st.cell.stol(h) > 0)]
    h = h[(h[:, 0] > 0) | (h[:, 0] == 0) & ((h[:, 1] > 0) | (h[:, 1] == 0) & (h[:, 2] > 0))]
    hklm = np.hstack([h, np.zeros((len(h), 1), int)])
    F2 = st.intensity(hklm)[0]
    sigma = .02 * F2 + .02 * F2.mean()
    y = F2 + noise * sigma * np.random.default_rng(seed).normal(size=len(F2))
    return Reflections(hklm, y, sigma, np.zeros(len(y), int))


def test_refinement_recovers_the_parents_and_the_turn():
    neighbours, hydrogens, spec, _ = GROUPS["free methyl"]
    truth = molecule(neighbours, hydrogens, {**spec, "U": 1.5}, ("x,y,z", "-x,-y,-z"))
    data = crystal_data(truth, noise=1e-3)
    st = molecule(neighbours, hydrogens, {**spec, "U": 1.5}, ("x,y,z", "-x,-y,-z"))
    axis = ray(10, 1)
    p = truth.get()
    for i in (2, 3, 4):                                     # turned by 15 degrees
        v = (st.atoms[i].x - st.atoms[0].x) @ st.cell.direct
        a, along = np.radians(15), (v @ axis) * axis
        v = along + np.cos(a) * (v - along) + np.sin(a) * np.cross(axis, v)
        st.atoms[i].x = st.atoms[0].x + v @ np.linalg.inv(st.cell.direct)
    st.set(st.get())
    st.atoms[1].x = st.atoms[1].x + .003
    r = Refinement(st, data, scale=1.0, fix=["*.occ"])
    result = r.refine()
    # scale; C0 with 3 + 6; N0 with 3 + 1; the turn
    assert result.converged and result.n_parameters == 1 + 9 + 4 + 1
    assert result.R1 < 1e-4 and np.allclose(st.get(), p, atol=2e-5)
    assert result.esds["H0.Uiso"] > 0
    g = Geometry.of(r)
    bonds = {b.image.atom: b for b in g.neighbours(0, 1.7)}
    assert bonds[1].distance[1][1] > 0
    for i in (2, 3, 4):
        assert bonds[i].distance[1] == (pytest.approx(.97), 0)      # by construction


def test_covariance_goes_through_the_construction():
    """The esd of a ridden coordinate, against shifts drawn from the covariance matrix."""
    neighbours, hydrogens, spec, _ = GROUPS["CH2"]
    st = molecule(neighbours, hydrogens, spec, ("x,y,z", "-x,-y,-z"))
    r = Refinement(st, crystal_data(st, noise=1.0), scale=1.0, fix=["*.occ"])
    r.refine()
    V, start = r.covariance[:len(st.names), :len(st.names)], st.get()
    parents = [k for k, n in enumerate(st.names) if n not in st.ridden]
    rng = np.random.default_rng(3)
    draws = rng.multivariate_normal(np.zeros(len(parents)), V[np.ix_(parents, parents)], 3000,
                                    method="svd")
    seen = []
    for d in draws:
        p = start.copy()
        p[parents] += d
        st.set(p)
        seen.append(st.get())
    ridden = [st.names.index(f"H{i}.{c}") for i in (0, 1) for c in "xyz"]
    assert np.allclose(np.std(seen, axis=0)[ridden], np.sqrt(np.diag(V))[ridden], rtol=.06)


def wavy(crenel=None, legendre=False, spec=()):
    """A CH2 and a methyl whose heavy atoms move with t."""
    group = SuperspaceGroup(["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"], q=[.31, .12, .43])
    inv = np.linalg.inv(Cell(*CELL).direct)
    rng = np.random.default_rng(5)

    def atom(label, v, waves):
        return Atom(label, label[0], CENTRE + v @ inv, .03, crenel=crenel,
                    legendre=legendre, disp=.008 * rng.normal(size=(waves, 2, 3)))
    atoms = [atom("C0", 0 * Z, 1), atom("N0", ray(0), 1), atom("N1", ray(110), 1)]
    atoms += [Atom(f"H{i}", "H", CENTRE + v @ inv, .04, disp=np.zeros((3, 2, 3)))
              for i, v in enumerate(CH2)]
    return Structure(Cell(*CELL), group, atoms, "xray", .71, riding=[{
        "atoms": ["H0", "H1"], "on": "C0", "neighbours": ["N0", "N1"], "distance": .97, "U": 1.2,
        **dict(spec)}])


@pytest.mark.parametrize("crenel, legendre", [(None, False), ((.2, .55), False), ((.2, .55), True)])
def test_the_geometry_holds_along_t(crenel, legendre):
    st = wavy(crenel, legendre)
    g = Geometry(st)
    for b in g.neighbours(0, 1.2):
        (low, _), (mean, _), (high, _) = b.distance
        assert low > .965 and high < .975 and mean == pytest.approx(.97, abs=5e-4)
    if crenel:
        h, c = st.atoms[3], st.atoms[0]
        assert h.crenel[1] == c.crenel[1]
        assert h.crenel[0] - st.q @ h.x == pytest.approx(c.crenel[0] - st.q @ c.x)
    before = st.get()
    st.set(before)
    assert np.allclose(st.get(), before, atol=1e-7)
    # derivatives by the waves of the parents
    rows, dependent, _ = st.relations()
    C, free = null_space(rows, 9 + len(st.names), dependent=[9 + k for k in dependent])
    rng = np.random.default_rng(1)
    shift = np.array([rng.normal() if f >= 9 else 0 for f in free])
    moved = []
    for sign in (1, -1):
        st.set(before + sign * 1e-5 * (C @ shift)[9:])
        moved.append(st.get())
    assert np.allclose((moved[0] - moved[1]) / 2e-5, (C @ shift)[9:], atol=1e-4)


def powder(st, x, y, sigma, stages):
    from aperiodic.pattern import InPattern, Pattern
    from aperiodic.powder import Phase, PowderRefinement
    return PowderRefinement([Phase("m", st)], [Pattern(
        x, y, sigma, 1.54, background=[5.0], profile=dict(W=.01, X=.05),
        phases={"m": InPattern(1.0)})], stages)


def small(turn=0.0):
    """A methyl and a CH2 in a small cell."""
    cell = Cell(5.1, 6.2, 4.4, 90, 104, 90)
    inv, axis = np.linalg.inv(cell.direct), ray(10, 1)
    rough = [.6 * v for v in CH3]
    away = [v - (v @ axis) * axis for v in rough]
    rough = [v - w + np.cos(turn) * w + np.sin(turn) * np.cross(axis, w)
             for v, w in zip(rough, away)]
    place = {"C1": 0 * Z, "O1": ray(10, 1.42), "C2": ray(10, 1.42) + ray(75, 1.42),
             "N1": ray(10, 1.42) + ray(75, 1.42) + ray(-30, 1.45)}
    atoms = [Atom(n, n[0], np.array([.2, .15, .3]) + v @ inv, .03) for n, v in place.items()]
    atoms += [Atom(f"H{k}", "H", atoms[0].x + v @ inv, .04) for k, v in enumerate(rough)]
    out = [place["C2"] + .5 * ray(200, 1) + s * .8 * Z for s in (1, -1)]
    atoms += [Atom(f"H{k + 3}", "H", np.array([.2, .15, .3]) + v @ inv, .04)
              for k, v in enumerate(out)]
    return Structure(cell, SuperspaceGroup.from_symbol("P 1 21 1"), atoms, "xray", 1.54, riding=[
        {"atoms": ["H0", "H1", "H2"], "on": "C1", "neighbours": "O1", "distance": .96, "U": 1.5,
         "torsion": "free"},
        {"atoms": ["H3", "H4"], "on": "C2", "neighbours": ["O1", "N1"], "distance": .97, "U": 1.2}],
        restraints=[{"distance": "equal", "atoms": [["C1", "O1"], ["O1", "C2"]], "esd": .01}])


def test_powder():
    x = np.arange(8, 110, .03)
    truth = small()
    y = 400 * powder(truth, x, 0 * x + 1, 0 * x + 1, ["zero"]).calculate()[0]
    rng = np.random.default_rng(0)
    y, sigma = rng.normal(y, .3 * np.sqrt(y)), .3 * np.sqrt(y)
    st = small(turn=.2)
    # nothing about the hydrogens is released but the scale and the cell: the turn stays
    r = powder(st, x, y, sigma, [["b*", "*:scale", "m:a"]])
    _, free = r.constraints()
    assert not any(".H" in n or ":H" in n for n in free)
    r = powder(st, x, y, sigma, [["b*", "*:scale", "m:[abc]", "m:beta"],
                                 ["W", "X", "m:[CNO]*.[xz]", "m:[CNO]?.Uiso", "m:[NO]*.y",
                                  "m:C2.y", "m:H0.x"]])
    _, free = r.constraints()
    assert sum(":H" in n for n in free) == 1                 # the turn
    res = r.refine()
    assert res.converged and .9 < res.goof < 1.1 and len(res.restraints) == 2
    assert res.n_restraints == 2
    t = small().get()
    names = [f"m:{n}" for n in st.names]
    pull = [(res.values[n] - v) / res.esds[n] for n, v in zip(names, t)
            if res.esds[n] > 0 and not n.startswith("m:O1.occ")]
    assert len(pull) > 25 and .5 < np.sqrt(np.mean(np.square(pull))) < 1.6
    assert res.esds["m:H0.y"] > 0


def job(tmp_path):
    from aperiodic.data import write_free
    from aperiodic.project import dump
    neighbours, hydrogens, spec, _ = GROUPS["free methyl"]
    st = molecule(neighbours, hydrogens, {**spec, "U": 1.5}, ("x,y,z", "-x,-y,-z"))
    data = crystal_data(st, dmin=1.0, noise=1.0)
    write_free(tmp_path / "data.hkl", data)
    dump({"title": "methyl", "cell": list(CELL), "symmetry": ["x,y,z", "-x,-y,-z"],
          "radiation": "xray", "wavelength": .71,
          "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                     "U": float(a.U[0]) if a.isotropic else a.U.tolist()} for a in st.atoms],
          "riding": st.riding,
          "restraints": [{"distance": 1.5, "atoms": [["C0", "N0"]]},
                         {"isotropic_U": ["C0"], "esd": .1}],
          "data": {"file": "data.hkl", "format": "hklm"}, "refine": {"fix": ["*.occ"]}},
         tmp_path / "job.yaml")
    return tmp_path / "job.yaml"


def test_from_project_to_cif(tmp_path, capsys):
    import gemmi

    from aperiodic.__main__ import main
    path = job(tmp_path)
    assert main(["check", str(path)]) == 0
    assert "H0, H1, H2 ride on C0: tetrahedral, 0.97 A, free torsion" in capsys.readouterr().out
    assert main(["refine", str(path)]) == 0
    text = capsys.readouterr().out
    assert "distance C0-N0" in text and "12 parameters that ride" in text and "H1.x " not in text
    block = gemmi.cif.read(str(tmp_path / "job_refined.cif")).sole_block()
    table = block.find("_atom_site_", ["label", "fract_x", "calc_flag", "refinement_flags_posn"])
    rows = {r[0]: list(r)[1:] for r in table}
    assert "(" in rows["C0"][0] and rows["C0"][1:] == ["d", "."]
    assert "(" not in rows["H1"][0] and rows["H1"][1:] == ["calc", "R"]
    assert block.find_value("_refine_ls_number_restraints") == "7"
    bonds = block.find("_geom_bond_", ["atom_site_label_1", "atom_site_label_2", "distance"])
    lengths = {tuple(r)[:2]: r[2] for r in bonds}
    assert float(lengths["C0", "H0"]) == pytest.approx(.97) and "(" in lengths["C0", "N0"]
    # what was written is a project of the same minimum
    assert main(["refine", str(tmp_path / "job_refined.yaml"), "--cycles", "3"]) == 0
