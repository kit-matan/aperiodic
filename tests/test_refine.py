"""Constraints and least squares: against cctbx, and by recovering a known answer."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import (Reflections, absent_in_twin, generate, merge, on_lattice, read_shelx,
                            transform)
from aperiodic.refine import EXTINCTION, PATH, Extracted, Link, Refinement, Twin
from aperiodic.shelx import read_ins
from aperiodic.structure import U_NAMES, Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

CASES = [("P m -3 m", Cell(4, 4, 4)), ("F d -3 m:2", Cell(8, 8, 8)),
         ("P 63/m m c", Cell(5, 5, 8, 90, 90, 120)), ("R -3 m:H", Cell(5, 5, 14, 90, 90, 120)),
         ("I 41/a:2", Cell(6, 6, 9)), ("C 1 2/c 1", Cell(7, 8, 9, 90, 105, 90)),
         ("P 3 2 1", Cell(5, 5, 7, 90, 90, 120))]
SITES = [(0, 0, 0), (0.25, 0.25, 0.25), (0.5, 0, 0), (1 / 3, 2 / 3, 0.25), (0.21, 0.21, 0.21),
         (0, 0, 0.17), (0.17, 0.34, 0.25), (0, 0.23, 0.25), (0.11, 0.22, 0.31), (0.3, 0, 0)]


@pytest.mark.parametrize("symbol,cell", CASES)
def test_site_constraints_match_cctbx(symbol, cell):
    sgtbx = pytest.importorskip("cctbx.sgtbx")
    from cctbx import crystal
    group = SuperspaceGroup.from_symbol(symbol)
    cs = crystal.symmetry(cell.parameters, symbol)
    assert len(group) == cs.space_group().order_z()
    for x in SITES:
        site = cs.special_position_settings(min_distance_sym_equiv=0.02).site_symmetry(x)
        st = Structure(cell, group, [Atom("A", "Fe", x, [.01, .01, .01, 0, 0, 0])])
        assert st.multiplicity(0) == site.multiplicity()
        P = st.site_projector(0)
        assert np.linalg.matrix_rank(P[1:4, 1:4], tol=1e-6) == \
            site.site_constraints().n_independent_params()
        assert np.linalg.matrix_rank(P[4:, 4:], tol=1e-6) == \
            site.adp_constraints().n_independent_params()


def fixed_occupancy_thpp(folder, tmp_path):
    """The THPP example with its disorder occupancies frozen, so both programs refine the
    same parameters."""
    text = (folder / "thpp.ins").read_text().replace("EXYZ N3 C3\n", "")
    text = text.replace(" 31.00000  0.02131", " 11.00000  0.02131")
    text = text.replace("-21.00000", "10.12000").replace("21.00000", "10.88000")
    text = "\n".join(s for s in text.split("\n") if not s.startswith("C3 "))
    path = tmp_path / "fixed.ins"
    path.write_text(text)
    return path


def test_real_data_against_cctbx(tmp_path):
    """2975 measured intensities of a real crystal: same minimum, same standard errors.

    cctbx is a separate C++ implementation; the data ship with it.
    """
    smtbx = pytest.importorskip("smtbx.refinement")
    import cctbx.adptbx
    import gemmi
    from cctbx import miller
    from cctbx.array_family import flex
    from scitbx.lstbx import normal_eqns_solving
    from smtbx.refinement import least_squares
    folder = Path(smtbx.__file__).parents[1] / "regression" / "test_data"
    if not (folder / "thpp.hkl").exists():
        pytest.skip("this cctbx build has no regression data")
    ins = fixed_occupancy_thpp(folder, tmp_path)
    st, options = read_ins(ins)
    assert options.pop("skipped") == []
    assert len(options.pop("cell_esd")) == 6
    assert (options.pop("fractions"), options.pop("hklf")) == ([], 4)
    assert options.pop("merge") and options.pop("friedel")
    assert options.pop("transform") == np.eye(3).tolist()
    assert options.pop("notes") == [] and options.pop("data")
    assert options.pop("solvent") is None
    data, stats = merge(read_shelx(folder / "thpp.hkl"), st.group)
    assert stats["measured"] == 14205 and len(data) == 2975

    model = smtbx.model.from_shelx(ins_or_res=str(ins), hkl=str(folder / "thpp.hkl"),
                                   strictly_shelxl=False)
    xs = model.xray_structure
    xs.scattering_type_registry(table="it1992")
    for sc in xs.scatterers():
        z = gemmi.Element(sc.element_symbol()).atomic_number
        sc.fp, sc.fdp = gemmi.cromer_liberman(z=z, energy=gemmi.hc / st.wavelength)
        sc.flags.set_use_fp_fdp(True)
    ms = miller.set(xs.crystal_symmetry(), flex.miller_index(
        [tuple(int(v) for v in h[:3]) for h in data.H]), anomalous_flag=False)
    f = ms.structure_factors_from_scatterers(xs, algorithm="direct", cos_sin_table=False).f_calc()
    ours = st.structure_factors(data.H)[0]
    assert abs(ours - np.array(list(f.data()))).max() < 1e-7 * abs(ours).max()

    model.fo_sq = miller.array(ms, data=flex.double(data.I.tolist()),
                               sigmas=flex.double(data.sigma.tolist())
                               ).set_observation_type_xray_intensity().as_xray_observations()
    model.weighting_scheme = least_squares.mainstream_shelx_weighting(a=0.1, b=0)
    ls = model.least_squares()
    normal_eqns_solving.naive_iterations(ls, n_max_iterations=60, gradient_threshold=1e-9,
                                         step_threshold=1e-9)
    res = Refinement(st, data, **options).refine(tolerance=1e-4)
    assert res.converged and res.n_parameters == ls.n_parameters + 1     # they omit the scale
    # cctbx re-optimises its scale in between, hence 1e-6 and not rounding error
    assert res.wR2 == pytest.approx(ls.wR2(), abs=1e-6)
    labels = {a.label.upper(): a.label for a in st.atoms}
    for sc in xs.scatterers():
        name = labels[sc.label.upper()]
        theirs = dict(zip("xyz", sc.site))
        if sc.flags.use_u_aniso():
            u = cctbx.adptbx.u_star_as_u_cif(xs.unit_cell(), sc.u_star)
            theirs.update(zip(U_NAMES, u))
        else:
            theirs["Uiso"] = sc.u_iso
        for par, value in theirs.items():
            key = f"{name}.{par}"
            assert abs(value - res.values[key]) < 1e-3 * res.esds[key], key
    cov = ls.covariance_matrix_and_annotations()
    ann, packed = list(cov.annotations), np.array(list(cov.matrix))
    n, k = len(ann), 0
    rec = st.cell.reciprocal_lengths
    for i, text in enumerate(ann):                      # packed upper triangle by rows
        label, par = text.split(".")
        par = {"uiso": "Uiso"}.get(par, par.replace("u", "U"))
        # they keep U* = a*_i a*_j U_ij
        unit = rec[int(par[1]) - 1] * rec[int(par[2]) - 1] if par in U_NAMES else 1.0
        expected = res.esds[f"{labels[label.upper()]}.{par}"] * unit
        assert np.sqrt(packed[k]) == pytest.approx(expected, rel=1e-3), text
        k += n - i


def noisy(st, scale, seed, smax=0.5, mmax=0, extinction=None, twin=None):
    H = generate(st, smax, mmax)
    data = Reflections.make(H, np.zeros(len(H)), np.ones(len(H)))
    truth = Refinement(st, data, scale=scale, extinction=extinction, twin=twin)
    I = truth.calculate()[0]
    sigma = np.sqrt(0.01 * I + (0.002 * I.mean()) ** 2 + (0.01 * I) ** 2)
    return Reflections.make(H, np.random.default_rng(seed).normal(I, sigma), sigma), truth.get()


def pulls(res, names, truth):
    return np.array([(res.values[n] - t) / res.esds[n]
                     for n, t in zip(names, truth) if res.esds[n] > 0])


def magnetic_modulated(perturb=0.0):
    rng = np.random.default_rng(12)

    def j(v, s=1.0):
        v = np.asarray(v, float)
        return v + perturb * s * rng.normal(size=v.shape)
    group = SuperspaceGroup(["-x1,x2,-x3+1/2,x4+1/2,+1", "-x1,-x2,-x3,-x4,+1"], (0, 0.2871, 0))
    return Structure(Cell(5.1, 6.3, 7.7, 90, 103, 90), group, [
        Atom("Fe1", "Fe", j([0.12, 0.23, 0.37], .002), j([.012, .015, .011, .002, -.001, .003], .001),
             ion="Fe3+", moment=j([1.0, 2.0, -0.5], .1),
             moment_mod=j([[[1.5, 0.4, 2.0], [-0.7, 1.1, 0.3]]], .1),
             disp=j([[[.012, -.02, .006], [.004, .009, -.011]]], .001)),
        Atom("O1", "O", j([0.41, 0.62, 0.14], .002), 0.012,
             disp=j([[[.02, .01, -.015], [-.008, .014, .01]]], .001))], "neutron", 1.5)


def test_recovers_a_modulated_magnetic_structure():
    """Pooled over noise draws: the parameters of one draw are correlated, so the rms pull of a
    single one scatters widely (0.7 to 1.44 over 80 draws, whose pooled value is 0.999)."""
    pooled = []
    for seed in range(1, 13):
        data, truth = noisy(magnetic_modulated(), 0.5, seed, smax=0.45, mmax=2)
        r = Refinement(magnetic_modulated(1.0), data, fix=["*.occ"])
        res = r.refine()
        assert res.converged and not res.singular
        assert 0.9 < res.goof < 1.1
        pooled.append(pulls(res, r.names, truth))
        assert len(pooled[-1]) == 35 and abs(pooled[-1]).max() < 5
    assert 0.85 < np.sqrt((np.array(pooled) ** 2).mean()) < 1.15
    assert set(res.by_order) == {0, 1, 2}


def test_derivatives_calculated_ahead_change_nothing(monkeypatch):
    """A step from far away, some of them refused, takes the same way with and without."""
    data, done = noisy(magnetic_modulated(), 0.5, 3, smax=0.45, mmax=2)[0], []
    for ahead in (True, False):
        monkeypatch.setattr(Refinement, "ahead", ahead)
        done.append(Refinement(magnetic_modulated(3.0), data, fix=["*.occ"]).refine())
    assert done[0].history == done[1].history and done[0].values == done[1].values


def test_recovers_a_crenel():
    def make(c, d, x):
        return Structure(Cell(5.1, 6.3, 7.7), SuperspaceGroup([], (0, 0.2871, 0)), [
            Atom("Cu1", "Cu", [x, .2, .3], 0.01, crenel=(c, d)),
            # a second modulation, or the origin along x4 would be free
            Atom("O1", "O", [0, 0, 0], 0.01, disp=[[[.02, 0, .03], [0, 0, 0]]])], "xray", 0.71)
    data, truth = noisy(make(0.31, 0.43, 0.1), 1.0, 5, smax=0.4, mmax=3)
    r = Refinement(make(0.33, 0.40, 0.103), data, fix=["*.occ", "O1.[xyz]", "O1.[xyz]s1"])
    res = r.refine()
    assert res.converged and abs(pulls(res, r.names, truth)).max() < 4
    assert res.values["Cu1.delta"] == pytest.approx(0.43, abs=0.01)


def test_recovers_extinction_and_twin_fraction():
    def make(d=0.0):
        return Structure(Cell(5, 5, 9), SuperspaceGroup.from_symbol("P 4/m"), [
            Atom("Fe1", "Fe", [.13 + d, .29 - d, 0], [.01, .012, .015, .001, 0, 0]),
            Atom("O1", "O", [0, 0, .2 + d], .012)], "xray", 1.2)
    law = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    data, truth = noisy(make(), 1.3, 7, extinction=0.4, twin=Twin([law], [0.3]))
    r = Refinement(make(.004), data, extinction=0.1, twin=Twin([law], [0.4]), fix=["*.occ"])
    res = r.refine()
    assert res.converged and abs(pulls(res, r.names, truth)).max() < 4
    assert res.values["twin2"] == pytest.approx(0.3, abs=0.02)


def test_derivatives_with_extinction_and_twin():
    st = Structure(Cell(5, 5, 9), SuperspaceGroup.from_symbol("P 4"), [
        Atom("Fe1", "Fe", [.13, .29, .1], .01)], "xray", 1.2)
    data, _ = noisy(st, 1.3, 7, smax=0.3)
    r = Refinement(st, data, scale=1.3, extinction=0.4,
                   twin=Twin([[[0, 1, 0], [1, 0, 0], [0, 0, -1]]], [0.3]))
    _, J = r.calculate(True)
    p = r.get()
    for k, name in enumerate(r.names):
        h, out = 1e-6, []
        for s in (h, -h):
            t = p.copy()
            t[k] += s
            r.set(t)
            out.append(r.calculate()[0])
        assert np.allclose((out[0] - out[1]) / (2 * h), J[:, k], rtol=1e-4,
                           atol=1e-6 * abs(J).max()), name


def test_what_the_data_cannot_determine_is_reported_not_hidden():
    st = Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,y,-z"]), [
        Atom("Fe1", "Fe", [.13, .29, .1], .01), Atom("O1", "O", [.4, .1, .7], .01)], "neutron")
    data, _ = noisy(st, 1.0, 1)
    res = Refinement(st, data).refine()                 # the scale and every occupancy
    assert not res.converged
    assert any({"scale", "Fe1.occ", "O1.occ"} <= set(g) for g in res.singular)


def test_when_a_refinement_may_stop():
    """`tolerance` is the largest shift in esds at which it stops: with a loose one it ends sooner,
    and as near to the full answer as it says."""
    st = Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,y,-z"]), [
        Atom("Fe1", "Fe", [.13, .29, .1], .01), Atom("O1", "O", [.4, .1, .7], .01)], "neutron")
    data, _ = noisy(st, 1.0, 1)
    ends = []
    for tolerance in (.3, 1e-4):
        r = Refinement(deepcopy(st), data, fix=["*.occ"])
        r.set(r.get() * 1.03)
        r.tolerance = tolerance
        ends.append(r.refine())
    loose, strict = ends
    assert loose.converged and strict.converged and loose.cycles < strict.cycles
    assert max(abs(loose.values[n] - strict.values[n]) / strict.esds[n]
               for n in strict.esds if strict.esds[n]) < .3
    # one that is asked for more than rounding allows has still arrived
    for settled, right in ((.1, True), (0, False)):
        r = Refinement(deepcopy(st), data, fix=["*.occ"])
        r.tolerance, r.settled = 1e-15, settled
        assert r.refine().converged is right


def test_links_and_contradictions():
    def st():
        return Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,-y,-z"]), [
            Atom("A", "Fe", [.13, .29, .1], .01, occ=0.6),
            Atom("B", "Mn", [.13, .29, .1], .01, occ=0.4), Atom("C", "O", [0, 0, 0], .01)])
    data, _ = noisy(st(), 1.0, 1)
    r = Refinement(st(), data, links=[Link("B.occ", "A.occ", -1, 1), Link("B.x", "A.x")],
                   fix=["C.occ"])
    _, free = r.constraints()
    assert "A.occ" in free and "B.occ" not in free and "B.x" not in free and "C.x" not in free
    with pytest.raises(ValueError, match="matches no parameter"):
        Refinement(st(), data, fix=["Z.*"]).constraints()
    with pytest.raises(ValueError, match="contradict the site symmetry"):
        Refinement(st(), data, links=[Link("C.x", "A.x")])


def test_twin_spots_are_merged_by_what_all_domains_share():
    """Three domains 120 degrees apart, indexed on the lattice they have in common."""
    a = 5.0
    st = Structure(Cell(a, a * np.sqrt(3), 8), SuperspaceGroup.from_symbol("P m c n"), [
        Atom("Cs1", "Cs", [.25, .28, .01], .02), Atom("S1", "S", [.75, .42, .29], .02)],
        "xray", 0.71)
    turn = np.array([[-.5, .5, 0], [-1.5, -.5, 0], [0, 0, 1]])
    laws, fractions = [turn, turn @ turn], [.2, .3]
    common = np.array([[.5, .5, 0], [0, 1, 0], [0, 0, 1]])
    n = np.arange(-4, 5)
    H = np.stack([g.ravel() for g in np.meshgrid(n, n, n)], axis=1)
    H = H[abs(H).any(axis=1)]
    raw = transform(Reflections.make(H, np.ones(len(H)), np.ones(len(H))), common)
    exact = Refinement(st, raw, scale=1.0, twin=Twin(laws, fractions)).calculate()[0]
    raw = Reflections(raw.H, exact, raw.sigma, raw.batch)

    gone = absent_in_twin(raw.H, laws, st.absent, st.group)
    assert np.all(exact[gone] < 1e-9 * exact.max())
    whole = on_lattice(raw.H[:, :3] - np.round(raw.H[:, :3]))
    alone = ~whole
    alone[whole] = st.absent(np.round(raw.H[whole]).astype(int))
    assert exact[alone & ~gone].max() > 0.01 * exact.max()    # seen in the other domains only

    data, stats = merge(raw, st.group, absent=gone, laws=laws)
    assert stats["R_int"] < 1e-9 and len(data) < len(raw) / 2
    again = Refinement(st, data, scale=1.0, twin=Twin(laws, fractions)).calculate()[0]
    assert np.allclose(again, data.I, rtol=1e-9, atol=1e-9 * exact.max())
    # the first domain's own symmetry is too high
    assert merge(raw, st.group, absent=gone)[1]["R_int"] > 0.01


@pytest.mark.parametrize("symmetry, free, fix", [
    (["-x,y+1/2,-z"], 1, []), (["x,-y,z"], 2, []), ([], 3, []), (["-x,-y,-z"], 0, []),
    (["-x,y+1/2,-z"], 0, ["Fe1.y"]), ([], 1, ["Fe1.x", "O1.z"])])
def test_an_origin_that_symmetry_leaves_free_is_held(symmetry, free, fix):
    group = SuperspaceGroup(symmetry or ["x,y,z"])
    atoms = lambda e: [Atom("Fe1", "Fe", [.1 + e, .2, .3], .02), Atom("O1", "O", [.4, .33 - e, .7], .03),
                       Atom("C1", "C", [.7, .6 + e, .15], .03)]
    cell = Cell(5.1, 6.3, 7.7, 90, 103, 90)
    truth = Structure(cell, group, atoms(0), "xray", .71)
    H = generate(truth, .7)
    I = truth.intensity(H)[0]
    rng = np.random.default_rng(3)
    data = Reflections.make(H[:, :3], I + .01 * rng.normal(size=len(I)) * (1 + np.sqrt(I)),
                            .01 * (1 + np.sqrt(I)))
    start = Structure(cell, group, atoms(.004), "xray", .71)
    before = [a.x.copy() for a in start.atoms]
    r = Refinement(start, data, scale=1.0, fix=["*.occ", *fix])
    res = r.refine()
    assert res.converged and not res.singular
    assert r.held_origins == free
    # the distances are right, and the weighted centre has not moved along the free axes
    x = lambda atoms: np.array([a.x for a in atoms])
    for i, j in ((0, 1), (0, 2)):
        d = x(start.atoms)[i] - x(start.atoms)[j] - x(truth.atoms)[i] + x(truth.atoms)[j]
        assert abs(d).max() < 2e-3
    if free and not fix:
        moved = np.array([26, 8, 6]) @ (x(start.atoms) - before) / 40
        axes = {1: [1], 2: [0, 2], 3: [0, 1, 2]}[free]
        np.testing.assert_allclose(moved[axes], 0, atol=1e-6)


def test_weights_do_not_depend_on_the_scale_of_the_measurement():
    st = Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,-y,-z"]), [
        Atom("Fe1", "Fe", [.13, .29, .1], .01), Atom("O1", "O", [.4, .1, .7], .01)], "xray", .71)
    data, _ = noisy(st, 1.0, 1)
    k = 7.0
    other = Reflections(data.H, data.I * k, data.sigma * k, data.batch)
    r = [Refinement(st, d, scale=s, weights=(.03, 2.5)) for d, s in ((data, 1.0), (other, k ** .5))]
    w = [x._weights(x.calculate()[0]) for x in r]
    np.testing.assert_allclose(w[0], w[1] * k ** 2)
    Ic, y = r[0].calculate()[0], data.I                 # as SHELXL writes it, at scale 1
    P = (np.maximum(y, 0) + 2 * Ic) / 3
    np.testing.assert_allclose(w[0], 1 / (data.sigma ** 2 + (.03 * P) ** 2 + 2.5 * P))


# Two refinements by Jana2020, from its lists of reflections: g, scale of |F|, sin(theta)/lambda,
# scaled |Fc| after extinction, and the factor of |F| that it prints for extinction
@pytest.mark.parametrize("radiation, wavelength, cell, g, scale, rows", [
    ("neutron", .794, (3.517, 3.517, 10.5217), .028459, .867574, [
        (.222386, 35.2038, .620), (.380167, 46.5537, .656), (.778968, 48.446, .796),
        (.654169, 36.243, .887)]),
    ("xray", .71073, (12.9154, 19.257, 6.1867), .299281, 1.240259, [
        (.223844, 222.903, .971), (.112246, 121.992, .983), (.199036, 64.3004, .997)])])
def test_extinction_of_jana(radiation, wavelength, cell, g, scale, rows):
    st = Structure(Cell(*cell), SuperspaceGroup.from_symbol("P 1"), [], radiation, wavelength)
    stol, F, printed = np.array(rows).T
    s = stol * wavelength
    front, y = EXTINCTION["becker-coppens"]
    x = g * front(st, s, wavelength, PATH) * (F / scale / printed) ** 2
    assert np.allclose(np.sqrt(y(x, 1 - 2 * s * s)[0]), printed, atol=7e-4)


@pytest.mark.parametrize("radiation, model, apart, x", [
    ("xray", "shelx", True, 2.), ("xray", "becker-coppens", False, .4),
    ("neutron", "becker-coppens", True, .04)])
def test_derivatives_with_each_kind_of_extinction(radiation, model, apart, x):
    st = Structure(Cell(5, 5, 9), SuperspaceGroup.from_symbol("P 4"), [
        Atom("Fe1", "Fe", [.13, .29, .1], .01)], radiation, 1.2)
    data, _ = noisy(st, 1.3, 7, smax=0.3)
    kind = dict(extinction=x, extinction_model=model, extinction_by_domain=apart)
    twin = Twin([[[0, 1, 0], [1, 0, 0], [0, 0, -1]]], [0.3])
    r = Refinement(st, data, scale=1.3, twin=twin, **kind)
    I, J = r.calculate(True)
    assert (I / Refinement(st, data, scale=1.3, twin=twin).calculate()[0]).min() < .8
    p = r.get()
    for k, name in enumerate(r.names):
        h, out = 1e-6, []
        for s in (h, -h):
            t = p.copy()
            t[k] += s
            r.set(t)
            out.append(r.calculate()[0])
        assert np.allclose((out[0] - out[1]) / (2 * h), J[:, k], rtol=1e-4,
                           atol=1e-6 * abs(J).max()), name
    r.set(p)
    # a twin weakened domain by domain is the sum of crystals that are weakened on their own
    H = data.H.copy()
    H[:, :3] = H[:, [1, 0, 2]] * [1, 1, -1]
    alone = [Refinement(st, Reflections.make(h, data.I, data.sigma), scale=1.3, extinction=x,
                        extinction_model=model).calculate()[0] for h in (data.H, H)]
    assert np.allclose(.7 * alone[0] + .3 * alone[1], I, rtol=1e-10) == apart


def test_weights_on_the_observed_intensity():
    st = Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,-y,-z"]),
                   [Atom("O", "O", [.1, .2, .3], .01)])
    data = Reflections.make([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [100., 50, -3], [1., 2, 3])
    r = Refinement(st, data, weights=(.1, 0), weights_on="observed")
    assert np.allclose(r._weights(np.array([7., 8, 9])), [1 / 101, 1 / 29, 1 / 9])


def test_extinction_that_makes_no_sense_is_refused():
    st = Structure(Cell(5, 6, 7), SuperspaceGroup(["-x,-y,-z"]),
                   [Atom("O", "O", [.1, .2, .3], .01)],
                   "xray", .7)
    data = Reflections.make([[1, 0, 0]], [1.], [1.])
    for message, options in [("needs a twin", dict(extinction=.1, extinction_by_domain=True)),
                             ("extinction_model is", dict(extinction=.1, extinction_model="x")),
                             ("weights_on is", dict(weights_on="calculated"))]:
        with pytest.raises(ValueError, match=message):
            Refinement(st, data, **options)
    with pytest.raises(ValueError, match="became negative"):
        Refinement(st, data, scale=1., extinction=-.1,
                   extinction_model="becker-coppens").calculate()
    st.radiation = "electron"
    with pytest.raises(ValueError, match="X-rays and neutrons"):
        Refinement(st, data, extinction=.1, extinction_model="becker-coppens")


def test_equivalents_are_averaged_as_jana_does_on_request():
    """Jana's observed counts of a measured example are reproduced by the plain mean with the
    propagated sigma; here the two rules are told apart on three numbers."""
    group = SuperspaceGroup.from_symbol("P -1")
    raw = Reflections.make(np.array([[1, 2, 3], [-1, -2, -3], [1, 2, 3], [2, 0, 0]]),
                           np.array([10.0, 14.0, 30.0, 5.0]), np.array([1.0, 2.0, 2.0, 0.5]))
    plain, _ = merge(raw, group, plain=True)
    row = np.flatnonzero(abs(plain.H[:, 2]) == 3)[0]
    assert plain.I[row] == pytest.approx(18.0) and plain.sigma[row] == pytest.approx(1.0)
    weighted, _ = merge(raw, group)
    assert weighted.I[row] == pytest.approx(14.0)
    assert weighted.sigma[row] > 2.0                 # the three disagree by more than their sigma
    alone = np.flatnonzero(abs(plain.H[:, 0]) == 2)[0]
    assert plain.sigma[alone] == weighted.sigma[alone] == 0.5


def test_no_cycle_gives_the_figures_of_the_model_as_it_is():
    st = SuperspaceGroup.from_symbol("P -1")
    st = Structure(Cell(5, 6, 7, 80, 95, 100), st, [Atom("Fe1", "Fe", [0.1, 0.2, 0.3], 0.01)])
    data, _ = noisy(st, 2.0, 0)
    res = Refinement(st, data).refine(cycles=0)
    assert res.cycles == 0 and not res.converged and 0 < res.R1 < 1


def test_extracted_intensities_stop_at_their_bounds():
    """Least squares with bounds on some of the unknowns, none on the others."""
    from scipy.optimize import lsq_linear
    from scipy.sparse import csr_array
    rng = np.random.default_rng(5)
    x, at = np.arange(300.), np.sort(rng.uniform(0, 300, 40))
    A = np.exp(-(x[:, None] - at)**2 / 2 / 9)
    A[A < 1e-4] = 0
    D = np.column_stack([np.ones(300), x / 300, rng.normal(size=300)])
    w = rng.uniform(.5, 2, 300)
    r = A @ rng.normal(size=40) + D @ [.3, -.2, .1] + .05 * rng.normal(size=300)
    room = np.full(40, -1.2), np.full(40, 1.5)
    N, X, p = D.T @ (w[:, None] * D), np.zeros(40), np.zeros(3)
    root = np.sqrt(w)[:, None]
    free = np.full(3, np.inf)
    best = 2 * lsq_linear(root * np.hstack([D, A]), root[:, 0] * r,
                          (np.r_[-free, room[0]], np.r_[free, room[1]])).cost
    misfit = []
    for _ in range(2):                               # cycles of a refinement
        left = r - A @ X - D @ p
        slope = A.T @ (w * left)
        held = (X <= room[0]) & (slope <= 0) | (X >= room[1]) & (slope >= 0)
        e = Extracted(csr_array(A), D, w, left, held, (room[0] - X, room[1] - X))
        for _ in range(40):
            shift = np.linalg.solve(*e.eliminate(N, D.T @ (w * left), 0))
            if not e.beyond(shift):
                break
        X, p = X + e.shift(shift), p + shift
        assert (X >= room[0] - 1e-9).all() and (X <= room[1] + 1e-9).all()
        misfit.append(w @ (r - A @ X - D @ p) ** 2)
    assert held.sum() > 3
    assert misfit == pytest.approx([best, best], rel=1e-6)


def test_extracted_intensities_are_solved_for_by_the_textbook_equations():
    """Peaks that reach over a part of 700 points: the same as with full matrices."""
    from scipy.sparse import csr_array
    rng = np.random.default_rng(0)
    x, at = np.arange(700.), np.sort(rng.uniform(0, 700, 60))
    A = np.exp(-(x[:, None] - at)**2 / 2 / 9)
    A[A < 1e-4] = 0
    A[:, 7] = 0                                             # not in the pattern
    D, w, r = rng.normal(size=(700, 4)), rng.uniform(.5, 2, 700), rng.normal(size=700)
    held = np.arange(60) == 11
    room = np.full(60, -np.inf), np.full(60, np.inf)
    got = Extracted(csr_array(A), D, w, r, held, room)
    size = np.sqrt(w @ A**2)
    keep = np.flatnonzero(size > 0)
    B = A[:, keep] / size[keep]
    assert got.keep.tolist() == keep.tolist() and got.size == pytest.approx(size)
    assert got.S == pytest.approx(B.T @ (w[:, None] * B), abs=1e-12)
    assert got.BD == pytest.approx(B.T @ (w[:, None] * D), abs=1e-12)
    assert got.Br == pytest.approx(B.T @ (w * r), abs=1e-12)
