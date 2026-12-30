"""Anisotropic strain, after Stephens (J. Appl. Cryst. 32, 281 (1999)), against crystals
with a spread of cells, finite differences and simulated data."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.pattern import InPattern, Pattern, monomials
from aperiodic.powder import Phase, PowderRefinement, strain_symmetry
from aperiodic.project import Project
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_powder import modulated, silicon
from test_tof import bank

FWHM = np.sqrt(8 * np.log(2))
CUBIC = {"st400": 1., "st040": 1., "st004": 1., "st220": 3., "st202": 3., "st022": 3.}


@pytest.mark.parametrize("symbol, n, H, same", [
    ("P -1", 15, None, {}), ("P 1 21/c 1", 9, None, {}), ("P n m a", 6, None, {}),
    ("P 4/n", 5, None, {}), ("P 4/m m m", 4, None, {}), ("P -3", 5, None, {}),
    ("P -3 m 1", 4, None, {}), ("P -3 1 m", 4, None, {}), ("P 63/m", 3, None, {}),
    ("P 63/m m c", 3, (2, 0, 0, 0), {"st310": 2, "st220": 3, "st130": 2, "st040": 1}),
    ("F d -3 m", 2, None, {})])
def test_number_of_terms_that_symmetry_allows(symbol, n, H, same):
    names, powers, P = strain_symmetry(SuperspaceGroup.from_symbol(symbol))
    assert np.allclose(P @ P, P, atol=1e-9)
    assert np.linalg.matrix_rank(P, tol=1e-6) == n
    if same:                             # hexagonal: st400 (h^2 + k^2 + h k)^2
        s = P @ np.eye(15)[names.index("st400")]
        got = dict(zip(names, s / s[0]))
        assert all(got[k] == pytest.approx(v) for k, v in same.items())
    # allowed tensors give the same width for equivalent reflections
    s = P @ np.random.default_rng(1).normal(size=15)
    h = np.array([[3, 1, 2]])
    group = SuperspaceGroup.from_symbol(symbol)
    all_ = np.concatenate([h @ R[:3, :3] for R in group.laue_rotations()])
    assert np.allclose(monomials(all_, powers) @ s, monomials(h, powers) @ s)


def test_the_modulation_vector_strains_too():
    names, _, P = strain_symmetry(modulated().group)          # q = (0 k 0), unique axis b
    s = dict(zip(names, abs(P).max(axis=0)))
    assert len(names) == 35 and s["st0004"] and s["st0013"] == 0 and s["st0103"] and s["st1012"]


def test_peaks_are_those_of_a_spread_of_cells():
    """Crystals whose 1/a^2, 1/b^2 and 1/c^2 have a normal distribution; 1/d^2 = h.M h is then
    normal too, and its variance is a quartic form in h k l."""
    cell, group = [5., 6., 8.], SuperspaceGroup.from_symbol("P m m m")
    atoms = [Atom("Fe", "Fe", [0, 0, 0], .01)]
    mean = 1 / np.square(cell)
    A = np.array([[4, 0, 0], [-3, 2, 0], [1, 1, 3]]) * 7e-4 * mean[:, None]
    cov = A @ A.T
    x = np.arange(40, 75, .05)

    def pattern_of(cell, phase):
        pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), 1.5, profile={"W": .01}, window=1e4,
                      background=[0.], phases={"p": phase})
        st = Structure(Cell(*cell, 90, 90, 90), group, atoms, "neutron")
        return PowderRefinement([Phase("p", st)], [pat], ["*"]).calculate()[0]

    node, weight = np.polynomial.hermite_e.hermegauss(10)
    weight = weight / weight.sum()
    want = 0
    for i, a in enumerate(node):
        for j, b in enumerate(node):
            for k, c in enumerate(node):
                w = weight[i] * weight[j] * weight[k]
                if w > 1e-7:
                    want = want + w * pattern_of((mean + A @ [a, b, c]) ** -.5,
                                                 InPattern(scale=1.))
    scale = (100 * FWHM) ** 2
    strain = {"st400": cov[0, 0], "st040": cov[1, 1], "st004": cov[2, 2],
              "st220": 2 * cov[0, 1], "st202": 2 * cov[0, 2], "st022": 2 * cov[1, 2]}
    got = pattern_of(cell, InPattern(scale=1., eta=0., strain={k: scale * v
                                                               for k, v in strain.items()}))
    without = pattern_of(cell, InPattern(scale=1.))
    assert abs(without - want).max() > .3 * want.max()
    assert abs(got - want).max() < .01 * want.max()


def powder(x, phases, own, **kw):
    y = np.full(len(x), 1000.)
    settings = dict(profile=dict(U=.1, V=-.05, W=.05, X=.03, Y=.05), background=[100, 5, 3],
                    window=1e5, ratio=.5, phases=own)
    return PowderRefinement(phases, [Pattern(x, y, np.sqrt(y), (1.54, 1.6),
                                             **{**settings, **kw})], ["*"])


def test_isotropic_start():
    x = np.arange(12, 60, .05)
    phase = lambda: [Phase("Si", silicon())]
    got = powder(x, phase(), {"Si": InPattern(scale=1., strain=.2)}).calculate()[0]
    # the same as Y, the Lorentzian FWHM over tan(theta), which is twice that of delta d / d
    want = powder(x, phase(), {"Si": InPattern(scale=1., Y=2 * np.degrees(.002))})
    assert np.allclose(got, want.calculate()[0], rtol=1e-9)
    r = powder(x, phase(), {"Si": InPattern(scale=1., strain=.2)})
    s = r.patterns[0].phases["Si"].strain
    assert s["st220"] == pytest.approx(2 * s["st400"]) and s["st310"] == 0


@pytest.mark.parametrize("tof", [False, True])
def test_derivatives(tof):
    # terms with the symmetry of the phases, the modulated one of 35 terms
    names, powers, P = strain_symmetry(modulated().group)
    start = powder(np.arange(12, 60, .1), [Phase("mod", modulated(), mmax=1)],
                   {"mod": InPattern(scale=1., strain=.3)})
    base = np.array(list(start.patterns[0].phases["mod"].strain.values()))
    extra = P @ np.random.default_rng(2).normal(size=35)
    own = {"mod": InPattern(scale=2., axis=(0, 1, 1), r=.8, eta=.4,
                            strain=dict(zip(names, (base + .02 * abs(base).max() * extra)))),
           "Si": InPattern(scale=.3, eta=.7, strain={k: .02 * v for k, v in CUBIC.items()})}
    phases = [Phase("mod", modulated(), mmax=1), Phase("Si", silicon())]
    if tof:
        r = PowderRefinement(phases, [bank(np.arange(13000, 40000, 40.), phases=own,
                                           abs_width=True)], ["*"])
    else:
        r = powder(np.arange(12, 60, .1), phases, own, abs_width=True)
    C, free = r.constraints()
    J, p = r.calculate(True)[1] @ C, r.get()
    r.hold = True
    seen = set()
    for k, name in enumerate(free):
        what = name.split(":")[-1]
        if not (what.startswith("st") or what in ("eta", "a", "beta", "q2", "difC", "difA",
                                                  "wavelength")):
            continue
        h = 1e-2 if what.startswith("dif") else 1e-6
        both = []
        for sign in (1, -1):
            r.set(p + sign * h * C[:, k])
            both.append(r.calculate()[0])
        want = (both[0] - both[1]) / (2 * h)
        rounding = 1e-15 * abs(both[0]).max() / h
        assert abs(J[:, k] - want).max() <= 3e-5 * abs(want).max() + 100 * rounding, name
        seen.add(name)
    assert {"mod:eta", "Si:eta", "mod:a", "mod:beta", "mod:q2"} <= seen
    assert sum(n.startswith("Si:st") for n in seen) == 2          # held together by symmetry
    assert sum(n.startswith("mod:st") for n in seen) == np.linalg.matrix_rank(P, tol=1e-6)
    assert ("difC" in seen) == tof


def test_refinement_recovers_the_tensor(tmp_path):
    x = np.arange(20, 130, .05)
    truth = {k: .04 * v for k, v in CUBIC.items()}
    shape = dict(profile=dict(U=0., V=0., W=.02), window=40.)
    make = lambda strain, eta, scale, **kw: powder(
        x, [Phase("Si", silicon())], {"Si": InPattern(scale=scale, strain=strain, eta=eta)},
        **{**shape, **kw})
    y = np.random.default_rng(6).poisson(make(truth, .6, 30.).calculate()[0]).astype(float)
    r = make(.1, 1., 20.)
    r.y, r.sigma = y, np.sqrt(np.maximum(y, 1))
    r.patterns[0].y, r.patterns[0].sigma = r.y, r.sigma
    r.stages = [["b*", "Si:scale"], ["Si:st*"], ["Si:eta"]]
    r.released = sum(r.stages, [])
    res = r.refine()
    assert res.converged
    assert res.goof == pytest.approx(1, abs=.06)
    got = r.patterns[0].phases["Si"].strain
    for name in ("st400", "st220"):
        assert res.esds[f"Si:{name}"] < .1 * truth[name]
        assert abs(got[name] - truth[name]) < 4 * res.esds[f"Si:{name}"]
    assert abs(r.patterns[0].phases["Si"].eta - .6) < 4 * res.esds["Si:eta"]
    assert got["st400"] == pytest.approx(got["st040"]) and got["st310"] == 0


@pytest.mark.parametrize("own, message", [
    (dict(strain={"st400": 1.}), "does not have the symmetry"),
    (dict(strain={"st44": 1.}), "the terms of strain are"),
    (dict(strain=-.1), "must be positive"),
    (dict(strain=.1, eta=1.2), "between 0 and 1"),
    (dict(strain={**CUBIC, "st220": -3., "st202": -3., "st022": -3.}), "is negative")])
def test_refused(own, message):
    with pytest.raises(ValueError, match=message):
        powder(np.arange(12, 60, .1), [Phase("Si", silicon())],
               {"Si": InPattern(scale=1., **own)}).calculate()


def test_project_file(tmp_path):
    from aperiodic.project import dump
    x = np.arange(20, 60, .1)
    np.savetxt(tmp_path / "p.xy", np.column_stack([x, np.full(len(x), 100.), np.full(len(x), 10.)]))
    doc = {"phases": [{"name": "Si", "cell": [5.43, 5.43, 5.43, 90, 90, 90],
                       "symmetry": "F d -3 m",
                       "atoms": [{"label": "Si", "element": "Si", "x": [0, 0, 0], "U": .006}]}],
           "patterns": [{"file": "p.xy", "radiation": "neutron", "wavelength": 1.54,
                         "profile": {"W": .02}, "phases": {"Si": {"strain": .1, "eta": .5}}}],
           "refine": {"free": ["Si:st*"]}}
    dump(doc, tmp_path / "a.yaml")
    first = Project.load(tmp_path / "a.yaml")
    r = first.refinement()
    dump(first.updated(r), tmp_path / "b.yaml")
    again = Project.load(tmp_path / "b.yaml").refinement()
    assert again.patterns[0].phases["Si"].eta == .5
    assert np.allclose(again.calculate()[0], r.calculate()[0], rtol=1e-6)
