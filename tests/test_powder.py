"""Powder patterns, against GSAS-II, direct integration, finite differences and simulated data."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import generate
from aperiodic.pattern import InPattern, Pattern, cylinder_transmission
from aperiodic.powder import Phase, PowderRefinement, _unmeasured
from aperiodic.profile import Howard, profile_matrices, pseudo_voigt_parameters
from aperiodic.project import PowderProject, Project
from aperiodic.readers import read_gsas, read_xy
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

ROOT = Path(__file__).parent.parent
PBSO4 = ROOT / "examples" / "pbso4"
D = np.degrees


# Peak shape -----------------------------------------------------------------------------
def pseudo_voigt(u, G, L):
    w, eta = pseudo_voigt_parameters(G, L)[:2]
    return eta * 2 / np.pi / w / (1 + 4 * (u / w) ** 2) \
        + (1 - eta) * 2 * np.sqrt(np.log(2) / np.pi) / w * np.exp(-4 * np.log(2) * (u / w) ** 2)


@pytest.mark.parametrize("two_theta, G, L", [(12, .06, .02), (35, .05, .1), (88, .1, .05),
                                             (150, .08, .1)])
def test_asymmetric_profile_is_the_published_integral(two_theta, G, L):
    shl, t = 0.03, np.radians(two_theta)       # Finger, Cox & Jephcoat, with S = H
    end = np.arccos(np.clip(np.cos(t) * np.sqrt(1 + shl**2), -1, 1))
    x = two_theta + np.linspace(-1, 1, 41) * max(3 * (G + L), 1.5 * abs(D(end - t)))

    def weight(s):          # 2phi = 2theta + s^2 (end - 2theta) takes the singularity away
        phi = t + s * s * (end - t)
        h = np.sqrt(max((np.cos(phi) / np.cos(t)) ** 2 - 1, 0))
        return (shl - h) / (h * abs(np.cos(phi))) * 2 * s * abs(end - t) if h > 0 else 0.0

    def integral(f):
        return quad(lambda s: weight(s) * f(D(t + s * s * (end - t))), 1e-7, 1, limit=400,
                    epsabs=1e-11, epsrel=1e-9)[0]
    # W(2phi) = L/(2H h cos 2phi): the published weight, up to a constant
    want = np.array([integral(lambda p, xi=xi: pseudo_voigt(xi - p, G, L)) for xi in x])
    want /= integral(lambda p: 1.0)
    got = profile_matrices(x, [two_theta], [two_theta], [G], [L], shl).toarray()[:, 0]
    assert abs(got - want).max() < 3e-5 * want.max()


@pytest.mark.parametrize("two_theta", [15., 70., 130.])
def test_howard_asymmetry(two_theta):
    """Simpson's rule for the integral over the height h, relative to its largest value."""
    G, L, P = .06, .05, .08
    x = two_theta + np.linspace(-1, 1, 41)

    def shifted(h, xi):
        return pseudo_voigt(xi - two_theta + P * h * h / np.tan(np.radians(two_theta)), G, L)
    want = np.array([quad(shifted, 0, 1, xi, epsabs=1e-10)[0] for xi in x])
    fine, coarse = (profile_matrices(x, [two_theta], [two_theta], G, L, Howard(P, n)).toarray()[:, 0]
                    for n in (101, 3))
    assert abs(fine - want).max() < 1e-6 * want.max()
    three = sum(w / 6 * np.array([shifted(h, xi) for xi in x]) for w, h in ((1, 0), (4, .5), (1, 1)))
    assert np.allclose(coarse, three, rtol=1e-10)


@pytest.mark.parametrize("two_theta", [25., 70., 130.])
def test_berar_baldinozzi_asymmetry(two_theta):
    """Hermite functions H1 and H3 of the distance in FWHMs, positive below the peak."""
    from scipy.special import eval_hermite
    terms, t = [-.147, .831, -.0058, .077], np.radians(two_theta)
    x = two_theta + np.linspace(-3, 3, 601)
    P = profile_matrices(x, [two_theta], [two_theta], .1, .06).toarray()[:, 0]
    got = profile_matrices(x, [two_theta], [two_theta], .1, .06, skew=terms).toarray()[:, 0]
    z = (two_theta - x) / pseudo_voigt_parameters(.1, .06)[0]
    H1, H3 = (eval_hermite(n, z) * np.exp(-z * z) for n in (1, 3))
    a, b, c, d = terms
    assert np.allclose(got, P * (1 + (a * H1 + c * H3) / np.tan(t / 2)
                                 + (b * H1 + d * H3) / np.tan(t)), atol=1e-12)
    assert got.sum() == pytest.approx(P.sum()) and abs(got - P).max() > .005 * P.max()


def test_profile_area():
    x = np.arange(0, 180, 0.005)
    P = profile_matrices(x, [20., 60., 140.], [20., 60., 140.], .1, 0.0, .02)
    assert np.allclose(P.sum(0) * 0.005, 1, atol=1e-6)


def test_cylinder_transmission_at_zero_and_backscattering():
    # at theta = 90 deg the path is twice the depth: integrate over the disc by chords
    want = quad(lambda y: (1 - np.exp(-4 * 0.7 * np.sqrt(1 - y * y))) / (2 * 0.7), -1, 1)[0] / np.pi
    assert cylinder_transmission(0.7, np.pi / 2) == pytest.approx(want, rel=2e-3)
    want = quad(lambda y: 2 * np.sqrt(1 - y * y) * np.exp(-1.4 * np.sqrt(1 - y * y)), -1, 1)[0]
    assert cylinder_transmission(0.7, 0.0) == pytest.approx(want / np.pi, rel=2e-3)


# Two phases, one of them modulated and magnetic --------------------------------------------
def modulated(radiation="neutron", perturb=0.0, moment=(1, 2, -.5)):
    rng = np.random.default_rng(5)

    def j(v, s):
        v = np.asarray(v, float)
        return v + perturb * s * rng.normal(size=v.shape)
    group = SuperspaceGroup(["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"], [0, .2871, 0])
    return Structure(Cell(5.1, 6.3, 7.7, 90, 103, 90), group, [
        Atom("Fe1", "Fe", j([.12, .23, .37], .002), .012, ion="Fe3+", moment=j(moment, .1),
             moment_mod=j([[[1.5, .4, 2], [-.7, 1.1, .3]]], .1),
             disp=j([[[.012, -.02, .006], [.004, .009, -.011]]], .001)),
        Atom("O1", "O", j([.41, .62, .14], .002), .012)], radiation)


def silicon(radiation="neutron", atoms=True):
    return Structure(Cell(5.43, 5.43, 5.43), SuperspaceGroup.from_symbol("F d -3 m"),
                     [Atom("Si", "Si", [0, 0, 0], .006)] if atoms else [], radiation)


def pattern(x, radiation="neutron", **kw):
    y = np.full(len(x), 1000.0)
    settings = dict(ratio=.5, profile=dict(U=.1, V=-.05, W=.05, X=.03, Y=.05, SHL=.03), zero=.02,
                    displacement=.1, transparency=.3, radius=200, muR=.5, background=[100, 5, 3], window=1e5,
                    phases={"mod": dict(scale=2., axis=(0, 1, 1), r=.8, X=.02, Y=.01),
                            "Si": dict(scale=.3)})
    return Pattern(x, y, np.sqrt(y), (1.54, 1.6), radiation=radiation, **{**settings, **kw})


@pytest.mark.parametrize("radiation, lebail, more, howard", [
    ("neutron", False, False, False), ("xray", False, False, True), ("neutron", True, False, False),
    ("neutron", False, True, False)])
def test_derivatives(radiation, lebail, more, howard):
    own = {"mod": dict(scale=2., axis=(0, 1, 1), r=.8, X=.02, Y=.01),
           "Si": dict(scale=None if lebail else .3)}
    shape = {}
    if more:            # asymmetry, and a phase with its own widths, whose square changes sign
        own["Si"]["profile"] = dict(U=.3, V=-.3, W=.06)
        shape = dict(abs_width=True, profile=dict(U=.1, V=-.05, W=.05, X=.03, Y=.05, SHL=.03,
                                                  asym1=-.05, asym2=.1, asym3=-.005, asym4=.02))
    if howard:
        shape = dict(simpson=7, profile=dict(U=.1, V=-.05, W=.05, X=.03, Y=.05, howard=.06))
    r = PowderRefinement([Phase("mod", modulated(radiation), mmax=1),
                          Phase("Si", silicon(radiation, not lebail))],
                         [pattern(np.arange(12, 60, .1), radiation, phases=own, **shape)], ["*"])
    if lebail:
        r.peaks[0, "Si"].intensity = np.linspace(100, 500, len(r.peaks[0, "Si"].H))
    C, free = r.constraints()
    J = r.calculate(True)[1] @ C
    p, linear = r.get(), {"b0", "b1", "b2"}
    seen = set()
    for k, name in enumerate(free):
        h = 1e-2 if name in linear else 1e-5 if name == "SHL" else 1e-6
        r.set(p + h * C[:, k])
        up = r.calculate()[0]
        r.set(p - h * C[:, k])
        down = r.calculate()[0]
        want = (up - down) / (2 * h)
        rounding = 1e-15 * abs(up).max() / h
        assert abs(J[:, k] - want).max() <= 3e-6 * abs(want).max() + 30 * rounding, name
        seen.add(name)
    assert {"wavelength", "ratio", "zero", "displacement", "transparency", "U", "howard" if howard else "SHL",
            "mod:q2", "mod:beta", "mod:r",
            "mod:Fe1.mys1", "mod:Fe1.xs1", "Si:X"} <= seen
    assert ("Si:scale" in seen) != lebail
    assert ({"asym1", "asym4", "Si:U", "Si:V", "Si:W"} <= seen) == more
    assert "mod:q1" not in seen and "mod:alpha" not in seen      # held by symmetry


@pytest.mark.parametrize("radiation", ["neutron", "xray"])
def test_intensity_is_the_sum_over_every_reflection(radiation):
    """Multiplicities, satellites, preferred orientation and Lorentz factor, against a sum over
    the whole sphere in which each peak is an unweighted |F|^2."""
    st, r = modulated(radiation), .7
    smax, lam = .25, 1.54
    n = np.arange(-6, 7)
    H = np.stack(np.meshgrid(n, n, n, [-1, 0, 1], indexing="ij"), -1).reshape(-1, 4)
    H = H[abs(H).sum(1) > 0]
    st.wavelength = lam
    k = st.cell.cartesian_q(H[:, :3] + H[:, 3:] * st.q)
    s = st.cell.stol(H[:, :3] + H[:, 3:] * st.q)
    inside = s < smax
    H, k, s = H[inside], k[inside], s[inside]
    assert abs(H[:, :3]).max() < 6
    axis = st.cell.cartesian_q(np.array([0., 1, 1]))
    # each member of a form has its own angle to the axis; only the sum over the form is seen
    c2 = (k @ axis) ** 2 / (k * k).sum(1) / (axis @ axis)
    F2 = st.intensity(H)[0]
    theta = np.arcsin(s * lam)
    lp = 1 / (np.sin(theta) ** 2 * np.cos(theta))
    if radiation == "xray":
        lp = lp * (1 + np.cos(2 * theta) ** 2) / 2
    total = (F2 * (r * r * c2 + (1 - c2) / r) ** -1.5 * lp)
    x = np.arange(1, 90, .02)
    pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), lam, radiation=radiation, window=60,
                  profile=dict(W=.01), background=[0.0], phases={"mod": InPattern(1.0, 0, 0,
                                                                                (0, 1, 1), r)})
    y = PowderRefinement([Phase("mod", st, mmax=1)], [pat], ["zero"]).calculate()[0]
    edges = np.arange(3, 45, 3.03)
    low = D(2 * theta)
    for a, b in zip(edges, edges[1:]):
        # bins whose edges cut no peak
        if np.min(abs(low[:, None] - [a, b])) > .35:
            want = total[(low > a) & (low < b)].sum()
            assert y[(x > a) & (x < b)].sum() * .02 == pytest.approx(want, rel=2e-4, abs=1e-6)


def simulate(seed, x=np.arange(8, 110, .08)):
    truth = PowderRefinement(
        [Phase("mod", modulated(), mmax=2), Phase("Si", silicon())],
        [Pattern(x, np.ones(len(x)), np.ones(len(x)), 1.54, radiation="neutron", zero=.03,
                 profile=dict(U=.12, V=-.1, W=.08, X=.04, SHL=.01), background=[300, -20, 10],
                 phases={"mod": dict(scale=1.5), "Si": dict(scale=.6)})], ["*"])
    y = truth.calculate()[0]
    return x, np.random.default_rng(seed).normal(y, np.sqrt(y)), np.sqrt(y), truth


def test_recovers_a_modulated_magnetic_phase_in_a_mixture():
    pulls = []
    for seed in (1, 2, 3):
        x, y, sigma, truth = simulate(seed)
        si = silicon()
        si.cell = Cell(5.431, 5.431, 5.431)
        start = modulated(perturb=1.0)
        start.group.q = np.array([0, .288, 0])
        r = PowderRefinement(
            [Phase("mod", start, mmax=2), Phase("Si", si)],
            [Pattern(x, y, sigma, 1.54, radiation="neutron", background=3,
                     profile=dict(U=.12, V=-.1, W=.09, X=.03, SHL=.01))],
            [["b*", "*:scale", "zero", "*:a", "mod:[bc]", "mod:beta", "mod:q2"],
             ["U", "V", "W", "X", "mod:*.[xyz]", "mod:*.m[xyz]", "mod:*.m[xyz][sc]1",
              "mod:*.[xyz][sc]1", "*.Uiso"]])
        res = r.refine()
        assert res.converged and not res.singular
        assert .93 < res.goof < 1.07
        t = truth.get()
        pulls.append([(res.values[n] - t[k]) / res.esds[n] for k, n in enumerate(r.names)
                      if res.esds[n] > 0])
        # 1.5 S(mod) and 0.6 S(Si), each times cell mass and volume
        mass = [1.5 * r.phases[0].mass() * r.phases[0].structure.cell.volume,
                .6 * r.phases[1].mass() * r.phases[1].structure.cell.volume]
        got = res.patterns["pattern"]["phases"]["Si"]["weight_fraction"]
        assert got == pytest.approx(mass[1] / sum(mass), rel=.03)
    pulls = np.array(pulls)
    assert .8 < np.sqrt((pulls**2).mean()) < 1.2 and abs(pulls).max() < 4.5


def test_mass_of_the_cell():
    assert Phase("Si", silicon()).mass() == pytest.approx(8 * 28.0855, rel=1e-4)
    # a crenel leaves the atom out for part of x4; a wave of the occupancy does not count over
    # the whole of it, but does within the crenel
    group, cell = SuperspaceGroup(["x1,x2,x3,x4"], [0, .2871, 0]), Cell(5, 6, 7)
    wave = [[[0], [.2]]]
    for more, content in ((dict(crenel=(.3, .4)), .4), (dict(occ=.7, occ_mod=wave), .7),
                          (dict(occ=.7, occ_mod=wave, crenel=(0, .5)), .35 + .2 / np.pi)):
        st = Structure(cell, group, [Atom("Si", "Si", [0, 0, 0], .01, **more)])
        assert Phase("x", st).mass() == pytest.approx(28.0855 * content, rel=1e-4)


def test_magnetic_reflections_at_nuclear_extinctions():
    """An anti-translation: the moments alternate along c, the nuclei do not, so l odd is purely
    magnetic. Version 0.1 left these reflections out as systematically absent."""
    st = Structure(Cell(4, 4, 8), SuperspaceGroup(["x1,x2,x3+1/2,+1", "x1,x2,x3+1/2,-1"][1:]),
                   [Atom("Mn", "Mn", [0, 0, .1], .005, ion="Mn2+", moment=[2, 0, 0])], "neutron")
    H = generate(st, .3)
    odd = H[H[:, 2] % 2 == 1]
    assert len(odd) and (st.intensity(odd)[0] > 0).any()
    x = np.arange(5, 60, .05)
    pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), 1.54, radiation="neutron",
                  profile=dict(W=.02), background=[0.0], phases={"P": InPattern(1.0)})
    y = PowderRefinement([Phase("P", st)], [pat], ["zero"]).calculate()[0]
    at = D(2 * np.arcsin(1.54 / 16))                              # 0 0 1
    assert y[abs(x - at) < .2].max() > 0


# Measured data ------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["neutron", "xray"])
def test_agrees_with_gsas2_on_pbso4(which):
    """The same model and the same points; tools/gsas2_reference.py made the reference."""
    ref = json.loads((ROOT / "tests" / "data" / f"pbso4_gsas2_{which}.json").read_text())
    res = Project.load(PBSO4 / f"{which}.yaml").refinement().refine()
    assert res.converged and res.Rwp == pytest.approx(ref["Rwp"], abs=1e-4)
    assert len(ref["values"]) == {"neutron": 24, "xray": 23}[which]
    for name, value in ref["values"].items():
        # X differs most: it depends on how far out the peaks are followed
        limit = 1.2 if name == "X" else 0.5
        assert abs(res.values[name] - value) < limit * ref["esds"][name], name
        assert res.esds[name] == pytest.approx(ref["esds"][name], rel=.01), name


def test_le_bail_gives_the_cell_and_a_better_fit():
    p = Project.load(PBSO4 / "lebail.yaml")
    r = p.refinement()
    res = r.refine()
    ref = json.loads((ROOT / "tests" / "data" / "pbso4_gsas2_neutron.json").read_text())
    assert res.converged and res.Rwp < 0.7 * ref["Rwp"]
    for axis in "abc":
        assert res.values[f"PbSO4:{axis}"] == pytest.approx(ref["values"][f"PbSO4:{axis}"],
                                                            abs=6e-4)
    table = r.reflection_table(0, r.phases[0])
    assert (table["Ic"] >= 0).all()


def test_extracted_intensities_are_those_of_the_simulation():
    x = np.arange(20, 100, .04)
    pat = dict(radiation="neutron", profile=dict(W=.02), phases={"Si": dict(scale=1.0)})
    truth = PowderRefinement([Phase("Si", silicon())], [Pattern(
        x, np.ones(len(x)), np.ones(len(x)), 1.54, background=[50.0], **pat)], ["zero"])
    y = truth.calculate()[0]
    si = silicon(atoms=False)
    si.cell = Cell(5.434, 5.434, 5.434)
    r = PowderRefinement([Phase("Si", si)], [Pattern(
        x, y, np.sqrt(y), 1.54, background=1, **{**pat, "phases": {}})], [["b0"], ["Si:a", "W"]])
    res = r.refine()                          # without noise there is no esd to converge to
    assert res.Rwp < 1e-5
    assert res.values["Si:a"] == pytest.approx(5.43, abs=1e-6)
    got, want = (q.reflection_table(0, q.phases[0]) for q in (r, truth))
    assert (got["H"] == want["H"]).all()
    # 333 and 511 coincide: only their sum is measured
    form = np.unique(want["d"].round(6), return_inverse=True)[1]
    got, want = (np.bincount(form, t["m"] * t["Ic"]) for t in (got, want))
    assert len(want) < len(form) and np.allclose(got, want, rtol=1e-4, atol=1e-4 * want.max())


def test_a_peak_beyond_the_pattern_keeps_a_sensible_intensity():
    """Its tail would give it one of any size, and a shift of the cell brings that into view."""
    x = np.arange(20, 75.6, .04)                       # the next peak is at 76.36
    settings = dict(radiation="neutron", profile=dict(W=.02))
    make = PowderRefinement([Phase("Si", silicon())], [Pattern(
        x, np.ones(len(x)), np.ones(len(x)), 1.54, background=[50.0],
        phases={"Si": dict(scale=1.0)}, **settings)], ["zero"])
    y = np.random.default_rng(1).poisson(make.calculate()[0]).astype(float)
    guess = silicon(atoms=False)
    guess.cell = Cell(5.434, 5.434, 5.434)
    fit = PowderRefinement([Phase("Si", guess)], [Pattern(
        x, y, np.sqrt(np.maximum(y, 1)), 1.54, background=1, **settings)],
        [["b0"], ["Si:a", "W"]])
    result = fit.refine()
    peaks = fit.peaks[0, "Si"]
    outside = _unmeasured(x, fit.patterns[0].nominal_position(fit._length(fit.phases[0], peaks.H)))
    strongest = peaks.intensity[~outside].max()
    assert outside.any() and peaks.intensity[outside].max() < 11 * strongest
    assert result.goof < 1.1 and abs(result.values["Si:a"] - 5.43) < 1e-4


def test_unmeasured_peaks():
    x = np.concatenate([np.arange(10, 20, .1), np.arange(25, 40, .1)])
    got = _unmeasured(x, np.array([9.9, 10.05, 19.85, 22, 25.05, 39.8, 41]))
    assert got.tolist() == [True, False, False, True, False, False, True]


def modulated_magnet(atoms):
    group = SuperspaceGroup(["x1,x2,x3,x4+1/2,-1", "-x1,-x2,-x3,-x4,+1",
                             "x1,-x2,x3+1/2,-x2+x4+1/2,+1"], q=[-.21, .5, .453])
    return Structure(Cell(4.8, 5.74, 4.98, 90, 91, 90), group, atoms, "neutron", 2.4)


def manganese():
    return Atom("Mn1", "Mn", [.5, .671, .25], .004, ion="Mn2+", moment=[0, 0, 0],
                moment_mod=[([3, 1, 2], [-2, 2, -1])])


def test_le_bail_extracts_the_satellites_of_a_magnetic_group():
    x = np.arange(8, 86, .1)
    seen = []
    for atoms in ([], [manganese()]):
        phase = Phase("Mn", modulated_magnet(atoms), lebail=True, mmax=1)
        r = PowderRefinement([phase], [Pattern(
            x, np.ones(len(x)), np.ones(len(x)), 2.4, radiation="neutron", background=1,
            profile=dict(W=.1))], ["b0"])
        seen.append({tuple(h) for h in r.peaks[0, "Mn"].H})
    assert seen[0] == seen[1] and any(h[3] for h in seen[0])


def test_a_moment_does_not_release_the_coordinate_its_phase_depends_on():
    x = np.arange(8, 86, .1)

    def free(*released):
        r = PowderRefinement([Phase("Mn", modulated_magnet([manganese()]), mmax=1)], [Pattern(
            x, np.ones(len(x)), np.ones(len(x)), 2.4, radiation="neutron", background=1,
            profile=dict(W=.1))], list(released))
        held = set(r.fixed())
        return {n for k, n in enumerate(r.names) if k not in held}
    moments = {f"Mn:Mn1.m{a}{p}1" for a in "xyz" for p in "sc"}
    assert free("Mn:Mn1.m?s1") == moments
    assert free("Mn:Mn1.y") == moments | {"Mn:Mn1.y"}


# Files, names and refusals --------------------------------------------------------------------
def test_readers(tmp_path):
    x, y, s = read_gsas(PBSO4 / "neutron.gsa")
    assert (len(x), x[0], x[1], y[0]) == (2919, 10.1436, 10.1936, 220)
    assert s[0] == pytest.approx(np.sqrt(220))
    f = tmp_path / "a.xy"
    f.write_text("# comment\n10 100\n10.1 0\n")
    assert np.allclose(np.array(read_xy(f)), [[10, 10.1], [100, 0], [10, 1]])
    g = tmp_path / "b.gsa"
    g.write_text("title\nBANK 1 2 1 CONST 1000 5 0 0 ESD\n   100.0    10.0    90.0     9.0\n")
    assert np.allclose(np.array(read_gsas(g)), [[10, 10.05], [100, 90], [10, 9]])


def test_command_line(tmp_path, capsys):
    text = (PBSO4 / "lebail.yaml").read_text().replace(", file: ", f", file: {PBSO4}/")
    job = tmp_path / "job.yaml"
    job.write_text(text)
    assert main(["check", str(job)]) == 0
    assert "free parameters: zero U V W X b0" in capsys.readouterr().out
    assert main(["refine", str(job), "--plot"]) == 0
    assert "stage 4" in capsys.readouterr().out
    assert (tmp_path / "job_refined.png").stat().st_size > 10000
    assert len(np.loadtxt(tmp_path / "job_refined_PbSO4.hkl.txt")) == 198
    assert np.loadtxt(tmp_path / "job_refined.profile.txt").shape == (2679, 5)


def test_refined_project_starts_where_it_ended(tmp_path):
    p = Project.load(PBSO4 / "neutron.yaml")
    r = p.refinement()
    before = r.statistics(r.calculate()[0])["Rwp"]
    r.set(r.get() + .001 * np.array(["O" in n for n in r.names]))
    want = r.statistics(r.calculate()[0])["Rwp"]
    from aperiodic.project import PowderProject, dump
    dump(p.updated(r), tmp_path / "again.yaml")
    doc = Project.load(tmp_path / "again.yaml").doc
    again = PowderProject(doc, PBSO4).refinement()
    assert again.statistics(again.calculate()[0])["Rwp"] == pytest.approx(want, abs=1e-6)
    assert want != pytest.approx(before, abs=1e-4)


def test_two_patterns_share_one_structure():
    r = Project.load(PBSO4 / "joint.yaml").refinement()
    _, free = r.constraints()
    assert free.count("PbSO4:a") == 1 and {"d1a/zero", "cu/zero"} <= set(free)
    assert "cu/wavelength" not in free


def test_weight_of_a_pattern():
    """A pattern of weight 2 counts as much as the same pattern given twice."""
    x = np.arange(20, 100, .1)

    def refinement(*which):
        patterns = [Pattern(x, y, np.sqrt(y), 1.54, radiation="neutron", name=f"p{k}",
                            weight=weight, profile=dict(W=.05), background=[100.],
                            phases={"Si": dict(scale=5.)}) for k, (y, weight) in enumerate(which)]
        return PowderRefinement([Phase("Si", silicon())], patterns, ["Si:a", "Si:*.Uiso"])

    def refined(*which):
        res = refinement(*which).refine()
        assert res.converged
        return [v for k, v in res.values.items() if k == "Si:a" or k.endswith("Uiso")]
    first = refinement((np.ones(len(x)), 1.)).calculate()[0]
    other = first * (1 + .1 * np.sin(5 * x)) + 3         # the patterns disagree
    one = refined((first, 1.), (other, 2.))
    two = refined((first, 1.), (other, 1.), (other, 1.))
    plain = refined((first, 1.), (other, 1.))
    assert len(one) == 2 and np.allclose(one, two, rtol=1e-6)
    assert not np.allclose(one, plain, rtol=1e-6)


@pytest.mark.parametrize("change, message", [
    (dict(weight=0), "weight of a pattern"), (dict(profile={}), "W is needed"),
    (dict(profile={"W": 1, "Q": 1}), "known terms"),
    (dict(phases={"Si": dict(profile={"X": 1})}), "own profile"),
    (dict(profile=dict(W=.02, howard=.01, SHL=.01)), "no other asymmetry"),
    (dict(profile=dict(W=.02, howard=.01), simpson=4), "odd number"), (dict(ratio=.5), "ratio"), (dict(displacement=.1), "radius"), (dict(transparency=.1), "radius"),
    (dict(limits=(200, 300)), "no data points"), (dict(phases={"other": {}}), "unknown phase")])
def test_refusals(change, message):
    x = np.arange(20, 60, .05)
    settings = {"radiation": "neutron", "profile": dict(W=.02), **change}
    with pytest.raises(ValueError, match=message):
        PowderRefinement([Phase("Si", silicon())],
                         [Pattern(x, x, x, 1.54, **settings)], ["zero"])


def test_wrong_names_and_cells():
    x = np.arange(20, 60, .05)
    pat = Pattern(x, x, x, 1.54, radiation="neutron", profile=dict(W=.02))
    with pytest.raises(ValueError, match="matches no parameter"):
        PowderRefinement([Phase("Si", silicon())], [pat], ["Si:scael"])
    st = silicon()
    st.cell = Cell(5.43, 5.44, 5.43)
    with pytest.raises(ValueError, match="symmetry of the group"):
        Phase("Si", st)


def test_widths_below_zero_are_none_at_all():
    """`abs_width: zero` rounds the corner off, with the slope of what it gives."""
    from aperiodic.pattern import mended
    x = np.array([-3., -.02, 0, .02, 3.])
    value, slope = mended(x, "zero", 1e-10, .01)
    assert np.allclose(value[[0, -1]], [0, 3], atol=1e-4) and (value > 0).all()
    h = 1e-6
    assert np.allclose(slope, (mended(x + h, "zero", 1e-10, .01)[0]
                               - mended(x - h, "zero", 1e-10, .01)[0]) / (2 * h), atol=1e-7)
    assert mended(x, True)[0].tolist() == abs(x).tolist()


def test_the_ratio_of_the_wavelengths_comes_back(tmp_path):
    """Refined, written, and read again."""
    x = np.arange(25, 80, .04)
    np.savetxt(tmp_path / "a.xy", np.c_[x, x, x])
    doc = {"phases": [{"name": "Si", "cell": [5.43, 5.43, 5.43, 90, 90, 90],
                       "symmetry": "F d -3 m",
                       "atoms": [{"label": "Si", "element": "Si", "x": [0, 0, 0], "U": .006}]}],
           "patterns": [{"name": "p", "file": "a.xy", "format": "xy", "radiation": "xray",
                         "wavelength": [1.5406, 1.5444], "ratio": .47,
                         "profile": {"W": .01}, "background": [50.],
                         "phases": {"Si": {"scale": 1.}}}],
           "refine": {"free": ["ratio", "Si:scale", "W"]}}
    y = PowderProject(doc, tmp_path).refinement().calculate()[0]
    np.savetxt(tmp_path / "a.xy", np.c_[x, y, np.sqrt(y)])
    doc["patterns"][0]["ratio"] = .5
    p = PowderProject(doc, tmp_path)
    r = p.refinement()
    res = r.refine()
    assert res.values["ratio"] == pytest.approx(.47, abs=1e-6) and res.esds["ratio"] > 0
    assert p.updated(r)["patterns"][0]["ratio"] == pytest.approx(.47, abs=1e-5)
    three = Pattern(x, y, y, (1.54, 1.5444, 1.39), ratio=(.5, .01), background=[1.],
                    profile=dict(W=.01))
    assert three.ratio_names() == ["ratio2", "ratio3"]


def test_points_of_which_nothing_is_known():
    """No counts with an uncertainty of nothing: the edges of a pattern of several detectors."""
    x = np.arange(20, 30, .1)
    y = np.full(len(x), 100.)
    y[:7] = 0
    pat = Pattern(x, y, np.sqrt(y), (1.54,), background=[100.], profile=dict(W=.01))
    assert pat.x[0] == pytest.approx(20.7) and len(pat.y) == len(x) - 7


def test_the_transparency_shifts_a_line_as_its_full_shape_does():
    """By the centre of mass of the exponential tail that fundamental.py folds in."""
    from aperiodic.calibration import position
    from aperiodic.fundamental import Instrument
    mu, radius, angle = 4.0, 200.0, np.array([20.0, 45, 90, 130])
    offset, weight = Instrument(radius=radius, mu=mu).rules(angle, 24)
    mean = (offset * weight).sum(1) / weight.sum(1)
    x = np.arange(10, 150, .02)
    pat = Pattern(x, x, x, 1.54, profile={"W": .01}, transparency=1 / mu, radius=radius)
    d = 1.54 / 2 / np.sin(np.radians(angle / 2))
    assert position(pat, d) - angle == pytest.approx(mean, rel=1e-6)
    r = PowderRefinement([Phase("Si", silicon())], [Pattern(
        x, x, x, 1.54, radiation="neutron", profile={"W": .001}, transparency=1 / mu, radius=radius,
        background=[0.0], phases={"Si": {"scale": 1.}})], [])
    y = r.calculate()[0]
    first = 2 * np.degrees(np.arcsin(1.54 / 2 * np.sqrt(3) / 5.43))
    near = abs(x - first) < 1
    found = (x * y)[near].sum() / y[near].sum()
    assert found == pytest.approx(position(pat, [5.43 / np.sqrt(3)])[0], abs=2e-4)
