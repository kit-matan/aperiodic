"""What is wrong with a fit: against refinements with the parameter free, and against intensities
with a known scale, temperature factor, centre and twin."""
import copy
from pathlib import Path

import numpy as np
import pytest
from salts import salts

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.diagnose import (attempt, impacts, normal, reached, shells, stretches, systematic,
                                wilson)
from aperiodic.project import Project, dump
from aperiodic.refine import Refinement
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

EXAMPLES = Path(__file__).parent.parent / "examples"


def crystal(symbol="P 1 21/c 1", cell=(8.4, 7.9, 10.6, 90, 103, 90), n=14, seed=1, U=0.03,
            element="C"):
    rng = np.random.default_rng(seed)
    return Structure(Cell(*cell), SuperspaceGroup.from_symbol(symbol),
                     [Atom(f"{element}{k}", element, x, U) for k, x in enumerate(rng.random((n, 3)))])


def measured(st, scale=1.0, noise=0.02, smax=0.6, seed=2):
    H = generate(st, smax)
    I = scale * st.intensity(H)[0]
    s = noise * I + 0.01 * I.mean() ** 0.5
    return Reflections.make(H, I + s * np.random.default_rng(seed).normal(size=len(I)), s)


# Held parameters ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wrong(tmp_path_factory):
    """A crystal whose second atom is 90 % occupied, and whose model says it is full."""
    folder = tmp_path_factory.mktemp("wrong")
    st = crystal(n=6)
    st.atoms[1].occ = 0.9
    data = measured(st, 0.7)
    rows = [f"{h:4d}{k:4d}{l:4d} {i:14.4f} {e:12.4f}" for (h, k, l), i, e in
            zip(data.H[:, :3], data.I, data.sigma)]
    (folder / "a.hkl").write_text("\n".join(rows) + "\n")
    doc = {"title": "one atom is not full", "cell": list(st.cell.parameters),
           "symmetry": "P 1 21/c 1", "radiation": "xray", "wavelength": 0.71073,
           "atoms": [{"label": a.label, "element": "C", "x": a.x.tolist(), "U": 0.03}
                     for a in st.atoms],
           "data": {"file": "a.hkl", "format": "hkl"},
           "refine": {"scale": 0.7, "fix": ["*.occ"]}}
    dump(doc, folder / "a.yaml")
    return folder / "a.yaml"


def refinement(p):
    return p.refinement(p.reflections()[0])


def test_the_wrong_parameter_is_the_first(wrong):
    r = refinement(Project.load(wrong))
    r.quiet = True
    r.refine()
    before = np.array(r.get(), float)
    found, same = impacts(r)
    assert found[0].name == "C1.occ" and {v.name for v in found} >= {"C0.occ", "C3.occ"}
    assert found[0].value + found[0].shift == pytest.approx(0.9, abs=0.02)
    assert found[0].gain > 3 * found[1].gain
    # and it is what refining does, for all of them
    for v, close in zip(found[:3], (0.15, 0.25, 0.25)):
        done = attempt(r, v.name)
        assert done.converged and done.gain == pytest.approx(v.gain, rel=close)
        assert done.value - v.value == pytest.approx(v.shift, rel=close)
        assert reached(r, v) == pytest.approx(1, abs=0.15)
    assert np.array_equal(before, np.array(r.get(), float)) and not same


def test_one_that_is_right_has_little_to_gain(wrong):
    p = Project.load(wrong)
    p.doc["atoms"][1]["occ"] = 0.9
    r = refinement(Project(p.doc, wrong.parent))
    r.quiet = True
    r.refine()
    assert all(v.gain < 16 for v in impacts(r)[0])


def test_what_the_free_ones_do_already_is_not_offered(wrong):
    doc = copy.deepcopy(Project.load(wrong).doc)
    doc["refine"] |= {"fix": ["scale"], "free": ["*.occ"]}        # these do what the scale does
    r = refinement(Project(doc, wrong.parent))
    r.quiet = True
    r.refine()
    assert impacts(r) == ([], ["scale"])


def test_powder_and_its_extracted_intensities(tmp_path):
    path = salts(tmp_path, free=("*scale", "*b[0-9]*"))
    p = Project.load(path)
    p.doc["phases"][0]["cell"][:3] = [5.6412] * 3
    r = type(p)(p.doc, tmp_path).refinement()
    r.quiet = True
    r.refine()
    first = impacts(r)[0][0]
    assert first.name == "NaCl:a" and first.value + first.shift == pytest.approx(5.6402, abs=2e-4)
    assert reached(r, first) == pytest.approx(1, abs=0.1)
    p.doc["phases"][0]["lebail"] = True
    p.doc["patterns"][0]["phases"]["NaCl"] = {"scale": 1.0}
    p.doc["refine"]["free"] = ["CsCl:scale", "*b[0-9]*"]
    r = type(p)(p.doc, tmp_path).refinement()
    r.quiet = True
    r.refine()
    first = impacts(r)[0][0]
    assert first.name == "NaCl:a" and first.value + first.shift == pytest.approx(5.6402, abs=3e-4)
    assert reached(r, first) is None


def test_an_estimate_from_too_far_is_known_as_one():
    r = Project.load(EXAMPLES / "pbso4" / "neutron.yaml").refinement()
    r.quiet = True
    r.refine()
    found = {v.name: v for v in impacts(r)[0]}
    assert reached(r, found["SHL"]) < 0 and reached(r, found["PbSO4:S.occ"]) > 0.9


# Differences ----------------------------------------------------------------------------
def test_normal_probability_plot():
    rng = np.random.default_rng(3)
    y = 1.6 * rng.normal(size=4000) + 0.2
    plot = normal(y)
    assert plot.slope == pytest.approx(1.6, rel=0.04)
    assert plot.intercept == pytest.approx(0.2, abs=0.07) and plot.far <= 2
    assert plot.chance == pytest.approx(4000 * 6.334e-5, rel=1e-3)
    y[:7] = 15
    assert normal(y).far >= 7 and normal(y).slope == pytest.approx(1.6, rel=0.04)
    with pytest.raises(ValueError, match="fewer than 10"):
        normal(y[:5])


def test_the_bad_part_of_the_data_is_found():
    x, d = np.linspace(10, 110, 5001), np.random.default_rng(4).normal(size=5001)
    d[(x > 43) & (x < 45)] += 6
    first = stretches(x, d)[0]
    assert 40.9 < first.start < 43.1 and 44.9 < first.end < 47.1 and first.mean > 2
    assert first.share == pytest.approx((d[(x >= first.start) & (x <= first.end)]**2).sum()
                                        / (d**2).sum())
    assert stretches(x, np.random.default_rng(5).normal(size=5001)) == []


def test_shells():
    Ic = np.linspace(1, 100, 400)
    found = shells(Ic, 1.1 * Ic, Ic, 0.1 * Ic)
    assert len(found) == 8 and all(s.count == 50 for s in found)
    assert all(s.ratio == pytest.approx(1.1) for s in found)
    assert all(s.R1 == pytest.approx(1 - 1 / 1.1**0.5) for s in found)


# Statistics of the intensities ----------------------------------------------------------
@pytest.mark.parametrize("symbol, cell, centric", [
    ("P 1 21/c 1", (11.4, 9.9, 12.6, 90, 103, 90), True),
    ("P 21 21 21", (9.9, 11.3, 14.4, 90, 90, 90), False),
    ("C 1 2/c 1", (17.0, 9.9, 13.2, 90, 101, 90), True)])
def test_scale_and_centre_from_the_intensities_alone(symbol, cell, centric):
    st = crystal(symbol, cell, n=40, U=0.04)
    found = wilson(st, measured(st, 0.35))
    assert found.centric == centric
    assert found.B == pytest.approx(8 * np.pi**2 * 0.04, abs=4 * found.esd[1] + 0.1)
    assert np.log(found.scale) == pytest.approx(np.log(0.35), abs=4 * found.esd[0] + 0.05)
    spread, L = (0.968, 0.637) if centric else (0.736, 0.5)
    assert found.spread == pytest.approx(spread, abs=0.06)
    assert found.L == pytest.approx(L, abs=0.05)


def test_a_twin_of_equal_parts_shows():
    st = crystal("P 1", (7.1, 14.3, 8.2, 90, 90, 90), n=40)
    data = measured(st)
    assert wilson(st, data).L == pytest.approx(0.5, abs=0.03)
    data.I = (data.I + st.intensity(data.H * [-1, 1, -1, 0])[0]) / 2
    found = wilson(st, data)
    assert found.L == pytest.approx(0.375, abs=0.03) and found.spread < 0.62


def test_no_statistics_without_enough(wrong):
    st = crystal()
    data = measured(st)
    with pytest.raises(ValueError, match="at least 100"):
        wilson(st, data[:50])
    data.I = np.random.default_rng(1).normal(size=len(data))
    data.sigma = np.ones(len(data))
    with pytest.raises(ValueError, match="too weak"):
        wilson(st, data)


# The command ----------------------------------------------------------------------------
def test_command_on_a_crystal(wrong, capsys):
    before = wrong.read_bytes()
    assert main(["fit-check", str(wrong), "--try", "1"]) == 0
    out = capsys.readouterr().out
    assert "Wilson's plot: B" in out and "normal probability plot" in out
    assert "with the sigmas of the data alone wR2 would be" in out
    table = out[out.index("held parameters"):].splitlines()
    assert table[3].split()[0] == "C1.occ"
    assert any(line.split()[:1] == ["C1.occ"] for line in table[table.index(
        "refined, one after the other:"):])
    assert (wrong.parent / "a_check.png").stat().st_size > 20000 and wrong.read_bytes() == before
    assert main(["fit-check", str(wrong), "--wilson"]) == 0
    assert "held parameters" not in capsys.readouterr().out
    assert main(["fit-check", str(wrong), "--as-is", "--only", "scale", "-o",
                 str(wrong.parent / "b.png")]) == 0
    assert "none of the 0 parameters" in capsys.readouterr().out
    assert (wrong.parent / "b.png").exists()


def test_command_on_powders(tmp_path, capsys):
    path = salts(tmp_path, neutron=True, free=("*scale", "*b[0-9]*"))
    assert main(["fit-check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "xray: 1250 points" in out and "neutron: 1250 points" in out
    assert main(["fit-check", str(path), "--wilson"]) == 2
    assert "is for crystals" in capsys.readouterr().err


# Errors that are no chance ----------------------------------------------------------------
def simulated(offset=0.0, shrink=1.0, weights=(0.0, 0.0)):
    """A crystal with sigmas that are right but for `shrink`, refined."""
    st = crystal(n=14, U=0.03)
    H = generate(st, 0.65)
    I = st.intensity(H)[0]
    s = np.sqrt(3 * (I + 0.1 * I.mean()) + 4e-4 * I**2)
    I = I + s * np.random.default_rng(5).normal(size=len(I)) + offset * s.mean()
    r = Refinement(copy.deepcopy(st), Reflections.make(H, I, s * shrink), weights=weights)
    result = r.refine(cycles=30)
    Ic = r.calculate()[0]
    return systematic(I, Ic, s * shrink, r._weights(Ic), result.n_parameters), result, r


def test_only_chance_is_left():
    s, result, _ = simulated()
    assert s.gap == pytest.approx(result.goof, rel=1e-9)        # an identity for weights 1/sigma^2
    assert .95 < s.gap < 1.05 and s.share == pytest.approx(0) and abs(s.mean_z) < 2
    assert abs(s.excess_z) < 2


@pytest.mark.parametrize("above, below, excess, z", [
    (3778, 2159, .27, 21.01), (14732, 9004, .24, 37.18),    # Henn et al. (2026), Table 1
    (2390, 2417, -.01, -.39), (2517, 2290, .05, 3.27),      # Henn (2025), Table 2
    (2495, 2332, .03, 2.35)])                               # 163 more of 4827, Henn et al. (2026)
def test_the_published_numbers_of_the_excess(above, below, excess, z):
    zeta = np.r_[np.full(above, .8), np.full(below, -.8)]
    s = systematic(zeta + 5, 0 * zeta + 5, zeta * 0 + 1, zeta * 0 + 1, 0)
    assert s.excess == pytest.approx(excess, abs=.006)
    assert s.excess_z == pytest.approx(z, abs=.006)


def test_the_published_example_of_the_weights():
    """Henn (2025): Io = 50 and -50 with an esd of 10 where nothing is expected, b = 10."""
    r = Refinement(crystal(n=2, U=0.03), Reflections.make(
        np.array([[1, 0, 0], [0, 1, 0]]), np.array([50.0, -50.0]), np.array([10.0, 10.0])),
        weights=(0.0, 10.0))
    r.extra["scale"] = 1.0
    zeta = r.data.I * np.sqrt(r._weights(np.zeros(2)))
    assert zeta == pytest.approx([3.06, -5.00], abs=.005)


def test_an_offset_shows_in_the_mean():
    """As in the simulations of Henn et al. (2026): the sign of the offset, and as much for both;
    the number of differences above the model goes the same way."""
    z = [simulated(v)[0] for v in (-.2, .2)]
    assert z[0].excess < 0 < z[1].excess
    assert z[0].mean_z < -3 and z[1].mean_z > 3 and z[1].mean == pytest.approx(-z[0].mean, rel=.35)


def test_sigmas_that_are_too_small():
    """As in Henn (2025): with a term b that makes up for them the mean falls below the model and
    more than half of the differences are above it; U comes out too large."""
    right, found = simulated()[2], simulated(shrink=.2, weights=(0.0, 3.0))
    s, _, r = found
    assert s.gap > 4 and s.share > .8 and s.mean_z < -2 and s.excess_z > 2

    def U(r):
        return np.mean([np.ravel(a.U)[0] for a in r.structure.atoms])
    assert U(r) > U(right) * 1.01
