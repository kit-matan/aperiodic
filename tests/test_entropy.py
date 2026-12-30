"""Maximum-entropy densities: exact solutions, the condition of the maximum, and real use."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ive

from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.entropy import Entropy, Observed, grid_for, write_baymem
from aperiodic.fourier import Amplitudes, crystal_amplitudes
from aperiodic.refine import Refinement
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup


def crystal(symbol, atoms, cell, radiation="xray", q=None, wave=None):
    group = SuperspaceGroup.from_symbol(symbol) if q is None else SuperspaceGroup(symbol, q=q)
    atoms = [Atom(f"{e}{k}", e, x, U, disp=wave if k == 0 else None)
             for k, (e, x, U) in enumerate(atoms)]
    return Structure(Cell(*cell), group, atoms, radiation, 0.7)


def measured(st, stol, order=0, error=0.02, seed=1):
    H = generate(st, stol, order)
    I = st.intensity(H)[0]
    s = error * I + 0.1 * error * I.mean()
    noise = np.random.default_rng(seed).normal(size=len(I))
    return crystal_amplitudes(Refinement(st, Reflections.make(H, I + s * noise, s), scale=1.))


def test_one_reflection_gives_the_von_mises_distribution():
    """With 1 0 0 alone the answer is exp(a cos 2 pi x), whose coefficients are I_n(a)/I_0(a)."""
    st = crystal("P -1", [("Fe", [0, 0, 0], .03)], (6, 6, 6, 90, 90, 90))
    H, total = np.array([[1, 0, 0, 0]]), 26.0
    F, sigma = 18.0, 0.5
    m = Entropy(st, Amplitudes(H, np.array([F]), abs(st.structure_factors(H)[0]), np.ones(1),
                               np.array([sigma])), step=0.1)
    observed = m.seen.F[0].real
    a = brentq(lambda a: ive(1, a) / ive(0, a) - (observed - sigma) / total, 0, 50)   # chi^2 = 1
    x = np.arange(m.shape_[0]) / m.shape_[0]
    expected = total / 216 * np.exp(a * (np.cos(2 * np.pi * x) - 1)) / ive(0, a)
    assert m.reached and np.allclose(m.rho, expected[:, None, None], rtol=3e-3)
    entropy = np.log(ive(0, a)) + a - a * ive(1, a) / ive(0, a)
    assert m.entropy == pytest.approx(entropy, rel=5e-3)


@pytest.mark.parametrize("symbol, cell", [
    ("P 21/c", (5.1, 6.2, 7.3, 90, 97, 90)), ("P 31 2 1", (5, 5, 6.1, 90, 90, 120)),
    ("I 41/a m d", (4.3, 4.3, 8.7, 90, 90, 90)), ("P 1", (4.6, 5.1, 5.7, 81, 97, 108))])
def test_the_condition_of_the_maximum(symbol, cell):
    st = crystal(symbol, [("Cu", [.12, .27, .08], .012), ("O", [.4, .11, .35], .02)], cell)
    m = Entropy(st, measured(st, 0.45), step=0.2)
    assert m.reached and m.chi2 == pytest.approx(1, abs=.01)
    # all that the multipliers may do: ln p = const + sum over ALL equivalents of (Fo - F)/sigma^2
    p = m.rho / m.rho.sum()
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in m.shape_], indexing="ij"), -1).reshape(-1, 3)
    pick = np.random.default_rng(0).choice(len(x), 200, replace=False)
    pull = (m.seen.F - m.F) / m.seen.sigma**2
    share = np.zeros(len(pick))
    for k in range(len(m.seen.F)):
        rows = m.seen.of == k
        one = np.exp(-2j * np.pi * (x[pick] @ m.seen.K[rows][:, :3].T)) \
            @ m.seen.spread(pull)[rows]
        share += one.real / rows.sum()
    y = np.log(p.ravel()[pick])
    slope, constant = np.polyfit(share, y, 1)
    assert slope > 0 and np.allclose(y, slope * share + constant, atol=2e-2 * np.ptp(y) + 1e-3)
    # the density has the symmetry, holds all electrons, and has the structure factors that it says
    for op in st.group.operations:
        there = (x @ op.R3.T + op.v[:3]) * m.shape_
        assert np.allclose(there, np.round(there))
        moved = m.rho[tuple((np.round(there).astype(int) % m.shape_).T)]
        assert np.allclose(moved, m.rho.ravel(), rtol=1e-6)
    assert m.rho.mean() * st.cell.volume == pytest.approx(37 * len(st.group), rel=1e-3)
    H = m.seen.H[:, :3]
    F = st.cell.volume / len(x) * np.exp(2j * np.pi * (H @ x.T)) @ m.rho.ravel()
    assert np.allclose(F, m.F, atol=1e-3 * abs(F).max())


def test_equivalents_and_friedel_pairs_are_merged_with_their_phases():
    st = crystal("P 31 2 1", [("Si", [.47, .02, .1], .01), ("O", [.4, .27, .21], .02)],
                 (5, 5, 6.1, 90, 90, 120))
    H = generate(st, 0.4)
    every = np.vstack([H @ op.R for op in st.group.operations] + [-H])
    F = abs(st.structure_factors(every)[0])
    ones = np.ones(len(every))
    seen = Observed(st, Amplitudes(every, F, F, ones, ones))
    from aperiodic.fourier import without_dispersion
    assert len(seen.F) == len(H)
    assert np.allclose(seen.F, without_dispersion(st, seen.H), atol=1e-6)
    assert np.allclose(seen.spread(seen.F), without_dispersion(st, seen.K), atol=1e-6)
    assert np.allclose(seen.gather(seen.spread(seen.F)), seen.F)
    assert (1 / seen.sigma**2).sum() == pytest.approx(len(every))


def test_atoms_are_found_without_ripples():
    st = crystal("F m -3 m", [("Na", [0, 0, 0], .02), ("Cl", [.5, .5, .5], .017)],
                 (5.64, 5.64, 5.64, 90, 90, 90))
    A = measured(st, 0.6)
    m = Entropy(st, A)
    assert m.rho.min() > 0
    found = m.peaks(5)
    assert [p["atom"] for p in found] == ["Cl1", "Na0"]
    assert max(p["distance"] for p in found) < 1e-3
    # derivatives of the interpolated density
    x = np.array([[.07, .11, .2, 0]])
    value, g, h = m.at(x, True)
    for k in range(3):
        d = np.eye(4)[k] * 1e-3
        assert g[0, k] == pytest.approx((m.at(x + d) - m.at(x - d))[0] / 2e-3, rel=1e-2)
    # with the model's atoms as the reference nothing is left to say
    same = Entropy(st, A, prior="atoms")
    assert same.reached and same.entropy == pytest.approx(0, abs=1e-3)
    H = generate(st, 0.6)[:12]
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in same.shape_], indexing="ij"), -1).reshape(-1, 3)
    from aperiodic.fourier import without_dispersion
    F = st.cell.volume / len(x) * np.exp(2j * np.pi * (H[:, :3] @ x.T)) @ same.rho.ravel()
    assert np.allclose(F, without_dispersion(st, H), atol=0.05)


def test_negative_scattering_lengths_have_their_own_density(tmp_path):
    st = crystal("P 21/c", [("Ti", [.1, .2, .1], .01), ("O", [.4, .1, .35], .015)],
                 (5.1, 6.2, 7.3, 90, 97, 90), "neutron")
    A = measured(st, 0.6)
    m = Entropy(st, A, step=0.15)
    assert m.reached and [sign for sign, _ in m.channels] == [1, -1]
    assert m.peaks(1)[0]["atom"] == "O1" and m.peaks(1, sign=-1)[0]["atom"] == "Ti0"
    write_baymem(tmp_path / "x.BayMEM", st, A, "titanium", 0.15)
    text = (tmp_path / "x.BayMEM").read_text()
    assert "2channel yes" in text


def test_superspace():
    wave = [[[.012, .0, -.01], [.0, .012, .0]]]
    st = crystal(["-x1,-x2,-x3,-x4"], [("Cu", [.15, .27, .2], .012), ("O", [.6, .1, .7], .02)],
                 (4.1, 4.4, 4.9, 90, 90, 90), q=[0, 0, .29], wave=wave)
    m = Entropy(st, measured(st, 0.45, 1), step=0.25)
    assert m.reached and m.superspace and m.shape_[3] == 16
    x4 = np.linspace(0, 1, 9)[:-1]
    line = m.section(np.array([.15, .27, .2, 0]), np.eye(4)[0], np.eye(4)[3],
                     np.linspace(-.05, .05, 101), x4)
    highest = np.linspace(-.05, .05, 101)[line.argmax(axis=0)]
    assert np.allclose(highest, .012 * np.sin(2 * np.pi * x4), atol=.004)
    assert m.physical(m.shape_, 0.3).shape == tuple(n + 1 for n in m.shape_[:3])


def test_data_that_no_density_can_have():
    st = crystal("P -1", [("Fe", [.1, .2, .3], .01)], (4, 5, 6, 90, 90, 90))
    A = measured(st, 0.4)
    A.Fo[:] *= 2.0                                    # more than all electrons in phase
    m = Entropy(st, A, step=0.3)
    assert not m.reached and m.chi2 > 1 and np.isfinite(m.rho).all()


def test_the_grid_has_the_symmetry():
    st = crystal("P 61 2 2", [("O", [.1, .2, .3], .01)], (5, 5, 13, 90, 90, 120))
    n = grid_for(st, 0.1)
    assert n[0] == n[1] >= 50 and n[2] % 12 == 0 and n[2] >= 130


def test_the_file_for_baymem(tmp_path):
    st = crystal("C 2/c", [("Fe", [.1, .2, .1], .01), ("O", [.4, .1, .35], .015)],
                 (9.1, 6.2, 7.3, 90, 97, 90))
    A = measured(st, 0.3)
    shape, n = write_baymem(tmp_path / "x.BayMEM", st, A, "test", 0.2, weighting=4)
    lines = (tmp_path / "x.BayMEM").read_text().splitlines()
    assert "voxel " + " ".join(map(str, shape)) in lines and "centro yes" in lines
    assert "conweight H4" in lines
    electrons = [v for v in lines if v.startswith("electrons")][0]
    assert float(electrons.split()[1]) == pytest.approx(272, rel=1e-3)
    i, j = lines.index("symmetry"), lines.index("endsymmetry")
    assert j - i - 1 == 4 and lines[i + 1].split() == ["x1", "x2", "x3"]
    i, j = lines.index("centers"), lines.index("endcenters")
    assert [v.split() for v in lines[i + 1:j]] == [["0.500000", "0.500000", "0.000000"]]
    rows = np.array([v.split() for v in lines[lines.index("fbegin") + 1:lines.index("endf")]], float)
    assert len(rows) == n
    from aperiodic.fourier import without_dispersion
    F = without_dispersion(st, np.pad(rows[:, :3], ((0, 0), (0, 1))).astype(int))
    assert np.allclose(rows[:, 3], F.real, atol=5 * rows[:, 5].max()) and abs(rows[:, 4]).max() < .01
    assert max(map(len, lines)) <= 132


def test_uncertainties_of_overlapped_peaks():
    from scipy.sparse import csc_matrix
    from aperiodic.powder import _uncertainty
    x = np.linspace(0, 10, 501)
    centre = np.array([2., 6., 6.001, 8.])
    A = np.exp(-(x[:, None] - centre) ** 2 / .02)
    I, sigma = np.array([10., 5., 5., 7.]), np.full(len(x), .5)
    out = _uncertainty(csc_matrix(A), I, sigma, centre)
    alone = .5 / np.sqrt((A**2).sum(0))
    assert out[0] == pytest.approx(alone[0], rel=1e-2) and out[3] == pytest.approx(alone[3], rel=1e-2)
    # the sum of the two is known, how it is shared out is not
    assert out[1] == pytest.approx(5 / np.sqrt(2), rel=2e-2)
    assert out[1] == pytest.approx(out[2], rel=1e-2)
