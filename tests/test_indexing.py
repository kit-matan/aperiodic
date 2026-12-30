"""Cells from the places of lines that were calculated from a known cell."""
import gemmi
import numpy as np
import pytest

from aperiodic.calibration import spacings
from aperiodic.indexing import absences, fit, index, positions, smaller

WAVE = 1.5406


def lines(cell, group, n=25, zero=0.0, scatter=.003, seed=2):
    d = spacings(cell, group, 1.2)[1][:n]
    x = positions(d, WAVE)
    return np.sort(x + zero + np.random.default_rng(seed).normal(0, scatter, len(x)))


def reduced(cell, centring="P"):
    g = gemmi.GruberVector(gemmi.UnitCell(*cell), centring)
    g.niggli_reduce()
    return g.get_cell().parameters


@pytest.mark.parametrize("cell, group, lattice", [
    ((5.43, 5.43, 5.43, 90, 90, 90), "F d -3 m", "cF"),
    ((4.594, 4.594, 2.959, 90, 90, 90), "P 42/m n m", "tP"),
    ((4.759, 4.759, 12.99, 90, 90, 120), "R -3 c", "hR"),
    ((8.48, 5.40, 6.96, 90, 90, 90), "P n m a", "oP"),
    ((7.72, 8.66, 10.81, 90, 102.98, 90), "P 1 21 1", "mP")])
def test_a_known_cell_comes_first(cell, group, lattice):
    x = lines(cell, group)
    low = {"mP": dict(lattices=("oP", "mP"), trials=.5)}.get(lattice, {})
    found = index(x, WAVE, np.full(len(x), .003), n=min(20, len(x)), **low)
    best = found[0]
    assert best.lattice == lattice and best.M > 20 and best.indexed.all()
    assert reduced(best.cell.parameters, lattice[1]) == pytest.approx(
        reduced(cell, lattice[1]), rel=2e-3)
    # the true symbol is among the groups that forbid none of the lines seen
    names = [n for _, _, seen, some in absences(best, x, WAVE, min(20, len(x))) if not seen
             for n in some]
    want = gemmi.find_spacegroup_by_name(group)
    assert any(gemmi.find_spacegroup_by_name(n).number == want.number for n in names)


def test_a_triclinic_cell():
    cell = (5.61, 6.92, 7.83, 82.4, 75.1, 68.9)
    x = lines(cell, "P -1")
    best = index(x, WAVE, np.full(len(x), .003), lattices=("aP",), trials=.3)[0]
    assert best.M > 20
    assert reduced(best.cell.parameters) == pytest.approx(reduced(cell), rel=2e-3)


@pytest.mark.parametrize("foreign", [33.3, 33.8, 31.0])
def test_a_wrong_zero_and_a_foreign_line(foreign):
    """33.3 is by chance a line of a cell twice as large, which must not come first."""
    x = lines((4.594, 4.594, 2.959, 90, 90, 90), "P 42/m n m", zero=.06)
    x = np.sort(np.r_[x, foreign])
    best = index(x, WAVE, np.full(len(x), .003), zero=True, spare=1, n=12,
                 lattices=("tP", "tI", "cP"))[0]
    assert best.cell.parameters[0] == pytest.approx(4.594, abs=2e-3)
    assert best.cell.parameters[2] == pytest.approx(2.959, abs=2e-3)
    assert best.zero == pytest.approx(.06, abs=.01)
    assert x[~best.indexed].tolist() == [foreign]


@pytest.mark.parametrize("cell, group, larger, lattice", [
    ((4.594, 4.594, 2.959, 90, 90, 90), "P 42/m n m", (4.594, 4.594, 5.918, 90, 90, 90), "tP"),
    ((4.759, 4.759, 12.99, 90, 90, 120), "R -3 c", (4.759, 4.759, 25.98, 90, 90, 120), "hP"),
    ((5.43, 5.43, 5.43, 90, 90, 90), "F d -3 m", (5.43, 5.43, 5.43, 90, 90, 90), "cP"),
    ((5.43, 5.43, 5.43, 90, 90, 90), "F d -3 m", (10.86, 10.86, 10.86, 90, 90, 90), "cP")])
def test_a_cell_that_is_too_large(cell, group, larger, lattice):
    """The indices of the lines tell the cell that they need."""
    x = lines(cell, group, scatter=0)
    a, b, c, *_, gamma = larger
    s = np.sin(np.radians(gamma)) ** 2
    p = {"c": [1 / a**2], "t": [1 / a**2, 1 / c**2], "h": [1 / a**2 / s, 1 / c**2]}[lattice[0]]
    found = fit(np.array(p), x, WAVE, lattice=lattice, n=12)
    assert found.indexed.all()
    best = smaller(found, x, WAVE, n=12)
    centring = gemmi.find_spacegroup_by_name(group).centring_type()
    assert best.lattice[1] == centring
    assert best.cell.parameters == pytest.approx(cell, rel=1e-6)
    assert smaller(best, x, WAVE, n=12) is None
