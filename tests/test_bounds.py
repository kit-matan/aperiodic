"""Bounds on parameters, and atoms of which only the moment scatters."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.project import relabelled, structure_from
from aperiodic.refine import Refinement
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

GROUP = SuperspaceGroup.from_symbol("P 1 2/c 1")
CELL = Cell(7, 8, 9, 90, 105, 90)


def crystal(occ=.9, U=.012, x=.21):
    return Structure(CELL, GROUP, [Atom("Fe1", "Fe", (.11, .22, .31), .008),
                                   Atom("O1", "O", (x, .4, .12), U, occ)])


def refinement(start, seed=1, **truth):
    st = crystal(**truth)
    H = generate(st, .8)
    I = st.intensity(H)[0]
    sigma = .02 * I + .002 * I.max()
    I = I + sigma * np.random.default_rng(seed).normal(size=len(I))
    return Refinement(crystal(**start), Reflections(H, I, sigma, np.ones(len(H), int)),
                      scale=1.0, fix=["Fe1.occ"])


def test_a_bound_holds():
    """Where the best value is out of reach, the rest settles as if the parameter was fixed at
    the bound."""
    r = refinement({"occ": .8, "U": .01})
    r.bound({"O1.occ": [0, .85]})
    res = r.refine()
    assert res.converged and res.at_bounds == {"O1.occ": pytest.approx(.85, abs=1e-12)}
    assert res.esds["O1.occ"] == 0
    held = refinement({"occ": .85, "U": .01})
    held.fix = ["*.occ"]
    other = held.refine()
    assert res.n_parameters == other.n_parameters
    assert res.wR2 == pytest.approx(other.wR2, rel=1e-6)
    for name, v in other.values.items():
        assert res.values[name] == pytest.approx(v, abs=.02 * other.esds[name] + 1e-12), name


def test_a_bound_out_of_the_way_changes_nothing():
    r, free = refinement({"occ": .7}), refinement({"occ": .7})
    r.bound({"*.occ": [0, 1.1], "*.Uiso": [0, None]})
    a, b = r.refine(), free.refine()
    assert not a.at_bounds and a.values == b.values


def test_a_bound_met_on_the_way_is_left_again():
    """A bad start sends U below zero at first."""
    start = {"occ": .35, "U": .05, "x": .2}
    free, r = refinement(start), refinement(start)
    r.bound({"O1.Uiso": [.0112, .06], "O1.occ": [0, .905], "Fe1.Uiso": [.007, None]})
    met = []
    r.on_cycle = lambda figures: met.append(r.at_bound)
    a, b = r.refine(), free.refine()
    assert any(met) and a.converged and not a.at_bounds
    assert a.wR2 == pytest.approx(b.wR2, rel=1e-6)


def test_what_a_bound_needs():
    r = refinement({"occ": .9})
    for bounds, text in [({"O1.occ": [1, 0]}, "lowest"), ({"O1.occ": 1}, "needs"),
                         ({"O1.occ": [0, .5]}, "not within"), ({"O9.occ": [0, 1]}, "matches no")]:
        with pytest.raises(ValueError, match=text):
            r.bound(bounds)
    assert relabelled({"O1.occ": [0, 1]}, {"O1": "O7"}) == {"O7.occ": [0, 1]}


def test_only_the_moment_scatters():
    """A phase of moments beside one of nuclei gives together what one of both does."""
    doc = {"cell": [5.7, 7.7, 5.5, 90, 90, 90], "radiation": "neutron",
           "symmetry": ["x,y,z,+1", "-x,-y,-z,+1", "x+1/2,-y+1/2,-z+1/2,-1",
                        "-x+1/2,y+1/2,z+1/2,-1"]}
    mn = {"label": "Mn1", "element": "Mn", "x": [0, 0, .5], "U": .004, "ion": "Mn3+",
          "moment": [3.6, .4, -.2]}
    o = {"label": "O1", "element": "O", "x": [.3, .04, .72], "U": .005}
    both = structure_from({**doc, "atoms": [mn, o]})
    alone = structure_from({**doc, "atoms": [{**mn, "nuclear": False}, o]})
    nuclei = structure_from({**doc, "atoms": [
        {k: v for k, v in mn.items() if k not in ("ion", "moment")}, o]})
    oxygen = structure_from({**doc, "atoms": [o]})
    H = generate(both, .5)
    FN, FM = both.structure_factors(H)[:2]
    assert abs(FN).max() > 1 and abs(FM).max() > 1
    assert np.allclose(alone.structure_factors(H)[0], oxygen.structure_factors(H)[0])
    assert np.allclose(alone.structure_factors(H)[1], FM)
    assert np.allclose(nuclei.structure_factors(H)[0], FN)
    with pytest.raises(ValueError, match="needs a moment"):
        structure_from({**doc, "atoms": [{**o, "nuclear": False}]})
