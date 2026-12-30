"""Flack's parameter from the quotients of Friedel opposites, esds that count opposites once, and the
weights that are suggested, on simulated data whose answers are known."""
import json

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.friedel import by_quotients, better_weights, independent, suggested_weights
from aperiodic.project import Project, dump
from aperiodic.refine import Refinement, Twin
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

INVERSION = [(-np.eye(3, dtype=int)).tolist()]


def crystal(symbol="P 21 21 21", radiation="xray"):
    return Structure(Cell(5, 6, 7), SuperspaceGroup.from_symbol(symbol), [
        Atom("S1", "S", [.11, .23, .37], .01), Atom("O1", "O", [.4, .1, .2], .01),
        Atom("C1", "C", [.3, .35, .6], .012)], radiation, .71073)


def measured(share=0., noise=.01, fault=0., seed=1):
    """A crystal with this share of the other hand; `fault` is an error that opposites have in
    common, as those of absorption and extinction mostly are."""
    st, rng = crystal(), np.random.default_rng(seed)
    H = generate(st, .8, 0, friedel=False)
    blank = Reflections.make(H, np.zeros(len(H)), np.ones(len(H)))
    I = Refinement(st, blank, scale=2., twin=Twin(INVERSION, [share])).calculate()[0]
    half = st.group.representative(np.rint(H).astype(int), True)
    common = {tuple(h): rng.normal(1, fault) for h in np.unique(half, axis=0)}
    I = I * [common[tuple(h)] for h in half]
    sigma = noise * I + noise / 10 * I.mean()
    return st, Reflections.make(H, rng.normal(I, sigma), sigma)


@pytest.mark.parametrize("share", [0., .3, 1.])
@pytest.mark.parametrize("fault", [0., .15])
def test_the_share_of_the_other_hand_comes_out(share, fault):
    found = []
    for seed in range(6):
        st, data = measured(share, fault=fault, seed=seed)
        f = by_quotients(Refinement(st, data))
        found.append((f.x - share) / f.esd)
        assert f.esd < .06 and f.pairs > 100
        assert f.verdict() == {0.: "this hand", .3: "a twin of both hands",
                               1.: "the other hand"}[share]
    assert np.sqrt(np.mean(np.square(found))) < 1.8           # the esds are honest, faults or not


def test_a_twin_in_the_model_does_not_change_the_quotients():
    st, data = measured(.3)
    alone = by_quotients(Refinement(st, data, scale=2.))
    r = Refinement(st, data, scale=2., twin=Twin(INVERSION, [.3]))
    twin = by_quotients(r)
    assert abs(alone.x - twin.x) < 1e-12 and r.extra["twin2"] == .3


def test_a_few_wrong_reflections_do_not_matter():
    st, data = measured()
    before = by_quotients(Refinement(st, data, scale=2.))
    general = np.flatnonzero(data.H[:, :3].all(axis=1))
    h = np.rint(data.H[general[::97][:3]]).astype(int)
    assert len(np.unique(st.group.representative(h), axis=0)) == 3
    data.I[general[::97][:3]] *= 1.8
    after = by_quotients(Refinement(st, data, scale=2.))
    assert after.left_out == before.left_out + 3 and abs(after.x - before.x) < before.esd


def test_no_answer_where_there_is_none():
    st, data = measured()
    assert by_quotients(Refinement(crystal("P n m a"), data)) is None
    assert by_quotients(Refinement(crystal(radiation="neutron"), data)) is None
    half = data[np.unique(st.group.representative(np.rint(data.H).astype(int)), axis=0,
                          return_index=True)[1]]
    assert by_quotients(Refinement(st, half)) is None
    other = [np.diag([1, -1, -1]).tolist()]
    assert by_quotients(Refinement(st, data, twin=Twin(other, [.2]))) is None


def test_opposites_count_once_in_the_esds():
    st, data = measured()
    H = {tuple(h) for h in np.rint(data.H[:, :3]).astype(int)}
    ops = [op.R3 for op in st.group.operations]
    orbits = {frozenset(tuple(s * np.array(h) @ R) for R in ops for s in (1, -1)) for h in H}
    assert independent(st.group, data) == len(orbits) < len(data)
    both, once = (Refinement(crystal(), data, esds=e, fix="*.occ").refine() for e in ("all", "laue"))
    n, p = len(data), both.n_parameters
    ratio = np.sqrt((n - p) / (len(orbits) - p))
    assert both.goof == pytest.approx(once.goof) and 1.2 < ratio < 1.5
    for name, esd in both.esds.items():
        assert once.esds[name] == pytest.approx(ratio * esd, rel=1e-4)
    with pytest.raises(ValueError, match="all or laue"):
        Refinement(st, data, esds="half")


@pytest.mark.parametrize("a, b", [(.05, 0.), (.03, .8), (0., .3)])
def test_the_weights_of_simulated_errors_come_back(a, b):
    rng = np.random.default_rng(3)
    Ic = rng.exponential(50, 20000)
    sigma = .02 * Ic + .5
    I = rng.normal(Ic, np.sqrt(sigma**2 + (a * Ic) ** 2 + b * Ic))
    found = suggested_weights(I, sigma, Ic)
    P = (np.maximum(I, 0) + 2 * Ic) / 3
    want, have = (sigma**2 + (x * P) ** 2 + y * P for x, y in ((a, b), found))
    assert abs(np.log(have / want)).max() < .25 and abs(found[0] - a) < .006
    assert suggested_weights(I[:50], sigma[:50], Ic[:50]) is None


def test_what_refine_and_hand_say(tmp_path, capsys):
    st, data = measured(1.)
    np.savetxt(tmp_path / "d.hkl", np.c_[data.H[:, :3], data.I, data.sigma],
               fmt="%d %d %d %.5f %.5f")
    doc = {"cell": [5, 6, 7, 90, 90, 90], "symmetry": "P 21 21 21", "wavelength": .71073,
           "atoms": [{"label": a.label, "element": a.element, "U": float(a.U[0]),
                      "x": [float(v) for v in a.x]} for a in st.atoms],
           "data": {"file": "d.hkl", "format": "hkl", "friedel": False},
           "refine": {"esds": "laue", "fix": ["*.occ"]}}
    dump(doc, tmp_path / "p.yaml")
    assert main(["refine", str(tmp_path / "p.yaml"), "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["data"]["flack"]["verdict"] == "the other hand"
    assert len(said["data"]["suggested_weights"]) == 2
    assert any("other hand" in w for w in said["warnings"])
    assert main(["hand", str(tmp_path / "p.yaml")]) == 0
    assert "quotients of Friedel opposites: 1." in capsys.readouterr().out
    sets = {**doc, "data": [{"name": "a", "file": "d.hkl", "format": "hkl"}]}
    with pytest.raises(ValueError, match="esds"):
        q = Project(sets, tmp_path)
        q.refinement(q.reflections()[0])


def test_the_scale_does_not_change_the_suggested_weights():
    st, data = measured(noise=.03)
    r = Refinement(st, data)
    first = better_weights(r, r.calculate()[0])
    big = Reflections.make(data.H, 100 * data.I, 100 * data.sigma)
    r = Refinement(st, big)
    np.testing.assert_allclose(better_weights(r, r.calculate()[0]), first, atol=2e-3)
