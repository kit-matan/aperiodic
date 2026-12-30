"""Commensurate structures against the ordinary structures they are."""
import numpy as np
import pytest

from aperiodic.cell import Cell
from aperiodic.commensurate import supercell_indices, superstructure
from aperiodic.data import Reflections, generate, merge
from aperiodic.fourier import Map, crystal_amplitudes
from aperiodic.geometry import Geometry
from aperiodic.pattern import InPattern, Pattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.refine import Refinement
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup

U = [.012, .009, .015, .001, .003, -.002]
MONO = Cell(5.1, 6.3, 7.2, 90, 103, 90)


def waves(seed, n, width, size):
    return np.random.default_rng(seed).normal(0, size, (n, 2, width))


def mixed(t0=0.13, q=(1 / 3, 0, .5), radiation="xray", magnetic=False, supercell=None):
    """Every kind of modulation; q has a period of 6 cells."""
    group = SuperspaceGroup(["-x1,x2+1/2,-x3,-x4+1/4", "x1+1/2,x2+1/2,x3,x4"], q, t0, supercell)
    spin = dict(ion="Fe3", moment=[1, .5, -2], moment_mod=waves(5, 2, 3, .8)) if magnetic else {}
    return Structure(MONO, group, [
        Atom("Fe1", "Fe", [.11, .07, .23], U, disp=waves(1, 2, 3, .01), U_mod=waves(2, 1, 6, .001),
             **spin),
        Atom("O1", "O", [.31, .27, .43], U, .8, occ_mod=waves(3, 1, 1, .1)),
        Atom("S1", "S", [.61, .17, .07], U, disp=waves(4, 1, 3, .01), crenel=(.32, .45)),
        Atom("P1", "P", [.71, .57, .37], U, disp=waves(6, 1, 3, .01), U_mod=waves(7, 1, 6, .001),
             crenel=(.8, .37), legendre=True),
        Atom("Na1", "Na", [.41, .77, .67], .02)], radiation, 0.71)


def indices(st, hmax=2):
    N = st.group.period
    n = np.arange(-hmax, hmax + 1)
    m = np.arange(-((N - 1) // 2), N // 2 + 1)
    return np.stack([g.ravel() for g in np.meshgrid(n, n, n, m)], axis=1)


@pytest.mark.parametrize("magnetic", [False, True])
@pytest.mark.parametrize("t0", [0, .125, .13])
@pytest.mark.parametrize("q", [(1 / 3, 0, .5), (.2, 0, -.2), (0, 0, .25)])
def test_same_intensities_as_the_supercell(q, t0, magnetic):
    st = mixed(t0, q, "neutron" if magnetic else "xray", magnetic)
    plain, H = superstructure(st), indices(st)
    N = st.group.period
    assert N == round(plain.cell.volume / st.cell.volume)
    assert all(not a.modulated for a in plain.atoms)
    want = plain.intensity(supercell_indices(st, H))[0]
    got = st.intensity(H)[0] * N**2
    assert np.allclose(got, want, atol=1e-9 * want.max())
    assert got.max() > 0
    # absences and equivalent reflections are those of the supercell
    K = supercell_indices(st, H)
    assert (st.absent(H) == plain.absent(K)).all()
    a = np.unique(st.group.representative(H), axis=0, return_inverse=True)[1].ravel()
    b = np.unique(plain.group.representative(K), axis=0, return_inverse=True)[1].ravel()
    assert len(set(zip(a, b))) == a.max() + 1 == b.max() + 1


def test_the_supercell_against_cctbx():
    """Written out without symmetry, so nothing of the program's own symmetry is trusted."""
    pytest.importorskip("cctbx")
    from cctbx import crystal, miller, xray
    from cctbx.array_family import flex
    st = mixed()
    plain = superstructure(st)
    for a in plain.atoms:
        a.dispersion = (0.0, 0.0)
    for a in st.atoms:
        a.dispersion = (0.0, 0.0)
    cs = crystal.symmetry(plain.cell.parameters, "P 1")
    xs = xray.structure(crystal_symmetry=cs)
    pytest.importorskip("cctbx")
    import cctbx.adptbx as adp
    for a in plain.atoms:
        seen = []
        for op in plain.group.operations:
            p = plain.transform(a, a.get(), op)
            x = p[1:4] % 1
            if any(np.linalg.norm((d := x - y) - np.round(d)) < 1e-6 for y in seen):
                continue
            seen.append(x)
            u = (float(p[4]) if a.isotropic
                 else adp.u_cif_as_u_star(cs.unit_cell(), tuple(map(float, p[4:10]))))
            xs.add_scatterer(xray.scatterer(a.label, site=tuple(x), u=u, occupancy=a.occ,
                                            scattering_type=a.element))
    xs.scattering_type_registry(table="it1992")
    H = generate(st, .45)
    K = supercell_indices(st, H)
    f = miller.set(cs, flex.miller_index([tuple(map(int, k)) for k in K[:, :3]]),
                   anomalous_flag=True).structure_factors_from_scatterers(xs, algorithm="direct")
    want = abs(np.array(f.f_calc().data())) ** 2
    got = st.intensity(H)[0] * st.group.period**2
    assert np.allclose(got, want, rtol=2e-3, atol=2e-4 * want.max())


@pytest.mark.parametrize("magnetic", [False, True])
def test_derivatives(magnetic):
    st = mixed(magnetic=magnetic, radiation="neutron" if magnetic else "xray")
    H = indices(st)[::37]
    p, grad = st.get(), st.intensity(H, True)[1]
    for k, name in enumerate(st.names):
        if name.endswith(("x40", "delta")):
            continue
        step = np.zeros(len(p))
        step[k] = 1e-6
        ahead, behind = [], []
        for out, s in ((ahead, 1), (behind, -1)):
            i = 0
            for a in st.atoms:
                a.set((p + s * step)[i:i + len(a.names)])
                i += len(a.names)
            out.append(st.intensity(H)[0])
        num = (ahead[0] - behind[0]) / 2e-6
        assert np.allclose(num, grad[:, k], atol=2e-5 * max(1, abs(grad[:, k]).max())), name


def test_coinciding_spots_are_one_reflection():
    st = mixed()
    H = indices(st, 1)
    other = H + 0
    other[:, :3] -= st.group.whole_q
    other[:, 3] += st.group.period
    assert np.allclose(st.intensity(H)[0], st.intensity(other)[0], rtol=1e-9, atol=1e-9)
    assert (st.group.canonical(other) == H).all()
    both = Reflections.make(np.vstack([H, other]), np.tile(st.intensity(H)[0] + 1, 2),
                            np.ones(2 * len(H)))
    data, stats = merge(both, st.group, friedel=False)
    alone, _ = merge(both[:len(H)], st.group, friedel=False)
    assert stats["R_int"] < 1e-9 and len(data) == len(alone)
    K = supercell_indices(st, generate(st, .4))
    assert len(np.unique(K, axis=0)) == len(K)


def test_the_geometry_is_that_of_the_supercell():
    st = mixed()
    plain = superstructure(st)
    g, G = Geometry(st), Geometry(plain)
    for i, a in enumerate(st.atoms):
        near = g.neighbours(i, 3.0)
        want = [b.distance[1][0] for k, s in enumerate(plain.atoms)
                if s.label.split("_")[0] == a.label for b in G.neighbours(k, 3.0)]
        got = np.concatenate([b.along[b.present & (b.along <= 3.0)] for b in near])
        assert len(want) and abs(np.subtract.outer(got, want)).min(1).max() < 1e-6
        assert abs(np.subtract.outer(want, got)).min(1).max() < 1e-6


def test_refinement_recovers_the_structure():
    true = mixed()
    H = generate(true, .8)
    I = true.intensity(H)[0] * 1.45**2
    raw = Reflections.make(H, I, .01 * I + .001 * I.mean())
    data, _ = merge(raw, true.group, friedel=False)
    start = mixed()
    rng = np.random.default_rng(0)
    for a in start.atoms:
        a.x += rng.normal(0, .002, 3)
        a.disp += rng.normal(0, .001, a.disp.shape)
    res = Refinement(start, data, scale=1.45, fix=[
        "scale", "P1.U??p*", "P1.?p2"]).refine(cycles=40)     # P1 has only two places
    assert res.converged and res.R1 < 1e-4
    assert np.allclose(start.atoms[0].disp, true.atoms[0].disp, atol=1e-5)
    assert "S1.delta" in res.values and res.esds["S1.delta"] == 0


def test_the_map_is_of_the_supercell():
    st = mixed()
    H = generate(st, .8)
    I = st.intensity(H)[0]
    data, _ = merge(Reflections.make(H, I, np.ones(len(H))), st.group, friedel=False)
    m = Map(st, crystal_amplitudes(Refinement(st, data, scale=1.0)), "observed")
    assert not m.superspace and m.structure.cell.volume > 5.9 * st.cell.volume
    heavy = [p for p in m.peaks(6) if p["atom"].startswith("Fe")]
    assert len(heavy) >= 2 and all(p["distance"] < .03 for p in heavy)


def test_an_irrational_vector_and_a_wrong_supercell_are_refused():
    with pytest.raises(ValueError, match="simple fraction"):
        mixed(q=(.2213, 0, .1))
    with pytest.raises(ValueError, match="supercell needs"):
        mixed(supercell=[[2, 0, 0], [0, 1, 0], [0, 0, 3]])


# Powders ----------------------------------------------------------------------------
def powder(st, radiation, free=(), supercell=None):
    """A pattern of `st`, or of the same crystal as an ordinary one in its supercell."""
    N, axis = 1, [0, 1, 1]
    if supercell is not None:
        N, axis = st.group.period, supercell @ axis
        st = superstructure(st)
    x = np.arange(8, 40, .05)
    pat = Pattern(x, np.ones(len(x)), np.ones(len(x)), 1.54, radiation=radiation, window=20,
                  profile=dict(W=.02, X=.03, Y=.05), background=[3.0], muR=.3,
                  phases={"P": InPattern(2.0 / N**2, axis=axis, r=.8, strain=.004, eta=.4)})
    return PowderRefinement([Phase("P", st)], [pat], list(free))


@pytest.mark.parametrize("radiation, magnetic", [("xray", False), ("neutron", True)])
def test_a_powder_pattern_is_that_of_the_supercell(radiation, magnetic):
    st = mixed(q=(.5, 0, .5), radiation=radiation, magnetic=magnetic)
    a, b = powder(st, radiation), powder(st, radiation, supercell=st.group.supercell)
    y, want = a.calculate()[0], b.calculate()[0]
    assert want.max() > 100 and np.allclose(y, want, atol=1e-7 * want.max())
    satellites = a.peaks[0, "P"].H[:, 3] != 0
    assert satellites.any() and not satellites.all()
    assert a.phases[0].mass() * st.group.period == pytest.approx(b.phases[0].mass(), rel=1e-9)


def test_powder_derivatives_and_q_that_stays():
    st = mixed(q=(.5, 0, .5), radiation="neutron", magnetic=True)
    r = powder(st, "neutron", ["*"])
    C, free = r.constraints()
    assert not any(":q" in name for name in r.names) and "P:beta" in free
    J, p = r.calculate(True)[1] @ C, r.get()
    chosen = [k for k, n in enumerate(free) if n in ("P:a", "P:beta", "P:r", "P:Fe1.y", "P:scale")
              or n.startswith(("P:Fe1.mxs", "P:O1.o", "P:Fe1.xs", "P:S"))]
    assert len(chosen) > 8
    for k in chosen:
        ends = []
        for sign in (1, -1):
            r.set(p + sign * 1e-6 * C[:, k])
            ends.append(r.calculate()[0])
        want = (ends[0] - ends[1]) / 2e-6
        assert abs(J[:, k] - want).max() <= 1e-5 * abs(want).max() + 1e-6, free[k]
    assert np.allclose(st.q, (.5, 0, .5), atol=0)
