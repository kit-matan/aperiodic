"""The compiled loops (rust/) against the NumPy code that does the same without them."""
import struct
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from aperiodic import (area, bigbox, fundamental, images, integrate, kernels, multipole, peaks,
                       scaling)
from aperiodic.cell import Cell
from aperiodic.profile import Howard, profile_matrices, tof_matrices
from aperiodic.stacking import Layer, LayerAtom, Stacked, Step
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_area import pack
from test_integrate import crystal_images, scan_of

pytestmark = pytest.mark.skipif(kernels.loops is None, reason="the loops are not built")
CELL = Cell(5.1, 6.3, 7.7, 81, 103, 95)
U = [.012, .009, .015, .001, .003, -.002]


def flat(v):
    """The arrays in what a function gave."""
    if isinstance(v, (tuple, list)):
        return [a for part in v for a in flat(part)]
    if v is None:
        return []
    return [v.toarray() if sparse.issparse(v) else np.asarray(v)]


@pytest.fixture
def same(monkeypatch):
    """Calls a function with and without the loops, compares, and returns what it gave with them.
    `rtol` counts from the largest number of each array."""
    def check(f, rtol=1e-12):
        fast = f()
        with monkeypatch.context() as m:
            m.setattr(kernels, "loops", None)
            slow = f()
        a, b = flat(fast), flat(slow)
        assert len(a) == len(b) > 0
        for u, v in zip(a, b):
            assert u.shape == v.shape
            if rtol == 0 or u.dtype == bool:
                assert np.array_equal(u, v, equal_nan=u.dtype.kind == "f")
            else:
                size = np.nanmax(abs(v), initial=0) if v.size else 0
                np.testing.assert_allclose(u, v, rtol=0, atol=rtol * size + 1e-300)
        return fast
    return check


# Structure factors -----------------------------------------------------------------------------
def waves(rng, n, width, size):
    return rng.normal(0, size, (n, 2, width))


def structure(kind):
    rng = np.random.default_rng(3)
    if kind == "plain":
        return Structure(CELL, SuperspaceGroup(["x,y,z", "-x,-y,-z"]),
                         [Atom("Fe1", "Fe", [.1, .2, .3], U), Atom("O1", "O", [.4, .1, .7], .01),
                          Atom("Fe2", "Fe", [0, 0, 0], U)], "xray", 1.5406)
    if kind == "two vectors":
        return Structure(CELL, SuperspaceGroup([], [[.31, 0, .1], [.04, .41, .1]]),
                         [Atom("O1", "O", [.13, .27, .41], U, disp=waves(rng, 2, 3, .02),
                               U_mod=waves(rng, 2, 6, .001)),
                          Atom("O2", "O", [.5, .2, .1], .01, crenel=[[.1, .3], [.4, .6]])],
                         "neutron")
    group = SuperspaceGroup(["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"], [[.31, 0, .1]])
    if kind == "waves":
        return Structure(CELL, group, [
            Atom("Fe1", "Fe", [.13, .27, .41], U, disp=waves(rng, 3, 3, .02),
                 U_mod=waves(rng, 2, 6, .001), occ_mod=waves(rng, 1, 1, .1)[..., 0]),
            Atom("O1", "O", [.6, .1, .2], .01, disp=waves(rng, 1, 3, .02)),
            Atom("O2", "O", [.3, .8, .2], .02)], "xray", .71073)
    if kind == "crenels":
        return Structure(CELL, group, [
            Atom("O1", "O", [.13, .27, .41], U, crenel=(.2, .4), disp=waves(rng, 2, 3, .02)),
            Atom("O2", "O", [.6, .1, .2], U, crenel=(.7, .6), legendre=True,
                 disp=waves(rng, 2, 3, .02), U_mod=waves(rng, 1, 6, .001))], "neutron")
    return Structure(CELL, group, [
        Atom("Fe1", "Fe", [.13, .27, .41], .01, ion="Fe3+", moment=[1, 2, -.5],
             moment_mod=waves(rng, 1, 3, 2.), disp=waves(rng, 1, 3, .01)),
        Atom("O1", "O", [.6, .1, .2], .01)], "neutron")


KINDS = ["plain", "waves", "crenels", "two vectors", "moments"]


def indices(st, n=150):
    rng = np.random.default_rng(1)
    d = 3 + st.group.d if st.group.modulated else 3
    H = rng.integers(-6, 7, (n, d))
    H[:, 3:] = rng.integers(-3, 4, (n, d - 3))
    return H


@pytest.mark.parametrize("kind", KINDS)
def test_structure_factors(same, kind):
    st = structure(kind)
    H = indices(st)
    assert all(st._compiled(a) for a in st.atoms)
    F = same(lambda: st.structure_factors(H, True), 1e-11)
    assert abs(F[0]).max() > 1 and (F[1] is not None) == (kind == "moments")
    same(lambda: st.structure_factors(H, True, only=[1]), 1e-11)


@pytest.mark.parametrize("kind", KINDS)
def test_intensities_and_their_slopes(same, kind):
    st = structure(kind)
    H = indices(st)
    by = np.random.default_rng(0).normal(size=(len(st.names), 4))
    by[abs(by) < .5] = 0
    value, _ = same(lambda: st.intensity(H, True), 1e-11)
    same(lambda: st.intensity(H, True, by), 1e-11)
    same(lambda: st.intensity(H))
    F = st.structure_factors(H)
    want = abs(F[0])**2 + (0 if F[1] is None else (abs(F[1])**2).sum(1))
    np.testing.assert_allclose(value, want, atol=1e-12 * want.max())


def test_sums(same):
    rng = np.random.default_rng(0)
    A = sparse.random(80, 30, .2, "csc", random_state=1)
    same(lambda: kernels.times(A, rng.normal(size=1) * 0 + np.arange(30.)))
    X = rng.normal(size=(30, 7))
    same(lambda: kernels.times(A, X))
    same(lambda: kernels.times(A, X.T.copy().T))
    D, w, r = rng.normal(size=(500, 37)), rng.uniform(size=500), rng.normal(size=500)
    same(lambda: kernels.normal_equations(D, w, r))
    K, c = rng.integers(-5, 6, (300, 4)), rng.normal(size=300) + 1j * rng.normal(size=300)
    x = rng.uniform(size=(100, 4))
    same(lambda: kernels.wave_sums(K, c, x))
    same(lambda: kernels.wave_sums(K, c, x, start=[0, 100, 250]))
    same(lambda: kernels.wave_sums(K, c, x, slopes=True))


# Peak shapes -----------------------------------------------------------------------------------
@pytest.mark.parametrize("shl", [0., .03, "howard"])
@pytest.mark.parametrize("skew", [None, [.1, -.2, .05, .02]])
def test_peaks_at_constant_wavelength(same, shl, skew):
    x = np.arange(5, 150, .02)
    at = np.array([6., 20., 20.05, 88., 120., 149.9])
    G, L = np.linspace(.05, .2, 6), np.linspace(0, .15, 6)
    if shl == "howard":
        shl = Howard(.05, 5)
    same(lambda: profile_matrices(x, at + .01, at, G, L, shl, skew=skew))
    same(lambda: profile_matrices(x, at + .01, at, G, L, shl, derivatives=True, skew=skew), 1e-11)


def test_peaks_of_time_of_flight(same):
    x = np.arange(1e3, 3e4, 4.)
    at = np.array([1.5e3, 5e3, 5.01e3, 2e4, 2.9e4])
    a, b = np.array([.5, .1, .05, 1., .02]), np.array([.02, .03, .5, 4., .01])
    G, L = np.array([10, 20, 30, 40, 60.]), np.array([5, 0, 1e-3, 20, 40.])
    same(lambda: tof_matrices(x, at, a, b, G, L), 1e-11)
    same(lambda: tof_matrices(x, at, a, b, G, L, derivatives=True), 1e-10)


# Images ----------------------------------------------------------------------------------------
def test_byte_offset(same):
    rng = np.random.default_rng(0)
    steps = np.r_[rng.integers(-100, 100, 500), rng.integers(-3e4, 3e4, 200),
                  rng.integers(-2**30, 2**30, 50), -128, 127, 128, 32767, -32768, 0]
    values = np.cumsum(steps)
    data = b""
    for v in np.diff(values, prepend=0).tolist():
        if abs(v) < 128:
            data += struct.pack("<b", v)
        elif abs(v) < 2**15:
            data += b"\x80" + struct.pack("<h", v)
        elif abs(v) < 2**31:
            data += b"\x80\x00\x80" + struct.pack("<i", v)
        else:
            data += b"\x80\x00\x80\x00\x00\x00\x80" + struct.pack("<q", v)
    got = same(lambda: images.byte_offset(data, len(values)).astype(np.float32), 0)
    assert np.array_equal(got, values.astype(np.float32))
    with pytest.raises(ValueError, match="too early"):
        images.byte_offset(data[:300], len(values))


@pytest.fixture(scope="module")
def scan():
    return scan_of(crystal_images(count=40)[0])


def test_what_is_done_to_pixels(same, scan):
    stack, valid = integrate._stack(scan, 5, 12)
    valid[:, 100:140, 50:90] = False
    for half, deep in ((7, 0), (9, 2)):
        base, _ = same(lambda: integrate._ground(stack, valid, half, deep, 1., 0.), 1e-6)
    limit = base + 5 * np.sqrt(np.maximum(base, 1))
    at = same(lambda: integrate._above(stack, limit), 0)
    assert 100 < len(np.ravel(at)) < stack.size / 10
    same(lambda: integrate._read(base, at, stack.shape), 1e-6)


def test_where_spots_are(same, scan):
    rng = np.random.default_rng(1)
    x, near = rng.normal(size=(2000, 3)) * .3 / scan.wavelength, rng.uniform(0, len(scan), 2000)
    out = same(lambda: integrate.predict(scan, x, near))
    assert .2 < np.isfinite(out[0]).mean() < 1              # some never meet the sphere
    bent = replace(scan, warp=np.arange(14.).reshape(2, 7) / 2 - 3)
    assert not np.allclose(same(lambda: integrate.predict(bent, x, near))[0], out[0],
                           equal_nan=True)


@pytest.mark.parametrize("two", [False, True])
def test_spots_and_what_they_put_into_pixels(same, scan, two):
    """`two` wavelengths put two images of a spot beside each other."""
    rng = np.random.default_rng(2)
    n, share = 200, np.array([2, 1]) / 3 if two else np.ones(1)
    at = np.c_[rng.uniform(-5, scan.size[0] + 5, (n, 2)), rng.uniform(2, 15, n)]
    at[100:] = at[:100] + rng.normal(size=(100, 3)) * [3, 3, .5]          # they overlap in pairs
    k = np.arange(len(share))
    spots = integrate.Predicted(
        np.zeros((n, 3)), at[:, :1] + .7 * k, at[:, 1:2] + .3 * k, at[:, 2:] + .1 * k,
        np.zeros((n, len(k), 3)), np.ones((n, len(k))),
        rng.uniform(.3, 1, n)[:, None] * np.ones(len(k)), share)
    spots.alone = rng.random(n) < .9
    shape = integrate.Shape.gauss(scan, 1.6, .4)
    shape.tables = shape.tables * (1 + rng.random((9, 1, 1)))
    G = same(lambda: integrate._profiles(scan, spots, shape, 5, 12), 1e-6)
    keep = np.unique(G.indices)
    R = same(lambda: integrate._rows(G, keep), 0)
    counts = R @ rng.uniform(0, 1000, n) + rng.normal(size=len(keep)) * 5
    var = rng.uniform(20, 30, len(keep))
    I, _, _ = same(lambda: integrate._Overlapping(R)(counts, var, True), 1e-9)
    same(lambda: np.array(integrate._pixel_sums(
        R, I, counts, counts - R @ I, .1 * counts, var / 9, .5 * var, var)), 1e-11)
    same(lambda: integrate._shape_block((scan, spots, abs(I), shape, 5, 12, 1., 0., 50.)), 1e-5)


def test_images_to_intensities_without_the_loops(scan, monkeypatch):
    def whole():
        out = integrate.process([scan], tell=lambda s: None)
        return out[2], out[3]
    found, fast = whole()
    monkeypatch.setattr(kernels, "loops", None)
    other, slow = whole()
    np.testing.assert_allclose(found.setting.cell, other.setting.cell, atol=1e-6)
    assert np.array_equal(fast.H, slow.H) and len(fast.H) > 300
    assert (abs(fast.I - slow.I) / slow.sigma).max() < .01


def test_a_scan_without_spots(scan):
    """Beside one that has them, such as a single picture taken by the way."""
    empty = scan_of(np.random.default_rng(0).poisson(4., (3, *scan.size[::-1])).astype(np.uint16))
    _, spots, found, result, *_ = integrate.process([scan, empty], vectors=0, tell=lambda s: None)
    assert len(spots[1]) == 0 and found.share > .8 and set(result.scan) >= {1}


def test_bands():
    rng = np.random.default_rng(0)
    for n, wide in ((60, 3), (60, 40)):
        B = np.triu(rng.normal(size=(n, n)), 0)
        B[np.triu_indices(n, wide + 1)] = 0
        A, b = B.T @ B + n * np.eye(n), rng.normal(size=n)
        np.testing.assert_allclose(integrate._solve_band(sparse.csc_matrix(A), b),
                                   np.linalg.solve(A, b), rtol=1e-10)


# Powders on area detectors ---------------------------------------------------------------------
@pytest.mark.parametrize("more", [{}, dict(tilt_x=12., tilt_y=-30., depth=.4, curve=.3)])
def test_images_in_bins(same, more):
    detector = area.Detector(14., 31., 60., 1., pixel=(.5, .7), size=(90, 70), **more)
    rng = np.random.default_rng(0)
    counts, use = rng.poisson(300, (70, 90)).astype(np.float32), rng.random((70, 90)) > .1
    for bins, turn, part in (((1., .11, 200), (0., 4., 90), None),
                             ((3., .5, 40), (-20., 7., 10), use),
                             ((0., 1., 9), (350., 3., 5), use)):
        for split in (1, 3):
            n, total, square = same(lambda: area.cake(counts, detector, bins, turn, part, split))
            assert n.sum() > 5 and (square.sum() > total.sum())


def test_packed_images(same):
    rng = np.random.default_rng(1)
    for high in (3, 400, 65536):
        counts = rng.integers(0, high, (11, 17))
        assert np.array_equal(same(lambda: area._unpack(pack(counts), 17, 11), 0), counts)
        with pytest.raises(ValueError, match="ends too early"):
            area._unpack(pack(counts)[:60], 17, 11)


# Peaks without a cell --------------------------------------------------------------------------
def test_which_reflection_a_peak_is(same):
    rng = np.random.default_rng(0)
    h = rng.integers(-9, 10, (3000, 3)) + rng.integers(-2, 3, (3000, 1)) * [.31, 0, .12] \
        + rng.normal(0, .02, (3000, 3))
    out, ok = same(lambda: peaks.index(h, [[.31, 0, .12]], (2,)), 0)
    assert ok.mean() > .9 and len(np.unique(out[:, 3])) == 5
    same(lambda: peaks.index(h, np.zeros((0, 3)), ()), 0)
    hit = same(lambda: peaks._touched(h, np.array([[.31, 0, .12], [.62, 0, .24]]), .06), 0)
    assert .2 < hit.mean() < .95


def test_the_climb_to_a_lattice_vector(same):
    rng = np.random.default_rng(0)
    B = np.linalg.inv(np.array([[6.4, 0, 0], [.3, 7.7, 0], [-1.1, .4, 9.1]]))
    x = rng.integers(-5, 6, (400, 3)) @ B.T + rng.normal(0, 1e-3, (400, 3))
    start = np.linalg.inv(B)[rng.integers(0, 3, 60)] + rng.normal(0, .15, (60, 3))
    w = rng.uniform(.5, 1, len(x))
    t, share = same(lambda: peaks._climbed(start, x, w), 1e-9)
    assert (share > .9).sum() > 30


def test_vector_products():
    a, b = np.random.default_rng(0).normal(size=(2, 3))
    np.testing.assert_allclose(images.cross(a, b), np.cross(a, b), rtol=1e-14)


# Crystals of known shape, and free atoms -------------------------------------------------------
@pytest.mark.parametrize("shape", [
    {"faces": [[1, 0, 0, .05], [-1, 0, 0, .04], [0, 1, 0, .06], [0, -1, 0, .05], [0, 0, 1, .03],
               [0, 0, -1, .04], [1, 1, 1, .05]]},
    {"sphere": .05}, {"cylinder": .05, "axis": [0, 0, 1]},
    {"cylinder": .05, "axis": [1, 0, 1], "height": .2}])
def test_transmission(same, shape):
    u, d = np.random.default_rng(0).normal(size=(2, 150, 3))
    u, d = (v / np.linalg.norm(v, axis=1)[:, None] for v in (u, d))
    u[0], d[1] = [0, 0, 1], -u[1]
    A = same(lambda: scaling.transmission(scaling.body(CELL, shape), 14., u, d))
    assert np.ptp(A) > .01 and (A < 1).all() and (A > 0).all()


@pytest.mark.parametrize("symbol", ["H", "Fe", "Xe"])
def test_free_atoms(same, symbol):
    r = np.r_[0, 1e-4, .002, 29.99, 30, 31, np.exp(np.random.default_rng(0).uniform(-7, 3.5, 900))]
    shells = multipole.configuration(symbol)
    same(lambda: multipole.shell_density(symbol, shells, r))
    same(lambda: multipole.shell_density(symbol, {"1s": 1}, r))
    X, at = np.random.default_rng(1).uniform(-4, 4, (2, 300, 3))
    assert same(lambda: multipole.atoms_density(symbol, at[:40], 3., X)).max() > .1


@pytest.mark.parametrize("n", [1, 6, 41])
def test_gauss_rules(same, n):
    points = np.random.default_rng(0).normal(size=(5, 403))
    weights = np.random.default_rng(1).uniform(size=points.shape) ** 3
    points[1] = np.round(points[1])                              # fewer points than the rule has
    points[2] = 1.
    offset, weight = same(lambda: fundamental.gauss_rules(points, weights, n), 1e-9)
    for k in range(min(2 * n, 12)):
        assert np.allclose((offset**k * weight).sum(1),
                           (points**k * weights).sum(1) / weights.sum(1))


@pytest.mark.parametrize("what", ["atoms", "molecules", "swaps"])
def test_walks_of_boxes(same, what):
    """The same random numbers, the same moves: with bonds and angles, curves, Bragg peaks."""
    n = 90

    def walk():
        rng = np.random.default_rng(5)
        x, kind = rng.random((n, 3)), np.arange(n) % 2
        box = bigbox.Box(np.array([[9., 0, 0], [1, 9.5, 0], [-.5, .4, 10]]), x, kind,
                         ["Na", "Cl"], .02)
        data = []
        for name, r in (("F", np.linspace(.8, 12, 70)), ("G", np.linspace(1, box.reach - .1, 60))):
            make = bigbox.reciprocal if name == "F" else bigbox.real
            matrix, rest = make(box, r, "neutron", np.zeros(2))
            y = matrix @ box.histogram().ravel() + rest + .1 * np.sin(3 * r)
            data.append(bigbox.Curve(name, r, y, np.full(len(r), .1), matrix, rest, 1.,
                                     (.5, 2.) if name == "F" else None, name))
        peaks = np.array([[1, 0, 0], [0, 2, 1], [3, 1, -2], [2, 2, 2]])
        X = np.linspace(0, 5, 40)
        shape = sparse.csr_array(np.exp(-(X[:, None] - np.arange(1, 5)) ** 2 / .1))
        data.append(bigbox.Bragg("Bragg", X, shape @ [3., 2, 5, 1], np.full(40, .5), np.zeros(40),
                                 shape, np.ones(4), peaks, np.arange(4), np.ones(4, complex),
                                 np.zeros(4, complex), np.full((2, 4), .3), 1., None))
        pairs = np.stack([np.arange(0, n, 3), np.arange(1, n, 3)], 1)
        far = np.linalg.norm(box.between(*pairs.T), axis=1)
        bonds, angles, swap, share, turn = bigbox.Bonds(), bigbox.Angles(), ((), ()), 0., 0.
        members = [np.array([i]) for i in range(n)]
        if what == "atoms":
            bonds = bigbox.Bonds(pairs, np.array([[0, 99., 2, 1, r] for r in far]))
            angles = bigbox.Angles(np.arange(n).reshape(-1, 3), np.tile([3., -.3], (n // 3, 1)))
        elif what == "molecules":
            members, turn = list(np.arange(n).reshape(-1, 3)), .3
        else:
            swap, share = (np.flatnonzero(kind == 0), np.flatnonzero(kind == 1)), .5
        size = np.full(len(members), .2)
        move = bigbox.Movers(members, size, np.full(len(members), turn), swap, share)
        least = np.array([[.5, .3], [.3, .5]])
        w = bigbox.Walk(box, data, move, least, bonds, angles, np.random.default_rng(8))
        w.fit_scales()
        w.run(600)
        return w

    def state():
        w = walk()
        assert 40 < w.accepted < w.tried == 600
        exact.append((w.box.kind.copy(), w.h.copy(), w.accepted))
        places.append(w.box.x.copy())
        return [w.m, w.costs, w.scale]

    exact, places = [], []
    same(state, 1e-6)
    np.testing.assert_allclose(*places, rtol=0, atol=1e-13)
    for a, b in zip(*exact):
        assert np.array_equal(a, b)


# Stacked layers --------------------------------------------------------------------------------
@pytest.mark.parametrize("kinds", [1, 2, 4])
@pytest.mark.parametrize("count", [1, 2, 7, 64, 200])
def test_columns_of_layers(same, kinds, count):
    rng = np.random.default_rng(kinds)
    layers = [Layer(f"L{k}", [LayerAtom("C1", "C", rng.random(3))]) for k in range(kinds)]
    steps = [Step(a, b, 1 / kinds, rng.random(3)) for a in range(kinds) for b in range(kinds)]
    model = Stacked(Cell(5, 6, 7, 90, 90, 90), layers, steps, "mmm", count)
    T = model._chain(rng.random((3000, 3)) * 5)[0]
    F = rng.normal(size=(3000, 2, kinds)) + 1j * rng.normal(size=(3000, 2, kinds))
    same(lambda: model._sum(T, F))
