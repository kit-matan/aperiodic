"""From detector images to intensities: a crystal whose images are drawn here."""
import sys

import numpy as np
import pytest

from aperiodic import domains, integrate
from aperiodic.__main__ import main
from aperiodic.data import read_free
from aperiodic.images import Scan, turn
from aperiodic.project import Project
from aperiodic.scaling import read_cosines

CELL = 6.4, 7.7, 9.1, 90, 104, 90
Q = np.array([.21, 0, .38])
WAVE, FAR, PIXEL, N = 0.71073, 55.0, 0.2, 440


def basis(cell):
    """Columns a*, b*, c* (1/A), from the direct axes."""
    a, b, c, al, be, ga = cell
    al, be, ga = np.radians([al, be, ga])
    A = np.array([a, 0, 0])
    B = np.array([b * np.cos(ga), b * np.sin(ga), 0])
    x, y = c * np.cos(be), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    return np.linalg.inv(np.array([A, B, [x, y, np.sqrt(c * c - x * x - y * y)]]))


def intensity(H):
    """Any function that has the symmetry 2/m; satellites are weaker."""
    h, k, l, m = H.T
    return 4000 * (1.1 + np.cos(1.7 * h + .9 * l + 2.1 * m) * np.cos(1.3 * k)) \
        * np.where(m == 0, 1, .1)


def crystal_images(seed=0, q=Q, count=100, noise=4.0, part=None, slip=None, mosaic=False):
    """(images, {H: [(i, j, z, counts)]}): the crystal turns about y, the beam runs along z, the
    detector is flat and stands upright. `part` = (R, share) turns it and takes a share of it;
    then the images are what is expected, without the scatter of the counts. `slip(p)` turns the
    crystal by that many degrees about [1 0 0] at the angle p. If `mosaic`, it is made of blocks,
    and its spots are the wider the larger 2 theta."""
    rng = np.random.default_rng(seed)
    U = turn([1, 2, .5], 37.0) if part is None else part[0] @ turn([1, 2, .5], 37.0)
    s0 = np.array([0, 0, 1 / WAVE])
    n = [np.arange(-m, m + 1) for m in (9, 11, 13)]
    H = np.array(np.meshgrid(*n, [-1, 0, 1] if q is not None else [0])).reshape(4, -1).T
    H = H[H.any(axis=1)]
    x = (H[:, :3] + H[:, 3:] * (0 if q is None else q)) @ (U @ basis(CELL)).T
    keep = np.linalg.norm(x, axis=1) < 1 / .8
    H, x = H[keep], x[keep]

    def meets(x):
        # turned about y by p: |x + s0|^2 = |s0|^2, that is 2 z(p) / wave + x^2 = 0
        flat, at = np.hypot(x[..., 0], x[..., 2]), np.arctan2(x[..., 0], x[..., 2])
        return -(x * x).sum(axis=-1) * WAVE / 2 / np.maximum(flat, 1e-9), at
    cos, at = meets(x)
    edge = 10
    images = np.full((count, N + 2 * edge, N + 2 * edge), noise)
    true = {}
    jj, ii = np.mgrid[-4:5, -4:5]
    for sign in (1, -1):
        for k in np.flatnonzero(abs(cos) < 1):
            p, now = np.degrees(sign * np.arccos(cos[k]) - at[k]) % 360, x[k]
            for _ in range(4 if slip and p < count + 5 else 0):
                now = turn([1, 0, 0], slip(p)) @ x[k]
                c, a = meets(now)
                p = np.degrees(sign * np.arccos(np.clip(c, -1, 1)) - a) % 360
            if not 0 < p < count:
                continue
            r = turn([0, 1, 0], p) @ now
            s = r + s0
            if s[2] <= 0:
                continue
            i, j = N / 2 + FAR * s[0] / s[2] / PIXEL, N / 2 - FAR * s[1] / s[2] / PIXEL
            speed = abs(np.cross(s, s0) @ [0, 1, 0]) * WAVE**2      # the Lorentz factor
            if not (-5 < i < N + 5 and -5 < j < N + 5) or speed < .02:
                continue
            cos2 = s[2] * WAVE
            counts = intensity(H[k:k + 1])[0] / speed * (1 + cos2**2) / 2 \
                * (1 if part is None else part[1])
            a, b = int(np.floor(i)), int(np.floor(j))
            spot = np.exp(-((a + ii + .5 - i)**2 + (b + jj + .5 - j)**2) / 2 / 1.1**2)
            a, b = a + edge, b + edge
            true.setdefault(tuple(H[k].tolist()), []).append((i, j, p, counts))
            wide = (np.sqrt(1 - cos2**2) if mosaic else .35) / speed
            z = np.arange(max(int(p - 4 * wide), 0), min(int(p + 4 * wide) + 1, count))
            rocked = np.exp(-(z[:, None] + (np.arange(8) + .5) / 8 - p)**2 / 2 / wide**2)
            share = rocked.mean(axis=1) / wide / np.sqrt(2 * np.pi)
            images[z[0]:z[-1] + 1, b - 4:b + 5, a - 4:a + 5] += \
                counts * share[:, None, None] * spot / 2 / np.pi / 1.1**2
    images = images[:, edge:-edge, edge:-edge]
    if part is not None:
        return images, true
    images = rng.poisson(images)
    return np.minimum(images, 65535).astype(np.uint16), true


def twin_images(R, share, q=None, count=70):
    """Images of a crystal and of a part of it that is turned by R."""
    images = sum(crystal_images(q=q, count=count, noise=2., part=(T, v))[0]
                 for T, v in ((np.eye(3), 1 - share), (R, share)))
    return np.minimum(np.random.default_rng(3).poisson(images), 65535).astype(np.uint16)


def scan_of(images):
    fast, slow = np.array([PIXEL, 0, 0]), np.array([0, -PIXEL, 0])
    one = np.eye(3)
    return Scan("drawn", list(range(len(images))), lambda k: images[k].astype(np.float32), WAVE,
                np.array([0., 0, 1]), np.array([0., 1, 0]), one, one, 0.0, 1.0,
                np.array([0, 0, FAR]) - N / 2 * (fast + slow), fast, slow, (N, N), top=65534, gain=1.0)


@pytest.fixture(scope="module")
def drawn():
    return crystal_images()


def test_images_to_intensities(drawn):
    images, true = drawn
    lines = []
    _, spots, found, result, dmin, shares = integrate.process([scan_of(images)], tell=lines.append)
    assert found.setting.cell == pytest.approx(CELL, abs=.02)
    assert found.setting.system == "m" and found.rule.letter == "P"
    # the vector can be described from any reciprocal lattice point, and with either sign
    q = np.abs((found.setting.q[0] + .5) % 1 - .5)
    assert len(found.setting.q) == 1 and q == pytest.approx(abs(Q), abs=.002)
    assert found.share > .92 and max(found.misfit[:2]) < .2
    assert len(found.setting.parts) == 1 and result.components is None and list(shares) == [1]
    # every spot that was drawn is there once, at its place and with its intensity
    places = np.array([t[:3] for v in true.values() for t in v])
    counts = np.array([t[3] for v in true.values() for t in v])
    m = result.raw[0]
    off = [np.abs(places - [i, j, z]).max(axis=1) for i, j, z in zip(m.i, m.j, m.z)]
    near = np.array([o.argmin() for o in off])
    close = np.array([o.min() for o in off]) < .5
    assert close.mean() > .97 and len(set(near[close])) == close.sum() > .85 * len(places)
    ratio = m.I[close] / counts[near[close]]
    strong = counts[near[close]] > 2000
    assert np.median(ratio[strong]) == pytest.approx(1, abs=.03)
    assert np.std(ratio[strong]) < .06
    pull = (m.I[close] - counts[near[close]]) / m.sigma[close]
    assert .6 < np.quantile(abs(pull), .68) < 1.6


def test_a_crystal_that_slips_and_has_blocks():
    """It turns by half a degree during the scan, and its spots get wider with 2 theta."""
    def slip(p):
        return .5 * np.clip((p - 40) / 30, 0, 1)
    images, true = crystal_images(q=None, slip=slip, mosaic=True)
    scans = [scan_of(images)]
    now, spots, found, result, *_ = integrate.process(scans, vectors=0, tell=lambda s: None)
    drift = integrate.followed(now, spots, found).drift[0][0]
    # what is even in time looks like an axis that is not quite the one in the header
    bent = [v - np.polyval(np.polyfit(drift.nodes, v, 1), drift.nodes)
            for v in (slip(drift.nodes), drift.turns[:, 0])]
    assert np.ptp(bent[0]) > .2 and np.std(bent[1] - bent[0]) < .03
    places = np.array([t[:3] for v in true.values() for t in v])
    counts = np.array([t[3] for v in true.values() for t in v])
    m = result.raw[0]
    off = np.abs(places[None] - np.c_[m.i, m.j, m.z][:, None]) / [1, 1, 2]
    near, close = off.max(axis=2).argmin(axis=1), off.max(axis=2).min(axis=1) < .5
    assert close.mean() > .97 and close.sum() > .8 * len(places)
    ratio, strong = m.I[close] / counts[near[close]], counts[near[close]] > 3000
    assert np.median(ratio[strong]) == pytest.approx(1, abs=.03)
    assert np.std(ratio[strong]) < .02
    # the width in images times the Lorentz factor is sin 2 theta degrees, and nothing else
    across = np.linalg.norm(np.cross(m.s1, now[0].beam), axis=1)
    k = abs(m.lorentz) / m.turn / across
    assert np.std(k) / np.mean(k) < .1


def test_known_cell_and_no_satellites():
    images, true = crystal_images(1, q=None, count=60)
    _, _, found, result, *_ = integrate.process([scan_of(images)], cell=CELL, vectors=0,
                                               tell=lambda s: None)
    assert found.setting.cell == pytest.approx(CELL, abs=.03) and not len(found.setting.q)
    assert result.H.shape[1] == 3
    H, I = integrate.averaged(result.H, result.I, result.sigma)
    # on one scale the equivalents by 2/m agree, wherever they were on the detector
    known = intensity(np.c_[H, 0 * H[:, 0]])
    same = max(np.corrcoef(I, known)[0, 1],
               np.corrcoef(I, intensity(np.c_[H @ np.diag([-1, 1, -1]), 0 * H[:, 0]]))[0, 1])
    assert same > .98


def test_beam_stop_is_left_out(drawn):
    images = drawn[0].copy()
    images[:, 200:240, :220] = 0
    images[::3, 200:240, :220] = 1                       # a little scatters there too
    dark = integrate.shaded(scan_of(images))
    assert dark[205:235, 20:210].mean() > .95 and dark[:180].mean() < .01


def write_smv(folder, images):
    """As ADSC writes them; the axis is not said."""
    for k, image in enumerate(images):
        head = (f"{{\nHEADER_BYTES=  512;\nDIM=2;\nBYTE_ORDER=little_endian;\nTYPE=unsigned_short;\n"
                f"SIZE1={N};\nSIZE2={N};\nPIXEL_SIZE={PIXEL};\nTIME=1.0;\nDISTANCE={FAR};\n"
                f"PHI={k}.0;\nOSC_START={k}.0;\nOSC_RANGE=1.0;\nWAVELENGTH={WAVE};\n"
                f"BEAM_CENTER_X={N / 2 * PIXEL};\nBEAM_CENTER_Y={N / 2 * PIXEL};\nGAIN=1.0;\n}}\f")
        (folder / f"cry_{k + 1:03d}.img").write_bytes(
            head.encode().ljust(512, b" ") + image.astype("<u2").tobytes())


def test_command(drawn, tmp_path, capsys):
    """The command reads the images, finds the axis by itself, and writes what `scale` reads."""
    folder = tmp_path / "images"
    folder.mkdir()
    write_smv(folder, drawn[0][:60])
    out = tmp_path / "cry"
    assert not main(["integrate", str(folder), "-o", str(out)])
    said = capsys.readouterr().out
    assert "60 images" in said and "q1 = " in said
    made = sorted(p.name for p in tmp_path.iterdir() if p.is_file())
    assert made == ["cry.png", "cry.raw.hkl", "cry.yaml"]
    H = read_cosines(out.with_suffix(".raw.hkl"), 4)[0]
    assert len(H) > 1000 and set(H[:, 3]) == {-1, 0, 1}
    # and `scale` goes on from there
    assert not main(["scale", str(out.with_suffix(".yaml"))])
    assert "R_int" in capsys.readouterr().out


# Twins -----------------------------------------------------------------------------------------
def star(axis):
    """A direction of the reciprocal lattice of the crystal that is drawn."""
    v = turn([1, 2, .5], 37.0) @ basis(CELL) @ axis
    return v / np.linalg.norm(v)


def test_a_twin_from_images_to_a_model(tmp_path, capsys):
    """Half a turn about c*: one layer in some falls on one of the other part, others come close.
    Spots of one part and of both have the intensities that were drawn, on one scale."""
    folder = tmp_path / "images"
    folder.mkdir()
    write_smv(folder, twin_images(turn(star([0, 0, 1]), 180.), .35))
    assert not main(["integrate", str(folder), "-o", str(tmp_path / "t"), "--processes", "2"])
    said = capsys.readouterr().out
    assert "the crystal has 2 parts" in said
    # c* and a are at right angles to each other and to b, about which half a turn changes nothing
    assert "degrees about [1 0 0]" in said or "degrees about (0 0 1)" in said
    assert "obey 4 of the 8 rotations" in said or "obey 4 of the 4 rotations" in said
    assert not main(["scale", str(tmp_path / "t.yaml")])
    assert "of 2 domains" in capsys.readouterr().out
    p = Project.load(tmp_path / "t_scaled.yaml")
    assert p.doc["data"]["format"] == "hkl5"
    share, = p.doc["refine"]["twin"]["fractions"]
    assert share == pytest.approx(.35, abs=.01) or share == pytest.approx(.65, abs=.01)
    made = read_free(tmp_path / "t_scaled.hkl", 3, overlapped=True)
    c = made.components
    # which way the axes point is a matter of choice
    fits = []
    for S in (np.eye(3), np.diag([-1, 1, -1])):
        H = np.c_[c.H[:, :3] @ S, 0 * c.H[:, 0]]
        want = np.bincount(c.spot, intensity(H) * np.array([1 - share, share])[c.domain - 1])
        fits.append((np.corrcoef(made.I, want)[0, 1], want))
    fit, want = max(fits, key=lambda t: t[0])
    assert fit > .995
    several = np.bincount(c.spot) == 2
    assert several.sum() > 100 and (~several).sum() > 500
    ratio = made.I / want
    sure = want > 1000
    assert np.median(ratio[sure & several]) == pytest.approx(np.median(ratio[sure & ~several]), rel=.02)


def test_one_domain_is_measured_if_no_more_are_wanted():
    images = twin_images(turn(star([0, 0, 1]), 180.), .35, count=40)
    *_, found, result, _, shares = integrate.process([scan_of(images)], cell=CELL, vectors=0,
                                                     tell=lambda s: None, parts=1)
    assert len(found.setting.parts) == 1 and result.components is None and len(shares) == 1


@pytest.mark.parametrize("axis, degrees, share", [([0, 0, 1], 180, .4), ([1, 1, 0], 23, .3)])
def test_another_part_is_found_among_the_spots_left_over(axis, degrees, share):
    rng = np.random.default_rng(1)
    UB = turn([1, 2, .5], 37.0) @ basis(CELL)
    n = np.array(np.meshgrid(*[np.arange(-7, 8)] * 3)).reshape(3, -1).T
    n = n[n.any(axis=1)]
    R = turn(star(axis), degrees)
    x = n @ (R @ UB).T
    x = x[(np.linalg.norm(x, axis=1) < .8) & (rng.random(len(n)) < share)]
    stray = rng.uniform(-.5, .5, (len(x) // 4, 3))
    x = np.r_[x + rng.normal(0, 3e-4, x.shape), stray]

    def every(h):
        return np.ones(len(h), bool)
    S, ok = domains.further(x, rng.random(len(x)), UB, every, [np.eye(3)])
    assert domains.apart(S, R, domains.symmetries(UB)) < .1
    assert ok[:-len(stray)].mean() > .99 and ok[-len(stray):].mean() < .1
    # what lies anywhere is no crystal
    assert domains.further(rng.uniform(-.5, .5, (300, 3)), rng.random(300), UB, every,
                           [np.eye(3)]) is None


def test_satellites_are_no_part_of_a_twin():
    """With a short q they lie near the points of a lattice turned by a degree to either side."""
    rng = np.random.default_rng(1)
    UB = basis(CELL)
    n = np.array(np.meshgrid(*[np.arange(-7, 8)] * 3)).reshape(3, -1).T
    x = np.concatenate([(n + [0, 0, m * .1127]) @ UB.T for m in (-1, 1)])
    x = x[np.linalg.norm(x, axis=1) < .8]
    x += rng.normal(0, 3e-4, x.shape)
    assert domains.further(x, rng.random(len(x)), UB, lambda h: np.ones(len(h), bool),
                           [np.eye(3)]) is None


@pytest.mark.parametrize("ratio, share, given", [
    (1.006, .2, True), (1.006, .2, False), (1.01, .11, True), (1.01, .11, False)])
def test_a_second_part_is_no_second_vector(monkeypatch, ratio, share, given):
    """With b near c times the square root of 3, a turn by 60 degrees about a puts half of the
    lattice points on others and the rest near (0 1/2 1/2) or a sixth, where they pass for
    satellites of another vector. The given cell also has to be found in the lattice of all."""
    cell = 7.3, 6.1 * 3**.5 * ratio, 6.1, 90, 90, 90
    monkeypatch.setitem(globals(), "CELL", cell)
    monkeypatch.setitem(globals(), "intensity", lambda H: 4000 * np.where(H[:, 3] == 0, 1, .3) * (
        1.1 + np.cos(1.7 * H[:, 0]) * np.cos(1.3 * H[:, 1])
        * np.cos(.9 * H[:, 2] + 2 * abs(H[:, 3]))))
    law = turn(star([1, 0, 0]), 60.)
    drawn = sum(crystal_images(part=(R, w), noise=2., count=60, q=np.array([0, .3135, 0]))[0]
                for R, w in ((np.eye(3), 1 - share), (law, share)))
    scans = [scan_of(np.random.default_rng(3).poisson(drawn).astype(np.uint16))]
    _, found = integrate.orient(scans, [integrate.find_spots(s) for s in scans],
                                cell if given else None)
    order = [1, 2, 0] if given else [0, 1, 2]
    assert found.setting.cell[:3] == pytest.approx(np.sort(cell[:3])[order], abs=.02)
    assert len(found.setting.parts) == 2 and found.share > .92
    q, = found.setting.q
    assert np.sort(abs(q)) == pytest.approx([0, 0, .3135], abs=.002)
    turned = domains.apart(found.setting.parts[1], np.eye(3), domains.symmetries(found.setting.UB))
    assert turned == pytest.approx(60, abs=1)


def test_the_law_is_described_by_an_axis():
    UB = basis(CELL)
    assert len(domains.symmetries(UB)) == 2                 # those of 2/m that are rotations
    R = turn(UB[:, 0] / np.linalg.norm(UB[:, 0]), 180.)
    # with the axis b of the crystal it is also half a turn about [0 0 1], which is as short
    S, words = domains.simplest(R @ domains.symmetries(UB)[1], UB)
    assert "180.00 degrees about" in words and ("(1 0 0)" in words or "[0 0 1]" in words)
    assert domains.apart(S, R, domains.symmetries(UB)) < 1e-6
    v = np.linalg.inv(UB).T @ [0, 1, 0]
    assert domains.simplest(turn(v / np.linalg.norm(v), 12.), UB)[1] == "12.00 degrees about [0 1 0]"


def test_the_overlap_of_two_spots():
    """The cosine between two profiles, which is how far a fit confuses them."""
    wide, deep = 1.3, np.array([.8, 1.1])
    di, dj, dz = 1.1, -.7, .9
    pairs, share = domains.overlaps(np.array([20, 20 + di]), np.array([30, 30 + dj]),
                                    np.array([5, 5 + dz]), np.array([0, 1]), wide, deep)
    t = np.arange(-15, 15, .01)

    def common(a, b, s, r):
        g = [np.exp(-(t - m)**2 / 2 / w**2) / w / np.sqrt(2 * np.pi) for m, w in ((a, s), (b, r))]
        return (g[0] * g[1]).sum() / np.sqrt((g[0]**2).sum() * (g[1]**2).sum())
    want = common(0, di, wide, wide) * common(0, dj, wide, wide) * common(0, dz, *deep)
    assert pairs.tolist() == [[0, 1]] and share[0] == pytest.approx(want, rel=1e-6)
    # spots of one part are not compared
    assert not len(domains.overlaps(np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2, int),
                                    wide, deep)[0])


def test_a_spot_that_nobody_predicted_does_not_spoil_the_rocking_curve():
    """Something bright beside a few spots appears in the foot of the curve; the summit stays."""
    shape = integrate.Shape.gauss(scan_of(np.zeros((3, N, N), np.uint16)), 1.2, .1)
    m, n = len(shape.angle) - 1, shape.tables.shape[1]
    good = np.diff(shape.come)
    M = np.eye(m)
    s = good.copy()
    s[2:4] = 1.5 * good.max()
    one = [np.eye(n * n)] * 9
    from scipy import sparse
    sums = [([sparse.csr_matrix(v) for v in one], shape.tables.reshape(9, -1), M, s)]
    new = integrate.new_shape(shape, sums)
    assert new.width[1] == pytest.approx(shape.width[1], rel=.1)
    # no share is negative, whatever the counts say
    s = good.copy()
    s[-8:] = -.1 * good.max()
    new = integrate.new_shape(shape, [(sums[0][0], sums[0][1], M, s)])
    assert np.diff(new.come).min() >= 0 and new.come[-1] == pytest.approx(1)


# A cell that is nearly of higher symmetry ----------------------------------------------------
NEARLY = 7.3, 6.1, 6.1 * 3**.5 * .99, 90, 90.18, 90


def three_parts(monkeypatch, shares, satellites=.3, dose=1.0, count=60):
    """Drawn: a monoclinic crystal whose b, c net is nearly hexagonal, and parts of it turned by
    120 degrees about a*, with satellites along b, `satellites` times as strong as the main
    reflections."""
    monkeypatch.setattr(sys.modules[__name__], "CELL", NEARLY)
    monkeypatch.setattr(sys.modules[__name__], "intensity", lambda H: 4000 * np.where(
        H[:, 3] == 0, 1, satellites) * (1.1 + np.cos(1.7 * H[:, 0]) * np.cos(1.3 * H[:, 1])
                                        * np.cos(.9 * H[:, 2] + 2 * abs(H[:, 3]))))
    images = dose * sum(crystal_images(part=(turn(star([1, 0, 0]), a), w), noise=2., count=count,
                                       q=np.array([0, .3129, 0]))[0]
                        for a, w in zip((0, 120., -120.), shares) if w)
    scans = [scan_of(np.random.default_rng(3).poisson(images).astype(np.uint16))]
    return scans, [integrate.find_spots(s) for s in scans]


@pytest.mark.parametrize("given", [True, False])
def test_three_parts_and_one_vector(monkeypatch, given):
    """The satellites of the smaller parts are no second vector, beta is not 90, and the law is
    the one that was drawn, not one that a cell with beta = 90 would allow as well."""
    scans, spots = three_parts(monkeypatch, (.8, .13, .07))
    _, found = integrate.orient(scans, spots, NEARLY if given else None)
    s = found.setting
    assert len(s.q) == 1 and len(s.parts) == 3 and found.share > .95
    lengths = sorted(s.cell[:3])
    assert lengths == pytest.approx(sorted(NEARLY[:3]), rel=1e-3)
    assert max(abs(s.cell[3:] - 90)) == pytest.approx(.18, abs=.03)
    assert np.sort(abs(s.q[0]))[-1] == pytest.approx(.3129, abs=1e-3)
    ways = domains.symmetries(s.UB)
    turned = [domains.apart(part, np.eye(3), ways) for part in s.parts[1:]]
    assert turned == pytest.approx([120, 120], abs=.5)      # 60 would do as well if beta were 90
    assert found.misfit.max() < .06


@pytest.mark.parametrize("seed", range(4))
def test_a_given_vector_in_a_cell_near_ninety(monkeypatch, seed):
    """q of no symmetry belongs to one choice of the axes; a lattice that is nearly orthogonal
    fits in four, and only one of them has the satellites where they are. Cell and q come out
    right within their esds."""
    q = np.array([.05, .3129, .11])
    monkeypatch.setattr(sys.modules[__name__], "CELL", (7.3, 6.1, 10.46, 90, 91.2, 90))
    images = .4 * crystal_images(noise=2., count=60, q=q)[0]
    scans = [scan_of(np.random.default_rng(seed).poisson(images).astype(np.uint16))]
    _, f = integrate.orient(scans, [integrate.find_spots(s) for s in scans], CELL, q=q)
    assert f.share > .9 and f.setting.q[0] == pytest.approx(q, abs=2e-3)
    free = [0, 1, 2, 4]
    pulls = np.r_[(f.setting.cell - CELL)[free] / f.cell_esd[free],
                  (f.setting.q[0] - q) / f.q_esd[0]]
    assert (f.cell_esd[[3, 5]] == 0).all() and (f.cell_esd[free] > 1e-5).all()
    assert np.sqrt((pulls**2).mean()) < 2.5 and abs(pulls).max() < 5


# A cell and vectors that are found, not given ------------------------------------------------
def test_strong_satellites_near_a_third_make_no_longer_cell(monkeypatch):
    """Satellites at 0.3129 b* that are as strong as the main reflections fit a cell with three
    times b nearly; the cell that was drawn and its vector are found all the same."""
    scans, spots = three_parts(monkeypatch, (1, 0, 0), satellites=1.0)
    _, found = integrate.orient(scans, spots)
    s = found.setting
    assert sorted(s.cell[:3]) == pytest.approx(sorted(NEARLY[:3]), rel=1e-3)
    assert len(s.q) == 1 and np.sort(abs(s.q[0]))[-1] == pytest.approx(.3129, abs=1e-3)
    assert found.share > .95 and not found.lines


@pytest.mark.parametrize("q, limits, rule", [
    ([[0, .5, .5]], [2], None), ([[1 / 3, 0, 0]], [3], None), ([[0, .3129, 0]], [2], None),
    ([[0, .3129, 0], [0, .5, .5]], [2, 2], None), ([[1, 0, 0]], [1], [.5, .5, 0, 0]),
    ([[1, 0, 0]], [1], [.5, .5, 0, .5]), ([[.5, .5, 0]], [2], [.5, .5, 0, .5])])
def test_orders_that_lie_on_each_other_are_counted_once(q, limits, rule):
    """The orders that `distinct` keeps have every place of the satellites, and each once: all
    indices of a block are laid out and the places compared."""
    from aperiodic import peaks
    q = np.array(q, float)
    allowed = None if rule is None else integrate.Rule("C", np.array([rule]))
    g = np.array(np.meshgrid(*[np.arange(-6, 7)] * 3)).reshape(3, -1).T

    def places(orders):
        H = np.concatenate([np.c_[g, np.tile(m, (len(g), 1))] for m in orders]).astype(int)
        if allowed is not None:
            H = H[allowed(H)]
        x = np.round((H[:, :3] + H[:, 3:] @ q) * 1000).astype(int)
        return x[(abs(x) <= 2000).all(axis=1)]      # far from the edge of the block
    every = [np.array(m) * sign for m in peaks.orders(limits) for sign in (1, -1)]
    kept = peaks.distinct(q, limits, allowed)
    once = places(kept)
    assert kept[0] == (0,) * len(q)
    assert len(np.unique(once, axis=0)) == len(once)
    assert {tuple(v) for v in once} == {tuple(v) for v in places(every)}


def test_half_a_vector_takes_nothing_from_the_main_reflections(monkeypatch):
    """With a second vector (0 1/2 1/2) twice its satellite is a main reflection, and m = -1 is
    m = 1 of another: each spot is measured once, and the main reflections and the satellites of
    the first vector are what they are without it."""
    scans, spots = three_parts(monkeypatch, (1, 0, 0))
    q = [0, .3129, 0]
    out = {}
    for name, vectors in (("one", [q]), ("two", [q, [0, .5, .5]])):
        *_, found, result, _, _ = integrate.process(list(scans), cell=NEARLY, q=vectors, order=2,
                                                    dmin=1.0, parts=1, tell=lambda s: None)
        out[name] = result
        assert found.setting.q[0] == pytest.approx(q, abs=2e-3)
    two = out["two"]
    orders = {tuple(m) for m in two.H[:, 3:].tolist()}
    assert {(0, 0), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, -1)} <= orders
    assert not orders & {(0, -1), (0, 2), (0, -2), (1, -1), (-1, 1), (1, 2), (2, 2)}
    x = two.I / two.sigma
    main = ~two.H[:, 3:].any(axis=1)
    assert x[main].mean() > 20 and x[main].mean() > 2 * x[~main].mean()
    for m in (0, 1):                                    # the same intensities as with one vector
        a = {(*h[:3], h[3]): v for h, v, s in zip(out["one"].H.tolist(), out["one"].I,
                                                  out["one"].scan) if abs(h[3]) == m}
        pairs = np.array([(a[(*h[:3], h[3])], v) for h, v in zip(two.H.tolist(), two.I)
                          if h[4] == 0 and (*h[:3], h[3]) in a])
        assert len(pairs) > 100
        assert np.median(pairs[:, 1] / np.maximum(pairs[:, 0], 1)) == pytest.approx(1, abs=.03)


@pytest.mark.parametrize("given", [True, False])
def test_a_faint_part_is_no_second_vector(monkeypatch, given):
    """Parts of 9 and 5 % on weak images. Half of the spots of such a part lie at half a lattice
    vector of the first, and too few of them are bright for the search that tries every
    direction: the part is found among the rotations of the lattice that has these points too,
    and no second vector is left."""
    scans, spots = three_parts(monkeypatch, (.86, .09, .05), satellites=.6, dose=.3)
    _, found = integrate.orient(scans, spots, NEARLY if given else None)
    s = found.setting
    assert len(s.parts) == 3 and len(s.q) == 1 and found.limits == [1] and not found.lines
    assert sorted(s.cell[:3]) == pytest.approx(sorted(NEARLY[:3]), rel=2e-3)
    assert np.sort(abs(s.q[0]))[-1] == pytest.approx(.3129, abs=2e-3)
    # the two are turned by 120 degrees against the first and against each other (without the
    # cell beta comes out as 90 on these weak images, and then 60 degrees are the same)
    ways = domains.symmetries(s.UB)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert min(abs(domains.apart(s.parts[a], s.parts[b], ways) - v) for v in (60, 120)) < .7


def test_a_part_on_the_lattice_with_halves():
    """`domains.through` against a rotation that was drawn: twelve points of a lattice turned by
    119.4 degrees about a*, among 400 points at random, are enough; points at random alone give
    nothing, and neither does a turn that is known already."""
    rng = np.random.default_rng(5)
    UB = integrate.b_matrix(NEARLY)
    R = turn(UB[:, 0] / np.linalg.norm(UB[:, 0]), 119.4)
    grid = np.array(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij")).reshape(3, -1).T
    grid = grid[grid.any(axis=1)]
    own = grid[rng.choice(len(grid), 12, False)] @ UB.T @ R.T
    own += rng.normal(0, .0008, own.shape)
    noise = rng.uniform(-.8, .8, (400, 3))
    x = np.r_[own, noise]
    I = np.r_[np.full(12, 50.), rng.uniform(5, 100, 400)]
    finer = integrate._with(UB, [[0, .5, .5]])
    everything = lambda h: np.ones(len(h), bool)
    out = domains.through(x, I, UB, [finer], everything, np.eye(3)[None])
    assert out is not None and out[1][:12].all()
    # beta is 90.18: half a turn about a more is a lattice that twelve points do not tell apart
    assert domains.apart(out[0], R, domains.symmetries(UB, .01)) < .3
    assert domains.through(noise, I[12:], UB, [finer], everything, np.eye(3)[None]) is None
    assert domains.through(x, I, UB, [finer], everything, np.array([np.eye(3), R])) is None


def test_a_vector_that_is_a_half_within_its_error():
    """A vector that was found is (0 1/2 1/2) only within its error: twice it is still counted
    as the main reflection it falls on, and m = -1 as m = 1, as for the exact half."""
    from aperiodic import peaks
    exact = peaks.distinct(np.array([[0, .3129, 0], [0, .5, .5]]), [1, 3])
    found = peaks.distinct(np.array([[0, .3129, 0], [-.004, .5, .497]]), [1, 3])
    assert found == exact
    assert not {(0, 2), (0, -2), (0, -1), (0, 3), (1, 2)} & set(exact)
    assert {(0, 0), (1, 0), (-1, 0), (0, 1), (1, 1), (-1, -1)} <= set(exact)
    # a vector well away from a half keeps all its orders
    assert len(peaks.distinct(np.array([[0, .3129, 0], [0, .46, .5]]), [1, 2])) == 15


def test_a_twin_with_strong_satellites_and_no_cell(monkeypatch):
    """Parts of 25 and 15 %, satellites 0.6 of the main reflections, nothing given: the cell
    is not the one three times as long that the satellites of all parts bend to fit. (With
    other cells and more images this still goes wrong, and then it is said: see the checks.)"""
    scans, spots = three_parts(monkeypatch, (.6, .25, .15), satellites=.6, count=25)
    _, found = integrate.orient(scans, spots)
    s = found.setting
    assert sorted(s.cell[:3]) == pytest.approx(sorted(NEARLY[:3]), rel=2e-3)
    assert len(s.q) == 1 and np.sort(abs(s.q[0]))[-1] == pytest.approx(.3129, abs=2e-3)
    assert len(s.parts) == 3 and found.share > .95 and not found.lines


def test_symmetry_from_the_large_parts_of_a_twin():
    """Drawn: intensities that obey 2/m, measured on a part of 85 % for seven reflections in
    ten and on a part of 5 % for all, there off by a factor that scatters, as what a neighbour
    leaks into a small part. The small part has no say: 2/m is found, and the rotations that
    were not drawn are not."""
    from types import SimpleNamespace
    from aperiodic.data import Components
    rng = np.random.default_rng(2)
    H = np.array(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij")).reshape(3, -1).T
    H = H[H.any(axis=1)]
    drawn = 1000 * (1.2 + np.cos(1.1 * H[:, 0] + .7 * H[:, 2]) * np.cos(.9 * H[:, 1]))
    large = rng.random(len(H)) < .7
    I = np.r_[.85 * drawn[large] * rng.normal(1, .03, large.sum()),
              .05 * drawn * np.exp(rng.normal(0, .7, len(H)))]
    made = Components(np.arange(len(I)), np.r_[np.ones(large.sum(), int), np.full(len(H), 2)],
                      np.r_[H[large], H])
    result = integrate.Integrated(made.H, I, np.sqrt(I), *[None] * 4, made, *[None] * 3)
    found = SimpleNamespace(setting=SimpleNamespace(cell=np.array([7.3, 6.1, 10.2, 90, 90, 90.]),
                                                    q=np.zeros((0, 3))),
                            rule=SimpleNamespace(vectors=[]))
    operations, lines = integrate.symmetry_of(found, result, (.85, .05))
    assert {v.replace(",+1", "") for v in operations} == {
        "x1,x2,x3", "-x1,-x2,-x3", "-x1,x2,-x3", "x1,-x2,x3"}
    told = {line.split()[0]: line for line in lines[1:]}
    assert "not obeyed" not in told["-x,y,-z"] and float(told["-x,y,-z"].split()[2]) < .06
    assert "not obeyed" in told["-x,-y,z"] and "not obeyed" in told["x,-y,-z"]
    assert "part 1:" in lines[-1] and "too small" in lines[-1]
    # the table of what was measured says how strong each part is by itself
    result.H = made.H
    table = integrate.summary(result, [])
    ratio = [float(line.split()[-1]) for line in table if line.startswith("  part")]
    assert len(ratio) == 2 and ratio[0] > 3 * ratio[1]
    assert ratio[1] < float(table[1].split()[-1]) < ratio[0]
    # parts of like size both count: the same intensities, drawn without the scatter
    I = np.r_[.6 * drawn[large], .4 * drawn] * rng.normal(1, .03, len(I))
    result = integrate.Integrated(made.H, I, np.sqrt(I), *[None] * 4, made, *[None] * 3)
    again, lines = integrate.symmetry_of(found, result, (.6, .4))
    assert set(again) == set(operations) and "too small" not in lines[-1]


def test_doubts_about_what_was_found():
    """Vectors near a half, and more than one, are named; main reflections that are weaker than
    the satellites too, and without intensity they are an error."""
    assert integrate._doubts(np.array([[0, .3129, 0]])) == []
    assert "q2 is close to half" in integrate._doubts(np.array([[0, .3129, 0], [0, .5, .477]]))[0]
    assert integrate._doubts(np.array([[0, .31, 0], [.2, 0, .13]]))[0].startswith("2 modulation")
    H = np.c_[np.zeros((40, 3), int), np.repeat([0, 1], 20)]
    sigma = np.ones(40)

    def result(main, satellites):
        return integrate.Integrated(H, np.repeat([main, satellites], 20).astype(float), sigma,
                                    *[None] * 8)
    assert integrate.weak_main_reflections(result(30, 8)) == []
    assert "weaker than the satellites" in integrate.weak_main_reflections(result(6, 8))[0]
    for satellites in (8, .6):                          # however weak the satellites are
        with pytest.raises(ValueError, match="main reflections have no intensity"):
            integrate.weak_main_reflections(result(.2, satellites))
    assert integrate.weak_main_reflections(result(.6, .2)) == []    # weak images, no more
    # a crystal without satellites has nothing to compare
    plain = integrate.Integrated(H[:, :3], sigma, sigma, *[None] * 8)
    assert integrate.weak_main_reflections(plain) == []

