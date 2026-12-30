"""Sums, averages and differences of patterns and images, and the response of a detector, all made
up here with known answers."""
from dataclasses import replace

import numpy as np
import pytest
from test_area import TILTED, draw, tiff

from aperiodic import area, cake, combine
from aperiodic.__main__ import main
from aperiodic.area import Detector


def bump(x, height=500.0, level=50.0):
    return level + height * np.exp(-0.5 * ((x - 30) / 0.4)**2)


def write(path, x, y, esd=None):
    np.savetxt(path, np.c_[x, y] if esd is None else np.c_[x, y, esd], fmt="%.6g")
    return str(path)


# Numbers --------------------------------------------------------------------------------
def test_sum_average_and_difference():
    rng = np.random.default_rng(1)
    y = rng.poisson(40.0, (3, 5000)).astype(float)
    whole = combine.combine(y, y)
    assert np.allclose(whole.y, y.sum(0)) and np.allclose(whole.variance, y.sum(0))
    mean = combine.combine(y, y, average=True)
    assert np.allclose(mean.y, y.mean(0)) and np.allclose(mean.variance, y.sum(0) / 9)
    less = combine.combine(y[:2], y[:2], times=[1, -0.5])
    assert np.allclose(less.y, y[0] - y[1] / 2) and np.allclose(less.variance, y[0] + y[1] / 4)
    # alike but for chance: S is 1, though each is part of what it is compared with
    assert whole.goof == pytest.approx(np.ones(3), abs=0.04)
    assert whole.ratio == pytest.approx(np.ones(3), abs=0.01)


def test_monitors():
    rng, beam = np.random.default_rng(2), [1000.0, 4000.0, 500.0]
    y = np.array([rng.poisson(0.05 * m, 4000) for m in beam], float)
    found = combine.combine(y, y, monitors=beam, average=True)
    assert np.allclose(found.y, y.sum(0) / 5.5)           # for the beam of the first
    assert found.y.mean() == pytest.approx(50, rel=0.005)
    assert np.sqrt(found.variance.mean()) == pytest.approx(found.y.std(), rel=0.05)
    assert found.goof == pytest.approx(np.ones(3), abs=0.05)
    y[1] *= 1.1
    assert combine.combine(y, y, monitors=beam).goof.max() > 1.3


def test_outliers_and_gaps_are_made_up_for():
    rng = np.random.default_rng(3)
    y = rng.poisson(100.0, (4, 3000)).astype(float)
    y[2, 77], y[0, 500] = 9000, 0
    use = np.ones(y.shape, bool)
    use[:, 9], use[1, 10] = False, False
    found = combine.combine(y, np.maximum(y, 1), use, outliers=6)
    assert (use & ~found.used).sum() == 2 and not found.used[2, 77] and not found.used[0, 500]
    assert found.y[77] == pytest.approx(y[[0, 1, 3], 77].sum() * 4 / 3)
    assert found.variance[77] == pytest.approx(y[[0, 1, 3], 77].sum() * 16 / 9)
    assert np.isnan(found.y[9]) and found.y[10] == pytest.approx(y[[0, 2, 3], 10].sum() * 4 / 3)


def test_median():
    rows = np.array([[3, np.nan, np.nan, 1], [1, 5, np.nan, 2], [2, 7, np.nan, 9], [8, 6, 4, 3.]])
    assert combine._median(rows) == pytest.approx(np.nanmedian(rows, axis=0))
    assert np.isnan(combine._median(np.full((3, 2), np.nan))).all()


def test_what_does_not_go_together():
    y = np.ones((2, 5))
    for more, words in (({"times": [1, 2, 3]}, "3 factors for 2"),
                        ({"times": [1, 2], "average": True}, "do not go with"),
                        ({"outliers": 5}, "three measurements"), ({"monitors": [1]}, "2 monitors"),
                        ({"monitors": [1, 0]}, "above zero")):
        with pytest.raises(ValueError, match=words):
            combine.combine(y, y, **more)


# Patterns -------------------------------------------------------------------------------
def test_points_in_other_places_weigh_as_much():
    """One pattern on points of its own: the scatter and the esds of the average over a window are
    those of the counts in it."""
    rng, sums = np.random.default_rng(4), []
    x = np.arange(0, 40, 0.05)
    for _ in range(200):
        a, b = rng.poisson(100.0, (2, len(x))).astype(float)
        _, y, v, _ = combine.on_points([(x, a, np.sqrt(a)), (x + 0.02, b, np.sqrt(b))])
        found = combine.combine(y, v)
        sums.append((found.y[100:500].sum(), found.variance[100:500].sum()))
    total, variance = np.array(sums).T
    assert total.std() == pytest.approx(np.sqrt(variance.mean()), rel=0.15)


def test_patterns(tmp_path, capsys):
    rng = np.random.default_rng(5)
    x = np.round(np.arange(20, 40, 0.02), 4)
    a, b, empty = (rng.poisson(y) for y in (bump(x), bump(x), bump(x, 0)))
    files = [write(tmp_path / f"{n}.xy", x, y) for n, y in zip("abe", (a, b, empty))]
    out = tmp_path / "s.xye"
    assert main(["combine", *files[:2], "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "a.xy" in text and "NOTE" not in text
    got = np.loadtxt(out)
    assert np.allclose(got[:, 1], a + b) and np.allclose(got[:, 2], np.sqrt(a + b), rtol=1e-4)
    assert "sum of a.xy, b.xy" in out.read_text()
    assert main(["combine", files[0], files[2], "--times", "1", "-1", "--limits", "25", "35", "-o",
                 str(out)]) == 0
    got = np.loadtxt(out)
    assert got[0, 0] == 25 and got[-1, 0] == 35 and got[:, 1].sum() == pytest.approx(
        500 * 0.4 * np.sqrt(2 * np.pi) / 0.02, rel=0.03)
    capsys.readouterr()
    assert main(["combine", files[0], files[2], "-o", str(out)]) == 0
    assert "NOTE: S well above 1" in capsys.readouterr().out


def test_a_pattern_in_parts(tmp_path):
    x = np.round(np.arange(20, 40, 0.02), 4)
    y, first, second = bump(x), x < 31, x > 28
    files = [write(tmp_path / "1.xye", x[first], y[first], np.sqrt(y[first])),
             write(tmp_path / "2.xye", x[second], 3 * y[second], np.sqrt(3 * y[second]))]
    command = ["combine", *files, "--monitors", "1", "3", "-o", str(tmp_path / "all"), "--join"]
    assert main(command) == 2                             # a sum would have steps
    assert main([*command, "--average"]) == 0
    got = np.loadtxt(tmp_path / "all.xye")
    assert np.allclose(got[:, 0], x) and np.allclose(got[:, 1], y, rtol=1e-4)
    both = first & second
    assert np.allclose(got[both, 2]**2, y[both] / 4, rtol=1e-3)     # four times the beam
    assert np.allclose(got[~second, 2]**2, y[~second], rtol=1e-3)


# Images ---------------------------------------------------------------------------------
def test_tiff_there_and_back(tmp_path):
    image = np.random.default_rng(6).normal(size=(31, 47)) * 1e4
    image[3, 5] = np.nan
    combine.write_tiff(tmp_path / "a.tif", image, (0.172, 0.1), "a note")
    got = area.read(tmp_path / "a.tif")
    assert got.pixel == pytest.approx((0.172, 0.1))
    assert not got.use[3, 5] and got.use.sum() == image.size - 1
    assert np.array_equal(got.counts[got.use], image.astype(np.float32)[got.use])
    PIL = pytest.importorskip("PIL.Image")
    other = np.array(PIL.open(tmp_path / "a.tif"))
    assert np.array_equal(other, image.astype(np.float32), equal_nan=True)


SPACINGS = [4.1, 2.9, 2.05, 1.6]


def test_images(tmp_path, capsys):
    """Three images, one with a cosmic ray, and one of the background."""
    files = []
    for k in range(3):
        counts = draw(TILTED, SPACINGS, noise=k + 1)
        if k == 1:
            counts[100:103, 200] = 60000
        tiff(tmp_path / f"{k}.tif", counts)
        files.append(str(tmp_path / f"{k}.tif"))
    true = draw(TILTED, SPACINGS, noise=0)
    common = ["--pixel", "0.4", "-o", str(tmp_path / "s")]
    assert main(["image-combine", *files, "--outliers", "8", *common]) == 0
    text = capsys.readouterr().out
    assert "3 pixels were left out" in text and "(0, 3, 0)" in text
    got = area.read(tmp_path / "s.tif")
    delta = (got.counts - 3 * true) / np.sqrt(3 * true)
    assert abs(delta.mean()) < 0.02 and delta.std() == pytest.approx(1, abs=0.02)
    assert abs(delta[100:103, 200]).max() < 6
    # the esds of the pattern of an average are those of all the counts
    cake.write_detector(tmp_path / "d.yaml", Detector(**TILTED, pixel=(0.4, 0.4), size=(500, 480)))
    assert main(["image-combine", *files, "--outliers", "8", "--average", "--pixel", "0.4", "-o",
                 str(tmp_path / "m")]) == 0
    integrate = ["image-integrate", str(tmp_path / "d.yaml")]
    assert main([*integrate, str(tmp_path / "s.tif"), "-o", str(tmp_path / "ps")]) == 0
    assert main([*integrate, str(tmp_path / "m.tif"), "--noise", str(tmp_path / "m_noise.tif"), "-o",
                 str(tmp_path / "pm")]) == 0
    s, m = (np.loadtxt(tmp_path / f"p{k}.xye") for k in "sm")
    assert np.allclose(s[:, 1], 3 * m[:, 1], rtol=1e-5)
    assert np.allclose(s[:, 2], 3 * m[:, 2], rtol=2e-3)
    assert main(["image-combine", files[0], files[0], "--times", "1", "-1", *common]) == 0
    assert not area.read(tmp_path / "s.tif").counts.any()


def test_response(tmp_path, capsys):
    """A detector whose pixels differ, one eighth of it by a tenth and all at random by 3 %, seen in
    six places."""
    shape = 150, 160
    rng = np.random.default_rng(7)
    true = 1 + 0.03 * rng.normal(size=shape)
    true[:75, :40] *= 1.1
    true[20, 30] = 0
    names, detectors = [], []
    start = Detector(30, 28, 150, 0.4, pixel=(0.4, 0.4), size=(160, 150))
    for k, (x, y) in enumerate([(30, 28), (5, 8), (52, 11), (12, 50), (55, 47), (28, 2)]):
        d = replace(start, x=x, y=y)
        i, j = np.meshgrid((np.arange(160) + 0.5) * 0.4, (np.arange(150) + 0.5) * 0.4)
        tth = d.angles(i, j)[0]
        glass = 9000 * (0.3 + np.exp(-((tth - 9) / 4)**2)) * np.cos(np.radians(tth))**3
        tiff(tmp_path / f"{k}.tif", rng.poisson(glass * true))
        names.append(str(tmp_path / f"{k}.tif"))
        cake.write_detector(tmp_path / f"{k}.yaml", d)
        detectors.append(str(tmp_path / f"{k}.yaml"))
    assert main(["image-response", *names, "--detector", *detectors, "--pixel", "0.4", "-o",
                 str(tmp_path / "r")]) == 0
    text = capsys.readouterr().out
    assert "NOTE" not in text and "cycles" in text
    got = area.read(tmp_path / "r.tif")
    ok = got.use & (true > 0)
    assert ok.mean() > 0.999
    ratio = got.counts[ok] / true[ok]
    assert (ratio / np.median(ratio)).std() < 0.0075
    assert (tmp_path / "r.png").exists()
    # and with it the pattern is what the glass scatters
    miss = []
    for more in ["--response", str(tmp_path / "r.tif")], []:
        assert main(["image-integrate", detectors[1], names[1], "--pixel", "0.4", *more, "-o",
                     str(tmp_path / "p")]) == 0
        x, y, esd = np.loadtxt(tmp_path / "p.xye").T
        rate = y / (0.3 + np.exp(-((x - 9) / 4)**2))
        ok = (x > 2) & (x < 22)
        miss.append((rate[ok] / rate[ok].mean()).std())
    assert miss[0] < 0.004 and miss[1] > 0.02
    assert main(["image-response", names[0], names[0], "--detector", detectors[0], "--pixel", "0.4",
                 "-o", str(tmp_path / "q")]) == 0
    assert "did not move" in capsys.readouterr().out
