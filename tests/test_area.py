"""Powders on area detectors: geometry, calibration, integration, strain, and their commands."""
import math
import os
import struct
import threading
import time
import zlib

import numpy as np
import pytest
import yaml
from scipy.integrate import quad

from aperiodic import area, area_commands, cake, strain
from aperiodic.area import Detector, Image
from aperiodic.__main__ import main
from aperiodic.project import Project

LAB6 = 4.156826
TILTED = dict(x=98.3, y=91.7, distance=250.0, wavelength=.4, tilt_x=3.0, tilt_y=-5.0)
SHAPE = 480, 500                                    # rows, columns
PIXEL = .4


def places(x, y, distance, tilt_x, tilt_y, shape=SHAPE, pixel=PIXEL, **_):
    """The points of the pixels in the laboratory, with the formula of Rodrigues written out."""
    i, j = np.meshgrid(np.arange(shape[1]) + .5, np.arange(shape[0]) + .5)
    u, v = i * pixel - x, j * pixel - y
    a = math.radians(math.hypot(tilt_x, tilt_y))
    n = np.array([tilt_x, tilt_y]) / (math.hypot(tilt_x, tilt_y) or 1)
    along = u * n[0] + v * n[1]                     # on the axis; the rest is turned
    across = u * -n[1] + v * n[0]
    return (along * n[0] - across * n[1] * math.cos(a), along * n[1] + across * n[0] * math.cos(a),
            distance + across * math.sin(a))


def draw(terms, spacings, heights=1000., width=.05, noise=1, strained=None, level=20.):
    """An image of rings, seen by a detector with these terms."""
    X, Y, Z = places(**terms)
    tth, azimuth = np.degrees(np.arctan2(np.hypot(X, Y), Z)), np.arctan2(Y, X)
    out = np.full(SHAPE, level)
    for d, h in zip(spacings, np.broadcast_to(heights, len(spacings))):
        s = terms["wavelength"] / 2 / d
        if s >= 1:
            continue
        if strained is not None:
            # the normal of the planes lies halfway between the beam reversed and the ray
            c, e = math.sqrt(1 - s * s), np.array(strained) * 1e-6
            n1, n2 = c * np.cos(azimuth), c * np.sin(azimuth)
            s = s / (1 + e[0] * n1 * n1 + 2 * e[1] * n1 * n2 + e[2] * n2 * n2)
        out += h * np.exp(-.5 * ((tth - 2 * np.degrees(np.arcsin(s))) / width)**2)
    return np.random.default_rng(noise).poisson(out).astype(np.uint16) if noise else out


def tiff(path, counts, packed=False):
    """The smallest file of one strip."""
    data = counts.astype("<u2").tobytes()
    data = zlib.compress(data) if packed else data
    tags = [(256, 4, counts.shape[1]), (257, 4, counts.shape[0]), (258, 3, 16),
            (259, 3, 8 if packed else 1), (273, 4, 8), (277, 3, 1), (279, 4, len(data)),
            (339, 3, 1)]
    head = struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", t, k, 1, v)
                                                   for t, k, v in tags) + bytes(4)
    path.write_bytes(b"II*\0" + struct.pack("<I", 8 + len(data)) + data + head)
    return str(path)


def lines(shortest=1.):
    return area.lines_of("LaB6", shortest)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """An image of LaB6 and the detector that the command finds from it."""
    path = tmp_path_factory.mktemp("area")
    tiff(path / "cal.tif", draw(TILTED, lines()))
    assert main(["image-calibrate", str(path / "cal.tif"), "--pixel", str(PIXEL), "--distance",
                 "248", "--wavelength", ".4", "--shortest", "1", "-o", str(path / "cal")]) == 0
    return path


def test_rings_of_something_else(folder, tmp_path, capsys):
    """Each line has a ring within reach, but not where it should be."""
    assert main(["image-calibrate", str(folder / "cal.tif"), "--pixel", str(PIXEL), "--start",
                 str(folder / "cal.yaml"), "--cell", "4.02", "--group", "P m -3 m", "--shortest",
                 "1", "--free", "centre", "-o", str(tmp_path / "x")]) == 0
    out = capsys.readouterr().out
    assert float(out.split("usual miss")[1].split()[0]) > 2 and "THE RINGS DO NOT FIT" in out


# Geometry --------------------------------------------------------------------------------------
def test_lines_of_the_standards():
    assert np.allclose(lines(2.), LAB6 / np.sqrt([1, 2, 3, 4]), atol=1e-6)
    # diamond: all odd, or all even with a sum of 4 n
    assert np.allclose(area.lines_of("Si", 1.2), 5.431179 / np.sqrt([3, 8, 11, 16, 19]), atol=1e-6)


def test_angles_of_a_tilted_detector():
    d = Detector(**TILTED, pixel=(PIXEL,) * 2, size=SHAPE[::-1])
    X, Y, Z = places(**TILTED)
    i, j = np.meshgrid(np.arange(SHAPE[1]) + .5, np.arange(SHAPE[0]) + .5)
    tth, azimuth = d.angles(i * PIXEL, j * PIXEL)
    assert np.allclose(tth, np.degrees(np.arctan2(np.hypot(X, Y), Z)), atol=1e-10)
    assert np.allclose(np.exp(1j * np.radians(azimuth)), (X + 1j * Y) / np.hypot(X, Y))
    assert d.tilt == pytest.approx(math.sqrt(34))
    assert d.widest() == pytest.approx(tth.max(), abs=.1)


@pytest.mark.parametrize("more", [{}, dict(depth=.3), dict(curve=.2), dict(depth=.3, curve=-.2)])
def test_there_and_back(more):
    d = Detector(**TILTED, **more)
    x, y = np.random.default_rng(0).uniform(0, 200, (2, 200))
    assert np.allclose(d.locate(*d.angles(x, y)), (x, y), atol=2e-4)


def test_depth_and_curve():
    flat = Detector(0, 0, 100, 1.)
    # absorbed 1 mm along the ray, it is seen as far out as 1 mm sin(2theta)
    x, _ = Detector(0, 0, 100, 1., depth=1.).locate(30., 0.)
    assert x == pytest.approx(100 * math.tan(math.pi / 6) + .5)
    # what is seen at 200 mm is 4 curve too far out
    tth = Detector(0, 0, 100, 1., curve=.1).angles(200., 0.)[0]
    assert tth == pytest.approx(flat.angles(199.6, 0.)[0])


def test_the_detector_of_pyfai(tmp_path):
    """Angles that pyFAI 2026.9 gives for five pixels."""
    (tmp_path / "a.poni").write_text(
        'poni_version: 2.1\nDetector: Detector\nDetector_config: {"pixel1": 0.0002, "pixel2": '
        '0.0002, "max_shape": [500, 520], "orientation": 3}\nDistance: 0.15\nPoni1: 0.03\n'
        'Poni2: 0.045\nRot1: 0.2\nRot2: -0.1\nRot3: 0.05\nWavelength: 5e-11\n')
    d, masks = cake.read_detector(tmp_path / "a.poni")
    y = np.array([10.5, 300.5, 50.5, 400.5, 222.5]) * .2
    x = np.array([20.5, 310.5, 480.5, 33.5, 150.5]) * .2
    tth, azimuth = d.angles(x, y)
    assert np.allclose(tth, [5.8180187, 24.67157552, 30.10873367, 23.8303422, 12.62363869])
    # its third turn only moves the zero of the azimuth
    turned = (azimuth - [227.17321624, 40.7022329, 352.74161905, 93.89305249, 59.79960349]) % 360
    assert np.ptp(turned) < 1e-6
    assert (d.distance, d.wavelength, d.size, masks) == (pytest.approx(153.819, abs=1e-3), .5,
                                                         (520, 500), [])
    assert d.tilt == pytest.approx(12.795, abs=1e-3)
    cake.write_poni(tmp_path / "b.poni", d)
    again = cake.read_detector(tmp_path / "b.poni")[0]
    assert np.allclose(again.angles(x, y), (tth, azimuth))


def test_files_of_detectors(tmp_path):
    d = Detector(**TILTED, depth=.1, curve=.02, pixel=(.4, .3), size=(500, 480))
    masks = [{"spot": [10., 20., 3.]}, {"above": 60000.}]
    cake.write_detector(tmp_path / "d.yaml", d, masks, "a note")
    assert cake.read_detector(tmp_path / "d.yaml") == (d, masks)
    with pytest.raises(ValueError, match="500 x 480 pixels, small has 5 x 4"):
        cake.read_detector(tmp_path / "d.yaml", Image(np.zeros((4, 5)), "small"))
    (tmp_path / "g.imctrl").write_text("distance:100.0\ncenter:[10.0, 20.0]\ntilt:60.0\n"
                                       "rotation:90.0\nwavelength:0.5\n")
    g = cake.read_detector(tmp_path / "g.imctrl")[0]
    assert (g.x, g.y, g.wavelength) == (10, 20, .5)
    assert np.allclose([g.distance, g.tilt_x, g.tilt_y], [200, 0, 60])
    text = (tmp_path / "g.imctrl").read_text()
    (tmp_path / "h.imctrl").write_text(text.replace("[10.0, 20.0]", "[ 10.0  20.0]"))
    assert cake.read_detector(tmp_path / "h.imctrl")[0] == g
    (tmp_path / "h.imctrl").write_text(text.replace("tilt:60.0\n", ""))
    with pytest.raises(ValueError, match="no tilt in this"):
        cake.read_detector(tmp_path / "h.imctrl")
    (tmp_path / "no.yaml").write_text("detector: {centre: [1, 2], distance: 3, height: 4}\n")
    with pytest.raises(ValueError, match="unknown height"):
        cake.read_detector(tmp_path / "no.yaml")
    (tmp_path / "no.yaml").write_text("atoms: []\n")
    with pytest.raises(ValueError, match="no detector"):
        cake.read_detector(tmp_path / "no.yaml")


# Images ----------------------------------------------------------------------------------------
def test_tiff(tmp_path):
    counts = np.random.default_rng(0).integers(0, 60000, (7, 5))
    for packed in (False, True):
        image = area.read(tiff(tmp_path / "a.tif", counts, packed), .1)
        assert np.array_equal(image.counts, counts) and image.pixel == (.1, .1)
    for how, want in (("x", counts[:, ::-1]), ("y", counts[::-1]), ("t", counts.T),
                      ("tx", counts.T[:, ::-1])):
        image = area.read(tmp_path / "a.tif", (.1, .2), how)
        assert np.array_equal(image.counts, want)
        assert image.pixel == ((.2, .1) if "t" in how else (.1, .2))
    with pytest.raises(ValueError, match="how large its pixels are"):
        area.read(tmp_path / "a.tif")
    (tmp_path / "a.tif.metadata").write_text("Distance=1500\nWavelength=0.1\n"
                                             "detectorXPixelSize=200\ndetectorYPixelSize=200\n")
    image = area.read(tmp_path / "a.tif")
    assert image.pixel == (.2, .2) and image.known == {"distance": 1500., "wavelength": .1}


def test_ge(tmp_path):
    frames = np.random.default_rng(0).integers(0, 2000, (2, 2048, 2048), np.uint16)
    (tmp_path / "a.ge2").write_bytes(bytes(8192) + frames.tobytes())
    image = area.read(tmp_path / "a.ge2")
    assert np.array_equal(image.counts, frames.sum(0)) and image.pixel == (.2, .2)
    (tmp_path / "a.ge2").write_bytes(bytes(9000))
    with pytest.raises(ValueError, match="not an image of a GE"):
        area.read(tmp_path / "a.ge2")


def test_edf(tmp_path):
    counts = np.random.default_rng(0).integers(0, 200, (6, 9))
    out = b""
    for kind, code in (("UnsignedShort", ">u2"), ("FloatValue", "<f4")):
        head = f"{{\nHeaderID = EH:000001:000000:000000 ;\nDim_1 = 9 ;\nDim_2 = 6 ;\n" \
            f"DataType = {kind} ;\nByteOrder = {'High' if code[0] == '>' else 'Low'}ByteFirst ;\n" \
            "PSize_1 = 5e-05 ;\nPSize_2 = 6e-05 ;\nWaveLength = 2.9e-11 ;\n" \
            "SampleDistance = 0.25 ;\nCenter_1 = 4.5 ;\nCenter_2 = 2 ;\n"
        out += (head.ljust(1022) + "}\n").encode() + counts.astype(code).tobytes()
    (tmp_path / "a.edf").write_bytes(out)
    image = area.read(tmp_path / "a.edf")
    assert np.array_equal(image.counts, 2 * counts)     # both images of the file
    assert image.pixel == pytest.approx((.05, .06))
    assert image.known == pytest.approx({"wavelength": .29, "distance": 250, "x": .225, "y": .12})
    (tmp_path / "a.edf").write_bytes(out[:-9])
    with pytest.raises(ValueError, match="ends too early"):
        area.read(tmp_path / "a.edf")


@pytest.mark.parametrize("order", "><")
def test_raxis(tmp_path, order):
    v = np.random.default_rng(0).integers(0, 32768, (30, 25))
    v[3, 4], v[29, 24] = 2**15 + 5000, 2**15 + 1
    head = bytearray(1400)
    head[:5] = b"RAXIS"
    for at, kind, *values in ((292, "f", 1.5418), (344, "f", 127.4), (768, "2i", 25, 30),
                              (776, "2f", .1, .2), (784, "i", 60), (800, "f", 32.0)):
        struct.pack_into(order + kind, head, at, *values)
    rows = np.zeros((30, 30), order + "u2")             # records longer than a row
    rows[:, :25] = v
    (tmp_path / "a.img").write_bytes(bytes(head) + rows.tobytes())
    image = area.read(tmp_path / "a.img")
    v[3, 4], v[29, 24] = 32 * 5000, 32
    assert np.array_equal(image.counts, v) and image.pixel == pytest.approx((.1, .2))
    assert image.known == pytest.approx({"wavelength": 1.5418, "distance": 127.4})


def test_png(tmp_path):
    pictures = pytest.importorskip("PIL.Image")
    counts = np.random.default_rng(0).integers(0, 65536, (7, 5)).astype(np.uint16)
    pictures.fromarray(counts).save(tmp_path / "a.png")
    assert np.array_equal(area.read(tmp_path / "a.png", .04).counts, counts)
    with pytest.raises(ValueError, match="how large its pixels are"):
        area.read(tmp_path / "a.png")
    colours = np.zeros((7, 5, 3), np.uint8)
    colours[2, 2, 0] = 9
    pictures.fromarray(colours).save(tmp_path / "a.png")
    with pytest.raises(ValueError, match="a coloured picture"):
        area.read(tmp_path / "a.png", .04)


def pack(counts):
    """The compression of the mar345, with a block for each pixel."""
    rows, cols = counts.shape
    v = counts.astype(np.uint16).astype(np.int16).astype(int).ravel()
    bits, at = 0, 0
    for i in range(len(v)):
        if i > cols:
            mean = v[i - 1] + v[i - cols + 1] + v[i - cols] + v[i - cols - 1] + 2
            before = int(mean / 4)                      # towards zero, as in C
        else:
            before = v[i - 1] if i else 0
        # each block: 2^0 pixels, of 0 or 32 bits
        step = int(v[i] - before)
        bits |= (0 if step == 0 else 7) << (at + 3)
        at += 6
        if step:
            bits |= (step & 0xffffffff) << at
            at += 32
    return bits.to_bytes(at // 8 + 1, "little")


def test_mar(tmp_path):
    counts = np.random.default_rng(0).integers(0, 65536, (30, 30))
    counts[5:9] = 7
    head = np.zeros(16, "<i4")
    head[:10] = 1234, 30, 1, 0, 0, 0, 150, 150, 1541800, 200000
    high = np.array([[30 * 14 + 15 + 1, 200000]] + [[0, 0]] * 7, "<i4")
    text = b"\nCCP4 packed image, X: 0030, Y: 0030\n"
    (tmp_path / "a.mar3450").write_bytes(head.tobytes() + bytes(4096 - 64) + high.tobytes()
                                         + text + pack(counts))
    image = area.read(tmp_path / "a.mar3450")
    counts[14, 15] = 200000                             # more than two bytes hold
    assert np.array_equal(image.counts, counts)
    assert image.known == {"wavelength": 1.5418, "distance": 200.} and image.pixel == (.15, .15)
    assert not image.use[0, 0] and image.use[15, 1] and image.use[15].all()


# Calibration -----------------------------------------------------------------------------------
def test_calibrated(folder):
    d, _ = cake.read_detector(folder / "cal.yaml")
    assert d.x == pytest.approx(TILTED["x"], abs=.01) and d.y == pytest.approx(TILTED["y"], abs=.01)
    assert d.distance == pytest.approx(250, abs=.03)
    assert np.allclose((d.tilt_x, d.tilt_y), (3, -5), atol=.02)
    assert (folder / "cal.png").exists()
    # the detector is the same one for pyFAI
    again = cake.read_detector(folder / "cal.poni")[0]
    assert np.allclose(again.angles(150., 20.), d.angles(150., 20.), atol=1e-4)


def test_calibration_from_a_start(folder, tmp_path, capsys):
    near = Detector(98., 92., 249, .4, 2.8, -5.2, pixel=(PIXEL,) * 2, size=SHAPE[::-1])
    cake.write_detector(tmp_path / "near.yaml", near, [{"spot": [100, 90, 5]}])
    assert main(["image-calibrate", str(folder / "cal.tif"), "--pixel", ".4", "--start",
                 str(tmp_path / "near.yaml"), "--shortest", "1", "-o", str(tmp_path / "b")]) == 0
    d, masks = cake.read_detector(tmp_path / "b.yaml")
    assert masks == [{"spot": [100, 90, 5]}]
    assert np.allclose((d.x, d.y, d.distance, d.tilt_x, d.tilt_y), (98.3, 91.7, 250, 3, -5),
                       atol=.03)
    assert "usual miss" in capsys.readouterr().out


def test_calibration_from_points_on_a_ring(folder):
    """Without a search: points on any ring, and the wavelength unknown."""
    truth = Detector(**TILTED, pixel=(PIXEL,) * 2, size=SHAPE[::-1])
    tth = 2 * math.degrees(math.asin(.2 / LAB6 * math.sqrt(3)))
    points = np.array(truth.locate(tth, np.arange(0, 360, 40.))).T.round(1)
    image = area.read(folder / "cal.tif", PIXEL)
    start, unknown = area.start_of(image, distance=250.)
    assert unknown == ["wavelength"]
    fit = area.calibrate(image.counts, start, lines(),
                         ["x", "y", "tilt_x", "tilt_y", "wavelength"], ring=points)
    assert fit.detectors[0].wavelength == pytest.approx(.4, abs=5e-5)


def test_wavelength_from_three_distances(tmp_path, capsys):
    """All distances 2 mm longer than given."""
    names = [tiff(tmp_path / f"{given}.tif", draw({**TILTED, "distance": given + 2}, lines()))
             for given in (180, 230, 300)]
    assert main(["image-calibrate", *names, "--pixel", ".4", "--distance", "180", "230", "300",
                 "--free", "centre", "tilt", "wavelength", "--shortest", "1", "-o",
                 str(tmp_path / "w")]) == 0
    said = capsys.readouterr().out
    line = next(r for r in said.splitlines() if "mm longer" in r).split()
    assert float(line[1]) == pytest.approx(.4, abs=3e-4)
    assert float(line[5]) == pytest.approx(2, abs=.2)
    table = np.loadtxt(tmp_path / "w.txt")
    assert np.allclose(table[:, 1], .4 * (1 + 2 / table[:, 0]), atol=4e-4)
    both = said[said.index("all images refined together"):].split()
    wave, shift = (float(both[both.index(k) + 1].split("(")[0]) for k in ("wavelength", "shift"))
    assert wave == pytest.approx(.4, abs=5e-5) and shift == pytest.approx(2, abs=.04)
    assert (tmp_path / "w_230.yaml").exists()


def test_what_calibration_refuses(folder, tmp_path, capsys):
    cal = [str(folder / "cal.tif"), "--pixel", ".4", "-o", str(tmp_path / "n")]
    for more, why in ((["--sample", "salt"], "--sample is one of"),
                      ([], "neither the wavelength nor the distance"),
                      (["--wavelength", ".4", "--distance", "1", "2"], "one for each image"),
                      (["--wavelength", ".4", "--free", "centre"], "distance is not known"),
                      (["--wavelength", ".4", "--ring", "1", "2"], "five points"),
                      (["--wavelength", ".4", "--mask", "spot", "1"], "needs 3 numbers"),
                      (["--wavelength", ".4", "--mask", "spot", "a"], "numbers are needed")):
        assert main(["image-calibrate", *cal, *more]) == 2
        assert why in capsys.readouterr().err


# Integration -----------------------------------------------------------------------------------
def test_masks():
    d = Detector(5., 4., 50., 1., pixel=(1., 1.), size=(10, 8))
    counts = np.arange(80.).reshape(8, 10)
    x, y = np.meshgrid(np.arange(10) + .5, np.arange(8) + .5)

    def left(*masks):
        return cake.pixels_in_use(Image(counts, "a"), d, masks)

    assert np.array_equal(left({"above": 60}, {"below": 10}), (counts <= 60) & (counts >= 10))
    assert np.array_equal(left({"frame": [2, 1, 8, 6]}), (x > 2) & (x < 8) & (y > 1) & (y < 6))
    assert np.array_equal(left({"box": [2, 1, 8, 6]}), ~((x > 2) & (x < 8) & (y > 1) & (y < 6)))
    assert np.array_equal(left({"spot": [3, 3, 1.6]}), np.hypot(x - 3, y - 3) > 1.6)
    # a triangle below the diagonal
    assert np.array_equal(left({"polygon": [[0, 0], [8, 0], [0, 8]]}), x + y >= 8)
    r = np.hypot(x - 5, y - 4)
    ring = abs(np.degrees(np.arctan(r / 50)) - 3) <= .5
    assert np.array_equal(left({"ring": [3, 1]}), ~ring)
    lower = y > 4                                       # azimuth 0 to 180
    assert np.array_equal(left({"arc": [3, 1, 0, 180]}), ~(ring & lower))
    assert np.array_equal(left({"sector": [180, 360]}), lower)
    with pytest.raises(ValueError, match="one of above, below"):
        left({"star": 3})


def test_outliers_and_masks_from_images(tmp_path):
    d = Detector(20., 20., 500., 1., pixel=(.4, .4), size=(100, 100))
    rng = np.random.default_rng(0)
    counts = rng.poisson(100, (100, 100)).astype(float)
    counts[30, 40], counts[70, 20] = 900, 0
    use = cake.pixels_in_use(Image(counts, "a"), d, [{"outliers": 6}])
    assert not use[30, 40] and not use[70, 20] and (~use).sum() < 6
    tiff(tmp_path / "bad.tif", (counts > 800).astype(int))
    (tmp_path / "bad.tif.metadata").write_text("detectorXPixelSize=1\ndetectorYPixelSize=1\n")
    use = cake.pixels_in_use(Image(counts, "a"), d, [{"image": "bad.tif"}], tmp_path)
    assert not use[30, 40] and (~use).sum() == 1


def test_capillary():
    """Along the beam it is an integral over the chords; the rest is Table 6.3.3.2 of the
    International Tables C, A* for mu R = 1."""
    mean = quad(lambda y: 2 / math.pi * math.sqrt(1 - y * y) * math.exp(
        -2 * .7 * math.sqrt(1 - y * y)), -1, 1)[0]
    assert cake.capillary(.7, np.array([0.]), np.array([90.]))[0, 0] == pytest.approx(mean, 2e-4)
    T = cake.capillary(1., np.array([0., 30, 60, 90, 120]), np.array([90., 270.]))
    assert np.allclose(1 / T, [5.09, 4.93, 4.54, 4.10, 3.73], atol=.012)
    # rays towards its ends leave through the side at a slant: 1/cos(2theta) as far
    slant = quad(lambda y: 2 / math.pi * math.exp(-math.sqrt(1 - y * y)) * quad(
        lambda z: math.exp(-z - (math.sqrt(1 - y * y) - z) * 2), -math.sqrt(1 - y * y),
        math.sqrt(1 - y * y))[0], 0, 1)[0]
    assert cake.capillary(1., np.array([60.]), np.array([0.]))[0, 0] == pytest.approx(slant, 1e-3)


def test_corrections():
    d = Detector(**TILTED)
    tth, a = np.array([.001, 10., 25.]), np.array([0., 90., 200.])
    none = cake.Corrections(solid_angle=False)
    assert np.array_equal(none.divide(d, tth, a), np.ones((3, 3)))
    c2 = np.cos(np.radians(tth))**2
    full = cake.Corrections(1., solid_angle=False).divide(d, tth, a)
    assert np.allclose(full[:2], [c2, np.ones(3)])      # within the plane, and across it
    tube = cake.Corrections(0., solid_angle=False).divide(d, tth, a)
    assert np.allclose(tube, (1 + c2) / 2)
    # of a pixel: how large it looks and how far it is
    X, Y, Z = places(**TILTED)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    ex, ey = (np.stack([np.diff(v, axis=k)[:SHAPE[0] - 1, :SHAPE[1] - 1] for v in (X, Y, Z)], -1)
              for k in (1, 0))
    rays = (np.stack([X, Y, Z], -1) / r[..., None]**3)[:-1, :-1]
    seen = np.einsum("ijk,ijk->ij", np.cross(ex, ey), rays)
    solid = seen / PIXEL**2 * (250 * d.axes[2, 2])**2
    t, z = np.degrees(np.arccos(Z / r)), np.degrees(np.arctan2(Y, X))
    for j, i in ((3, 7), (400, 450), (240, 20)):
        got = cake.Corrections().divide(d, t[j, i:i + 1], z[j, i:i + 1])
        assert got[0, 0] == pytest.approx(solid[j, i], rel=1e-9)
    # a layer that takes nearly all: no difference; a thin one: as 1/cos
    straight = Detector(0, 0, 100, 1)
    assert np.allclose(cake.Corrections(solid_angle=False, sensor=50.).divide(straight, tth, a), 1)
    thin = cake.Corrections(solid_angle=False, sensor=1e-5).divide(straight, tth, a)
    assert np.allclose(thin, 1 / np.cos(np.radians(tth)), rtol=1e-5)
    # through a plate: absorbed on the way in and, longer, on the way out
    mut, k = .8, 1 / math.cos(math.radians(25))
    want = quad(lambda z: math.exp(-mut * (z + (1 - z) * k)), 0, 1)[0]
    plate = cake.Corrections(solid_angle=False, plate=mut).divide(straight, tth, a)
    assert plate[0, 2] == pytest.approx(want)


def test_a_flat_image_gives_a_flat_pattern():
    """What a solid angle and a polarisation make of an even glow is taken out again."""
    d = Detector(**TILTED, pixel=(PIXEL,) * 2, size=SHAPE[::-1])
    X, Y, Z = places(**TILTED)
    r = np.sqrt(X**2 + Y**2 + Z**2)
    normal = d.axes[:, 2]
    slant = (X * normal[0] + Y * normal[1] + Z * normal[2]) / r
    counts = 500 * slant**3 * (1 - (X / r)**2)          # the field along the rows
    image = Image(counts.astype(np.float32), "glow")
    parts = cake.integrate(image, d, limits=(2, 20), slices=3,
                           corrections=cake.Corrections(1.))
    assert [p.azimuth for p in parts] == [60, 180, 300]
    for p in parts:
        assert np.allclose(p.intensity, 500, rtol=2e-3)
        # so many counts were seen; farther out they are fewer than that
        near = p.tth < 11
        assert np.allclose(p.esd[near], np.sqrt(500 / p.pixels[near]), rtol=.08)


def test_esds():
    d = Detector(100., 96., 250., .4, pixel=(PIXEL,) * 2, size=SHAPE[::-1])
    counts = np.random.default_rng(3).poisson(40, SHAPE).astype(np.float32)
    image = Image(counts, "noise")
    plain = cake.Corrections(solid_angle=False)
    # wide bins, so that few pixels are shared between them
    for more in ({}, dict(spread=True)):
        p = cake.integrate(image, d, limits=(3, 20), bins=60, corrections=plain, split=1, **more)[0]
        assert np.std((p.intensity - 40) / p.esd) == pytest.approx(1, abs=.25)
    # one photon for every four counts, and noise of a subtracted image
    half = cake.integrate(image, d, limits=(3, 20), bins=60, corrections=plain, gain=.25)[0]
    base = cake.integrate(image, d, limits=(3, 20), bins=60, corrections=plain)[0]
    assert np.allclose(half.esd, 2 * base.esd)
    more = cake.integrate(image, d, limits=(3, 20), bins=60, corrections=plain, noise=3 * counts)[0]
    assert np.allclose(more.esd, math.sqrt(3) * base.esd)


def test_limits_of_the_integration():
    d = Detector(1., 1., 10., 1., pixel=(1., 1.), size=(3, 3))
    with pytest.raises(ValueError, match="smaller to the larger"):
        cake.integrate(Image(np.ones((3, 3)), "a"), d, limits=(5, 2))
    with pytest.raises(ValueError, match="smaller to the larger"):
        cake.integrate(Image(np.ones((3, 3)), "a"), d, azimuth=(0, 400))


def test_integrate_command(folder, tmp_path, capsys):
    """Peaks where the lines are, in every slice, and a project that can be refined."""
    out = tmp_path / "p"
    assert main(["image-integrate", str(folder / "cal.yaml"), str(folder / "cal.tif"), "--pixel",
                 ".4", "--limits", "4", "19", "--slices", "4", "--mask", "below 0", "-o",
                 str(out)]) == 0
    doc = yaml.safe_load((tmp_path / "p.yaml").read_text())
    assert [b["orientation"]["azimuth"] for b in doc["patterns"]] == [45, 135, 225, 315]
    want = 2 * np.degrees(np.arcsin(.2 / lines(1.3)))
    for block in doc["patterns"]:
        x, y, _ = np.loadtxt(tmp_path / block["file"]).T
        for t in want:
            near = abs(x - t) < .16
            top = np.average(x[near], weights=np.maximum(y[near] - 20, 0))
            assert top == pytest.approx(t, abs=.01)
    assert (tmp_path / "p.png").exists() and "left in the intensities" in capsys.readouterr().out
    # the image less itself, taken half of the time
    assert main(["image-integrate", str(folder / "cal.poni"), str(folder / "cal.tif"), "--pixel",
                 ".4", "--limits", "4", "19", "--dark", str(folder / "cal.tif"), "--dark-scale",
                 ".5", "--polarization", "0", "-o", str(tmp_path / "h")]) == 0
    assert main(["image-integrate", str(folder / "cal.poni"), str(folder / "cal.tif"), "--pixel",
                 ".4", "--limits", "4", "19", "--polarization", "0", "-o",
                 str(tmp_path / "f")]) == 0
    half, full = (np.loadtxt(tmp_path / f"{k}.xye") for k in "hf")
    assert np.allclose(half[:, 1], full[:, 1] / 2, rtol=1e-4)
    assert np.allclose(half[:, 2], full[:, 2] * math.sqrt(1.25), rtol=1e-3)
    block, = yaml.safe_load((tmp_path / "f.yaml").read_text())["patterns"]
    assert block["polarization"] == 0 and "orientation" not in block
    doc = {"phases": [{"name": "LaB6", "lebail": True, "cell": [4.16] * 3 + [90] * 3,
                       "symmetry": "P m -3 m"}],
           "patterns": [{**block, "profile": {"W": .02}, "background": 3}],
           "refine": {"free": ["b[0-9]*", "*:a", "W"]}}
    (tmp_path / "f.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "f.yaml"), "-o", str(tmp_path / "g")]) == 0
    assert Project.load(tmp_path / "g.yaml").doc["phases"][0]["cell"][0] == pytest.approx(
        LAB6, abs=4e-4)


def test_images_that_arrive(tmp_path):
    """Each comes once, when it has stopped growing, and again if it is written anew."""
    looks, names = [], lambda files: [f.name for f in files]

    def write(name, text, age=0.0):
        (tmp_path / name).write_text(text)
        t = time.time() - age
        os.utime(tmp_path / name, (t, t))

    write("a.tif", "old", 100)
    write("b.tif", "ol", 3)                         # may still be growing
    write("notes.txt", "x", 100)
    write("m_data_000001.h5", "x", 100)
    write("p_a.png", "drawn", 100)
    comes = area_commands.arriving([tmp_path], 1, base=tmp_path / "p", wait=looks.append)
    assert names(next(comes)) == ["a.tif"]
    write("b.tif", "old", 2)
    assert names(next(comes)) == []
    assert names(next(comes)) == ["b.tif"]
    assert names(comes.send([tmp_path / "b.tif"])) == ["b.tif"]          # it could not be read
    assert names(next(comes)) == []
    write("c.tif", "", 100)
    write("a.tif", "newer", 1)
    assert names(next(comes)) == []
    assert names(next(comes)) == ["a.tif"]          # c.tif is still empty
    assert set(looks) == {1}
    comes = area_commands.arriving([str(tmp_path / "[ab].*")], 1, only_new=True, idle=0,
                                   wait=looks.append)
    assert [names(r) for r in comes] == [[]]


def test_a_folder_is_watched(folder, tmp_path, capsys):
    """The same patterns as from the images themselves, one that is damaged left out."""
    run, whole = tmp_path / "run", (folder / "cal.tif").read_bytes()
    run.mkdir()
    (run / "one.tif").write_bytes(whole)
    how = ["--pixel", ".4", "--limits", "4", "19", "--polarization", "0", "--mask", "below 0"]

    def later():
        time.sleep(.3)
        with open(run / "two.tif", "wb") as fh:
            for at in range(0, len(whole), len(whole) // 5 + 1):
                fh.write(whole[at:at + len(whole) // 5 + 1])
                fh.flush()
                time.sleep(.05)
        (run / "three.tif").write_bytes(whole[:200])

    writer = threading.Thread(target=later)
    writer.start()
    assert main(["image-integrate", str(folder / "cal.yaml"), str(run), "--watch", ".15", "--idle",
                 ".03", *how]) == 0
    writer.join()
    said = capsys.readouterr().out
    assert "2 images" in said and "three.tif: left out" in said
    names = [b["name"] for b in yaml.safe_load((tmp_path / "run_integrated.yaml").read_text())[
        "patterns"]]
    assert names == ["run_integrated_one", "run_integrated_two"]
    (run / "three.tif").unlink()
    assert main(["image-integrate", str(folder / "cal.yaml"), str(run / "*.tif"), "-o",
                 str(tmp_path / "all"), *how]) == 0
    for name in ("one", "two"):
        assert (tmp_path / f"all_{name}.xye").read_text() == \
            (tmp_path / f"run_integrated_{name}.xye").read_text()
    capsys.readouterr()
    assert main(["image-integrate", str(folder / "cal.yaml"), str(run), "--watch", ".05", "--idle",
                 ".002", "--new"]) == 0
    assert "no images came" in capsys.readouterr().out
    assert main(["image-integrate", str(folder / "cal.yaml"), str(run), "--watch", "0"]) != 0
    assert main(["image-integrate", str(tmp_path / "no.yaml"), str(run), "--watch"]) != 0


# Strain ----------------------------------------------------------------------------------------
def test_strain_of_loaded_rings(folder, tmp_path, capsys):
    """Three loads; the strains grow with them from what is there without load."""
    ds = LAB6 / np.sqrt([2, 3, 5, 6])
    loads, slope, start = (0, 100, 200), np.array([-3., 1., 10.]), np.array([50., -100., 200.])
    names = [tiff(tmp_path / f"load{k}.tif", draw(TILTED, ds, 3000., noise=k + 5,
                                                  strained=start + slope * k))
             for k in loads]
    assert main(["image-strain", str(folder / "cal.yaml"), *names, "--pixel", ".4", "--spacings",
                 *(f"{d:.6f}" for d in ds), "--loads", *map(str, loads), "-o",
                 str(tmp_path / "s")]) == 0
    table = np.loadtxt(tmp_path / "s.txt")
    assert len(table) == 12
    want = start + slope * table[:, 1:2]
    # the calibration has an error of its own, the same for all of them
    assert np.abs(table[:, 4:7] - want).max() < 160
    change = np.stack([table[table[:, 0] == 3], table[table[:, 0] == 1]])[:, :, 4:7]
    assert np.allclose(change[0] - change[1], 200 * slope, atol=130)
    assert "without load" in capsys.readouterr().out and (tmp_path / "s.png").exists()
    # with the first image as the state without strain
    assert main(["image-strain", str(folder / "cal.yaml"), names[2], "--pixel", ".4", "--cell",
                 str(LAB6), "--group", "P m -3 m", "--shortest", "1.8", "--reference", names[0],
                 "-o", str(tmp_path / "r")]) == 0
    # 100 and 200 are not in the image
    table = np.loadtxt(tmp_path / "r.txt")
    assert np.allclose(table[:, 2], ds[:3], atol=2e-3)
    assert "not seen, or too little of them: 4.15683 2.07841" in capsys.readouterr().out


def test_fit_of_one_ring():
    a = np.arange(0, 360, 5.)
    e = np.array([-300., 80., 1200.])
    d = 2 * (1 + 1e-6 * strain.directions(a, 2., .2) @ e)
    d[10] += .05                                        # one that is something else
    ring = strain.fit_ring(2., .2, a, d, np.full(72, 1e-5), np.ones(72))
    assert np.allclose(ring.strain, e, atol=.01) and not ring.used[10] and ring.used.sum() == 71
    # theta: the direction of the planes is off the plane across the beam by it
    assert strain.directions([0.], 2., 2.)[0] == pytest.approx([.75, 0, 0])
    with pytest.raises(ValueError, match="too little of the azimuth"):
        strain.fit_ring(2., .2, a[:4], d[:4], np.full(4, 1e-5), np.ones(4))
    (m, em), (c, ec) = strain.against([0, 1, 2, 3], [1, 3, 5, 7], [.1] * 4)
    assert (m, c) == (pytest.approx(2), pytest.approx(1))
    assert em == pytest.approx(.1 / math.sqrt(5)) and ec == pytest.approx(.1 * math.sqrt(14 / 20))


def test_what_strain_refuses(folder, tmp_path, capsys):
    cal = ["image-strain", str(folder / "cal.yaml"), str(folder / "cal.tif"), "--pixel", ".4", "-o",
           str(tmp_path / "n")]
    for more, why in (([], "give the rings"),
                      (["--spacings", "2", "--loads", "1", "2"], "one number for each image")):
        assert main([*cal, *more]) == 2
        assert why in capsys.readouterr().err
