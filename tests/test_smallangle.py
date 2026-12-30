"""Small angles: shapes, packing, distributions of sizes, and the commands."""
import math
import struct

import numpy as np
import pytest
import yaml
from scipy.integrate import quad

from aperiodic import area, sizes, smallangle as sa
from aperiodic.__main__ import main
from test_area import tiff

Q = np.geomspace(.003, .5, 90)


# Substances ------------------------------------------------------------------------------------
@pytest.mark.parametrize("formula, density, radiation, sld", [
    ("H2O", 1.0, "neutron", -.56), ("D2O", 1.107, "neutron", 6.37), ("SiO2", 2.2, "neutron", 3.47),
    ("H2O", 1.0, "xray", 9.42), ("SiO2", 2.2, "xray", 18.64), ("C6H5CH3", .867, "neutron", .94)])
def test_length_densities(formula, density, radiation, sld):
    """Well-known ones, 10^10 cm^-2; for X-rays far from edges: r0 times the electrons."""
    what = {"formula": formula, "density": density}
    assert sa.length_density(what, radiation).real == pytest.approx(sld, abs=.05)


def test_formulas():
    assert sa.composition("Ca5(PO4)3F") == {"Ca": 5, "P": 3, "O": 12, "F": 1}
    assert sa.composition("(C2H4)0.5 (H2(O))2") == {"C": 1, "H": 6, "O": 2}
    for wrong in ("", "Ca(PO4", "PO4)3", "2H", "h2o"):
        with pytest.raises(ValueError, match="bracket|not a formula"):
            sa.composition(wrong)


# Shapes ----------------------------------------------------------------------------------------
def ball(x):
    return 3 * (math.sin(x) - x * math.cos(x)) / x**3


def test_shapes_against_integrals():
    q, r = np.array([.02, .11, .35]), 40.
    spheroid = [quad(lambda c: ball(k * r * math.sqrt(1 + (2.5**2 - 1) * c * c))**2, 0, 1,
                     epsabs=1e-12)[0] for k in q]
    assert np.allclose(sa.form(q, np.array([r]), "spheroid", 2.5)[:, 0], spheroid, rtol=1e-8)
    # a cylinder as a stack of discs, seen along its axis or across is enough for the rest
    from scipy.special import j1

    def rod(c, k):
        s = k * r * math.sqrt(1 - c * c)
        return (math.sin(k * 150 * c) / (k * 150 * c) * 2 * j1(s) / s)**2
    cylinder = [quad(rod, 1e-12, 1 - 1e-12, args=(k,), epsabs=1e-12, limit=400)[0] for k in q]
    assert np.allclose(sa.form(q, np.array([r]), "cylinder", length=300.)[:, 0], cylinder,
                       rtol=1e-7)
    # many at once come from a table
    many = np.geomspace(.001, .5, 60), np.geomspace(5, 200, 60)
    for shape, aspect in (("spheroid", .3), ("cylinder", 4.)):
        table = sa.form(*many, shape, aspect)
        for k in (0, 31, 59):
            assert np.allclose(table[k], sa.form(many[0][k:k + 1], many[1], shape, aspect),
                               rtol=1e-5)
    one = np.array([r])
    assert np.allclose(sa.form(q, one, "spheroid", 1.0), sa.form(q, one))
    assert np.allclose(sa.form(q, one, "shell", core=.6, inner=1.0), sa.form(q, one))
    # a core like the outside: the sphere less a smaller one
    amplitude = np.array([ball(k * r) - .6**3 * ball(k * r * .6) for k in q])
    assert np.allclose(sa.form(q, one, "shell", core=.6)[:, 0], amplitude**2)


def test_a_long_thin_rod():
    """Far along the axis: pi / (Q L) times what a disc gives."""
    from scipy.special import j1
    q = np.array([.1, .3])
    rod = sa.form(q, np.array([10.]), "cylinder", length=5000.)[:, 0]
    assert np.allclose(rod, np.pi / (q * 5000) * (2 * j1(q * 10) / (q * 10))**2, rtol=.01)


@pytest.mark.parametrize("block", [
    {}, {"shape": "spheroid", "aspect": .4}, {"shape": "cylinder", "aspect": 1.5},
    {"shape": "shell", "core": .7, "core_of": "matter"}, {"type": "gaussian", "width": 12.},
    {"type": "schulz", "width": 12.}, {"type": "ripening"}, {"type": "single"}])
def test_the_volume_is_all_that_the_invariant_knows(block):
    """The integral of Q^2 I is 2 pi^2 volume contrast, whatever the shape and the sizes."""
    block = {"of": "matter", "volume": .01, "radius": 40., **block}
    if block.get("type", "lognormal") == "lognormal":
        block["width"] = .3
    model = sa.Model.of({"substances": {"matter": {"sld": 20}, "liquid": {"sld": 9}},
                         "matrix": "liquid", "components": {"a": block}})
    q = np.linspace(1e-5, 2.5, 12000)
    y = model(q)
    q2 = q * q * y
    whole = np.trapezoid(q2, q) if hasattr(np, "trapezoid") else np.trapz(q2, q)
    whole += np.mean((q2 * q * q)[-3000:]) / q[-1]       # after Porod
    assert whole == pytest.approx(2 * np.pi**2 * 1e-4 * .01 * 11**2, rel=.005)


def test_sizes_have_the_mean_and_width_they_say():
    for kind in ("gaussian", "schulz"):
        r, part = sa.sizes(kind, {"radius": 100., "width": 20.})
        mean = r @ part
        assert mean == pytest.approx(100, abs=.1)
        assert math.sqrt((r - mean)**2 @ part) == pytest.approx(20, rel=.01)
    r, part = sa.sizes("lognormal", {"radius": 100., "width": .4, "smallest": 30.})
    x = np.log((r - 30) / 100)
    assert part @ x == pytest.approx(0, abs=1e-9)
    assert math.sqrt(part @ x**2) == pytest.approx(.4, rel=.001)
    r, part = sa.sizes("ripening", {"radius": 100.})
    number = part / r**3
    assert number @ r / number.sum() == pytest.approx(100, rel=.003)
    assert r.max() < 150


# How they stand --------------------------------------------------------------------------------
def test_hard_spheres():
    x = np.array([1e-3, 3., 7., 12.])
    for f in (.05, .3, .5):
        s = sa.baxter(x, f)
        assert s[0] == pytest.approx((1 - f)**4 / (1 + 2 * f)**2, rel=1e-5)
        assert np.allclose(sa.baxter(x, f, 1e5), s, rtol=1e-4)
    # few of them: 1 - 8 f times the transform of a sphere of twice the radius
    assert np.allclose(1 - sa.baxter(x, 1e-6),
                       [8e-6 * (ball(t) if t > .01 else 1) for t in x], rtol=1e-4)
    # small x has terms of its own
    assert np.allclose(sa.baxter(np.array([.0999999]), .4), sa.baxter(np.array([.1000001]), .4),
                       rtol=1e-6)


def test_sticky_spheres():
    """The second virial coefficient is that of hard spheres times 1 - 1 / (4 tau)."""
    for tau in (.15, .25, 1.):
        s = sa.baxter(np.array([1e-3]), 1e-6, tau)[0]
        assert 1 / s - 1 == pytest.approx(8e-6 * (1 - 1 / (4 * tau)), abs=2e-10)
    with pytest.raises(ValueError, match="no such liquid"):
        sa.baxter(Q, .2, .05)


# Curves, slits ---------------------------------------------------------------------------------
def test_unified_ends():
    p = {"guinier": 50., "gyration": 80., "porod": 1e-5, "power": 4., "cutoff": 0.}
    low, high = np.array([1e-4, 2e-3]), np.array([.5, 1.])
    y = sa.curve(low, "unified", p)
    assert np.log(y[0] / y[1]) == pytest.approx((low[1]**2 - low[0]**2) * 80**2 / 3, rel=.02)
    assert np.allclose(sa.curve(high, "unified", p), 1e-5 / high**4, rtol=1e-6)
    x = np.linspace(-20, 20.2, 100001)
    for part in (0., .4):
        y = sa.curve(x, "peak", {"area": 3., "position": .1, "fwhm": .02, "lorentz": part})
        assert y.sum() * (x[1] - x[0]) == pytest.approx(3, rel=2e-3)


def test_slit():
    """A power law through a slit is known in closed form."""
    q, s = np.array([.01, .05, .3]), .12
    want = (s / (2 * q**2 * (q**2 + s**2)) + np.arctan(s / q) / (2 * q**3)) / s
    model = sa.Model.of({"slit": s, "components": {"a": {"type": "porod", "porod": 1.0}}})
    assert np.allclose(model(q), want, rtol=1e-3)


# Fits ------------------------------------------------------------------------------------------
SILICA = {"substances": {"silica": {"formula": "SiO2", "density": 2.2},
                         "water": {"formula": "H2O", "density": 1.0}}, "matrix": "water"}


def simulated(model, noise, seed=1, q=Q):
    y = model(q)
    esd = noise * y
    return sa.Data(q, y + esd * np.random.default_rng(seed).normal(size=len(q)), esd)


def test_fit_finds_what_was_put_in():
    true = {"volume": .1, "radius": 70., "width": .12, "packed": .2, "contact": 80.}
    doc = {**SILICA, "background": .05, "free": ["background", "s:*"],
           "components": {"s": {"of": "silica", "packing": "hard", **true}}}
    model = sa.Model.of(doc)
    assert model.free == ["background", *(f"s:{k}" for k in ("volume", "radius", "width",
                                                             "packed", "contact"))]
    data = simulated(model, .02)
    for k, by in zip(true, (1.3, .93, 1.4, .8, 1.06)):
        doc["components"]["s"][k] = true[k] * by
    model = sa.Model.of(doc)
    fit = sa.fit(model, data)
    assert fit.converged and .8 < fit.goof < 1.2 and fit.Rwp < .025
    for k, v in true.items():
        assert abs(model.get(f"s:{k}") - v) < 4 * fit.esds[f"s:{k}"] < .2 * v
    # the document goes on from there, and what was not written is free by its name alone
    again = sa.Model.of(sa.updated(doc, model))
    assert np.allclose(again(Q), fit.calculated, rtol=1e-6)
    assert "s:smallest" in sa.Model.of({**doc, "free": ["s:smallest"]}).free


def test_a_step_into_an_impossible_liquid(monkeypatch):
    """Strongly sticky spheres: the fit goes round what has no solution."""
    doc = {**SILICA, "free": ["s:packed", "s:stick"], "components": {"s": {
        "of": "silica", "type": "single", "volume": .1, "radius": 50., "packing": "sticky",
        "packed": .1, "contact": 50., "stick": .11}}}
    model = sa.Model.of(doc)
    data = simulated(model, .01)
    doc["components"]["s"].update(packed=.05, stick=.3)
    fit = sa.fit(sa.Model.of(doc), data)
    assert fit.model.get("s:stick") == pytest.approx(.11, abs=4 * fit.esds["s:stick"])


@pytest.mark.parametrize("change, words", [
    ({"componets": {}}, "unknown componets"), ({"components": {}}, "components are missing"),
    ({"radiation": "light"}, "xray or neutron"), ({"matrix": "oil"}, "substance oil"),
    ({"free": ["b:*"]}, "fits none of"),
    ({"components": {"a": {"type": "cube"}}}, "type is one of"),
    ({"components": {"a": {"volume": 1}}}, "'of' names"),
    ({"components": {"a": {"of": "silica", "volume": 1}}}, "radius is missing"),
    ({"components": {"a": {"of": "silica", "volume": 1, "radius": -3}}}, "must be positive"),
    ({"components": {"a": {"of": "silica", "volume": 1, "radius": 3, "stick": 1}}}, "has no stick"),
    ({"components": {"a": {"of": "silica", "shape": "egg"}}}, "shape is one of"),
    ({"components": {"a": {"of": "silica", "packing": "bcc"}}}, "packing is one of"),
    ({"components": {"a": {"type": "porod", "of": "silica"}}}, "is for particles"),
    ({"components": {"a": {"of": "water", "volume": 1, "radius": 3, "shape": "shell"}}},
     "no contrast"),
    ({"substances": {"silica": {"formula": "SiO2"}, "water": {"sld": 1}}}, "formula and density")])
def test_models_that_are_refused(change, words):
    doc = {**SILICA, "components": {"a": {"of": "silica", "volume": .1, "radius": 3}}, **change}
    with pytest.raises(ValueError, match=words):
        sa.Model.of(doc)


# Sizes -----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def two():
    model = sa.Model.of({"substances": {"a": {"sld": 30}}, "background": .1, "components": {
        "small": {"of": "a", "volume": .002, "radius": 50., "width": .2},
        "large": {"of": "a", "volume": .008, "radius": 400., "width": .2}}})
    return simulated(model, .03, 3, np.geomspace(.002, .3, 100))


@pytest.mark.parametrize("method", sizes.METHODS)
def test_two_humps(two, method):
    s = sizes.find(two, 900., np.geomspace(20, 4000, 81), method, .1)
    assert s.volume.sum() == pytest.approx(.01, rel=.04) and (s.volume >= 0).all()
    assert s.chi2 < 1.02 * len(two.q)
    if method == "nnls":
        return                              # spikes, as is well known
    assert s.reached
    found = {round(math.log(m / 100) / math.log(8)): (m, v) for _, m, _, v in sizes.humps(s)}
    assert found[0][0] == pytest.approx(100, rel=.1) and found[1][0] == pytest.approx(800, rel=.05)
    assert found[0][1] == pytest.approx(.002, rel=.15) and found[1][1] == pytest.approx(.008,
                                                                                       rel=.1)


def test_what_cannot_be_reached(two):
    edges = np.geomspace(20, 300, 41)       # the large ones are left out
    assert not sizes.find(two, 900., edges, "maxent", .1).reached
    assert sizes.least(two, 900., edges, .1) > 10 * len(two.q)


# Commands --------------------------------------------------------------------------------------
def write(path, data):
    np.savetxt(path, np.c_[data.q, data.y, data.esd])
    return str(path)


def test_from_sizes_to_a_model(two, tmp_path, capsys):
    name = write(tmp_path / "two.dat", two)
    assert main(["sizes", name, "--contrast", "900", "--background", ".1", "--diameters", "20",
                 "4000", "--bins", "80"]) == 0
    assert "volume of the particles 0.0" in capsys.readouterr().out
    assert main(["small-angle", str(tmp_path / "two_sizes.yaml")]) == 0
    doc = yaml.safe_load((tmp_path / "two_sizes_fitted.yaml").read_text())
    big = max(doc["components"].values(), key=lambda c: c["volume"])
    assert big["radius"] == pytest.approx(400, rel=.02) and (
        big["volume"] == pytest.approx(.008, rel=.05))
    assert all((tmp_path / f).exists() for f in ("two_sizes.png", "two_sizes.txt",
                                                 "two_sizes_fitted.png", "two_sizes_fitted.txt"))
    capsys.readouterr()
    assert main(["sizes", name, "--contrast", "900", "--background", ".1", "--diameters", "20",
                 "300", "--bins", "40"]) == 1
    out = capsys.readouterr().out
    more = out.split("--errors ")[1].split()[0]
    assert "DOES NOT FIT" in out
    assert main(["sizes", name, "--contrast", "900", "--background", ".1", "--diameters", "20",
                 "300", "--bins", "40", "--errors", more]) == 0
    capsys.readouterr()
    for args, words in ((["--formula", "SiO2"], "both its formula"), ([], "give --formula"),
                        (["--contrast", "9", "--bins", "2"], "three or more"),
                        (["--contrast", "9", "--diameters", "9", "2"], "smallest and the largest")):
        assert main(["sizes", name, *args]) == 2 and words in capsys.readouterr().err


def test_a_series(tmp_path, capsys):
    """Volumes that grow with the concentration lie on a line."""
    doc = {**SILICA, "background": .05, "free": ["s:volume", "s:radius"],
           "components": {"s": {"of": "silica", "volume": .01, "radius": 60., "width": .1}}}
    model, names, cs = sa.Model.of(doc), [], (1., 2., 4., 8.)
    for k, c in enumerate(cs):
        model.set("s:volume", .004 * c)
        names.append(write(tmp_path / f"c{k}.dat", simulated(model, .02, k)))
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(doc))
    base = ["small-angle", str(tmp_path / "m.yaml")]
    assert main([*base, *names, "--values", *map(str, cs), "--by", "g/l", "--line", "s:volume",
                 "-o", str(tmp_path / "out")]) == 0
    line = capsys.readouterr().out.split("s:volume = ")[1]
    assert float(line.split("(")[0]) == pytest.approx(.004, rel=.01)
    table = np.loadtxt(tmp_path / "out.txt")
    assert np.allclose(table[:, 1], .004 * table[:, 0], rtol=.02)
    assert np.allclose(table[:, 2], 60, atol=.5)
    assert (tmp_path / "out.png").exists() and (tmp_path / "out_c3.yaml").exists()
    for args, words in (([], "'file' is missing"), ([*names, "--values", "1"], "one number for"),
                        ([*names, "--line", "s:width"], "is not free"),
                        ([names[0], "--free", "x"], "fits none of")):
        assert main([*base, *args]) == 2 and words in capsys.readouterr().err
    assert main([*base, names[0], "--free", "-o", str(tmp_path / "only")]) == 0  # calculate


def test_absolute_scale(tmp_path, capsys):
    q = np.linspace(.01, .3, 60)
    y = 30 * np.exp(-(q * 9)**2)
    known = write(tmp_path / "known.txt", sa.Data(q[::3], y[::3], .02 * y[::3]))
    seen = write(tmp_path / "seen.dat", sa.Data(q, y * 400, 4 * y))
    more = write(tmp_path / "more.dat", sa.Data(q, y * 400 * 8 * .5, y))
    assert main(["absolute", known, seen, more, "--longer", "8", "-o", str(tmp_path / "a")]) == 0
    assert "scale 0.0025" in capsys.readouterr().out
    assert np.allclose(np.loadtxt(tmp_path / "a/seen_absolute.dat")[:, 1], y, rtol=2e-3)
    assert np.allclose(np.loadtxt(tmp_path / "a/more_absolute.dat")[:, 1], y / 2, rtol=2e-3)
    assert main(["absolute", known, seen, "--limits", ".4", ".5"]) == 2


def test_images_of_small_angles(tmp_path, capsys):
    """Silver behenate on a round detector gives its place; then points even in log Q."""
    pixel, x0, y0, distance, wave = .2, 48., 57., 600., 1.
    i, j = np.meshgrid(np.arange(560) + .5, np.arange(520) + .5)
    r = np.hypot(i * pixel - x0, j * pixel - y0)
    q = 4 * np.pi / wave * np.sin(np.arctan(r / distance) / 2)
    y = 20. + 2000 * np.exp(-(q * 40)**2)
    for n in range(1, 8):
        y += 400 / n * np.exp(-.5 * ((q - 2 * np.pi * n / 58.38) / .0015)**2)
    rng, disc = np.random.default_rng(4), np.hypot(i - 280, j - 260) < 255
    image = np.where(disc, 1 + rng.poisson(y), 0).astype(np.uint16)
    name = tiff(tmp_path / "beh.tif", image)
    assert main(["image-calibrate", name, "--sample", "AgBe", "--pixel", str(pixel), "--wavelength",
                 "1", "--mask", "below 1", "--shortest", "8", "-o", str(tmp_path / "det")]) == 0
    text = (tmp_path / "det.yaml").read_text()
    found = yaml.safe_load(text)["detector"] if "detector" in text else yaml.safe_load(text)
    assert found["distance"] == pytest.approx(distance, rel=5e-4)
    capsys.readouterr()
    smooth = tiff(tmp_path / "flat.tif", np.where(disc, 10000 / (1 + (q / .05)**2), 0))
    base = ["image-integrate", str(tmp_path / "det.yaml"), smooth, "--pixel", str(pixel),
            "--no-solid-angle"]
    assert main([*base, "--q", ".02", ".5", "--log", "--bins", "50", "-o",
                 str(tmp_path / "s")]) == 0
    got = sa.read(tmp_path / "s.dat")
    assert got.found["wavelength"] == 1 and len(got.q) == 50
    assert np.allclose(np.diff(np.log(got.q)), math.log(25) / 50, rtol=.01)
    assert np.allclose(got.y, 10000 / (1 + (got.q / .05)**2), rtol=.004)
    # a slab at right angles that lets half of the beam through
    assert main([*base, "--q", ".02", ".5", "--bins", "80", "--transmission", ".5", "-o",
                 str(tmp_path / "t")]) == 0
    half = sa.read(tmp_path / "t.dat")
    assert np.allclose(np.diff(half.q), .48 / 80, rtol=.01)
    assert np.allclose(half.y, 2 * 10000 / (1 + (half.q / .05)**2), rtol=.006)
    capsys.readouterr()
    for args, words in ((["--q", ".1", ".2", "--limits", "1", "2"], "not both"),
                        (["--log"], "--log goes with"), (["--q", ".2", ".1"], "rising"),
                        (["--q", "5", "6"], "the detector ends"),
                        (["--transmission", "2"], "between 0 and 1"),
                        (["--transmission", ".2", ".3"], "one for each image")):
        assert main([*base, *args]) == 2 and words in capsys.readouterr().err


def test_marccd_says_how_large_its_pixels_are(tmp_path):
    name = tiff(tmp_path / "a.tif", np.zeros((40, 50), np.uint16))
    data = bytearray((tmp_path / "a.tif").read_bytes())
    data[1028:1032] = b"MMX\0"
    data[1796:1804] = struct.pack("<2i", 158000, 79000)
    (tmp_path / "a.tif").write_bytes(bytes(data))
    assert area.read(name).pixel == (.158, .079)
