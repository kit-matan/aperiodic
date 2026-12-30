"""Reflectometry: layers, resolution, spins, files, fits and the commands."""
import math
import re

import h5py
import numpy as np
import pytest
import yaml

from aperiodic import reflectometry as mirror
from aperiodic.__main__ import main

Q = np.linspace(.006, .4, 160)
SI, NI, D2O = 2.0729, 9.406, 6.361


def slab(q, rho, field=((0, 0),), thickness=()):
    """The reflected waves of sharp layers from the conditions at every interface written as one
    set of linear equations: |r|^2 [after, before]. An independent way to what the module does."""
    pauli = np.array([[[0, 1], [1, 0]], [[1, 0], [0, -1]]])
    field = field if len(field) == len(rho) else [(0, 0)] * len(rho)
    out = np.empty((len(q), 2, 2))
    N = len(rho) - 1                                    # interfaces
    for j, Qz in enumerate(q):
        waves = []
        for r, (across, along) in zip(rho, field):
            H = np.conj(r - rho[0]) * np.eye(2) + across * pauli[0] + along * pauli[1]
            k2, V = np.linalg.eig((Qz**2 / 4) * np.eye(2) - 4e-6 * np.pi * H)
            k = np.sqrt(k2 + 0j)
            waves.append((np.where(k.imag < 0, -k, k), V))
        # unknown: up-going in 0, both in the layers, down-going in the substrate
        A, B = np.zeros((4 * N, 4 * N), complex), np.zeros((4 * N, 2), complex)
        for n in range(N):
            d = thickness[n - 1] if n else 0.0
            for side, (k, V), sign, z in ((n, waves[n], 1, d), (n + 1, waves[n + 1], -1, 0.0)):
                for way in (1, -1):                     # 1: into the depth
                    block = np.r_[V * np.exp(way * 1j * k * z), way * V * k
                                  * np.exp(way * 1j * k * z)] * sign
                    rows = slice(4 * n, 4 * n + 4)
                    if side == 0 and way == 1:
                        B[rows] = -block @ np.linalg.inv(V)
                    elif side < N or way == 1:
                        start = 0 if side == 0 else 4 * side - 2 + (0 if way == 1 else 2)
                        A[rows, start:start + 2] = block
        out[j] = np.abs(waves[0][1] @ np.linalg.solve(A, B)[:2])**2
    return out


# Layers ----------------------------------------------------------------------------------------
def test_a_surface():
    """Fresnel's formula, and all of the beam below the critical angle."""
    critical = 4 * math.sqrt(math.pi * NI * 1e-6)
    r = mirror.reflectivity(Q, [0, 0], [0, NI])
    inside = np.sqrt(np.maximum(Q**2 - critical**2, 0))
    assert np.allclose(r, ((Q - inside) / (Q + inside))**2, rtol=1e-10)
    assert np.allclose(r[Q < critical], 1)
    # Nevot and Croce
    rough = mirror.reflectivity(Q, [0, 0], [0, NI], [0, 7])
    far = Q > critical
    assert np.allclose(rough[far], (r * np.exp(-Q * inside * 49))[far], rtol=1e-10)


def test_a_film():
    d, k0 = 137.0, Q / 2 + 0j
    k = [np.sqrt(k0**2 - 4e-6 * np.pi * v) for v in (0, 5 - .3j, SI)]
    a, b = (k[0] - k[1]) / (k[0] + k[1]), (k[1] - k[2]) / (k[1] + k[2])
    turn = np.exp(2j * np.where(k[1].imag < 0, -k[1], k[1]) * d)
    # absorption takes away: the imaginary part of rho is positive
    assert np.allclose(mirror.reflectivity(Q, [0, d, 0], [0, 5 + .3j, SI]),
                       np.abs((a + b * turn) / (1 + a * b * turn))**2, rtol=1e-6)


def test_layers_against_linear_equations():
    rho, d = [SI, 3.47 + .02j, NI, .3, D2O], [12, 90, 240]
    assert np.allclose(mirror.reflectivity(Q, [0, *d, 0], rho),
                       slab(Q, rho, thickness=d)[:, 0, 0], rtol=1e-7)


def test_a_multilayer_repeats():
    """The first Bragg reflection of a mirror, and that remembering changes nothing."""
    d, rho = [0, *[30, 40] * 12, 0], [0, *[NI, -1.9] * 12, SI]
    r = mirror.reflectivity(Q, d, rho, [0, *[4, 5] * 12, 3])
    top = Q[np.argmax(np.where(Q > .06, r, 0))]
    mean = (30 * NI - 40 * 1.9) / 70
    assert math.sqrt((2 * math.pi / 70)**2 + 16e-6 * math.pi * mean) == pytest.approx(top, abs=.003)
    other = np.array(rho) + 1e-9 * np.arange(len(rho))  # no two alike
    assert np.allclose(r, mirror.reflectivity(Q, d, other, [0, *[4, 5] * 12, 3]), rtol=1e-5)


def test_a_smooth_profile():
    """Thin slices give what the formula for a rough interface does while it is thin."""
    d, rho, rough = [0, 400, 0], [0, 4, SI], [0, 3, 4]
    t, (steps,) = mirror.sliced(d, [rho], rough)
    assert t[0] == t[-1] == 0 and steps[0] == 0 and steps[-1] == SI
    assert t.sum() == pytest.approx(400 + 4.5 * 7)
    few = mirror.reflectivity(Q, t, steps)
    assert np.allclose(few, mirror.reflectivity(Q, d, rho, rough), rtol=.01)
    t, (steps,) = mirror.sliced(d, [rho], rough, 25)
    assert np.allclose(few, mirror.reflectivity(Q, t, steps), rtol=2e-4)
    sharp = mirror.sliced(d, [rho], [0, 0, 0])
    assert np.allclose(sharp[0], d) and np.allclose(sharp[1][0], rho)


# Spins -----------------------------------------------------------------------------------------
def test_spins_along_the_field():
    d, rho, m = [0, 60, 150, 0], np.array([0, 6.3, 8.02, SI]), np.array([0, 0, 5.0, 0])
    R = mirror.spin_reflectivity(Q, d, rho, 0 * m, m)
    assert np.allclose(R[0], mirror.reflectivity(Q, d, rho + m), rtol=1e-8)
    assert np.allclose(R[3], mirror.reflectivity(Q, d, rho - m), rtol=1e-8)
    assert np.abs(R[1:3]).max() < 1e-25


def test_spins_that_turn():
    d, rho = [80, 120, 50], [0, 8 + .01j, 6, 9, SI]
    field = [(0, 0), (3, 2), (-1, 4), (0, -3.5), (0, 0)]
    across, along = np.array(field).T
    R = mirror.spin_reflectivity(Q, [0, *d, 0], rho, across, along)
    exact = slab(Q, rho, field, d)
    for mine, (after, before) in zip(R, ((0, 0), (1, 0), (0, 1), (1, 1))):
        assert np.allclose(mine, exact[:, after, before], rtol=1e-6, atol=1e-14)
    assert R[1].max() > 1e-3
    # all magnetisations across the field are no different for the two spins
    R = mirror.spin_reflectivity(Q, [0, *d, 0], rho, along, 0 * along)
    assert np.allclose(R[0], R[3], rtol=1e-8)


def test_what_an_imperfect_polarizer_counts():
    doc = model()
    doc["data"] = {"a": {"spin": "+-", "wavelength": 5, "polarizer": .9, "analyzer": .8}}
    doc["layers"][1].update(magnetic=2, angle=30)
    m = mirror.Model(doc)
    R = {}
    for spin in ("++", "+-", "-+", "--"):
        m.beams["a"].spin = spin
        m.beams["a"].values.update(polarizer=1, analyzer=1)
        R[spin] = m("a", Q)
    m.beams["a"].spin = "+-"
    m.beams["a"].values.update(polarizer=.9, analyzer=.8)
    assert np.allclose(m("a", Q), .95 * .9 * R["+-"] + .95 * .1 * R["++"] + .05 * .9 * R["--"]
                       + .05 * .1 * R["-+"], rtol=1e-10)
    m.beams["a"].spin = "+"
    m.beams["a"].values["polarizer"] = 1
    assert np.allclose(m("a", Q), R["++"] + R["+-"])
    m.beams["a"].spin = None
    assert np.allclose(m("a", Q), sum(R.values()) / 2)


# Resolution ------------------------------------------------------------------------------------
@pytest.mark.parametrize("points, share", [(25, False), (400, True)])
def test_resolution(points, share):
    def curve(q):
        return mirror.reflectivity(q, [0, 300, 0], [0, 4, SI], [0, 4, 4])
    q = np.linspace(.02, .2, points)
    s = .02 * q
    n = 45 + 2 * int(s.max() * 300 * 3.1)
    assert (mirror._shared(q.tobytes(), s.tobytes(), n)[0] is not None) == share
    x = np.linspace(-6, 6, 4001)
    w = np.exp(-x * x / 2)
    exact = np.array([curve(a + b * x) @ w / w.sum() for a, b in zip(q, s)])
    assert np.allclose(mirror.smeared(curve, q, s, n), exact, rtol=2e-3)
    assert not np.allclose(curve(q), exact, rtol=.05)
    # the order of the points does not matter
    turn = np.random.default_rng(1).permutation(points)
    assert np.allclose(mirror.smeared(curve, q[turn], s[turn], n), exact[turn], rtol=2e-3)


def test_widths_and_footprint():
    doc = model()
    doc["data"]["a"].update(wavelength=4.75, resolution=.05, divergence=.1, sample=20, beam=.5)
    m = mirror.Model(doc)
    q = np.array([.02, .1])
    angle = np.arcsin(q * 4.75 / 4 / np.pi)
    wide = np.hypot(.05 * q, 4 * np.pi / 4.75 * np.cos(angle) * math.radians(.1))
    assert np.allclose(m.sigma(q, m.beams["a"]) * mirror.FWHM, wide)
    # a slit of the shape of a Gaussian: the part within +- half of the shadow of the sample
    shadow, s = 20 * np.sin(angle), .5 / mirror.FWHM
    x = np.linspace(-.5, .5, 20001)
    part = [np.trapezoid(np.exp(-(x * w / s)**2 / 2), x * w) / s / math.sqrt(2 * math.pi)
            for w in shadow]
    assert np.allclose(m.footprint(q, m.beams["a"]), part, rtol=1e-5)


# The model -------------------------------------------------------------------------------------
def model():
    return {"data": {"a": {"background": 1e-6}},
            "substances": {"film": {"sld": 4.0}, "silicon": {"formula": "Si", "density": 2.329},
                           "heavy": {"sld": D2O}, "light": {"sld": -.56}},
            "layers": [{"name": "air", "of": "vacuum"},
                       {"name": "film", "thickness": 200, "roughness": 5},
                       {"name": "silicon", "roughness": 3}]}


def test_densities_of_a_model():
    doc = model()
    doc["data"]["b"] = {"radiation": "xray", "wavelength": 1.5406}
    doc["substances"]["film"] = {"neutron": 4, "xray": 12}
    doc["layers"][1].update(solvent="heavy", share=.25)
    doc["data"]["a"]["swap"] = {"heavy": "light"}
    doc["substances"]["heavy"] = {"neutron": D2O, "xray": 9.4}
    m = mirror.Model(doc)
    t, rho, s, _, _ = m.stack(m.beams["a"])
    assert t.tolist() == [0, 200, 0] and s.tolist() == [0, 5, 3]
    assert rho[1].real == pytest.approx(.75 * 4 - .25 * .56)
    assert rho[2].real == pytest.approx(SI, abs=2e-3)
    _, rho, *_ = m.stack(m.beams["b"])
    assert rho[1].real == pytest.approx(.75 * 12 + .25 * 9.4)
    assert rho[2] == pytest.approx(20.07 + .46j, abs=.03)


def test_magnetisation():
    doc = model()
    doc["substances"]["film"] = {"formula": "Fe", "density": 7.874}
    doc["layers"][1]["magnetic"] = 5.0
    (field, moment), = mirror.Model(doc).moments().values()
    assert field == pytest.approx(1720, rel=.02)        # iron: 1714 kA/m, 2.2 Bohr magnetons
    assert moment == pytest.approx(2.2, rel=.02)


def test_names_and_links():
    doc = model()
    doc["layers"][1:2] = [{"repeat": 3, "layers": [doc["layers"][1], {
        "name": "gap", "of": "light", "thickness": 20}]}]
    doc["free"] = ["film:*", "a:*"]
    doc["same"] = {"gap:thickness": "0.1 * film:thickness + 3", "gap:roughness": "film:roughness"}
    m = mirror.Model(doc)
    assert m.flat == ["air", *["film", "gap"] * 3, "silicon"]
    assert set(m.free) == {"film:thickness", "film:roughness", "film:sld", "a:scale",
                           "a:background"}
    assert m.get("gap:thickness") == 23 and m.get("gap:roughness") == 5
    m.set("film:thickness", 100)
    m.tie()
    assert m.stack(m.beams["a"])[0].tolist() == [0, *[100, 13] * 3, 0]


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(what=1), "unknown what"),
    (lambda d: d["layers"][1].update(of="gold"), "gold is not among the substances"),
    (lambda d: d["layers"][1].update(share=.3), "share is that of the solvent"),
    (lambda d: d["layers"][1].update(thickness=-3), "thickness cannot be -3"),
    (lambda d: d["layers"][1].update(name="air", of="film"), "two layers air"),
    (lambda d: d["layers"][0].update(magnetic=1), "cannot be magnetic"),
    (lambda d: d["substances"].update(film={"formula": "Si"}), "give formula and density"),
    (lambda d: d["substances"].update(film={"xray": 5}), "its neutron density is missing"),
    (lambda d: d["data"]["a"].update(divergence=.1), "needs the wavelength"),
    (lambda d: d["data"]["a"].update(sample=10, wavelength=5), "a footprint needs"),
    (lambda d: d["data"]["a"].update(spin="left"), "spin is one of"),
    (lambda d: d.update(free=["film:colour"]), "fits none of"),
    (lambda d: d.update(interfaces="smooth"), "rough or sliced"),
    (lambda d: d.update(between={"film:sld": [5, 2]}), "smaller value stands first"),
    (lambda d: d.update(same={"film:sld": "3 * nothing:sld"}), "not a sum of values"),
    (lambda d: d.update(layers=[]), "layers is a list")])
def test_what_is_refused(change, message):
    doc = model()
    change(doc)
    with pytest.raises(ValueError, match=message):
        mirror.Model(doc)


# Files -----------------------------------------------------------------------------------------
ORSO = """# # ORSO reflectivity data file | 1.0 standard | YAML encoding | https://www.reflectometry.org/
# data_source:
#   experiment: {title: a film, probe: x-ray}
#   measurement:
#     instrument_settings:
#       wavelength: {magnitude: 0.475, unit: nm}
#       polarization: po
# data_set: up
# columns:
# - {name: Qz, unit: 1/nm}
# - {name: R}
# - {error_of: Qz, error_type: resolution, value_is: FWHM}
# - {error_of: R, error_type: uncertainty, value_is: sigma}
0.1 1.0 0.002 0.01
0.2 0.5 0.003 0.02
0.3 0.1 0.004 0.03
# data_set: down
# data_source:
#   measurement:
#     instrument_settings:
#       polarization: mo
0.1 1.0 0.002 0.01
0.2 0.4 0.003 0.02
0.3 0.2 0.004 0.03
"""


def test_the_text_of_orso(tmp_path):
    f = tmp_path / "a.ort"
    f.write_text(ORSO)
    up, down = mirror.read_all(f)
    assert (up.spin, down.spin) == ("+", "-") and up.found["wavelength"] == pytest.approx(4.75)
    d = mirror.read(f, {"set": "down"})
    assert np.allclose(d.q, [.01, .02, .03]) and np.allclose(d.y, [1, .4, .2])
    assert np.allclose(d.esd, [.01, .02, .03])
    assert np.allclose(d.sigma, np.array([.0002, .0003, .0004]) / mirror.FWHM)
    with pytest.raises(ValueError, match="no set side among up, down"):
        mirror.read(f, {"set": "side"})


def test_the_binary_of_orso(tmp_path):
    f = tmp_path / "a.orb"
    with h5py.File(f, "w") as fh:
        entry = fh.create_group("first")
        names = (("Qz", None), ("R", None), ("", "R"), ("", "Qz"))
        for n, (values, (name, of)) in enumerate(zip(np.arange(12.).reshape(4, 3) + 1, names)):
            v = entry.create_dataset(f"data/c{n}", data=values)
            v.attrs["sequence_index"] = n
            c = entry.create_group(f"info/columns/c{n}")
            c.attrs["sequence_index"] = n
            if of:
                c["error_of"] = of
            else:
                c["name"], c["unit"] = name, "1/angstrom"
        entry["info/data_source/measurement/instrument_settings/polarization"] = "mm"
    d, = mirror.read_all(f)
    assert d.spin == "--" and d.q.tolist() == [1, 2, 3] and d.sigma.tolist() == [10, 11, 12]


def test_columns(tmp_path):
    f = tmp_path / "a.dat"
    f.write_bytes(b"Q (1/A)\tR\tdR\tdq(FWHM, 1/A)\r0.01\t1\t.1\t.002\r0.02\t.5\t.1\t.004\r"
                  b"0.03\t.2\t.1\t.006\r")
    d = mirror.read(f)
    assert np.allclose(d.sigma * mirror.FWHM, [.002, .004, .006])
    assert mirror.read(f, {"dq": "none"}).sigma is None
    d = mirror.read(f, {"systematic": .1, "errors": 2, "limits": [.005, .04]})
    assert np.allclose(d.esd, np.hypot(.2, .1 * d.y))
    f.write_text("\n".join(f"{a} {r} 0.001" for a, r in ((1.0, .5), (.5, 1), (2, .1))))
    d = mirror.read(f, {"across": "theta", "wavelength": 1.54})
    assert np.allclose(d.q, 4 * np.pi * np.sin(np.radians([.5, 1, 2])) / 1.54)
    assert d.y.tolist() == [1, .5, .1]
    d = mirror.read(f, {"column": "dq"})
    assert np.allclose(d.sigma, .001) and np.allclose(d.esd, .05 * d.y) and d.found["guessed"]
    with pytest.raises(ValueError, match="need the wavelength"):
        mirror.read(f, {"across": "2theta"})


# Fits ------------------------------------------------------------------------------------------
def measured(doc, seed=0, part=.02, n=120):
    """Data of the model with noise."""
    m, rng, out = mirror.Model(doc), np.random.default_rng(seed), {}
    q = np.geomspace(.008, .25, n)
    for name in m.beams:
        y = m(name, q, .02 * q)
        esd = np.hypot(part * y, 2e-7)
        out[name] = mirror.Data(q, rng.normal(y, esd), esd, .02 * q, name)
    return out


def test_two_contrasts_together():
    doc = model()
    doc["data"] = {"heavy": {"background": 1e-6}, "light": {"background": 2e-6,
                                                            "swap": {"heavy": "light"}}}
    doc["layers"] = ["silicon", {"name": "film", "thickness": 200, "roughness": 6,
                                 "solvent": "heavy", "share": .2}, {"name": "heavy", "roughness": 4}]
    data = measured(doc)
    doc["free"] = ["film:*", "heavy:roughness", "*:background"]
    doc["layers"][1].update(thickness=192, share=.1, roughness=4)
    doc["substances"]["film"]["sld"] = 3.5
    m = mirror.Model(doc)
    f = mirror.fit(m, data)
    assert f.converged and f.goof == pytest.approx(1, abs=.15)
    for name, true in (("film:thickness", 200), ("film:share", .2), ("film:sld", 4),
                       ("film:roughness", 6), ("heavy:roughness", 4), ("light:background", 2e-6)):
        assert abs(m.get(name) - true) < 4 * f.esds[name] and f.esds[name] < .1 * true


def test_a_search_finds_a_far_thickness():
    doc = model()
    doc["layers"][1]["thickness"] = 640
    data = measured(doc)
    doc["layers"][1]["thickness"] = 450
    doc["free"] = ["film:thickness", "film:sld"]
    doc["between"] = {"film:thickness": [300, 1000]}
    assert mirror.fit(mirror.Model(doc), data).goof > 5
    m = mirror.Model(doc)
    mirror.search(m, data, 1, 40)
    f = mirror.fit(m, data)
    assert f.goof < 1.2 and m.get("film:thickness") == pytest.approx(640, abs=1)


def test_the_level_of_counts():
    doc = model()
    data = measured(doc)
    d = data["a"]
    d.y, d.esd = d.y * 3e5, d.esd * 3e5
    doc["free"] = ["a:scale", "a:background", "film:thickness"]
    doc["layers"][1]["thickness"] = 196
    m = mirror.Model(doc)
    mirror.level(m, data, ["a"])
    assert m.get("a:scale") == pytest.approx(3e5, rel=.1)
    f = mirror.fit(m, data)
    assert m.get("a:scale") == pytest.approx(3e5, rel=.01) and f.goof < 1.2
    assert m.get("a:background") == pytest.approx(.3, abs=4 * f.esds["a:background"])


def test_what_follows_has_an_esd():
    doc = model()
    data = measured(doc)
    doc["free"] = ["film:roughness"]
    doc["same"] = {"silicon:roughness": "0.5 * film:roughness"}
    f = mirror.fit(mirror.Model(doc), data)
    assert f.esds["silicon:roughness"] == pytest.approx(f.esds["film:roughness"] / 2)


def test_fringes_and_stitching():
    q = np.linspace(.02, .3, 400)
    y = mirror.reflectivity(q, [0, 310, 0], [0, 4.5, SI], [0, 3, 3])
    critical = 4 * math.sqrt(math.pi * 4.5e-6)
    d, height = mirror.fringes(mirror.Data(q, y), critical)
    assert mirror.tops(d, height)[0][0] == pytest.approx(310, rel=.03)
    with pytest.raises(ValueError, match="fewer than ten"):
        mirror.fringes(mirror.Data(q[:5], y[:5]))
    parts = [mirror.Data(q[a:b], y[a:b] * k, .01 * y[a:b] * k, .02 * q[a:b])
             for a, b, k in ((250, 400, 40.), (0, 150, .5), (120, 280, 7.))]
    parts, factors, done = mirror.stitched(parts)
    assert np.allclose([k for k, _, _ in factors], [1, .5 / 7, .5 / 40], rtol=1e-3)
    assert np.allclose(done.y, .5 * np.interp(done.q, q, y), rtol=2e-3)
    with pytest.raises(ValueError, match="fewer than two points"):
        mirror.stitched([parts[0], parts[2]])


# Commands --------------------------------------------------------------------------------------
@pytest.fixture
def film(tmp_path):
    doc = model()
    doc["data"]["a"].update(range=[.008, .25, 150], resolution=.047, wavelength=5)
    f = tmp_path / "film.yaml"
    f.write_text(yaml.safe_dump(doc))
    return f


def test_simulate_and_fit(film, tmp_path, capsys):
    assert main(["reflectivity", str(film), "--noise", ".02", "-o", str(tmp_path / "sim")]) == 0
    table = np.loadtxt(tmp_path / "sim_a.txt")
    assert table.shape == (150, 4) and (tmp_path / "sim.png").exists()
    doc = yaml.safe_load(film.read_text())
    doc["data"]["a"] = {"file": "sim_a.txt", "dq": "sigma", "background": 0}
    doc["layers"][1]["thickness"] = 195
    doc["free"] = ["film:thickness", "film:roughness", "a:background"]
    film.write_text(yaml.safe_dump(doc))
    capsys.readouterr()
    (tmp_path / "out").mkdir()
    out = tmp_path / "out" / "fit"
    assert main(["reflectivity", str(film), "-o", str(out)]) == 0
    said = capsys.readouterr().out
    assert "GOF" in said and "film:thickness" in said
    new = yaml.safe_load(out.with_suffix(".yaml").read_text())
    assert new["layers"][1]["thickness"] == pytest.approx(200, abs=1)
    assert np.loadtxt(f"{out}_a.txt").shape == (150, 5)
    z, rho, _ = np.loadtxt(f"{out}_a_profile.txt").T
    assert np.interp(100, z, rho) == pytest.approx(4)
    # the new model starts where this one ended, from another folder
    assert main(["reflectivity", str(out.with_suffix(".yaml")), "--free", "-o",
                 str(tmp_path / "again")]) == 0
    line = [x for x in said.splitlines() if "GOF" in x][0].split()[1]
    assert f"chi^2 {line} " in capsys.readouterr().out


def test_the_radiation_of_a_file(film, tmp_path, capsys):
    (tmp_path / "a.ort").write_text(ORSO)
    doc = yaml.safe_load(film.read_text())
    doc["data"]["a"] = {"file": "a.ort"}
    doc["substances"]["film"] = {"neutron": 4, "xray": 12}
    film.write_text(yaml.safe_dump(doc))
    assert main(["reflectivity", str(film)]) == 2
    assert "the file is of xray; give 'radiation'" in capsys.readouterr().err
    doc["data"]["a"]["radiation"] = "neutron"
    film.write_text(yaml.safe_dump(doc))
    main(["reflectivity", str(film)])
    said = capsys.readouterr().out
    assert "the model says neutron" in said and "the file has 2 sets" in said


def test_a_series(film, tmp_path, capsys):
    doc = yaml.safe_load(film.read_text())
    files = []
    for k in range(4):
        doc["layers"][1]["thickness"] = 200 + 10 * k
        film.write_text(yaml.safe_dump(doc))
        main(["reflectivity", str(film), "--noise", ".02", "--seed", str(k), "-o",
              str(tmp_path / f"t{k}")])
        files.append(str(tmp_path / f"t{k}_a.txt"))
    doc["layers"][1]["thickness"] = 200
    doc["data"]["a"] = {"dq": "sigma", "background": 1e-6}
    doc["free"] = ["film:thickness"]
    film.write_text(yaml.safe_dump(doc))
    capsys.readouterr()
    assert main(["reflectivity", str(film), *files, "--values", "0", "5", "10", "15", "--by",
                 "minutes", "--line", "film:thickness", "-o", str(tmp_path / "s")]) == 0
    said = capsys.readouterr().out
    slope, start = re.search(r"film:thickness = ([\d.]+)\(\d+\) minutes \+ ([\d.]+)\(", said).groups()
    assert float(slope) == pytest.approx(2, abs=.04) and float(start) == pytest.approx(200, abs=.4)
    table = np.loadtxt(tmp_path / "s.txt")
    assert np.allclose(table[:, 1], [200, 210, 220, 230], atol=.5)
    assert (tmp_path / "s.png").exists()


def test_the_small_commands(film, tmp_path, capsys):
    main(["reflectivity", str(film), "--points", "300", "--fourth", "-o", str(tmp_path / "x")])
    assert main(["fringes", str(tmp_path / "x_a.txt"), "--sld", "4", "--least", ".5"]) == 0
    assert (tmp_path / "x_a_fringes.png").exists()
    q = np.linspace(.01, .2, 100)
    y = mirror.reflectivity(q, [0, 0], [0, NI])
    for k, part in enumerate((slice(0, 60), slice(40, 100))):
        np.savetxt(tmp_path / f"p{k}.txt", np.c_[q, y * (k + 2), .01 * y][part])
    assert main(["stitch", str(tmp_path / "p0.txt"), str(tmp_path / "p1.txt"), "--plateau", ".02",
                 "-o", str(tmp_path / "one.txt")]) == 0
    a, b, _ = np.loadtxt(tmp_path / "one.txt").T
    assert np.allclose(b, np.interp(a, q, y), rtol=1e-3)
    capsys.readouterr()
    assert main(["length-density", "Ni", "8.9", "--wavelength", "1.5406"]) == 0
    said = capsys.readouterr().out
    assert "9.4" in said and "0.0217" in said           # the critical Q of nickel for neutrons
    assert main(["reflectivity", str(film), "--free", "film:colour"]) == 2
    assert "fits none of" in capsys.readouterr().err
