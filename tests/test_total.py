"""G(r) from measured intensities: the parts against other programs and exact transforms, the whole
against intensities made from a known structure."""
from dataclasses import replace

import numpy as np
import pytest
import yaml
from test_pairs import NI, curve

from aperiodic.__main__ import main
from aperiodic.neutrons import incoherent
from aperiodic.scattering import compton, scattering_factor
from aperiodic.total import KINDS, Sample, polarised, recoil, reduce, shortest_bond, transform

WAVE = 0.2417
NICKEL = Sample({"Ni": 1}, "xray", WAVE, 8.91)


# The parts -----------------------------------------------------------------------------------
@pytest.mark.parametrize("element", ["C", "O", "Si", "Ni", "Ce", "Pb"])
def test_form_factors_far_out(element):
    """Waasmaier and Kirfel's sums of Gaussians hold to 6 1/A."""
    s = np.linspace(1.5, 4, 26)
    xray_scattering = pytest.importorskip("cctbx.eltbx.xray_scattering")
    want = xray_scattering.wk1995(element).fetch()
    f = scattering_factor(element, s).real
    assert f == pytest.approx([want.at_stol(v) for v in s], rel=0.09)
    a, b = scattering_factor(element, np.array([1.99999, 2.00001])).real
    assert a == pytest.approx(b, rel=1e-3)
    assert (np.diff(f) < 0).all()


def test_compton():
    """None from an atom at rest, all of its electrons at the end; hydrogen exactly."""
    assert compton("Si", np.array([0.0, 7.0])) == pytest.approx([0, 14], abs=0.02)
    s = np.array([.1, .2, .35, .5, .8])
    x = 2 * np.pi * s * 0.529177                    # f = (1 + x^2)^-2, and 1 - f^2 is incoherent
    assert compton("H", s) == pytest.approx(1 - (1 + x**2)**-4, abs=0.005)
    assert compton("D", s) == pytest.approx(compton("H", s))
    assert incoherent("H") == pytest.approx(80.26) and incoherent("D") == pytest.approx(2.05, abs=.02)


def test_recoil():
    """Compton's shift of the wavelength; and Klein and Nishina's total cross-section."""
    tt = np.linspace(1e-6, np.pi, 4001)
    q = 4 * np.pi / WAVE * np.sin(tt / 2)
    kept = WAVE / (WAVE + 0.0242631 * (1 - np.cos(tt)))
    ratio = recoil(q, WAVE, 0.5, True) / recoil(q, WAVE, 0.5)
    assert ratio == pytest.approx(kept, rel=1e-5)
    f = recoil(q, WAVE) * polarised(q, WAVE, 0.5) * np.sin(tt)
    total = 2 * np.pi * np.sum((f[1:] + f[:-1]) / 2 * np.diff(tt))
    e = 0.0242631 / WAVE
    a = 1 + 2 * e
    exact = 2 * np.pi * ((1 + e) / e**2 * (2 * (1 + e) / a - np.log(a) / e) + np.log(a) / (2 * e)
                         - (1 + 3 * e) / a**2)
    assert total == pytest.approx(exact, rel=1e-5)
    assert recoil(q[-1:], WAVE, accepts=1 - kept[-1]) == pytest.approx(recoil(q[-1:], WAVE) / 2)


def test_transform():
    """One distance R with a Gaussian spread: S - 1 = n exp(-u Q^2 / 2) sin(QR) / QR."""
    q, r = np.arange(.3, 60, .01), np.arange(.01, 8, .01)
    R, u, n = 2.5, .01, 6
    G = transform(q, r) @ (n * np.exp(-u * q * q / 2) * np.sin(q * R) / (q * R))
    want = n / R * (np.exp(-(r - R)**2 / (2 * u)) - np.exp(-(r + R)**2 / (2 * u))) \
        / np.sqrt(2 * np.pi * u)
    assert G == pytest.approx(want, abs=2e-3 * want.max())
    # what stands for the part before the first point is an integral of Q sin(Qr)
    low = transform(np.array([.3, .30001]), r)[:, 0]
    fine = np.linspace(0, .3, 3001)
    f = fine * np.sin(np.outer(r, fine))
    assert low == pytest.approx(2 / np.pi * ((f[:, 1:] + f[:, :-1]) / 2).sum(1) * 1e-4, rel=1e-3)


# The whole ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def nickel():
    """(Q, the intensity without noise, that of its container), 37 counts to an electron^2."""
    r = np.arange(.01, 150, .01)
    G = curve(NI, r, "xray", qdamp=.04)[0]
    q = 4 * np.pi / WAVE * np.sin(np.radians(np.arange(1, 50, .025) / 2))
    F = np.concatenate([np.sin(np.outer(part, r)) @ G * .01 for part in np.array_split(q, 20)])
    mean, square, lost = NICKEL.averages(q)
    empty = 300 * np.exp(-((q - 1.5) / 1.2)**2) + 200 * np.exp(-q / 8)
    p = polarised(q, WAVE, .5)
    return q, 37 * p * (mean * F / q + square + lost + 15) + .8 * empty, empty


def reduced(nickel, y=None, seed=1, sample=NICKEL, **settings):
    """From the intensities with the noise of counting."""
    q, exact, empty = nickel
    y = exact if y is None else y
    noise = np.random.default_rng(seed).normal(size=(2, len(q)))
    settings = {"share": .8, **settings}
    out = reduce(sample, q, y + noise[0] * np.sqrt(y), np.sqrt(y),
                 empty=(empty + noise[1] * np.sqrt(empty), np.sqrt(empty)), **settings)
    want = curve(NI, out.r, "xray", qdamp=.04, qmax=out.qmax)[0]
    far = out.r > 1.8
    miss = out.G[far] - want[far]
    return out, np.sqrt(np.mean(miss**2)), out.G[far] @ want[far] / (want[far] @ want[far])


@pytest.mark.parametrize("qmax", [None, 18])
def test_a_known_structure(nickel, qmax):
    """Its G(r) comes back on the absolute scale, as well as the counts allow."""
    out, miss, scale = reduced(nickel, qmax=qmax)
    assert scale == pytest.approx(1, abs=.012)
    assert miss < 1.3 * np.median(out.dG[out.r > 1.8]) < .3 and out.G.max() > 15
    assert 1 / out.found["scale"][0] == pytest.approx(37, rel=.012)
    assert out.found["constant"][0] == pytest.approx(15, abs=.5)
    assert out.found["container"] == (.8, False)


def test_the_esds_are_the_scatter(nickel):
    runs = [reduced(nickel, seed=k, qmax=18, rmax=20)[0] for k in range(12)]
    far = runs[0].r > 3
    spread = np.std([r.G for r in runs], axis=0, ddof=1)[far]
    assert np.sqrt(np.mean(spread**2)) == pytest.approx(np.sqrt(np.mean(runs[0].dG[far]**2)), rel=.15)


def test_the_density_is_found(nickel):
    out, miss, scale = reduced(nickel, sample=replace(NICKEL, density=None))
    assert out.found["density"][0] == pytest.approx(4 / 3.52**3, rel=.1)
    assert scale == pytest.approx(1, abs=.02)


def test_slow_errors_are_taken_away(nickel):
    """5 % of error that changes slowly with Q: the polynomial leaves a fifth of it below rmin, and
    does no harm to the rest."""
    q, exact, _ = nickel
    wrong = exact * (1 + .05 * np.cos(q / 6))
    out, miss, scale = reduced(nickel, wrong)
    plain, worse, _ = reduced(nickel, wrong, smooth=0)
    assert out.left < plain.left / 4
    assert miss <= worse * 1.02 and scale == pytest.approx(1, abs=.04)


def test_the_container_is_found(nickel):
    """If it scatters a lot."""
    q, exact, empty = nickel
    strong = 60 * empty
    out, miss, _ = reduced((q, exact + .8 * (strong - empty), strong), share=None)
    assert out.found["container"][0] == pytest.approx(.8, abs=.03) and out.found["container"][1]


def test_every_kind_of_data(nickel):
    """S(Q) and its relatives, as made elsewhere, give one G(r)."""
    q = np.arange(.5, 30, .02)
    S = 1 + 6 * np.exp(-.004 * q * q) * np.sin(2.5 * q) / (2.5 * q)
    sample = Sample({"Sr": 1, "Ti": 1, "O": 3}, "neutron")
    mean = sample.averages(q)[0]
    assert mean[0] == pytest.approx(((7.02 - 3.44 + 3 * 5.80) / 50)**2, rel=2e-3)
    data = {"S": S, "S-1": S - 1, "F": q * (S - 1), "barn": mean * (S - 1)}
    assert set(data) == set(KINDS) - {"intensity"}
    curves = [reduce(sample, q, y, q * 0 + .01, kind).G for kind, y in data.items()]
    for G in curves[1:]:
        assert G == pytest.approx(curves[0], abs=1e-9)
    # and as the intensity of neutrons, whose incoherent part is known
    _, square, lost = sample.averages(q)
    I = 11 * (mean * (S - 1) + square + lost)
    out = reduce(replace(sample, density=5.1), q, I, .001 * I, scale=1 / 11, smooth=0)
    assert out.G == pytest.approx(curves[0], abs=1e-9)


def test_what_cannot_be():
    q, y = np.arange(.5, 25, .05), np.ones(490)
    for words, message in (
            ({"rmin": .1}, "too short"), ({"rmax": 80}, "do not reach"), ({"smooth": 3}, "smooth"),
            ({"kind": "I"}, "one of"), ({"window": "hann"}, "window"), ({"qmin": 24.9}, "20 points"),
            ({"rmin": 40}, "rmin")):
        with pytest.raises(ValueError, match=message):
            reduce(NICKEL, q, y, y, **words)
    for words in ({"density": -1}, {"muR": -1}, {"polarization": 2}, {"radiation": "electron"}):
        with pytest.raises(ValueError):
            Sample({"Ni": 1}, **words)
    assert shortest_bond({"O": 2, "H": 1}) < 1.05 < 1.8 < shortest_bond({"Si": 1, "Ga": 1})


# The command ---------------------------------------------------------------------------------
def test_from_the_pattern_to_a_refinement(nickel, tmp_path, capsys):
    q, exact, empty = nickel
    tt = np.degrees(2 * np.arcsin(q * WAVE / (4 * np.pi)))
    rng = np.random.default_rng(3)
    for name, y in ("ni", exact), ("empty", empty):
        np.savetxt(tmp_path / f"{name}.xye", np.c_[tt, y + rng.normal(size=len(y)) * np.sqrt(y),
                                                   np.sqrt(y)])
    settings = ["--formula", "Ni", "--density", "8.91", "--wavelength", str(WAVE), "--container",
                str(tmp_path / "empty.xye"), "--container-scale", ".8", "--limits", ".5", "20"]
    assert main(["total-scattering", str(tmp_path / "ni.xye"), *settings]) == 0
    text = capsys.readouterr().out
    assert "constant" in text and "ni_total.gr" in text
    assert (tmp_path / "ni_total.png").exists() and (tmp_path / "ni_total.sq").exists()
    doc = {"title": "ni", "phases": [{**NI, "cell": [3.53] * 3 + [90] * 3}], "patterns": [
        {"pairs": True, "file": "ni_total.gr", "radiation": "xray", "qdamp": .03,
         "limits": [1.8, 25]}],
        "refine": {"free": [f"{NI['name']}:scale", f"{NI['name']}:a", "qdamp"]}}
    (tmp_path / "job.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "job.yaml")]) == 0
    new = yaml.safe_load(next(tmp_path.glob("job_*.yaml")).read_text())
    assert new["phases"][0]["cell"][0] == pytest.approx(3.52, abs=1e-3)
    own = new["patterns"][0]
    assert own["phases"][NI["name"]]["scale"] == pytest.approx(1, abs=.02)
    assert own["qdamp"] == pytest.approx(.04, abs=1e-3)


def test_wrong_words_for_the_command(tmp_path, capsys):
    x = np.arange(3, 60, .05)
    np.savetxt(tmp_path / "a.xy", np.c_[x, 100 + x])
    np.savetxt(tmp_path / "b.xy", np.c_[x[200:], x[200:]])
    a, b = str(tmp_path / "a.xy"), str(tmp_path / "b.xy")
    for words, message in (
            ([], "wavelength"), (["--wavelength", ".5", "--container", b], "measured from"),
            (["--wavelength", ".5", "--limits", "3", "3.1"], "20 points"),
            (["--wavelength", ".5", "--data", "S", "--container", a], "intensities only"),
            (["--wavelength", ".5", "--container-scale", "-1"], "negative")):
        assert main(["total-scattering", a, "--formula", "Ni", *words]) != 0
        assert message in capsys.readouterr().err
