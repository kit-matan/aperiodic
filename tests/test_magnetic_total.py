"""From magnetic intensities to d(r) and f(r): intensities by Debye's sum, written out here, against the
pair distribution functions of the same moments."""
import numpy as np
import pytest
import yaml
from test_magnetic_pairs import AFM, curve

from aperiodic import magnetic_total, model
from aperiodic.__main__ import main
from aperiodic.project import PowderProject
from aperiodic.scattering import magnetic_form_factor

Q = np.arange(30, 801) * .01
XI, MU = 8.0, 5.0


@pytest.fixture(scope="module")
def pairs():
    """Of AFM, its moments along z, all atoms around one: I(Q)/f^2 for each atom, single atoms 2/3 mu^2."""
    n = np.arange(-14, 15)
    cells = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    out = np.full(len(Q), 2 / 3 * MU**2)
    for shift, sign in ((0, 1), (.5, -1)):
        v = (cells + shift) * 4.2
        r = np.sqrt((v**2).sum(1))
        v, r = v[(r > .1) & (r < 58)], r[(r > .1) & (r < 58)]
        r, first, many = np.unique(r.round(9), return_index=True, return_counts=True)
        # the mean of cos^2 over a shell of a cubic lattice is 1/3
        A, B = sign * 9 * (1 - 1 / 3) * many * np.exp(-r / XI), 0 * r
        x = np.outer(Q, r)
        out += np.exp(-.006 * Q**2) * (np.sin(x) / x @ A + (np.sin(x) / x**3 - np.cos(x) / x**2) @ B)
    return out


def test_the_normalised_function(pairs):
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    for window in None, "lorch", "fermi":
        out = magnetic_total.reduce(Q, 3.7 * f2 * pairs, .01 + 0 * Q, [("Mn2+", 1)], rmin=3.0, window=window,
                                    rmax=25)
        expected = curve(AFM, out.r, {"xi": XI, "mu_eff": {"Mn2+": MU}}, magnetic="normalised",
                         qmin=.3, qmax=8.0, window=window)
        assert out.single == pytest.approx(3.7 * 2 / 3 * MU**2, rel=.004)
        far = out.r > 2.5
        assert out.f[far] == pytest.approx(expected[far], abs=.01 * abs(expected).max())


def test_the_function_with_form_factors(pairs):
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    out = magnetic_total.reduce(Q, f2 * pairs, .01 + 0 * Q, rmax=25)
    whole = curve(AFM, out.r, {"xi": XI, "mu_eff": {"Mn2+": MU}}, magnetic="only", qmin=.3, qmax=8.0)
    assert out.f is None
    scale = out.d @ whole / (whole @ whole)
    assert out.d == pytest.approx(scale * whole, abs=.005 * abs(out.d).max())
    # without the single atoms, as a difference of temperatures: para = 0
    out = magnetic_total.reduce(Q, f2 * (pairs - 2 / 3 * MU**2), .01 + 0 * Q, [("Mn2+", 1)], difference=True,
                                rmin=3.0, rmax=25)
    order = curve(AFM, out.r, {"xi": XI, "para": 0.0}, magnetic="only", qmin=.3, qmax=8.0)
    assert out.d == pytest.approx(scale * order, abs=.01 * abs(out.d).max())
    assert abs(out.single) < .01 * MU**2 and out.scale == 1


def test_what_changes_slowly_goes_into_the_polynomial(pairs):
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    x = Q / 8
    wrong = f2 * pairs * 1 + f2 * MU**2 * (.2 * x - .3 * x**2)
    plain, smooth = (magnetic_total.reduce(Q, wrong, .01 + 0 * Q, [("Mn2+", 1)], rmin=3.0, rmax=25, smooth=s)
                     for s in (0, 1.2))
    right = magnetic_total.reduce(Q, f2 * pairs, .01 + 0 * Q, [("Mn2+", 1)], rmin=3.0, rmax=25)
    off = [np.std((o.f * o.scale - right.f * right.scale)[right.r > 2.5]) for o in (plain, smooth)]
    assert off[1] < .25 * off[0]


def test_esds():
    """Of many patterns with noise."""
    rng, sigma = np.random.default_rng(1), .02 + .01 * Q
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    many = [magnetic_total.reduce(Q, 5 * f2 + sigma * rng.normal(size=len(Q)), sigma, [("Mn2+", 1)], scale=5.0,
                                  step=.5) for _ in range(300)]
    assert np.std([m.d for m in many], axis=0) == pytest.approx(many[0].dd, rel=.2)
    assert np.std([m.f for m in many], axis=0)[8:] == pytest.approx(many[0].df[8:], rel=.2)


def test_there_and_back(pairs):
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    out = magnetic_total.reduce(Q, f2 * pairs, .01 + 0 * Q, rmax=58, step=.02)
    again = magnetic_total.scattering(out.r, out.d, Q)
    middle = (Q > .8) & (Q < 7)
    assert again[middle] == pytest.approx((f2 * pairs)[middle], abs=.02 * (f2 * pairs).max())


def test_the_command(pairs, tmp_path, capsys):
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    cold, warm = f2 * pairs + 2 + np.sin(Q), f2 * 2 / 3 * MU**2 + 2 + np.sin(Q)
    for name, y in ("cold", cold), ("warm", warm), ("pure", f2 * pairs):
        np.savetxt(tmp_path / f"{name}.xye", np.c_[Q, y, .01 + 0 * Q])
    pure, cold, warm = (str(tmp_path / f"{n}.xye") for n in ("pure", "cold", "warm"))
    assert main(["magnetic-pairs", pure, "--q", "--ion", "Mn2+", "--rmin", "3", "--rmax", "20"]) == 0
    text = capsys.readouterr().out
    assert "magnetic: normalised" in text and "single atoms 16.6" in text
    assert (tmp_path / "pure_magnetic.png").exists()
    assert main(["magnetic-pairs", cold, "--q", "--subtract", warm, "--ion", "Mn2+", "--rmin", "3",
                 "--rmax", "20"]) == 0
    assert "para: 0" in capsys.readouterr().out
    a = np.loadtxt(tmp_path / "pure_magnetic_f.gr")
    b = np.loadtxt(tmp_path / "cold_magnetic_f.gr")
    far = a[:, 0] > 3
    assert b[far, 1] / 16.667 == pytest.approx(a[far, 1], abs=.01 * abs(a[far, 1]).max())
    assert main(["magnetic-pairs", str(tmp_path / "pure_magnetic_d.gr"), "--back", "--limits", "1", "7"]) == 0
    assert main(["magnetic-pairs", pure, "--q", "--ion", "Mn2+=x"]) == 2
    assert main(["magnetic-pairs", pure, "--q", "--ion", "Xx2+"]) == 2


def test_from_the_intensity_to_the_correlation_length(pairs, tmp_path):
    """The curves of the command, refined as it says."""
    f2 = magnetic_form_factor("Mn2+", Q / 4 / np.pi)**2
    np.savetxt(tmp_path / "a.xye", np.c_[Q, f2 * pairs, .01 + 0 * Q])
    assert main(["magnetic-pairs", str(tmp_path / "a.xye"), "--q", "--ion", "Mn2+", "--rmin", "3"]) == 0
    for name, kind in ("a_magnetic_d.gr", "only"), ("a_magnetic_f.gr", "normalised"):
        (tmp_path / "job.yaml").write_text(yaml.safe_dump({
            "phases": [AFM], "refine": {"free": ["G:scale", "G:xi"]},
            "patterns": [{"file": name, "pairs": True, "radiation": "neutron", "magnetic": kind, "qmin": .3,
                          "qmax": 8, "limits": [3, 25], "phases": {"G": {"xi": 5, "mu_eff": {"Mn2+": MU}}}}]}))
        assert main(["refine", str(tmp_path / "job.yaml")]) == 0
        new = yaml.safe_load((tmp_path / "job_refined.yaml").read_text())["patterns"][0]
        assert new["magnetic"] == kind and new["qmin"] == .3
        assert new["phases"]["G"]["xi"] == pytest.approx(XI, rel=.01)
        if kind == "normalised":
            assert new["phases"]["G"]["scale"] == pytest.approx(1, abs=.01)


def test_simulated_and_in_the_window(tmp_path, capsys):
    own = {k: v for k, v in AFM.items() if k != "name"}
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(own))
    job = ["simulate", str(tmp_path / "x.yaml"), "--radiation", "neutron", "--magnetic", "normalised", "--range",
           "2", "12", "-o", str(tmp_path / "s")]
    assert main(job) == 2
    assert "--magnetic is for --pairs" in capsys.readouterr().err
    assert main([*job, "--pairs"]) == 0
    r, f = np.loadtxt(tmp_path / "s.xy")[:, :2].T
    assert f == pytest.approx(curve(AFM, r, magnetic="normalised"), abs=1e-3)
    doc = {"phases": [AFM], "patterns": [{"file": "s.xy", "pairs": True, "radiation": "neutron", "qmax": 9,
                                          "window": "lorch", "magnetic": False}]}
    p = PowderProject(doc, tmp_path)
    form = model.form(p)
    shown = form["patterns"][0]
    assert shown["window"] == "lorch" and shown["magnetic"] == "none"
    assert model.read(form, p.doc, tmp_path)["patterns"] == doc["patterns"]
    shown.update(window="", magnetic="only", qmin="0.5")
    new = model.read(form, p.doc, tmp_path)["patterns"][0]
    assert new["magnetic"] == "only" and new["qmin"] == .5 and "window" not in new
