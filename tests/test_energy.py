"""Dispersion and absorption against energy: two tables that know nothing of each other, cctbx, and
cross-sections from the literature."""
import math

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.energy import KEV, Substance, dispersion, edges
from aperiodic.project import dump


@pytest.mark.parametrize("element, energies", [
    ("Al", (4, 8, 12)), ("Fe", (5, 6.5, 7.5, 12, 17.4)), ("Mo", (8, 18, 22, 30)),
    ("La", (7, 12, 30, 45)), ("Pb", (12, 14, 17.4, 25))])
def test_absorption_is_the_imaginary_part(element, energies):
    """Cromer and Liberman's f'' through the optical theorem, and NIST's measured and calculated
    attenuation, which has the scattering in it as well."""
    s = Substance({element: 1})
    e = np.array(energies, float)
    absorbed = 2 * 2.8179403e-13 * KEV / e * 1e-8 * dispersion(element, e)[1] * 6.02214076e23 \
        / s.weight
    ratio = s.xrays(e)[element] / absorbed
    assert (ratio > .96).all() and (ratio < 1.12).all()


def test_dispersion_is_that_of_the_international_tables():
    """Table 4.2.6.8 of volume C, for the K-alpha lines of Mo and Cu."""
    for element, energy, known in (("Fe", 17.444, (.3463, .8444)), ("Fe", 8.042, (-1.1336, 3.1974)),
                                   ("Cu", 17.444, (.3201, 1.2651)), ("Cs", 17.444, (-.3680, 2.1192)),
                                   ("Gd", 17.444, (-.1653, 3.9035))):
        assert dispersion(element, energy)[:, 0] == pytest.approx(known, abs=.07)


def test_edges():
    """Energies of the X-ray Data Booklet."""
    assert dict(edges("Fe")) == pytest.approx({"K": 7.112}, abs=1e-3)
    pb = dict(edges("Pb"))
    assert [pb[k] for k in ("K", "L1", "L2", "L3")] == pytest.approx(
        [88.0045, 15.8608, 15.2, 13.0352], abs=2e-3)
    assert edges("O") == [] and list(dict(edges("Na"))) == ["K"]


def test_neutrons():
    """Absorption grows with the wavelength; the cross-sections of V. F. Sears."""
    b = Substance({"B": 1})
    at = b.neutrons(np.array([1.798, .899]))["B"][0] * b.weight / .602214076
    assert at == pytest.approx([767, 383.5], rel=2e-3)
    for name, sigma in (("Cd", 2520), ("Gd", 49700), ("Li6", 940), ("Fe", 2.56)):
        s = Substance({name: 1})
        assert s.neutrons(1.798)[name][0] * s.weight / .602214076 == pytest.approx(sigma, rel=.02)
    v = Substance({"V": 1})
    assert v.neutrons(1.8)["V"][1] * v.weight / .602214076 == pytest.approx(5.1, abs=.03)


def test_the_command(tmp_path, capsys):
    out = str(tmp_path / "steel")
    assert main(["absorption", "Fe", "--density", "7.874", "--energy", "8.05", "--thickness", ".01",
                 "--range", "6", "9", "-o", out]) == 0
    text = capsys.readouterr().out
    mu = Substance({"Fe": 1}).xrays(8.05)["Fe"] * 7.874
    assert f"{100 * math.exp(-mu / 1000):.3g} % pass" in text and "Fe K        7.1120 keV" in text
    x, wave, total, fp, fpp = np.loadtxt(out + "_energy.txt").T
    assert x * wave == pytest.approx(KEV, rel=1e-5) and x[fp.argmin()] == pytest.approx(7.112, abs=.01)
    k = np.searchsorted(x, 7.112)
    assert total[k] / total[k - 1] == pytest.approx(7.66, abs=.05) and fpp[k + 1] / fpp[k - 1] > 6
    assert (tmp_path / "steel_energy.png").exists()
    assert main(["absorption", "Fe", "--energy", "7.1"]) == 0
    text = capsys.readouterr().out
    assert "12 eV below the K edge of Fe" in text and "with --density also" in text
    assert main(["absorption", "Fe"]) != 0 and "--wavelength" in capsys.readouterr().err


def test_a_project_knows_its_density_and_wavelength(tmp_path, capsys):
    doc = {"title": "t", "cell": [4.1569, 4.1569, 4.1569, 90, 90, 90], "symmetry": "P m -3 m",
           "radiation": "neutron", "wavelength": 1.2, "atoms": [
               {"label": "La", "element": "La", "x": [0, 0, 0]},
               {"label": "B", "element": "B11", "x": [.1993, .5, .5]}]}
    dump(doc, tmp_path / "a.yaml")
    assert main(["absorption", str(tmp_path / "a.yaml"), "--radius", "3"]) == 0
    text = capsys.readouterr().out
    assert "La1 B116: 4.7" in text and "1.20000 A" in text and "capillary of radius 3 mm" in text
