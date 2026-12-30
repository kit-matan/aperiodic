"""Neutron powder data in barn per steradian: against sums over the reflections by hand, the
formulas of J. A. M. Paddison, J. Appl. Cryst. 58 (2025) 1022, and a flat background."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.crosssection_commands import isotropic, per_cell
from aperiodic.pattern import InPattern, Pattern, TofPattern
from aperiodic.project import Project, dump

A, B_LENGTH, U = 4.1, 7.718, 0.006                       # a crystal of Cu in a primitive cell
FLIGHT = dict(difC=5000.0, alpha0=1.0, alpha1=1.0, beta0=.3, beta1=.02, sig1=30.0)


@pytest.mark.parametrize("wavelength, volume, scale", [(5.0, 799.6, .071), (1.5, 100., 2.)])
def test_constant_wavelength_as_fullprof_has_it(wavelength, volume, scale):
    """2 pi^2 V / (45 lambda^3) with 1 / (2 sin^2 cos) and lengths of 10^-12 cm, 100 fm^2."""
    x = np.linspace(10, 150, 1401)
    pat = Pattern(x, x * 0, x * 0 + 1, [wavelength], radiation="neutron",
                  profile={"W": .02})
    Q, one = per_cell(pat, InPattern(scale=scale / 2), volume)
    assert Q == pytest.approx(4 * np.pi * np.sin(np.radians(x / 2)) / wavelength)
    assert one / 100 == pytest.approx(scale * 2 * np.pi**2 * volume / (45 * wavelength**3), rel=2e-5)


def test_the_worked_example_of_the_paper():
    """Its scale of .071(1), 799.6 A^3 and 5 A for 9 magnetic atoms in the cell: 1.80(3)."""
    x = np.linspace(10, 150, 1401)
    pat = Pattern(x, x * 0, x * 0 + 1, [5.0], radiation="neutron", profile={"W": .02})
    one = 9 * per_cell(pat, InPattern(scale=.071 / 2), 799.6)[1] / 100
    assert one == pytest.approx(1.80, abs=.03)


def test_time_of_flight_as_fullprof_has_it():
    """4 pi V sin(theta) / DIFC, with d^4 sin(theta)."""
    x = np.linspace(3000, 20000, 6000)
    pat = TofPattern(x, x * 0, x * 0 + 1, 9.39, profile=dict(FLIGHT, difC=2814.83))
    Q, one = per_cell(pat, InPattern(scale=.00516), 799.153)
    assert Q == pytest.approx(2 * np.pi * 2814.83 / x)
    assert one[5:-5] / 100 == pytest.approx(
        .00516 * 4 * np.pi * 799.153 * np.sin(np.radians(9.39 / 2)) / 2814.83, rel=1e-5)


def project(folder, flight):
    if flight:
        x = np.arange(3000, 26000, 3.0)
        pattern = {"file": "a.xye", "two_theta": 90.0, "profile": FLIGHT}
    else:
        x = np.arange(12, 158, .02)
        pattern = {"file": "a.xye", "wavelength": 1.6, "profile": {"W": .02}}
    np.savetxt(folder / "a.xye", np.c_[x, x * 0 + 1, x * 0 + 1])
    doc = {"phases": [{"name": "Cu", "cell": [A, A, A, 90, 90, 90], "symmetry": "P m -3 m",
                       "atoms": [{"label": "Cu", "element": "Cu", "x": [0, 0, 0], "U": U}]}],
           "patterns": [{"name": "n", "radiation": "neutron", "background": [0.0], **pattern,
                         "phases": {"Cu": {"scale": .37}}}],
           "refine": {"free": ["Cu:scale"]}}
    dump(doc, folder / "a.yaml")
    return folder / "a.yaml"


@pytest.mark.parametrize("flight", [False, True])
def test_the_bragg_part_against_a_sum_over_reflections(tmp_path, flight):
    r = Project.load(project(tmp_path, flight)).refinement()
    r.released = sum(r.stages, [])
    r.evaluate()
    pat = r.patterns[0]
    Q, one = per_cell(pat, pat.phases["Cu"], A**3)
    found = (r.calculate()[0] - pat.background_curve()) / one
    low, high = 1.8, 6.6                                 # no reflection is near these
    k = (Q > low) & (Q < high)
    order = np.argsort(Q[k])
    area = np.trapezoid((found * Q**2)[k][order], Q[k][order])
    q = 2 * np.pi / A * np.array([np.linalg.norm(h) for h in itertools.product(range(-6, 7),
                                                                               repeat=3)])
    q = q[(q > low) & (q < high)]
    expected = 2 * np.pi**2 / A**3 * (B_LENGTH**2 / 100 * np.exp(-U * q**2)).sum()
    assert len(q) > 100 and area == pytest.approx(expected, rel=6e-3)


def test_command(tmp_path, capsys):
    path = project(tmp_path, False)
    assert main(["cross-section", str(path), "--per", "atom"]) == 0
    assert "barn / sr / atom; 1 of them" in capsys.readouterr().out
    table = np.loadtxt(tmp_path / "a_barn.dat")
    assert table.shape[1] == 5 and (np.diff(table[:, 0]) > 0).all()
    st = Project.load(path).phases[0].structure
    assert isotropic(st) == pytest.approx(8.03 / (4 * np.pi), rel=.01)        # NIST: 8.03 barn
    assert main(["cross-section", str(path), "--per", "Fe"]) == 2
    assert "an element or a label" in capsys.readouterr().err


def test_background_of_a_measured_powder(tmp_path, capsys):
    """PbSO4 on D1A: what lies under the peaks at high Q is mostly the nuclei by themselves."""
    folder = Path(__file__).parent.parent / "examples" / "pbso4"
    for name in ("neutron.yaml", "neutron.gsa"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    assert main(["refine", str(tmp_path / "neutron.yaml")]) == 0
    capsys.readouterr()
    assert main(["cross-section", str(tmp_path / "neutron_refined.yaml"), "--per", "atom"]) == 0
    words = capsys.readouterr().out.split()
    level, found = float(words[words.index("give") + 1].strip(";")), float(words[-3])
    assert level == pytest.approx(.386, abs=.002) and .7 < found / level < 1.1
