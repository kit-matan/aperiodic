"""Scattering lengths of isotopes, absorbers and resonances, against published values, the optical
theorem and structure factors written out."""
import numpy as np
import pytest
import yaml

from aperiodic import kernels
from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections, generate
from aperiodic.fourier import without_dispersion
from aperiodic.neutrons import atomic_weight, nuclide, scattering_length, varies
from aperiodic.pattern import InPattern, TofPattern
from aperiodic.powder import Phase, PowderRefinement
from aperiodic.refine import Refinement
from aperiodic.scattering import scattering_factor
from aperiodic.smallangle import composition, length_density
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup
from test_tof import PROFILE

# V. F. Sears, Neutron News 3 (1992) 26, at 1.798 A: b' and -b''
SEARS = {"Li6": (2.0, .261), "Li7": (-2.22, 0), "B10": (-.1, 1.066), "B11": (6.65, 0),
         "Ni58": (14.4, 0), "Ni62": (-8.7, 0), "Cd": (4.87, .70), "Cd113": (-8., 5.73),
         "Sm": (.8, 1.65), "Sm149": (-19.2, 11.7), "Sm152": (-5., .06), "Sm154": (9.3, 0),
         "Eu151": (6.13, 2.53), "Gd157": (-1.14, 71.9), "Gd160": (9.15, 0), "Dy164": (49.4, .79),
         "Lu176": (6.1, .57), "In": (4.065, .054), "Fe3+": (9.45, 0), "D": (6.671, 0)}


@pytest.mark.parametrize("name", SEARS)
def test_published_lengths(name):
    b = scattering_length(name)
    assert b.real == pytest.approx(SEARS[name][0], abs=1.2 if name == "Sm152" else .7 if name == "Dy164" else .35)
    assert b.imag == pytest.approx(SEARS[name][1], rel=.03, abs=.012)


@pytest.mark.parametrize("element, parts", [
    ("Li", {"Li6": .0759, "Li7": .9241}), ("Ni", {"Ni58": .6808, "Ni60": .2622, "Ni61": .0114,
                                                  "Ni62": .0363, "Ni64": .0093}),
    ("Cd", {"Cd106": .0125, "Cd108": .0089, "Cd110": .1249, "Cd111": .128, "Cd112": .2413,
            "Cd113": .1222, "Cd114": .2873, "Cd116": .0749})])
@pytest.mark.parametrize("wavelength", [.5, .7, 1.2, 2.4])
def test_the_natural_element_is_the_mixture(element, parts, wavelength):
    mixture = sum(x * scattering_length(k, wavelength) for k, x in parts.items())
    assert abs(scattering_length(element, wavelength) - mixture) < .12


def test_the_resonance_of_cadmium():
    # the absorption of 113Cd at its resonance (0.178 eV) and away from it, by the optical theorem
    at = np.array([.678, 1.798])
    absorption = 2000 * at * scattering_length("Cd113", at).imag
    assert absorption[0] == pytest.approx(63900, rel=.03)          # Atlas of Neutron Resonances
    assert absorption[1] == pytest.approx(20600, rel=1e-6)
    assert varies("Cd") and varies("Gd3+") and not varies("Li7") and not varies("Sm154")


def test_names():
    assert nuclide("Fe3+") == ("Fe", None) and nuclide("sm154") == ("Sm", 154)
    assert atomic_weight("Li7") == pytest.approx(7.016) and atomic_weight("Fe3+") > 55.8
    for wrong, why in (("7Li", "as Li7"), ("Li9", "there are Li6, Li7"), ("Fe-Co", "not known")):
        with pytest.raises(ValueError, match=why):
            scattering_factor(wrong, 0.0, "neutron")
    with pytest.raises(ValueError, match="as Sm154"):
        Atom("Sm", "154Sm", [0, 0, 0])
    # X-rays see the electrons
    assert scattering_factor("Li7", .2) == scattering_factor("Li", .2)


def polar(**more):
    atoms = [Atom("Gd", "Gd", [0, 0, 0], .005), Atom("Li", "Li7", [.3, .1, .37], .01),
             Atom("O", "O", [.21, .34, .66], .008, occ=.9)]
    return Structure(Cell(5.1, 6.2, 7.3, 90, 101, 90), SuperspaceGroup.from_symbol("P 1 21 1"),
                     atoms, "neutron", **more)


@pytest.fixture(params=["compiled", "NumPy"])
def loops(request, monkeypatch):
    if request.param == "NumPy":
        monkeypatch.setattr(kernels, "loops", None)
    elif kernels.loops is None:
        pytest.skip("without compiled loops")


def written_out(st, H, waves):
    """sum of b exp(2 pi i hx) exp(-8 pi^2 U s^2), one atom at a time."""
    s2, F = st.cell.stol(H) ** 2, 0
    for a in st.atoms:
        b = scattering_length(a.element, waves)
        for x in (a.x, a.x * [-1, 1, -1] + [0, .5, 0]):
            F = F + b * a.occ * np.exp(2j * np.pi * H @ x - 8 * np.pi**2 * a.U[0] * s2)
    return F


def test_structure_factors_with_absorption(loops):
    st = polar(wavelength=1.3)
    H = np.array([[1, 2, 3], [-1, -2, -3], [2, 0, 1], [0, 3, 1]])
    F = st.structure_factors(H)[0]
    assert np.allclose(F, written_out(st, H, 1.3), rtol=1e-10)
    I = st.intensity(H)[0]
    assert abs(I[0] - I[1]) > .01 * I[0]                    # Friedel's law does not hold
    st.wavelength = .6
    assert not np.allclose(st.intensity(H)[0], I, rtol=.05)


def test_a_wavelength_for_each_reflection(loops):
    st = polar(wavelength=1.3)
    H = np.array([[1, 2, 3], [-1, 2, -3], [1, 2, 3], [2, 0, 1]])
    waves = np.array([.8, 1.1, 1.4, 1.7])
    want = abs(written_out(st, H, waves)) ** 2
    assert np.allclose(st.intensity(H, waves=waves)[0], want, rtol=1e-10)
    data = Reflections.make(H, want, np.ones(4))
    data.wavelength = waves
    r = Refinement(st, data, scale=1.0)
    I, D = r.calculate(True)
    assert np.allclose(I, want, rtol=1e-10)                 # the same index twice, unlike
    p, k = r.get(), r.names.index("Li.x")
    step = 1e-5 * np.eye(len(p))[k]
    values = []
    for sign in 1, -1:
        r.set(p + sign * step)
        values.append(r.calculate()[0])
    assert np.allclose(D[:, k], (values[0] - values[1]) / 2e-5, rtol=1e-5, atol=1e-6 * want.max())


def test_time_of_flight_has_a_wavelength_for_each_peak():
    st = polar()
    x = np.arange(8000., 40000., 20.)
    pat = TofPattern(x, np.ones(len(x)), np.ones(len(x)), two_theta=90., profile=PROFILE,
                     phases={"a": InPattern(scale=1.)})
    r = PowderRefinement([Phase("a", st)], [pat], [])
    H, m = r.peaks[0, "a"].H[:, :3], r.peaks[0, "a"].multiplicity
    waves = np.sin(np.pi / 4) / st.cell.stol(H)
    want = abs(written_out(st, H, waves)) ** 2
    assert np.allclose(r._intensity(pat, r.phases[0], r.peaks[0, "a"].H)[0], want, rtol=1e-9)
    # H and -H, which differ, are both in the ring
    row = np.flatnonzero((abs(H) == [1, 1, 1]).all(1))
    assert m[row].sum() == 8 and len(row) == 4 and np.ptp(want[row[:2]]) > 0


def test_maps_have_real_lengths():
    st = polar(wavelength=1.3)
    H = np.array([[1, 2, 3], [2, 0, 1]])
    minus = without_dispersion(st, -H)[0], without_dispersion(st, H)[0].conj()
    assert np.allclose(*minus)
    assert not np.allclose(st.structure_factors(-H)[0], st.structure_factors(H)[0].conj())


def test_an_isotope_is_found_by_its_length(tmp_path, capsys):
    """Occupancies of 154Sm and natural Li are right only with the lengths of the isotopes."""
    doc = {"cell": [4., 4., 5., 90, 90, 90], "symmetry": "P 4 m m", "radiation": "neutron",
           "wavelength": 1.2, "data": {"file": "d.hkl", "format": "hkl"},
           "atoms": [{"label": "Sm", "element": "Sm154", "x": [0, 0, 0], "U": .005},
                     {"label": "O", "element": "O", "x": [.5, .5, .42], "U": .006}],
           "refine": {"scale": 1.0, "fix": ["Sm.z"]}}
    from aperiodic.project import structure_from
    st = structure_from(doc)
    H = generate(st, .7, 0)[:, :3]
    I = st.intensity(H)[0]
    (tmp_path / "d.hkl").write_text("".join(
        f"{h[0]} {h[1]} {h[2]} {v:.4f} {.01 * v + .1:.4f}\n" for h, v in zip(H, I)))
    (tmp_path / "a.yaml").write_text(yaml.safe_dump(doc))
    assert main(["check", str(tmp_path / "a.yaml")]) == 0
    assert "R1 0.0000" in capsys.readouterr().out
    doc["atoms"][0]["element"] = "Sm"
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(doc))
    assert main(["check", str(tmp_path / "b.yaml")]) == 0
    out = capsys.readouterr().out
    assert "Sm: scattering length" in out and "at 1.2 A" in out and "R1 0.0" not in out


def test_isotopes_in_a_cif(tmp_path, capsys):
    (tmp_path / "a.cif").write_text("""data_a
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
Li1 7Li 0 0 0 0.01
O1 O 0.5 0.5 0.5 0.01
""")
    assert main(["import-cif", str(tmp_path / "a.cif"), str(tmp_path / "a.yaml"),
                 "--radiation", "neutron"]) == 0
    doc = yaml.safe_load((tmp_path / "a.yaml").read_text())
    assert [a["element"] for a in doc["atoms"]] == ["Li7", "O"]


def test_isotopes_in_formulas():
    assert composition("[10B]4C") == {"B10": 4, "C": 1}
    assert composition("[7Li]2O") == {"Li7": 2, "O": 1}
    # boron carbide, 2.52 g/cm^3: the SLD of its nuclei (b in fm, 1e-13 cm)
    n = 2.52 / (4 * 11.0093 + 12.011) * .602214076
    want = n * (4 * 6.65 + 6.6484) * 10
    assert length_density({"formula": "[11B]4C", "density": 2.52}, "neutron").real \
        == pytest.approx(want, rel=2e-3)
