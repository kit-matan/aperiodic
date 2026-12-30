"""CIF input: against cctbx, and against what was written."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cif import convert
from aperiodic.data import generate
from aperiodic.project import Project, _write_cif, structure_from
from test_project import document

CALCITE = """data_calcite
_cell_length_a 4.9896(2)
_cell_length_b 4.9896(2)
_cell_length_c 17.061(11)
_cell_angle_alpha 90.
_cell_angle_beta 90.
_cell_angle_gamma 120.
_symmetry_space_group_name_H-M 'R -3 c H'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_symmetry_multiplicity
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_B_iso_or_equiv
_atom_site_occupancy
Ca1 Ca2+ 6 0 0 0 0.70(2) 1.
C1 C4+ 6 0 0 0.25 . 1.
O1 O2- 18 0.2578(3) 0 0.25 1.2 0.9
loop_
_atom_site_aniso_label
_atom_site_aniso_B_11
_atom_site_aniso_B_22
_atom_site_aniso_B_33
_atom_site_aniso_B_12
_atom_site_aniso_B_13
_atom_site_aniso_B_23
C1 0.63 0.63 0.81 0.315 0 0
"""

MODULATED = """data_wave
_cell_length_a 5.1
_cell_length_b 6.3
_cell_length_c 7.7
_cell_angle_alpha 90
_cell_angle_beta 103
_cell_angle_gamma 90
_cell_modulation_dimension 1
loop_
_cell_wave_vector_seq_id
_cell_wave_vector_x
_cell_wave_vector_y
_cell_wave_vector_z
1 0 0.2871(3) 0
loop_
_space_group_symop_ssg_id
_space_group_symop_ssg_operation_algebraic
1 x1,x2,x3,x4
2 -x1,-x2,-x3,-x4
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
Mn1 0.12 0.23 0.37 0.01
loop_
_atom_site_Fourier_wave_vector_seq_id
_atom_site_Fourier_wave_vector_x
_atom_site_Fourier_wave_vector_y
_atom_site_Fourier_wave_vector_z
7 0 0.5742 0
9 0 0.2871 0
loop_
_atom_site_displace_Fourier_id
_atom_site_displace_Fourier_atom_site_label
_atom_site_displace_Fourier_axis
_atom_site_displace_Fourier_wave_vector_seq_id
a Mn1 z 7
b Mn1 x 9
loop_
_atom_site_displace_Fourier_param_id
_atom_site_displace_Fourier_param_cos
_atom_site_displace_Fourier_param_sin
b 0.01(1) 0.02
a 0.03 -0.04
"""


def written(tmp_path, text, name="a.cif"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_against_cctbx(tmp_path):
    cif = pytest.importorskip("iotbx.cif")
    from cctbx.array_family import flex
    path = written(tmp_path, CALCITE)
    doc, notes = convert(path)
    assert doc["cell_esd"][2] == pytest.approx(.011) and doc["cell_esd"][3] == 0
    assert [a["element"] for a in doc["atoms"]] == ["Ca2+", "C", "O2-"]
    assert len(notes) == 2 and "origin" in notes[0] and "C4+" in notes[1]
    st = structure_from(doc)
    H = generate(st, 0.5, 0)
    F = np.sqrt(st.intensity(H)[0])
    xs = cif.reader(input_string=CALCITE.replace("C4+", "C")).build_crystal_structures()["calcite"]
    for k, B in ((0, .70), (2, 1.2)):        # cctbx leaves out B_iso if there are tensors as well
        xs.scatterers()[k].u_iso = B / (8 * np.pi**2)
    xs.scattering_type_registry(table="it1992")
    want = xs.structure_factors(d_min=1).f_calc()
    want = want.customized_copy(
        indices=flex.miller_index([tuple(int(v) for v in h[:3]) for h in H]),
        data=flex.complex_double(len(H))).structure_factors_from_scatterers(
            xs, algorithm="direct").f_calc()
    assert np.allclose(F, abs(want.data().as_numpy_array()), rtol=1e-5, atol=1e-3)


def test_multiplicity_checks_the_symmetry(tmp_path):
    with pytest.raises(ValueError, match="O1 occurs 18 times.*says 36"):
        convert(written(tmp_path, CALCITE.replace("O2- 18", "O2- 36")))


def modulated_magnet(doc):
    """As it is."""


def polynomials(doc):
    doc["atoms"][0].update(
        crenel=[0.1, 0.6], disp=[{"odd": [.012, -.02, .006], "even": [.004, .009, -.011]}],
        U_mod=[{"odd": [.001, .002, -.001, .0004, .0003, -.0002], "even": [0.0] * 6}])


def waves(doc):
    doc["radiation"] = "xray"
    for key in ("moment", "moment_mod", "ion"):
        del doc["atoms"][0][key]
    doc["atoms"][0]["U_mod"] = [{"sin": [.001, .002, -.001, .0004, .0003, -.0002],
                                 "cos": [0, .001, 0, 0, .0005, 0]}]
    doc["atoms"][1].update(occ=.7, occ_mod=[{"sin": [0.0], "cos": [0.0]},
                                           {"sin": [.1], "cos": [-.2]}])


def commensurate(doc):
    waves(doc)
    doc["q"], doc["commensurate"] = [0, 1 / 3, 0], {"t0": 0.25}


def anharmonic(doc):
    waves(doc)
    doc["atoms"][0]["anharmonic"] = {"C": [.1 * k for k in range(10)],
                                     "D": [.02 * k for k in range(15)]}


@pytest.mark.parametrize("change", [modulated_magnet, polynomials, waves, commensurate, anharmonic])
def test_reads_what_was_written(tmp_path, change):
    doc = document()
    change(doc)
    st = structure_from(doc)
    values = {f"{a.label}.{n}": v for a in st.atoms for n, v in zip(a.names, a.get())}
    _write_cif(tmp_path / "a.cif", st, values, dict.fromkeys(values, 1e-8), "written", [])
    again, notes = convert(tmp_path / "a.cif")
    new = structure_from(again)
    assert not notes and len(new.group) == len(st.group) and new.wavelength == st.wavelength
    H = generate(st, 0.35, 2)
    assert np.allclose(new.intensity(H)[0], st.intensity(H)[0], rtol=2e-5, atol=1e-6)


def test_waves_in_two_loops(tmp_path):
    doc, notes = convert(written(tmp_path, MODULATED))
    first, second = doc["atoms"][0]["disp"]
    assert first == {"sin": [.02, 0, 0], "cos": [.01, 0, 0]}
    assert second == {"sin": [0, 0, -.04], "cos": [0, 0, .03]}
    assert doc["q"] == [0, .2871, 0] and doc["atoms"][0]["element"] == "Mn" and not notes


@pytest.mark.parametrize("old,new,message", [
    ("1 0 0.2871(3) 0\n", "1 0 0.2871(3) 0\n2 0.1 0 0\n", "expected 3 or 5"),
    ("7 0 0.5742 0", "7 0 0.5000 0", "not a multiple of q"),
    ("param_cos", "param_modulus", None),
    ("a Mn1 z 7", "a Mn2 z 7", "cannot place"),
    ("0.23", "a", "'a' is not a number"),
    ("_atom_site_fract_x", "_atom_site_frac_x", "no atoms"),
])
def test_what_it_refuses(tmp_path, old, new, message):
    text = MODULATED.replace(old, new)
    if message is None:
        text, message = text.replace("param_sin", "param_phase"), "only waves given as cos and sin"
    with pytest.raises(ValueError, match=message):
        convert(written(tmp_path, text))


def test_magnetic_centring(tmp_path):
    text = """data_m
_cell.length_a 4.3
_cell.length_b 4.3
_cell.length_c 14.9
_cell.angle_alpha 90
_cell.angle_beta 90
_cell.angle_gamma 120
_diffrn_radiation_wavelength 1.54
loop_
_space_group_symop_magn_operation.id
_space_group_symop_magn_operation.xyz
1 x,y,z,+1
2 -x,-y,-z,+1
loop_
_space_group_symop_magn_centering.id
_space_group_symop_magn_centering.xyz
1 x,y,z,+1
2 x,y,z+1/2,-1
loop_
_atom_site.label
_atom_site.type_symbol
_atom_site.fract_x
_atom_site.fract_y
_atom_site.fract_z
_atom_site.U_iso_or_equiv
Mn1 Mn 0 0 0 0.01
loop_
_atom_site_moment.label
_atom_site_moment.crystalaxis_x
_atom_site_moment.crystalaxis_y
_atom_site_moment.crystalaxis_z
Mn1 0 0 3.9(1)
"""
    path = written(tmp_path, text)
    doc, notes = convert(path)
    assert doc["radiation"] == "neutron" and "wavelength" not in doc
    assert any("--ions Mn1=" in n for n in notes) and any("wavelength" in n for n in notes)
    assert main(["import-cif", str(path), str(tmp_path / "m.yaml"), "--ions", "Mn1=Mn2+"]) == 0
    st = Project.load(tmp_path / "m.yaml").structure
    assert st.atoms[0].ion == "Mn2+" and len(st.group) == 4
    I = st.intensity(np.array([[1, 0, 1, 0], [1, 0, 2, 0], [0, 0, 1, 0]]))[0]
    assert I[0] > 1 and I[1] > 1 and I[2] == pytest.approx(0, abs=1e-9)    # odd l is magnetic only


def test_faults_are_mended_and_reported(tmp_path):
    text = CALCITE.replace("_cell_length_a", "_audit_creation_method some program 1.0\n"
                           "symmetry_cell_setting trigonal\n_cell_length_a", 1)
    path = tmp_path / "bad.cif"
    path.write_bytes(b"# \xa9 somebody\n" + text.encode())
    doc, notes = convert(path)
    assert doc["atoms"] == convert(written(tmp_path, CALCITE))[0]["atoms"]
    assert "'some program 1.0'" in notes[0] and "_symmetry_cell_setting" in notes[1]
    with pytest.raises(ValueError, match="not a CIF"):
        convert(written(tmp_path, CALCITE + "loop_\n_a_b\n_a_c\n1 2 3\n"))


def test_a_file_without_the_name_of_its_block(tmp_path):
    whole = convert(written(tmp_path, CALCITE))[0]
    head, rest = CALCITE.split("\n", 1)
    assert head.startswith("data_")
    path = tmp_path / "stone.cif"
    path.write_text(rest)
    doc, notes = convert(path)
    assert doc["atoms"] == whole["atoms"] and doc["cell"] == whole["cell"]
    assert any("data_" in n for n in notes)


@pytest.mark.parametrize("text", [
    "loop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n_refln_F_squared_meas\n"
    "_refln_F_squared_sigma\n1 0 4 100.0 2.0\n0 0 6 7.5 0.5\n1 1 0 ? ?\n",
    "_shelx_hkl_file\n;\n   1   0   4  100.00    2.00   1\n   0   0   6    7.50    0.50   1\n"
    "   0   0   0    0.00    0.00\n;\n"])
def test_reflections_in_the_file(tmp_path, text, capsys):
    path = written(tmp_path, CALCITE + text)
    assert main(["import-cif", str(path), str(tmp_path / "job.yaml")]) == 0
    assert "job.hkl" in capsys.readouterr().out
    refl = Project.load(tmp_path / "job.yaml").reflections()[0]
    assert sorted(refl.I) == [7.5, 100] and sorted(refl.sigma) == [.5, 2]


def test_choosing_a_block(tmp_path):
    path = written(tmp_path, CALCITE + CALCITE.replace("data_calcite", "data_other"))
    with pytest.raises(ValueError, match="--block: calcite, other"):
        convert(path)
    assert convert(path, block="Other")[0]["title"] == "other"
