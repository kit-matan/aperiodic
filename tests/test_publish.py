"""The whole refinement as one CIF."""
import re

import numpy as np
import pytest
import yaml
from gemmi import cif

from aperiodic.__main__ import main
from aperiodic.project import Project, dump
from aperiodic.publish import Information
from aperiodic.readers import read_cif
from salts import salts


def published(capsys, path, *options):
    """(document, what was said)"""
    out = path.with_name("all.cif")
    capsys.readouterr()
    assert main(["publish", str(path), "-o", str(out), *map(str, options)]) == 0
    doc = cif.read_string(out.read_text(encoding="utf-8"))
    for block in doc:                                # no item twice, which cif.read lets pass
        tags = [t.lower() for item in block for t in (
            [item.pair[0]] if item.pair else item.loop.tags if item.loop else [])]
        assert len(tags) == len(set(tags))
    return doc, capsys.readouterr().out


def column(block, tag, kind=float):
    return np.array([cif.as_number(v) if kind is float else kind(v) for v in block.find_loop(tag)])


@pytest.fixture
def refined(tmp_path):
    assert main(["refine", str(salts(tmp_path, neutron=True)), "-o", str(tmp_path / "out")]) == 0
    return tmp_path / "out.yaml"


def test_two_patterns_of_two_phases(refined, capsys):
    before = refined.read_text()
    doc, said = published(capsys, refined)
    assert refined.read_text() == before
    assert "the temperature of xray is not given" in said and "cycle more" not in said
    whole, salt, other, xray, neutron = doc
    assert salt.name.endswith("_phase_NaCl") and neutron.name.endswith("_pattern_neutron")
    # each block is found by its name
    codes = [cif.as_string(b.find_value("_pd_block_id")) for b in doc]
    assert len(set(codes)) == 5 and all(re.fullmatch(r"[^ |]+\|[^ |]+\|\|", c) for c in codes)
    assert list(whole.find_loop("_pd_phase_block_id")) == codes[1:3]
    assert list(whole.find_loop("_pd_block_diffractogram_id")) == codes[3:]
    assert list(salt.find_loop("_pd_block_diffractogram_id")) == codes[3:]
    assert list(xray.find_loop("_pd_phase_block_id")) == codes[1:3]

    p = Project.load(refined)
    r = p.refinement()
    result = r.evaluate()
    n = result.n_parameters
    assert int(whole.find_value("_refine_ls_number_parameters")) == n
    assert float(whole.find_value("_refine_ls_goodness_of_fit_all")) == round(result.goof, 3)
    a = salt.find_value("_cell_length_a")
    assert a == salt.find_value("_cell_length_c") and "(" in a
    assert cif.as_number(a) == pytest.approx(5.6402, abs=1e-3)
    # 4 NaCl in a cell of this size
    assert cif.as_string(salt.find_value("_chemical_formula_sum")) == "Cl Na"
    assert salt.find_value("_cell_formula_units_Z") == "4"
    density = 4 * (22.990 + 35.453) * 1.66054 / 5.6402**3
    assert cif.as_number(salt.find_value("_exptl_crystal_density_diffrn")) == pytest.approx(
        density, rel=1e-3)
    assert cif.as_string(salt.find_value("_space_group_name_H-M_alt")) == "F m -3 m"
    assert salt.find_value("_space_group_IT_number") == "225"

    for i, block in enumerate((xray, neutron)):
        pat = r.patterns[i]
        yc = r.yc[i * len(pat.x):(i + 1) * len(pat.x)]
        np.testing.assert_allclose(column(block, "_pd_meas_2theta_scan"), pat.x, atol=1e-5)
        np.testing.assert_allclose(column(block, "_pd_proc_intensity_total"), pat.y, rtol=1e-5)
        np.testing.assert_allclose(column(block, "_pd_calc_intensity_total"), yc, rtol=1e-5)
        # Rwp comes again from the points
        w = column(block, "_pd_proc_ls_weight")
        rwp = np.sqrt((w * (pat.y - yc)**2).sum() / (w * pat.y**2).sum())
        assert float(block.find_value("_pd_proc_ls_prof_wR_factor")) == pytest.approx(rwp, abs=1e-4)
        assert column(block, "_pd_phase_mass_%").sum() == pytest.approx(100, abs=0.02)
        # and the reflections are those of the refinement
        for ph in r.phases:
            t = r.reflection_table(i, ph, yc)
            mine = [k for k, name in enumerate(block.find_loop("_pd_refln_phase_id"))
                    if name == ph.name]
            np.testing.assert_allclose(column(block, "_refln_F_squared_calc")[mine], t["Ic"],
                                       rtol=1e-4)
            np.testing.assert_array_equal(column(block, "_refln_index_l")[mine], t["H"][:, 2])
    named = dict(zip(xray.find_loop("_aperiodic_parameter_name"),
                     xray.find_loop("_aperiodic_parameter_value")))
    assert "(" in named["b0"] and "(" in named["NaCl:scale"] and named["U"] == "0.02"
    assert not any(name.startswith("neutron/") or name == "NaCl:a" for name in named)

    # it can be read again
    for bank, pat in enumerate(r.patterns, 1):
        x, y, sigma = read_cif(refined.with_name("all.cif"), bank)
        np.testing.assert_allclose(sigma, pat.sigma, rtol=1e-4)
    back = refined.with_name("back.yaml")
    assert main(["import-cif", "--block", salt.name, str(refined.with_name("all.cif")),
                 str(back)]) == 0
    assert len(Project.load(back).structure.group.operations) == 192


def test_information(refined, capsys):
    general, special = refined.with_name("info.cif"), refined.with_name("more.cif")
    assert main(["publish", str(refined), "--write-information", str(general)]) == 0
    text = general.read_text()
    assert [b.name for b in cif.read(str(general))] == [
        "publication", "phase_NaCl", "phase_CsCl", "pattern_xray", "pattern_neutron"]
    assert not any(Information([general]).about(kind, name) for kind, name in (
        ("publication", None), ("phase", "NaCl"), ("pattern", "xray")))      # nothing answered
    assert main(["publish", str(refined), "--write-information", str(general)]) == 2
    general.write_text(text.replace(
        "_publ_author_address\n? ?", "_publ_author_address\n'Doe, Jane'\n;\nStreet 1\n_town\n;\n"
        "'Roe, R.' ?") + """
data_pattern
_diffrn_ambient_temperature 300
_pd_proc_number_of_points 7
data_phase
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_publ_flag
. . no
Cl Na yes
data_phase_KCl
_chemical_name_common 'not here'
""")
    special.write_text("data_pattern_neutron\n_diffrn_ambient_temperature 295\n"
                       "_diffrn_measurement_device_type 'D1A of ILL'\n")
    doc, said = published(capsys, refined, "--information", general, special, "--tolerance", 1.0)
    assert "temperature" not in said
    assert "phase KCl is not used" in said
    assert said.count("_pd_proc_number_of_points of the information is not used") == 1
    whole, salt, other, xray, neutron = doc
    assert xray.find_value("_diffrn_ambient_temperature") == "300"
    assert neutron.find_value("_diffrn_ambient_temperature") == "295"
    assert xray.find_value("_pd_proc_number_of_points") == "1250"
    assert [cif.as_string(v).strip() for v in whole.find_loop("_publ_author_address")] == [
        "Street 1\n_town", ""]
    assert "Doe,_Jane|D1A_of_ILL" in neutron.find_value("_pd_block_id")
    assert set(salt.find_loop("_geom_bond_publ_flag")) == {"yes"}
    assert set(other.find_loop("_geom_bond_publ_flag")) == {"no"}
    assert len(salt.find_loop("_geom_bond_distance")) >= 1

    # the project can name them, and keeps them
    folder = refined.parent
    job = yaml.safe_load(refined.read_text()) | {"information": ["more.cif"]}
    dump(job, folder / "named.yaml")
    p = Project.load(folder / "named.yaml")
    assert p.updated(p.refinement())["information"] == ["more.cif"]
    doc, _ = published(capsys, folder / "named.yaml")
    assert doc[4].find_value("_diffrn_ambient_temperature") == "295"


@pytest.mark.parametrize("text, wrong", [
    ("data_sample\n_a 1\n", "the blocks are"),
    ("data_phase\nloop_\n_geom_bond_atom_site_label_1\n_geom_bond_publ_flag\nNa no\n", "has"),
    ("data_phase\nloop_\n_geom_bond_atom_site_label_1\n_geom_bond_atom_site_label_2\n"
     "_geom_bond_publ_flag\nNa Cl maybe\n", "yes or no")])
def test_wrong_information(refined, capsys, text, wrong):
    info = refined.with_name("info.cif")
    info.write_text(text)
    assert main(["publish", str(refined), "--information", str(info)]) == 2
    said = capsys.readouterr()
    assert wrong in said.out + said.err


def test_one_pattern_of_one_phase(tmp_path, capsys):
    """This is one block; of a phase without atoms the intensities are found again."""
    path = salts(tmp_path)
    doc = yaml.safe_load(path.read_text())
    doc["phases"] = [doc["phases"][0] | {"lebail": True}]
    doc["patterns"][0] |= {"phases": {"NaCl": {}}, "exclude": [[21, 21.8], [30, 31.2], [40, 44]]}
    doc["refine"]["free"] = ["*b[0-9]*"]
    dump(doc, path)
    (block,), said = published(capsys, path)
    assert block.find_value("_atom_site_label") is None and not block.find_loop("_atom_site_label")
    assert "40 to 44" in cif.as_string(block.find_value("_pd_proc_info_excluded_regions"))
    assert block.find_value("_pd_meas_2theta_range_inc") is None           # there are gaps
    assert len(block.find_loop("_refln_F_squared_calc")) > 3
    assert (column(block, "_refln_F_squared_calc") > 0).all()


def test_not_refined_yet(tmp_path, capsys):
    path = salts(tmp_path)
    doc = yaml.safe_load(path.read_text())
    doc["phases"][0]["cell"] = [5.65] * 3 + [90] * 3
    dump(doc, path)
    blocks, said = published(capsys, path)
    assert "not refined to the end" in said
    assert cif.as_number(blocks[1].find_value("_cell_length_a")) == 5.65     # still as given


def test_crystal(tmp_path, capsys):
    from pathlib import Path
    folder = Path(__file__).parent.parent / "examples" / "modulated_magnet"
    for name in ("job.yaml", "data.hkl"):
        (tmp_path / name).write_text((folder / name).read_text())
    info = tmp_path / "info.cif"
    assert main(["publish", str(tmp_path / "job.yaml"), "--write-information", str(info)]) == 0
    info.write_text(info.read_text().replace("_diffrn_ambient_temperature              ?",
                                             "_diffrn_ambient_temperature 2.0(1)"))
    (block,), said = published(capsys, tmp_path / "job.yaml", "--information", info)
    assert "temperature" not in said and "not refined to the end" in said
    assert block.find_value("_diffrn_ambient_temperature") == "2.0(1)"
    p = Project.load(tmp_path / "job.yaml")
    r = p.refinement(p.reflections()[0])
    result = r.evaluate()
    Io, Ic = column(block, "_refln_F_squared_meas"), column(block, "_refln_F_squared_calc")
    np.testing.assert_allclose(Ic * r.extra["scale"]**2, result.Ic, rtol=1e-5)    # absolute there
    np.testing.assert_array_equal(column(block, "_refln_index_m_1"), r.data.H[:, 3])
    seen = np.array(block.find_loop("_refln_observed_status")) == "o"
    Fo, Fc = np.sqrt(Io[seen]), np.sqrt(Ic[seen])
    assert cif.as_string(block.find_value("_reflns_threshold_expression")) == r"I>3\s(I)"
    assert float(block.find_value("_refine_ls_R_factor_gt")) == pytest.approx(
        abs(Fo - Fc).sum() / Fo.sum(), abs=1e-4)


def test_several_sets_of_one_crystal(tmp_path):
    from test_joint import BASE, moved, simulate
    sets = [simulate(tmp_path, BASE, "xray", "xray", 0.71073, 0.3, seed=1),
            simulate(tmp_path, BASE, "neutron", "neutron", 1.1, 2.0, seed=2)]
    dump({**moved(BASE), "data": sets, "refine": {"fix": ["*.occ"]}}, tmp_path / "both.yaml")
    assert main(["refine", str(tmp_path / "both.yaml"), "-o", str(tmp_path / "out")]) == 0
    assert main(["publish", str(tmp_path / "out.yaml"), "-o", str(tmp_path / "all.cif")]) == 0
    block, = cif.read_file(str(tmp_path / "all.cif"))
    assert list(block.find_values("_diffrn_radiation_wavelength_id")) == ["xray", "neutron"]
    assert [float(v) for v in block.find_values("_diffrn_radiation_wavelength")] == [0.71073, 1.1]
    of = list(block.find_values("_refln_wavelength_id"))
    assert len(of) == int(block.find_value("_refine_ls_number_reflns")) and set(of) == {
        "xray", "neutron"}
