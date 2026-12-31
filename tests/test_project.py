"""Project files, the command line, CIF output, and the magnetic layer against pyMagCalc."""
import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.data import generate, write_free
from aperiodic.data import Reflections
from aperiodic.project import Project, dump, number, structure_from
from aperiodic.scattering import MAGNETIC_LENGTH, magnetic_form_factor, scattering_factor


def document():
    return {
        "title": "synthetic", "cell": [5.1, 6.3, 7.7, 90, 103, 90], "q": [0, 0.2871, 0],
        "symmetry": ["-x1,x2,-x3+1/2,x4+1/2", "-x1,-x2,-x3,-x4"],
        "radiation": "neutron", "wavelength": 1.5,
        "atoms": [
            {"label": "Fe1", "element": "Fe", "ion": "Fe3+", "x": [0.12, 0.23, 0.37],
             "U": [.012, .015, .011, .002, -.001, .003], "moment": [1.0, 2.0, -0.5],
             "moment_mod": [{"sin": [1.5, .4, 2], "cos": [-.7, 1.1, .3]}],
             "disp": [{"sin": [.012, -.02, .006], "cos": [.004, .009, -.011]}]},
            {"label": "O1", "element": "O", "x": [0.41, 0.62, 0.14], "U": 0.012}],
        "data": {"file": "data.hkl", "format": "hklm"},
        "refine": {"fix": ["*.occ"], "weights": [0.01, 0]}}


@pytest.fixture
def project(tmp_path):
    st = structure_from(document())
    H = generate(st, 0.4, 1)
    I = 0.25 * st.intensity(H)[0]
    sigma = 0.02 * I + 0.01 * I.mean()
    I = np.random.default_rng(0).normal(I, sigma)
    write_free(tmp_path / "data.hkl", Reflections.make(H, I, sigma))
    doc = document()
    doc["atoms"][0]["x"][0] += 0.002
    dump(doc, tmp_path / "job.yaml")
    return tmp_path / "job.yaml"


def test_refine_command(project, capsys):
    assert main(["refine", str(project)]) == 0
    text = capsys.readouterr().out
    assert "converged" in text and "|m| = 1" in text
    again = Project.load(project.with_name("job_refined.yaml"))
    assert abs(again.structure.atoms[0].x[0] - 0.12) < 0.001
    before = Project.load(project).refinement(Project.load(project).reflections()[0])
    after = again.refinement(again.reflections()[0])
    assert after.statistics(after.calculate()[0])["wR2"] < before.statistics(
        before.calculate()[0])["wR2"]
    assert main(["check", str(project)]) == 0 and main(["fcalc", str(project), "--mmax", "1"]) == 0


def test_cif_parses_and_carries_the_values(project):
    gemmi = pytest.importorskip("gemmi")
    main(["refine", str(project)])
    block = gemmi.cif.read(str(project.with_name("job_refined.cif"))).sole_block()
    refined = Project.load(project.with_name("job_refined.yaml")).structure
    x = [gemmi.cif.as_number(v) for v in block.find_values("_atom_site_fract_x")]
    assert np.allclose(x, [a.x[0] for a in refined.atoms], atol=1e-4)
    s = [gemmi.cif.as_number(v)
         for v in block.find_values("_atom_site_displace_Fourier_param_sin")]
    assert np.allclose(s, refined.atoms[0].disp[0, 0], atol=1e-3)
    m = [gemmi.cif.as_number(v)
         for v in block.find_values("_atom_site_moment.crystalaxis_y")]
    assert np.allclose(m, refined.atoms[0].moment[1], atol=1e-2)
    assert float(block.find_value("_cell_modulation_dimension")) == 1


def test_legendre_waves_survive_the_project_file_and_the_cif(tmp_path):
    gemmi = pytest.importorskip("gemmi")
    doc = document()
    U = [[.001, .002, -.001, .0004, .0003, -.0002], [.0005, -.001, .002, .0001, -.0006, .0007]]
    doc["atoms"][0].update(
        crenel=[0.1, 0.6], disp=[{"odd": [.012, -.02, .006], "even": [.004, .009, -.011]}],
        U_mod=[{"odd": U[0], "even": U[1]}])
    st = structure_from(doc)
    H = generate(st, 0.3, 1)
    I = st.intensity(H)[0]
    write_free(tmp_path / "data.hkl", Reflections.make(H, I, 0.02 * I + 0.01 * I.mean()))
    dump(doc, tmp_path / "job.yaml")
    assert main(["refine", str(tmp_path / "job.yaml")]) == 0
    again = Project.load(tmp_path / "job_refined.yaml").structure.atoms[0]
    assert again.legendre
    assert np.allclose(again.disp, st.atoms[0].disp, atol=2e-5)
    assert np.allclose(again.U_mod, st.atoms[0].U_mod, atol=2e-5)
    block = gemmi.cif.read(str(tmp_path / "job_refined.cif")).sole_block()
    head = "_atom_site_displace_Legendre_"
    found = {(axis, int(order)): gemmi.cif.as_number(value) for axis, order, value in
             block.find(head, ["axis", "param_order", "param_coeff"])}
    for k, order in ((0, 1), (1, 2)):
        assert np.allclose([found[c, order] for c in "xyz"], again.disp[0, k], atol=2e-4)
    assert not list(block.find_values("_atom_site_displace_Fourier_param_sin"))


@pytest.mark.parametrize("change,message", [
    (lambda d: d["atoms"][0].update(disp=[{"odd": [0, 0, 0]}]), "crenel"),
    (lambda d: d.update(cel=1), "unknown key"),
    (lambda d: d["atoms"][0].update(Uiso=1), "unknown key"),
    (lambda d: d["atoms"][0].pop("ion"), "needs 'ion'"),
    (lambda d: d["atoms"][0].update(ion="Fe9+"), "no magnetic form factor"),
    (lambda d: d.update(symmetry="P 21/c"), "superspace operations"),
    (lambda d: d["refine"].update(fix=["Mn1.x"]), "matches no parameter"),
])
def test_mistakes_are_errors(project, change, message, capsys):
    doc = document()
    change(doc)
    dump(doc, project)
    assert main(["refine", str(project)]) == 2
    assert message in capsys.readouterr().err


def test_number_notation():
    assert number(0.16699, 0.00018) == "0.16699(18)"
    assert number(0.16699, 0.0004) == "0.1670(4)"
    assert number(12.3456, 0.0) == "12.3456"


def test_nuclear_and_magnetic_against_direct_sum_from_pymagcalc():
    """A k = 0 magnetic structure against pyMagCalc's own elastic structure factor."""
    diffraction = pytest.importorskip("magcalc.diffraction")
    doc = {"cell": [5.1, 6.3, 7.7, 90, 103, 90], "radiation": "neutron",
           "symmetry": ["-x,y+1/2,-z+1/2,+1", "-x,-y,-z,-1"],
           "atoms": [{"label": "Cu1", "element": "Cu", "ion": "Cu2+", "x": [.12, .23, .37],
                      "U": 0.0, "moment": [.3, .5, -.4]}]}
    st = structure_from(doc)
    a, A = st.atoms[0], st.cell.direct
    images = [st.transform(a, a.get(), op) for op in st.group.operations]
    k = a.names.index("mx")
    r = np.array([p[1:4] for p in images]) @ A
    m = np.array([p[k:k + 3] for p in images]) / st.cell.lengths @ A
    H = np.random.default_rng(2).integers(-4, 5, (20, 3))
    H = H[np.any(H != 0, axis=1)]
    FM = st.structure_factors(H)[1]
    for h, F in zip(H, FM):
        Q = diffraction.q_cartesian(h, A)[0]
        theirs = diffraction.magnetic_intensity(Q, r, m, ions=["Cu2+"] * len(r))
        assert (abs(F) ** 2).sum() == pytest.approx(MAGNETIC_LENGTH**2 * theirs, abs=1e-9)


def test_bare_sign_and_ionic_charge():
    """'Cu+' is Cu1+, and an ion must not silently get the neutral atom's X-ray factor."""
    assert magnetic_form_factor("Cu+", 0.3) == magnetic_form_factor("Cu1", 0.3)
    assert scattering_factor("Cu2+", 0.0).real == pytest.approx(27, abs=0.02)
    assert scattering_factor("O2-", 0.0).real == pytest.approx(10, abs=0.02)
    with pytest.raises(ValueError):
        scattering_factor("Fe9+", 0.0)


@pytest.mark.parametrize("cos, want", [
    ([0, 0, 3.], "3.000 to 3.000 muB from place to place, root mean square 3.000"),
    ([0, 0, 0.], "0.000 to 3.000 muB from place to place, root mean square 2.121")])
def test_the_log_tells_how_large_a_modulated_moment_is(tmp_path, capsys, cos, want):
    """A helix has one size everywhere; a sine has 1/sqrt 2 of its largest on average. The mean
    moment alone, zero in both, would look like no moment at all."""
    doc = {"cell": [5, 6, 7], "q": [0, 0.2871, 0], "symmetry": ["x1,x2,x3,x4"],
           "radiation": "neutron", "atoms": [
               {"label": "Fe1", "element": "Fe", "ion": "Fe3+", "x": [0, 0, 0], "U": .01,
                "moment": [0, 0, 0], "moment_mod": [{"sin": [3., 0, 0], "cos": cos}]}]}
    dump(doc, tmp_path / "a.yaml")
    assert main(["check", str(tmp_path / "a.yaml")]) == 0
    assert want in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("value, right", [(.1, True), (0, False), (2, False), ("low", False)])
def test_where_a_refinement_may_stop_is_a_setting(project, value, right):
    doc = {**document(), "refine": {**document()["refine"], "tolerance": value}}
    dump(doc, project)
    p = Project.load(project)
    data = p.reflections()[0]
    if right:
        assert p.refinement(data).tolerance == value
    else:
        with pytest.raises(ValueError, match="'tolerance' is the largest shift"):
            p.refinement(data)
