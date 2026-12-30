"""What the CIF of `publish` tells of the measurement and the refinement, and the files in it."""
import itertools

import numpy as np
import pytest
from gemmi import cif

from aperiodic import archive
from aperiodic.__main__ import main
from aperiodic.cif import convert
from aperiodic.data import Reflections
from aperiodic.export import write_model
from aperiodic.fourier import crystal_amplitudes
from aperiodic.project import Project, dump, structure_from
from aperiodic.refine import Refinement

from test_friedel import crystal, measured as simulated


def padded(H):
    return np.column_stack([H, 0 * H[:, 0]])


def reflections(H):
    return Reflections(padded(H), np.ones(len(H)), np.ones(len(H)), np.ones(len(H), int))


def by_hand(st, H, most):
    """The shares of what can be measured up to sin(theta)/lambda = most, by the Laue class and by
    the group of the crystal, and of the Friedel pairs, by listing every orbit."""
    rotations = [op.R3 for op in st.group.operations]

    def orbit(h, laue):
        return frozenset(tuple(int(v) for v in s * h @ R) for R in rotations
                         for s in ((1, -1) if laue else (1,)))
    every = [np.array(h) for h in itertools.product(range(-12, 13), repeat=3) if any(h)]
    every = [h for h in every if st.cell.stol(h[None].astype(float))[0] <= most
             and not st.absent(padded(h[None]))[0]]
    there = {tuple(h) for h in H}
    out, count = [], []
    for laue in (True, False):
        orbits = {orbit(h, laue) for h in every}
        seen = sum(bool(o & there) for o in orbits)
        out.append(seen / len(orbits))
        count.append((seen, len(orbits)))
    (a, m), (b, n) = count
    return *out, (b - a) / (n - m)


def test_how_complete_the_data_are():
    st = crystal()
    rng = np.random.default_rng(1)
    H = np.array([h for h in itertools.product(range(-9, 10), repeat=3) if any(h)])
    H = H[st.cell.stol(H.astype(float)) <= .45]
    H = H[rng.random(len(H)) < .25]
    items = dict(archive.coverage(st, reflections(H)))
    absent = st.absent(padded(H))
    assert absent.any() and items["_diffrn_reflns_number"] == (~absent).sum()   # P 21 21 21
    H = H[~absent]
    most = st.cell.stol(H.astype(float)).max() + 1e-9
    laue, own, friedel = by_hand(st, H, most)
    assert .5 < own < laue < 1
    for end in ("max", "full"):                                       # nothing beyond 0.6 here
        assert items[f"_diffrn_measured_fraction_theta_{end}"] == f"{laue:.3f}"
        assert items[f"_diffrn_reflns_point_group_measured_fraction_{end}"] == f"{own:.3f}"
        assert items[f"_reflns_Friedel_fraction_{end}"] == f"{friedel:.3f}"
    assert float(items["_diffrn_reflns_theta_max"]) == pytest.approx(
        np.degrees(np.arcsin(most * st.wavelength)), abs=6e-4)
    assert items["_diffrn_reflns_limit_k_min"] == H[:, 1].min()


def evaluated(formula, Io, Ic, sigma, sin, wavelength):
    """The weights that the text of a CIF tells."""
    formula, _, P = formula.partition(" where P=")
    for a, b in ((r"\s^2^(Fo^2^)", "sigma**2"), ("Fo^2^", "*Io"), ("Fc^2^", "*Ic"), ("(*", "("),
                 ("+*", "+"), (r"(sin\q/\l)^2^", "*sin**2/wavelength**2"), ("[*", "["),
                 (r"sin\q", "*sin"), (")^2^", ")**2"), ("exp", "np.exp"), ("P", "*P"), ("[", "("),
                 ("]", ")"), ("{", "("), ("}", ")")):
        formula, P = formula.replace(a, b), P.replace(a, b)
    names = dict(np=np, Io=Io, Ic=Ic, sigma=sigma, sin=sin, wavelength=wavelength)
    return eval(formula.removeprefix("w="), {**names, "P": eval(P, names) if P else None})


@pytest.mark.parametrize("weights", [(.05, 1.3), (0, .4), (.03, 0), (.04, .2, 1.5, .1, .3),
                                     (.04, .2, -2, 0, 0, .5)])
def test_the_formula_of_the_weights_gives_the_weights(weights):
    _, data = simulated()
    r = Refinement(crystal(), data, weights=weights, scale=2.)
    Ic = r.evaluate().Ic
    text = archive.weighting(r)
    k = archive.scale(r)                                  # the formula is for absolute intensities
    assert k == pytest.approx(np.full(len(k), 4), rel=.2)
    sin = r.structure.cell.stol(r.structure.group.scattering(data.H)) * r.structure.wavelength
    np.testing.assert_allclose(evaluated(text, data.I / k, Ic / k, data.sigma / k, sin, .71073) / k**2,
                               r._weights(Ic), rtol=2e-3)


def test_plain_weights_have_no_formula():
    assert archive.weighting(Refinement(crystal(), simulated()[1], weights=(0, 0))) is None


@pytest.fixture
def job(tmp_path):
    st, data = simulated(noise=.02)
    with open(tmp_path / "a.hkl", "w") as fh:
        for h, i, s in zip(data.H[:, :3].astype(int), data.I, data.sigma):
            fh.write("%4d%4d%4d%8.2f%8.2f%4d\n" % (*h, i, max(s, .01), 1))
        fh.write("   0   0   0    0.00    0.00   0\n")
    dump({"title": "both hands", "cell": list(st.cell.parameters), "symmetry": "P 21 21 21",
          "wavelength": st.wavelength,
          "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                     "U": .01} for a in st.atoms],
          "data": {"file": "a.hkl", "format": "shelx", "friedel": False},
          "refine": {"fix": ["*.occ"], "weights": [.02, 0]}}, tmp_path / "job.yaml")
    assert main(["refine", str(tmp_path / "job.yaml"), "-o", str(tmp_path / "out")]) == 0
    return tmp_path / "out.yaml"


def test_a_refinement_goes_into_a_cif_and_comes_out_again(job, tmp_path, capsys):
    out = tmp_path / "paper.cif"
    assert main(["publish", str(job), "-o", str(out)]) == 0
    block = cif.read(str(out)).sole_block()
    p = Project.load(job)
    r = p.refinement(p.reflections()[0])
    result = r.evaluate()
    Fo, Fc = np.sqrt(np.maximum(r.data.I, 0)), np.sqrt(result.Ic)
    assert float(block.find_value("_refine_ls_R_factor_all")) == pytest.approx(
        abs(Fo - Fc).sum() / Fo.sum(), abs=1e-4)
    assert abs(cif.as_number(block.find_value("_refine_ls_abs_structure_Flack"))) < .1
    assert "quotients" in block.find_value("_refine_ls_abs_structure_details")
    assert float(block.find_value("_exptl_crystal_F_000")) > 0
    with pytest.raises(SystemExit):
        main(["unpack"])
    assert main(["unpack", str(out)]) == 0
    name, = (tmp_path / "paper").glob("*.yaml")
    assert (tmp_path / "paper" / "a.hkl").read_text() == (tmp_path / "a.hkl").read_text()
    q = Project.load(name)
    again = q.refinement(q.reflections()[0]).evaluate()
    assert again.R1 == result.R1 and again.wR2 == result.wR2
    # nothing is written over
    before = name.read_text()
    assert main(["unpack", str(out)]) == 2 and "exists already" in capsys.readouterr().err
    assert name.read_text() == before
    assert main(["publish", str(job), "-o", str(out), "--without-files"]) == 0
    assert "_aperiodic_data" not in out.read_text()
    assert main(["unpack", str(out), "-o", str(tmp_path / "none")]) == 2


def test_files_of_shelxl_and_names_that_lead_elsewhere(tmp_path):
    (tmp_path / "a.cif").write_text(
        "data_a/b\n_shelx_res_file\n;\nTITL x\nREM one\n)semicolon\n;\n_shelx_hkl_file\n;\r\n"
        "   1   0   0    1.00    0.10\r\n;\n")
    found = {f.name: f.read_text() for f in archive.unpack(tmp_path / "a.cif", tmp_path / "x")}
    assert found == {"a_b.res": "TITL x\nREM one\n;semicolon\n",
                     "a_b.hkl": "   1   0   0    1.00    0.10\n"}
    for name in ("../../out.hkl", "/etc/out.hkl", r"..\out.hkl"):
        (tmp_path / "b.cif").write_text(
            "data_b\n_aperiodic_project_file\n;\ntitle: b\ndata: {file: '%s'}\n;\nloop_\n"
            "_aperiodic_data_file_name\n_aperiodic_data_file_text\n'%s'\n;x\n;\n" % (name, name))
        folder = tmp_path / f"y{len(list(tmp_path.iterdir()))}"
        assert {f.parent for f in archive.unpack(tmp_path / "b.cif", folder)} == {folder}
        assert (folder / "out.hkl").exists() and "file: out.hkl" in (folder / "b.yaml").read_text()
    (tmp_path / "c.cif").write_text((tmp_path / "b.cif").read_text().replace(r"'..\out.hkl'", "'..'"))
    with pytest.raises(ValueError, match="has the name"):
        archive.unpack(tmp_path / "c.cif", tmp_path / "z")


def test_text_that_a_cif_cannot_hold(tmp_path):
    (tmp_path / "a").write_text("one\n;two\n")
    (tmp_path / "b").write_bytes(b"\xff\xfe\0")
    assert archive._text(tmp_path / "a") is None and archive._text(tmp_path / "b") is None


def test_weak_reflections_count_less_in_the_calmed_map():
    st, data = simulated(noise=.02)
    r = Refinement(crystal(), data)
    full = crystal_amplitudes(r)
    calm = full.calmed()
    Ic = r.evaluate().Ic
    share = Ic**2 / (Ic**2 + 4 * data.sigma**2)
    np.testing.assert_allclose(np.sort(full.trust), np.sort(share), rtol=1e-6)
    np.testing.assert_allclose(calm.Fo - calm.Fc,
                               full.trust * (full.Fo - full.Fc), atol=1e-9)


def test_disorder_groups_go_into_a_cif_and_come_back(tmp_path):
    doc = {"cell": [9, 9, 9, 90, 90, 90], "symmetry": "P -1", "wavelength": .71, "atoms": [
        {"label": "C1", "element": "C", "x": [.1, .2, .3], "U": .03},
        {"label": "O1", "element": "O", "x": [.2, .2, .3], "U": .03, "occ": .6, "part": 1},
        {"label": "O1B", "element": "O", "x": [.1, .3, .3], "U": .03, "occ": .4, "part": -2}]}
    write_model(structure_from(doc), tmp_path / "a.cif", "a")
    atoms = convert(tmp_path / "a.cif")[0]["atoms"]
    assert [a.get("part") for a in atoms] == [None, 1, -2]
