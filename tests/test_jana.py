"""Reading Jana's m40, m41, m50 and m90 files. The files are written here, not by Jana; the
comparison with real ones is described in docs/checks.md."""
import numpy as np
import pytest
from numpy.polynomial import chebyshev, legendre

from aperiodic.__main__ import main
from aperiodic.data import generate
from aperiodic.jana import DEG, _strain, convert
from aperiodic.project import Project, structure_from
from aperiodic.refine import Refinement, Twin
from aperiodic.symmetry import SuperspaceGroup

STARS = "*" * 79
FE = [.012, .015, .011, .002, -.001, .003]
P21C = ["cell 5.1 6.3 7.7 90 103 90", "lattice P", "symmetry x y z", "symmetry -x y+1/2 -z+1/2",
        "symmetry -x -y -z", "symmetry x -y+1/2 z+1/2", "atom Fe atradius 1.24",
        "atom O atradius 0.74"]


def numbers(values, flags=""):
    """Six numbers to a line in columns of nine, refinement flags from column 61."""
    return ["".join(f"{v:9.6f}"[:9] for v in values[k:k + 6]).ljust(60) + flags[k:k + 6]
            for k in range(0, len(values), 6)]


def atom(label, kind, itf, occ, x, U, flags, waves="", magnetic=""):
    line = f"{label:<8}{kind:3d}{itf:3d}{magnetic:>3} " + "".join(f"{v:9.6f}" for v in (occ, *x))
    return [line.ljust(60) + waves,
            numbers(np.pad(np.atleast_1d(U), (0, 6 - np.size(U))))[0] + flags]


def crystal(scales=(0.5, 0, 0, 0, 0, 0), y=.62):
    return ["    2    0    0    0", *numbers(scales, "100000"), *numbers([0] * 6),
            *atom("Fe1", 1, 2, 0.5, (0, 0, 0), FE, "0000111111"),
            *atom("O1", 2, 1, 1, (.41, y, .14), .02, "0110100000")]


def reflections(H, I, sigma, domain=None, head="unstab 0.03"):
    rows = ["".join(f"{v:4d}" for v in h) + f"{i:12.4f}{s:10.4f}   1   1{t:4d}  0.0000"
            for h, i, s, t in zip(H, I, sigma, np.ones(len(H), int) if domain is None else domain)]
    return ["datblock Block1", f"radtype 1 lambda 0.71073 {head}", "end", "Data Block1", *rows]


def write(folder, m50, m40, m90=None, m41=None, refine=()):
    m50 = ["Version Jana2006", *m50, "end", STARS, "refine", *(f"  {c}" for c in refine),
           "end refine"]
    for ext, lines in (("m50", m50), ("m40", m40), ("m90", m90), ("m41", m41)):
        if lines is not None:
            (folder / f"job.{ext}").write_text("\n".join(lines) + "\n", encoding="latin-1")
    return folder / "job"


@pytest.fixture
def truth():
    return structure_from({
        "cell": [5.1, 6.3, 7.7, 90, 103, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
        "radiation": "xray", "wavelength": .71073,
        "atoms": [{"label": "Fe1", "element": "Fe", "x": [0, 0, 0], "U": FE},
                  {"label": "O1", "element": "O", "x": [.41, .62, .14], "U": .02}]})


def test_crystal(tmp_path, truth):
    H = generate(truth, 0.6)[:, :3].astype(int)
    I = 0.25 * truth.intensity(H)[0]
    base = write(tmp_path, P21C, crystal(), reflections(H, I, 0.02 * I + 1),
                 refine=["cycles 5", "equation : x[O1]=y[O1]-0.21",
                                       "equation : z[O1] = 0.14*(x[O1]+0.59)^2",
                                       "equation : foo[O1]=x[O1]*y[O1]", "distfix 1.9 0.01 Fe1 O1"])
    out = tmp_path / "out.yaml"
    assert main(["import-jana", str(base.with_suffix(".m40")), str(out)]) == 0
    assert Project.load(out).structure.restraints == [
        {"distance": 1.9, "esd": .01, "atoms": [["Fe1", "O1"]]}]
    project = Project.load(out)
    assert project.structure.atoms[0].occ == 1           # half per general position: a centre
    r = project.refinement(project.reflections()[0])
    assert r.extra["scale"] == 0.5                       # Jana's scale multiplies |F|
    assert r.statistics(r.calculate()[0])["R1"] < 1e-4
    refine = project.doc["refine"]
    assert refine["weights"] == [0.02, 0]         # 0.01 of |F|: not the m90 file's
    assert refine["links"] == [{"target": "O1.x", "source": "O1.y", "offset": -0.21}]
    assert refine["equations"] == ["O1.z = 0.14*(O1.x+0.59)^2"]
    r.constraints()
    held = {n for n, on in zip(r.names, r.active) if not on}
    assert held >= {"Fe1.occ", "Fe1.x", "O1.occ"} and "O1.z" not in held and not held & {"O1.y", "Fe1.U12"}


def test_modulated_magnetic(tmp_path):
    wave = [.012, -.02, .006, .004, .009, -.011]
    moment = [1.5, .4, 2, -.7, 1.1, .3]
    m50 = ["cell 5.1 6.3 7.7 90 103 90", "esdcell .001 .002 .003 0 .02 0", "ndim 4 ncomp 1",
           "qi 0 0.2871 0", "lattice P",
           "symmetry x1 x2 x3 x4 m", "symmetry -x1 x2 -x3+1/2 x4+1/2 -m",
           "magnetic 1", "atom Fe atradius 1.24 atmag Fe3+ atmagj j0"]
    m40 = ["    1    0    0    0", *numbers([1, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
           *atom("Fe1", 1, 2, 1, (.12, .23, .37), FE, "0111111111", "0  0  1  0", 2),
           *numbers(wave, "111111"), *numbers([0], "0"),
           *numbers([1, 2, -.5], "111"), *numbers(moment, "111000")]
    doc, notes = convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")
    assert doc["cell_esd"] == [.001, .002, .003, 0, .02, 0]
    want = structure_from({
        "cell": [5.1, 6.3, 7.7, 90, 103, 90], "q": [0, .2871, 0],
        "symmetry": ["-x1,x2,-x3+1/2,x4+1/2,-1"], "radiation": "neutron",
        "atoms": [{"label": "Fe1", "element": "Fe", "ion": "Fe3+", "x": [.12, .23, .37], "U": FE,
                   "disp": [{"sin": wave[:3], "cos": wave[3:]}], "moment": [1, 2, -.5],
                   "moment_mod": [{"sin": moment[:3], "cos": moment[3:]}]}]})
    got = Project.load(tmp_path / "out.yaml").structure
    H = generate(want, 0.4, 1)
    assert np.allclose(got.intensity(H)[0], want.intensity(H)[0], rtol=1e-6)
    assert "no .m90" in notes[0]
    assert doc["refine"]["fix"][0] == "Fe1.occ" and "Fe1.disp" not in str(doc["refine"]["fix"])


def test_polar_moments(tmp_path):
    m50 = ["cell 5.1 5.1 7.7 90 90 120", "lattice P", "symmetry x y z m", "magnetic 1",
           "atom Mn atradius 1.24 atmag Mn2+ atmagj j0"]
    m40 = ["    1    0    0    0", *numbers([1, 0, 0, 0, 0, 0]), *numbers([0] * 6),
           *atom("Mn1", 1, 1, 1, (0, 0, 0), .01, "0000000000", "", 1),
           " 4.00000030.00000060.000000  1".ljust(60) + "111"]
    doc, _ = convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")
    a, b = np.array([1, 0, 0]), np.array([-.5, .75**.5, 0])
    m = doc["atoms"][0]["moment"]
    assert np.allclose(m[0] * a + m[1] * b + [0, 0, m[2]], [3, 3**.5, 2], atol=1e-6)


def test_twin_spots_between_together_and_apart(tmp_path):
    angle = np.radians(1.0)                 # rotation by 1 degree about c of a cubic cell
    law = [f"{np.cos(angle):.8f} {np.sin(angle):.8f} 0", f"{-np.sin(angle):.8f} "
           f"{np.cos(angle):.8f} 0", "0 0 1"]
    m50 = ["cell 10 10 10 90 90 90", "lattice P", "symmetry x y z", "atom O atradius 0.74",
           "twin 2", *law]
    m40 = ["    1    0    0    0", *numbers([1, 0, 0, 0, 0, .3]), *numbers([0] * 6),
           *atom("O1", 1, 1, 1, (0, 0, 0), .01, "0000100000")]
    H = np.array([(h, 0, 1) for h in range(12)])
    # the two spots are h sin(1 deg)/10 apart (1/A); together below 0.1 deg, apart above 0.3 deg
    apart = 2 * np.arange(12) * np.sin(angle / 2) / 10
    near, far = (2 * np.radians(v) / 0.71073 for v in (0.1, 0.3))
    base = write(tmp_path, m50, m40, reflections(H, 100. + np.arange(12), np.ones(12)))
    assert not any("overlap" in n for n in convert(base, tmp_path / "out.yaml")[1])
    text = base.with_suffix(".m50").read_text()              # without a setting both are 0.1 deg
    base.with_suffix(".m50").write_text(text.replace("refine\n", "refine\n  twmax 0.3\n", 1))
    _, notes = convert(base, tmp_path / "out.yaml")
    kept = (apart < near) | (apart > far)
    project = Project.load(tmp_path / "out.yaml")
    r = project.refinement(project.reflections()[0])
    assert 0 < (~kept).sum() < 12 and len(r.y) == kept.sum()
    assert any(n.startswith(f"{(~kept).sum()} reflections that partly overlap") for n in notes)
    assert r.twin.fractions == [.3] and r.twin.overlap == pytest.approx(near, abs=1e-6)
    both = np.isin(np.arange(len(r.y)), r.twin.spots(r.data.H, r.twin.laws[0], r.structure)[0])
    assert (both == (apart[kept] < near)).all() and both.any() and not both.all()


def test_composite(tmp_path):
    """Two subsystems that share a and b; the second has its atoms in its own axes."""
    W = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    wave = [.02, .01, 0, 0, .015, .01]
    m50 = ["cell 5 6 4.1 90 90 90", "ndim 4 ncomp 2", "qi 0 0 0.6137", "lattice P", "wmatrix",
           *(" ".join(map(str, row)) for row in W),
           "symmetry x1 x2 x3 x4", "symmetry -x1 -x2 -x3 -x4",
           "atom Ti atradius 1.24", "atom S atradius 0.74"]
    m40 = ["    1    0    1    0", *numbers([1, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
           *atom("Ti1", 1, 1, 1, (.02, .05, .1), .01, "0111100000", "0  0  0  0"),
           *atom("S1", 2, 1, 1, (.35, .2, .3), .015, "0111100000", "0  0  1  0"),
           *numbers(wave, "111111"), *numbers([0], "0")]
    doc, _ = convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")
    assert doc["subsystems"][1] == W
    want = structure_from({
        "cell": [5, 6, 4.1, 90, 90, 90], "q": [0, 0, .6137], "symmetry": ["-x1,-x2,-x3,-x4"],
        "subsystems": [np.eye(4, dtype=int).tolist(), W],
        "atoms": [{"label": "Ti1", "element": "Ti", "x": [.02, .05, .1], "U": .01},
                  {"label": "S1", "element": "S", "x": [.35, .2, .3], "U": .015, "subsystem": 2,
                   "disp": [{"sin": wave[:3], "cos": wave[3:]}]}]})
    got = Project.load(tmp_path / "out.yaml").structure
    H = generate(want, 0.4, 2)
    assert np.allclose(got.intensity(H)[0], want.intensity(H)[0], rtol=1e-6)


@pytest.mark.parametrize("change, message", [
    (("lattice P", "commen 3 1 1"), "commensurate"),
    (("lattice P", "ndim 4 ncomp 2"), "W matrices")])
def test_unsupported_models_are_refused(tmp_path, change, message, capsys):
    m50 = [change[1] if ln == change[0] else ln for ln in P21C]
    base = write(tmp_path, m50, crystal())
    with pytest.raises(ValueError, match=message):
        convert(base, tmp_path / "out.yaml")
    assert not (tmp_path / "out.yaml").exists()


def test_anharmonic_atom(tmp_path):
    """The tensors follow U, ten and fifteen numbers in lines of six, with flags of their own."""
    C, D = np.arange(1, 11) / 1000, np.arange(1, 16) / 500
    m40 = ["    1    0    0    0", *numbers((0.5, 0, 0, 0, 0, 0), "100000"), *numbers([0] * 6),
           *atom("O1", 2, 4, 1, (.41, .62, .14), FE, "0111111111"), *numbers(C, "1111101111"),
           *numbers(D, "1" * 14 + "0")]
    document = convert(write(tmp_path, P21C, m40, reflections([[1, 1, 1]], [5], [1])),
                       tmp_path / "out.yaml")[0]
    assert np.allclose(document["atoms"][0]["anharmonic"]["C"], C)
    assert np.allclose(document["atoms"][0]["anharmonic"]["D"], D)
    assert document["refine"]["fix"] == ["O1.occ", "O1.C133", "O1.D3333"]


def multipole_model(axes="Fe1 O1#s2t1,0,1 zx 3", refine=()):
    """Fe1 with kappa only, O1 and O2 with functions to l = 2: 00, 10, 11+, 11-, 20, 21+, ..."""
    m50 = [*P21C[:6], "atom Fe atradius 1.24", "FFVal 0 0 0 0 0 6 2",
           "atom O atradius 0.74", "FFVal 0 2 4", "nslater 2 2 3", "ZSlater 4.5 4.6 4.7"]
    P = [.01, .02, 0, 0, .05, 0, 0, 0, 0]
    m40 = ["    3    0    0    0", *numbers((0.5, 0, 0, 0, 0, 0), "100000"), *numbers([0] * 6),
           *atom("Fe1", 1, 2, .5, (0, 0, 0), FE, "0000111111", magnetic="1"),
           *numbers([18, 7.8, 1.01], "011")]
    for k, x in enumerate(((.41, .62, .14), (.12, .3, .35)), 1):
        m40 += [*atom(f"O{k}", 2, 1, 1, x, .02, "0111100000", magnetic="4"),
                *numbers([2, 6.05, .98, 1.1], "0110"), axes,
                *numbers(P, "0" + "1" * 8)]
    return m50, m40, refine


def test_multipoles(tmp_path):
    m50, m40, refine = multipole_model(refine=["restric O1 1514 O2"])
    base = write(tmp_path, m50, m40, reflections([[1, 1, 1]], [5], [1]), refine=refine)
    document, notes = convert(base, tmp_path / "out.yaml")
    assert not notes
    fe, o1, o2 = (a["multipole"] for a in document["atoms"])
    assert fe == {"valence": {"3d": 6, "4s": 2}, "Pv": 7.8, "kappa": 1.01}
    assert o1["valence"] == {"2s": 2, "2p": 4} and o1["kappa1"] == 1.1 and o1["lmax"] == 2
    assert o1["deformation"] == {"n": [2, 2, 3], "zeta": [4.5, 4.6, 4.7]}
    assert o1["P"] == {"00": .01, "10": .02, "20": .05} and o1["symmetry"] == "3"
    assert o1["axes"]["z"] == "Fe1" and o2["Pv"] == 6.05
    project = Project.load(tmp_path / "out.yaml")
    st = project.structure
    second = np.array([-.41 + 1, .62 + .5, -.14 + .5 + 1]) - st.atoms[1].x    # O1#s2t1,0,1
    x, _, z = st.atoms[1].multipole.frame
    toward = second @ st.cell.direct
    first = -st.atoms[1].x @ st.cell.direct
    assert np.allclose(z, first / np.linalg.norm(first))
    flat = toward - (toward @ z) * z
    assert np.allclose(x, flat / np.linalg.norm(flat))
    pairs = {(k["target"], k["source"]) for k in document["refine"]["links"]}
    assert {("O2.Pv", "O1.Pv"), ("O2.kappa", "O1.kappa"), ("O2.P10", "O1.P10"),
            ("O2.P20", "O1.P20")} <= pairs and not any(".x" in a or ".U" in a for a, _ in pairs)
    model = project.refinement(project.reflections()[0])
    kappas = {model.names[k] for k in model.matching("O?.kappa1")}
    assert kappas == {"O1.kappa1", "O2.kappa1"} and "O1.kappa1" in document["refine"]["fix"]


@pytest.mark.parametrize("change, message", [
    (("FFVal 0 2 4", "FFVal -1"), "valence density"), (("Fe1 O1#s2t1,0,1 zx 3", "Fe1 zx 3"),
                                                      "local axes"),
    (("Fe1 O1#s2t1,0,1 zx 3", "Fe1 O9 zx 3"), "no atom O9"),
    (("FFVal 0 0 0 0 0 6 2", "FFVal 0 0 0 0 0 0 0 0 0 1"), "beyond 5p")])
def test_multipoles_that_are_refused(tmp_path, change, message):
    m50, m40, _ = multipole_model()
    m50, m40 = ([change[1] if ln == change[0] else ln for ln in m] for m in (m50, m40))
    with pytest.raises(ValueError, match=message):
        convert(write(tmp_path, m50, m40), tmp_path / "out.yaml")


def test_a_scale_for_each_run(tmp_path, truth):
    """The first column after sigma names the scale, and they multiply |F|."""
    H = generate(truth, 0.6)[:, :3].astype(int)
    number = 1 + np.arange(len(H)) % 3
    I = np.array([.5, .4, .7])[number - 1]**2 * truth.intensity(H)[0]
    rows = reflections(H, I, .02 * I + 1)
    rows[4:] = [row.replace("   1   1   1  0.0000", f"{n:4d}   1   1  0.0000")
                for row, n in zip(rows[4:], number)]
    base = write(tmp_path, P21C, crystal((.5, .4, .7, 0, 0, 0)), rows)
    convert(base, tmp_path / "out.yaml")
    project = Project.load(tmp_path / "out.yaml")
    r = project.refinement(project.reflections()[0])
    assert r.extra == pytest.approx({"scale": .5, "batch2": .64, "batch3": 1.96})
    assert r.statistics(r.calculate()[0])["R1"] < 1e-4
    base.with_suffix(".m42").write_text("zones")
    m90 = base.with_suffix(".m90")
    m90.write_text(m90.read_text().replace("radtype 1", "radtype 3"))
    with pytest.raises(ValueError, match="dynamical"):
        convert(base, tmp_path / "out.yaml")


def test_electron_diffraction_frame_by_frame(tmp_path, capsys):
    """The .m42 file: orientation, frames, thickness and a scale of |F| for each frame."""
    import test_dynamical as made
    doc = made.document(dynamical=made.experiment(3, shape="wedge", geometry="rotation"))
    e = made.Experiment(**doc["dynamical"])
    r = made.refinement(e)
    I = r.calculate()[0]
    frames = r.data.batch
    rows = ["".join(f"{v:4d}" for v in h[:3]) + f"{i:12.7f}{.01 * i + 1e-5:10.7f}{k:4d}   1   1  0.0000"
            for h, i, k in zip(r.data.H.astype(int), I, frames)]
    axes = [np.array(z[:3]) / abs(np.array(z[:3])).max() for z in e.frames.values()]
    m42 = ["commands", "calcdyn 1 usewks 0 scalefc 0", "threads 8 tiltcorr 1 iedt 1 thickmodel 2",
           "nzones 4 intsteps 12", "ormat", *("".join(f"{v:12.6f}" for v in row) for row in made.UB),
           "omega 0 gmax 0.8 sgmax 0.01 csgmaxr 0.66 dsgmin 0", "end", "*" * 79, *numbers([1.0]),
           *numbers([0, 0])]
    for k, axis in enumerate([*axes, axes[0]], 1):
        m42 += [f"# Zone {k} 10.0", "".join(f"{v:9.6f}" for v in (*axis, 0, 0, 1.2))
                + f"      {'T' if k < 4 else 'F'}   1", *numbers([1 + .1 * k, 300]),
                *numbers([0, 0])]
    m50 = ["cell 5.1 6.3 7.9 90 90 90", "lattice P", "symmetry x y z", "symmetry x+1/2 -y+1/2 -z",
           "symmetry -x y+1/2 -z+1/2", "symmetry -x+1/2 -y z+1/2", "atom Ti atradius 1.4",
           "atom O atradius 0.7"]
    m40 = ["    3    0    0    0", *numbers([1, 0, 0, 0, 0, 0], "000000"), *numbers([0] * 6)]
    for name, element, x, U in made.ATOMS:
        m40 += atom(name, 1 if element == "Ti" else 2, 1, 1, x, U, "0111100000")
    base = write(tmp_path, m50, m40, ["datblock Block1", "radtype 3 lambda 0.0251", "end",
                                      "Data Block1", *rows])
    base.with_suffix(".m42").write_text("\n".join(m42) + "\n")
    out = tmp_path / "out.yaml"
    assert main(["import-jana", str(base.with_suffix(".m50")), str(out)]) == 0
    project = Project.load(out)
    e = project.experiment
    assert (list(e.frames), e.shape, e.geometry, e.steps) == ([1, 2, 3], "wedge", "rotation", 12)
    new = project.refinement(project.reflections()[0])
    assert new.extra["thickness"] == 300 and new.extra["frame2"] == pytest.approx(1.2, abs=1e-5)
    assert new.statistics(new.calculate()[0])["R1"] < 1e-3
    new.constraints()
    assert "Ti1.x" in [n for n, on in zip(new.names, new.active) if on]
    base.with_suffix(".m42").write_text("\n".join(m42).replace("omega 0", "usebethe 0.3 0.05\nomega 0"))
    assert main(["import-jana", str(base.with_suffix(".m50")), str(out)]) == 0
    assert "Bethe" not in capsys.readouterr().out
    assert Project.load(out).experiment.bethe[:2] == (.3, .05)


# Powder ----------------------------------------------------------------------------------
SILICON = ["Version Jana2006", "phase Silicon", "cell 5.4309 5.4309 5.4309 90 90 90", "lattice P",
           "symmetry x y z", "symmetry -x -y -z", "atom Si atradius 1.1"]
SI40 = ["    1    0    0    0", *numbers([2, 0, 0, 0, 0, 0], "100000"), *numbers([0] * 6),
        *atom("Si1", 1, 1, 1, (.125, .125, .125), .006, "0000100000")]
BLOCKS = ["# Background parameters", *numbers([9, 1, -.5], "111"),
          "# Cell parameters - a,b,c,alpha,beta,gamma",
          " 5.430900 5.430900 5.430900 90.00000 90.00000 90.00000      100000"]


def powder(folder, head, x, settings, blocks):
    m90 = ["datblock Block1", *head, "end", "Data Block1",
           *(f"{v:11.4f}{10 + np.sin(v):10.4f}{1:9.4f}" for v in x)]
    m41 = [*settings, "end", STARS, *blocks, "-" * 20 + "   s.u. block   " + "-" * 20]
    return convert(write(folder, SILICON[1:], SI40, m90, m41), folder / "out.yaml")


def test_powder(tmp_path):
    x = np.arange(10, 100, .05)
    doc, _ = powder(tmp_path, ["radtype 2 dattype 2 lambda 1.5"], x,
                    ["bckgtype 1 bckgnum 3 asymm 0", "proffun 3", "skipfrto 20 25"],
                    ["# Shift parameters - zero,sycos,sysin", *numbers([-3, 0, 0], "100"), *BLOCKS,
                     "# Gaussian parameters - GU,GV,GW,GP", *numbers([200, -150, 300, 0], "101"),
                     "# Lorentzian parameters - LX,LXe,LY,LYe", *numbers([2, 0, 5, 0], "0010")])
    pat, = Project.load(tmp_path / "out.yaml").patterns()
    assert pat.zero == pytest.approx(.03)                    # subtracted, in 0.01 degrees
    width2 = 8 * np.log(2) * 1e-4                            # variances in (0.01 degrees)^2
    assert [pat.profile[k] for k in "UVW"] == pytest.approx([200 * width2, -150 * width2,
                                                             300 * width2])
    own = pat.phases["Silicon"]
    assert (own.X, own.Y) == pytest.approx((.02, .05))
    assert not ((pat.x > 20) & (pat.x < 25)).any()
    t = np.linspace(-1, 1, 50)
    assert np.allclose(chebyshev.chebval(t, pat.background), legendre.legval(t, [9, 1, -.5]))
    assert doc["refine"]["free"] == [["b*", "Silicon:scale"], ["zero", "Silicon:Y", "U", "W"],
                                     ["Silicon:a", "Silicon:Si1.Uiso"]]


@pytest.mark.parametrize("terms", [3, 0])
def test_manual_background(tmp_path, terms):
    """Its points stand behind the profile and are joined by straight lines."""
    x = np.arange(10, 100, .05)
    blocks = ["# Shift parameters - zero,sycos,sysin", *numbers([0, 0, 0], "000"),
              *(BLOCKS if terms else BLOCKS[2:]),
              "# Gaussian parameters - GU,GV,GW,GP", *numbers([0, 0, 300, 0], "001"),
              "# Preferred orientation", *numbers([.8, .1], "11")]
    m90 = ["datblock Block1", "radtype 3 dattype 2 lambda 0.0251", "end", "Data Block1",
           *(f"{v / 30:11.5f}{10 + np.sin(v):10.4f}{1:9.4f}" for v in x), "manual_background",
           "  0.3  50.0", "  1.0  20.0", "  3.5  10.0"]
    m41 = [f"bckgtype 1 bckgnum {terms} asymm 0 manbckg 1", "proffun 1 prefor 2", "dirpref 0 0 1",
           "end", STARS, *blocks, "-" * 20 + "   s.u. block   " + "-" * 20]
    doc, notes = convert(write(tmp_path, SILICON[1:], SI40, m90, m41), tmp_path / "out.yaml")
    pat, = Project.load(tmp_path / "out.yaml").patterns()
    t = 2 * (pat.x - pat.x[0]) / (pat.x[-1] - pat.x[0]) - 1
    series = legendre.legval(t, [9, 1, -.5]) if terms else 0
    assert np.allclose(pat.background_curve(),
                       np.interp(pat.x, [.3, 1, 3.5], [50, 20, 10]) + series)
    assert ("b*" in doc["refine"]["free"][0]) == bool(terms)
    own = pat.phases["Silicon"]
    assert pat.radiation == "electron"
    assert (own.texture, own.r, own.random) == ("exponential", .8, .1)
    assert "Sasa" in notes[0] and "second orientation" in notes[1]


@pytest.mark.parametrize("proffun, eta", [("1", 0), ("2", 1), ("3", .5)])
def test_strain_tensor(tmp_path, proffun, eta):
    """Jana's terms are components of the symmetric tensor, st220 six times in the sum."""
    x = np.arange(10, 100, .05)
    tensor = [2., 0, 0, 1.5, 0, 1.5, 0, 0, 0, 0, 2., 0, 1.5, 0, 2.]
    doc, notes = powder(
        tmp_path, ["radtype 2 dattype 2 lambda 1.5"], x,
        ["bckgtype 1 bckgnum 3 asymm 0", f"proffun {proffun} strain 2"],
        [*BLOCKS, "# Gaussian parameters - GU,GV,GW,GP", *numbers([0, 0, 300, 0], "000"),
         "# Lorentzian parameters - LX,LXe,LY,LYe", *numbers([2, 0, 0, 0, .5], "00000"),
         "# Strain parameters", *numbers(tensor, "100100000000000")])
    r = Project.load(tmp_path / "out.yaml").refinement()
    own = r.patterns[0].phases["Silicon"]
    assert own.eta == eta and not any("strain" in n for n in notes)
    assert own.strain["st400"] == pytest.approx(2 / DEG**2, rel=1e-6)
    assert own.strain["st220"] == pytest.approx(9 / DEG**2, rel=1e-6)
    assert {n for n in sum(doc["refine"]["free"], []) if ":st" in n} == {
        "Silicon:st400", "Silicon:st220"}
    assert sum(":st" in n for n in r.constraints()[1]) == 2


def test_strain_terms_tied_by_symmetry_are_released_together():
    P4 = SuperspaceGroup.from_symbol("P 4/m m m")
    values = [[1., 0, 0, .5, 0, .5, 0, 0, 0, 0, 1., 0, .5, 0, 1.], [True] + [False] * 14]
    pattern, refined, notes = {"phases": {"p": {}}}, [], []
    _strain("p", P4, {"strain": "2", "proffun": "2"}, {"strain parameters": ("", *values)},
            pattern, refined, notes)
    assert refined == ["p:st400", "p:st040"] and not notes
    values[0][2] = .4                        # st301, which no fourfold axis allows
    _strain("p", P4, {"strain": "2"}, {"strain parameters": ("", *values)}, pattern, refined, notes)
    assert "forbids" in notes[0] and "st301" not in pattern["phases"]["p"]["strain"]


@pytest.mark.parametrize("lamp", ["cuk1sharp.lam", "mystery.lam"])
def test_fundamental_parameters(tmp_path, lamp):
    x = np.arange(10, 100, .05)
    doc, notes = powder(
        tmp_path, ["radtype 1 dattype 2 lambda 1.540593 lpfactor 0"], x,
        [f"bckgtype 1 bckgnum 3 asymm 4 radprim 200 radsec 200 lamfile {lamp} usersw 1 useds 1 "
         "usehs 1 usepsoll 1 usessoll 0", "proffun 4"],
        ["# Shift parameters - zero,sycos,sysin", *numbers([0, 4, 3], "011"),
         "# Fundamental parameters", *numbers([.1, .5, 12, 15, 14, 2.5, 2.3], "0100000"), *BLOCKS,
         "# Gaussian parameters - CSizeG,CSizeGA,StrainG,StrainGA",
         *numbers([80, 0, .1, 0], "0000"),
         "# Lorentzian parameters - CSizeL,CSizeLA,StrainL,StrainLA",
         *numbers([50, 0, .2, 0], "1000")])
    pat, = Project.load(tmp_path / "out.yaml").patterns()
    assert pat.instrument.terms == dict(radius=200, slit=.1, divergence=.5, source=12, sample=15,
                                        slit_length=14, soller_in=2.5)
    # Jana takes 0.04 cos(theta) degrees from the position; so does a displacement
    assert np.degrees(2 * pat.displacement / pat.radius) == pytest.approx(.04, rel=1e-4)
    assert np.degrees(pat.transparency / 2 / pat.radius) == pytest.approx(.03, rel=1e-4)
    assert any("mystery" in n for n in notes) == (lamp == "mystery.lam")
    if lamp == "mystery.lam":
        assert pat.line_width == pytest.approx([.5])
    # sizes with a Scherrer constant of one; Jana's strain is FWHM / tan(theta), twice delta d / d
    found = pat.microstructure("Silicon")
    assert found["Lorentzian"] == pytest.approx((50, .1), rel=1e-4)
    assert found["Gaussian"] == pytest.approx((80, .05), rel=1e-4)
    free = sum(doc["refine"]["free"], [])
    assert {"instrument:divergence", "displacement", "transparency", "Silicon:X"} <= set(free)
    assert np.isfinite(Project.load(tmp_path / "out.yaml").refinement().calculate()[0]).all()


TOF = ["# TOF parameters - zero, difc, difa", " 4.000000 12000.00-1.000000".ljust(60) + "010",
       "# TOF absorption parameter", *numbers([.5], "1"), *BLOCKS]


def widths(sig0):
    return ["# Gaussian parameters - sig0,sig1,sig2", *numbers([sig0, 900, 20], "110"),
            "# Lorentzian parameters - gam0,gam1,gam2", *numbers([1, 4, 2], "000")]


@pytest.mark.parametrize("sig0", [100, -900])
def test_time_of_flight(tmp_path, sig0):
    x = np.arange(9, 40, .005)
    doc, notes = powder(tmp_path, ["radtype 2 dattype -2 toftth 90"], x,
                        ["bckgtype 1 bckgnum 3 asymm 0 usetofab 1 tofjason 0 tofkey 1", "proffun 3",
                         "skipfrto 20 21"], TOF + widths(sig0))
    project = Project.load(tmp_path / "out.yaml")
    pat, = project.patterns()
    assert pat.x[0] == 9000 and not ((pat.x > 20000) & (pat.x < 21000)).any()    # ms to us
    d = np.array([.8, 1.5, 3.])
    assert pat.position(d) == pytest.approx(4 + 12000 * d - d * d)
    _, _, variance, lorentz = pat.shape(d, pat.phases["Silicon"])
    want = sig0 + 900 * d**2 + 20 * d**4
    assert (want.min() < 0) == (sig0 < 0) == any("negative" in n for n in notes)
    assert variance == pytest.approx(abs(want))
    assert lorentz == pytest.approx(1 + 4 * d + 2 * d * d)
    # mean path in a cylinder 16 R / (3 pi): the same loss as exp(-A d) when it is small
    small = 1e-3 * d
    assert np.log(pat.transmission(pat.muR * pat.wavelengths(small))) \
        == pytest.approx(-.5 * small, rel=5e-3)
    assert ["difC", "muR", "sig0", "sig1"] == sorted(doc["refine"]["free"][1])
    r = project.refinement()
    r.released = doc["refine"]["free"][0]                    # background and scale, not beta0
    assert r.constraints()[1] == ["b0", "b1", "b2", "Silicon:scale"]
    r.released = ["*"]
    assert np.isfinite(r.refine(cycles=1).Rwp)


def two_phases(folder, head, x, settings, shared, own):
    """Silicon twice, with what `own` lists for each."""
    second = ["phase Other", *SILICON[2:]]
    m40 = [SI40[0], *SI40[0:1], *numbers([2, 0, 0, 0, 0, .3], "100001"), *numbers([0] * 6),
           *numbers([0] * 6), *SI40[3:], *atom("Si1_2", 1, 1, 1, (.125, .125, .125), .006,
                                               "0000100000")]
    m90 = ["datblock Block1", *head, "end", "Data Block1",
           *(f"{v:11.4f}{10 + np.sin(v):10.4f}{1:9.4f}" for v in x)]
    m41 = [settings, "phase Silicon", "proffun 3", "phase Other", "proffun 3", "end", STARS,
           *shared, "### phase Silicon", *own[0], "### phase Other", *own[1],
           "-" * 20 + "   s.u. block   " + "-" * 20]
    base = write(folder, [*SILICON[1:], "-" * 60, *second], m40, m90, m41)
    doc, notes = convert(base, folder / "out.yaml")
    return doc, notes, Project.load(folder / "out.yaml").patterns()[0]


def test_asymmetry_and_widths_of_each_phase(tmp_path):
    terms = [-.15, .83, -.006, .077]

    def shape(U, V, W, flags):
        return [*BLOCKS[2:], "# Gaussian parameters - U,V,W,P", *numbers([U, V, W, 0], flags),
                "# Lorentzian parameters - LX,LXe,LY,LYe", *numbers([2, 0, 5, 0], "0000")]
    doc, notes, pat = two_phases(
        tmp_path, ["radtype 2 dattype 2 lambda 1.5"], np.arange(10, 100, .05),
        "bckgtype 1 bckgnum 3 asymm 402",
        ["# Shift parameters - zero,sycos,sysin", *numbers([0, 0, 0], "000"), *BLOCKS[:2],
         "# Asymmetry parameters", *numbers(terms, "0100")],
        [shape(40, -65, 23, "0010"), shape(0, 0, 12, "0010")])
    assert not notes and pat.abs_width                      # 40 t^2 - 65 t + 23 changes sign
    assert [pat.profile[f"asym{k}"] for k in (1, 2, 3, 4)] == pytest.approx(terms)
    width2 = 8 * np.log(2) * 1e-4
    assert [pat.profile[k] / width2 for k in "UVW"] == pytest.approx([40, -65, 23], rel=1e-5)
    other = pat.terms(pat.phases["Other"])
    assert [other[k] / width2 for k in "UVW"] == pytest.approx([0, 0, 12], rel=1e-5)
    assert {"asym2", "W", "Other:W"} <= set(doc["refine"]["free"][1])


def test_howard_asymmetry(tmp_path):
    shape = [*BLOCKS[2:], "# Gaussian parameters - U,V,W,P", *numbers([0, 0, 12, 0], "0010"),
             "# Lorentzian parameters - LX,LXe,LY,LYe", *numbers([2, 0, 5, 0], "0000")]
    doc, notes, pat = two_phases(
        tmp_path, ["radtype 2 dattype 2 lambda 1.5"], np.arange(10, 100, .05),
        "bckgtype 1 bckgnum 3 asymm 1",
        ["# Shift parameters - zero,sycos,sysin", *numbers([0, 0, 0], "000"), *BLOCKS[:2],
         "# Asymmetry parameters", *numbers([8.6], "1")], [shape, shape])
    assert not notes and pat.profile["howard"] == pytest.approx(.086)
    assert "howard" in doc["refine"]["free"][1]
    # corrections that are not carried over are named
    m41, = tmp_path.glob("*.m41")
    m41.write_text(m41.read_text().replace("proffun 3", "proffun 3 rough 1 illum 1 focusBB 0", 1))
    assert [note.split()[-1] for note in convert(m41, tmp_path / "out.yaml")[1]] == [
        "correction", "'illum'"]


def test_widths_of_each_phase_by_time_of_flight(tmp_path):
    doc, notes, pat = two_phases(
        tmp_path, ["radtype 2 dattype -2 toftth 90"], np.arange(9, 40, .005),
        "bckgtype 1 bckgnum 3 asymm 0 tofjason 0 tofkey 1", TOF[:2] + BLOCKS[:2],
        [BLOCKS[2:] + widths(100), BLOCKS[2:] + widths(300)])
    assert not notes and not pat.abs_width
    d = np.array([.8, 1.5, 3.])
    for name, sig0 in (("Silicon", 100), ("Other", 300)):
        assert pat.shape(d, pat.phases[name])[2] == pytest.approx(sig0 + 900 * d**2 + 20 * d**4)
    assert {"sig0", "sig1", "Other:sig0", "Other:sig1"} <= set(doc["refine"]["free"][1])
    from aperiodic.project import dump                      # and what is written after a refinement
    project = Project.load(tmp_path / "out.yaml")
    dump(project.updated(project.refinement()), tmp_path / "again.yaml")
    again, = Project.load(tmp_path / "again.yaml").patterns()
    assert again.phases["Other"].profile == pat.phases["Other"].profile


@pytest.mark.parametrize("flags", ["100000", "000000"])
def test_extinction(tmp_path, truth, flags):
    H = generate(truth, 0.6)[:, :3].astype(int)
    law = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
    m50 = [*P21C, "twin 2", "1 0 0", "0 -1 0", "0 0 -1"]
    m40 = crystal((.5, 0, 0, 0, 0, .3))
    m40[3:3] = [*numbers([0] * 6), *numbers([.8, 0, 0, 0, 0, 0], flags)]
    kind = ["iext 1 itypex 1 idistr 1 radius 0.02"]
    write(tmp_path, m50, m40, reflections(H, np.ones(len(H)), np.ones(len(H))), refine=kind)
    doc, notes = convert(tmp_path / "job", tmp_path / "out.yaml")
    assert not any("extinction" in n for n in notes)
    r = Project.load(tmp_path / "out.yaml")
    data = r.reflections()[0]
    r = r.refinement(data)
    assert r.extra["extinction"] == 1.6 and r.extra["scale"] == .5
    assert ("extinction" in doc["refine"].get("fix", [])) == (flags[0] == "0")
    twin = Twin([law], [.3])
    twin.overlap = r.twin.overlap
    want = Refinement(truth, data, scale=.5, twin=twin, extinction=1.6,
                      extinction_by_domain=True, extinction_model="becker-coppens")
    assert np.allclose(r.calculate()[0], want.calculate()[0], rtol=1e-6)
    write(tmp_path, m50, m40, reflections(H, np.ones(len(H)), np.ones(len(H))),
          refine=["iext 1 itypex 2 idistr 1"])
    doc, notes = convert(tmp_path / "job", tmp_path / "out.yaml")
    assert any("type of extinction" in n for n in notes) and doc["refine"]["extinction"] == 1e-4
