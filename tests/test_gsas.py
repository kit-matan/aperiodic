"""GSAS-II projects, and instrument and experiment files of both GSAS, made here by hand. The
widths, places and backgrounds they stand for are worked out from their definitions."""
import pickle
import sys
from types import ModuleType

import gemmi
import numpy as np
import pytest
from scipy.integrate import quad
import yaml

from aperiodic import gsas
from aperiodic.__main__ import main
from aperiodic.profile import tof_matrices
from aperiodic.project import Project
from aperiodic.symmetry import SuperspaceGroup

LAMBDA, CELL = 1.54, [4.594, 4.594, 2.959, 90, 90, 90]
OLD = {  # an instrument of GSAS: zero and widths in hundredths of a degree
    "ICONS": "  1.540510  1.544330   1.50000         0      0.90    0    0.5000",
    "PRCF1 ": "    3    8      0.01",
    "PRCF11": "   5.000000E+00  -3.000000E+00   4.000000E+00   0.000000E+00",
    "PRCF12": "   2.000000E+00   3.000000E+00   1.500000E-02   1.000000E-02"}


def lines(rows, front="INS  1"):
    return "".join(f"{front}{k:>6s}{v:68s}\n" for k, v in rows.items())


@pytest.fixture()
def variable(monkeypatch):
    """A parameter as GSAS-II names it, of a class of its own module."""
    module = ModuleType("GSASIIobj")

    class G2VarObj:
        def __init__(self, phase, histogram, name, atom=None):
            self.phase, self.histogram, self.name, self.atom = phase, histogram, name, atom
    G2VarObj.__module__, G2VarObj.__qualname__ = "GSASIIobj", "G2VarObj"
    module.G2VarObj = G2VarObj
    monkeypatch.setitem(sys.modules, "GSASIIobj", module)
    return G2VarObj


def space_group(symbol, laue, system):
    """The operations as GSAS-II keeps them: half of them, if there is a centre at the origin."""
    ops = list(gemmi.SpaceGroup(symbol).operations().sym_ops)
    rows = [(np.array(o.rot) // o.DEN, np.array(o.tran) / o.DEN) for o in ops]
    half = []
    for R, t in rows:
        if not any(np.array_equal(R, -r) for r, _ in half):
            half.append((R, t))
    return {"SpGrp": symbol, "SGLaue": laue, "SGSys": system, "SGUniq": "", "SGInv": True,
            "SGCen": [np.zeros(3)], "SGOps": half}


def atom(label, kind, x, U, key, flags="XU", occ=1.0):
    return [label, kind, flags, *x, occ, "", 2, "I", U, *[0.0] * 6, key]


def group_of(**more):
    """How a phase is in a pattern."""
    return {"Use": True, "Scale": [1.0, False], "LeBail": False,
            "Size": ["isotropic", [0.5, 1.0, 1.0], [True, False, False], [0, 0, 1]],
            "Mustrain": ["isotropic", [2000.0, 1000.0, 1.0], [False] * 3, [0, 0, 1]],
            "HStrain": [[0.0, 0.0], [False, False]], "Pref.Ori.": ["MD", 1.0, False, [0, 0, 1]],
            "Extinction": [0.0, False], "Babinet": {"BabA": [0.0, False]}, **more}


def write(path, variable, powers=(400., 60., -30.), own=None, sample=None, curve=None):
    """A project of rutile with one pattern."""
    x = np.arange(20, 130, 0.05)
    y = np.full(len(x), 500.) if curve is None else curve
    # powers of a scale from -1 to 1 between the limits
    inside = (x > 24.99) & (x < 125.01)
    back = np.where(inside, np.polyval(powers[::-1], (x - 75) / 50), 0)
    instrument = {k: [v, v, False] for k, v in {
        "Type": "PNC", "Lam": LAMBDA, "Zero": 0.02, "Polariz.": 0.5, "U": 50., "V": -30., "W": 40.,
        "X": 0.0, "Y": 0.0, "Z": 0.0, "SH/L": 0.01, "Azimuth": 0.0}.items()}
    instrument["Zero"][2] = True
    name = "PWDR rutile.xy Bank 1"
    phase = {"ranId": 11, "General": {
        "Name": "rutile", "Type": "nuclear", "AtomPtrs": [3, 1, 7, 9], "doPawley": False,
        "Cell": [True, *CELL, 62.4], "SGData": space_group("P 42/m n m", "4/mmm", "tetragonal")},
        "Atoms": [atom("Ti", "Ti", [0, 0, 0], .005, 1, "U"),
                  atom("O 1", "O", [.305, .305, 0], .007, 2)],
        "Histograms": {name: own or group_of()}, "RBModels": {}}
    items = [
        [["Controls", {"LastSavedUsing": "5800"}]],
        [["Restraints", {"rutile": {"Bond": {"Use": True, "Range": 1.1, "wtFactor": 1.0, "Bonds": [
            [[1, 2], ["1", "1"], 1.95, .01]]}, "Plane": {"Use": True, "Planes": []}}}]],
        [["Constraints", {"Phase": [
            [[1.0, variable(11, None, "AUiso", 1)], [0.5, variable(11, None, "AUiso", 2)],
             None, None, "e"],
            [[1.0, variable(11, None, "dAy", 2)], None, None, "h"]]}]],
        [[name, [{"wtFactor": 1.0}, [x, y, 1 / np.maximum(y, 1), y, back, 0 * x]]],
         ["Limits", [(20., 129.95), [25., 125.], [60., 61.]]],
         ["Background", [["chebyschev-1", True, 3, *powers] if curve is not None else
                         ["chebyschev", True, 3, *powers],
                         {"nDebye": 0, "debyeTerms": [], "nPeaks": 0, "peaksList": []}]],
         ["Instrument Parameters", [instrument, {}]],
         ["Sample Parameters", {"ranId": 7, "Type": "Bragg-Brentano", "Gonio. radius": 200.0,
                                "Scale": [2.0, True], "Shift": [100.0, True],
                                "Transparency": [3.0, True], **(sample or {})}]],
        [["Phases", None], ["rutile", phase]]]
    with open(path, "wb") as f:
        for item in items:
            pickle.dump(item, f, 2)
    return x, back


def test_isotopes():
    from aperiodic.gsas import _atoms
    phase = {"General": {"Type": "nuclear", "AtomPtrs": [3, 1, 7, 9],
                         "Isotope": {"Ti": "48", "O-2": "18", "Ni": "Nat. Abund."}},
             "Atoms": [atom("Ti", "Ti", [0, 0, 0], .005, 1), atom("O", "O-2", [.3, .3, 0], .01, 2),
                       atom("Ni", "Ni", [.5, 0, 0], .01, 3)]}
    notes = []
    assert [a["element"] for a in _atoms(phase, notes, "a")[0]] == ["Ti48", "O18", "Ni"]
    assert notes == ["a: O2- is O18, without its charge"]


def test_a_project(tmp_path, variable, capsys):
    x, back = write(tmp_path / "a.gpx", variable)
    assert main(["import-gsas", str(tmp_path / "a.gpx"), str(tmp_path / "a.yaml")]) == 0
    said = capsys.readouterr().out
    assert "1 pattern" in said and "rutile: its 1 restraint" in said
    doc = yaml.safe_load((tmp_path / "a.yaml").read_text())
    phase, p = doc["phases"][0], doc["patterns"][0]
    assert phase["symmetry"] == "P 42/m n m" and phase["cell"] == CELL
    assert [a["label"] for a in phase["atoms"]] == ["Ti", "O_1"]
    assert p["limits"] == [25, 125] and p["exclude"] == [[60, 61]] and p["zero"] == .02
    own = p["phases"]["rutile"]
    # crystallites of 0.5 um, and a strain of 0.2 %: the FWHM is lambda/(D cos), and
    # 0.002 tan in the radians of 2 theta
    assert own["X"] == pytest.approx(np.degrees(LAMBDA / 5000))
    assert own["Y"] == pytest.approx(np.degrees(.002))
    # variances in centidegrees squared; and 0.1 mm towards the source at 200 mm
    assert p["profile"]["U"] == pytest.approx(8 * np.log(2) * 50 / 1e4)
    assert p["displacement"] == pytest.approx(.1) and p["radius"] == 200
    assert p["transparency"] == pytest.approx(.3)
    free = [set(s) for s in doc["refine"]["free"]]
    assert {"b[0-9]*", "rutile:scale"} == free[0]
    assert {"zero", "displacement", "transparency", "rutile:X"} <= free[1]
    assert "rutile:O_1.x" in free[2] and "rutile:O_1.y" not in free[2]          # held
    assert doc["refine"]["links"] == [{"target": "rutile:O_1.Uiso", "source": "rutile:Ti.Uiso",
                                       "factor": .5}]
    r = Project.load(tmp_path / "a.yaml").refinement()
    pat = r.patterns[0]
    assert np.allclose(pat.background_curve(), np.interp(pat.x, x, back), atol=1e-6)


def test_it_refines_to_the_model(tmp_path, variable):
    """A pattern calculated from the numbers of a project, refined after other ones."""
    write(tmp_path / "a.gpx", variable, own=group_of(Scale=[30.0, False]),
          curve=np.full(2200, 500.))
    gsas.convert([tmp_path / "a.gpx"], tmp_path / "a.yaml")
    doc = yaml.safe_load((tmp_path / "a.yaml").read_text())
    doc["patterns"][0].pop("limits"), doc["patterns"][0].pop("exclude")
    (tmp_path / "b.yaml").write_text(yaml.safe_dump(doc))
    y = Project.load(tmp_path / "b.yaml").refinement().calculate()[0]
    y = np.random.default_rng(1).poisson(y).astype(float)
    x, _ = write(tmp_path / "c.gpx", variable, own=group_of(
        Scale=[25.0, False], Size=["isotropic", [.7, 1., 1.], [True, False, False], [0, 0, 1]]),
        sample={"Shift": [0.0, True]}, curve=y)
    assert len(x) == len(y)
    gsas.convert([tmp_path / "c.gpx"], tmp_path / "c.yaml")
    r = Project.load(tmp_path / "c.yaml").refinement()
    fit = r.refine()
    got = {n: (fit.values[n], fit.esds[n]) for n in ("rutile:X", "displacement", "rutile:O_1.x")}
    for name, true in (("rutile:X", np.degrees(LAMBDA / 5000)), ("displacement", .1),
                       ("rutile:O_1.x", .305)):
        assert abs(got[name][0] - true) < 4 * got[name][1]


def test_strains_and_axes(tmp_path, variable):
    own = group_of(HStrain=[[1e-4, -2e-4], [True, True]],
                   Size=["uniaxial", [.5, .2, 1.], [True, True, False], [0, 0, 1]],
                   Mustrain=["isotropic", [2000., 1000., .5], [True, False, False], [0, 0, 1]])
    write(tmp_path / "a.gpx", variable, own=own)
    doc, _, notes = gsas.from_gpx(tmp_path / "a.gpx", tmp_path / "a.yaml")
    p = doc["patterns"][0]["phases"]["rutile"]
    a, _, c = p["cell"][:3]
    for h, k, l in ((1, 1, 0), (2, 1, 3)):      # 1/d^2 grows by D11 (h^2 + k^2) + D33 l^2
        assert (h * h + k * k) / a**2 + l * l / c**2 == pytest.approx(
            (h * h + k * k) * (CELL[0]**-2 + 1e-4) + l * l * (CELL[2]**-2 - 2e-4), rel=1e-12)
    assert p["width_axis"] == [0, 0, 1] and p["XA"] == pytest.approx(2.5 * p["X"])
    assert p["Y"] == p["YA"] == pytest.approx(np.degrees(.001))
    assert {"target": "rutile:YA", "source": "rutile:Y"} in doc["refine"]["links"]
    # the other half of the strain is Gaussian: a variance, hence U
    assert p["profile"]["U"] == pytest.approx(8 * np.log(2) * .005 + np.degrees(.001)**2)
    assert any("Gaussian" in n for n in notes)


def test_a_magnetic_group():
    """2'/m: what turns time is what GSAS-II lists as -1."""
    data = {"SpGrp": "P 2/m", "SGInv": True, "SGCen": [np.zeros(3)], "SpnFlp": [1, -1, -1, 1],
            "SGOps": [(np.eye(3), np.zeros(3)), (np.diag([-1, 1, -1]), np.zeros(3))]}
    group, listed = gsas._group("P 2'/m", data, True)
    assert listed == ["x,y,z,1", "-x,y,-z,-1", "-x,-y,-z,-1", "x,-y,z,1"]
    assert gsas._key(group) == gsas._key(SuperspaceGroup(["x,-y,z,+1", "-x,-y,-z,-1"], None))


def test_what_is_no_project(tmp_path):
    class Bad:
        def __reduce__(self):
            return open, (str(tmp_path / "made"), "w")
    (tmp_path / "a.gpx").write_bytes(pickle.dumps([["Controls", Bad()]], 2))
    try:
        gsas.read_gpx(tmp_path / "a.gpx")
    except ValueError:
        pass
    assert not (tmp_path / "made").exists()                # nothing in a file is ever run
    (tmp_path / "b.gpx").write_text("nothing")
    with pytest.raises(ValueError, match="not a project"):
        gsas.read_gpx(tmp_path / "b.gpx")


# Files of the instrument and of an experiment ---------------------------------------------------
def test_an_instrument_in_both_forms(tmp_path):
    (tmp_path / "a.prm").write_text(f"INS   HTYPE   PXCR{'':60s}\n" + lines(OLD))
    (tmp_path / "a.instprm").write_text(
        "#GSAS-II instrument parameter file; do not add/delete items!\nType:PXC\nLam1:1.54051\n"
        "Lam2:1.54433\nI(L2)/I(L1):0.5\nZero:0.015\nPolariz.:0.9\nU:5.0\nV:-3.0\nW:4.0\nX:2.0\n"
        "Y:3.0\nZ:0.0\nSH/L:0.025\n")
    old, new = (gsas._instrument(gsas.read_instrument(tmp_path / n)[0], [])
                for n in ("a.prm", "a.instprm"))
    assert old["profile"].pop("SHL") == pytest.approx(new["profile"].pop("SHL")) == .025
    assert old["profile"] == pytest.approx(new["profile"])
    assert old["wavelength"] == new["wavelength"] == [1.54051, 1.54433]
    assert old["zero"] == pytest.approx(new["zero"]) and old["ratio"] == .5
    assert new["polarization"] == pytest.approx(1 / 9)
    with pytest.raises(ValueError, match="no instrument parameters"):
        gsas.read_instrument(tmp_path / "a.prm", 2)


def test_a_peak_shape_without_widths_is_passed_over(tmp_path):
    two = OLD | {"PRCF11": "   0.000000E+00" * 4, "PRCF2 ": "    2    8      0.01",
                 "PRCF21": OLD["PRCF11"], "PRCF22": OLD["PRCF12"]}
    (tmp_path / "a.prm").write_text(f"INS   HTYPE   PXCR{'':60s}\n" + lines(two))
    found = gsas.read_instrument(tmp_path / "a.prm")[0]
    assert [found[k] for k in "UVW"] == [5, -3, 4]


def test_a_bank_of_an_instrument(tmp_path):
    text = "".join(f"#Bank {k}: of two\nType:PNT\ndifC:{1000 * k}\n2-theta:{45 * k}\nalpha:0.5\n"
                   "beta-0:0.03\nsig-1:40.\n" for k in (1, 2))
    (tmp_path / "a.instprm").write_text(text)
    assert gsas.read_instrument(tmp_path / "a.instprm", 2)[0]["difC"] == 2000
    p = gsas._instrument(gsas.read_instrument(tmp_path / "a.instprm")[0], [])
    assert p["two_theta"] == 45 and p["gsas_shape"] and p["profile"]["difC"] == 1000


def test_files_without_data_are_for_simulate(tmp_path, capsys):
    """An experiment of GSAS with the instrument alone, and what `simulate` makes of them."""
    (tmp_path / "a.prm").write_text(f"INS   HTYPE   PXCR{'':60s}\n" + lines(OLD))
    rows = {"PNAM": "  rutile", "ABC": "     4.594000  4.594000  2.959000    Y    0",
            "ANGLES": "   90.0000   90.0000   90.0000", "SG SYM": "  P 42/m n m",
            "AT  1A": "  TI        0.000000  0.000000  0.000000  1.000000TI1        2 000",
            "AT  1B": "  0.005000" + " " * 50 + "I", "AT  2B": "  0.007000" + " " * 50 + "I",
            "AT  2A": "  O         0.305000  0.305000  0.000000  1.000000O1         4 000"}
    (tmp_path / "a.EXP").write_text("".join(f"CRS1  {k:6s}{v:68s}\n" for k, v in rows.items()))
    out = tmp_path / "a.yaml"
    assert main(["import-gsas", str(tmp_path / "a.prm"), str(tmp_path / "a.EXP"), str(out)]) == 0
    assert "for simulate" in capsys.readouterr().out
    doc = yaml.safe_load(out.read_text())
    assert doc["phases"][0]["cell"] == CELL
    assert [(a["element"], a["U"]) for a in doc["phases"][0]["atoms"]] == [("Ti", .005),
                                                                            ("O", .007)]
    assert main(["simulate", str(out), "-o", str(tmp_path / "s"), "--range", "20", "80"]) == 0
    assert list(tmp_path.glob("s*"))
    with pytest.raises(ValueError, match="give a .gpx"):
        gsas.from_files([tmp_path / "a.prm"], out)


@pytest.mark.parametrize("a, b, L", [(.05, .03, 30), (.5, .1, 7)])
def test_the_lorentzian_of_time_of_flight(a, b, L):
    """GSAS-II folds it with two decays, where it should be a rise and a decay."""
    x = np.unique(np.concatenate([np.linspace(-20, 20, 21) * L, np.linspace(-3, 5, 17) / b]))

    def folded(X, rate):
        f = lambda s: np.exp(-rate * s) * L / (2 * np.pi) / ((X - s)**2 + L * L / 4)
        spots = [p for p in (X - L, X, X + L) if 0 < p < 40 / rate]
        return quad(f, 0, 40 / rate, points=spots or None, limit=500, epsabs=1e-13)[0]
    want = [a * b / (a + b) * (folded(X, a) + folded(X, b)) for X in x]
    got = tof_matrices(x + 5e4, [5e4], [a], [b], [1e-3], [L],
                       (np.array([0]), np.array([len(x)])), mirrored=True).toarray()[:, 0]
    assert abs(got - want).max() < 1e-3 * max(want)


def test_data_and_an_instrument_without_phases(tmp_path):
    """A project for `lines` and `cell`, with the bank that the data belong to."""
    text = "".join(f"#Bank {k}: of two\nType:PNT\ndifC:{1000 * k}\n2-theta:{-45 * k}\nalpha:0.5\n"
                   "beta-0:0.03\nsig-1:40.\n" for k in (1, 2))
    (tmp_path / "a.instprm").write_text(text)
    t = 4000 + 10 * np.arange(20)
    (tmp_path / "a.fxye").write_text("title\nBANK 2 20 20 CONS 4000 10 0 0 FXYE\n" + "".join(
        f"{v:12.1f}{5.:10.2f}{1.:10.2f}\n" for v in t))
    out = tmp_path / "a.yaml"
    assert main(["import-gsas", str(tmp_path / "a.fxye"), str(tmp_path / "a.instprm"),
                 str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert "phases" not in doc and "phases" not in doc["patterns"][0]
    assert doc["patterns"][0]["two_theta"] == 90
    assert doc["patterns"][0]["profile"]["difC"] == 2000
    fit = Project.load(out).lines()
    assert not fit.lines and fit.pat.x[0] == 4005
