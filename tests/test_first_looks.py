"""What `refine` says by itself at the end: many negative U together, lines of a phase with the wrong
width; and mu R from the mass and the size of a can."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.pattern import cylinder_transmission
from aperiodic.project import Project, dump
from aperiodic.review import _why_low, absorption_for


def two(folder, name, *, muR=0.0, broad=0.0, U=.003, free=(), scale=1, main_free=()):
    """A main phase and a second one, whose lines are broader by `broad`."""
    second = {"scale": 6.0 * scale, "Y": broad}
    doc = {"phases": [
        {"name": "A", "cell": [6.1, 6.1, 7.3, 90, 90, 90], "symmetry": "P m m m", "atoms": [
            {"label": "Cu", "element": "Cu", "x": [0, 0, 0], "U": U},
            {"label": "V", "element": "Ni", "x": [.5, .5, .5], "U": U},
            {"label": "O", "element": "O", "x": [.5, 0, .3], "U": U}]},
        {"name": "B", "cell": [4.7, 4.7, 4.7, 90, 90, 90], "symmetry": "P m -3 m", "atoms": [
            {"label": "Ni", "element": "Ni", "x": [0, 0, 0], "U": .004}]}],
        "patterns": [{"name": "n", "file": "data.xye", "radiation": "neutron", "wavelength": 1.54,
                      "background": 2, "muR": muR, "limits": [10, 150],
                      "profile": {"U": .05, "V": -.05, "W": .12, "X": .02},
                      "phases": {"A": {"scale": 10.0 * scale}, "B": second}}],
        "refine": {"free": [["b*", "A:scale", "B:scale", *free]]}}
    dump(doc, folder / f"{name}.yaml")
    return folder / f"{name}.yaml"


def measure(folder, **drawn):
    """Draw counts from a model, on a background of 300."""
    x = np.arange(10, 150, .1)
    np.savetxt(folder / "data.xye", np.column_stack([x, x * 0 + 1, x * 0 + 1]))
    p = Project.load(two(folder, "drawn", **drawn))
    p.doc["patterns"][0]["background"] = [300.0, 0.0]
    y = type(p)(p.doc, p.folder).refinement().calculate()[0]
    n = np.random.default_rng(3).poisson(y)
    np.savetxt(folder / "data.xye", np.column_stack([x, n, np.sqrt(n)]), fmt="%.3f %d %.4f")


U = ("A:Cu.Uiso", "A:V.Uiso", "A:O.Uiso")


def test_absorption_that_was_left_out(tmp_path, capsys):
    measure(tmp_path, muR=.8)
    assert main(["refine", str(two(tmp_path, "without", free=U))]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "look at this first" in text and "have a negative U together" in text
    assert "muR 0" in text and "A:Cu has a negative U" not in text
    assert main(["refine", str(two(tmp_path, "with", muR=.8, free=U))]) == 0
    assert "look at this first" not in capsys.readouterr().out


def test_absorption_that_is_refined_beside_U():
    bank = SimpleNamespace(muR=.3, plate=None)
    r = SimpleNamespace(patterns=[bank], _prefix=lambda i: "")
    told = _why_low(r, SimpleNamespace(esds={"muR": .02}), ["Cu", "O"], .002)
    assert "muR is free" in told and "hold it" in told


def test_how_much_absorption_stands_for_a_negative_U():
    # the cylinder integrated point by point, against the formula of Hewat
    theta = np.radians(np.linspace(5, 70, 40))
    for wave, muR in ((1.54, .5), (1.2, 1.0)):
        slope = np.polyfit(np.sin(theta)**2, np.log(cylinder_transmission(muR, theta)), 1)[0]
        lack = slope * wave**2 / (16 * np.pi**2)       # exp(-16 pi^2 U sin^2 / lambda^2)
        assert absorption_for(lack, wave) == pytest.approx(muR, rel=.03)


def test_lines_with_the_wrong_width(tmp_path, capsys):
    measure(tmp_path, broad=.9)
    assert main(["refine", str(two(tmp_path, "sharp"))]) == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "the lines of B are broader than in the model: with B:" in text
    assert "lines of A" not in text
    assert main(["refine", str(two(tmp_path, "free", free=("B:Y",)))]) == 0
    assert "the lines of" not in capsys.readouterr().out
    assert main(["refine", str(two(tmp_path, "over", broad=2.5))]) == 0
    assert "the lines of B are sharper" in " ".join(capsys.readouterr().out.split())


# The can ------------------------------------------------------------------------------------
def test_absorption_from_what_was_weighed(tmp_path, capsys):
    # vanadium by hand: 1 g in 5 mm x 50 mm; 5.08 b absorbed at 1.798 A and 5.10 b scattered
    by_hand = 0.6022 / 50.94 * (5.08 + 5.10) / (np.pi * .5 * 5)
    can = ["--mass", "1", "--height", "50", "--radius", "5"]
    assert main(["absorption", "V", "--neutrons", "--wavelength", "1.798", *can, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["muR"] == pytest.approx(by_hand, rel=.01)
    # the same as a packing
    measure(tmp_path)
    job = str(tmp_path / "drawn.yaml")
    out = []
    for given in (can, ["--packing", ".6", "--radius", "5"]):
        assert main(["absorption", job, "--phase", "A", *given, "--json"]) == 0
        out.append(json.loads(capsys.readouterr().out))
    filled = 1 / (np.pi * .25 * 5)
    density = float(out[1]["report"].split(" g/cm^3")[0].split()[-1])
    assert out[0]["data"]["muR"] / out[1]["data"]["muR"] == pytest.approx(filled / density / .6, rel=1e-3)


@pytest.mark.parametrize("wrong, told", [
    (["--mass", "1", "--radius", "5"], "needs --height"),
    (["--height", "50", "--radius", "5"], "goes with --mass"),
    (["--mass", "100", "--height", "50", "--radius", "5", "--density", "6.1"], "more than"),
    (["--mass", "1", "--height", "50", "--radius", "5", "--packing", ".5"], "leave it out")])
def test_what_a_can_needs(wrong, told, capsys):
    assert main(["absorption", "V", "--neutrons", "--wavelength", "1.8", *wrong]) == 2
    assert told in capsys.readouterr().err
