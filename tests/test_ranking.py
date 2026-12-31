"""`rank`: the unit in which chi^2 is measured against theory, the choice against drawn patterns whose
model is known."""
import csv
import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from aperiodic.__main__ import main
from aperiodic.project import Project, dump
from aperiodic.ranking import Fitted, common_range, names_of, rank, runs


def correlated(rng, n, phi):
    """Noise whose neighbours are correlated by phi: 1 + 2 (phi + phi^2 + ..) = (1 + phi) / (1 - phi)"""
    return lfilter([1], [1, -phi], rng.standard_normal(n + 400))[400:]


@pytest.mark.parametrize("phi", [0, .5, .9])
def test_what_a_useless_parameter_takes(phi):
    rng, n = np.random.default_rng(4), 4000
    known, seen, taken = (1 + phi) / (1 - phi), [], []
    for _ in range(150):
        e = correlated(rng, n, phi)
        t = runs(e, [(0, n)])
        # five smooth curves that have nothing to do with the data
        X = np.column_stack([gaussian_filter1d(rng.standard_normal(n), 60) for _ in range(5)])
        Q = np.linalg.qr(X)[0]
        rest = e - Q @ (Q.T @ e)
        seen.append(t)
        taken.append((e @ e - rest @ rest) / 5 / (rest @ rest / n * t))
    assert np.mean(seen) == pytest.approx(known, rel=.06)
    assert np.mean(taken) == pytest.approx(1, abs=.12)


def test_two_patterns_do_not_run_into_each_other():
    a = correlated(np.random.default_rng(2), 1000, .7)
    twice = runs(np.r_[a, a], [(0, 1000), (1000, 2000)])
    assert twice == pytest.approx(runs(a, [(0, 1000)])) and twice > 3


def line_fits(rng, truth, phi=0.0):
    """Polynomials of rising order through noisy points, as models."""
    n = 1500
    x = np.linspace(-1, 1, n)
    y = np.polynomial.legendre.legval(x, truth) + correlated(rng, n, phi)
    out = []
    for order in range(1, 8):
        V = np.polynomial.legendre.legvander(x, order)
        left = y - V @ np.linalg.lstsq(V, y, rcond=None)[0]
        out.append(Fitted(f"p{order}", "", parameters=order + 1, converged=True, x=x, y=y,
                          sigma=np.ones(n), weights=np.ones(n), misfit=left,
                          figures={"Rwp": .1, "S": 1}, parts=[("", "deg", 0, n)]))
    return out


@pytest.mark.parametrize("phi", [0, .8])
def test_the_order_that_was_drawn_is_chosen(phi):
    rng, size = np.random.default_rng(1), 1 / (1 - phi)
    truth = [3, 1, -.6 * size, .5 * size]                 # of order 3
    chosen = [rank(line_fits(rng, truth, phi)).best.name for _ in range(80)]
    assert chosen.count("p3") >= 72


def test_a_model_without_a_result_or_rest_is_not_the_best():
    models = line_fits(np.random.default_rng(1), [3, 1, -.6, .5])
    models[2].converged = False
    found = rank([*models, Fitted("lost", "", failed="no data")])
    assert found.best.name == "p4" and found.models[-1].name == "lost"
    assert found.models[-2] is models[2] and models[2].said == "not converged"
    models[0].y = models[0].y + 1
    assert not rank(models).comparable


# Whole projects ---------------------------------------------------------------------------
def model(folder, name, x=.23, free=(), limits=(12, 90), file="data.xye", **atom):
    doc = {"phases": [{"name": "A", "cell": [5.1, 5.1, 7.3, 90, 90, 90], "symmetry": "P 1",
                       "atoms": [{"label": "Fe", "element": "Fe", "x": [0, 0, 0], "U": .005},
                                 {"label": "O", "element": "O", "x": [.5, .5, x], "U": .01, **atom}]}],
           "patterns": [{"name": "n", "file": file, "radiation": "neutron", "wavelength": 1.8,
                         "background": 2, "limits": list(limits),
                         "profile": {"U": .05, "V": -.05, "W": .12, "X": .02}}],
           "refine": {"free": [["b*", "A:scale", *free]]}}
    dump(doc, folder / f"{name}.yaml")
    return str(folder / f"{name}.yaml")


@pytest.fixture
def measured(tmp_path):
    x = np.arange(10, 100, .05)
    np.savetxt(tmp_path / "data.xye", np.column_stack([x, x * 0 + 1, x * 0 + 1]))
    path = model(tmp_path, "drawn", .27, limits=(5, 120))
    p = Project.load(path)
    p.doc["patterns"][0] |= {"background": [400.0, 30.0], "phases": {"A": {"scale": 30.0}}}
    curve = Project(p.doc, p.folder) if not hasattr(p, "patterns") else type(p)(p.doc, p.folder)
    y = curve.refinement().calculate()[0]
    for k, seed in enumerate((1, 2)):
        drawn = np.random.default_rng(seed).poisson(y)
        np.savetxt(tmp_path / f"data{k or ''}.xye",
                   np.column_stack([x, drawn, np.sqrt(np.maximum(drawn, 1))]), fmt="%.3f %d %.4f")
    return tmp_path


def test_the_command(measured, capsys):
    files = [model(measured, "held"),
             model(measured, "right", free=["A:O.z"]),
             model(measured, "more", free=["A:O.x", "A:O.y", "A:O.z", "A:Fe.U11"], limits=(15, 95)),
             model(measured, "wrong", element="Zz")]
    out = measured / "r"
    assert main(["rank", *files[:3], "-o", str(out), "--data", str(measured / "data.xye"),
                 str(measured / "data1.xye")]) == 0
    text = capsys.readouterr().out
    assert "the limits 15 to 90" in text and text.count("right fits best for its number") == 2
    assert "each of its 1 more parameters" in text or "each of its 1 more" in text
    with open(out / "ranking.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 and {r["said"] for r in rows if r["model"] == "held"} == {"much worse"}
    again = Project.load(rows[0]["project"])
    assert again.phases[0].structure.atoms[1].x[2] == pytest.approx(.27, abs=.002)


def test_the_answer_for_programs(measured, capsys):
    files = [model(measured, "held"), model(measured, "right", free=["A:O.z"])]
    assert main(["rank", *files, "-o", str(measured / "r"), "--json", "--processes", "1"]) == 0
    answer = json.loads(capsys.readouterr().out)
    found, = answer["data"]["rankings"]
    assert found["best"] == "right" and found["comparable"]
    assert found["models"][1]["worse_by"] > 10


def test_a_combination_that_is_not_determined_does_not_count(measured, capsys):
    # the scale and both occupancies: one of the three can be had from the others
    files = [model(measured, "right", free=["A:O.z"]),
             model(measured, "all", free=["A:O.z", "A:O.occ", "A:Fe.occ"])]
    assert main(["rank", *files, "-o", str(measured / "r"), "--json"]) == 0
    a, b = json.loads(capsys.readouterr().out)["data"]["rankings"][0]["models"]
    assert (a["model"], b["model"]) == ("right", "all") and a["converged"] and b["converged"]
    assert b["parameters"] == a["parameters"] + 1
    assert any("do not determine" in d and "occ" in d for d in b["doubts"])


def test_models_with_ranges_of_their_own_are_not_compared(measured, capsys):
    files = [model(measured, "a"), model(measured, "b", limits=(15, 95))]
    assert main(["rank", *files, "-o", str(measured / "r"), "--own-range"]) == 1
    assert "not refined against the same points" in capsys.readouterr().out


def test_names_and_ranges(tmp_path):
    assert names_of(["a/m.yaml", "b/m.yaml", "c.yaml"]) == ["a_m", "b_m", "c"]
    docs = [{"patterns": [{"file": "d", "limits": [1, 5], "exclude": [[2, 3]]}]},
            {"patterns": [{"file": "d"}]}]
    assert common_range(docs, [tmp_path] * 2)
    assert docs[1]["patterns"][0]["limits"] == [1, 5] and docs[1]["patterns"][0]["exclude"]
    docs[0]["patterns"][0]["limits"], docs[1]["patterns"][0]["limits"] = [1, 3], [4, 5]
    with pytest.raises(ValueError, match="no range in common"):
        common_range(docs, [tmp_path] * 2)
