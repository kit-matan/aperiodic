"""A series of refinements, on simulated data whose cells and atoms are known."""
import copy
import csv

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.parametric import Results, fits
from aperiodic.project import PowderProject, dump
from aperiodic.series import Series, described, expansion, find, read_table, route

TEMPERATURES = (10, 100, 200, 300)


def model(t=0.0):
    """Rutile, with a cell that grows by 2e-5 (a) and 1e-5 (c) per degree."""
    return {"phases": [{"name": "TiO2", "cell": [4.59 * (1 + 2e-5 * t)] * 2
                        + [2.96 * (1 + 1e-5 * t), 90, 90, 90], "symmetry": "P 42/m n m",
                        "atoms": [{"label": "Ti", "element": "Ti", "x": [0, 0, 0], "U": 0.006},
                                  {"label": "O", "element": "O", "x": [0.305, 0.305, 0],
                                   "U": 0.008}]}],
            "patterns": [{"name": "d", "file": "t10.xy", "format": "xy", "radiation": "neutron",
                          "wavelength": 1.54, "profile": {"U": 0.1, "V": -0.05, "W": 0.06},
                          "background": [120.0],
                          "phases": {"TiO2": {"scale": 1.0}}}],
            "refine": {"free": ["b*", "TiO2:scale", "TiO2:[ac]", "TiO2:*.x", "TiO2:*.Uiso"]}}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("series")
    x = np.arange(20, 130, 0.1)
    rng = np.random.default_rng(4)
    for t in TEMPERATURES:
        name = f"t{t}.xy"
        np.savetxt(out / name, np.c_[x, 100 + 0 * x, 10 + 0 * x])
        doc = model(t)
        doc["patterns"][0]["file"] = name
        y = PowderProject(doc, out).refinement().calculate()[0]
        y = rng.poisson(np.maximum(y, 0)).astype(float)
        np.savetxt(out / name, np.c_[x, y, np.sqrt(np.maximum(y, 1))])
    dump(model(0), out / "start.yaml")
    return out


def document(**more):
    return {"unit": "K", "files": "t{}.xy", "starts": "start.yaml", **more}


# Which file, in which order -------------------------------------------------------------
def test_files(tmp_path):
    for name in ("a_m20.dat", "a_1p5.dat", "a_300.dat", "a_x.dat", "b_300.dat"):
        (tmp_path / name).write_text("")
    assert find("a_{}.dat", tmp_path) == [(-20, ["a_m20.dat"]), (1.5, ["a_1p5.dat"]),
                                          (300, ["a_300.dat"])]
    assert find({5: "a_x.dat"}, tmp_path) == [(5, ["a_x.dat"])]
    assert find(str(tmp_path / "a_{}.dat"), "/elsewhere")[0] == (-20, [str(tmp_path / "a_m20.dat")])
    with pytest.raises(ValueError, match="not every pattern"):
        find(["a_{}.dat", "b_{}.dat"], tmp_path)
    with pytest.raises(ValueError, match="there is no c_"):
        find("c_{}.dat", tmp_path)
    with pytest.raises(ValueError, match="needs one"):
        find("a.dat", tmp_path)
    (tmp_path / "a_300.0.dat").write_text("")
    with pytest.raises(ValueError, match="the same value"):
        find("a_{}.dat", tmp_path)


def test_route():
    assert route([1, 2, 3, 4, 5], [2, 4]) == [(2, 2, None), (3, 2, 2), (1, 2, 2), (4, 4, None),
                                              (5, 4, 4)]
    assert route([1, 2, 3], [3]) == [(3, 3, None), (2, 3, 3), (1, 3, 2)]
    with pytest.raises(ValueError, match="no measurement at 7"):
        route([1, 2], [7])


# The refinements ------------------------------------------------------------------------
def test_a_series_of_powders(folder, tmp_path, capsys):
    path = folder / "series.yaml"
    path.write_text(yaml.safe_dump(document(distances=[["Ti", "O"]])))
    assert main(["series", str(path), "-o", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "wrote 4 projects" in text and "NOT CONVERGED" not in text
    out = read_table(tmp_path / "out" / "series.csv")
    x = out["temperature"]
    assert x.tolist() == list(TEMPERATURES)
    for name, start, slope in (("TiO2:a", 4.59, 2e-5), ("TiO2:c", 2.96, 1e-5)):
        off = (out[name] - start * (1 + slope * x)) / out[f"esd {name}"]
        assert abs(off).max() < 4
        value, esd = expansion(x, out[name], out[f"esd {name}"])
        assert value == pytest.approx(slope, abs=max(4 * esd, 1e-7))
    assert np.allclose(out["TiO2:V"], out["TiO2:a"] ** 2 * out["TiO2:c"])
    bond = [n for n in out if n.endswith("Ti-O")]
    assert bond and np.allclose(out[bond[0]], 1.95, atol=0.05)
    assert (tmp_path / "out" / "series.png").stat().st_size > 5000
    assert (tmp_path / "out" / "patterns.png").stat().st_size > 5000
    # each written project can be refined again, and the drawing be made again from the table
    assert main(["check", str(tmp_path / "out" / "temperature_200.yaml")]) == 0
    assert main(["series", str(path), "-o", str(tmp_path / "out"), "--table",
                 "--plot", "*O.x*"]) == 0
    assert "O.x" in capsys.readouterr().out


def test_each_starts_from_its_neighbour(folder, tmp_path):
    s = Series(document(starts={200: "start.yaml"}, vary="T"), folder, tmp_path)
    points = {p.value: p for p in s.run()}
    assert [points[t].source for t in TEMPERATURES] == ["100", "200", "start", "200"]
    assert all(p.converged for p in points.values())


def test_volume_esd(folder, tmp_path):
    """Of a tetragonal cell: a and c with their covariance, against the esds alone."""
    s = Series(document(files={10: "t10.xy"}), folder, tmp_path)
    p = s.run()[0]
    a, c = (p.values[f"TiO2:{n}"] for n in "ac")
    da, dc = (p.esds[f"TiO2:{n}"] for n in "ac")
    first, second = 2 * a * c * da, a * a * dc
    assert abs(first - second) <= p.esds["TiO2:V"] <= first + second


def test_expansion():
    x = np.array([0, 100, 200, 300.0])
    value, esd = expansion(x, 5 * (1 + 1e-5 * (x - 150)), np.full(4, 1e-4))
    assert value == pytest.approx(1e-5)
    assert esd == pytest.approx(1e-4 / np.sqrt(((x - 150) ** 2).sum()) / 5)
    assert expansion(x[:2], x[:2], x[:2] + 1) is None


@pytest.mark.parametrize("change, message", [
    ({"start": 1}, "unknown"), ({"starts": {77: "start.yaml"}}, "no measurement at 77"),
    ({"distances": ["Ti", "O"]}, "pairs"), ({"files": "u{}.xy"}, "there is no u")])
def test_refusals(folder, change, message):
    with pytest.raises(ValueError, match=message):
        Series({**document(), **change}, folder)


def test_two_files_for_one_pattern(folder, tmp_path):
    doc = document(files={10: ["t10.xy", "t100.xy"]})
    with pytest.raises(ValueError, match="1 patterns"):
        Series(copy.deepcopy(doc), folder, tmp_path).run()


# Functions of what was refined ----------------------------------------------------------------
def results(x, covariance, **columns):
    names = list(columns)
    return Results("T", x, columns, {n: np.full(len(x), np.sqrt(covariance[k, k]))
                                     for k, n in enumerate(names)},
                   [(names, covariance)] * len(x))


def test_formulas_have_the_errors_of_correlated_numbers():
    x = np.array([1., 2., 3.])
    S = np.array([[4e-6, 3e-6], [3e-6, 9e-6]])
    r = results(x, S, a=5 + x, b=7 - x)
    r.add("ratio", "a/b")
    r.add("twice", "ratio + ratio*T")            # by way of another
    a, b = 5 + x, 7 - x
    want = np.sqrt((S[0, 0] - 2 * S[0, 1] * a / b + S[1, 1] * (a / b) ** 2)) / b
    assert np.allclose(r.values["ratio"], a / b) and np.allclose(r.esds["ratio"], want)
    assert np.allclose(r.esds["twice"], want * (1 + x))
    for name, text, message in (("a", "b", "already"), ("c", "d*2", "needs d")):
        with pytest.raises(ValueError, match=message):
            r.add(name, text)


def test_a_line_through_two_columns_is_generalised_least_squares():
    """Straight lines that share a slope, against the normal equations."""
    x, rng = np.linspace(0, 10, 9), np.random.default_rng(2)
    S = np.array([[4., 3.], [3., 9.]]) * 1e-4
    noise = rng.multivariate_normal([0, 0], S, len(x))
    r = results(x, S, a=1 + .3 * x + noise[:, 0], b=2 + .3 * x + noise[:, 1])
    fit, = fits(r, [{"y": "a", "function": "p + s*T"}, {"y": "b", "function": "q + s*T"}])
    A = np.zeros((18, 3))
    A[::2, 0], A[1::2, 1], A[:, 2] = 1, 1, np.repeat(x, 2)
    y, W = np.column_stack([r.values["a"], r.values["b"]]).ravel(), np.kron(np.eye(9),
                                                                          np.linalg.inv(S))
    N = A.T @ W @ A
    want = np.linalg.solve(N, A.T @ W @ y)
    chi2 = (y - A @ want) @ W @ (y - A @ want)
    order = [fit.names.index(n) for n in "pqs"]
    assert np.allclose(fit.values[order], want) and fit.chi2 == pytest.approx(chi2)
    assert np.allclose(fit.esds[order], np.sqrt(np.diag(np.linalg.inv(N)) * max(1, chi2 / 15)))
    assert fit.free == 15 and fit.converged


def test_a_transition():
    """A power law below a transition, from the rough start one would read off a drawing."""
    x = np.arange(80., 141., 4)
    y = np.where(x < 117.5, 1 + .05 * np.maximum(117.5 - x, 0) ** .35, 1)
    y = y + np.random.default_rng(5).normal(0, 5e-4, len(x))
    r = results(x, np.array([[2.5e-7]]), r=y)
    fit, = fits(r, [{"y": "r", "function": "r0 + k*(Tc - T)^n if T < Tc else r0",
                     "start": {"Tc": 115, "n": .5}}])
    got = dict(zip(fit.names, zip(fit.values, fit.esds)))
    for name, true in (("r0", 1), ("k", .05), ("n", .35), ("Tc", 117.5)):
        assert abs(got[name][0] - true) < 4 * got[name][1]
    assert got["n"][1] < .03
    curve = fit.curves["r"]
    assert len(curve[0]) == 400 and curve[1].min() > .99


@pytest.mark.parametrize("item, message", [
    ({"y": "a"}, "needs y and function"), ({"y": "z", "function": "p"}, "no column"),
    ({"y": "a", "function": "p", "range": [20, 30]}, "nowhere in the range"),
    ({"y": "a", "function": "p", "start": {"q": 1}}, "has no q"),
    ({"y": "a", "function": "p+q*T+r*T^2+s*T^3"}, "but only 3")])
def test_fits_that_make_no_sense(item, message):
    with pytest.raises(ValueError, match=message):
        fits(results(np.array([1., 2., 3.]), np.eye(1), a=np.ones(3)), [item])


def test_the_command_with_the_numbers_in_the_files(folder, tmp_path, capsys):
    """The temperature stands at the head of each file; expansion and c/a from the results."""
    for k, t in enumerate(TEMPERATURES):
        text = (folder / f"t{t}.xy").read_text()
        (tmp_path / f"run{k}.xy").write_text(f"# Temp (K) = {t}\n" + text)
    (tmp_path / "start.yaml").write_text((folder / "start.yaml").read_text().replace(
        "t10.xy", "run0.xy"))
    doc = document(files="run*.xy", read="Temp (K)", vary="T",
                   formulas={"c/a": "TiO2:c/TiO2:a"},
                   fits=[{"y": "TiO2:a", "function": "a0*(1 + 1e-5*alpha*T)"},
                         {"y": "c/a", "function": "p + q*T"}])
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(doc))
    assert main(["series", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out")]) == 0
    assert "a0*(1 + 1e-5*alpha*T), 4 values" in capsys.readouterr().out
    out = read_table(tmp_path / "out" / "series.csv")
    ratio = read_table(tmp_path / "out" / "formulas.csv")
    assert out["T"].tolist() == list(TEMPERATURES)
    assert np.allclose(ratio["c/a"], out["TiO2:c"] / out["TiO2:a"])
    rows = {r[1]: (float(r[2]), float(r[3])) for r in csv.reader(
        open(tmp_path / "out" / "fits.csv")) if r[1] != "parameter"}
    assert abs(rows["alpha"][0] - 2) < 4 * rows["alpha"][1] < 1
    # the same from what was kept
    assert main(["series", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out"), "--table"]) == 0
    assert "alpha" in capsys.readouterr().out
    (tmp_path / "out" / "covariances.npz").unlink()
    assert main(["series", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out"), "--table"]) == 2


def test_a_step_whose_width_nobody_gave():
    """The start says where the step is; that it is 17 wide, and not 1, is found."""
    x = np.arange(10., 291., 17)
    y = 1 + 8e-4 / (1 + np.exp(.06 * (x - 104)))
    y = y + np.random.default_rng(1).normal(0, 1e-5, len(x))
    fit, = fits(results(x, np.array([[1e-10]]), r=y),
                [{"y": "r", "function": "a + b/(1 + exp(k*(T - T0)))", "start": {"T0": 120}}])
    got = dict(zip(fit.names, zip(fit.values, fit.esds)))
    for name, true in (("a", 1), ("b", 8e-4), ("k", .06), ("T0", 104)):
        assert abs(got[name][0] - true) < 4 * got[name][1]
    assert fit.converged and fit.chi2 < 3 * fit.free


def test_a_name_that_is_a_column_is_told():
    """b1 is a coefficient of the background: it is taken from the series, and said."""
    x = np.linspace(1, 10, 6)
    fit, = fits(results(x, np.eye(2) * 1e-6, r=3 * x + 2, b1=x),
                [{"y": "r", "function": "a + s*b1"}])
    assert np.allclose(sorted(fit.values), [2, 3]) and fit.columns == ["b1"]
    assert "  with the refined values of b1" in described(fit)


def test_values_from_a_table(tmp_path):
    for name in ("run_1.xy", "run_2.xy", "run_3.xy"):
        (tmp_path / name).write_text("")
    (tmp_path / "log.csv").write_text("file, load\nrun_1.xy, 40\nrun_2.xy, -3.5\nrun_3.xy, 7\n")
    want = [(-3.5, ["run_2.xy"]), (7, ["run_3.xy"]), (40, ["run_1.xy"])]
    table = {"file": "log.csv", "value": "load"}
    assert find("run_*.xy", tmp_path, table=table) == want
    assert find("run_*.xy", tmp_path, table={**table, "value": 2, "name": "file"}) == want
    (tmp_path / "log.txt").write_text("40 run_1.xy\n-3.5 run_2.xy\n")
    table = {"file": "log.txt", "value": 1, "name": 2}
    assert find("run_[12].xy", tmp_path, table=table) == [want[0], want[2]]
    for table, message in ((table, "run_3.xy is not in"), ({**table, "value": "T"}, "no column 'T'"),
                           ({"file": "log.txt"}, "needs 'file' and 'value'")):
        with pytest.raises(ValueError, match=message):
            find("run_*.xy", tmp_path, table=table)


def test_a_series_of_lines(tmp_path):
    """Patterns without a phase: the place of a line against the load."""
    x, rng = np.arange(20, 60, .05), np.random.default_rng(6)
    rows = []
    for k, load in enumerate((0, 50, 100), 1):
        y = 20 + sum(300 * np.exp(-.5 * ((x - at) / .1) ** 2) for at in (30 + .001 * load, 45))
        y = rng.poisson(100 * y) / 100
        np.savetxt(tmp_path / f"r{k}.xy", np.c_[x, y, np.sqrt(y) / 10])
        rows.append(f"r{k}.xy {load}")
    (tmp_path / "loads.txt").write_text("\n".join(rows))
    start = {"patterns": [{"name": "p", "file": "r1.xy", "format": "xy", "wavelength": 1.54,
                           "radiation": "neutron", "profile": {"W": .05}, "background": [20.],
                           "lines": [{"x": 30, "area": 80}, {"x": 45, "area": 80}],
                           "lines_free": ["b[0-9]*", "*.x", "*.area", "W"]}]}
    (tmp_path / "start.yaml").write_text(yaml.safe_dump(start))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(
        {"vary": "load", "files": "r*.xy", "table": {"file": "loads.txt", "value": 2},
         "starts": "start.yaml"}))
    assert main(["series", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out")]) == 0
    out = read_table(tmp_path / "out" / "series.csv")
    assert np.allclose(out["line1.x"], 30 + .001 * out["load"], atol=2e-3)
    assert np.allclose(out["line2.x"], 45, atol=1e-3)
