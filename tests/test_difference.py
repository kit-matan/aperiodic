"""The magnetic part of a pattern, from a second one without order: drawn patterns whose moment,
change of the cell and errors are known, and measured ones."""
from pathlib import Path

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.difference import take_off
from aperiodic.project import Project, dump

PAPER = Path(__file__).parents[1] / "examples/papers/mn3irsi"
ROOM = np.random.default_rng(3)
PLACES, HEIGHTS = np.sort(ROOM.uniform(.15, .72, 45)), ROOM.exponential(4000, 45)
MOMENT, SCALE = 3.2, 1.0


def lines(x, strain, rng, error, extra=()):
    """45 lines on a background; none repeats to better than `error`."""
    y = 900 + 150 * np.sin(x / 40)
    for s, a in zip(PLACES, HEIGHTS):
        t = 2 * np.degrees(np.arcsin(s / (1 + strain)))
        y = y + a * (1 + error * rng.standard_normal()) * np.exp(-.5 * ((x - t) / .15)**2)
    for t, a in extra:
        y = y + a * np.exp(-.5 * ((x - t) / .15)**2)
    y = rng.poisson(y).astype(float)
    return x, y, np.sqrt(np.maximum(y, 1))


@pytest.mark.parametrize("strain,error", [(0, 0), (-.0012, 0), (-.0012, .03)])
def test_the_change_of_the_cell_and_the_errors_come_back(strain, error):
    x, found = np.arange(8, 150, .05), []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        cold = lines(x, strain, rng, 0, ((12.3, 600), (21.7, 900), (33.1, 400)))
        found.append(take_off(cold, lines(x, 0, rng, error))[3])
    moved = [f.strain for f in found]
    assert np.mean(moved) == pytest.approx(strain, abs=1e-5 + 4 * np.std(moved) / 10**.5)
    assert np.mean([f.error for f in found]) == pytest.approx(error, abs=.007)
    assert np.mean([f.after for f in found]) == pytest.approx(1, abs=.25)
    if error:
        assert np.mean([f.before for f in found]) > 1.5


def test_the_times_that_make_the_nuclear_lines_vanish():
    x, rng = np.arange(8, 150, .05), np.random.default_rng(1)
    a, b = lines(x, 0, rng, 0), lines(x[7:] + .013, 0, rng, 0)
    double = a[0], 2 * a[1], 2 * a[2]
    how = take_off(double, b, times="fit")[3]
    assert how.times == pytest.approx(2, abs=5 * how.asked_esd) and how.asked_esd < .005
    assert take_off(double, b, times=1.9)[3].asked == pytest.approx(how.times, abs=.01)


def test_nothing_is_made_up_where_the_second_pattern_has_a_gap():
    x, rng = np.arange(8, 150, .05), np.random.default_rng(1)
    a, b = lines(x, 0, rng, 0), lines(x, 0, rng, 0)
    hole = (b[0] < 60) | (b[0] > 65)
    out = take_off(a, [v[hole] for v in b], exclude=[(20, 21)], limits=(10, 140))[0]
    assert not ((out > 60.1) & (out < 64.9)).any() and not ((out > 20) & (out < 21)).any()
    assert out[0] >= 10 and out[-1] <= 140


# A magnet: nuclear and magnetic lines on one place or apart ------------------------------------
def magnet(folder, scale=None, moment=MOMENT, a=4.4, difference=None, free=(), offset=0.0):
    """Two spins up and down along z in a tetragonal cell whose c the order doubles."""
    pattern = {"name": "d", "file": "cold.xye", "radiation": "neutron", "wavelength": 2.4,
               "background": [900.0 + offset, 0.0] if difference is None else 2, "limits": [5, 110],
               "profile": {"U": .05, "V": -.05, "W": .1, "X": .02}}
    if scale:
        pattern["phases"] = {"M": {"scale": scale}}
    if difference is not None:
        pattern["difference"] = {"file": "warm.xye", **difference}
    doc = {"phases": [{"name": "M", "cell": [a, a, 9.7 * a / 4.4, 90, 90, 90], "symmetry": "P 1",
                       "atoms": [
                           {"label": "Mn1", "element": "Mn", "ion": "Mn2+", "x": [0, 0, 0],
                            "U": .005, "moment": [0, 0, moment]},
                           {"label": "Mn2", "element": "Mn", "ion": "Mn2+", "x": [0, 0, .5],
                            "U": .005, "moment": [0, 0, -moment]},
                           {"label": "O1", "element": "O", "x": [.5, .5, .25], "U": .008},
                           {"label": "O2", "element": "O", "x": [.5, .5, .75], "U": .008}]}],
           "patterns": [pattern], "refine": {"free": list(free) or ["b*"]}}
    path = folder / f"{'d' if difference is not None else 's'}.yaml"
    dump(doc, path)
    return path


def measure(folder, seed=0, error=.02, offset=0.0):
    """Both patterns, with the error of each nuclear line and counting statistics."""
    rng = np.random.default_rng(seed)
    x = np.arange(5, 110, .05)
    np.savetxt(folder / "cold.xye", np.column_stack([x, x * 0 + 1, x * 0 + 1]))
    curves = {}
    for name, moment, a in (("cold", MOMENT, 4.4), ("warm", 0, 4.405)):
        r = Project.load(magnet(folder, SCALE, moment, a)).refinement()
        yc, _ = r.calculate()[:2]
        if name == "warm":
            pat, ph = r.patterns[0], r.phases[0]
            A, I = r.parts[0, ph.name]
            nuclear = np.asarray(A @ (I * (1 + error * rng.standard_normal(len(I))))).ravel()
            yc = pat.background_curve() + nuclear
        else:
            yc = yc + offset
        y = rng.poisson(yc)
        np.savetxt(folder / f"{name}.xye", np.column_stack([x, y, np.sqrt(np.maximum(y, 1))]),
                   fmt="%.3f %d %.4f")
        curves[name] = yc
    return curves


def refined(path):
    r = Project.load(path).refinement()
    return r, r.refine()


TIED = [{"target": "M:Mn2.mz", "source": "M:Mn1.mz", "factor": -1}]


def with_tie(path):
    import yaml
    doc = yaml.safe_load(path.read_text())
    doc["refine"] = {"free": ["b*", "M:Mn1.mz"], "links": TIED}
    dump(doc, path)
    return path


def test_the_moment_comes_out_of_the_difference(tmp_path):
    pulls, figures = [], []
    for seed in range(6):
        measure(tmp_path, seed)
        r, res = refined(with_tie(magnet(tmp_path, SCALE, 2.0, difference={})))
        assert res.converged
        pulls.append((res.values["M:Mn1.mz"] - MOMENT) / res.esds["M:Mn1.mz"])
        figures.append(res.goof)
        assert r.patterns[0].difference.strain == pytest.approx(4.4 / 4.405 - 1, abs=2.5e-4)
    assert abs(np.mean(pulls)) < 2 and np.std(pulls) < 2.5
    assert np.mean(figures) == pytest.approx(1, abs=.15)


def test_an_offset_does_not_flatter_the_r_factors(tmp_path):
    seen = []
    for offset in 0, 5000:
        measure(tmp_path, 1, offset=offset)
        # the same errors for both, so that only the offset differs
        data = np.loadtxt(tmp_path / "cold.xye")
        data[:, 2] = 60
        np.savetxt(tmp_path / "cold.xye", data)
        seen.append(refined(with_tie(magnet(tmp_path, SCALE, 2.0, difference={})))[1])
    assert seen[1].Rexp == pytest.approx(seen[0].Rexp, rel=.05)
    found = seen[1].patterns["d"]
    assert found["Rwp"] == pytest.approx(seen[1].Rwp)
    assert found["difference"]["rms_without_moments"] > 1.5 * found["difference"]["rms_misfit"]


def test_the_model_is_that_of_the_moments_alone(tmp_path):
    measure(tmp_path)
    p = Project.load(magnet(tmp_path, SCALE, difference={}))
    r = p.refinement()
    st = r.phases[0].structure
    H = r.peaks[0, "M"].H
    FM = st.structure_factors(H)[1]
    value, grad = r._intensity(r.patterns[0], r.phases[0], H, True)
    assert value == pytest.approx((abs(FM)**2).sum(1), abs=1e-9 * value.max())
    k, before = st.names.index("Mn1.mz"), st.get()
    ahead, behind = before.copy(), before.copy()
    ahead[k] += 1e-4
    behind[k] -= 1e-4
    st.set(ahead)
    up = (abs(st.structure_factors(H)[1])**2).sum(1)
    st.set(behind)
    down = (abs(st.structure_factors(H)[1])**2).sum(1)
    st.set(before)
    assert grad[:, k] == pytest.approx((up - down) / 2e-4, abs=1e-5 * abs(grad[:, k]).max())
    shown = r.reflection_table(0, r.phases[0])["H"]
    assert len(shown) and (shown[:, 2] % 2 == 1).all()          # c is doubled by the moments


def test_a_search_for_the_moments_holds_the_scale(tmp_path):
    """Scale times moment squared is all that a difference knows."""
    from aperiodic.moments import of_powder
    measure(tmp_path)
    p = Project.load(with_tie(magnet(tmp_path, SCALE, 1.0, difference={})))
    search = of_powder(p, "M")
    assert "M:scale" in search.r.names and "M:scale" not in search.r.released
    whole = of_powder(Project.load(with_tie(magnet(tmp_path, SCALE, 1.0))), "M")
    assert "M:scale" in whole.r.released


def test_what_is_refused(tmp_path, capsys):
    measure(tmp_path)
    with pytest.raises(ValueError, match="give its scale"):
        Project.load(magnet(tmp_path, difference={})).refinement()
    with pytest.raises(ValueError, match="did you mean times"):
        Project.load(magnet(tmp_path, SCALE, difference={"time": 2})).refinement()
    with pytest.raises(ValueError, match="error is a fraction"):
        Project.load(magnet(tmp_path, SCALE, difference={"error": 2})).refinement()
    (tmp_path / "warm.xye").unlink()
    assert main(["check", str(magnet(tmp_path, SCALE, difference={}))]) == 2
    assert "difference/file" in capsys.readouterr().err


def test_measured_mn3irsi(tmp_path, capsys):
    """The paper has the moment 1.51(2), 1.8(3), -1.8(2), 2.92(1) in all, from the whole pattern."""
    assert main(["refine", str(PAPER / "difference_5K.yaml"), "-o", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "magnetic part alone" in out and "vanish best with" in out
    p = Project.load(tmp_path / "d.yaml")
    m = np.array(p.phases[0].structure.atoms[0].moment)
    assert np.linalg.norm(m) == pytest.approx(2.92, abs=.07)
    assert m == pytest.approx([1.51, 1.8, -1.8], abs=.25)
