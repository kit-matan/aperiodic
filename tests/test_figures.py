"""Drawings of a powder fit for publications and for other plotting programs."""
import csv
import re
import shutil
import subprocess

import numpy as np
import pytest
import yaml

from aperiodic import figures
from aperiodic.__main__ import main
from aperiodic.figure_commands import fitted
from aperiodic.project import Project
from salts import salts

pytest.importorskip("matplotlib")


def drawn(path, **style):
    r, yc = fitted(Project.load(path))
    return r, yc, figures.drawing(r, 0, yc, figures.style_of(style))


def test_what_is_seen(tmp_path):
    r, yc, d = drawn(salts(tmp_path))
    pat = r.patterns[0]
    np.testing.assert_array_equal(d["observed"].y, pat.y)
    np.testing.assert_array_equal(d["calculated"].y, yc)
    shift = np.unique(np.round(d["difference"].y - (pat.y - yc), 6))
    assert len(shift) == 1
    # from above: pattern, a row for each phase, difference
    rows = [t.y[0] for t in d.ticks]
    assert [t.name for t in d.ticks] == ["NaCl", "CsCl"]
    assert pat.y.min() > rows[0] > rows[1] > d["difference"].y.max()
    assert d.heights[0] < d["difference"].y.min() and d.heights[1] > pat.y.max()
    a = 5.6402                                   # 111, 200, 220 of rock salt come first
    want = 2 * np.degrees(np.arcsin(1.5406 / 2 / a * np.sqrt([3, 4, 8])))
    np.testing.assert_allclose(d.ticks[0].x[:3], want, atol=1e-6)


def test_magnified_regions_and_scales(tmp_path):
    path = salts(tmp_path)
    r, yc, d = drawn(path, magnify=[[60, 1], [40, 3]], limits=[25, 65])
    x = d["observed"].x
    times = np.where((x >= 40) & (x < 60), 3, 1)
    inside = (r.patterns[0].x >= 25) & (r.patterns[0].x <= 65)
    np.testing.assert_allclose(d["observed"].y, r.patterns[0].y[inside] * times)
    assert d.regions == [(40, 60, 3), (60, 65, 1)] and d.limits == (25, 65)
    c = d["calculated"]
    gaps = np.flatnonzero(np.isnan(c.x))
    assert len(gaps) == 2 and abs(c.x[gaps[0] + 1] - 40) < .05
    _, _, d = drawn(path, intensity="sqrt", axis="Q", difference="weighted")
    q = 4 * np.pi / 1.5406 * np.sin(np.radians(r.patterns[0].x / 2))
    np.testing.assert_allclose(d["observed"].x, q, atol=1e-5)
    np.testing.assert_allclose(d["observed"].y, np.sqrt(r.patterns[0].y))
    np.testing.assert_allclose(d.weighted.y, (r.patterns[0].y - yc) / r.patterns[0].sigma)
    assert not any(k.name == "difference" for k in d.curves)
    _, _, d = drawn(path, axis="d")
    assert (np.diff(d["observed"].x) > 0).all() and abs(d.ticks[0].x.max() - 5.6402 / 3**.5) < 1e-4


def test_a_gap_where_points_were_left_out(tmp_path):
    path = salts(tmp_path)
    doc = yaml.safe_load(path.read_text())
    doc["patterns"][0]["exclude"] = [[30, 32]]
    path.write_text(yaml.safe_dump(doc))
    _, _, d = drawn(path)
    k = np.flatnonzero(np.isnan(d["calculated"].x))
    assert len(k) == 1 and d["calculated"].x[k[0] - 1] <= 30 and d["calculated"].x[k[0] + 1] >= 32


def test_wrong_styles(tmp_path):
    with pytest.raises(ValueError, match="unknown key 'colour'"):
        figures.style_of({"colour": 1})
    with pytest.raises(ValueError, match="'axis' is one of own d Q"):
        figures.style_of({"axis": "q"})
    with pytest.raises(ValueError, match="'text' must be positive"):
        figures.style_of({"text": 0})
    path = salts(tmp_path)
    with pytest.raises(ValueError, match="'labels' names KCl"):
        drawn(path, labels={"KCl": "x"})
    with pytest.raises(ValueError, match="not magnified"):
        drawn(path, intensity="log", magnify=[[40, 2]])
    with pytest.raises(ValueError, match="no points between"):
        drawn(path, limits=[80, 90])


def test_the_intensities_of_a_phase_without_atoms_are_found_again(tmp_path):
    path = salts(tmp_path, lebail=True)
    main(["refine", str(path), "-o", str(tmp_path / "r")])
    seen = np.loadtxt(tmp_path / "r.profile.txt")
    _, yc = fitted(Project.load(tmp_path / "r.yaml"))
    np.testing.assert_allclose(yc, seen[:, 2], rtol=2e-3)


def test_the_command_and_every_format(tmp_path, capsys):
    path = salts(tmp_path)
    given = tmp_path / "given.yaml"
    given.write_text("labels: {NaCl: $\\alpha$-NaCl}\ncolors: {difference: brown}\nsymbol: x\n"
                     "dpi: 80\ntitle: '\"Salts\"'\n")
    names = [str(tmp_path / f"f{e}") for e in (".png", ".pdf", ".svg", ".tif", ".csv", ".agr",
                                               ".itx")]
    assert main(["plot", str(path), "--style", str(given), "--difference", "both", "--magnify",
                 "45", "2", "--write-style", str(tmp_path / "all.yaml"), "-o", *names]) == 0
    whole = yaml.safe_load((tmp_path / "all.yaml").read_text())
    assert set(whole) == set(figures.STYLE) and whole["labels"]["CsCl"] == "CsCl"
    assert whole["magnify"] == [[45, 2]] and whole["colors"]["difference"] == "brown"
    figures.style_of(whole)
    for name, start in zip(names, (b"\x89PNG", b"%PDF", b"<?xml", b"II*\x00")):
        with open(name, "rb") as f:
            assert f.read(5).startswith(start), name
    r, yc, d = drawn(path, difference="both", magnify=[[45, 2]])

    with open(names[4], encoding="utf-8") as f:
        head, *rows = csv.reader(f)
    assert head[1:] == ["observed", "calculated", "background", "difference", "sigma", "weighted",
                        "NaCl reflections", "CsCl reflections"]
    np.testing.assert_allclose([float(row[2]) for row in rows], yc, rtol=1e-6)
    np.testing.assert_allclose([float(row[7]) for row in rows if row[7]], d.ticks[0].x, rtol=1e-6)

    text = (tmp_path / "f.agr").read_text(encoding="latin-1")
    sets = {k: np.array([row.split() for row in body.strip().splitlines()], float)
            for k, body in re.findall(r"@target G(\d\.S\d+)\n@type xy\n(.*?)\n&", text, re.S)}
    assert sorted(sets) == ["0.S0", "0.S1", "0.S2", "0.S3", "0.S4", "0.S5", "1.S0"]
    np.testing.assert_allclose(sets["0.S0"], np.c_[d["observed"].x, d["observed"].y], rtol=1e-6)
    assert "\\xa\\f{}-NaCl" in text and "title \"'Salts'\"" in text

    text = (tmp_path / "f.itx").read_text(encoding="utf-8").splitlines()
    assert text[0] == "IGOR" and text.count("BEGIN") == text.count("END") == 7
    k = text.index("WAVES/D/O\tcalculated_x, calculated_y")
    seen = np.array([row.split() for row in text[k + 2:text.index("END", k)]], float)
    np.testing.assert_allclose(seen, np.c_[d["calculated"].x, d["calculated"].y], rtol=1e-6)
    assert "X Display observed_y vs observed_x" in text


def test_several_patterns_and_wrong_names(tmp_path, capsys):
    path = salts(tmp_path, neutron=True)
    assert main(["plot", str(path), "-o", str(tmp_path / "a.csv")]) == 0
    assert (tmp_path / "a_xray.csv").exists() and (tmp_path / "a_neutron.csv").exists()
    assert main(["plot", str(path), "--pattern", "neutron", "-o", str(tmp_path / "b.csv")]) == 0
    assert (tmp_path / "b.csv").read_text() == (tmp_path / "a_neutron.csv").read_text()
    assert main(["plot", str(path), "--pattern", "third", "-o", str(tmp_path / "b.csv")]) == 2
    assert "there are xray, neutron" in capsys.readouterr().err
    assert main(["plot", str(path), "-o", str(tmp_path / "b.jpeg")]) == 2


@pytest.mark.skipif(not shutil.which("gracebat"), reason="Grace is not installed")
def test_grace_reads_its_file(tmp_path):
    path = salts(tmp_path)
    assert main(["plot", str(path), "--difference", "both", "-o", str(tmp_path / "f.agr")]) == 0
    done = subprocess.run(["gracebat", "-hdevice", "PostScript", "-printfile", "out.ps", "f.agr"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert "error" not in (done.stdout + done.stderr).lower()
    assert (tmp_path / "out.ps").stat().st_size > 20000
