"""Atoms that come and go along x4: what the cell holds, how near they come, and whether their
occupancy goes in steps (a crenel) or as a wave."""
import numpy as np
import pytest

from aperiodic import handbook
from aperiodic.__main__ import main
from aperiodic.data import Reflections, generate
from aperiodic.export import contents
from aperiodic.project import Project, dump
from aperiodic.review import doubts_of, shortest

CELL = [7.0, 8.0, 9.0, 90, 90, 90]
DOC = {"cell": CELL, "q": [0, 0.31, 0], "symmetry": ["-x1,-x2,-x3,-x4"], "radiation": "xray",
       "wavelength": 0.71073,
       "atoms": [{"label": "Mn", "element": "Mn", "x": [0, 0, 0], "U": 0.01},
                 {"label": "O", "element": "O", "x": [0.21, 0.11, 0.17], "U": 0.015},
                 {"label": "Cs", "element": "Cs", "x": [0.55, 0.52, 0.53], "U": 0.02,
                  "crenel": [0.25, 0.5]}]}


def built(tmp_path, change=None, **more):
    doc = {**DOC, **more}
    doc["atoms"] = [*DOC["atoms"][:2], {**DOC["atoms"][2], **(change or {})}]
    dump(doc, tmp_path / "a.yaml")
    return tmp_path / "a.yaml"


def by_hand(st, a, b, reach=1):
    """The least distance of atom a from the images of b, each step of t by itself."""
    first, second = st.atoms[a], st.atoms[b]
    best, together = np.inf, np.inf
    for sign in (1, -1):
        for n in np.ndindex(*(2 * reach + 1,) * 3):
            y = sign * second.x + np.array(n) - reach
            d = np.linalg.norm((y - first.x) @ st.cell.direct)
            if d < 1e-6:
                continue
            best = min(best, d)
            for t in np.arange(200) / 200:
                here, there = st.q @ first.x + t, sign * (st.q @ y + t)
                there = there if sign == 1 else st.q @ second.x + (there - st.q @ second.x)
                if all(at.crenel is None or abs((x4 - at.crenel[0] + .5) % 1 - .5)
                       < at.crenel[1] / 2 for at, x4 in ((first, here), (second, there))):
                    together = min(together, d)
                    break
    return best, together


@pytest.mark.parametrize("centre", [0.0, 0.1, 0.25, 0.4])
def test_atoms_that_take_turns_are_not_near(tmp_path, centre):
    st = Project.load(built(tmp_path, {"crenel": [centre, 0.4]})).structure
    average, together = by_hand(st, 2, 2)
    assert average < 1.2
    found = {(a, b): d for d, _, a, b, _ in shortest(st)}
    assert found["Cs", "Cs"] == pytest.approx(together, abs=1e-6)
    assert bool(doubts_of(st)) == (together < 1.2)


def test_what_the_cell_holds(tmp_path):
    st = Project.load(built(tmp_path)).structure
    assert contents(st) == pytest.approx({"Cs": 1.0, "Mn": 1.0, "O": 2.0})
    # the structure factor at small angles counts the electrons
    F = st.structure_factors(np.array([[0, 0, 0, 0]]))[0]
    assert abs(F).max() == pytest.approx(55 + 25 + 2 * 8, rel=0.03)
    # two rows of strips, with two vectors, hold the product of their widths
    two = {**DOC, "q": [[0, 0.31, 0], [0.22, 0, 0]], "symmetry": ["-x1,-x2,-x3,-x4,-x5"]}
    two["atoms"] = [{**DOC["atoms"][2], "crenel": [[0.25, 0.5], [0.1, 0.4]]}]
    dump(two, tmp_path / "b.yaml")
    assert contents(Project.load(tmp_path / "b.yaml").structure)["Cs"] == pytest.approx(0.4)


def test_waves_or_steps(tmp_path, capsys):
    """Simulated crystals of both kinds: `--waves` prefers the kind that was simulated."""
    wave = {"occ": 0.5, "occ_mod": [{"sin": [0.3], "cos": [0.1]}]}
    for change, better in (({"crenel": [0.25, 0.4]}, "steps"), (wave, "waves")):
        path = built(tmp_path, change)
        if better == "waves":
            doc = Project.load(path).doc
            doc["atoms"][2] = {k: v for k, v in doc["atoms"][2].items() if k != "crenel"}
            dump(doc, path)
        st = Project.load(path).structure
        H = generate(st, 0.5, 2)
        I = st.intensity(H)[0]
        s = 0.03 * I + 0.02 * I.mean()
        I = I + s * np.random.default_rng(3).normal(size=len(I))
        np.savetxt(tmp_path / "a.hkl", np.c_[H, I, s], fmt="%5d%5d%5d%5d %14.4f %12.4f")
        path = built(tmp_path, {"crenel": [0.25, 0.4]}, data={"file": "a.hkl", "format": "hklm"},
                     refine={"scale": 1.0, "fix": ["Mn.occ", "O.occ"]})
        main(["fit-check", str(path), "--most", "0"])
        assert "Cs: there or not, in sharp steps" in capsys.readouterr().out
        main(["fit-check", str(path), "--most", "0", "--waves"])
        out = capsys.readouterr().out
        rows = {line.split()[0]: line.split() for line in out.splitlines()
                if line.split()[:1] in (["steps"], ["waves"])}
        other = "waves" if better == "steps" else "steps"
        assert float(rows[better][3]) + 10 < float(rows[other][3]), out
        kept = Project.load(tmp_path / "a_check_waves.yaml").structure.atoms[2]
        assert kept.crenel is None and len(kept.occ_mod) == 1
        if better == "waves":
            assert kept.occ == pytest.approx(0.5, abs=0.03)
            assert np.ravel(kept.occ_mod) == pytest.approx([0.3, 0.1], abs=0.04)


@pytest.mark.parametrize("order", [1, 2])
def test_low_satellites_cannot_tell(tmp_path, capsys, order):
    """Without displacements main reflections and first satellites are the same for a step and
    for its first harmonic, and a step half a period wide has no second one; the command says so."""
    st = Project.load(built(tmp_path)).structure
    H = generate(st, 0.4, order)
    I = st.intensity(H)[0]
    np.savetxt(tmp_path / "a.hkl", np.c_[H, I, .03 * I + 1], fmt="%5d%5d%5d%5d %14.4f %12.4f")
    path = built(tmp_path, data={"file": "a.hkl", "format": "hklm"},
                 refine={"scale": 1.0, "fix": ["Mn.occ", "O.occ"]})
    main(["fit-check", str(path), "--most", "0", "--waves"])
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if line.split()[:1] == ["waves"]]
    assert float(rows[0][-1]) < 1e-3 and "not whether it goes in steps" in out


def test_the_first_harmonic_of_a_step():
    """The wave that stands for a crenel, against a sum over its interval."""
    from aperiodic.diagnose import smoothed
    doc, done = smoothed(DOC)
    x = (np.arange(100000) + .5) / 100000
    there = abs((x - 0.25 + .5) % 1 - .5) < 0.25
    new = doc["atoms"][2]
    assert done == ["Cs"] and new["occ"] == pytest.approx(there.mean(), abs=1e-4)
    for name, f in (("sin", np.sin), ("cos", np.cos)):
        assert new["occ_mod"][0][name][0] == pytest.approx(
            2 * (there * f(2 * np.pi * x)).mean(), abs=1e-4)
    assert smoothed({**DOC, "refine": {"links": {"Mn.x": "Cs.delta"}}}) is None


def test_the_manual_on_a_command(capsys):
    """Its arguments, and the sections that tell how it is used."""
    main(["manual", "scale"])
    out = capsys.readouterr().out
    assert "--output" in out and "```" in out and "R_meas" in out
    assert handbook.look_up(["scale"])[0].title.lower() == "scale"
