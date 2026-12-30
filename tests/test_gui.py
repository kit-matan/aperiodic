"""The graphical interface: what the page is given, what it may change, and who may ask."""
import base64
import json
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request
import threading

import numpy as np
import pytest

from aperiodic import area, cake, detectorview, gui, views
from aperiodic.__main__ import main, parser
from aperiodic.geometry import Geometry
from aperiodic.project import Project

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture
def folder(tmp_path):
    for name in ("modulated_magnet", "pbso4"):
        shutil.copytree(EXAMPLES / name, tmp_path / name)
    return tmp_path


@pytest.fixture
def desk(folder):
    d = gui.Desk(folder, parser=parser())
    yield d
    d.close()


MAGNET, POWDER = "modulated_magnet/job.yaml", "pbso4/joint.yaml"


def states(opened):
    return {p["name"]: p["state"] for p in opened["parameters"]}


def values(opened):
    return {p["name"]: p["value"] for p in opened["parameters"]}


def test_a_folder_lists_its_projects_and_nothing_else(desk, folder):
    (folder / "notes.yaml").write_text("something: else\n")
    begun = desk.begin()
    assert MAGNET in begun["projects"] and POWDER in begun["projects"]
    assert "notes.yaml" not in begun["projects"]
    assert {"refine", "check", "fourier", "solve", "import-jana"} <= set(begun["commands"])
    assert "gui" not in begun["commands"]


def test_the_drawings_of_a_period(desk):
    seen = desk.frames(MAGNET, number=5)
    assert [s["t"] for s in seen] == [pytest.approx([k / 5]) for k in range(5)]
    assert seen[2] == desk.scene(MAGNET, t=0.4)


# The drawing ---------------------------------------------------------------------------------
def test_the_atoms_drawn_have_the_distances_that_are_listed():
    st = Project.load(EXAMPLES / POWDER).phases[0].structure
    drawn = views.Scene(st).drawing()
    P, g = np.array(drawn["places"]), Geometry(st)
    # orthorhombic, four formula units: every sulphur in the box has its four oxygens
    assert [drawn["atoms"].count(k) for k in range(2)] == [4, 6]        # Pb, S: two across a face
    for i, j in drawn["bonds"]:
        assert "S" in (drawn["sites"][drawn["atoms"][k]]["label"] for k in (i, j))
    for k, atom in enumerate(drawn["atoms"]):
        if atom != 1:
            continue
        found = sorted(np.linalg.norm(P[i] - P[j]) for i, j in drawn["bonds"] if k in (i, j))
        listed = [b.distance[1][0] for b in g.neighbours(1)]
        assert found == pytest.approx(listed, abs=2e-4)


@pytest.mark.parametrize("t", [0.0, 0.37])
def test_a_modulated_structure_is_drawn_at_its_phase(t):
    st = Project.load(EXAMPLES / MAGNET).structure
    drawn = views.Scene(st, t, (2, 3, 1)).drawing()
    home = {tuple(np.round(a.x, 6)) for a in st.atoms}
    D, seen = st.cell.direct, 0
    for n in range(3):
        for k, a in enumerate(st.atoms):         # the atom as given, n cells along b
            x4 = float(st.q @ (np.array(a.x) + [0, n, 0])) + t if st.q.ndim == 1 \
                else float((st.q @ (np.array(a.x) + [0, n, 0])).item()) + t
            s, c = np.array(a.disp[0])
            at = (np.array(a.x) + [0, n, 0] + s * np.sin(2 * np.pi * x4)
                  + c * np.cos(2 * np.pi * x4)) @ D
            near = np.linalg.norm(np.array(drawn["places"]) - at, axis=1)
            assert near.min() < 1e-4 and drawn["atoms"][near.argmin()] == k
            seen += 1
            if a.magnetic:
                s, c = np.array(a.moment_mod[0])
                m = np.array(a.moment) + s * np.sin(2 * np.pi * x4) + c * np.cos(2 * np.pi * x4)
                m = m @ (D / np.linalg.norm(D, axis=1)[:, None])
                assert drawn["moments"][near.argmin()] == pytest.approx(list(m), abs=1e-3)
    assert seen == 3 * len(home) and drawn["modulated"]


@pytest.mark.parametrize("t", [0.0, 0.37])
def test_the_axes_of_the_ellipsoids(t):
    """Their squares add up to U in Cartesian axes, moved by the symmetry; with a wave in U, to that
    of the place along x4."""
    from aperiodic.supergroups import cartesian_u, u_matrix
    p = Project.load(EXAMPLES / MAGNET)
    doc = {**p.doc, "cell": [7.1, 9.3, 5.2, 90, 103, 90]}
    st = Project(doc, p.folder).structure
    k = next(k for k, a in enumerate(st.atoms) if not a.isotropic)
    atom, wave = st.atoms[k], np.array([[[3, -2, 1, 1, 2, -1.0], [-1, 2, 2, 0, 1, 1.0]]]) * 1e-3
    for mod in (atom.U_mod, wave):
        atom.U_mod = mod
        scene = views.Scene(st, t)
        A = scene.axes[scene.atoms == k]
        found = np.einsum("nki,nkj->nij", A, A)
        own = [cartesian_u(st, atom, op) for op in st.group.operations]
        if len(mod):                                 # the atom as it is given is one of those drawn
            x4 = 2 * np.pi * (float(np.ravel(st.q @ np.array(atom.x))[0]) + t)
            here = u_matrix(atom.U + np.sin(x4) * wave[0, 0] + np.cos(x4) * wave[0, 1])
            M = st.cell.direct.T @ np.diag(st.cell.reciprocal_lengths)
            assert min(abs(f - M @ here @ M.T).max() for f in found) < 1e-9
        else:
            for f in found:
                assert min(abs(f - u).max() for u in own) < 1e-9
    atom.U_mod = atom.U_mod * 0
    atom.U = np.array([0.01, -0.002, 0.01, 0, 0, 0])
    drawn = views.Scene(st, t).drawing()
    assert None in drawn["axes"][drawn["atoms"].index(k)]


def test_polyhedra():
    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = views._faces(cube)
    assert len(faces) == 6 and all(len(f) == 4 for f in faces)
    for f in faces:                                  # in order round the face: sides, not diagonals
        P = cube[f]
        assert np.allclose(np.linalg.norm(P - np.roll(P, 1, axis=0), axis=1), 1)
    assert sorted(map(sorted, views._faces(cube[:4]))) == [[0, 1, 2, 3]]
    octahedron = np.vstack([np.eye(3), -np.eye(3)])
    assert len(views._faces(octahedron)) == 8
    drawn = views.Scene(Project.load(EXAMPLES / POWDER).phases[0].structure).drawing()
    name = [drawn["sites"][k]["element"] for k in drawn["atoms"]]
    assert len(drawn["polyhedra"]) == 6              # every sulphate, and nothing about lead
    for p in drawn["polyhedra"]:
        assert name[p["centre"]] == "S" and len(p["faces"]) == 4
        assert {name[k] for f in p["faces"] for k in f} == {"O"}


def test_what_the_mouse_sets_in_a_pattern(desk, folder):
    name = "pbso4/xray.yaml"
    opened = desk.open(name)
    whole = opened["fit"]["patterns"][0]
    x = np.array(whole["x"] + whole["unused"]["x"])
    used = desk.mark(name, 0, opened["text"], limits=[90, 25])["fit"]["patterns"][0]
    assert used["limits"] == [25, 90] and len(used["x"]) == ((x >= 25) & (x <= 90)).sum()
    assert len(used["x"]) + len(used["unused"]["x"]) == len(x)
    out = desk.mark(name, 0, exclude=[[40, 45], [44, 47], [60, 61]])["fit"]["patterns"][0]
    assert out["exclude"] == [[40, 47], [60, 61]]
    gone = np.array(out["unused"]["x"])
    assert ((gone > 40) & (gone < 47)).any() and not any(40 < v < 47 for v in out["x"])
    assert "exclude" not in desk.mark(name, 0, exclude=[])["text"]
    assert desk.mark(name, 0, limits=[])["fit"]["patterns"][0]["unused"]["x"] == []

    out = desk.mark(name, 0, points=[[90, 200], [30, 100]])
    p = out["fit"]["patterns"][0]
    assert p["points"] == [[30, 100], [90, 200]]
    at = np.array(p["x"])
    assert np.allclose(p["background"], np.interp(at, [30, 90], [100, 200]), rtol=1e-5)
    p = desk.mark(name, 0, points=[])["fit"]["patterns"][0]
    assert p["points"] == [] and np.ptp(p["background"]) > 0
    with pytest.raises(ValueError, match="no such pattern"):
        desk.mark(name, 3, limits=[])
    with pytest.raises(ValueError, match="no data points"):
        desk.mark(name, 0, limits=[1, 2])
    with pytest.raises(ValueError, match="changed by something else"):
        desk.mark(name, 0, opened["text"], limits=[20, 30])


def test_lines_marked_by_the_mouse_can_be_fitted(desk, folder):
    """In a project without a phase; the command `lines` starts from the marks."""
    import yaml
    doc = yaml.safe_load((folder / "pbso4/xray.yaml").read_text())
    pattern = {k: v for k, v in doc["patterns"][0].items() if k != "phases"}
    pattern["limits"] = [28, 31]
    (folder / "pbso4/alone.yaml").write_text(yaml.safe_dump({"patterns": [pattern]}))
    name = "pbso4/alone.yaml"
    assert name in desk.list()["projects"]
    opened = desk.open(name)
    assert opened["problem"] is None and opened["structures"] == []
    top = opened["fit"]["patterns"][0]
    peak = top["x"][int(np.argmax(top["observed"]))]
    desk.mark(name, 0, add=peak + 0.02)
    marked = desk.mark(name, 0, add=28.5)["fit"]["patterns"][0]
    assert marked["lines"] == [28.5, pytest.approx(peak + 0.02)]
    assert max(marked["calculated"]) > 0.3 * max(marked["observed"])
    assert len(desk.mark(name, 0, drop=28.6)["fit"]["patterns"][0]["lines"]) == 1
    desk.run("lines", {"project": name})
    assert finish(desk)["code"] == 0
    fitted = desk.open("pbso4/alone_lines.yaml")["fit"]["patterns"][0]
    assert abs(fitted["lines"][0] - peak) < 0.02


def test_many_patterns_beside_each_other(desk, folder):
    x = np.arange(20, 60, 0.01)
    for t in (100, 20, 3):
        y = 5 + 1000 * np.exp(-((x - 30 - t / 100) / 0.004)**2)     # narrower than a step
        np.savetxt(folder / f"pbso4/run_{t}K.xy", np.c_[x, y])
    found = desk.measured()
    assert "pbso4/xray.yaml" in found["projects"] and MAGNET not in found["projects"]
    names = [n for n in found["files"] if n.endswith("K.xy")]
    assert names == [f"pbso4/run_{t}K.xy" for t in (3, 20, 100)]     # as numbers
    assert "pbso4/xray.gsa" in found["files"] and "pbso4/xray.yaml" not in found["files"]

    seen = desk.together(names)
    grid, rows = np.array(seen["x"]), np.array(seen["rows"])
    assert rows.shape == (3, len(grid)) and len(grid) < len(x) / 2
    assert seen["names"] == ["run_3K.xy", "run_20K.xy", "run_100K.xy"]
    for t, row in zip((3, 20, 100), rows):
        assert row.max() == pytest.approx(1005, rel=1e-4)            # no peak is lost
        assert grid[row.argmax()] == pytest.approx(30 + t / 100, abs=0.02)
    closer = desk.together(names, limits=[31.5, 30.5])
    assert closer["x"][0] == 30.5 and closer["x"][-1] == 31.5 and len(closer["x"]) >= 100
    over = desk.together(names[:1], axis="d", wavelength=1.5406)
    assert over["across"] == "d (Å)"
    assert over["x"][int(np.argmax(over["rows"][0]))] == pytest.approx(
        1.5406 / 2 / np.sin(np.radians(30.03 / 2)), rel=1e-3)

    both = ["pbso4/xray.yaml", "pbso4/neutron.yaml"]
    q = desk.together(both, axis="Q")
    assert q["across"] == "Q (1/Å)" and None in q["rows"][0] + q["rows"][1]     # not covered
    parts = [np.array(desk.together(both[:1], what)["rows"][0], float)
             for what in ("observed", "calculated", "difference")]
    fit = desk.fit(both[0])["patterns"][0]
    assert np.nanmax(parts[0]) == max(fit["observed"])
    assert np.nanmax(parts[1]) == pytest.approx(max(fit["calculated"]), rel=1e-4)
    for given, message in (((names, "calculated"), "holds no fit"), (([],), "choose"),
                           ((names, "observed", "Q"), "wavelength"),
                           ((["../x.xy"],), "outside"), (([MAGNET],), "not a powder")):
        with pytest.raises(ValueError, match=message):
            desk.together(*given)
    with pytest.raises(ValueError, match="no points between"):
        desk.together(names, limits=[70, 80])


def test_correlations_of_what_is_refined(desk):
    out = desk.correlations("pbso4/xray.yaml")
    m = np.array(out["matrix"])
    assert np.allclose(m, m.T) and np.allclose(np.diag(m), 1) and out["undetermined"] == []
    free = [p["name"] for p in desk.open("pbso4/xray.yaml")["parameters"] if p["state"] == "free"]
    assert out["names"] == free
    a, b, v = out["strongest"][0]
    assert m[free.index(a), free.index(b)] == pytest.approx(v, abs=1e-3)
    assert abs(v) == pytest.approx(abs(m - np.eye(len(m))).max(), abs=1e-3)
    # the size and the strain broaden the same peaks, one more at low angles and one at high
    assert m[free.index("X"), free.index("Y")] < -0.5
    crystal = desk.correlations(MAGNET)
    assert len(crystal["names"]) == len(crystal["matrix"])


def test_a_row_of_a_drawing_has_gaps_where_nothing_was_measured():
    from aperiodic.compare import beside, natural
    x = np.r_[np.arange(0, 10, 0.1), np.arange(20, 30, 0.1)]
    grid, (row, other) = beside([(x, x), (np.arange(5, 40, 0.1), np.ones(350))])
    assert np.isnan(row[(grid > 10.2) & (grid < 19.8)]).all()
    here = (grid < 9.8) | (grid > 20.1) & (grid < 29.8)
    assert np.allclose(row[here], grid[here], atol=grid[1] - grid[0])
    assert np.isnan(other[grid < 4.8]).all() and (other[grid > 5] == 1).all()
    assert sorted(["b10", "b9", "a2"], key=natural) == ["a2", "b9", "b10"]


def test_too_many_atoms_are_refused():
    st = Project.load(EXAMPLES / MAGNET).structure
    with pytest.raises(ValueError, match="fewer cells"):
        views.Scene(st, 0, (20, 20, 20)).drawing()


# The fit -------------------------------------------------------------------------------------
def test_the_fit_is_that_of_the_refinement(desk):
    f = desk.fit(MAGNET)
    p = Project.load(EXAMPLES / MAGNET)
    r = p.refinement(p.reflections()[0])
    s = r.statistics(r.calculate()[0], len(r.constraints()[1]))
    assert (f["R1"], f["wR2"]) == pytest.approx((s["R1"], s["wR2"]))
    worst = abs(np.array(f["observed"]) - f["calculated"]) / f["sigma"]
    assert (np.diff(worst) < 1e-2 * worst[0]).all() and f["reflections"] == len(worst)
    f = desk.fit(POWDER)
    assert [q["name"] for q in f["patterns"]] == ["d1a", "cu"]
    q = f["patterns"][0]
    assert len(q["x"]) == len(q["observed"]) == len(q["calculated"]) == len(q["background"])
    lam, d = 1.909, 8.48 * 5.398 / np.hypot(8.48, 5.398)                # 1 1 0 is absent, 1 0 1 is not
    d = 1 / np.hypot(1 / 8.48, 1 / 6.958)
    assert min(abs(np.array(q["phases"][0]["position"])
                   - np.degrees(2 * np.arcsin(lam / 2 / d)))) < 1e-3


# Changes -------------------------------------------------------------------------------------
def test_a_value_is_changed_and_undone(desk, folder):
    before = (folder / MAGNET).read_text()
    out = desk.edit(MAGNET, {"Fe1.x": 0.2, "scale": 0.7}, before=before)
    assert values(out)["Fe1.x"] == 0.2 and values(out)["scale"] == 0.7 and out["undo"] == 1
    assert values(out)["Fe1.y"] == 0.227
    out = desk.undo(MAGNET)
    assert out["text"] == before == (folder / MAGNET).read_text()
    with pytest.raises(ValueError, match="nothing to undo"):
        desk.undo(MAGNET)


def test_parameters_are_held_and_released_without_touching_the_others(desk):
    first = states(desk.open(MAGNET))
    assert first["Fe1.occ"] == "held" and first["Fe1.x"] == "free"
    out = states(desk.edit(MAGNET, hold=["Fe1.x", "O1.Uiso"], release=["Fe1.occ"]))
    assert {n for n in out if out[n] != first[n]} == {"Fe1.x", "O1.Uiso", "Fe1.occ"}
    assert out["O1.occ"] == "held"               # the same pattern had covered both
    back = desk.edit(MAGNET, release=["Fe1.x", "O1.Uiso"], hold=["Fe1.occ"])
    assert states(back) == first


def test_the_strategy_of_a_powder_refinement_is_kept(desk):
    first = states(desk.open(POWDER))
    stages = Project.load(desk.path(POWDER)).doc["refine"]["free"]
    out = desk.edit(POWDER, hold=["PbSO4:S.x"], release=["d1a/SHL"])
    now = states(out)
    assert {n for n in now if now[n] != first[n]} == {"PbSO4:S.x", "d1a/SHL"}
    new = Project.load(desk.path(POWDER)).doc["refine"]["free"]
    assert new[:4] == stages[:4] and new[4][-1] == "d1a/SHL" and "PbSO4:Pb.x" in new[4]
    assert states(desk.edit(POWDER, release=["PbSO4:S.x"], hold=["d1a/SHL"])) == first
    with pytest.raises(ValueError, match="at least one"):
        desk.edit(POWDER, hold=[n for n in first if first[n] == "free"])


def test_what_symmetry_fixes_cannot_be_changed(desk):
    assert states(desk.open(POWDER))["PbSO4:Pb.y"] == "symmetry"
    before = desk.open(POWDER)["text"]
    with pytest.raises(ValueError, match="not independent"):
        desk.edit(POWDER, {"PbSO4:Pb.y": 0.3})
    with pytest.raises(ValueError, match="no parameter"):
        desk.edit(POWDER, hold=["Zz.x"])
    assert desk.open(POWDER)["text"] == before


def test_a_file_changed_elsewhere_is_not_overwritten(desk, folder):
    old = desk.open(MAGNET)["text"]
    (folder / MAGNET).write_text(old + "\n")
    for change in (lambda: desk.save(MAGNET, "cell: 1\n", old),
                   lambda: desk.edit(MAGNET, {"scale": 2}, before=old),
                   lambda: desk.save(MAGNET, "cell: 1\n")):
        with pytest.raises(ValueError, match="changed by something else|exists already"):
            change()
    assert (folder / MAGNET).read_text() == old + "\n"


def test_text_is_saved_even_when_it_cannot_be_calculated(desk, folder):
    text = desk.open(MAGNET)["text"]
    out = desk.save(MAGNET, text.replace("data.hkl", "none.hkl"), text)
    assert "none.hkl" in out["problem"] and out["undo"] == 1
    with pytest.raises(ValueError, match="not a project"):
        desk.save("new.yaml", "- a list\n")
    assert not (folder / "new.yaml").exists()


def test_nothing_outside_the_folder_is_reached(desk, folder, tmp_path_factory):
    away = tmp_path_factory.mktemp("away") / "secret.yaml"
    away.write_text("cell: 1\n")
    (folder / "link.yaml").symlink_to(away)
    for name in (str(away), f"../{away.parent.name}/secret.yaml", "link.yaml"):
        with pytest.raises(ValueError, match="outside"):
            desk.open(name)
        with pytest.raises(ValueError, match="outside"):
            desk.save(name, "cell: 2\n", "cell: 1\n")
    with pytest.raises(ValueError, match="kind"):
        desk.save("x.py", "a: 1\n")
    assert away.read_text() == "cell: 1\n"


# Commands ------------------------------------------------------------------------------------
def test_a_form_becomes_a_command_line_that_is_read_back(desk):
    line = gui.arguments(desk.commands, "magnetic", {
        "project": "a b.yaml", "k": "0 1/2 0\n1/2 0 0", "atoms": "Fe1=Fe3+ Cu1", "basis": True,
        "all": False, "moment": "2"})
    args = parser().parse_args(line)
    assert args.project == "a b.yaml" and args.k == [["0", "1/2", "0"], ["1/2", "0", "0"]]
    assert args.atoms == ["Fe1=Fe3+", "Cu1"] and args.basis and not args.all and args.moment == 2
    args = parser().parse_args(gui.arguments(desk.commands, "refine",
                                             {"project": "a", "output": "-x"}))
    assert args.output == "-x" and args.cycles is None
    for given, message in (({}, "needed"), ({"project": "--plot"}, "cannot start"),
                           ({"project": "a", "bad": 1}, "no field")):
        with pytest.raises(ValueError, match=message):
            gui.arguments(desk.commands, "refine", given)
    with pytest.raises(ValueError, match="no command"):
        gui.arguments(desk.commands, "gui", {})


def finish(desk):
    for _ in range(600):
        state = desk.follow()
        if not state["running"]:
            return state
        time.sleep(.1)
    raise AssertionError("still running")


def test_a_refinement_runs_and_its_result_opens(desk):
    assert desk.run("refine", {"project": MAGNET})["running"]
    with pytest.raises(ValueError, match="still running"):
        desk.run("check", {"project": MAGNET})
    done = finish(desk)
    assert done["code"] == 0 and "cycle   1" in done["text"]
    assert "modulated_magnet/job_refined.yaml" in done["files"]
    assert desk.follow(done["end"])["text"] == ""
    assert desk.open("modulated_magnet/job_refined.yaml")["fit"]["R1"] < desk.open(MAGNET)["fit"]["R1"] / 3


def test_a_command_is_stopped(desk):
    desk.run("refine", {"project": POWDER})
    desk.stop()
    done = finish(desk)
    assert done["stopped"] and done["code"] != 0


# The server ----------------------------------------------------------------------------------
@pytest.fixture
def served(desk):
    s = gui.server(desk, key="right")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()
    s.server_close()


def request(url, body=None, **headers):
    headers = {k.replace("_", "-"): v for k, v in headers.items()}
    data = None if body is None else json.dumps(body).encode()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(urllib.request.Request(url, data, headers), timeout=20) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_only_the_holder_of_the_key_is_answered(served):
    code, page = request(served + "/?key=right")
    assert code == 200 and "<title>Aperiodic</title>" in page
    page = page.replace('href: "https://checkcif.iucr.org"', "")      # a link, for the user to follow
    assert "http://" not in page and "https://" not in page          # it loads nothing from elsewhere
    code, out = request(served + "/api/list", {}, X_Key="right")
    assert code == 200 and MAGNET in json.loads(out)["projects"]
    for url, body, headers in (("/", None, {}), ("/?key=wrong", None, {}),
                               ("/api/list", {}, {}), ("/api/list", {}, {"X_Key": "wrong"}),
                               ("/api/list", {}, {"X_Key": "right", "Host": "elsewhere.org"})):
        assert request(served + url, body, **headers)[0] == 403


def test_the_server_names_what_is_wrong_and_goes_on(served):
    code, out = request(served + "/api/open", {"project": "none.yaml"}, X_Key="right")
    assert code == 400 and "none.yaml" in out
    assert request(served + "/api/close", {}, X_Key="right")[0] == 404
    assert request(served + "/api/_replace", {}, X_Key="right")[0] == 404
    assert request(served + "/file?key=right&name=../x.cif")[0] == 404
    assert request(served + "/file?key=right&name=pbso4/README.md")[0] == 404
    code, text = request(served + f"/file?key=right&name={MAGNET}")
    assert code == 200 and text.startswith("title: simulated")


def test_a_missing_folder_is_refused(capsys):
    assert main(["gui", "/nowhere/at/all", "--no-browser"]) != 0
    assert "does not exist" in capsys.readouterr().err


@pytest.fixture
def plates(tmp_path):
    """A folder with an image of LaB6 rings, and a file of the detector that saw them."""
    from test_area import PIXEL, SHAPE, TILTED, draw, lines, tiff
    counts = draw(TILTED, lines())
    counts[30:34, 40:44] = 65000                     # a hot spot
    (tmp_path / "in").mkdir()
    tiff(tmp_path / "in/cal 1.tif", counts)
    d = area.Detector(**TILTED, pixel=(PIXEL, PIXEL), size=SHAPE[::-1])
    cake.write_detector(tmp_path / "in/det.yaml", d, note="made for a test")
    desk = gui.Desk(tmp_path, parser=parser())
    yield desk, counts, d
    desk.close()


def decoded(picture):
    codes = np.frombuffer(base64.b64decode(picture["codes"]), "<u2")
    codes = codes.reshape(picture["size"][::-1])
    return picture["least"] + picture["step"] * (codes & 32767).astype(float)**2, codes > 32767


def test_an_image_on_the_page(plates):
    desk, counts, d = plates
    found = desk.images()
    assert found["images"] == ["in/cal 1.tif"] and found["detectors"] == ["in/det.yaml"]
    with pytest.raises(ValueError, match="beside 'pixel'"):
        desk.image("in/cal 1.tif")
    p = d.pixel[0]
    # a part, pixel by pixel
    seen = desk.image("in/cal 1.tif", box=[38 * p, 28 * p, 60 * p, 50 * p], pixel=[p])
    value, out = decoded(seen["picture"])
    assert np.allclose(seen["picture"]["box"], [38 * p, 28 * p, 60 * p, 50 * p])
    part = counts[28:50, 38:60].astype(float)
    assert np.all(abs(value - part) <= 1 + 1e-4 * np.sqrt(part * 65000)) and not out.any()
    # what is left out is marked, and gives way in the mean of a block to its neighbours
    seen = desk.image("in/cal 1.tif", "in/det.yaml", masks=["above 60000"])
    value, out = decoded(seen["picture"])
    assert seen["picture"]["pixels"] == 1 and np.array_equal(out, counts > 60000)
    use = counts < 60000
    use[0, 0] = False
    image = area.Image(counts, "a", d.pixel)
    coarse = detectorview.picture(image, use, d.pixel, most=len(counts) // 4 + 1)
    value, out = decoded(coarse)
    k = coarse["pixels"]
    assert k > 1 and coarse["least"] + coarse["step"] * 32767**2 < 60000
    assert value[0, 0] == pytest.approx(counts[:k, :k].sum() / (k * k - 1)
                                        - counts[0, 0] / (k * k - 1), abs=.1)
    assert not out[0, 0]


def test_rings_and_masks_on_an_image(plates, tmp_path):
    desk, counts, d = plates
    name, file = "in/cal 1.tif", tmp_path / "in/det.yaml"
    rings = desk.rings(name, "LaB6", 1.0, "in/det.yaml")["rings"]
    assert [r["d"] for r in rings[:2]] == pytest.approx([4.15689, 4.15689 / 2**.5], abs=2e-3)
    for r in rings[:3]:                              # they lie where the image is bright
        x, y = (np.array([v for v in r[k] if v is not None]) for k in "xy")
        j, i = (np.minimum((v / d.pixel[0]).astype(int), len(counts) - 1) for v in (x, y))
        assert np.median(counts[i, j]) > 5 * np.median(counts)
    cubic = desk.rings(name, "", 1.0, "in/det.yaml", cell=[4.15689], group="P m -3 m")["rings"]
    assert [r["d"] for r in cubic] == pytest.approx([r["d"] for r in rings], abs=2e-3)
    with pytest.raises(ValueError, match="wavelength and the distance"):
        desk.rings(name, "LaB6", pixel=[d.pixel[0]])

    masks = [{"spot": [5., 5., 1.]}, {"polygon": [[1, 1], [4, 1], [4, 5]]}]
    desk.mask("in/det.yaml", masks, [])
    assert file.read_text().startswith("# made for a test")
    kept, given = cake.read_detector(file)
    assert kept.distance == pytest.approx(d.distance) and len(given) == 2
    seen = desk.image(name, "in/det.yaml")
    assert seen["writable"] and seen["part"] < 1 and seen["masks"][0] == masks[0]
    before = file.read_text()
    with pytest.raises(ValueError, match="changed by something else"):
        desk.mask("in/det.yaml", [], [])
    with pytest.raises(ValueError):
        desk.mask("in/det.yaml", [{"spot": [1, 2]}], seen["masks"])
    with pytest.raises(ValueError):
        desk.mask("in/det.yaml", [{"star": [1, 2]}], seen["masks"])
    assert file.read_text() == before
    desk.mask("in/det.yaml", [], seen["masks"])
    assert "masks" not in file.read_text()
    with pytest.raises(ValueError):
        desk.image(name, masks=["ring 5 1"], pixel=[d.pixel[0]])     # no distance
