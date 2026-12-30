"""Dynamical electron diffraction. The references are the formula for two beams, a multislice
calculation in real space, and finite differences. The structure and the data are made up."""
from dataclasses import replace

import numpy as np
import pytest
import yaml

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.data import Reflections
from aperiodic.dynamical import DynamicalRefinement, Experiment, Frame, centred, mass_ratio
from aperiodic.project import Project, dump, other_hand, structure_from
from aperiodic.refine import Twin
from aperiodic.scattering import scattering_factor

WAVE = 0.0251
CELL = [5.1, 6.3, 7.9, 90, 90, 90]
ATOMS = [("Ti1", "Ti", [.11, .23, .08], .008), ("O1", "O", [.37, .06, .21], .012),
         ("O2", "O", [.72, .41, .35], .015)]


def document(symmetry="P 21 21 21", **more):
    return {"cell": CELL, "symmetry": symmetry, "radiation": "electron", "wavelength": WAVE,
            "atoms": [{"label": n, "element": e, "x": list(x), "U": u} for n, e, x, u in ATOMS],
            **more}


def turned(axis, angle):
    axis, a = np.array(axis, float) / np.linalg.norm(axis), np.radians(angle)
    K = np.cross(np.eye(3), axis)
    return np.eye(3) - np.sin(a) * K + (1 - np.cos(a)) * K @ K


UB = turned([1, 2, .5], 33) @ Cell(*CELL).reciprocal.T


def experiment(n=6, **more):
    """Frames spread over 54 degrees by turning about x."""
    frames = {}
    for k in range(n):
        b = turned([1, 0, 0], 54 / n * k - 22) @ [0.05, 0, 1]
        frames[k + 1] = [*(UB.T @ b).tolist(), 1.2]
    return {"orientation": UB.tolist(), "frames": frames, "resolution": .8, "steps": 12, **more}


def indices(st, e, limit=.7):
    H = np.stack(np.meshgrid(*[np.arange(-6, 7)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = H @ e.orientation.T
    H = H[H.any(axis=1) & (np.linalg.norm(g, axis=1) < limit)]
    rows = []
    for k in e.frames:
        s = e.excitation_errors(H @ e.orientation.T, e.axis(k), WAVE)
        rows += [[*h, k] for h in H[abs(s) < .6 * e.reach(k, H @ e.orientation.T)]]
    return np.array(rows)


def refinement(e, doc=None, thickness=300.0, limit=.7, **more):
    st = structure_from(doc or document())
    rows = indices(st, e, limit)
    n = len(rows)
    data = Reflections.make(rows[:, :3], np.ones(n), np.full(n, .01), rows[:, 3])
    scales = {k: 1 + .1 * k for k in e.frames}
    return DynamicalRefinement(st, data, e, thickness, scales, **more)


def frame(e, st, measured, k=1):
    return Frame(e, k, WAVE, st.cell.volume, np.array(measured), lambda H: centred(st.group, H))


def factors(st, f):
    return st.structure_factors(np.column_stack([f.differences, 0 * f.differences[:, 0]]))[0]


def test_two_beams():
    """The oscillation with thickness of one reflection beside the direct beam."""
    st = structure_from(document())
    e = Experiment(**experiment(1, excitation=1e-9, steps=1, tilt=0))
    f = frame(e, st, [[2, 1, 0]])
    assert f.H.tolist() == [[0, 0, 0], [2, 1, 0]]
    F = factors(st, f)
    t = np.array([50., 210., 700.])
    s = f.S[0, 1]
    u = 2 * abs(st.structure_factors([[2, 1, 0]])[0][0]) * mass_ratio(WAVE) * WAVE \
        / (2 * np.pi * st.cell.volume)
    expected = u**2 / (s**2 + u**2) * np.sin(np.pi * t * np.sqrt(s**2 + u**2)) ** 2
    assert np.allclose(f.at(F, t)[:, 0], expected, rtol=1e-9)
    assert mass_ratio(.0251) == pytest.approx(1.3914, abs=2e-3)           # 200 kV


def test_multislice():
    """A crystal without a centre of inversion, looked at along c: the wave goes through slices of
    the projected potential in real space. This fixes the sign of every phase."""
    doc = document("P 1")
    st = structure_from(doc)
    R = np.diag(1 / np.array(CELL[:3]))
    e = Experiment(R, {1: [0, 0, 1, 1e-6]}, resolution=1.45, excitation=.026, steps=1)
    want = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [-1, -1, 0], [2, -1, 0],
            [-2, 1, 0], [0, 2, 0], [3, 0, 0]]
    f = frame(e, st, want)
    flat = f.H[:, 2] == 0                              # leave out what a projection does not have
    F = factors(st, f) * (f.differences[:, 2] == 0)
    N, T, slices = 32, 180.0, 600
    x, y = np.meshgrid(np.arange(N) / N, np.arange(N) / N, indexing="ij")
    k = np.fft.fftfreq(N, 1 / N)
    g2 = (k[:, None] / CELL[0]) ** 2 + (k[None] / CELL[1]) ** 2
    V = np.zeros((N, N))
    for _, element, at, u in ATOMS:
        for h in range(-15, 16):
            for l in range(-18, 19):
                q2 = (h / CELL[0]) ** 2 + (l / CELL[1]) ** 2
                if q2 <= 2.9**2:
                    amplitude = scattering_factor(element, np.sqrt(q2) / 2, "electron").real \
                        * np.exp(-2 * np.pi**2 * u * q2)
                    V += amplitude * np.cos(2 * np.pi * (h * (x - at[0]) + l * (y - at[1])))
    push = np.exp(1j * mass_ratio(WAVE) * WAVE / st.cell.volume * V * T / slices)
    half = np.exp(-1j * np.pi * WAVE * g2 * T / slices / 2) * (g2 <= 1.45**2)
    psi = np.fft.fft2(np.ones((N, N))) / N**2
    for _ in range(slices):
        psi = np.fft.fft2(np.fft.ifft2(psi * half) * push) * half
    expected = np.array([abs(psi[h, l]) ** 2 for h, l, _ in want])
    I = f.at(F, [T])[0]
    assert flat.sum() > 100
    assert abs(I - expected).max() < 2e-3 * expected.max()
    assert abs(expected[0] - expected[1]) > .1 * expected[0]              # Friedel's law fails
    assert abs(f.at(F.conj(), [T])[0] - expected).max() > .05 * expected.max()


@pytest.mark.parametrize("geometry", ["precession", "rotation"])
def test_the_most_that_the_movement_changes(geometry):
    e = Experiment(**experiment(2, geometry=geometry, omega=20, steps=4000))
    g = np.random.default_rng(1).normal(size=(6, 3)) * .4
    for k in e.frames:
        s = e.excitation_errors(g, e.beams(k), WAVE)
        assert np.allclose(np.linalg.norm(e.beams(k), axis=1), 1)
        assert np.allclose(np.ptp(s, axis=0) / 2, e.reach(k, g), rtol=2e-3)


@pytest.mark.parametrize("shape", ["plate", "wedge", "cylinder"])
def test_derivatives_and_intensities(shape):
    r = refinement(Experiment(**experiment(2, shape=shape)))
    I, J = r.calculate(True)
    assert np.allclose(I, r.calculate()[0], rtol=1e-9)
    p, names = np.array(r.get()), r.names
    for name in ("Ti1.x", "O2.z", "O1.Uiso", "Ti1.occ", "thickness", "frame2"):
        k, step = names.index(name), 1e-2 if name == "thickness" else 1e-5
        up, down = p.copy(), p.copy()
        up[k] += step
        down[k] -= step
        r.set(up)
        difference = r.calculate()[0]
        r.set(down)
        difference = (difference - r.calculate()[0]) / (2 * step)
        r.set(p)
        assert abs(J[:, k] - difference).max() < 1e-5 * abs(difference).max(), name


def test_thickness_is_averaged():
    st, more = structure_from(document()), dict(steps=3, tilt=0)
    want = [[1, 0, 2], [0, 1, 1]]
    f = {s: frame(Experiment(**experiment(1, shape=s, **more)), st, want)
         for s in ("plate", "wedge", "cylinder")}
    F = factors(st, f["plate"])
    x = (np.arange(4000) + .5) / 4000
    flat = f["plate"].at(F, 500 * x)
    assert np.allclose(f["wedge"].at(F, [500]), flat.mean(axis=0), rtol=1e-4)
    # chords of a circle at evenly spaced distances from its centre
    chords = f["plate"].at(F, 500 * np.sqrt(1 - x**2))
    assert np.allclose(f["cylinder"].at(F, [500]), chords.mean(axis=0), rtol=1e-4)


def test_every_electron_leaves_in_some_beam_and_a_tilted_plate_is_thicker():
    st = structure_from(document())
    e = Experiment(**experiment(1))
    f = frame(e, st, [[1, 1, 0]])
    f.rows = np.arange(len(f.H))
    assert np.allclose(f.at(factors(st, f), [90, 800]).sum(axis=1), 1)
    assert e.lengthening(1) == pytest.approx(1 / abs(e.axis(1)[2])) and e.lengthening(1) > 1.05
    e.tilt = 0
    assert e.lengthening(1) == 1


def made(folder, noise=.01, n=6, **change):
    """A project whose data were calculated from it, and which then starts elsewhere."""
    r = refinement(Experiment(**experiment(n)), limit=.7 if n == 6 else 1.05)
    I = r.calculate()[0]
    rng = np.random.default_rng(4)
    sigma = noise * I + 2e-3 * I.mean()
    d = r.data
    np.savetxt(folder / "d.hkl", np.column_stack([d.H[:, :3], I + sigma * rng.normal(size=len(I)),
                                                  sigma, d.batch]))
    doc = document(dynamical=experiment(n), data={"file": "d.hkl", "format": "hkl"},
                   refine={"fix": ["*.occ"], "thickness": 300.0})
    for a, shift in zip(doc["atoms"], ([.004, -.003, .002], [-.006, .005, .004], [.003, .006, -.004])):
        a["x"] = [round(v + s, 4) for v, s in zip(a["x"], shift)]
        a["U"] = .01
    doc["refine"].update(change)
    dump(doc, folder / "p.yaml")
    return folder / "p.yaml"


def test_refinement_finds_the_structure(tmp_path, capsys):
    path = made(tmp_path, n=12, thickness=290.0)
    assert main(["refine", str(path), "-o", str(tmp_path / "out")]) == 0
    assert "12 frames" in capsys.readouterr().out
    doc = yaml.safe_load((tmp_path / "out.yaml").read_text())
    for a, (_, _, x, u) in zip(doc["atoms"], ATOMS):
        assert np.allclose(a["x"], x, atol=1.5e-3)
        assert a["U"] == pytest.approx(u, abs=1.5e-3)
    assert doc["refine"]["thickness"] == pytest.approx(300, abs=3)
    assert doc["refine"]["frame_scales"] == pytest.approx({k: 1 + .1 * k for k in range(1, 13)},
                                                          rel=.02)
    again = Project.load(tmp_path / "out.yaml")
    r = again.refinement(again.reflections()[0])
    assert r.statistics(r.calculate()[0])["wR2"] < .03


def test_thickness_scan_and_hand(tmp_path, capsys):
    path = made(tmp_path, thickness=800.0)
    best = tmp_path / "best.yaml"
    assert main(["thickness", str(path), "--from", "100", "--to", "600", "-o", str(best)]) == 0
    doc = yaml.safe_load(best.read_text())
    assert doc["refine"]["thickness"] == pytest.approx(300, abs=15)
    other = tmp_path / "other.yaml"
    assert main(["hand", str(best), "-o", str(other)]) == 0
    assert "favours this hand" in capsys.readouterr().out
    assert main(["hand", str(other)]) == 0
    assert "favours the other hand" in capsys.readouterr().out


def test_the_other_hand_has_the_conjugate_structure_factors():
    H = np.array([[1, 2, 3], [0, 1, 5], [2, 0, 1], [3, 1, 2]])
    for symmetry in ("P 41", "P 1", "P 21 21 21", "I 41 2 2"):
        doc = document(symmetry)
        doc["cell"] = [5.1, 5.1, 7.9, 90, 90, 90]
        doc["refine"] = {"links": [{"target": "O2.x", "source": "O1.x", "offset": .35}]}
        st = structure_from(doc)
        new = other_hand(doc, st)
        assert np.allclose(structure_from(new).structure_factors(H)[0],
                           st.structure_factors(H)[0].conj())
        assert (new["symmetry"] == symmetry) == (symmetry in ("P 1", "P 21 21 21"))
        assert new["refine"]["links"][0]["offset"] == -.35
    with pytest.raises(ValueError, match="both hands are the same"):
        other_hand(document("P -1"), structure_from(document("P -1")))


def test_only_the_centring_excludes_a_reflection():
    H = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    assert centred(structure_from(document("P 21 21 21")).group, H).all()
    assert centred(structure_from(document("C 2 2 21")).group, H).tolist() == [False, True, True]


@pytest.mark.parametrize("change, message", [
    ({"dynamical": {"shape": "ball"}}, "'shape' is"),
    ({"dynamical": {"geometry": "still"}}, "'geometry' is"),
    ({"dynamical": {"frames": {1: [0, 0, 1, 1]}}}, "name the frame 2"),
    ({"dynamical": {"frames": {1: [0, 0, 0, 1]}}}, "a frame is given as"),
    ({"dynamical": {"orientation": (np.array(UB) * 1.1).tolist()}}, "belongs to another cell"),
    ({"dynamical": {"rsg": 1e-6}}, "no reflection passes"),
    ({"dynamical": {"thick": 1}}, "unknown key"),
    ({"refine": {"scale": 2.0}}, "'scale' does not go with"),
    ({"refine": {"weights": [.1, 1]}}, "no second coefficient"),
    ({"data": {"merge": False}}, "no further settings"),
    ({"radiation": "xray"}, "needs 'radiation: electron'"),
])
def test_mistakes_are_named(tmp_path, capsys, change, message):
    path = made(tmp_path)
    doc = yaml.safe_load(path.read_text())
    for key, value in change.items():
        doc[key] = {**doc[key], **value} if isinstance(value, dict) else value
    dump(doc, path)
    assert main(["check", str(path)]) == 2
    assert message in capsys.readouterr().err


def test_dynamical_settings_need_their_block(tmp_path, capsys):
    path = made(tmp_path)
    doc = yaml.safe_load(path.read_text())
    del doc["dynamical"]
    dump(doc, path)
    assert main(["check", str(path)]) == 2
    assert "needs the 'dynamical' block" in capsys.readouterr().err
    assert main(["thickness", str(path)]) == 2


def pets(folder, waves, e, rows, turning=True):
    text = ["data_pets"]
    text += [f"_cell_{n} {v}" for n, v in zip(("length_a", "length_b", "length_c", "angle_alpha",
                                               "angle_beta", "angle_gamma"),
                                              ["5.10012(8)", *CELL[1:4], 90.00002, 90])]
    text += [f"_diffrn_radiation_wavelength {WAVE}"]
    text += [f"_diffrn_orient_matrix_UB_{i + 1}{j + 1} {UB[i, j]:.6f}" for i in range(3)
             for j in range(3)]
    text += ["_diffrn_reflns_reduction_process", ";", "data collection geometry: "
             + ("continuous rotation" if turning else "precession"), ";", "loop_"]
    text += [f"_diffrn_zone_axis_{n}" for n in ("id", "u", "v", "w", "precession_angle", "alpha")]
    text += [f"{k} " + " ".join(f"{v:.6f}" for v in z) + " 0" for k, z in e.frames.items()]
    if waves:
        text += ["loop_"] + [f"_cell_wave_vector_{n}" for n in ("seq_id", "x", "y", "z")]
        text += [f"{k} {x} {y} {z}(2)" for k, (x, y, z) in enumerate(waves, 1)][::-1]
    text += ["loop_"] + [f"_refln_{n}" for n in (
        "index_h", "index_k", "index_l", *(f"index_m_{k + 1}" for k in range(len(waves or ()))),
        "intensity_meas", "intensity_sigma", "zone_axis_id")]
    text += [" ".join(f"{v:g}" for v in row) for row in rows]
    path = folder / "x.cif_pets"
    path.write_text("\n".join(text) + "\n")
    return path


def test_pets_file(tmp_path, capsys):
    made(tmp_path)
    e = Experiment(**experiment())
    path = pets(tmp_path, None, e, np.loadtxt(tmp_path / "d.hkl"))
    out = tmp_path / "new.yaml"
    assert main(["import-pets", str(path), str(out), "--model", str(tmp_path / "p.yaml")]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["dynamical"]["geometry"] == "rotation" and doc["refine"]["fix"] == ["*.occ"]
    p, old = Project.load(out), Project.load(tmp_path / "p.yaml")
    for name, value in vars(old.experiment).items():       # with the settings of the other project
        if name not in ("orientation", "frames"):
            setattr(p.experiment, name, value)
    values = [q.refinement(q.reflections()[0]).scan([300.])[0][0] for q in (p, old)]
    p.settings["weights"] = [0, 0]
    values[0] = p.refinement(p.reflections()[0]).scan([300.])[0][0]
    assert values[0] == pytest.approx(values[1], rel=2e-2)
    assert main(["import-pets", str(path), str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["cell"][3:] == [90, 90, 90] and doc["atoms"] == [] and "dynamical" not in doc
    path.write_text(path.read_text().replace("_diffrn_zone_axis_u", "_diffrn_zone_axis_x"))
    assert main(["import-pets", str(path), str(out)]) == 2
    assert "_diffrn_zone_axis_" in capsys.readouterr().err


def test_satellites_from_a_pets_file(tmp_path, capsys):
    e, q = Experiment(**experiment()), [0, 0, .1429]
    H = np.array([(h, k, l, m) for h in range(-5, 6) for k in range(-5, 6) for l in range(-5, 6)
                  for m in (-1, 1)])
    good = H[e.usable(H, np.full(len(H), 2), WAVE, np.column_stack([UB, UB @ q]))]
    rows = np.column_stack([good, np.arange(len(good)) + 1, 1 + 0 * good[:, :1], 2 + 0 * good[:, :1]])
    path, out, model = pets(tmp_path, [q], e, rows), tmp_path / "n.yaml", tmp_path / "m.yaml"
    assert main(["import-pets", str(path), str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["q"] == q and doc["symmetry"] == ["x1,x2,x3,x4"] and doc["data"]["format"] == "hklm"
    model.write_text(yaml.safe_dump(modulated_document()))
    assert main(["import-pets", str(path), str(out), "--model", str(model)]) == 0
    p = Project.load(out)
    data = p.reflections()[0]
    assert data.H.tolist() == rows[:, :4].tolist() and data.I.tolist() == rows[:, 4].tolist()
    assert p.refinement(data).calculate()[0].min() > 0
    # q of another crystal; two wave vectors; main reflections alone
    model.write_text(yaml.safe_dump(modulated_document() | {"q": [0, 0, .3]}))
    assert main(["import-pets", str(path), str(out), "--model", str(model)]) == 2
    assert "belong to q" in capsys.readouterr().err
    two = np.insert(rows, 4, 1, axis=1)
    assert main(["import-pets", str(pets(tmp_path, [q, [.3, 0, 0]], e, two)), str(out)]) == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["q"] == [q, [.3, 0, 0]] and doc["data"]["format"] == "hklmn"
    path.write_text(path.read_text().replace("2 0.3 0 0(2)\n", ""))
    assert main(["import-pets", str(path), str(out)]) == 2
    assert "2 satellite indices, but 1" in capsys.readouterr().err
    path = pets(tmp_path, None, e, np.delete(rows, 3, axis=1))
    assert main(["import-pets", str(path), str(out), "--model", str(model)]) == 0
    assert Project.load(out).reflections()[0].H[:, 3].tolist() == [0] * len(rows)


# Modulated crystals, twins, orientations -----------------------------------------------------
Q = 1 / 7
WAVES = {"Ti1": ([.02, 0, .012], [0, .015, 0]), "O1": ([0, .02, 0], [.03, 0, 0]),
         "O2": ([.01, 0, .02], [0, .01, .01])}


def modulated_document():
    doc = document("P 1")
    doc["q"], doc["symmetry"] = [0, 0, Q], ["x1,x2,x3,x4"]
    for a in doc["atoms"]:
        a["disp"] = [{"sin": list(WAVES[a["label"]][0]), "cos": list(WAVES[a["label"]][1])}]
    return doc


def test_a_modulated_crystal_is_its_supercell():
    """With q = c*/7 the crystal has a cell seven times as long, and the beams are the same."""
    st = structure_from(modulated_document())
    big = document("P 1")
    big["cell"], big["atoms"] = [*CELL[:2], 7 * CELL[2], 90, 90, 90], []
    for label, element, x, u in ATOMS:
        s, c = np.array(WAVES[label])
        for n in range(7):
            phase = 2 * np.pi * Q * (x[2] + n)
            at = np.add(x, [0, 0, n]) + s * np.sin(phase) + c * np.cos(phase)
            big["atoms"].append({"label": f"{label}{n}", "element": element, "U": u,
                                 "x": (at / [1, 1, 7]).tolist()})
    large = structure_from(big)
    e = Experiment(**experiment(1, steps=3, resolution=.6))
    wide = replace(e, orientation=UB / [1, 1, 7],
                   frames={1: np.array(e.frames[1]) / [1, 1, 7, 1]})
    G = np.column_stack([UB, UB @ [0, 0, Q]])
    want = np.array([[1, 0, 2, 0], [0, 1, 1, 1], [1, 1, 0, -1], [0, 2, -1, 1]])
    a = Frame(e, 1, WAVE, st.cell.volume, want, lambda H: centred(st.group, H), G, 1)
    same = want[:, :3] * [1, 1, 7] + np.outer(want[:, 3], [0, 0, 1])
    b = Frame(wide, 1, WAVE, large.cell.volume, same, lambda H: np.isin(H[:, 2] % 7, [0, 1, 6]))
    assert len(a.H) == len(b.H) and abs(a.H[:, 3]).max() == 1
    Fa = st.structure_factors(a.differences)[0]
    Fb = factors(large, b)
    I, J = a.at(Fa, [150, 400]), b.at(Fb, [150, 400])
    assert np.allclose(I, J, rtol=2e-3) and I.max() > 1e-6


def test_derivatives_of_a_modulated_twin_with_turned_frames():
    st = structure_from(modulated_document())
    e = Experiment(**experiment(2, satellites=1, resolution=.6))
    every = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, [-1, 0, 1], [1, 2], indexing="ij"),
                     -1).reshape(-1, 5)
    G = np.column_stack([UB, UB @ [0, 0, Q]])
    H = every[e.usable(every[:, :4], every[:, 4], WAVE, G) & every[:, :4].any(axis=1)]
    n = len(H)
    data = Reflections.make(H[:, :4], np.ones(n), np.full(n, .01), H[:, 4])
    law = np.diag([-1, 1, -1])
    r = DynamicalRefinement(st, data, e, 250.0, {1: 1.1, 2: .9}, twin=Twin([law], [.3]),
                            turns={1: [.05, -.1]}, mosaicity=.1)
    assert {j for _, j in r.parts} == {0, 1} and (r.data.H[:, 3] != 0).any()
    I, J = r.calculate(True)
    assert np.allclose(I, r.calculate()[0], rtol=1e-9)
    p, names = np.array(r.get()), r.names
    for name in ("O2.x", "Ti1.xs1", "thickness", "twin2", "turn1a", "turn1b", "turn2b", "mosaicity"):
        k, step = names.index(name), 1e-2 if name == "thickness" else 1e-4
        values = []
        for sign in (1, -1):
            shifted = p.copy()
            shifted[k] += sign * step
            r.set(shifted)
            values.append(r.calculate()[0])
        r.set(p)
        difference = (values[0] - values[1]) / (2 * step)
        assert abs(J[:, k] - difference).max() < 1e-3 * abs(difference).max(), name


def test_the_domain_of_a_twin_is_the_same_crystal_the_other_way_round():
    """All of the second domain: what a crystal gives whose axes are turned."""
    law = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    doc = document("P 1")
    doc["cell"] = [5.1, 5.1, 7.9, 90, 90, 90]
    st, own = structure_from(doc), turned([1, 2, .5], 33) @ Cell(*doc["cell"]).reciprocal.T
    settings = {**experiment(2), "orientation": own.tolist()}
    e = Experiment(**settings)
    rows = indices(st, e)
    make = lambda H: Reflections.make(H, np.ones(len(H)), np.full(len(H), .01), rows[:, 3])
    twin = DynamicalRefinement(st, make(rows[:, :3]), e, 300.0, {1: 1, 2: 1}, twin=Twin([law], [1.0]))
    frames = {k: [*(np.array(v[:3]) @ law), v[3]] for k, v in e.frames.items()}
    e = Experiment(**{**settings, "orientation": (own @ law).tolist(), "frames": frames})
    alone = DynamicalRefinement(st, make(rows[:, :3] @ law), e, 300.0, {1: 1, 2: 1})
    assert np.allclose(twin.calculate()[0], alone.calculate()[0], rtol=1e-9)


def test_domains_with_separate_lattices(tmp_path):
    """Each domain gives its own spots, as a crystal of its own would; those of the second have
    fractional indices on the lattice of the first."""
    st, own = structure_from(document("P 1")), turned([2, -1, 3], 7) @ UB
    e = Experiment(**experiment(2))
    law = UB.T @ np.linalg.inv(own).T                        # H of the first, H law of the second
    frames = {k: [*(np.array(v[:3]) @ np.linalg.inv(law).T), v[3]] for k, v in e.frames.items()}
    e2 = Experiment(**experiment(2, orientation=own.tolist(), frames=frames))
    made_of = lambda rows, H: Reflections.make(H, np.ones(len(H)), np.full(len(H), .01),
                                               rows[:, 3], fractional=True)
    a, b = indices(st, e, 1.1), indices(st, e2, 1.1)
    both = np.vstack([a, b])
    H = np.vstack([a[:, :3], b[:, :3] @ np.linalg.inv(law)])
    twin = DynamicalRefinement(st, made_of(both, H), e, 300.0, {1: 1, 2: 1},
                               twin=Twin([law], [.3]))
    first = DynamicalRefinement(st, made_of(a, a[:, :3]), e, 300.0, {1: 1, 2: 1})
    second = DynamicalRefinement(st, made_of(b, b[:, :3]), e2, 300.0, {1: 1, 2: 1})
    want = np.r_[.7 * first.calculate()[0], .3 * second.calculate()[0]]
    assert len(first.y) > 8 and len(second.y) > 8 and np.allclose(twin.calculate()[0], want, rtol=1e-6)
    with pytest.raises(ValueError, match="fractional indices are for"):
        DynamicalRefinement(st, made_of(both, H), e, 300.0, {1: 1, 2: 1})
    # the same from a file
    d = twin.data
    np.savetxt(tmp_path / "a.hkl", np.column_stack([d.H[:, :3], want, .01 * want + 1e-9, d.batch]),
               fmt="%.9g")
    dump({**document("P 1"), "data": {"file": "a.hkl", "format": "hkl"},
          "dynamical": experiment(2), "refine": {"thickness": 300.0, "twin": {
              "laws": [law.tolist()], "fractions": [.3]}}}, tmp_path / "job.yaml")
    project = Project.load(tmp_path / "job.yaml")
    r = project.refinement(project.reflections()[0])
    assert r.statistics(r.calculate()[0])["R1"] < 1e-5


def test_turned_frames_and_mosaicity():
    e = Experiment(**experiment(1, steps=4000, geometry="rotation"))
    a, b = e.aside(1)
    assert np.allclose([a @ e.axis(1), b @ e.axis(1), a @ b], 0) and a @ e.turning() > .9
    e.turns = {1: (0, 2)}
    assert np.degrees(np.arccos(e.middle(1) @ e.axis(1))) == pytest.approx(2)
    assert np.allclose(e.beams(1).mean(axis=0) / np.linalg.norm(e.beams(1).mean(axis=0)),
                       e.middle(1), atol=1e-4)
    e.turns = {}
    off = np.degrees((e.beams(1, mosaicity=.3) - e.beams(1)) @ np.array([a, b]).T)
    assert np.allclose(off.std(axis=0), .3, rtol=.02)
    assert abs(np.corrcoef(off.T)[0, 1]) < .02


def test_refinement_finds_orientations_and_mosaicity(tmp_path):
    settings = experiment(5, steps=24, resolution=1.0, excitation=.02)
    e = Experiment(**settings)
    true = {k: ((-1) ** k * .06, .02 * (k - 3)) for k in e.frames}
    st = structure_from(document())
    rows = indices(st, e, 1.0)
    n = len(rows)
    data = Reflections.make(rows[:, :3], np.ones(n), np.full(n, .01), rows[:, 3])
    scales = {k: 1.0 for k in e.frames}
    r = DynamicalRefinement(st, data, e, 300.0, scales, turns=true, mosaicity=.15)
    I = r.calculate()[0]
    np.savetxt(tmp_path / "d.hkl", np.column_stack([r.data.H[:, :3], I, .01 * I + 1e-3 * I.mean(),
                                                    r.data.batch]))
    doc = document(dynamical=settings, data={"file": "d.hkl", "format": "hkl"},
                   refine={"fix": ["Ti1.*", "O[12].*"], "thickness": 295.0, "frame_turns": {},
                           "mosaicity": .1, "frame_scales": scales})
    dump(doc, tmp_path / "p.yaml")
    assert main(["refine", str(tmp_path / "p.yaml"), "-o", str(tmp_path / "out")]) == 0
    new = yaml.safe_load((tmp_path / "out.yaml").read_text())["refine"]
    assert new["mosaicity"] == pytest.approx(.15, abs=.01)
    for k, v in true.items():
        assert np.allclose(new["frame_turns"][k], v, atol=.015)
