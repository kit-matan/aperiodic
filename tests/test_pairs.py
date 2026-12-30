"""Pair distribution functions: against sums over atoms written out here, exact integrals, and
the commands."""
import numpy as np
import pytest
import yaml

from aperiodic import model, views
from aperiodic.__main__ import main
from aperiodic.pairs import InPairs, Neighbours, PairPattern, length, read_pairs
from aperiodic.project import PowderProject

NI = {"name": "Ni", "cell": [3.52, 3.52, 3.52, 90, 90, 90], "symmetry": "F m -3 m",
      "atoms": [{"label": "Ni", "element": "Ni", "x": [0, 0, 0], "U": 0.005}]}
# hexagonal, polar, with anisotropic displacements, an occupancy and atoms off the axes
WZ = {"name": "WZ", "cell": [4.3, 4.3, 7.0, 90, 90, 120], "symmetry": "P 63 m c",
      "atoms": [{"label": "Cd", "element": "Cd", "x": [1 / 3, 2 / 3, 0],
                 "U": [.012, .012, .02, .006, 0, 0]},
                {"label": "Se", "element": "Se", "x": [1 / 3, 2 / 3, .38], "U": .009, "occ": .9},
                {"label": "O", "element": "O", "x": [.17, .83, .8], "U": .015, "occ": .25}]}
MONO = {"name": "M", "cell": [4.1, 5.2, 6.3, 90, 103, 90], "symmetry": "P 21/c",
        "atoms": [{"label": "Si", "element": "Si", "x": [.11, .23, .31],
                   "U": [.01, .014, .008, .002, .003, -.001]},
                  {"label": "O", "element": "O", "x": [.36, .08, .17], "U": .012}]}


def project(atoms, tmp_path=None, points=None, free=("*scale",), **pattern):
    """Of one pair distribution function; `points` (r, G) go to a file."""
    if points is not None:
        np.savetxt(tmp_path / "g.gr", np.column_stack(points), fmt="%.10g")
        pattern["file"] = "g.gr"
    return {"title": "pairs", "phases": atoms,
            "patterns": [{"pairs": True, "radiation": "neutron", **pattern}],
            "refine": {"free": list(free)}}


def refinement(doc, tmp_path):
    return PowderProject(doc, tmp_path).refinement()


def curve(phase, r, radiation="neutron", own=None, **settings):
    """G(r) by the program, with a scale of 1."""
    structure = PowderProject({"phases": [phase], "patterns": []}).phases[0].structure
    pat = PairPattern(r, r * 0, r * 0 + 1, radiation, **settings)
    return pat.curve(own or InPairs(), Neighbours(structure, radiation))[0], pat, structure


def by_hand(structure, r, radiation, delta1=0., delta2=0., qdamp=0., qbroad=0.):
    """The same atom by atom, with U as tensors along the edges of a rectangular system."""
    cell = structure.cell
    D = cell.direct
    atoms = []                               # (place, b, U in Cartesian axes)
    for a in structure.atoms:
        U = np.eye(3) * a.U[0]
        if not a.isotropic:
            u = np.array([[a.U[0], a.U[3], a.U[4]], [a.U[3], a.U[1], a.U[5]],
                          [a.U[4], a.U[5], a.U[2]]])
            N = np.diag(cell.reciprocal_lengths)
            U = D.T @ N @ u @ N @ D
        seen = []
        for op in structure.group.operations:
            x = (op.R3 @ a.x + op.v[:3]) % 1
            if any(np.linalg.norm((x - y - np.round(x - y)) @ D) < .01 for y in seen):
                continue
            seen.append(x)
            turn = np.linalg.inv(D) @ op.R3.T @ D       # of rows in Cartesian axes
            atoms.append((x, a.occ * length(a.element, radiation), a.occ, turn.T @ U @ turn))
    n = int(np.ceil((r[-1] + 1.5) / min(cell.volume / np.linalg.norm(
        np.cross(D[(k + 1) % 3], D[(k + 2) % 3])) for k in range(3)))) + 1
    span = np.arange(-n, n + 1)
    T = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    G = np.zeros(len(r))
    for x, b, _, U in atoms:
        for y, c, _, V in atoms:
            v = (y - x + T) @ D
            d = np.linalg.norm(v, axis=1)
            v, d = v[(d > .5) & (d < r[-1] + 1.5)], d[(d > .5) & (d < r[-1] + 1.5)]
            s2 = np.einsum("ni,ij,nj->n", v, U + V, v) / d**2
            s2 = s2 * (1 - delta1 / d - delta2 / d**2 + (qbroad * d)**2)
            G += b * c * (np.exp(-(r[:, None] - d)**2 / 2 / s2) / np.sqrt(2 * np.pi * s2)
                          / d).sum(1)
    N, B = sum(o for *_, o, _ in atoms), sum(b for _, b, *_ in atoms)
    return np.exp(-(qdamp * r)**2 / 2) * (G * N / B**2 - 4 * np.pi * r * N / cell.volume)


# The model -------------------------------------------------------------------------------------
@pytest.mark.parametrize("phase", [NI, WZ, MONO], ids=lambda p: p["name"])
@pytest.mark.parametrize("radiation", ["neutron", "xray"])
def test_against_a_sum_over_atoms(phase, radiation):
    r = np.arange(1.0, 9.0, .013)
    more = {"delta1": .1, "delta2": .4} if phase is not WZ else {}
    G, _, structure = curve(phase, r, radiation, InPairs(**more), qdamp=.04, qbroad=.02)
    assert G == pytest.approx(by_hand(structure, r, radiation, qdamp=.04, qbroad=.02, **more),
                              abs=2e-5 * abs(G).max())


def test_neighbours_are_counted():
    """4 pi r^2 rho(r) = r G + 4 pi r^2 rho0 holds 12, 6 and 24 neighbours of an atom of nickel."""
    r = np.arange(.5, 5.0, .002)
    G, _, st = curve({**NI, "atoms": [{**NI["atoms"][0], "U": .002}]}, r)
    R = r * G + 4 * np.pi * r**2 * 4 / st.cell.volume
    for a, b, n in (2, 3, 12), (3, 3.9, 6), (3.9, 4.7, 24):
        inside = (r >= a) & (r < b)
        assert R[inside].sum() * .002 == pytest.approx(n, abs=1e-3)


def test_what_ends_at_qmax():
    """G(r) up to qmax: from its own F(Q), by quadrature."""
    r, fine = np.arange(1.5, 20, .11), np.arange(1, 24001) * .00125      # to 30 A, where it is over
    whole = curve(NI, fine, qdamp=.35)[0]
    q = np.linspace(0, 14, 1401)
    F = np.array([(whole * np.sin(v * fine)).sum() for v in q]) * .00125
    simpson = np.r_[1, np.tile([4, 2], 700)[:-1], 1] * .01 / 3
    again = 2 / np.pi * np.sin(np.outer(r, q)) @ (simpson * F)
    ended = curve(NI, r, qmax=14., qdamp=.35)[0]
    assert ended == pytest.approx(again, abs=2e-3 * abs(again).max())
    assert abs(ended - curve(NI, r, qdamp=.35)[0]).max() > .1            # it matters at this qmax
    free = curve(NI, r)[0]
    assert curve(NI, r, qmax=60.)[0] == pytest.approx(free, abs=4e-3 * free.max())


def test_particles():
    """The overlap of a sphere with itself: nothing from its diameter on, and in all its volume."""
    r = np.arange(.01, 30, .01)
    pat = PairPattern(r, r, r * 0 + 1)
    E = pat.envelope(InPairs(diameter=20.))[0]
    assert (4 * np.pi * r**2 * E).sum() * .01 == pytest.approx(4 / 3 * np.pi * 1000, rel=1e-5)
    assert E[r >= 20].max() == 0


def test_a_step_in_the_widths():
    """sratio narrows the peaks nearer than rcut and no others."""
    r = np.arange(2, 5, .01)
    a, b = curve(NI, r)[0], curve(NI, r, own=InPairs(sratio=.5, rcut=3.0))[0]
    first = curve({**NI, "atoms": [{**NI["atoms"][0], "U": .005 / 4}]}, r)[0]
    assert b[r < 2.8] == pytest.approx(first[r < 2.8], abs=1e-6)
    assert b[r > 3.3] == pytest.approx(a[r > 3.3], abs=1e-6)


def test_a_cell_alone(tmp_path):
    """Nothing but the lattice refined."""
    r = np.arange(1.5, 8, .05)
    assert check_slopes(refinement(project([NI], tmp_path, (r, np.cos(r)), ["Ni:a"],
                                           phases={"Ni": {"scale": 1.0}}), tmp_path)) == 1


def check_slopes(ref):
    """Of what is refined, against differences; how many there are."""
    (C, free), p = ref.constraints(), ref.get()
    J = ref.calculate(True)[1] @ C
    for k, name in enumerate(free):
        ends = []
        for sign in (1, -1):
            ref.set(p + sign * 1e-5 * C[:, k])
            ends.append(ref.calculate()[0])
        slope = (ends[0] - ends[1]) / 2e-5
        assert abs(slope).max() > 0, name
        assert abs(J[:, k] - slope).max() < 5e-4 * abs(slope).max(), name
    ref.set(p)
    return len(free)


@pytest.mark.parametrize("phase, own, qmax", [
    (WZ, {"delta2": .5, "diameter": 25.}, 22.), (MONO, {"delta1": .2}, None),
    (NI, {"sratio": .8, "rcut": 3.}, None)], ids=["WZ", "M", "Ni"])
def test_slopes(phase, own, qmax, tmp_path):
    """Against differences, for everything that can be refined."""
    r = np.arange(1.5, 12, .05)
    ref = refinement(project([phase], tmp_path, (r, r * 0), ["*"], qmax=qmax, qdamp=.04,
                             qbroad=.03, phases={phase["name"]: {"scale": .8, **own}}), tmp_path)
    assert check_slopes(ref) > 5


# In a project ----------------------------------------------------------------------------------
def test_shares_of_two_phases(tmp_path):
    """Weights put into a simulation come back from the scales; the average is that of a mixture:
    the sum of x b^2 over the square of the mean b."""
    from aperiodic.simulate import Simulation, scattering_shares
    doc = {"phases": [NI, WZ], "patterns": [{"pairs": True, "radiation": "xray"}]}
    s = Simulation(PowderProject(doc), limits=[2, 12], step=.02, weights={"Ni": .3, "WZ": .7})
    r = s.refinement
    r.y = s.curves[0]
    shares = r.pattern_statistics(r.calculate()[0])[r.patterns[0].name or "pattern"]["phases"]
    assert shares["Ni"]["weight_fraction"] == pytest.approx(.3)
    phases = PowderProject(doc).phases
    one = scattering_shares(phases[:1], "xray", {})
    assert one == {"Ni": pytest.approx(1)}
    # one compound given as two phases is the compound
    twice = [PowderProject({"phases": [{**NI, "name": n}], "patterns": []}).phases[0]
             for n in "ab"]
    assert scattering_shares(twice, "neutron", {"a": .25, "b": .75}) == {
        "a": pytest.approx(.25), "b": pytest.approx(.75)}


def test_simulated_and_refined(tmp_path, capsys):
    """By the commands: a simulated curve of zinc-blende-like wurtzite, fitted from elsewhere."""
    simple = {**WZ, "atoms": [WZ["atoms"][0], {**WZ["atoms"][1], "occ": 1.0}]}
    own = {k: v for k, v in simple.items() if k != "name"}
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(own))
    x = str(tmp_path / "x.yaml")
    assert main(["simulate", x, "--pairs", "--radiation", "neutron", "--qmax", "20",
                 "--range", "1.5", "15", "--step", ".03", "-o", str(tmp_path / "s")]) == 0
    assert "451 points, 1.5 to 15 A" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.hkl.txt"))
    phase = {**simple, "cell": [4.32, 4.32, 6.97, 90, 90, 120],
             "atoms": [{**a, "U": .01, "x": [*a["x"][:2], a["x"][2] and .37]}
                       for a in simple["atoms"]]}
    phase["atoms"][0]["U"] = [.01, .01, .01, .005, 0, 0]
    doc = project([phase], file="s.xy", qmax=20., phases={"WZ": {"scale": .9}},
                  free=["WZ:scale", "WZ:[ac]", "WZ:Se.z", "WZ:*.U*"])
    (tmp_path / "fit.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "fit.yaml"), "--plot", "-o", str(tmp_path / "o")]) == 0
    said = capsys.readouterr().out
    assert "reflections" not in said and "weight fraction" not in said
    new = yaml.safe_load((tmp_path / "o.yaml").read_text())
    assert new["phases"][0]["cell"][2] == pytest.approx(7.0, abs=1e-5)
    assert new["phases"][0]["atoms"][1]["x"][2] == pytest.approx(.38, abs=1e-5)
    assert new["phases"][0]["atoms"][0]["U"][2] == pytest.approx(.02, abs=1e-5)
    assert new["patterns"][0]["phases"]["WZ"]["scale"] == pytest.approx(1, abs=1e-4)
    assert new["patterns"][0]["pairs"] is True
    assert (tmp_path / "o.png").exists() and not list(tmp_path.glob("*.hkl.txt"))
    assert main(["refine", str(tmp_path / "o.yaml"), "-o", str(tmp_path / "o2")]) == 0


def test_with_a_diffraction_pattern(tmp_path):
    """Two patterns share the phase; the names of their own parameters say whose they are."""
    r = np.arange(2, 8, .05)
    doc = project([NI], tmp_path, (r, curve(NI, r)[0]), name="G", qdamp=.01,
                  free=["Ni:a", "G/Ni:scale", "G/qdamp", "G/Ni:a", "D/Ni:scale"],
                  phases={"Ni": {"cell": [3.5, 3.5, 3.5, 90, 90, 90]}})
    t = np.arange(40, 60, .05)
    np.savetxt(tmp_path / "d.xy", np.column_stack([t, 5 + 0 * t, 1 + 0 * t]))
    doc["patterns"].append({"name": "D", "file": "d.xy", "wavelength": 1.54, "background": 1,
                            "profile": {"W": .02}, "phases": {"Ni": {"scale": 1e-3}}})
    ref = refinement(doc, tmp_path)
    assert {"G/qdamp", "G/Ni:delta2", "G/Ni:scale", "D/Ni:scale"} <= set(ref.names)
    assert len(ref.calculate()[0]) == len(r) + len(t)
    assert check_slopes(ref) == 5
    fit = views.fit(PowderProject(doc, tmp_path), ref)["patterns"]
    assert [p["signed"] for p in fit] == [True, False]
    assert fit[0]["phases"] == [] and fit[0]["across"] == "r (Å)" and fit[1]["phases"]


def test_files(tmp_path):
    f = tmp_path / "a.gr"
    f.write_text("title x\nqmin=0.9 qmax=27.0\noptqmax=40\n##### start data\n#L r G dr dG\n"
                 "0.01 1 0 0.2\n0.02 -2 0 0.0\n0.03 3 0 0.4\n")
    r, G, sigma, qmax = read_pairs(f)
    assert (qmax, r.tolist(), G.tolist()) == (27.0, [.01, .02, .03], [1, -2, 3])
    assert sigma.tolist() == [.2, .2, .4]
    f.write_text("1 2\n2 3\n")
    assert read_pairs(f)[2].tolist() == [1, 1] and read_pairs(f)[3] is None
    f.write_text("1 2 3\n2 3\n")
    with pytest.raises(ValueError, match="3 columns, but the line '2 3'"):
        read_pairs(f)
    f.write_text("nothing\n")
    with pytest.raises(ValueError, match="expected columns"):
        read_pairs(f)


def test_a_series(tmp_path, capsys):
    """The cell of each temperature, and all curves in one drawing."""
    r, noise = np.arange(1.8, 10, .04), np.random.default_rng(1)
    for T, a in ((100, 3.52), (200, 3.53), (300, 3.54)):
        G = curve({**NI, "cell": [a] * 3 + [90] * 3}, r)[0]
        np.savetxt(tmp_path / f"g{T}.gr", np.column_stack([r, G + noise.normal(0, .01, len(r))]))
    doc = project([NI], tmp_path, (r, r), ["Ni:scale", "Ni:a", "Ni:Ni.Uiso"])
    (tmp_path / "start.yaml").write_text(yaml.safe_dump(doc))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(
        {"unit": "K", "files": "g{}.gr", "starts": "start.yaml"}))
    out = tmp_path / "out"
    assert main(["series", str(tmp_path / "s.yaml"), "-o", str(out)]) == 0
    for T, a in ((100, 3.52), (200, 3.53), (300, 3.54)):
        doc = yaml.safe_load((out / f"temperature_{T}.yaml").read_text())
        assert doc["phases"][0]["cell"][0] == pytest.approx(a, abs=1e-4)
    assert (out / "patterns.png").stat().st_size > 5000


@pytest.mark.parametrize("change, message", [
    ({"radiation": "electron"}, "xray or neutron"), ({"qmax": -1}, "qmax must be positive"),
    ({"wavelength": 1.5}, "wavelength"), ({"phases": {"Ni": {"extinction": 1}}}, "extinction"),
    ({"phases": {"Ni": {"sratio": 1.0}}}, "go together"), ({"limits": [50, 60]}, "no data points"),
    ({"phases": {"Ni": {"delta2": 9.0}}}, "leave no width to the distance 2.49"),
    ({"phases": {"Ni": {"diameter": 0.0}}}, "diameter"), ({"pairs": "yes"}, "pairs is true"),
    ({"file": None}, "missing file")])
def test_refusals(change, message, tmp_path):
    r = np.arange(2, 8, .05)
    doc = project([NI], tmp_path, (r, r * 0))
    doc["patterns"][0].update(change)
    with pytest.raises(ValueError, match=message):
        refinement(doc, tmp_path).calculate()


def test_other_refusals(tmp_path, capsys):
    r = np.arange(2, 8, .05)
    doc = project([{**NI, "atoms": [{**NI["atoms"][0], "U": 0.0}]}], tmp_path, (r, r * 0))
    with pytest.raises(ValueError, match="U must be positive"):
        refinement(doc, tmp_path).calculate()
    doc = project([{k: NI[k] for k in ("name", "cell", "symmetry")} | {"lebail": True}],
                  tmp_path, (r, r * 0))
    with pytest.raises(ValueError, match="needs its atoms"):
        refinement(doc, tmp_path)
    doc = project([NI], tmp_path, (r, r * 0))
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(doc))
    p = str(tmp_path / "p.yaml")
    for command, message in ((["lines", p, "--find"], "has no lines"),
                             (["simulate", p, "--noise", "1"], "counting statistics"),
                             (["simulate", p, "--pairs"], "single-crystal projects"),
                             (["fourier", p], "pattern")):
        assert main(command) == 2, command
        assert message in capsys.readouterr().err


def test_the_window_knows_it(tmp_path):
    r = np.arange(2, 8, .05)
    doc = project([NI], tmp_path, (r, r * 0), qmax=25.0, qdamp=.03,
                  phases={"Ni": {"delta2": 2.0}})
    p = PowderProject(doc, tmp_path)
    form = model.form(p)
    shown = form["patterns"][0]
    assert shown["pairs"] is True and shown["qmax"] == "25.0" and shown["qbroad"] == ""
    shown.update(qmax="", qbroad="0.02", limits="2 6")
    new = model.read(form, p.doc, tmp_path)
    assert new["patterns"] == [{"pairs": True, "radiation": "neutron", "file": "g.gr",
                                "qdamp": .03, "qbroad": .02, "limits": [2, 6],
                                "phases": {"Ni": {"delta2": 2.0}}}]
    shown.update(pairs=False, wavelength="1.54", limits="", profile="W 0.02")
    del shown["qmax"]
    back = model.read(form, p.doc, tmp_path)["patterns"][0]
    assert "pairs" not in back and "phases" not in back and back["wavelength"] == 1.54
