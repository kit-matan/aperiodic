"""Scaling and absorption: closed forms for simple shapes, simulated measurements taken apart
again, and the three kinds of files."""
import numpy as np
import pytest
import yaml
from scipy.integrate import quad

from aperiodic.__main__ import main
from aperiodic.data import Reflections, classes, read_free
from aperiodic.project import Project
from aperiodic.scaling import (Knots, Polyhedron, Sphere, absorption_coefficient, agreement, body,
                               directions, error_model, harmonics, read_cosines, read_xds, scale,
                               transmission)
from aperiodic.structure import Cell

CELL = Cell(5.1, 6.3, 8.2, 90, 101, 90)
CUBE = [[1, 0, 0, .05], [-1, 0, 0, .05], [0, 1, 0, .05], [0, -1, 0, .05], [0, 0, 1, .05],
        [0, 0, -1, .05]]


def sphere_forward(mu, R):
    return quad(lambda s: s**2 * np.exp(-mu * s), 0, 2 * R)[0] * 3 / (8 * R**3)


def sphere_back(mu, R):
    """In and out by the same way: every chord L gives (1 - exp(-2 mu L)) / 2 mu."""
    return quad(lambda s: s * (1 - np.exp(-2 * mu * s)) / (2 * mu), 0, 2 * R)[0] * 3 / (8 * R**3)


@pytest.mark.parametrize("mu", [1, 10, 40])
def test_the_transmission_of_a_sphere(mu):
    u = np.array([[0, 0, 1.], [0, .6, .8]])
    shape = Sphere(.05)
    assert transmission(shape, mu, u, -u) == pytest.approx(sphere_forward(mu, .05), rel=2e-3)
    assert transmission(shape, mu, u, u) == pytest.approx(sphere_back(mu, .05), rel=2e-3)


@pytest.mark.parametrize("mu", [1, 10, 30])
def test_the_transmission_of_a_block(mu):
    cell = Cell(5, 6, 7, 90, 90, 90)
    shape = Polyhedron(cell, CUBE)
    assert shape.volume == pytest.approx(1e-3) and len(shape.vertices) == 8 and not shape.idle
    u = np.array([[1., 0, 0]])
    assert transmission(shape, mu, u, -u) == pytest.approx(np.exp(-mu * .1), rel=1e-3)
    assert transmission(shape, mu, u, u) == pytest.approx(
        (1 - np.exp(-2 * mu * .1)) / (2 * mu * .1), rel=1e-3)
    side = np.array([[0., 1, 0]])                          # in by x, out by y: a product
    one = (1 - np.exp(-mu * .1)) / (mu * .1)
    assert transmission(shape, mu, u, side) == pytest.approx(one**2, rel=2e-2)


def test_the_transmission_of_a_cylinder():
    mu, R = 15, .06
    u = CELL.direct[1] / np.linalg.norm(CELL.direct[1])
    across = CELL.direct[0] / np.linalg.norm(CELL.direct[0])          # b is at right angles to a
    shape = body(CELL, {"cylinder": R, "axis": [0, 1, 0], "height": .3})
    assert shape.volume == pytest.approx(np.pi * R**2 * .3)
    assert transmission(shape, mu, u[None], -u[None]) == pytest.approx(np.exp(-mu * .3), rel=1e-3)
    exact = quad(lambda x: 2 * np.sqrt(R**2 - x**2) * np.exp(-2 * mu * np.sqrt(R**2 - x**2)),
                 -R, R)[0] / (np.pi * R**2)
    endless = body(CELL, {"cylinder": R, "axis": [0, 1, 0]})
    for s in (shape, endless):
        assert transmission(s, mu, across[None], -across[None]) == pytest.approx(exact, rel=2e-3)


def test_faces_that_close_far_away_or_not_at_all():
    shape = Polyhedron(CELL, [*CUBE, [1, 1, 1, 5.]])
    assert shape.idle == [6]
    with pytest.raises(ValueError, match="do not close"):
        Polyhedron(CELL, CUBE[:5])
    with pytest.raises(ValueError, match="above zero"):
        Polyhedron(CELL, [*CUBE[:5], [0, 0, -1, 0]])


@pytest.mark.parametrize("spec, why", [
    ({"sphere": .1, "faces": CUBE}, "has 'faces'"), ({"sphere": -1}, "above zero"),
    ({"cylinder": .1}, "axis"), ({"sphere": .1, "height": 2}, "belong to a cylinder"), (3, "faces"),
    ({"faces": CUBE[:3]}, "four rows")])
def test_a_crystal_that_makes_no_sense(spec, why):
    with pytest.raises(ValueError, match=why):
        body(CELL, spec)


def test_the_absorption_coefficient_of_silicon():
    # 8 Si in 5.431 A: mu/rho 64.1 cm2/g (NIST at 8.0 keV: 64.68), density 2.329 g/cm3
    mu = absorption_coefficient({"Si": 8}, 5.431**3, 1.5406)
    assert mu == pytest.approx(14.9, abs=.4)


def test_the_absorption_coefficients_are_those_of_nist():
    eltbx = pytest.importorskip("cctbx.eltbx.attenuation_coefficient")
    import gemmi
    for z in range(1, 93):
        element = gemmi.Element(z)
        for wavelength in (.41, .7107, 1.5406, 2.29):
            mu = absorption_coefficient({element.name: 1}, element.weight / .6022, wavelength) * 10
            assert mu == pytest.approx(
                eltbx.get_table(element.name).mu_rho_at_angstrom(wavelength), rel=2e-3)
    with pytest.raises(ValueError, match="give 'mu'"):
        absorption_coefficient({"Pu": 1}, 20, .71)


def test_the_harmonics_are_orthonormal():
    x, w = np.polynomial.legendre.leggauss(12)
    phi = 2 * np.pi * np.arange(24) / 24
    c, f = (v.ravel() for v in np.meshgrid(x, phi, indexing="ij"))
    s = np.sqrt(1 - c**2)
    Y = harmonics(np.c_[s * np.cos(f), s * np.sin(f), c], 4, 3)
    assert Y.shape[1] == 5 + 9 + 3 + 7
    assert np.allclose(Y.T @ (Y * np.repeat(w / 2 / 24, 24)[:, None]), np.eye(24), atol=1e-12)


# A made-up measurement ------------------------------------------------------------------
def measured(rng, n=6000, wavelength=.71):
    """Indices, and directions as a four-circle goniometer would have them: u + d = lambda h."""
    H = rng.integers(-7, 8, (n, 3))
    h = wavelength * CELL.cartesian_q(H)
    size = np.linalg.norm(h, axis=1)
    H, h, size = (v[(size > .1) & (size < 1.6)] for v in (H, h, size))
    side = np.cross(h, rng.normal(size=h.shape))
    side *= (np.sqrt(1 - size**2 / 4) / np.linalg.norm(side, axis=1))[:, None]
    return H, h / 2 + side, h / 2 - side


def true_intensities(H):
    """Of point group 2/m."""
    key = np.c_[abs(H[:, 1]), np.where((H[:, 0] < 0) | (H[:, 0] == 0) & (H[:, 2] < 0),
                                      -1, 1)[:, None] * H[:, [0, 2]]]
    return 5 + 400 * np.abs(np.sin(key @ [3.1, 1.7, 5.3]))**3


def write_measured(path, H, I, S, run, frame, u, d, cell=CELL, axes="reciprocal"):
    """HKLF 4 with cosines and the end of a line as CrysAlis has it; the incident beam's cosines
    point where the beam goes."""
    M = getattr(cell, axes)
    M = M / np.linalg.norm(M, axis=1)[:, None]
    with open(path, "w") as fh:
        for k in range(len(H)):
            c = np.stack([-u[k] @ M.T, d[k] @ M.T], axis=1).ravel()
            fh.write("%4d%4d%4d%8.2f%8.2f%4d" % (*H[k], I[k], S[k], run[k])
                     + "".join("%8.5f" % v for v in c)
                     + " %d %d 0 %08x %08x\n" % (run[k], run[k], frame[k], frame[k]))
        fh.write("   0   0   0    0.00    0.00   0\n")


DOC = {"cell": [5.1, 6.3, 8.2, 90, 101, 90], "symmetry": "P 2/m", "radiation": "xray",
       "wavelength": .71, "atoms": [{"label": "Fe", "element": "Fe", "x": [0, 0, 0], "U": .01}]}


def project(folder, scaling, **more):
    (folder / "job.yaml").write_text(yaml.safe_dump({**DOC, "scaling": scaling, **more}))
    return folder / "job.yaml"


@pytest.fixture(scope="module")
def experiment():
    rng = np.random.default_rng(4)
    H, u, d = measured(rng)
    run = 1 + np.arange(len(H)) * 3 // len(H)
    frame = rng.integers(1, 101, len(H))
    return H, u, d, run, frame, rng


def test_directions_are_recognised(experiment):
    H, u, d, *_ = experiment
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    for M in (np.eye(3), turn, *((A / np.linalg.norm(A, axis=1)[:, None]).T
                                 for A in (CELL.direct, CELL.reciprocal))):
        for sign in (1, -1):
            a, b = directions(CELL, None, H, sign * u @ M, d @ M, .71)
            assert np.allclose(a, u, atol=1e-6) and np.allclose(b, d, atol=1e-6)
    with pytest.raises(ValueError, match="do not fit"):
        directions(CELL, None, H, u, d, 1.54)


def test_scales_and_absorption_are_found_again(experiment, tmp_path, capsys):
    """Known faces, wandering scales, an error of 2 %: all of it comes back."""
    H, u, d, run, frame, rng = experiment
    shape, mu = Polyhedron(CELL, [[*f[:3], f[3] * s] for f, s in zip(CUBE, (1, 1, .4, .4, 2, 2))]), 12
    A = transmission(shape, mu, u, d)
    g = np.array([1, .8, 1.3])[run - 1] * (1 + .15 * np.sin(frame / 16 + run))
    exact = true_intensities(H)
    sigma = np.sqrt(1 + .02**2 * exact**2)
    I = A * g * (exact + sigma * rng.normal(size=len(H)))
    write_measured(tmp_path / "raw.hkl", H, I * 10, 10 * A * g, run, frame, u, d)
    faces = [[*f[:3], f[3] * s] for f, s in zip(CUBE, (1, 1, .4, .4, 2, 2))]
    main(["scale", str(project(tmp_path, {"file": "raw.hkl", "frames": 10, "mu": mu,
                                          "crystal": {"faces": faces}}))])
    said = capsys.readouterr().out
    assert "3 runs" in said and "absorption by the crystal's shape" in said
    r = [float(line.split("R_int")[1].split()[0]) for line in said.splitlines() if "R_int 0" in line]
    assert r[0] > .2 and r[1] < .85 * r[0] and r[2] < .025
    line = next(ln for ln in said.splitlines() if "errors" in ln)
    assert float(line.split("(")[2].split(" <I>")[0]) == pytest.approx(.02, abs=.004)
    done = Project.load(tmp_path / "job_scaled.yaml")
    assert done.doc["data"] == {"file": "job_scaled.hkl", "format": "hkl"}
    refl, _ = done.reflections()
    ratio = refl.I / true_intensities(refl.H[:, :3])
    strong = refl.I > np.median(refl.I)
    assert np.std(ratio[strong]) / np.mean(ratio[strong]) < .02
    assert (tmp_path / "job_scaled.png").stat().st_size > 5000


def test_harmonics_take_the_place_of_the_faces(experiment):
    from aperiodic.data import Reflections
    from aperiodic.scaling import Raw
    H, u, d, run, frame, rng = experiment
    shape = Polyhedron(CELL, [[*f[:3], f[3] * s] for f, s in zip(CUBE, (1, 1, .5, .5, 1.5, 1.5))])
    A = transmission(shape, 14, u, d)
    exact = true_intensities(H)
    I = A * exact * (1 + .01 * rng.normal(size=len(H)))
    raw = Raw(Reflections.make(H, I, .5 + .01 * I), u, d, run, frame)
    group = Project({**DOC, "data": {"file": "none"}}).structure.group
    out = scale(raw, group, order=(6, 3))
    assert out.before[0] > .1 and out.after[0] < .035
    wrong = np.std(np.log(out.surface / A))
    assert wrong < .25 * np.std(np.log(A))


def test_the_corrections_are_chosen(experiment):
    """None for data without fault; scales and harmonics for those that need them."""
    from aperiodic.data import Reflections
    from aperiodic.scaling import Raw, choose
    H, u, d, run, frame, rng = experiment
    exact = true_intensities(H)
    group = Project({**DOC, "data": {"file": "none"}}).structure.group
    shape = Polyhedron(CELL, [[*f[:3], f[3] * s] for f, s in zip(CUBE, (1, 1, .5, .5, 1.5, 1.5))])
    A = transmission(shape, 14, u, d)
    g = 1 + .3 * np.sin(frame / 12 + run)
    noise = 1 + .02 * rng.normal(size=len(H))
    found = []
    for factor in (np.ones(len(H)), A, g):
        raw = Raw(Reflections.make(H, factor * exact * noise, .5 + .02 * factor * exact), u, d,
                  run, frame)
        found.append(choose(raw, group))
    assert found[0] == ((0, 0), None, False)
    assert sum(found[1][0]) >= 3
    assert found[2][1] is not None and sum(found[2][0]) <= 3


def test_scaling_does_not_invent_corrections(experiment):
    """Data without fault stay as they are."""
    from aperiodic.data import Reflections
    from aperiodic.scaling import Raw
    H, u, d, run, frame, rng = experiment
    exact = true_intensities(H)
    S = np.sqrt(1 + (.03 * exact)**2)
    raw = Raw(Reflections.make(H, exact + S * rng.normal(size=len(H)), S), u, d, run, frame)
    group = Project({**DOC, "data": {"file": "none"}}).structure.group
    out = scale(raw, group, order=(4, 1), width=10)
    assert np.std(out.frames) < .01 and np.std(np.log(out.surface)) < .01
    assert out.after[0] > .95 * out.before[0]
    assert out.errors[0] == pytest.approx(1, abs=.05)


def test_blunders_are_rejected(experiment):
    from aperiodic.data import Reflections
    from aperiodic.scaling import Raw
    H, u, d, run, frame, rng = experiment
    exact = true_intensities(H)
    S = np.sqrt(1 + (.02 * exact)**2)
    I = exact + S * rng.normal(size=len(H))
    bad = rng.choice(len(H), 15, replace=False)
    I[bad] += 400
    group = Project({**DOC, "data": {"file": "none"}}).structure.group
    out = scale(Raw(Reflections.make(H, I, S), u, d, run, frame), group, reject=6)
    lost = np.setdiff1d(np.arange(len(H)), np.flatnonzero(out.rows) if out.rows.dtype == bool
                        else out.rows)
    assert 10 <= len(np.intersect1d(lost, bad)) and len(np.setdiff1d(lost, bad)) <= 5


def test_the_model_of_the_errors():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(800), 6)
    exact = np.repeat(rng.exponential(300, 800), 6)
    S = np.sqrt(4 + exact)
    I = exact + 1.4 * np.sqrt(S**2 + (.04 * exact)**2) * rng.normal(size=len(group))
    K, g = error_model(I, S, group)
    assert K == pytest.approx(1.4, abs=.08) and g == pytest.approx(.04, abs=.006)


def test_the_agreement_of_equivalents():
    r_int, r_meas, n = agreement(np.array([1., 3, 10, 10, 13, 7]), np.array([0, 0, 1, 1, 1, 2]))
    assert n == 5 and r_int == pytest.approx((2 + 4) / 37)
    assert r_meas == pytest.approx((2 * 2**.5 + 4 * 1.5**.5) / 37)


def test_knots():
    run, frame = np.repeat([1, 4], 50), np.tile(np.arange(50.), 2)
    k = Knots(run, frame, 10)
    M = k.matrix(run, frame)
    assert np.allclose(M.sum(1), 1) and M.shape == (100, 12) and k.springs().shape == (10, 12)
    assert np.allclose(M @ np.concatenate(k.places), frame)
    assert Knots(run, None, None).matrix(run, None).shape == (100, 2)


# Files ----------------------------------------------------------------------------------
def test_the_file_with_cosines(experiment, tmp_path):
    H, u, d, run, frame, _ = experiment
    write_measured(tmp_path / "a.hkl", H[:50], H[:50, 0] * 10., np.ones(50), run[:50], frame[:50],
                   u, d)
    h, I, S, batch, a, b, f = read_cosines(tmp_path / "a.hkl", 3)
    assert (h == H[:50]).all() and (I == H[:50, 0] * 10).all() and (f == frame[:50]).all()
    a, b = directions(CELL, None, h, a, b, .71)
    assert np.allclose(a, u[:50], atol=1e-4) and np.allclose(b, d[:50], atol=1e-4)
    (tmp_path / "b.hkl").write_text("   1   0   x    1.00    1.00   1\n")
    with pytest.raises(ValueError, match="line 1"):
        read_cosines(tmp_path / "b.hkl", 3)


def test_a_table_with_named_columns(experiment, tmp_path, capsys):
    H, u, d, run, frame, rng = experiment
    I = true_intensities(H) * np.array([1, .7, 1.2])[run - 1]
    np.savetxt(tmp_path / "t.dat", np.c_[run, H, I, .02 * I, frame, u, d], fmt="%.6f")
    spec = {"file": "t.dat", "format": "columns", "errors": False,
            "columns": "run h k l I sigma frame sx sy sz dx dy dz"}
    main(["scale", str(project(tmp_path, spec)), "-o", str(tmp_path / "new.yaml")])
    said = capsys.readouterr().out
    assert "at the end                       R_int 0.00" in said
    assert (tmp_path / "new.hkl").exists() and (tmp_path / "new.yaml").exists()
    main(["scale", str(project(tmp_path, {**spec, "frames": 0}))])
    said = capsys.readouterr().out
    assert "one scale for each run" in said and "scales of the frames 0." in said
    for names, why in (("h k l I", "needs"), ("h k l I sigma I", "twice"), ("h k l I sigma w", "w")):
        with pytest.raises(ValueError, match=why):
            from aperiodic.scaling import run as go
            go(Project.load(project(tmp_path, {**spec, "columns": names})))


def test_a_table_of_a_twin(experiment, tmp_path, capsys):
    """Spots of either domain and spots of both: each is compared with its like, and all have
    the scales of the runs in common."""
    H, u, d, run, frame, rng = experiment
    kind = rng.integers(1, 4, len(H))
    G = H[:, [0, 1, 2]] * [-1, 1, 1] + np.c_[0 * H[:, :2], H[:, 0]]       # of the second domain
    I = ((kind != 2) * .7 * true_intensities(H) + (kind != 1) * .3 * true_intensities(G)) \
        * np.array([1, .7, 1.2])[run - 1]
    lines = [(run[k], *h, I[k], .02 * I[k], n, frame[k], *u[k], *d[k]) for k in range(len(H))
             for h, n in {1: [(H[k], 1)], 2: [(G[k], 2)], 3: [(H[k], -1), (G[k], 2)]}[kind[k]]]
    np.savetxt(tmp_path / "t.dat", lines, fmt="%.6f")
    spec = {"file": "t.dat", "format": "columns", "errors": False,
            "columns": "run h k l I sigma domain frame sx sy sz dx dy dz"}
    main(["scale", str(project(tmp_path, spec)), "-o", str(tmp_path / "new.yaml")])
    said = capsys.readouterr().out
    assert f"{len(H)} reflections in 3 runs, of 2 domains" in said
    assert "at the end                       R_int 0.00" in said
    out = read_free(tmp_path / "new.hkl", 3, overlapped=True)
    assert np.bincount(np.bincount(out.components.spot)).tolist() == [0, sum(kind != 3), sum(kind == 3)]
    parts = out.components
    want = np.bincount(parts.spot, true_intensities(parts.H[:, :3])
                       * np.array([.7, .3])[parts.domain - 1])
    ratio = out.I / want
    assert ratio == pytest.approx(np.median(ratio), rel=.01)
    assert Project.load(tmp_path / "new.yaml").doc["data"]["format"] == "hkl5"


def test_the_parts_of_a_twin_in_a_beam_that_does_not_cover_both(experiment, tmp_path, capsys):
    """What each part gives wanders by itself. Spots of one part and spots of both come back,
    which scales in common cannot do."""
    H, u, d, run, frame, rng = experiment
    kind = rng.integers(1, 4, len(H))
    G = H[:, [0, 1, 2]] * [-1, 1, 1] + np.c_[0 * H[:, :2], H[:, 0]]
    lit = .7 * (1 + .1 * np.sin(frame / 16 + run)), .3 * (1 - .25 * np.sin(frame / 16 + run))
    I = (kind != 2) * lit[0] * true_intensities(H) + (kind != 1) * lit[1] * true_intensities(G)
    lines = [(run[k], *h, I[k], .02 * I[k], n, frame[k], *u[k], *d[k]) for k in range(len(H))
             for h, n in {1: [(H[k], 1)], 2: [(G[k], 2)], 3: [(H[k], -1), (G[k], 2)]}[kind[k]]]
    np.savetxt(tmp_path / "t.dat", lines, fmt="%.6f")
    spec = {"file": "t.dat", "format": "columns", "errors": False, "harmonics": 0,
            "columns": "run h k l I sigma domain frame sx sy sz dx dy dz"}

    def away(**more):
        """How far each kind of spot is from the truth, as a rule."""
        main(["scale", str(project(tmp_path, {**spec, **more})), "-o", str(tmp_path / "new.yaml")])
        out = read_free(tmp_path / "new.hkl", 3, overlapped=True)
        parts = out.components
        each = true_intensities(parts.H[:, :3]) * np.array([.7, .3])[parts.domain - 1]
        ratio = out.I / np.bincount(parts.spot, each)
        return np.array([abs(ratio[kind == k] - 1).mean() for k in (1, 2, 3)])
    assert (away() < .015).all()
    assert ", for each part of the twin" in capsys.readouterr().out
    together = away(parts=False)
    assert "for each part" not in capsys.readouterr().out
    assert together[1] > .1
    with pytest.raises(ValueError, match="true or false"):
        from aperiodic.scaling import run as go
        go(Project.load(project(tmp_path, {**spec, "parts": 2})))


def test_what_each_part_gives_to_a_spot():
    """From the spots of one part alone, also where only the other part shows a reflection."""
    from aperiodic.scaling import portions
    group = Project(DOC, ".").structure.group
    lines = [((1, 2, 3), 1, 60), ((1, 2, 3), 2, 20), ((0, 1, 4), 2, 5), ((-1, 2, -3), 1, 60),
             ((1, 2, 3), -1, 0), ((0, 1, 4), 2, 65), ((0, 1, 4), -1, 0), ((1, 2, 3), 2, 35)]
    H, n, I = zip(*lines)
    refl = Reflections.overlapped(np.array(H), np.array(I, float), np.ones(len(H)), n)
    share = portions(refl, refl.I, group)
    assert np.allclose(share[[0, 1, 2, 3]], [[1, 0], [0, 1], [0, 1], [1, 0]])
    assert np.allclose(share[4:], [[60 / 65, 5 / 65], [15 / 35, 20 / 35]])


def test_spots_of_the_same_parts_are_equivalent():
    group = Project(DOC, ".").structure.group
    #            1 alone   the same   2 alone   1 and 2: twice the same    another of 2
    lines = [((1, 2, 3), 1), ((-1, 2, -3), 1), ((1, 2, 3), 2), ((1, 2, 3), -1), ((0, 1, 3), 2),
             ((0, -1, -3), -2), ((-1, 2, -3), 1), ((1, 2, 3), -1), ((0, 1, 4), 2)]
    H, n = zip(*lines)
    refl = Reflections.overlapped(np.array(H), np.ones(len(H)), np.ones(len(H)), n)
    kind = classes(refl, group)
    assert kind[0] == kind[1] and kind[3] == kind[4] and len(set(kind)) == 4


def test_an_xds_file(experiment, tmp_path):
    """Spots put on a detector by a rotation about x, as XDS's own header describes it."""
    H, u, d, *_ = experiment
    s0 = np.array([0, 0, 1.])
    rows, us, ds = [], [], []
    turn = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    h = CELL.cartesian_q(H) @ turn                       # the crystal at spindle angle 0
    for k in range(400):
        for phi in np.linspace(0, 2 * np.pi, 7201)[:-1].reshape(8, -1):
            c, s = np.cos(phi), np.sin(phi)
            x, y, z = h[k]
            g = np.stack([np.full(len(phi), x), c * y - s * z, s * y + c * z], axis=1)
            out = s0 / .71 + g
            off = np.linalg.norm(out, axis=1) - 1 / .71
            at = np.flatnonzero(off[1:] * off[:-1] < 0)
            if len(at) and out[at[0], 2] > .4:
                p, f = out[at[0]] / out[at[0], 2] * 100, phi[at[0]]
                rows.append([*H[k], 100., 3., p[0] / .172 + 500, p[1] / .172 + 480,
                             np.degrees(f) / .5, 1., 100, 0, 0])
                break
    assert len(rows) > 100
    head = ["!FORMAT=XDS_ASCII    MERGE=FALSE    FRIEDEL'S_LAW=FALSE", "!STARTING_FRAME=       1",
            "!STARTING_ANGLE=     0.000", "!OSCILLATION_RANGE=  0.500000",
            "!ROTATION_AXIS=  1.0 0.0 0.0", "!X-RAY_WAVELENGTH=  0.710000",
            "!INCIDENT_BEAM_DIRECTION=  0.0 0.0 1.408451",
            "!NX=  1000  NY=  960    QX=  0.172000  QY=  0.172000",
            "!ORGX=    500.00  ORGY=    480.00", "!DETECTOR_DISTANCE=   100.000",
            "!NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD=12", *(f"!ITEM_{n}={k}" for k, n in enumerate(
                "H K L IOBS SIGMA(IOBS) XD YD ZD RLP PEAK CORR PSI".split(), 1)), "!END_OF_HEADER"]
    text = "\n".join(head + [" ".join(f"{v:.4f}" for v in r) for r in rows]) + "\n!END_OF_DATA\n"
    (tmp_path / "XDS_ASCII.HKL").write_text(text)
    H2, I, S, run, a, b, frame, wave = read_xds(tmp_path / "XDS_ASCII.HKL")
    assert wave == .71 and len(H2) == len(rows)
    a, b = directions(CELL, None, H2, a, b, wave)
    assert np.abs(a + b - .71 * CELL.cartesian_q(H2)).max() < 5e-3


@pytest.mark.parametrize("change, why", [
    ({"faces": 1}, "unknown"), ({"harmonics": [20, 1]}, "harmonics"), ({"frames": -1}, "frames"),
    ({"reject": 1}, "reject"), ({"format": "what"}, "format"),
    ({"crystal": {"sphere": .1}, "contents": {}}, "contents")])
def test_settings_that_make_no_sense(experiment, tmp_path, change, why):
    H, u, d, run, frame, _ = experiment
    I = true_intensities(H)
    write_measured(tmp_path / "raw.hkl", H, I, .1 * I, run, frame, u, d)
    from aperiodic.scaling import run as go
    with pytest.raises(ValueError, match=why):
        go(Project.load(project(tmp_path, {"file": "raw.hkl", **change})))


def test_the_block_goes_with_the_project(tmp_path):
    from aperiodic.project import with_paths
    doc = with_paths({**DOC, "scaling": {"file": "raw.hkl"}}, tmp_path, tmp_path / "sub")
    assert doc["scaling"]["file"] == str((tmp_path / "raw.hkl").resolve())


def test_the_table_of_the_data(tmp_path):
    """By shells, orders of satellites and parts, against counts and sums made here by hand."""
    from aperiodic.data import Reflections
    from aperiodic.scaling import halves, statistics
    st = structure_of_a_wave(tmp_path)
    rng = np.random.default_rng(1)
    unique = np.array([(h, k, l, m) for h in range(-9, 10) for k in range(-9, 10) for l in range(-10, 11)
                       for m in (-1, 0, 1)])
    s = st.cell.stol(st.group.scattering(unique))
    H = np.unique(st.group.representative(unique[(s < .5) & (s > 1e-9)]), axis=0)
    keep = H[rng.random(len(H)) < .8]
    H = np.repeat(keep, 4, axis=0)
    signs = rng.choice([-1, 1], len(H))
    true = np.repeat(rng.exponential(100, len(keep)), 4)
    refl = Reflections.make(H * signs[:, None], true + rng.normal(size=len(H)), np.ones(len(H)))
    group = np.repeat(np.arange(len(keep)), 4)
    lines = statistics(refl, group, st)
    rows = {line[2:17].strip(): line[17:].split() for line in lines[1:]}
    for name, some in (("main", H[:, 3] == 0), ("order 1", H[:, 3] != 0), ("all", H[:, 0] > -99)):
        measured, different, complete, percent, _, R_int, R_meas, half = rows[name]
        assert (int(measured), int(different)) == (some.sum(), some.sum() // 4)
        assert percent == "%" and 74 < float(complete) < 86
        I = refl.I[some].reshape(-1, 4)
        away = abs(I - I.mean(1, keepdims=True)).sum()
        assert abs(float(R_int) - away / I.sum()) < 6e-4
        assert abs(float(R_meas) - np.sqrt(4 / 3) * away / I.sum()) < 6e-4
        assert float(half) > .999
    shells = [v for k, v in rows.items() if " to " in k]
    assert len(shells) == 8 and sum(int(v[0]) for v in shells) == len(H)
    # pure noise has no correlation of its halves; equal signal and noise one that is known
    noise = rng.normal(size=8000)
    assert abs(halves(noise, np.repeat(np.arange(2000), 4))) < .08
    signal = np.repeat(rng.normal(size=2000), 4)             # variances 1 and, of a half, 1/2
    assert abs(halves(signal + noise, np.repeat(np.arange(2000), 4)) - 2 / 3) < .05


def structure_of_a_wave(folder):
    doc = {**DOC, "cell": [7, 8, 9, 90, 90, 90], "q": [0, 0, .31], "symmetry": ["-x1,-x2,-x3,-x4"],
           "atoms": [{"label": "Ce", "element": "Ce", "x": [0, 0, 0], "U": .01}]}
    (folder / "wave.yaml").write_text(yaml.safe_dump(doc))
    return Project.load(folder / "wave.yaml").structure


def test_absorption_without_a_size(experiment, tmp_path):
    """The coefficient alone corrects nothing, but what it may do is said."""
    from aperiodic.scaling import run as go
    H, u, d, run, frame, _ = experiment
    I = true_intensities(H)
    write_measured(tmp_path / "raw.hkl", H, I, .1 * I, run, frame, u, d)
    said = "\n".join(go(Project.load(project(tmp_path, {"file": "raw.hkl", "mu": 20})))[2])
    assert "mu 20 1/mm, but no 'crystal'" in said and "give the size" in said
    plain = go(Project.load(project(tmp_path, {"file": "raw.hkl"})))[0]
    assert np.allclose(plain.refl.I, go(Project.load(project(
        tmp_path, {"file": "raw.hkl", "mu": 20})))[0].refl.I)
