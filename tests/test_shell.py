"""Atoms on a shell against molecules that are written out and turned about."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y

from aperiodic import shell
from aperiodic.__main__ import main
from aperiodic.export import contents
from aperiodic.pairs import Neighbours
from aperiodic.project import Project, dump, structure_from
from aperiodic.structure import Atom

CUBIC = {"cell": [5.9, 5.9, 5.9, 90, 90, 90], "symmetry": "I m -3 m", "radiation": "neutron"}


def directions(n, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def sphere(n):
    """Points on a sphere and the share of it that belongs to each."""
    z, w = np.polynomial.legendre.leggauss(n)
    phi, r = np.arange(2 * n) * np.pi / n, np.sqrt(1 - z**2)[:, None]
    v = np.stack([r * np.cos(phi), r * np.sin(phi), z[:, None] + 0 * phi], axis=-1)
    return v.reshape(-1, 3), np.repeat(w / 4 / n, 2 * n)


def atom(**more):
    return Atom("F", "F", [0, 0, 0], shell={"atoms": 6, "radius": 1.56, **more}).shell


def test_harmonics_are_those_of_scipy():
    v = directions(50)
    y = shell.harmonics(v, 12)
    theta, phi = np.arccos(v[:, 2]), np.arctan2(v[:, 1], v[:, 0])
    for k, (l, m, sign) in enumerate(shell.moments(12)):
        Y = sph_harm_y(l, m, theta, phi) * (-1) ** m * np.sqrt(4 * np.pi) \
            * (np.sqrt(2) if m else 1)
        assert np.allclose(y[:, k], Y.imag if sign == "-" else Y.real, atol=1e-11)


def test_factor_is_the_sum_over_the_atoms_on_the_sphere():
    """Against the density laid out in many small pieces, and the slopes against differences."""
    rng = np.random.default_rng(2)
    s = atom(lmax=7)
    s.set([1.56, *rng.normal(0, .1, 63)])
    v, share = sphere(40)
    amount = 6 * s.density(v) * share
    q = np.vstack([directions(30) * rng.uniform(0, 1.6, (30, 1)), np.zeros((1, 3))])
    f, slopes = s.factor(q, True)
    assert np.allclose(f, np.exp(2j * np.pi * 1.56 * q @ v.T) @ amount, atol=1e-10)
    p = s.get()
    for k in (0, 1, 3, 20, 60):
        ends = []
        for sign in (1, -1):
            s.set(p + sign * 1e-5 * np.eye(len(p))[k])
            ends.append(s.factor(q)[0])
        assert np.allclose((ends[0] - ends[1]) / 2e-5, slopes[:, k], atol=1e-7)


def test_a_molecule_that_rocks():
    """SF6 turned about by random small angles: its F make the shell, and the harmonics of their
    density give its scattering."""
    turn = Rotation.random(2000, 3).as_rotvec()
    turn = Rotation.from_rotvec(.35 * turn / np.pi).as_matrix()
    v = (turn @ np.vstack([np.eye(3), -np.eye(3)]).T).transpose(0, 2, 1).reshape(-1, 3)
    s = atom(lmax=12)
    s.K = shell.harmonics(v, 12).mean(0)
    q = directions(40) * np.linspace(.05, .9, 40)[:, None]
    exact = 6 * np.exp(2j * np.pi * 1.56 * q @ v.T).mean(1)
    assert abs(s.factor(q)[0] - exact).max() < .03
    assert abs(atom().factor(q)[0] - exact).max() > 1


@pytest.mark.parametrize("improper", [1, -1])
def test_turned_harmonics(improper):
    s, rng = atom(lmax=6), np.random.default_rng(3)
    s.K = rng.normal(0, .2, 48)
    R = improper * Rotation.random(random_state=5).as_matrix()
    v = directions(20)
    before = s.density(v)
    s.set(s.image(s.get(), R))
    assert np.allclose(s.density(v @ R.T), before)


def structure(radiation="neutron", symmetry="I m -3 m", x=(0, 0, 0), lmax=8, K=None):
    return structure_from({**CUBIC, "symmetry": symmetry, "radiation": radiation,
                           "wavelength": .71, "atoms": [
        {"label": "S", "element": "S", "x": [.02, .03, .01] if any(x) else [0, 0, 0], "U": .03},
        {"label": "F", "element": "F", "x": list(x), "U": .04,
         "shell": {"atoms": 6, "radius": 1.56, "lmax": lmax, "K": K or {}}}]})


def test_the_site_leaves_what_its_symmetry_allows():
    """One cubic harmonic each for l = 4, 6 and 8, and that of l = 4 is x^4 + y^4 + z^4 - 3/5."""
    st = structure()
    free = np.eye(len(st.atoms[1].names)) - st.site_projector(1)
    k = [st.atoms[1].names.index("K1_0")]
    assert np.linalg.matrix_rank(np.eye(80) - free[k[0]:, k[0]:], tol=1e-8) == 3
    st = structure(K={"4_0": .5})
    v = directions(9)
    d = st.atoms[1].shell.density(v) - 1
    cubic = (v**4).sum(1) - .6
    assert np.allclose(d / cubic, d[0] / cubic[0])


@pytest.mark.parametrize("radiation", ["neutron", "xray"])
def test_crystal_against_atoms_written_out(radiation):
    """A shell in a low-symmetry cell with an inversion between the molecules, against atoms on a
    grid of points; and all derivatives."""
    rng = np.random.default_rng(4)
    K = {f"{l}_{m}{s}".strip(): rng.normal(0, .15) for l, m, s in shell.moments(4)}
    doc = {"cell": [7, 8, 9, 90, 105, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
           "radiation": radiation, "wavelength": 1.54, "atoms": [
               {"label": "F", "element": "Cl", "x": [.21, .13, .32], "U": [
                   .02, .03, .025, .001, .002, -.003], "occ": .9,
                "shell": {"atoms": 6, "radius": 1.2, "K": K}}]}
    st = structure_from(doc)
    v, share = sphere(12)
    weight = 6 * share * st.atoms[0].shell.density(v)
    x = np.array([.21, .13, .32]) + 1.2 * v @ np.linalg.inv(st.cell.direct)
    many = structure_from({**doc, "atoms": [
        {**{k: a for k, a in doc["atoms"][0].items() if k != "shell"}, "label": f"F{k}",
         "x": x[k].tolist(), "occ": .9 * weight[k]} for k in range(len(v))]})
    H = np.array([(h, k, l) for h in range(-3, 4) for k in range(3) for l in range(4)])[1:]
    H = np.pad(H, ((0, 0), (0, 4 - H.shape[1])))
    F = st.structure_factors(H)[0]
    assert np.allclose(F, many.structure_factors(H)[0], atol=1e-6 * abs(F).max())
    I, slopes = st.intensity(H, True)
    p = st.atoms[0].get()
    for k in range(len(p)):
        ends = []
        for sign in (1, -1):
            st.atoms[0].set(p + sign * 1e-6 * np.eye(len(p))[k])
            ends.append(st.intensity(H)[0])
        assert np.allclose((ends[0] - ends[1]) / 2e-6, slopes[:, k],
                           atol=1e-5 * abs(slopes[:, k]).max() + 1e-5)


def test_refined_from_intensities(tmp_path, capsys):
    """Values that made the intensities come back, through a project, its file and its CIF."""
    st = structure(K={"4_0": .8, "6_0": -.3})
    H = np.array([(h, k, l, 0) for h in range(9) for k in range(h + 1) for l in range(k + 1)
                  if (h + k + l) % 2 == 0])[1:]
    I = st.intensity(H)[0]
    (tmp_path / "d.hkl").write_text("".join(
        f"{h} {k} {l} {v:.6f} {.01 * v + .001:.6f}\n" for (h, k, l, _), v in zip(H, I)))
    start = {**CUBIC, "title": "t", "atoms": [
        {"label": "S", "element": "S", "x": [0, 0, 0], "U": .035},
        {"label": "F", "element": "F", "x": [0, 0, 0], "U": .05,
         "shell": {"atoms": 6, "radius": 1.5, "lmax": 6}}],
        "data": {"file": "d.hkl", "format": "hkl"},
        "refine": {"cycles": 30, "fix": ["S.occ", "F.occ"]}}
    dump(start, tmp_path / "j.yaml")
    main(["refine", str(tmp_path / "j.yaml"), "-o", str(tmp_path / "out")])
    assert "6 atoms on a shell of 1.56" in capsys.readouterr().out
    a, b = Project.load(tmp_path / "out.yaml").structure.atoms[1], st.atoms[1]
    assert a.shell.radius == pytest.approx(1.56, abs=1e-4) and a.U[0] == pytest.approx(.04, abs=1e-4)
    assert np.allclose(a.shell.K, b.shell.K[:len(a.shell.K)], atol=1e-3)
    # the CIF of the refinement carries the shell in tags of its own
    from aperiodic.cif import convert
    doc = convert(tmp_path / "out.cif")[0]
    again = structure_from({k: doc[k] for k in ("cell", "symmetry", "atoms", "radiation")
                            if k in doc}).atoms[1].shell
    assert again.radius == pytest.approx(a.shell.radius, abs=1e-3) and again.lmax == 6
    assert np.allclose(again.K, a.shell.K, atol=2e-3)


def test_contents_count_all_atoms():
    st = structure()
    assert contents(st) == {"F": 12.0, "S": 2.0}
    with pytest.raises(ValueError, match="knows no shells"):
        Neighbours(st, "neutron")


@pytest.mark.parametrize("bad", [{"atoms": 0}, {"radius": -1}, {"lmax": 17}, {"K": {"0_0": 1}},
                                 {"K": {"x": 1}}, {"K": {"4_0": 1}, "lmax": 2}])
def test_refused(bad):
    with pytest.raises(ValueError, match="F, shell"):
        atom(**bad)
