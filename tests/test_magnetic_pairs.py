"""The magnetic part of pair distribution functions: against powder averages taken over directions of
Q one by one, sum rules, the magnetic Bragg peaks of the program, and exact limits."""
import numpy as np
import pytest
from test_pairs import check_slopes, project, refinement

from aperiodic.magnetic_pairs import _axes, _density, effective_moment
from aperiodic.pairs import InPairs, Neighbours, PairPattern
from aperiodic.project import PowderProject
from aperiodic.scattering import MAGNETIC_LENGTH, RADIAL_INTEGRALS, magnetic_form_factor


def atom(label, x, moment, ion="Mn2+", **more):
    return {"label": label, "element": ion.rstrip("+0123456789"), "ion": ion, "x": x, "U": .006,
            "moment": moment, **more}


# four moments of two ions far from their images, in an oblique cell
CLUSTER = {"name": "C", "cell": [80, 84, 88, 90, 107, 90], "symmetry": ["x,y,z,+1"],
           "atoms": [atom("A", [.1, .1, .1], [1, 2, 3]), atom("B", [.135, .1, .1], [0, -2, 1], occ=.8),
                     atom("C", [.11, .135, .09], [-2, 1, 0], "Fe3+"),
                     atom("D", [.125, .115, .145], [1, -1.4, -3.8], "Fe3+")]}
# monoclinic with a net moment, a general position and a special one, two ions
P21C = {"name": "M", "cell": [5.1, 6.2, 5.8, 90, 103, 90],
        "symmetry": ["x,y,z,+1", "-x,y+1/2,-z+1/2,-1", "-x,-y,-z,+1", "x,-y+1/2,z+1/2,-1"],
        "atoms": [atom("Mn", [.11, .23, .31], [1, 2, 3], U=[.01, .014, .008, .002, .003, -.001], occ=.9),
                  atom("Fe", [0, 0, .5], [2, -1, 1], "Fe3+"),
                  {"label": "O", "element": "O", "x": [.36, .08, .17], "U": .012}]}
FM = {"name": "F", "cell": [2.87, 2.87, 2.87, 90, 90, 90], "symmetry": ["x,y,z,+1"],
      "atoms": [atom("Fe1", [0, 0, 0], [0, 0, 2.2], "Fe2+"), atom("Fe2", [.5, .5, .5], [0, 0, 2.2], "Fe2+")]}
AFM = {"name": "G", "cell": [4.2, 4.2, 4.2, 90, 90, 90], "symmetry": ["x,y,z,+1"],
       "atoms": [atom("M1", [0, 0, 0], [0, 0, 3.0]), atom("M2", [.5, .5, .5], [0, 0, -3.0])]}
LAYERS = {**AFM, "atoms": [atom("M1", [0, 0, 0], [.3, 0, 3.0]), atom("M2", [.46, .53, .5], [0, .2, -2.5])]}
# a cycloid that does not fit the lattice
SPIRAL = {"name": "S", "cell": [3.9, 3.9, 5.0, 90, 90, 90], "symmetry": ["x1,x2,x3,x4,+1"],
          "q": [.27, 0, .13],
          "atoms": [atom("M", [0, 0, 0], [.3, .2, -.4],
                         moment_mod=[{"sin": [2, 0, 0], "cos": [0, 0, 2]}]),
                    atom("N", [.4, .5, .5], [0, .5, 0],
                         moment_mod=[{"sin": [0, 0, 1], "cos": [0, 1.5, 0]}])]}


def structure(phase):
    return PowderProject({"phases": [phase], "patterns": []}).phases[0].structure


def curve(phase, r, own=None, **settings):
    st = structure(phase)
    pat = PairPattern(r, r * 0, r * 0 + 1, "neutron", **settings)
    return pat.curve(InPairs(**(own or {})), Neighbours(st, "neutron", phase["name"]))[0]


def directions(n=60):
    """Points and weights over the sphere."""
    z, w = np.polynomial.legendre.leggauss(n)
    phi = 2 * np.pi * (np.arange(2 * n) + .5) / (2 * n)
    s = np.sqrt(1 - z**2)
    u = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)),
                  np.outer(z, np.ones(2 * n))], -1).reshape(-1, 3)
    return u, np.repeat(w, 2 * n) / (4 * n)


def test_the_powder_average():
    """Moments across Q, amplitudes of the whole cluster squared, averaged over all directions of Q."""
    st, (u, w) = structure(CLUSTER), directions(110)
    D = st.cell.direct
    unit = D / np.linalg.norm(D, axis=1)[:, None]
    q = np.arange(1, 241) * .05
    I = np.zeros(len(q))
    for k, v in enumerate(q):
        M, own = 0, 0
        for a in st.atoms:
            m = a.occ * MAGNETIC_LENGTH * magnetic_form_factor(a.ion, v / 4 / np.pi) * (a.moment @ unit)
            across = (m - (u @ m)[:, None] * u) * np.exp(-.003 * v**2)
            M = M + across * np.exp(1j * v * (u @ (a.x @ D)))[:, None]
            own += w @ (across**2).sum(1)
        I[k] = w @ (abs(M) ** 2).sum(1) - own
    r = np.arange(.3, 12, .1)
    by_hand = 2 / np.pi * np.sin(np.outer(r, q)) @ (q * I) * .05
    N, B = sum(a.occ for a in st.atoms), 0
    B = Neighbours(st, "neutron").amounts()[1]
    mine = curve(CLUSTER, r, {"para": 1e-12}, magnetic="only")
    assert mine == pytest.approx(by_hand * N / B**2, abs=4e-3 * abs(by_hand * N / B**2).max())


@pytest.mark.parametrize("kind, phase, own, mode, qmax", [
    ("total", P21C, {"xi": 9., "delta2": .4}, True, 22.), ("only", P21C, {"para": .8}, "only", None),
    ("layers", LAYERS, {"xi": 9., "xi_axial": 4., "xi_axis": [0, 0, 1]}, "normalised", None),
    ("shells", AFM, {"correlations": {3.637: -.3, 4.2: .1}}, True, 20.), ("sides", LAYERS, {"xi": 9.0, "xi_axial": 14.0, "xi_axis": [1, 0, 2], "xi_side": 6.0,
                      "xi_side_axis": [0, 1, 0]}, "normalised", None),
    ("spiral", SPIRAL, {"xi": 12.}, True, 18.)])
def test_slopes(kind, phase, own, mode, qmax, tmp_path):
    r = np.arange(1.5, 9, .05)
    free = {"sides": ["*:[abc]", "*:*.*", "*:xi*"], "layers": ["*:[abc]", "*:*.*", "*:xi*"], "shells": ["*:[abc]", "*:*.U*", "*:*.occ", "*:corr*"],
            "only": ["*:[abc]", "*:beta", "*:Mn.*", "*:Fe.*", "*:para", "*scale"]}.get(kind, ["*"])
    ref = refinement(project([phase], tmp_path, (r, r * 0), free, qmax=qmax, qdamp=.04, qbroad=.03, magnetic=mode,
                             phases={phase["name"]: {"scale": .8, **own}}), tmp_path)
    assert check_slopes(ref) > 5


@pytest.mark.parametrize("phase", [P21C, FM, AFM, SPIRAL], ids=lambda p: p["name"])
def test_the_bragg_peaks_say_the_same(phase):
    """d(r) from all the magnetic peaks, less the ordered moments of each atom with itself."""
    alone = {**phase, "atoms": [{**a, "nuclear": False} for a in phase["atoms"] if "ion" in a]}
    st, top = structure(alone), 13.0
    st.radiation = "neutron"
    size = np.ceil(top / 2 / np.pi * st.cell.lengths).astype(int) + 1
    span = [np.arange(-n, n + 1) for n in size] + [np.arange(-1, 2) if st.group.modulated else np.zeros(1, int)]
    H = np.stack(np.meshgrid(*span, indexing="ij"), -1).reshape(-1, len(span))
    q = 4 * np.pi * st.cell.stol(st.group.scattering(H))
    H, q = H[(q < top) & (q > 1e-9)], q[(q < top) & (q > 1e-9)]
    I = st.intensity(H)[0]
    r = np.arange(1, 14, .05)
    bragg = 4 * np.pi / st.cell.volume * np.sin(np.outer(r, q)) @ (I / q)
    fine = np.arange(1, 1301) * .01
    itself, whole = 0, structure(phase)
    N, B, *_ = (of := Neighbours(whole, "neutron")).amounts()
    for i, a in enumerate(whole.atoms):
        if a.magnetic:
            unit = whole.cell.direct / whole.cell.lengths[:, None]
            m2 = ((a.moment @ unit) ** 2).sum() + sum(((h @ unit) ** 2).sum() / 2 for h in a.moment_mod)
            u = a.U[0] if a.isotropic else None
            if u is None:                    # averaged over directions
                e, w = directions(12)
                t = e @ whole.cell.direct.T * whole.cell.reciprocal_lengths
                square = a.U[0] * t[:, 0]**2 + a.U[1] * t[:, 1]**2 + a.U[2] * t[:, 2]**2 + 2 * (
                    a.U[3] * t[:, 0] * t[:, 1] + a.U[4] * t[:, 0] * t[:, 2] + a.U[5] * t[:, 1] * t[:, 2])
                m = (a.moment @ unit)
                waller = np.exp(-np.outer(fine**2, square)) @ (w * (m2 - (e @ m)**2)) * 1.5 / m2
            else:
                waller = np.exp(-u * fine**2)
            itself = itself + of.count[i] * a.occ**2 * m2 * waller * magnetic_form_factor(
                a.ion, fine / 4 / np.pi) ** 2
    itself = 2 / np.pi * np.sin(np.outer(r, fine)) @ (fine * itself) * .01 * 2 / 3 * MAGNETIC_LENGTH**2
    by_hand = (bragg - itself) * N / B**2
    mine = curve(phase, r, {"para": 1e-12}, magnetic="only")
    print(phase["name"], len(phase["atoms"]), abs(mine - by_hand).max() / abs(by_hand).max())
    assert mine == pytest.approx(by_hand, abs=.01 * abs(by_hand).max())


@pytest.mark.parametrize("axes", [{}, {"xi_axial": 7, "xi_axis": [1, 2, 0]},
                                  {"xi_axial": 7, "xi_axis": [1, 2, 0], "xi_side": 13, "xi_side_axis": [0, 0, 1]}])
def test_a_net_moment_leaves_no_slope(axes):
    """What is taken away for the net moment is the mean of what the pairs give, however they fade."""
    r = np.arange(4, 30, .02)
    dense = {**FM, "cell": [1.9, 1.9, 1.9, 90, 90, 90], "atoms": [{**a, "U": .3} for a in FM["atoms"]]}
    own = {"mu_eff": {"Fe2+": 4.9}, "xi": 9.0, **axes}
    left = curve(dense, r, own, magnetic="normalised")
    given = InPairs(**own)
    m = np.array([0, 0, 2.2])
    parts = [m @ m] + [(m @ e)**2 for e in _axes(given, np.eye(3)) if e is not None]
    taken = _density(given, r, 12.0)[0] @ parts * 2 / 1.9**3 * 1.5 / 4.9**2
    assert abs(left[r > 9]).max() < 5e-3 * abs(taken).max()       # the widths of the distances leave little


def test_windows():
    """The soft ends: what a sine transform by hand gives of G(r) of the pattern without an end."""
    r, fine = np.arange(1, 9, .1), np.arange(1, 1201) * .01
    x = np.arange(.005, 60, .01)
    F = np.sin(np.outer(fine, x)) @ curve(AFM, x, {"xi": 4.0}, magnetic="only") * .01
    for window, factor in (("lorch", np.sinc(fine / 12)), ("fermi", np.tanh((12 - fine) / .8))):
        by_hand = 2 / np.pi * np.sin(np.outer(r, fine)) @ (F * factor) * .01
        mine = curve(AFM, r, {"xi": 4.0}, magnetic="only", qmax=12.0, window=window, window_width=.4)
        assert mine == pytest.approx(by_hand, abs=2e-3 * abs(by_hand).max())


def test_form_factors_of_ions_with_orbital_moments():
    """L and S along each other let the moment reach further out in Q, in rare earths and, with g > 2, in
    3d ions: the share of <j2> is L/(L + 2S), 0.6 for Ho3+ (L = 6, S = 2), 0.2/2.2 for S = 1, L = 0.2."""
    for ion, g, share in ("Ho3", 1.25, .6), ("Ni2", 2.2, .2 / 2.2), ("U4", .8, 1.5):
        c = RADIAL_INTEGRALS[ion][1]
        s = np.array([.1, .3])
        j2 = s**2 * (sum(c[k] * np.exp(-c[k + 1] * s**2) for k in (0, 2, 4, 6)) + c[8])
        assert magnetic_form_factor(ion, s, g) - magnetic_form_factor(ion, s) == pytest.approx(share * j2)
