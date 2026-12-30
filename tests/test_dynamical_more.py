"""Dynamical electron diffraction with absorption, Bethe potentials, commensurate and composite
crystals and magnetic moments. The references are averages over trembling atoms, a multislice
calculation, the ordinary crystals that the structures are, and finite differences."""
from dataclasses import replace

import numpy as np
import pytest
from test_commensurate import mixed
from test_composite import SKEW, SWAP, crystal
from test_composite import document as composite
from test_dynamical import ATOMS, CELL, UB, WAVE, document, experiment, factors, frame, refinement

from aperiodic.commensurate import superstructure
from aperiodic.data import Reflections
from aperiodic.dynamical import DynamicalRefinement, Experiment, centred, mass_ratio
from aperiodic.project import structure_from
from aperiodic.scattering import (MAGNETIC_LENGTH, _far_electron_factor, absorptive_factor,
                                  scattering_factor)


def slopes(r, names, rel=1e-5):
    """The derivatives of a refinement against finite differences."""
    I, J = r.calculate(True)
    assert np.allclose(I, r.calculate()[0], rtol=1e-8)
    p, every = np.array(r.get()), r.names
    for name in names:
        k, step = every.index(name), 1e-2 if name == "thickness" else 1e-5
        values = []
        for sign in (1, -1):
            shifted = p.copy()
            shifted[k] += sign * step
            r.set(shifted)
            values.append(r.calculate()[0])
        r.set(p)
        difference = (values[0] - values[1]) / (2 * step)
        assert abs(difference).max() > 0
        assert abs(J[:, k] - difference).max() < rel * abs(difference).max(), name


# Absorption ------------------------------------------------------------------------------
@pytest.mark.parametrize("element, U", [("Ga", .01), ("O", .03)])
def test_absorption_is_the_variance_of_the_phase(element, U):
    """The phase that one atom gives the wave, f(g) in the plane, seen in 4000 places."""
    side, n = 8.0, 256                                       # Angstrom, points
    k = np.fft.fftfreq(n, side / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    f = _far_electron_factor(element, np.hypot(kx, ky) / 2)
    places = np.random.default_rng(3).normal(0, np.sqrt(U), (4000, 2))
    mean = square = 0
    for x, y in np.concatenate([places, -places]):
        phase = np.fft.fft2(f * np.exp(-2j * np.pi * (kx * x + ky * y))).real / side**2
        mean, square = mean + phase / 8000, square + phase**2 / 8000
    got = np.fft.ifft2((square - mean**2) / 2).real * side**2
    pick = (0, 0, 0, 0), (0, 4, 8, 14)
    g = np.hypot(kx, ky)[pick]
    want = absorptive_factor(element, g / 2, U)[0] * np.exp(-2 * np.pi**2 * U * g**2)
    assert np.allclose(got[pick], want, atol=.02 * want[0])


def test_multislice_with_absorption():
    doc = document("P 1")
    st = structure_from(doc)
    e = Experiment(np.diag(1 / np.array(CELL[:3])), {1: [0, 0, 1, 1e-6]}, resolution=1.45,
                   excitation=.026, steps=1)
    want = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [2, -1, 0], [0, 2, 0]]
    f = frame(e, st, want)
    flat = f.differences[:, 2] == 0
    H = np.column_stack([f.differences, 0 * flat])
    weight = mass_ratio(WAVE) * WAVE * 20                    # twenty times too much of it
    F, A = factors(st, f) * flat, st.structure_factors(H, absorption=True)[0] * flat * weight
    N, T, slices = 32, 180.0, 600
    x, y = np.meshgrid(np.arange(N) / N, np.arange(N) / N, indexing="ij")
    k = np.fft.fftfreq(N, 1 / N)
    g2 = (k[:, None] / CELL[0]) ** 2 + (k[None] / CELL[1]) ** 2
    V, fading = np.zeros((N, N)), np.zeros((N, N))
    for _, element, at, u in ATOMS:
        for h in range(-15, 16):
            for l in range(-18, 19):
                q2 = (h / CELL[0]) ** 2 + (l / CELL[1]) ** 2
                if q2 <= 2.9**2:
                    wave = np.exp(-2 * np.pi**2 * u * q2) * np.cos(
                        2 * np.pi * (h * (x - at[0]) + l * (y - at[1])))
                    s = np.array([np.sqrt(q2) / 2])
                    V += scattering_factor(element, s, "electron").real * wave
                    fading += absorptive_factor(element, s, u)[0] * wave * weight
    push = np.exp(mass_ratio(WAVE) * WAVE / st.cell.volume * (1j * V - fading) * T / slices)
    half = np.exp(-1j * np.pi * WAVE * g2 * T / slices / 2) * (g2 <= 1.45**2)
    psi = np.fft.fft2(np.ones((N, N))) / N**2
    for _ in range(slices):
        psi = np.fft.fft2(np.fft.ifft2(psi * half) * push) * half
    expected = np.array([abs(psi[h, l]) ** 2 for h, l, _ in want])
    I = f.at(F, [T], A)[0]
    assert abs(I - expected).max() < 2e-3 * expected.max()
    assert abs(f.at(F, [T])[0] - expected).max() > .3 * expected.max()


@pytest.mark.parametrize("shape", ["plate", "wedge", "cylinder"])
def test_derivatives_with_absorption(shape):
    doc = document()
    doc["atoms"][1]["U"] = [.01, .012, .009, .001, -.002, .003]
    r = refinement(Experiment(**experiment(2, shape=shape, absorption=20)), doc)
    slopes(r, ["Ti1.x", "O2.z", "O2.Uiso", "O1.U11", "O1.U23", "Ti1.occ", "thickness"])


# Bethe potentials ------------------------------------------------------------------------
def test_bethe_potentials_replace_the_weak_beams():
    settings = dict(resolution=1.2, excitation=.03)
    full = refinement(Experiment(**experiment(2, **settings)))
    less = refinement(Experiment(**experiment(2, **settings, bethe=[.15, .02, .01])))
    I, J = full.calculate()[0], less.calculate()[0]
    error = abs(J - I).sum() / I.sum()
    dropped = refinement(Experiment(**experiment(2, **settings, bethe=[.15, .15, .01])))
    assert error < .01 and abs(dropped.calculate()[0] - I).sum() / I.sum() > error
    _, f = less.parts[1, 0]
    F = less._factors((1, 0), less._structure_factors()[0])[0]
    count = [len(strong) for strong, *_ in f.waves(F)]
    assert max(count) < .7 * len(f.H)


@pytest.mark.parametrize("absorption", [0, 20])
def test_derivatives_with_bethe_potentials(absorption):
    e = Experiment(**experiment(2, resolution=1.0, excitation=.02, absorption=absorption,
                                bethe=[.15, .02, .01]))
    r = refinement(e, turns={1: [.05, -.1]}, mosaicity=.1)
    for _, f in r.parts.values():                      # the choice of beams must not jump
        M = f._strong_and_weak(f.strength * r._factors((f.number, 0), r._structure_factors()[0])[0]
                               .conj()[f.back])
        f._strong_and_weak = lambda _, kept=M: kept
    slopes(r, ["Ti1.x", "O2.z", "O2.Uiso", "Ti1.occ", "thickness", "turn1a", "turn1b"], 1e-4)


@pytest.mark.parametrize("change, message", [
    ({"bethe": [.1, .2, .01]}, "limits for strong"), ({"bethe": [.3, .1, 0]}, "limits for strong"),
    ({"absorption": -1}, "'absorption' is"), ({"bethe": [.3, .1, .1, .1]}, "limits for strong")])
def test_wrong_settings(change, message):
    with pytest.raises(ValueError, match=message):
        Experiment(**experiment(1, **change))
    assert Experiment(**experiment(1, bethe=True)).bethe == (.3, .05, .01)
    assert Experiment(**experiment(1, absorption=True)).absorption == 1


# Commensurate, composite and magnetic crystals -----------------------------------------------
def as_supercell(st, plain, M, H, orientation, thickness=200.0, **settings):
    """The intensities of the spots H for the structure and for the ordinary crystal it is, whose
    cell has the rows M in units of the basic one."""
    frames = {1: np.array([.05, 0, 1, 1.2]), 2: np.array([.4, .1, 1, .8])}
    settings = {"resolution": .55, "steps": 3, "excitation": .03, **settings}
    e = Experiment(orientation, frames, **settings)
    turn = np.linalg.inv(M)
    big = Experiment(orientation @ turn, {k: [*(turn.T @ v[:3]), v[3]] for k, v in frames.items()},
                     **{**settings, "satellites": None})
    G = np.column_stack([orientation, orientation @ st.q])
    rows = np.concatenate([np.column_stack([H, np.full(len(H), k)]) for k in frames])
    rows = rows[e.usable(rows[:, :4], rows[:, 4], WAVE, G) & rows[:, :4].any(axis=1)]
    K = np.round(st.group.scattering(rows[:, :4]) @ np.transpose(M)).astype(int)
    n, out = len(rows), []
    for structure, setting, h in ((st, e, rows[:, :4]), (plain, big, K)):
        data = Reflections.make(h, np.ones(n), np.full(n, .01), rows[:, 4])
        out.append(DynamicalRefinement(structure, data, setting, thickness, {1: 1.0, 2: 1.0}))
    assert all(len(r.data) == n for r in out)
    assert [len(f.H) for _, f in out[0].parts.values()] == [len(f.H) for _, f in
                                                           out[1].parts.values()]
    return out


@pytest.mark.parametrize("magnetic, absorption", [(False, 0), (False, 1), (True, 0)])
def test_a_commensurate_crystal_is_its_supercell(magnetic, absorption):
    st = mixed(q=(1 / 3, 0, .5), radiation="electron", magnetic=magnetic)
    st.wavelength = WAVE
    if absorption:                             # it takes the mean U of an atom that is modulated
        for a in st.atoms:
            a.U_mod[:] = 0
    plain = superstructure(st)
    n = np.arange(-2, 3)
    H = np.stack(np.meshgrid(n, n, n, np.arange(-2, 4), indexing="ij"), -1).reshape(-1, 4)
    H = H[centred(st.group, H)]
    a, b = as_supercell(st, plain, st.group.supercell, H, UB_of(st), satellites=3,
                        absorption=absorption)
    I, J = a.calculate()[0], b.calculate()[0]
    assert np.allclose(I, J, atol=1e-7 * I.max()) and (a.data.H[:, 3] != 0).any()
    if magnetic:
        for structure in (st, plain):
            for atom in structure.atoms:
                if atom.magnetic:
                    atom.moment *= -1
                    atom.moment_mod *= -1
        change = a.calculate()[0] - I
        assert np.allclose(change, b.calculate()[0] - J, atol=1e-7 * I.max())
        assert 1e-5 * I.max() < abs(change).max() < .1 * I.max()
    slopes(a, ["Fe1.x", "S1.zs1", "O1.occc1"] + ["Fe1.mz", "Fe1.mxs1"] * magnetic,
           1e-3 if magnetic else 1e-4)


def UB_of(st):
    from test_dynamical import turned
    return turned([1, 2, .5], 33) @ st.cell.reciprocal.T


@pytest.mark.parametrize("W", [SWAP, SKEW])
def test_a_composite_is_the_sum_of_its_atoms(W):
    doc = {**composite(W), "commensurate": {"t0": .03}, "radiation": "electron",
           "wavelength": WAVE}
    st = structure_from(doc)
    N = st.group.period
    atoms = [{"label": f"{a['label']}{i}_{j}", "element": a["element"], "U": a["U"], "occ": float(o),
              "x": (x / [1, 1, N]).tolist()} for i, (a, occ, X) in enumerate(crystal(doc, .03))
             for j, (o, x) in enumerate(zip(occ, X))]
    plain = structure_from({"cell": [*doc["cell"][:2], N * doc["cell"][2], 90, 90, 90],
                            "symmetry": ["x,y,z"], "radiation": "electron", "wavelength": WAVE,
                            "atoms": atoms})
    n = np.arange(-2, 3)
    H = np.stack(np.meshgrid(n, n, n, np.arange(-6, 7), indexing="ij"), -1).reshape(-1, 4)
    H = H[centred(st.group, H)]
    a, b = as_supercell(st, plain, np.diag([1, 1, N]), H, UB_of(st), satellites=N // 2)
    I, J = a.calculate()[0], b.calculate()[0]
    assert np.allclose(I, J, atol=1e-3 * I.max()) and I.max() > .001
    # with few satellites the beams of the second subsystem are there all the same
    e = replace(a.experiment, satellites=1)
    keep = abs(a.data.H[:, 3]) <= 1
    st = structure_from({k: v for k, v in doc.items() if k != "commensurate"})
    few = DynamicalRefinement(st, a.data[keep], e, 200.0, {1: 1.0, 2: 1.0})
    found = {tuple(h) for _, f in few.parts.values() for h in f.H.tolist()}
    own = np.array(sorted(found)) @ np.round(np.linalg.inv(W)).astype(int)
    assert set(np.unique(np.minimum(abs(np.array(sorted(found))[:, 3]), abs(own[:, 3])))) == {0, 1}
    assert abs(np.array(sorted(found))[:, 3]).max() > 1


def test_the_phase_of_a_moment():
    """The vector potential of a dipole whose magnetisation is a Gaussian, from its field in real
    space: m x r / r^3, summed along the beam, times what lies within the radius."""
    doc = document("P 1", atoms=[{"label": "Fe", "element": "Fe", "x": [0, 0, 0], "U": 0.0,
                                  "ion": "Fe3", "moment": [1.2, -.7, .4]}])
    st = structure_from(doc)
    e = Experiment(np.diag(1 / np.array(CELL[:3])), {1: [0, 0, 1, .1]}, steps=1)
    g = np.array([[1, 0, 0], [0, 1, 0], [2, -1, 0]]) / CELL[:3]
    m, sigma = np.array([1.2, -.7, .4]), .4
    size = np.linalg.norm(g, axis=1)
    form = np.exp(-2 * np.pi**2 * sigma**2 * size**2)
    along = m - (g / size[:, None]) * (g @ m / size)[:, None]            # what the structure gives
    F = 1j * (DynamicalRefinement._along(st, g, e.orientation, e.axis(1))
              * along * MAGNETIC_LENGTH).sum(1) * form
    # SI: the electron flies against the direction to the source, z
    charge, hbar, mu0, bohr = 1.602177e-19, 1.054572e-34, 4e-7 * np.pi, 9.274010e-24
    step = .04
    x = (np.arange(-3000, 3000) + .5) * step
    r2 = x[:, None] ** 2 + x[None] ** 2
    # the sum over z of (m x r)_z / r^3 is 2 (m x r)_z / r^2
    Az = mu0 / (4 * np.pi) * bohr * 2 * (m[0] * x[None] - m[1] * x[:, None]) / r2 \
        * (1 - np.exp(-r2 / (2 * sigma**2))) * np.exp(-r2 / 2 / 25**2) * 1e10
    phase = charge / hbar * Az                                           # -e A.v, v along -z
    for h, f in zip(g, F):
        a, b = np.exp(2j * np.pi * h[0] * x), np.exp(2j * np.pi * h[1] * x)
        expected = a @ phase @ b * step**2 / (mass_ratio(WAVE) * WAVE)
        assert f == pytest.approx(expected, rel=.01)


def test_absorption_of_an_atom_that_moves_much():
    """Its factor times the Debye-Waller factor stays a smooth, small quantity at every angle."""
    stol = np.linspace(0, 2, 41)
    value, slope = absorptive_factor("C", stol, .3)
    fade = np.exp(-8 * np.pi**2 * .3 * stol**2)
    assert (abs(value * fade) <= value[0] * (1 + 1e-9)).all()
    up, down = (absorptive_factor("C", stol, .3 + d)[0] for d in (1e-5, -1e-5))
    assert np.allclose(slope * fade, (up - down) / 2e-5 * fade, atol=1e-6)
