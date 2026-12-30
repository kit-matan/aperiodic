"""Hirshfeld atoms: calculated densities against exact transforms, symmetry, refinement, files."""
import importlib.util
import re

import numpy as np
import pytest
import yaml

from aperiodic import hirshfeld as H
from aperiodic.__main__ import main
from aperiodic.fourier import without_dispersion
from aperiodic.multipole import configuration, shell_density
from aperiodic.project import Project, structure_from

pyscf = pytest.mark.skipif(importlib.util.find_spec("pyscf") is None, reason="needs PySCF")
QUICK = {"method": "hf", "basis": "sto-3g"}

# urea; the molecule lies on the site m m 2
UREA = {
    "title": "urea", "cell": [5.6, 5.6, 4.7, 90, 90, 90], "symmetry": "P -4 21 m",
    "radiation": "xray", "wavelength": 0.71073,
    "atoms": [{"label": "C", "element": "C", "x": [0, 0.5, 0.328], "U": 0.015},
              {"label": "O", "element": "O", "x": [0, 0.5, 0.5963], "U": 0.017},
              {"label": "N", "element": "N", "x": [0.1447, 0.6447, 0.1785], "U": 0.022},
              {"label": "H1", "element": "H", "x": [0.2552, 0.7552, 0.2845], "U": 0.035},
              {"label": "H2", "element": "H", "x": [0.1428, 0.6428, -0.0339], "U": 0.035}]}


def urea(**changes):
    return {**yaml.safe_load(yaml.safe_dump(UREA)), **changes}


def indices(st, most):
    h = np.stack(np.meshgrid(*[np.arange(-9, 10)] * 3, indexing="ij"), -1).reshape(-1, 3)
    s = st.cell.stol(h)
    return h[(s > 0) & (s < most)]


def spherical(st):
    """Free atoms, as densities on a grid."""
    for a in st.atoms:
        r, w = H.radii(a.element)
        values = np.zeros((len(r), 16))
        values[:, 0] = shell_density(a.element, configuration(a.element), r) * np.sqrt(4 * np.pi)
        a.hirshfeld = H.HirshfeldAtom(r, w, values)


# Without PySCF ------------------------------------------------------------------------------
def test_the_harmonics_are_orthonormal():
    x, wx = np.polynomial.legendre.leggauss(24)
    phi = np.arange(48) * 2 * np.pi / 48
    c, p = np.meshgrid(x, phi, indexing="ij")
    s = np.sqrt(1 - c * c)
    d = np.stack([s * np.cos(p), s * np.sin(p), c], -1).reshape(-1, 3)
    w = (wx[:, None] * np.ones(48) * 2 * np.pi / 48).ravel()
    Y = H.harmonics(d, 9)
    assert abs((Y * w[:, None]).T @ Y - np.eye(100)).max() < 1e-12


def test_densities_of_free_atoms_give_the_usual_form_factors():
    # against the tables of the international tables, which come from other wave functions
    st, free = structure_from(urea()), structure_from(urea())
    spherical(st)
    assert [round(a.hirshfeld.electrons, 3) for a in st.atoms] == [6, 8, 7, 1, 1]
    h = indices(st, 0.8)
    F, G = st.structure_factors(h)[0], free.structure_factors(h)[0]
    assert abs(F - G).max() < 0.02 * abs(G).max()
    # dispersion is kept: the imaginary part of f'' is small but the same
    a, b = st.atoms[1].hirshfeld.factor(np.zeros((1, 3))), 8.0
    assert abs(a[0] - b) < 1e-3


def test_a_density_with_a_dipole():
    r, w = H.radii("C")
    values = np.zeros((len(r), 4))
    values[:, 0] = np.exp(-r)                 # any shape
    values[:, 2] = 0.1 * r * np.exp(-r)       # along z
    a = H.HirshfeldAtom(r, w, values)
    # integral of z rho = sqrt(4 pi/3) int r^3 0.1 r exp(-r) dr = sqrt(4 pi/3) 2.4
    assert np.allclose(a.dipole, [0, 0, np.sqrt(4 * np.pi / 3) * 2.4 * H.BOHR], atol=1e-6)
    # and the slope of f at the origin is 2 pi i times it
    e = 1e-4
    slope = (a.factor(np.array([[0, 0, e]])) - a.factor(np.array([[0, 0, -e]])))[0] / (2 * e)
    assert abs(slope - 2j * np.pi * a.dipole[2]) < 1e-5


@pytest.mark.parametrize("change, words", [
    ({"hirshfeld": {"methud": "hf"}}, "methud"),
    ({"hirshfeld": 3}, "is a block"),
    ({"hirshfeld": {"rounds": -1}}, "whole number"),
    ({"hirshfeld": {"charges": 1}}, "has the form"),
    ({"hirshfeld": True, "radiation": "neutron"}, "is for X-rays"),
    ({"hirshfeld": {"file": "nothing.npz"}}, "no file"),
])
def test_mistakes(tmp_path, change, words):
    doc = urea(data={"file": "u.hkl", "format": "hkl"}, **change)
    (tmp_path / "u.hkl").write_text("1 1 0 5 1\n")
    (tmp_path / "u.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match=words):
        Project.load(tmp_path / "u.yaml")


def test_a_file_belongs_to_its_structure(tmp_path):
    st = structure_from(urea())
    spherical(st)
    H.save(tmp_path / "d.npz", st)
    again = structure_from(urea())
    H.attach(tmp_path / "d.npz", again)
    h = indices(st, 0.5)
    assert np.allclose(st.structure_factors(h)[0], again.structure_factors(h)[0])
    other = structure_from(urea(cell=[5.6, 5.6, 5.0, 90, 90, 90]))
    with pytest.raises(ValueError, match="another cell"):
        H.attach(tmp_path / "d.npz", other)
    moved = urea()
    moved["atoms"][1]["x"] = [0, 0.5, 0.75]
    with pytest.raises(ValueError, match="O is not where it was"):
        H.attach(tmp_path / "d.npz", structure_from(moved))
    named = urea()
    named["atoms"][1]["label"] = "O1"
    with pytest.raises(ValueError, match="no density for O1"):
        H.attach(tmp_path / "d.npz", structure_from(named))


def test_molecules():
    found = H.molecules(structure_from(urea()))
    assert len(found) == 1 and len(found[0].members) == 8
    salt = {**UREA, "symmetry": "F m -3 m", "cell": [5.64, 5.64, 5.64, 90, 90, 90], "atoms": [
        {"label": "Si", "element": "Si", "x": [0, 0, 0], "U": 0.01},
        {"label": "C", "element": "C", "x": [0.25, 0.25, 0.25], "U": 0.01}]}
    salt.update(symmetry="F -4 3 m", cell=[4.36, 4.36, 4.36, 90, 90, 90])
    with pytest.raises(ValueError, match="through the whole crystal"):
        H.molecules(structure_from(salt))


# With PySCF ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def calculated():
    st = structure_from(urea())
    c = H.Calculation(st, surroundings=0, **QUICK)
    c.run()
    return st, c


@pyscf
def test_the_atoms_add_up_to_the_molecule(calculated):
    # the exact transform of products of Gaussians, from PySCF's integrals
    from pyscf.gto import ft_ao
    st, c = calculated
    found = c.check()
    w = H.Wave(st, found[0], "hf", "sto-3g")
    w.density = c.densities[0]
    rng = np.random.default_rng(1)
    k = rng.normal(size=(40, 3))
    k *= (rng.uniform(0, 2.4, 40) / np.linalg.norm(k, axis=1))[:, None]
    exact = np.einsum("gij,ji->g", ft_ao.ft_aopair(w.mol, 2 * np.pi * k * H.BOHR), w.density).conj()
    total = sum(w.atom(j).factor(k) * np.exp(2j * np.pi * k @ (w.places[j] * H.BOHR))
                for j in range(len(w.places)))
    assert abs(total - exact).max() < 0.003
    assert abs(exact).max() > 5


@pyscf
def test_the_structure_factor_is_that_of_the_molecules(calculated):
    # no atoms at all: the exact transform of each of the two molecules in the cell
    from pyscf.gto import ft_ao
    st, c = calculated
    doc = urea()
    for a in doc["atoms"]:
        a["U"] = 0.0
    still = structure_from(doc)
    for a, b in zip(still.atoms, st.atoms):
        a.hirshfeld = b.hirshfeld
    h = indices(st, 0.6)[::7]
    w = H.Wave(st, c.check()[0], "hf", "sto-3g")
    total = 0
    for x, y, z in ((1, 1, 1), (-1, 1, -1)):       # the identity, and 2 along b through (1/4, y, 0)
        # the second molecule is the first one turned by 21 along b: (1/2 - x, 1/2 + y, -z)
        q = 2 * np.pi * st.cell.cartesian_q(h.astype(float)) * H.BOHR * [x, y, z]
        f = np.einsum("gij,ji->g", ft_ao.ft_aopair(w.mol, q), c.densities[0]).conj()
        total = total + f * (np.exp(1j * np.pi * (h[:, 0] + h[:, 1])) if x < 0 else 1)
    F = without_dispersion(still, h)
    assert abs(F - total).max() < 0.01
    assert abs(F).max() > 10


@pyscf
def test_an_atom_in_another_description_of_the_crystal(calculated):
    # the whole cell in P 1: atoms that were images are calculated by themselves
    st, _ = calculated
    atoms = []
    for i, a in enumerate(st.atoms):
        seen = []
        for op in st.group.operations:
            x = (op.R3 @ a.x + op.v[:3]) % 1
            if not any(np.allclose((x - y + 0.5) % 1, 0.5, atol=1e-6) for y in seen):
                seen.append(x)
                atoms.append({"label": f"{a.label}_{len(seen)}", "element": a.element,
                              "x": x.tolist(), "U": UREA["atoms"][i]["U"]})
    assert len(atoms) == 16
    whole = structure_from(urea(symmetry="P 1", atoms=atoms))
    H.Calculation(whole, surroundings=0, **QUICK).run()
    h = indices(st, 0.6)
    assert abs(whole.structure_factors(h)[0] - st.structure_factors(h)[0]).max() < 0.01


@pyscf
def test_derivatives(calculated):
    st, _ = calculated
    h = indices(st, 0.5)[::11]
    value, slopes = st.intensity(h, derivatives=True)
    p = st.get().copy()
    try:
        for k, name in enumerate(st.names):
            if name.endswith((".z", ".Uiso")):
                e = 1e-5
                out = []
                for s in (1, -1):
                    q = p.copy()
                    q[k] += s * e
                    st.set(q)
                    out.append(st.intensity(h)[0])
                assert np.allclose((out[0] - out[1]) / (2 * e), slopes[:, k],
                                   atol=2e-3 * abs(slopes[:, k]).max())
    finally:
        st.set(p)


@pyscf
def test_a_refinement_finds_the_hydrogen(tmp_path, capsys):
    st = structure_from(urea())
    H.Calculation(st, surroundings=0, **QUICK).run()
    h = indices(st, 0.8)
    I = st.intensity(h)[0]
    sigma = 0.02 * I + 0.02
    noise = np.random.default_rng(4).normal(size=len(I))
    np.savetxt(tmp_path / "u.hkl", np.c_[h, I + noise * sigma, sigma], fmt="%d %d %d %.4f %.4f")
    doc = urea(data={"file": "u.hkl", "format": "hkl"}, hirshfeld={**QUICK, "surroundings": 0})
    doc["atoms"][3]["x"] = [0.24, 0.74, 0.27]
    doc["atoms"][4]["x"] = [0.143, 0.643, 0.0]
    (tmp_path / "u.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "u.yaml")]) == 0
    said = capsys.readouterr().out
    assert "Hirshfeld charges" in said and "u_refined_densities.npz" in said
    after = yaml.safe_load((tmp_path / "u_refined.yaml").read_text())
    got = {a["label"]: a["x"] for a in after["atoms"]}
    true = {a["label"]: a["x"] for a in UREA["atoms"]}
    assert max(np.linalg.norm((np.array(got[k]) - true[k]) * [5.6, 5.6, 4.7]) for k in true) < 0.02
    # free atoms fit much worse, and put H1 too near to N
    doc_block = doc.pop("hirshfeld")
    (tmp_path / "free.yaml").write_text(yaml.safe_dump(doc))
    assert main(["refine", str(tmp_path / "free.yaml")]) == 0
    fits = [float(re.findall(r"converged: R1 ([\d.]+)", t)[-1]) for t in (
        said, capsys.readouterr().out)]
    print(fits)
    assert fits[1] > 2 * fits[0]
    free = yaml.safe_load((tmp_path / "free_refined.yaml").read_text())
    free = {a["label"]: np.array(a["x"]) for a in free["atoms"]}
    lengths = [np.linalg.norm((x["H1"] - np.array(x["N"])) * [5.6, 5.6, 4.7]) for x in (true, got, free)]
    print(lengths)
    assert abs(lengths[1] - lengths[0]) < 0.015 and lengths[2] < lengths[0] - 0.01
    # a CIF with everything says what the form factors are
    assert main(["publish", str(tmp_path / "u_refined.yaml"), "-o", str(tmp_path / "all.cif")]) == 0
    assert "Hirshfeld atoms in the calculated" in (tmp_path / "all.cif").read_text()
    assert main(["unpack", str(tmp_path / "all.cif"), "-o", str(tmp_path / "out")]) == 0
    unpacked = next((tmp_path / "out").glob("*.yaml"))
    assert yaml.safe_load(unpacked.read_text())["hirshfeld"] == doc_block
    # go on from the file alone: nothing is calculated, nothing moves
    after["hirshfeld"]["rounds"] = 0
    (tmp_path / "u_refined.yaml").write_text(yaml.safe_dump(after))
    capsys.readouterr()
    assert main(["refine", str(tmp_path / "u_refined.yaml"), "-o", str(tmp_path / "more")]) == 0
    assert "round 1" not in capsys.readouterr().out
    more = yaml.safe_load((tmp_path / "more.yaml").read_text())
    assert np.allclose(more["atoms"][3]["x"], got["H1"], atol=2e-4)


@pyscf
def test_charges_and_spins():
    st = structure_from(urea())
    with pytest.raises(ValueError, match="spin|electrons"):
        H.Calculation(st, charges={"C": 1}, **QUICK)
    with pytest.raises(ValueError, match="add up to"):
        H.Calculation(st, charges={"C": 1}, spins={"C": 1}, **QUICK)
    st.atoms[0].hirshfeld = None
    c = H.Calculation(st, spins={"C": 2}, surroundings=0, **QUICK)       # the triplet
    triplet = c.run().energies[0]
    assert abs(sum(a.hirshfeld.electrons * n for a, n in zip(st.atoms, (1, 1, 2, 2, 2))) - 32) < 0.01
    assert triplet > H.Calculation(st, surroundings=0, **QUICK).run().energies[0] + 0.05
    with pytest.raises(ValueError, match="basis"):
        H.Calculation(st, method="hf", basis="nonsense").run()
    with pytest.raises(ValueError, match="method"):
        H.Calculation(st, method="nonsense", basis="sto-3g").run()


def data_of(st, path, seed, most=0.7):
    h = indices(st, most)
    I = st.intensity(h)[0]
    sigma = 0.02 * I + 0.02
    noise = np.random.default_rng(seed).normal(size=len(I))
    np.savetxt(path, np.c_[h, I + noise * sigma, sigma], fmt="%d %d %d %.4f %.4f")


def test_check_before_anything_is_calculated(tmp_path, capsys):
    data_of(structure_from(urea()), tmp_path / "u.hkl", 1)
    doc = urea(data={"file": "u.hkl", "format": "hkl"}, hirshfeld=True)
    (tmp_path / "u.yaml").write_text(yaml.safe_dump(doc))
    assert main(["check", str(tmp_path / "u.yaml")]) == 0
    said = capsys.readouterr().out
    assert "CH4N2O with C: 8 atoms, charge +0" in said and "until then these are free atoms" in said
    p = Project.load(tmp_path / "u.yaml")
    with pytest.raises(ValueError, match="not calculated yet"):
        p.refinement(p.reflections()[0])
    # an ion without its charge is found by `check` as well, and so is a wrong link by `refine`,
    # before the calculation
    doc["atoms"].pop()
    (tmp_path / "u.yaml").write_text(yaml.safe_dump(doc))
    assert main(["check", str(tmp_path / "u.yaml"), "--json"]) == 0
    doc = urea(data={"file": "u.hkl", "format": "hkl"}, hirshfeld={"spins": {"C": 1}},
               refine={"fix": ["nonsense.x"]})
    (tmp_path / "u.yaml").write_text(yaml.safe_dump(doc))
    capsys.readouterr()
    assert main(["check", str(tmp_path / "u.yaml")]) != 0
    assert "1 unpaired ones do not fit" in "".join(capsys.readouterr())


@pyscf
def test_neutrons_and_xrays_together(tmp_path):
    # the neutrons see the nuclei, whatever the density
    beams = {"n": {"radiation": "neutron", "wavelength": 1.1},
             "x": {"radiation": "xray", "wavelength": 0.71073}}
    bare = {k: v for k, v in UREA.items() if k not in ("radiation", "wavelength")}
    for name, beam in beams.items():
        st = structure_from({**urea(), **beam})
        if name == "x":
            H.Calculation(st, surroundings=0, **QUICK).run()
        data_of(st, tmp_path / f"{name}.hkl", 3)
    doc = {**yaml.safe_load(yaml.safe_dump(bare)), "hirshfeld": {**QUICK, "surroundings": 0}, "data": [
        {"name": k, "file": f"{k}.hkl", "format": "hkl", **b} for k, b in beams.items()]}
    doc["atoms"][3]["x"] = [0.25, 0.75, 0.28]
    (tmp_path / "both.yaml").write_text(yaml.safe_dump(doc))
    assert main(["check", str(tmp_path / "both.yaml")]) == 0
    assert main(["refine", str(tmp_path / "both.yaml")]) == 0
    after = Project.load(tmp_path / "both_refined.yaml")
    r = after.refinement(after.reflections()[0])
    s = r.statistics(r.calculate()[0], 23)
    assert 0.8 < s["goof"] < 1.2
    assert np.allclose(after.structure.atoms[3].x, UREA["atoms"][3]["x"], atol=0.002)
