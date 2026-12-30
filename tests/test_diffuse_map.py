"""Maps of diffuse scattering: files, averaging, the transform, and the refinement of pairs."""
import numpy as np
import pytest
import yaml

from aperiodic.diffuse_job import Diffuse, load, pair_function
from aperiodic.diffuse_map import (Grid, averaged, filled, near_bragg, read_map, transform, window,
                                   write_map)
from aperiodic.symmetry import SuperspaceGroup

CRYSTAL = {
    "title": "mixed", "cell": [3.8, 3.8, 4.4, 90, 90, 90], "symmetry": "P 4/m m m",
    "radiation": "neutron",
    "atoms": [{"label": "Cu", "element": "Cu", "x": [0, 0, 0], "U": 0.006, "occ": 0.6, "ion": "Cu2+"},
              {"label": "Mn", "element": "Mn", "x": [0, 0, 0], "U": 0.006, "occ": 0.4, "ion": "Mn2+"},
              {"label": "O", "element": "O", "x": [0.5, 0.5, 0.5], "U": 0.012}]}
TRUTH = [
    {"from": "Cu", "to": "Cu", "vector": [1, 0, 0], "correlation": -0.25,
     "shift": {"Cu-Cu": [-0.012, 0, 0], "Mn-Mn": [0.027, 0, 0], "Cu-Mn": [0, 0, 0],
               "Mn-Cu": [0, 0, 0]}},
    {"from": "Cu", "to": "Cu", "vector": [0, 0, 1], "correlation": 0.3},
    {"from": "Cu", "to": "O", "vector": [0.5, 0.5, 0.5], "together": 0.004}]


def grid(most=4, step=0.2):
    n = int(round(most / step))
    return Grid([-most] * 3, [step] * 3, np.zeros([2 * n + 1] * 3))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("diffuse")
    (path / "crystal.yaml").write_text(yaml.safe_dump(CRYSTAL))
    return path


def made(folder, name="map.npz", noise=0.004, scale=31.0, flat=2.5, g=None, seed=1, **more):
    """A map of the truth, with noise. Its Bragg peaks are huge."""
    job = Diffuse({"structure": "crystal.yaml", "pairs": TRUTH, **more}, folder)
    g = g or grid()
    I = scale * job.model.intensity(g.points()) + flat
    sigma = noise * scale * np.ones(len(I))
    I += np.random.default_rng(seed).normal(size=len(I)) * sigma
    g = g.like(I, sigma.reshape(g.shape))
    g.values[near_bragg(g, 0.1)] = 1e6
    write_map(folder / name, g)
    return job, g


def test_files_give_back_the_map(tmp_path):
    g = grid(1, 0.25)
    g.values = np.random.default_rng(0).random(g.shape)
    g.sigma = g.values / 7
    for name in ("a.npz", "a.h5"):
        if name.endswith("h5"):
            pytest.importorskip("h5py")
        write_map(tmp_path / name, g)
    np.savetxt(tmp_path / "a.txt", np.c_[g.points(), g.values.ravel(), g.sigma.ravel()])
    for path in tmp_path.iterdir():
        r = read_map(path)
        assert r.origin == pytest.approx(g.origin) and r.step == pytest.approx(g.step)
        assert r.values == pytest.approx(g.values, abs=1e-6)
        assert r.sigma == pytest.approx(g.sigma, abs=1e-6)


def test_nexus_axes_are_found_by_name(tmp_path):
    h5py = pytest.importorskip("h5py")
    v = np.arange(24.0).reshape(4, 3, 2)
    with h5py.File(tmp_path / "a.nxs", "w") as f:
        d = f.create_group("entry/data")
        d.attrs["signal"], d.attrs["axes"] = "v", ["Ql", "Qk", "Qh"]
        d["v"], d["Ql"], d["Qk"] = v, np.arange(5) * 0.5 - 0.25, [0, 1, 2]
        d["Qh"] = [3.0, 3.1]
    g = read_map(tmp_path / "a.nxs")
    assert g.values == pytest.approx(v.transpose(2, 1, 0))
    assert g.origin == pytest.approx([3, 0, 0]) and g.step == pytest.approx([0.1, 1, 0.5])


def test_averaging_brings_noise_down_and_keeps_what_is_symmetric():
    group = SuperspaceGroup.from_symbol("P 4/m m m")
    g = grid(2, 0.25)
    h, k, l = g.points().T
    right = np.cos(h * k) ** 2 + h ** 2 + k ** 2 + abs(l)
    noise = np.random.default_rng(2).normal(size=len(h))
    a, r = averaged(g.like(right), group)
    assert a.values.ravel() == pytest.approx(right) and r == pytest.approx(0, abs=1e-6)
    a, _ = averaged(g.like(noise, np.ones(g.shape)), group)
    general = (abs(h) > abs(k)) & (k != 0) & (l != 0)
    assert a.values.ravel()[general].std() == pytest.approx(1 / 4, rel=0.1)
    assert a.sigma.ravel()[general] == pytest.approx(1 / 4)
    pull = a.values / a.sigma                        # points on mirrors have fewer images
    assert pull[8].std() == pytest.approx(1, rel=0.15) and pull.std() == pytest.approx(1, rel=0.05)


def test_transform_of_one_pair_is_a_peak_at_its_vector():
    """2 A cos(2 pi h.v) with a Gaussian fall-off is a pair of Gaussians in direct space."""
    g, v, U = grid(6, 0.2), np.array([1.0, 0.5, 0.0]), 0.05
    H = g.points()
    p = transform(g.like(2 * 3.0 * np.cos(2 * np.pi * H @ v) * np.exp(-2 * np.pi ** 2 * U * (H ** 2).sum(1))),
                  volume=1.0, finer=1)
    top = 3.0 / (2 * np.pi * U) ** 1.5
    assert p.at([v, -v])[0] == pytest.approx(top, rel=2e-3)
    assert p.at([-v])[0] == pytest.approx(top, rel=2e-3)
    for d in ([0.2, 0, 0], [0, 0.2, 0.1]):
        want = top * np.exp(-np.dot(d, d) / (2 * U))
        assert p.at([v + d])[0] == pytest.approx(want, rel=0.02)


def test_refinement_finds_the_pairs(folder):
    truth, g = made(folder)
    start = [{**b} for b in TRUTH]
    start[0] = {"from": "Mn", "to": "Cu", "vector": [0, 1, 0], "correlation": True, "shift": True}
    start[1] = {**start[1], "correlation": True}
    start[2] = {**start[2], "together": True}
    job = Diffuse({"structure": "crystal.yaml", "pairs": start,
                   "data": [{"file": "map.npz", "bragg": 0.12}]}, folder)
    job.refine()
    assert job.converged and 0.95 < job.gof < 1.05
    d = job.data[0]
    assert d.scale == pytest.approx(31, rel=0.01) and d.background[0] == pytest.approx(2.5, abs=0.02)
    again = Diffuse({"structure": "crystal.yaml", "pairs": TRUTH, "data": []}, folder)
    H = g.points()[::37]
    assert job.model.intensity(H) == pytest.approx(again.model.intensity(H), abs=0.004)
    values = dict(zip(job.names, zip(job.model.get(), job.esd)))
    for n, (v, e) in values.items():
        true = 0.004 if "together" in n else 0.3 if "(0,0,1)" in n else -0.25 if "corr" in n else \
            -0.012 if "Cu-Cu]" in n else 0.027 if "Mn-Mn]" in n else 0
        assert abs(v - true) < 4 * e and e < 0.002, (n, v, e)


def test_the_project_that_is_written_gives_the_same_again(folder):
    job, _ = made(folder, "b.npz")
    (folder / "out.yaml").write_text(yaml.safe_dump(job.document()))
    again = Diffuse(load(folder / "out.yaml"), folder)
    H = np.random.default_rng(0).random((50, 3)) * 6
    assert again.model.intensity(H) == pytest.approx(job.model.intensity(H), rel=1e-4)


def test_pair_function_of_the_data_is_that_of_the_model(folder):
    truth, g = made(folder, "c.npz", noise=1e-4)
    job = Diffuse({"structure": "crystal.yaml", "pairs": TRUTH,
                   "data": [{"file": "c.npz", "bragg": 0.1}]}, folder)
    seen, calc, left = job.pair_maps(job.data[0])
    assert abs(seen.values - calc.values).max() < 0.01 * abs(calc.values).max()
    # copper and manganese scatter with opposite sign: likes attract along c, avoid each other along a
    at = calc.at([[0, 0, 1], [1, 0, 0]])
    assert at[0] > 0 > at[1]
    full, own, r = pair_function(read_map(folder / "c.npz"), job.structure)
    assert np.corrcoef(own.values.ravel(), calc.values.ravel())[0, 1] > 0.97


@pytest.mark.parametrize("change, message", [
    ({"to": "Zz"}, "no atom Zz"), ({"vector": [0.3, 0, 0]}, "away from the nearest"),
    ({"vector": [0, 0, 0]}, "itself"), ({"corelation": 1}, "corelation"),
    ({"to": "O", "vector": [.5, .5, .5]}, "always hold the same"),
    ({"together": [0.001, 0.002, 0, 0, 0.001, 0]}, "does not allow")])
def test_mistakes_are_explained(folder, change, message):
    block = {"from": "Cu", "to": "Cu", "vector": [1, 0, 0], "correlation": 0.1, **change}
    if "together" in change:
        block["vector"] = [0, 0, 1]
    with pytest.raises(ValueError, match=message):
        Diffuse({"structure": "crystal.yaml", "pairs": [block]}, folder)


def test_spins_of_neighbours_are_refined(folder):
    """Antiferromagnetic neighbours along a, ferromagnetic ones along c, seen by neutrons."""
    doc = {"title": "MnO2", "cell": [4.0, 4.0, 5.0, 90, 90, 90], "symmetry": "P 4/m m m",
           "radiation": "neutron",
           "atoms": [{"label": "Mn", "element": "Mn", "x": [0, 0, 0], "U": 0.004, "ion": "Mn2+"}]}
    (folder / "spins.yaml").write_text(yaml.safe_dump(doc))
    pairs = [{"from": "Mn", "to": "Mn", "vector": [1, 0, 0], "spins": -4.0},
             {"from": "Mn", "to": "Mn", "vector": [0, 0, 1], "spins": 3.0}]
    job = Diffuse({"structure": "spins.yaml", "moments": {"Mn2+": 5.0}, "pairs": pairs}, folder)
    g = grid(3, 0.2)
    H = g.points()
    I = job.model.intensity(H)
    # by hand, for spins without a direction: 2/3 p^2 f^2 (m^2 + 2 sum S cos)
    from aperiodic.scattering import MAGNETIC_LENGTH, magnetic_form_factor
    s = np.linalg.norm(H @ job.structure.cell.reciprocal, axis=1) / 2
    f = MAGNETIC_LENGTH * magnetic_form_factor("Mn2+", s)
    c = np.cos(2 * np.pi * H)
    damp = np.exp(-2 * np.pi ** 2 * 0.004 * 2 * (2 * s) ** 2)
    nuclear = job.model.structure and Diffuse({"structure": "spins.yaml", "moments": {"Mn2+": 0}},
                                              folder).model.intensity(H)
    want = 2 / 3 * f ** 2 * (25 + damp * 2 * (-4 * (c[:, 0] + c[:, 1]) + 3 * c[:, 2]))
    assert I - nuclear == pytest.approx(want, rel=1e-6)
    sigma = 0.02
    noisy = g.like(7 * (I + np.random.default_rng(5).normal(size=len(I)) * sigma),
                   np.full(g.shape, 7 * sigma))
    write_map(folder / "spins.npz", noisy)
    for p in pairs:
        p["spins"] = "same"
    job = Diffuse({"structure": "spins.yaml", "moments": {"Mn2+": 5.0}, "pairs": pairs,
                   "data": [{"file": "spins.npz", "qmin": 0.1}]}, folder).refine()
    assert 0.94 < job.gof < 1.06
    for v, e, true in zip(job.model.get(), job.esd, (-4, 3)):
        assert abs(v - true) < 4 * e < 0.4


def test_commands(folder, capsys):
    from aperiodic.__main__ import main
    made(folder, "d.npz", noise=0.02)
    (folder / "job.yaml").write_text(yaml.safe_dump({
        "structure": "crystal.yaml", "data": [{"file": "d.npz", "bragg": 0.1}],
        "neighbours": {"within": 4.45, "correlation": True, "together": "same"},
        "pairs": TRUTH[:1]}))
    path = str(folder / "job.yaml")
    assert main(["diffuse", path, "-o", str(folder / "out")]) == 0
    said = capsys.readouterr().out
    assert "Cu-Cu(1,0,0)" in said and "wrote" in said and "Rw" in said
    for end in (".yaml", "_d.npz", "_d.png", "_d_observed.xsf", "_d_difference.xsf"):
        assert (folder / f"out{end}").stat().st_size > 100
    assert main(["diffuse", str(folder / "out.yaml"), "--calculate", str(folder / "e.npz"), "--to", "2",
                 "--step", "0.25"]) == 0
    again = Diffuse(load(folder / "out.yaml"), folder)
    e = read_map(folder / "e.npz")
    assert e.values.ravel() == pytest.approx(again.model.intensity(e.points()), rel=1e-5)
    capsys.readouterr()
    assert main(["delta-pdf", str(folder / "d.npz"), str(folder / "crystal.yaml"), "--peaks", "3"]) == 0
    lines = [x.split() for x in capsys.readouterr().out.splitlines() if "Cu/Mn-" in x]
    found = {tuple(round(float(v), 1) for v in x[1:4]): float(x[0]) for x in lines}
    assert found[0, 0, 1] > 0 > min(found.get((1, 0, 0), 0), found.get((0, 1, 0), 0))
    assert main(["diffuse", path, "--cycles", "0"]) == 1
    (folder / "bad.yaml").write_text("structure: crystal.yaml\npairz: []\n")
    assert main(["diffuse", str(folder / "bad.yaml")]) == 2


def test_maps_of_two_radiations_are_refined_together(folder):
    """Mn has a negative length for neutrons: the two maps weigh the combinations differently."""
    rng = np.random.default_rng(11)
    data = []
    for radiation in ("xray", "neutron"):
        job = Diffuse({"structure": "crystal.yaml", "radiation": radiation, "pairs": TRUTH}, folder)
        g = grid(4, 0.25)
        I = job.model.intensity(g.points())
        sigma = 0.02 * I.mean()
        write_map(folder / f"{radiation}.npz",
                  g.like(I + sigma * rng.normal(size=len(I)), np.full(g.shape, sigma)))
        data.append({"file": f"{radiation}.npz", "radiation": radiation, "bragg": 0.1})
    start = [{k: v if k in ("from", "to", "vector") else True for k, v in p.items()} for p in TRUTH]
    truth = Diffuse({"structure": "crystal.yaml", "pairs": TRUTH}, folder).model.get()
    alone = Diffuse({"structure": "crystal.yaml", "pairs": start, "data": data[:1]}, folder).refine()
    both = Diffuse({"structure": "crystal.yaml", "pairs": start, "data": data}, folder).refine()
    n = len(truth)
    assert np.all(np.abs(both.model.get() - truth) < 4.5 * both.esd[:n])
    assert np.all(both.esd[:n] <= alone.esd[:n] * 1.05)
