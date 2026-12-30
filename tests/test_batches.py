"""Runs of a crystal with a scale factor each."""
import numpy as np
import pytest

from aperiodic.data import Reflections, generate, read_batches
from aperiodic.project import Project, dump, from_shelx, structure_from
from aperiodic.refine import Refinement, Twin

DOC = {"cell": [6.1, 7.3, 8.2, 90, 104, 90], "symmetry": ["-x,y+1/2,-z+1/2", "-x,-y,-z"],
       "radiation": "xray", "wavelength": .71073,
       "atoms": [{"label": "Fe1", "element": "Fe", "x": [.12, .21, .34], "U": .02},
                 {"label": "O1", "element": "O", "x": [.41, .62, .14], "U": .03}]}
SCALES = {1: 1.0, 2: .62, 3: 1.9}
INS = """TITL a
CELL 0.71073 6.1 7.3 8.2 90 104 90
ZERR 4 0.001 0.002 0.003 0 0.02 0
LATT 1
SYMM -X, 0.5+Y, 0.5-Z
SFAC FE O
UNIT 4 4
WGHT 0
BASF 0.7 1.7
FVAR 1.2
FE1 1 0.121 0.211 0.339 11.0 0.021
O1 2 0.412 0.619 0.141 11.0 0.031
HKLF 4
END
"""


def runs(scale=1.3):
    st, rng, parts = structure_from(DOC), np.random.default_rng(4), []
    H = generate(st, .5)
    I = scale**2 * st.intensity(H)[0]
    sigma = .01 * I + .002 * I.mean()
    for number, k in SCALES.items():
        some = rng.random(len(H)) < .6
        parts.append((H[some], k * rng.normal(I, sigma)[some], k * sigma[some],
                      np.full(some.sum(), number)))
    return Reflections(*(np.concatenate(v) for v in zip(*parts)))


def off(result):
    truth = {"scale": 1.3, "batch2": .62, "batch3": 1.9}
    return max(abs(result.values[n] - v) / result.esds[n] for n, v in truth.items())


def test_a_scale_for_each_batch():
    st, data = structure_from(DOC), runs()
    st.atoms[0].x += .003
    r = Refinement(st, data, fix=["*.occ"], batches={})      # starts from the data
    result = r.refine()
    assert result.converged and .85 < result.goof < 1.15 and off(result) < 3.5
    # one scale for all does not describe them
    assert Refinement(structure_from(DOC), data, fix=["*.occ"]).refine().goof > 5
    with pytest.raises(ValueError, match=r"batches \[1, 2, 3\]"):
        Refinement(st, data, batches={2: 1.0})


def test_derivatives_and_weights():
    data = runs()
    r = Refinement(structure_from(DOC), data, scale=1.3, extinction=.02, weights=(.02, .4),
                   batches={2: .62, 3: 1.9},
                   twin=Twin([[[1, 0, 0], [0, -1, 0], [0, 0, 1]]], [.2]))
    Ic, J = r.calculate(True)
    p = r.get()
    for k, name in enumerate(r.names):
        value = []
        for s in (1e-6, -1e-6):
            r._assign(p + s * (np.arange(len(p)) == k))
            value.append(r.calculate()[0])
        assert np.allclose((value[0] - value[1]) / 2e-6, J[:, k],
                           atol=1e-5 * abs(J[:, k]).max() + 1e-6 * Ic.max()), name
    # a batch measured twice as long gives the same residuals
    r._assign(p)
    long = Refinement(structure_from(DOC), Reflections(
        data.H, data.I * (1 + (data.batch == 2)), data.sigma * (1 + (data.batch == 2)),
        data.batch), scale=1.3, extinction=.02, weights=(.02, .4), batches={2: 1.24, 3: 1.9},
        twin=r.twin)
    assert long.statistics(long.calculate()[0])["chi2"] == pytest.approx(
        r.statistics(Ic)["chi2"])


def test_basf_of_a_shelx_file(tmp_path):
    data = runs()
    (tmp_path / "a.ins").write_text(INS)
    with open(tmp_path / "a.hkl", "w") as fh:
        for h, i, s, b in zip(data.H, data.I, data.sigma, data.batch):
            fh.write("%4d%4d%4d" % tuple(h[:3]) + f"{i:8.2f}{s:8.2f}{b:4d}\n")
        fh.write("   0   0   0    0.00    0.00   0\n")
    document = from_shelx(tmp_path / "a.ins", "a.hkl")
    assert document["data"]["batches"] == "scale"
    assert document["refine"]["batches"] == {2: .7, 3: 1.7} and "twin" not in document["refine"]
    project = Project(document, tmp_path)
    r = project.refinement(project.reflections()[0])
    result = r.refine()
    assert off(result) < 3.5 and result.goof < 1.2
    dump(project.updated(r), tmp_path / "b.yaml")
    again = Project.load(tmp_path / "b.yaml")
    r2 = again.refinement(again.reflections()[0])
    assert r2.extra == pytest.approx(r.extra, abs=1e-6)


def test_columns_of_a_free_file(tmp_path):
    data = runs()
    np.savetxt(tmp_path / "a.hkl", np.column_stack([data.H[:, :3], data.I, data.sigma,
                                                    data.batch]))
    block = {"file": "a.hkl", "format": "hkl"}
    project = Project({**DOC, "data": {**block, "batches": "scale"}}, tmp_path)
    assert len(project.refinement(project.reflections()[0]).batches) == 2
    np.savetxt(tmp_path / "a.hkl", np.column_stack([data.H[:, :3], data.I, data.sigma]))
    with pytest.raises(ValueError, match="number of the batch"):
        project.reflections()
    with pytest.raises(ValueError, match="needs 'data: batches: scale'"):
        Project({**DOC, "data": block, "refine": {"batches": {2: 1}}}, tmp_path).reflections()


def test_runs_with_parts_of_spots(tmp_path):
    """Format hkl5: the number of the domain, then the batch; both parts belong to one spot."""
    rows = [(1, 0, 0, 50, 1, -2, 1), (0, 1, 0, 50, 1, 1, 1), (2, 0, 0, 30, 1, 1, 1),
            (1, 0, 0, 200, 2, -2, 2), (0, 1, 0, 200, 2, 1, 2), (1, 0, 0, 52, 1, -2, 1),
            (0, 1, 0, 52, 1, 1, 1)]
    np.savetxt(tmp_path / "a.hkl", rows, fmt="%g")
    assert read_batches(tmp_path / "a.hkl", 3, True).tolist() == [1, 1, 2, 1]
    project = Project({**DOC, "data": {"file": "a.hkl", "format": "hkl5", "batches": "scale",
                                       "merge": True},
                       "refine": {"twin": {"fractions": [.4]}}}, tmp_path)
    data, _ = project.reflections()
    # the two measurements of the first run are averaged, that of the second stays apart
    assert sorted(zip(data.batch.tolist(), np.round(data.I).tolist())) == [
        (1, 30.), (1, 51.), (2, 200.)]
