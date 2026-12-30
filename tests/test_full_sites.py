"""Occupancies of full sites, which a crystal holds unless its project frees them."""
import pytest
import yaml

from aperiodic.mistakes import find
from aperiodic.project import Project, from_shelx
from aperiodic.script import Job
from aperiodic.views import edited, parameters, refinement_of

HKL = [(h, k, m) for h in range(9) for k in range(h + 1) for m in range(k + 1)
       if h + k + m and len({h % 2, k % 2, m % 2}) == 1]


def project(folder, **refine):
    """A rock salt whose intensities are those of full sites, and of a scale of 0.5."""
    doc = {"title": "salt", "cell": [5.64, 5.64, 5.64, 90, 90, 90], "symmetry": "F m -3 m",
           "atoms": [{"label": "Na", "element": "Na", "x": [0, 0, 0], "U": 0.02},
                     {"label": "Cl", "element": "Cl", "x": [0.5, 0.5, 0.5], "U": 0.015}],
           "data": {"file": "salt.hkl", "format": "shelx"}, "radiation": "xray",
           "wavelength": 0.71073, "refine": {"scale": 0.5, "cycles": 30, **refine}}
    path = folder / "salt.yaml"
    path.write_text(yaml.safe_dump(doc))
    (folder / "salt.hkl").write_text("".join("%4d%4d%4d%8.2f%8.2f\n" % (*H, 1, 1) for H in HKL))
    I = Job(path).calculate().Ic
    (folder / "salt.hkl").write_text("".join(
        "%4d%4d%4d%8.2f%8.2f\n" % (*H, v, 1 + 0.01 * v) for H, v in zip(HKL, I)))
    return path


def states(path):
    p = Project.load(path) if not isinstance(path, Project) else path
    return {v["name"]: v["state"] for v in parameters(p, refinement_of(p))}


def test_held_by_default(tmp_path):
    path = project(tmp_path)
    s = states(path)
    assert s["Na.occ"] == s["Cl.occ"] == "held" and s["Na.Uiso"] == s["scale"] == "free"
    job = Job(path)
    job["atoms/Na/U"] = 0.03
    job["refine/scale"] = 0.4
    result = job.refine()
    assert result.converged and job["atoms/Na/U"] == pytest.approx(0.02, abs=2e-4)
    assert job["refine/scale"] == pytest.approx(0.5, abs=1e-3)
    # all of them free: together they do what the scale does
    job["refine/free"] = ["*.occ"]
    assert job.refine().singular


def test_free(tmp_path):
    path = project(tmp_path, free=["Na.occ"])
    s = states(path)
    assert (s["Na.occ"], s["Cl.occ"]) == ("free", "held")
    job = Job(path)
    job["atoms/Na/occ"] = 0.9                         # partial: refined as it always was
    del job["refine/free"]
    assert states(job.project)["Na.occ"] == "free"
    assert job.refine().converged and job["atoms/Na/occ"] == pytest.approx(1, abs=5e-3)
    # `free` goes before `fix`
    s = states(project(tmp_path, fix="*", free=["scale", "*.occ"]))
    assert {n for n, v in s.items() if v == "free"} == {"scale", "Na.occ", "Cl.occ"}


@pytest.mark.parametrize("ties", [
    {"links": [{"target": "Na.occ", "source": "Cl.occ"}]},
    {"equations": ["Na.occ = Cl.occ"]},
    {"bounds": {"*.occ": [0.5, 1.2]}}])
def test_what_names_them_frees_them(tmp_path, ties):
    s = states(project(tmp_path, **ties))
    assert "free" in (s["Cl.occ"], s["Na.occ"]) and "held" not in (s["Cl.occ"], s["Na.occ"])


def test_a_restraint_frees_only_what_it_names(tmp_path):
    path = project(tmp_path)
    doc = yaml.safe_load(path.read_text())
    doc["restraints"] = [{"sum": {"Na.occ": 1}, "value": 1, "esd": 0.01}]
    path.write_text(yaml.safe_dump(doc))
    s = states(path)
    assert (s["Na.occ"], s["Cl.occ"]) == ("free", "held")


def test_the_window(tmp_path):
    p = Project.load(project(tmp_path))
    r = refinement_of(p)
    assert edited(p, r, release=["Na.occ"])["refine"]["free"] == ["Na.occ"]
    q = Project(edited(p, r, release=["Na.occ"]), tmp_path)
    assert states(q)["Na.occ"] == "free"
    back = edited(q, refinement_of(q), hold=["Na.occ"])["refine"]
    assert "free" not in back and "fix" not in back
    # a value given to one that is held does not set it free
    doc = edited(p, r, values={"Na.occ": 0.5})
    assert doc["refine"]["fix"] == ["Na.occ"]
    assert states(Project(doc, tmp_path))["Na.occ"] == "held"
    told = {v["name"]: v.get("by") for v in parameters(p, refinement_of(p))}
    assert told["Cl.occ"] == ["the rule for full sites"]


def test_script(tmp_path):
    job = Job(project(tmp_path))
    job.free("Na.occ")
    assert job["refine/free"] == ["Na.occ"]
    job.fix("Na.occ", "Na.Uiso")
    assert "free" not in job.doc["refine"] and states(job.project)["Na.occ"] == "held"
    job.free("Na.Uiso")
    assert states(job.project)["Na.Uiso"] == "free"
    with pytest.raises(ValueError, match="not in 'fix'"):
        job.free("Cl.Uiso")
    job.free("*.occ")
    with pytest.raises(ValueError, match="refines it"):
        job.fix("Cl.occ")


def test_a_wrong_name(tmp_path):
    path = project(tmp_path)
    path.write_text(path.read_text().replace("refine:\n", "refine:\n  free: [Nb.occ]\n"))
    assert any("Nb.occ" in str(m) and "free" in str(m) for m in find(path))


def test_a_shelxl_job_refines_what_it_refined(tmp_path):
    project(tmp_path)
    head = """TITL salt
CELL 0.71073 5.64 5.64 5.64 90 90 90
ZERR 4 0 0 0 0 0 0
LATT 4
SYMM -X, -Y, Z
SYMM -X, Y, -Z
SYMM X, -Y, -Z
SFAC NA CL
UNIT 4 4
L.S. 10
WGHT 0 0
FVAR 0.5 1.0
"""
    for sof, state in ("10.125", "held"), ("0.125", "free"):
        (tmp_path / "job.ins").write_text(head + f"NA1 1 10 10 10 {sof} 0.02\n"
                                          "CL1 2 10.5 10.5 10.5 10.125 0.015\nHKLF 4\nEND\n")
        (tmp_path / "job.hkl").write_text((tmp_path / "salt.hkl").read_text())
        doc = from_shelx(tmp_path / "job.ins", tmp_path / "job.hkl")
        s = states(Project(doc, tmp_path))
        label = next(n for n in s if n.lower().startswith("na") and n.endswith(".occ"))
        assert s[label] == state, doc["refine"]
        assert doc["refine"].get("free") == ([label] if state == "free" else None)


def test_a_project_without_atoms_says_so(tmp_path):
    path = project(tmp_path)
    doc = yaml.safe_load(path.read_text())
    doc["atoms"] = []
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="no atoms to refine"):
        refinement_of(Project.load(path))
