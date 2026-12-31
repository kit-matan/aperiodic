"""The projects under examples/: none has a mistake, the lists name them all, and some are refined
against what the authors of the data published."""

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml

from aperiodic.__main__ import main

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_the_lists_name_every_example():
    text = (EXAMPLES / "gsas2/README.md").read_text(encoding="utf-8")
    assert {p.name for p in (EXAMPLES / "gsas2").iterdir() if p.is_dir()} == set(
        re.findall(r"^\| \[`(.+?)`\]", text, re.M))
    for file in re.findall(r"[\w-]+\.yaml", text):
        assert list((EXAMPLES / "gsas2").glob(f"*/{file}")), file
    text = (EXAMPLES / "shelx/README.md").read_text(encoding="utf-8")
    jobs = {p.stem for p in (EXAMPLES / "shelx").rglob("*.res")}
    assert jobs == set(re.findall(r"^\| `(.+?)`", text, re.M))
    assert jobs == {p.stem for p in (EXAMPLES / "shelx").rglob("*.hkl")}


def test_every_file_that_a_project_names_is_there():
    def files(part):
        if isinstance(part, dict):
            for key, value in part.items():
                if key == "file" and isinstance(value, str):
                    yield value
                else:
                    yield from files(value)
        elif isinstance(part, list):
            for value in part:
                yield from files(value)
    for project in EXAMPLES.rglob("*.yaml"):
        doc = yaml.safe_load(project.read_text(encoding="utf-8"))
        assert not [f for f in files(doc) if not (project.parent / f).is_file()], project


# R in per cent and how near it has to come: the tutorial's own value, or what SHELXL gave
@pytest.mark.parametrize("folder, command, key, value, near", [
    ("nickel-pdf", "refine neutron.yaml", "Rwp", 6.975, 0.1),
    ("lamno3-magnetic", "refine job.yaml", "Rwp", 6.29, 0.1),
    ("silica-small-angle", "small-angle 40pct.yaml", "Rwp", 3.54, 0.05),
    ("prsrmno3", "refine job.yaml", "Rwp", 6.15, 0.15),
])
def test_tutorials_of_gsas2(folder, command, key, value, near, tmp_path, monkeypatch, capsys):
    shutil.copytree(EXAMPLES / "gsas2" / folder, tmp_path / "job")
    monkeypatch.chdir(tmp_path / "job")
    assert main([*command.split(), "--json"]) == 0
    text = json.loads(capsys.readouterr().out)["report"]
    found = [float(x) * (1 if percent else 100)
             for x, percent in re.findall(rf"(?<!background-corrected ){key} ([\d.]+)( %)?", text)]
    assert abs(found[-1] - value) < near


@pytest.mark.parametrize("job", ["22811273/2573827", "5078513/lds224_130k_0m", "11481470/BIPYMA_071"])
def test_jobs_of_shelxl(job, tmp_path, capsys):
    table = (EXAMPLES / "shelx/README.md").read_text(encoding="utf-8")
    published = re.search(rf"`{job.split('/')[1]}`.*\| ([\d.]+), ([\d.]+) \| ", table)
    source, project = str(EXAMPLES / "shelx" / job), str(tmp_path / "job.yaml")
    assert main(["import-shelx", source + ".res", source + ".hkl", project]) == 0
    capsys.readouterr()
    assert main(["refine", project, "--json"]) == 0
    text = json.loads(capsys.readouterr().out)["report"]
    R1, wR2 = re.findall(r"converged: R1 ([\d.]+) .*?wR2 ([\d.]+)", text)[-1]
    assert abs(100 * float(R1) - float(published[1])) < 0.05
    assert abs(100 * float(wR2) - float(published[2])) < 0.05


def test_the_input_for_fullprof_is_what_export_writes(tmp_path, monkeypatch):
    shutil.copytree(EXAMPLES / "pbso4", tmp_path / "pbso4")
    monkeypatch.chdir(tmp_path / "pbso4")
    assert main(["refine", "neutron.yaml"]) == 0
    assert not main(["export", "neutron_refined.yaml", "pcr", "-o", "pbso4"])

    def numbers(path):
        return [float(x) for x in re.findall(r"(?<![\w.])-?\d+\.\d+", path.read_text())]

    assert numbers(Path("pbso4.pcr")) == pytest.approx(
        numbers(EXAMPLES / "fullprof/pbso4.pcr"), abs=2e-3, rel=2e-3)


def test_values_beyond_all_numbers_are_an_error_and_no_crash(tmp_path, capsys):
    """One line fitted to all of a time-of-flight pattern, whose ends are empty."""
    shutil.copytree(EXAMPLES / "gsas2/steel-under-load", tmp_path / "job")
    project = tmp_path / "job/line.yaml"
    doc = yaml.safe_load(project.read_text(encoding="utf-8"))
    pattern = doc["patterns"][0]
    pattern["lines"][0]["area"] = 1e300
    project.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert main(["lines", str(project), "-o", str(tmp_path / "out")]) == 2
    assert "not finite numbers" in capsys.readouterr().err


# how near the numbers of a published paper have to come: about three of the larger esd
@pytest.mark.parametrize("folder, project, paper", [
    ("bimn7o12", "cubic", {"cubic:O.y": (0.3126, 0.0006), "cubic:O.z": (0.1755, 0.0006),
                           "cubic:Bi.Uiso": (0.056, 0.006), "Rwp": (0.07, 0.003)}),
    ("bimn7o12", "helix", {"helix:q3": (0.0974, 0.0015), "Rwp": (0.066, 0.003)}),
    ("mn3irsi", "magnetic_5K", {"Mn3IrSi:Mn.mx": (1.51, 0.15), "Mn3IrSi:Mn.my": (1.8, 0.5),
                                "Mn3IrSi:Mn.mz": (-1.8, 0.45), "Rwp": (0.0711, 0.005)}),
    ("mn3rhge", "helix_200K", {"M": (1.8, 0.6), "Rwp": (0.0769, 0.003)}),
])
def test_published_papers(folder, project, paper, tmp_path, monkeypatch, capsys):
    shutil.copytree(EXAMPLES / "papers" / folder, tmp_path / "job")
    monkeypatch.chdir(tmp_path / "job")
    assert main(["refine", project + ".yaml", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "completed"
    found = {"Rwp": answer["data"]["Rwp"],
             **{k: v["value"] for k, v in answer["data"]["parameters"].items()}}
    for name, (value, near) in paper.items():
        assert abs(found[name] - value) < near, name
