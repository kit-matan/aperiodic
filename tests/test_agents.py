"""What AI agents and scripts use: --json, check, init, keys and the manual as text, the server."""
import copy
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import yaml

from aperiodic import handbook, mcp, project
from aperiodic.__main__ import main

HERE = Path(__file__).parent.parent
PBSO4 = HERE / "examples" / "pbso4"


def asked(capsys, *argv):
    """The answer of a command with --json: one JSON object and nothing else on stdout."""
    capsys.readouterr()
    code = main([*map(str, argv), "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert answer["exit_code"] == code
    return answer


# The answers ------------------------------------------------------------------------------
@pytest.mark.parametrize("kind, wanted", [
    ("powder", {"TiO2:O.x": 0.305}), ("magnetic", {"MnF2:F.x": 0.305}), ("crystal", {}), ("modulated", {})])
def test_an_example_is_written_checked_and_refined(kind, wanted, tmp_path, capsys):
    """The values that come back are those from which the data were simulated."""
    file = tmp_path / "job.yaml"
    made = asked(capsys, "init", file, "--example", kind)
    assert made["status"] == "completed" and "SIMULATED" in file.read_text().upper()
    built = asked(capsys, "check", file)
    assert built["status"] == "completed" and not built["errors"]
    done = asked(capsys, "refine", file)
    assert done["status"] == "completed", done["warnings"]
    assert 0.8 < done["data"]["S"] < 1.2
    for name, value in wanted.items():
        found = done["data"]["parameters"][name]
        assert abs(found["value"] - value) < 4 * found["esd"]
    written = {Path(f["path"]).name for f in done["files"]}
    assert "job_refined.yaml" in written
    assert all(Path(f["path"]).stat().st_size == f["bytes"] for f in done["files"])


def test_init_never_overwrites(tmp_path, capsys):
    file = tmp_path / "job.yaml"
    file.write_text("mine")
    assert asked(capsys, "init", file, "--example", "powder")["status"] == "error"
    assert file.read_text() == "mine" and len(list(tmp_path.iterdir())) == 1


def test_errors_are_json_too(tmp_path, capsys):
    answer = asked(capsys, "refine", tmp_path / "none.yaml")
    assert answer["status"] == "error" and answer["exit_code"] == 2
    assert "none.yaml" in answer["errors"][0]["where"]
    answer = asked(capsys, "refine")                                        # an argument is missing
    assert answer["status"] == "error" and "project" in answer["errors"][0]["message"]
    answer = asked(capsys, "refin", "job.yaml")
    assert answer["status"] == "error" and "refine" in answer["errors"][0]["message"]


def test_an_impossible_structure_is_a_warning(tmp_path, capsys):
    """An atom 0.09 A beside another."""
    file = tmp_path / "job.yaml"
    asked(capsys, "init", file, "--example", "powder")
    doc = yaml.safe_load(file.read_text())
    doc["phases"][0]["atoms"].append(
        {"label": "Zr9", "element": "Zr", "x": [0.02, 0.0, 0.0], "U": 0.005, "occ": 1.0})
    file.write_text(yaml.safe_dump(doc))
    warned = " ".join(asked(capsys, "check", file)["warnings"])
    assert "Zr9" in warned and "Ti" in warned


# A CIF and measured data ------------------------------------------------------------------
CIF = """data_PbSO4
_cell_length_a 8.48
_cell_length_b 5.398
_cell_length_c 6.958
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P n m a'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Pb Pb2+ 0.188 0.25 0.167
S S 0.063 0.25 0.686
O1 O -0.095 0.25 0.600
O2 O 0.181 0.25 0.543
O3 O 0.085 0.026 0.806
"""


@pytest.fixture
def lead(tmp_path):
    (tmp_path / "PbSO4.cif").write_text(CIF)
    return tmp_path


def test_from_a_cif_and_a_pattern_to_a_refinement(lead, capsys):
    """Measured neutron data, against the structure that GSAS-II refines from the same file."""
    made = asked(capsys, "init", lead / "job.yaml", "--phase", lead / "PbSO4.cif",
                 "--pattern", PBSO4 / "neutron.gsa", "--wavelength", 1.909, "--radiation", "neutron")
    assert made["status"] == "completed", made["errors"]
    done = asked(capsys, "refine", lead / "job.yaml")
    assert done["status"] == "completed" and done["data"]["Rwp"] < 0.06
    p = {k: v["value"] for k, v in done["data"]["parameters"].items()}
    ref = json.loads((HERE / "tests" / "data" / "pbso4_gsas2_neutron.json").read_text())
    names = [n for n in p if re.fullmatch(r"PbSO4:\w+\.[xyz]", n)]
    assert len(names) == 11
    for name in names:
        assert abs(p[name] - ref["values"][name]) < 4 * ref["esds"][name], name
    near = asked(capsys, "distances", lead / "job_refined.yaml")["data"]
    bonds = [d["value"] for d in near["distances"] if d["atoms"][0] == "S"]
    angles = [a["value"] for a in near["angles"] if a["atoms"][1] == "S"]
    assert len(bonds) == 4 and len(angles) == 6
    assert np.mean(bonds) == pytest.approx(1.48, abs=0.02)        # a sulphate ion
    assert np.mean(angles) == pytest.approx(109.47, abs=0.3)      # and its tetrahedron


def test_wavelengths_and_le_bail(lead, capsys):
    for name, more in (("a", ["--wavelength", "Cu"]), ("b", ["--wavelength", "Cu", "--lebail"])):
        file = lead / f"{name}.yaml"
        assert asked(capsys, "init", file, "--phase", lead / "PbSO4.cif",
                     "--pattern", PBSO4 / "xray.gsa", *more)["status"] == "completed"
        doc = yaml.safe_load(file.read_text())
        assert np.allclose(doc["patterns"][0]["wavelength"], [1.5406, 1.5444], atol=2e-4)
        assert doc["phases"][0].get("lebail", False) is (name == "b")
    answer = asked(capsys, "init", lead / "c.yaml", "--phase", lead / "PbSO4.cif",
                   "--pattern", PBSO4 / "xray.gsa")
    assert answer["status"] == "error" and "wavelength" in answer["errors"][0]["message"]
    assert not (lead / "c.yaml").exists()                         # nothing is made up


# Mistakes in a project --------------------------------------------------------------------
@pytest.fixture
def base(lead, capsys):
    asked(capsys, "init", lead / "job.yaml", "--phase", lead / "PbSO4.cif",
          "--pattern", PBSO4 / "xray.gsa", "--wavelength", "Cu")
    return lead, yaml.safe_load((lead / "job.yaml").read_text())


def change(doc, path, value):
    doc = copy.deepcopy(doc)
    *way, last = path
    at = doc
    for k in way:
        at = at[k]
    if value is None:
        del at[last]
    else:
        at[last] = value
    return doc


ATOM = ("phases", 0, "atoms", 0)
ONE = [
    ((*ATOM, "x"), None, "atoms/Pb", "missing x"),
    ((*ATOM, "element"), None, "atoms/Pb", "missing element"),
    ((*ATOM, "element"), "Xx", "atoms/Pb", "unknown element 'Xx'"),
    ((*ATOM, "Uiso"), 0.01, "atoms/Pb", "did you mean U"),
    ((*ATOM, "x"), [0.1, 0.2], "atoms/Pb", "three numbers"),
    ((*ATOM, "x"), ["1/4", 0.2, 0], "atoms/Pb", "0.25"),
    ((*ATOM, "label"), "S", "atoms/S", "two atoms"),
    (("phases", 0, "symmetry"), "P n m q", "phases/PbSO4", "P n m q"),
    (("phases", 0, "cell"), [8.48, 5.398, 6.958, 90, 90], "phases/PbSO4", "six numbers"),
    (("phases", 0, "cell"), [8.48, 5.398, 6.958, 90, 95, 90], "phases/PbSO4", "beta"),
    (("phases", 0, "atoms"), {"a": 1}, "phases/PbSO4", "a list"),
    (("patterns", 0, "file"), "none.xy", "patterns/xray/file", "no file"),
    (("patterns", 0, "wavelength"), None, "patterns/xray", "wavelength"),
    (("patterns", 0, "limits"), [200, 300], "patterns/xray", "limits"),
    (("patterns", 0, "profile"), {"u": 1}, "patterns/xray", "profile"),
    (("patterns", 0, "phases"), {"PbS": {"X": 0.1}}, "patterns/xray", "no phase 'PbS'"),
    (("refine", "free", 0), ["scalee"], "refine/free", "did you mean PbSO4:scale"),
    (("refine", "free"), "PbSO4:scale", "refine", "a list"),
    (("refine", "cycle"), 20, "refine", "did you mean cycles"),
    (("phase",), [], "", "did you mean phases"),
]


@pytest.mark.parametrize("path, value, where, message", ONE, ids=[f"{p[-1]}-{m}" for p, _, _, m in ONE])
def test_one_mistake_is_found_once_and_where_it_is(path, value, where, message, base, capsys):
    folder, doc = base
    (folder / "bad.yaml").write_text(yaml.safe_dump(change(doc, path, value)))
    answer = asked(capsys, "check", folder / "bad.yaml")
    assert answer["status"] == "error" and answer["exit_code"] == 2
    assert len(answer["errors"]) == 1, answer["errors"]
    assert where in answer["errors"][0]["where"]
    assert message in answer["errors"][0]["message"]


def test_all_mistakes_are_found_at_once(base, capsys):
    folder, doc = base
    pick = [0, 11, 18]
    for path, value, *_ in (ONE[i] for i in pick):
        doc = change(doc, path, value)
    doc["phases"][0]["atoms"][3]["occupancy"] = 1
    (folder / "bad.yaml").write_text(yaml.safe_dump(doc))
    found = asked(capsys, "check", folder / "bad.yaml")["errors"]
    for i in pick:
        assert any(ONE[i][3] in m["message"] for m in found), (ONE[i], found)
    assert any("did you mean occ" in m["message"] and "O2" in m["where"] for m in found)


def test_three_lengths_are_a_cell_with_right_angles(base, capsys):
    folder, doc = base
    (folder / "b.yaml").write_text(yaml.safe_dump(change(doc, ("phases", 0, "cell"), [8.48, 5.398, 6.958])))
    data = asked(capsys, "check", folder / "b.yaml")["data"]
    assert data["structures"][0]["volume"] == pytest.approx(8.48 * 5.398 * 6.958)


def test_yaml_that_is_none(tmp_path, capsys):
    for text in ("cell: [1, 2\natoms: }", "", "just words", "- 1\n- 2"):
        (tmp_path / "bad.yaml").write_text(text)
        answer = asked(capsys, "check", tmp_path / "bad.yaml")
        assert answer["status"] == "error" and answer["errors"][0]["message"], text


def test_the_model_as_built(base, capsys):
    """PbSO4 with Z = 4: the density from the molar mass, 303.26 g/mol."""
    folder, _ = base
    data = asked(capsys, "check", folder / "job.yaml")["data"]
    text = json.dumps(data)
    assert '"cell_contents": "O16 Pb4 S4"' in text
    density = float(re.search(r'"density_g_cm3": ([\d.]+)', text)[1])
    assert density == pytest.approx(4 * 303.26 * 1.66054 / (8.48 * 5.398 * 6.958), abs=0.005)


# The manual as text -----------------------------------------------------------------------
def test_every_key_is_in_the_manual():
    """What the program accepts and what `keys` lists are the same."""
    have = {block: {n for cell, _ in rows for n in handbook.names_in(cell)}
            for block, rows in handbook.keys().items()}
    accepted = {
        "crystal": project.TOP, "atom": project.ATOM, "data": project.SET, "refine": project.REFINE,
        "phase": project.PHASE | project.STACKED,
        "pattern": project.PATTERN | project.CONSTANT_WAVELENGTH | project.OF_FLIGHT,
        "phase in a pattern": project.IN_PATTERN | project.IN_TOF}
    for block, names in accepted.items():
        assert not names - have[block], block


def test_looking_things_up(capsys):
    assert "crenel" in asked(capsys, "keys", "crenel")["report"]
    assert "texture" in asked(capsys, "manual", "preferred", "orientation")["report"]
    assert "--plot" in asked(capsys, "commands", "refine")["report"]
    everything = asked(capsys, "commands")["report"]
    assert "fit-check" in everything and "solve" in everything
    for command in ("keys", "manual", "commands"):
        assert asked(capsys, command, "xyzzyq")["status"] != "completed"


def test_the_guide_is_true(tmp_path, capsys):
    """Its project loads, and its commands exist with the options that it gives them."""
    text = asked(capsys, "guide")["report"]
    assert text.strip() == (HERE / "aperiodic" / "guide.md").read_text(encoding="utf-8").strip()
    doc = yaml.safe_load(re.search(r"```yaml\n(.*?)```", text, re.S)[1])
    doc["patterns"][0]["file"] = str(PBSO4 / "xray.gsa")
    (tmp_path / "job.yaml").write_text(yaml.safe_dump(doc))
    doc["phases"][0]["atoms"] += [{"label": "S", "element": "S", "x": [0.063, 0.25, 0.686]}]
    assert asked(capsys, "check", tmp_path / "job.yaml")["status"] == "completed"
    known = asked(capsys, "commands")["report"]
    for command in re.findall(r"^aperiodic ([\w-]+)", text, re.M):
        assert re.search(rf"^{command}:", known, re.M), command
    for row in re.search(r"\| task \|.*?\n\n", text, re.S)[0].strip().splitlines()[2:]:
        for command in re.findall(r"`([a-z-]+)`", row.split("|")[2]):
            assert command in ("patterns", "data") or re.search(rf"^{command}:", known, re.M), command
    for line in re.findall(r"^aperiodic (.+)", text, re.M):
        command, *rest = line.split("#")[0].split()
        options = asked(capsys, "commands", command)["report"]
        assert all(o in options for o in rest if o.startswith("--") and o != "--json"), line


# The server -------------------------------------------------------------------------------
class Client:
    def __init__(self, folder):
        self.out = io.StringIO()
        self.server = mcp.Server(folder, self.out)
        self.number = 0

    def ask(self, method, **params):
        self.number += 1
        self.out.truncate(0), self.out.seek(0)
        self.server.handle({"jsonrpc": "2.0", "id": self.number, "method": method, "params": params})
        answer = json.loads(self.out.getvalue())
        assert answer["jsonrpc"] == "2.0" and answer["id"] == self.number
        return answer

    def call(self, name, **arguments):
        return self.ask("tools/call", name=name, arguments=arguments)["result"]


@pytest.fixture
def client(tmp_path):
    c = Client(tmp_path)
    yield c
    c.server.close()


def words(result):
    return result["content"][0]["text"]


def test_the_server_says_what_it_can(client):
    """Model Context Protocol, https://modelcontextprotocol.io/specification/2025-06-18"""
    hello = client.ask("initialize", protocolVersion="2025-06-18", capabilities={},
                       clientInfo={"name": "test", "version": "1"})["result"]
    assert hello["protocolVersion"] == "2025-06-18" and "tools" in hello["capabilities"]
    tools = {t["name"]: t for t in client.ask("tools/list")["result"]["tools"]}
    assert {"guide", "check", "run", "read", "write"} <= set(tools)
    assert all(t["inputSchema"]["type"] == "object" and t["description"] for t in tools.values())
    assert client.ask("ping")["result"] == {}
    assert client.ask("no/such")["error"]["code"] == -32601


def test_a_refinement_through_the_server(client, tmp_path):
    assert "completed" in words(client.call("run", arguments=["init", "job.yaml", "--example", "powder"]))
    assert "TiO2" in words(client.call("check", project="job.yaml"))
    done = json.loads(words(client.call("run", arguments=["refine", "job.yaml", "--plot"])))
    assert done["status"] == "completed"
    assert abs(done["data"]["parameters"]["TiO2:O.x"]["value"] - 0.305) < 0.002
    picture = client.call("read", path="job_refined.png")["content"][0]
    assert picture["type"] == "image" and picture["mimeType"] == "image/png"
    before = (tmp_path / "job.yaml").read_text()
    line = next(x for x in before.splitlines() if x.startswith("title:"))
    assert not client.call("write", path="job.yaml", text="title: new", before=line).get("isError")
    assert (tmp_path / "job.yaml").read_text() == before.replace(line, "title: new")


def test_the_server_stays_in_its_folder(client, tmp_path):
    outside = tmp_path.parent / "outside.yaml"
    outside.write_text("title: x")
    (tmp_path / "way").symlink_to(tmp_path.parent)
    for name, given in (
            ("read", {"path": "../outside.yaml"}), ("read", {"path": str(outside)}),
            ("read", {"path": "way/outside.yaml"}), ("check", {"project": "../outside.yaml"}),
            ("write", {"path": "../new.yaml", "text": "title: x"}),
            ("write", {"path": "new.py", "text": "print()"}),
            ("run", {"arguments": ["check", str(outside)]}),
            ("run", {"arguments": ["simulate", "a.yaml", "--output=../b"]}),
            ("run", {"arguments": ["simulate", "a.yaml", "-o../b"]}),
            ("run", {"arguments": ["gui"]}), ("run", {"arguments": ["mcp", "/"]}),
            ("run", {"arguments": []}), ("run", {"arguments": "refine"}), ("read", {}),
            ("read", {"path": 3}), ("job", {"number": 99})):
        assert client.call(name, **given).get("isError"), (name, given)
    assert not (tmp_path.parent / "new.yaml").exists() and not (tmp_path.parent / "b.txt").exists()


def test_a_long_command_becomes_a_job(client):
    client.call("run", arguments=["init", "job.yaml", "--example", "powder"])
    first = json.loads(words(client.call("run", arguments=["refine", "job.yaml"], wait=0.01)))
    assert first["status"] == "running"
    assert json.loads(words(client.call("job", number=first["job"])))["status"] == "completed"
    again = json.loads(words(client.call("run", arguments=["refine", "job.yaml"], wait=0.01)))
    client.call("job", number=again["job"], stop=True)


def test_text_that_is_not_yaml_is_told_with_its_line_by_every_command(tmp_path, capsys):
    """A title with a colon in it, which YAML takes for a second key."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("title: Mn3IrSi, the crystal alone: no moments\ncell: [4, 4, 4, 90, 90, 90]\n")
    for command in ("refine", "distances", "export"):
        extra = ["cif"] if command == "export" else []
        assert main([command, str(bad), *extra]) == 2
        said = capsys.readouterr().err
        assert "line 1" in said and "not YAML" in said and "quotes" in said
    answer = asked(capsys, "refine", bad)
    assert answer["status"] == "error" and "line 1" in answer["errors"][0]["message"]


def test_a_package_that_is_missing_is_named_with_what_to_install(tmp_path, capsys, monkeypatch):
    """Not every installation has the packages that only some commands need."""
    file = tmp_path / "job.yaml"
    asked(capsys, "init", file, "--example", "magnetic")
    monkeypatch.setitem(sys.modules, "spglib", None)
    assert main(["spin", str(file)]) == 2
    assert "pip install spglib irreptables" in capsys.readouterr().err
    answer = asked(capsys, "spin", file)
    assert answer["status"] == "error" and "spglib" in answer["errors"][0]["message"]
