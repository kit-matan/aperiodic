"""The manual names all that a project file and the command line take, and its page is current."""
import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import runpy

import pytest

from aperiodic import (area, cake, dynamical, gui, multipole, project, reflectometry, restraints,
                       scaling, series, smallangle, texture)
from aperiodic.__main__ import parser
from aperiodic.fundamental import Instrument
from aperiodic.background import FUNCTIONS
from aperiodic.pattern import Pattern, TofPattern
from aperiodic.readers import READERS

ROOT = Path(__file__).parent.parent
MANUAL = (ROOT / "docs" / "manual.md").read_text(encoding="utf-8")


def section(name):
    """The text from a heading to the next one of its level."""
    m = re.search(rf"^(#+) {re.escape(name)}\n(.*?)(?=^#{{1,2}} |\Z)" if f"\n## {name}\n" in MANUAL
                  else rf"^(#+) {re.escape(name)}\n(.*?)(?=^#{{1,3}} |\Z)", MANUAL, re.M | re.S)
    assert m, name
    return m[2]


@pytest.mark.parametrize("name, keys", [
    ("A single crystal", project.TOP), ("Atoms", project.ATOM),
    ("Data of a single crystal", project.DATA),
    ("Settings of the refinement", project.REFINE),
    ("A solvent without order", project.SOLVENT),
    ("Several sets of data for one structure", project.SET - project.DATA),
    ("Extinction and weights", {"extinction", "extinction_model", "extinction_by_domain",
                                "weights_on", "merge"}),
    ("Restraints and riding hydrogens", project.RIDING | restraints.KEYS),
    ("Rigid bodies", project.RIGID), ("Charge densities", multipole.KEYS),
    ("The keys of a powder project",
     project.PHASE | project.PATTERN | project.CONSTANT_WAVELENGTH | project.IN_PATTERN
     | project.IN_TOF | {"two_theta"} | set(READERS) | set(Pattern.PROFILE)
     | {*TofPattern.PROFILE, *TofPattern.THERMAL}),
    ("Powder patterns", {*Instrument.KNOWN, *FUNCTIONS}),
    ("Texture", texture.KEYS | {*texture.SYMMETRIES, *texture.ANGLES}),
    ("Masks", {*cake.MASKS}), ("Where the detector is", {*area.Detector.__dataclass_fields__}
                               - {"x", "y", "tilt_x", "tilt_y"} | {"centre", "tilt", "masks"}),
    ("A model of particles", {*smallangle.SETTINGS, *smallangle.COMPONENT, *smallangle.SHAPES,
                              *smallangle.SIZES, *smallangle.CURVES, *smallangle.PACKING}
     - {"none"}),
    ("Reflectometry", {*reflectometry.SETTINGS, *reflectometry.FILE, *reflectometry.SCALARS}
     | reflectometry.SUBSTANCE | reflectometry.LAYER | reflectometry.BLOCK),
    ("A series of measurements", series.KEYS),
    ("Dynamical electron diffraction", dynamical.KEYS),
    ("Scaling and absorption of measured intensities", scaling.SCALING | scaling.CRYSTAL)])
def test_every_key_is_told_where_it_belongs(name, keys):
    code = " ".join(m[0] for m in re.finditer(r"^```.*?^```|`[^`]+`", section(name), re.M | re.S))
    assert not {k for k in keys if not re.search(rf"(?<!\w){re.escape(k)}(?!\w)", code)}


def test_every_command_and_option_is_listed_and_explained():
    sub = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert "`--json`" in section("Commands").split("\n### ")[0]          # said once for all
    for name, p in sub.choices.items():
        text = section("Commands").split(f"### {name}\n")[1].split("\n### ")[0]
        for a in p._actions:
            if not isinstance(a, argparse._HelpAction) and a.dest != "json":
                assert all(f"`{o}" in text for o in a.option_strings or [a.metavar or a.dest])
        assert "|  |" not in text, name


def test_the_page_is_current_and_whole():
    pytest.importorskip("markdown")
    tool = runpy.run_path(str(ROOT / "tools" / "manual.py"))
    assert tool["main"](["--check"]) == 0
    text = gui.MANUAL.read_text(encoding="utf-8")
    ids, links = set(), []

    class Reader(HTMLParser):
        def handle_starttag(self, tag, attributes):
            for k, v in attributes:
                if k == "id":
                    ids.add(v)
                elif k in ("href", "src"):
                    links.append(v)
    Reader().feed(text)
    assert len(links) > 50 and all(v[0] == "#" and v[1:] in ids for v in links)


def test_the_projects_in_it_are_what_the_examples_hold():
    """The first steps quote the examples."""
    steps = section("First steps")
    for name in ("modulated_magnet/job.yaml", "pbso4/xray.yaml"):
        assert (ROOT / "examples" / name).exists() and f"examples/{name.split('/')[0]}" in steps
    quoted = re.search(r"^refine:\n  free:.*?^```", steps, re.M | re.S)[0][:-3]
    assert quoted in (ROOT / "examples" / "pbso4" / "xray.yaml").read_text()


def anchors(text):
    """What GitHub calls the headings of a page."""
    found = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.replace("`", "")).strip().lower().replace(" ", "-") for h in found}


def test_every_link_between_the_pages_leads_somewhere():
    pages = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("*.md"),
             ROOT / "aperiodic" / "guide.md"]
    wrong = []
    for page in pages:
        for link in re.findall(r"\]\((?!http)([^)\s]+)\)", page.read_text(encoding="utf-8")):
            name, _, part = link.partition("#")
            target = (page.parent / name) if name else page
            if not target.exists() or part and part not in anchors(target.read_text(encoding="utf-8")):
                wrong.append(f"{page.name}: {link}")
    assert not wrong


def test_the_version_is_the_same_everywhere():
    from aperiodic import __version__
    for name in ("pyproject.toml", "rust/Cargo.toml", "CITATION.cff"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert re.search(r'^version\s*[=:]\s*"?([\d.]+)', text, re.M)[1] == __version__, name
    assert f"## {__version__}\n" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
