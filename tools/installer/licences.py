"""The licences of everything inside the stand-alone program, gathered into one folder: the packages of
Python in this environment, Python itself, and the Rust libraries in the compiled loops."""
from importlib import metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("licen", "copying", "notice", "copyright")
# the tools that build it; none of them is inside, but for the loader of PyInstaller, whose licence has an exception for that
NOT_INSIDE = {"pip", "setuptools", "wheel", "pytest", "irreptables", "aperiodic-crystals"}


def gather(folder):
    """Fill `folder`; what states no licence in a file of its own is listed with what it says of it."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in ("LICENSE", "THIRD_PARTY.md"):
        shutil.copy(ROOT / name, folder / f"Aperiodic-{name}")
    shutil.copy(ROOT / "examples/pbso4/GSAS-II_LICENSE", folder)
    told = []
    for package in metadata.distributions():
        name = package.metadata["Name"]
        if name.lower() in NOT_INSIDE:
            continue
        files = [f for f in package.files or () if ".dist-info" in str(f)
                 and any(n in f.name.lower() for n in NAMES) and Path(f.locate()).is_file()]
        told.append((name, package.version, package.metadata["License-Expression"]
                     or (package.metadata["License"] or "").split("\n")[0], copy(files, folder / name)))
    python = [Path(sys.base_prefix) / "LICENSE.txt", *Path(sys.base_prefix).glob("lib/python3*/LICENSE.txt")]
    told.append(("Python", sys.version.split()[0], "PSF-2.0", copy([p for p in python if p.is_file()][:1],
                                                                   folder / "Python")))
    answer = subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path",
                             str(ROOT / "rust/Cargo.toml")], capture_output=True, text=True, check=True)
    for crate in json.loads(answer.stdout)["packages"]:
        if crate["source"]:
            place = Path(crate["manifest_path"]).parent
            files = [p for p in sorted(place.iterdir()) if p.is_file() and any(n in p.name.lower() for n in NAMES)]
            told.append((crate["name"], crate["version"], crate["license"] or "",
                         copy(files, folder / f"rust-{crate['name']}")))
    lines = [f"{n} {v}: {l or 'see its folder'}{'' if files else ' (no text comes with it)'}"
             for n, v, l, files in sorted(told, key=lambda t: t[0].lower())]
    (folder / "LIST.txt").write_text("What is in this program, and under which licence\n\n" + "\n".join(lines) + "\n",
                                     encoding="utf-8")
    return told


def copy(files, folder):
    """How many files were copied; the same name twice keeps both."""
    for k, file in enumerate(files):
        file = Path(file.locate()) if hasattr(file, "locate") else file
        folder.mkdir(exist_ok=True)
        target = folder / file.name
        shutil.copy(file, target if not target.exists() else folder / f"{k}-{file.name}")
    return len(files)
