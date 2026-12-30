"""Make the stand-alone program for the system this runs on:

    python -m pip install ".[gui,images]" spglib pyinstaller
    python tools/installer/build.py

with a Rust compiler (rustup.rs) for the inner loops, leaves in dist/ a .dmg on a Mac, a setup program (if Inno Setup is there) and a .zip on Windows,
and a .tar.gz on Linux. A program for one system cannot be made on another.
"""
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

import licences

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIST = ROOT / "dist"


def run(*command):
    print("+", *command, flush=True)
    subprocess.run([str(c) for c in command], check=True)


def main():
    version = re.search(r'__version__ = "([^"]+)"',
                        (ROOT / "aperiodic" / "__init__.py").read_text())[1]
    licences.gather(ROOT / "build" / "licenses")
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", DIST,
        "--workpath", ROOT / "build" / "installer", HERE / "aperiodic.spec")
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        folder = ROOT / "build" / "dmg"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        run("cp", "-R", DIST / "Aperiodic.app", folder)
        (folder / "Applications").symlink_to("/Applications")
        run("hdiutil", "create", "-volname", "Aperiodic", "-srcfolder", folder, "-ov",
            "-format", "UDZO", DIST / f"Aperiodic-{version}-mac-{machine}.dmg")
    elif sys.platform == "win32":
        shutil.make_archive(str(DIST / f"Aperiodic-{version}-windows"), "zip", DIST, "Aperiodic")
        setup = shutil.which("iscc") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
        if Path(setup).exists():
            run(setup, f"/DVersion={version}", f"/DDist={DIST}", HERE / "aperiodic.iss")
        else:
            print("no Inno Setup here: only the .zip")
    else:
        shutil.make_archive(str(DIST / f"Aperiodic-{version}-linux-{machine}"), "gztar", DIST,
                            "Aperiodic")


if __name__ == "__main__":
    main()
