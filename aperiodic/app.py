"""The program as an application of its own, started by a double click.

Without arguments it opens the window on the folder "Aperiodic" in the home folder, which it
makes with the examples in it the first time. A project or a folder dropped on it opens that.
With arguments it is the command line program.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

from . import threads  # noqa: F401  before NumPy
from . import gui
from .__main__ import main as command, parser


def examples():
    """The folder of examples that came with the program, or None."""
    here = Path(getattr(sys, "_MEIPASS", Path(__file__).parent.parent)) / "examples"
    return here if here.is_dir() else None


def home():
    folder = Path.home() / "Aperiodic"
    if not folder.exists() or all(p.name[:1] == "." or p.name.startswith("CIR_data")
                                  for p in folder.iterdir()):       # the tables of `irtables`
        folder.mkdir(exist_ok=True)
        if examples():
            shutil.copytree(examples(), folder / "examples")
    return folder


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and not (len(argv) == 1 and Path(argv[0]).exists()):
        return command(argv)
    try:
        return gui.main(argv[0] if argv else home(), parser(), may_quit=True)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
