# For PyInstaller, called by build.py: the program with Python and all it needs in one folder.
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parents[1]
version = {}
exec((root / "aperiodic" / "__init__.py").read_text(), version)

a = Analysis(
    [str(root / "tools" / "installer" / "start.py")], pathex=[str(root)],
    datas=collect_data_files("aperiodic", includes=["*.npz", "*.html", "*.cif", "*.dat", "*.txt", "*.md"])
    + collect_data_files("spglib") + copy_metadata("h5py") + copy_metadata("hdf5plugin") + [(str(root / "examples"), "examples"), (str(root / "build" / "licenses"), "licenses")],
    hiddenimports=["aperiodic._kernels", "matplotlib.backends.backend_agg", "spglib", "h5py", "hdf5plugin"],
    # irreptables is under the GPL, which would then hold for the whole; the rest is not needed
    excludes=["irreptables", "tkinter", "cctbx", "scitbx", "pytest", "IPython", "PyQt5", "PySide6"])


def wanted(entry):
    """Of the compressions for HDF5 (190 MB) only those of the detectors."""
    path = Path(entry[0].replace("\\", "/"))
    return path.parent.as_posix() != "hdf5plugin/plugins" or path.stem in (
        "libh5bshuf", "libh5lz4", "libh5zstd")


a.datas, a.binaries = ([e for e in part if wanted(e)] for part in (a.datas, a.binaries))
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="Aperiodic",
          console=sys.platform != "darwin")
folder = COLLECT(exe, a.binaries, a.datas, name="Aperiodic")
if sys.platform == "darwin":
    BUNDLE(folder, name="Aperiodic.app", bundle_identifier="org.aperiodic.app",
           version=version["__version__"], info_plist={"NSHighResolutionCapable": True})
