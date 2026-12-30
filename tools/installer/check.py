"""Try the finished program on detector images as an Eiger writes them:

    python tools/installer/check.py dist/Aperiodic/Aperiodic

The images are those of the drawn crystal of tests/test_integrate.py, in HDF5 with each of the
compressions of Dectris' detectors. The program has to find the cell, and, as it reads the images
with several processes, to start copies of itself, which a Mac and Windows do in a way of their own.
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import h5py
import hdf5plugin
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from test_integrate import CELL, FAR, N, PIXEL, Q, WAVE, crystal_images  # noqa: E402

PACKED = [hdf5plugin.Bitshuffle(cname="lz4"), hdf5plugin.LZ4(), hdf5plugin.Bitshuffle(cname="zstd"),
          hdf5plugin.Zstd()]


def write_eiger(folder, images, name="cry"):
    """Dectris' master file and its data files, one for each compression."""
    parts = np.array_split(images.astype("<u4"), len(PACKED))
    with h5py.File(folder / f"{name}_master.h5", "w") as fh:
        def put(at, value, unit=None):
            fh[at] = value
            if unit:
                fh[at].attrs["units"] = unit
        fh.create_group("entry/data")
        for k, (part, how) in enumerate(zip(parts, PACKED), 1):
            data = f"{name}_data_{k:06d}.h5"
            with h5py.File(folder / data, "w") as out:
                out.create_dataset("entry/data/data", data=part, chunks=(1, *part.shape[1:]), **how)
            fh[f"entry/data/data_{k:06d}"] = h5py.ExternalLink(data, "/entry/data/data")
        det = "entry/instrument/detector/"
        for axis in "xy":
            put(det + axis + "_pixel_size", PIXEL / 1000, "m")
            put(det + "beam_center_" + axis, N / 2, "pixel")
        put(det + "detector_distance", FAR / 1000, "m")
        put("entry/instrument/beam/incident_wavelength", WAVE, "angstrom")
        put("entry/instrument/source/type", "tube")
        put("entry/sample/goniometer/omega", np.arange(len(images), dtype=float), "degree")
    return folder / f"{name}_master.h5"


def main(*program):
    version = subprocess.run([*program, "--version"], capture_output=True, text=True).stdout
    print(version)
    if "with the compiled loops" not in version:
        return "the program was made without the compiled loops: is there a Rust compiler?"
    with tempfile.TemporaryDirectory() as folder:
        master = write_eiger(Path(folder), crystal_images(count=60)[0])
        r = subprocess.run([*program, "integrate", str(master), "-o", str(Path(folder) / "cry"),
                            "--processes", "2"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace", timeout=600)
        print(r.stdout)
        if r.returncode:
            return f"the program ended with {r.returncode}"
        if "Cannot initialize" in r.stdout:
            return "complaints about compressions that are left out on purpose"
        project = (Path(folder) / "cry.yaml").read_text(encoding="utf-8")
        found = [[float(v) for v in re.search(rf"^{key}: \[(.*)\]", project, re.M)[1].split(",")]
                 for key in ("cell", "q")]
        print("cell", found[0], "q", found[1])
        if not np.allclose(found[0], CELL, atol=.03) or not np.allclose(found[1], Q, atol=.003):
            return "this is not the crystal that was drawn"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
