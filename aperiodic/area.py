"""Area detectors for powders: where the detector is, from the rings of a known sample.

The beam runs along z and meets the detector at `centre` (mm from the corner of the image), the
`distance` from the sample. The detector is turned about an axis in its own plane, which stands
`rotation` degrees from the rows of the image, by `tilt`; at zero it is perpendicular to the beam.
A ray is seen where it is absorbed, `depth` behind the surface on average, along the ray. `curve`
is for a detector that shows things farther out than they are: by curve (r / 100 mm)^2 at r from
the beam. The azimuth runs from the rows (+x) towards the columns (+y).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
import struct
import zlib

import numpy as np

from . import kernels
from .calibration import spacings
from .images import _bytes

DEG = 180 / np.pi

# Cells of the certificates of the standards (A, at 22.5 C), and what they hold.
STANDARDS = {
    "LaB6": ((4.156826,) * 3 + (90,) * 3, "P m -3 m", "SRM 660c"),
    "LaB6 660c": ((4.156826,) * 3 + (90,) * 3, "P m -3 m", "SRM 660c"),
    "LaB6 660b": ((4.156890,) * 3 + (90,) * 3, "P m -3 m", "SRM 660b"),
    "LaB6 660a": ((4.1569162,) * 3 + (90,) * 3, "P m -3 m", "SRM 660a"),
    "Si": ((5.431179,) * 3 + (90,) * 3, "F d -3 m:2", "SRM 640e"),
    "Si 640e": ((5.431179,) * 3 + (90,) * 3, "F d -3 m:2", "SRM 640e"),
    "Si 640c": ((5.4311946,) * 3 + (90,) * 3, "F d -3 m:2", "SRM 640c"),
    "Si 640b": ((5.430940,) * 3 + (90,) * 3, "F d -3 m:2", "SRM 640b"),
    "CeO2": ((5.411651,) * 3 + (90,) * 3, "F m -3 m", "SRM 674b"),
    "Al2O3": ((4.759091, 4.759091, 12.991779, 90, 90, 120), "R -3 c:H", "SRM 676a"),
    "AgBe": (58.380, None, "silver behenate, for small angles"),
}
FREE = ("x", "y", "distance", "tilt_x", "tilt_y")


def lines_of(sample, shortest):
    """d (A) of the lines of a standard or of (cell, space group), longest first."""
    cell, group = STANDARDS[sample][:2] if isinstance(sample, str) else sample
    if group is None:                   # layers: orders of one spacing
        d = cell / np.arange(1, 14)
        return d[d >= shortest]
    hkl, d = spacings(cell, group, shortest)
    if isinstance(sample, str) and sample.startswith("Si"):
        # atoms on 8a only: 222 and its like have nothing
        d = d[~((hkl.sum(1) % 4 == 2) & (hkl % 2 == 0).all(1))]
    return d


@dataclass
class Detector:
    x: float                            # mm, where the beam meets it
    y: float
    distance: float                     # mm, along the beam
    wavelength: float
    tilt_x: float = 0.0                 # degrees: the rotation vector of the tilt
    tilt_y: float = 0.0
    depth: float = 0.0                  # mm along the ray
    curve: float = 0.0                  # mm, at 100 mm from the beam
    pixel: tuple = (0.2, 0.2)           # mm: along a row, along a column
    size: tuple = (2048, 2048)          # pixels in a row, in a column

    @property
    def tilt(self):
        return math.hypot(self.tilt_x, self.tilt_y)

    @property
    def rotation(self):
        return math.degrees(math.atan2(self.tilt_y, self.tilt_x)) if self.tilt else 0.0

    @property
    def axes(self):
        """The unit vectors of the rows, the columns and the normal, as columns of a matrix."""
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(np.radians([self.tilt_x, self.tilt_y, 0])).as_matrix()

    def rays(self, x, y):
        """Unit vectors from the sample to the points (x, y) of the image (mm)."""
        R = self.axes
        x, y = np.asarray(x, float) - self.x, np.asarray(y, float) - self.y
        if self.curve:
            part = 1 - self.curve * 1e-4 * np.hypot(x, y)
            x, y = x * part, y * part
        P = (np.multiply.outer(x, R[:, 0]) + np.multiply.outer(y, R[:, 1])
             + [0, 0, self.distance])
        n = P / np.linalg.norm(P, axis=-1, keepdims=True)
        for _ in range(2 if self.depth else 0):
            n = P - self.depth * (n - (n @ R[:, 2])[..., None] * R[:, 2])
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return n

    def angles(self, x, y):
        """2theta and azimuth (degrees, 0 to 360) of points of the image (mm)."""
        n = self.rays(x, y)
        return (np.arctan2(np.hypot(n[..., 0], n[..., 1]), n[..., 2]) * DEG,
                np.arctan2(n[..., 1], n[..., 0]) * DEG % 360)

    def locate(self, tth, azimuth):
        """The points of the image (mm) that rays of these angles meet; nan where they miss."""
        t, a = np.radians(tth), np.radians(azimuth)
        n = np.stack(np.broadcast_arrays(np.sin(t) * np.cos(a), np.sin(t) * np.sin(a),
                                         np.cos(t)), -1)
        R = self.axes
        along = n @ R[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(along > 1e-6, self.distance * R[2, 2] / along, np.nan) + self.depth
        P = r[..., None] * n - [0, 0, self.distance]
        x, y = P @ R[:, 0], P @ R[:, 1]
        if self.curve:
            with np.errstate(invalid="ignore"):     # turned back on itself far outside: nan
                part = 2 / (1 + np.sqrt(1 - 4e-4 * self.curve * np.hypot(x, y)))
            x, y = x * part, y * part
        return x + self.x, y + self.y

    def inside(self, x, y, border=0.0):
        w, h = (s * p for s, p in zip(self.size, self.pixel))
        return (x > border) & (x < w - border) & (y > border) & (y < h - border)

    def widest(self):
        """The largest 2theta that the image holds."""
        w, h = (s * p for s, p in zip(self.size, self.pixel))
        t = np.linspace(0, 1, 101)
        o = np.zeros_like(t)
        return float(self.angles(np.r_[t * w, t * w, o, o + w],
                                 np.r_[o, o + h, t * h, t * h])[0].max())


def cake(image, detector, tth, azimuth, use=None, split=3):
    """The image in bins of 2theta (`tth`: first edge, width, number) and azimuth: the number of
    pixels in each bin, and the sums of their counts and of the squares of these, all (azimuth,
    2theta). Each pixel is shared out among the bins in split x split parts."""
    first, width, n = tth
    start, step, m = azimuth
    rows, cols = image.shape
    if kernels.loops is not None:
        R = detector.axes
        corner = np.array([0, 0, detector.distance]) - detector.x * R[:, 0] - detector.y * R[:, 1]
        out = np.zeros((m, n, 3))
        kernels.loops.cake(np.ascontiguousarray(image, np.float32),
                           None if use is None else np.ascontiguousarray(use, bool),
                           np.array([R[:, 0], R[:, 1], corner, R[:, 2],
                                     [detector.depth, *detector.pixel],
                                     [detector.x, detector.y, detector.curve]]),
                           (float(first), float(width), int(n)),
                           (float(start), float(step), int(m)), split, out)
        return out[..., 0], out[..., 1], out[..., 2]
    out = np.zeros((3, m, n))
    at = (np.arange(split) + 0.5) / split
    for low in range(0, rows, 128):
        high = min(low + 128, rows)
        x = (np.arange(cols)[:, None] + at).ravel() * detector.pixel[0]
        y = (np.arange(low, high)[:, None] + at).ravel() * detector.pixel[1]
        t, a = detector.angles(*np.meshgrid(x, y))
        i = np.floor((t - first) / width).astype(int)
        j = np.floor(((a - start) % 360) / step).astype(int)
        value = image[low:high].astype(float).repeat(split, 0).repeat(split, 1)
        ok = (i >= 0) & (i < n) & (j < m)
        if use is not None:
            ok &= use[low:high].repeat(split, 0).repeat(split, 1)
        k = j[ok] * n + i[ok]
        for power in range(3):
            out[power] += np.bincount(k, value[ok]**power, m * n).reshape(m, n)
    return tuple(out / split**2)


# Files -----------------------------------------------------------------------------------------
@dataclass
class Image:
    counts: np.ndarray                  # float32, [row, column]
    name: str
    pixel: tuple | None = None          # mm, if the file says it
    known: dict = field(default_factory=dict)   # wavelength (A), distance (mm), x, y (mm)
    use: np.ndarray | None = None       # pixels that count; None: all


def _tiff(path):
    data = Path(path).read_bytes()
    order = {b"II": "<", b"MM": ">"}.get(data[:2])
    if order is None or struct.unpack(order + "H", data[2:4])[0] != 42:
        raise ValueError(f"{path}: not a TIFF image")
    at = struct.unpack(order + "I", data[4:8])[0]
    kinds = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 11: "f", 12: "d"}
    tags = {}
    for k in range(struct.unpack_from(order + "H", data, at)[0]):
        tag, kind, n, _ = struct.unpack_from(order + "HHII", data, at + 2 + 12 * k)
        if kind not in kinds:
            continue
        form = f"{order}{n}s" if kind == 2 else order + kinds[kind] * n
        where = at + 10 + 12 * k
        if struct.calcsize(form) > 4:
            where = struct.unpack_from(order + "I", data, where)[0]
        tags[tag] = struct.unpack_from(form, data, where)
    cols, rows = tags[256][0], tags[257][0]
    if tags.get(277, (1,))[0] != 1 or 324 in tags:
        raise ValueError(f"{path}: only grey TIFF images in strips can be read, not coloured or "
                         "tiled ones")
    packed = tags.get(259, (1,))[0]
    if packed not in (1, 8, 32946) or tags.get(317, (1,))[0] != 1:
        raise ValueError(f"{path}: this compression of TIFF images is not read; save it without")
    parts = []
    strips = tags[273]
    sizes = tags.get(279) or (len(data) - strips[0],)
    for start, size in zip(strips, sizes):
        part = data[start:start + size]
        parts.append(part if packed == 1 else zlib.decompress(part))
    bits, form = tags.get(258, (1,))[0], tags.get(339, (1,))[0]
    code = {1: "u", 2: "i", 3: "f"}.get(form, "u") + str(bits // 8)
    if code not in ("u1", "u2", "u4", "i1", "i2", "i4", "f4", "f8"):
        raise ValueError(f"{path}: TIFF images of {bits} bits are not read")
    counts = np.frombuffer(b"".join(parts), order + code, rows * cols).reshape(rows, cols)
    pixel, known = None, {}
    note = b" ".join(v[0] for t, v in tags.items() if t in (270, 305) and v).decode("latin1")
    m = re.search(r"Pixel_size\s+([\d.e+-]+)\s*m\s*x\s*([\d.e+-]+)\s*m", note)
    if m:                               # Dectris writes the header of its CBF files here
        pixel = tuple(1e3 * float(v) for v in m.groups())
    beside = Path(str(path) + ".metadata")
    if beside.exists():                 # of QXRD, which runs detectors of Perkin-Elmer
        note = beside.read_text("latin1")
        for name, key in (("Distance", "distance"), ("Wavelength", "wavelength")):
            m = re.search(rf"^{name}=([\d.eE+-]+)\s*$", note, re.M)
            if m and float(m.group(1)) > 0:
                known[key] = float(m.group(1))
        m = [re.search(rf"^detector{k}PixelSize=([\d.]+)", note, re.M) for k in "XY"]
        if all(m):
            pixel = tuple(float(v.group(1)) / 1000 for v in m)
    if data[1028:1031] == b"MMX" and pixel is None:     # marCCD: nm, in a header of its own.
        # Its distance and wavelength are what was typed in, often long ago: not used.
        pixel = tuple(v / 1e6 for v in struct.unpack_from("<2i", data, 1796))
        pixel = pixel if min(pixel) > 0 else None
    return Image(counts.astype(np.float32), Path(path).name, pixel, known)


def _ge(path):
    """General Electric's detectors: a header of 8192 bytes, then frames of 2048 x 2048."""
    data = np.fromfile(path, "<u2", offset=8192)
    n = len(data) // 2048**2
    if n < 1 or len(data) % 2048**2:
        raise ValueError(f"{path}: not an image of a GE detector")
    counts = data.reshape(n, 2048, 2048).astype(np.float32).sum(0)
    return Image(counts, Path(path).name, (0.2, 0.2))


def _unpack(data, cols, rows):
    """The compression of mar345 images (CCP4's PCK): differences from a mean of neighbours, in
    blocks with their own number of bits."""
    if kernels.loops is not None:
        out = np.empty((rows, cols), np.float32)
        if not kernels.loops.pck(data, out):
            raise ValueError("the image ends too early")
        return out
    bits = (0, 4, 5, 6, 7, 8, 16, 32)
    n = cols * rows
    piece, low, have = 0, 0, 0
    out = [0] * n

    def take(k):
        nonlocal piece, low, have
        while have < k:
            more = data[low:low + 64]
            if not more:
                raise ValueError("the image ends too early")
            piece |= int.from_bytes(more, "little") << have
            have += 8 * len(more)
            low += len(more)
        v = piece & ((1 << k) - 1)
        piece >>= k
        have -= k
        return v

    i = 0
    while i < n:
        count, size = 1 << take(3), bits[take(3)]
        for _ in range(min(count, n - i)):
            v = take(size) if size else 0
            if size and v >> (size - 1):
                v -= 1 << size
            if i > cols:
                mean = out[i - 1] + out[i - cols + 1] + out[i - cols] + out[i - cols - 1] + 2
                v += mean // 4 if mean >= 0 else -(-mean // 4)
            elif i:
                v += out[i - 1]
            v &= 0xffff                 # the means are those of signed numbers of two bytes
            out[i] = v - 0x10000 if v & 0x8000 else v
            i += 1
    return (np.array(out).reshape(rows, cols) & 0xffff).astype(np.float32)


def _mar(path):
    """Image plates of mar research."""
    data = Path(path).read_bytes()
    head = np.frombuffer(data, "<i4", 16)
    order = "<" if head[0] == 1234 else ">"
    head = np.frombuffer(data, order + "i4", 16)
    m = re.search(rb"CCP4 packed image, X: *(\d+), Y: *(\d+)\n", data[4096:])
    if head[0] != 1234 or not m:
        raise ValueError(f"{path}: not an image of a mar345")
    cols, rows = int(m.group(1)), int(m.group(2))
    counts = _unpack(data[4096 + m.end():], cols, rows)
    high = np.frombuffer(data, order + "i4", 2 * int(head[2]), 4096).reshape(-1, 2)
    # brighter than the two bytes of a pixel hold; numbered from one
    counts.reshape(-1)[high[:, 0] - 1] = high[:, 1]
    # the plate is round: nothing was measured in the corners
    x, y = (2 * np.arange(n) + 1 - n for n in (cols, rows))
    plate = (x / cols)**2 + ((y / rows)**2)[:, None] < 0.997
    return Image(counts, Path(path).name, (int(head[6]) / 1000, int(head[7]) / 1000),
                 {"wavelength": int(head[8]) / 1e6, "distance": int(head[9]) / 1000}, plate)


EDF = {"signedbyte": "i1", "unsignedbyte": "u1", "signedshort": "i2", "unsignedshort": "u2",
       "signedinteger": "i4", "unsignedinteger": "u4", "signedlong": "i4", "unsignedlong": "u4",
       "signed64": "i8", "unsigned64": "u8", "float": "f4", "floatvalue": "f4", "real": "f4",
       "double": "f8", "doublevalue": "f8"}


def _edf(path):
    """The ESRF's data format: a header between braces before each image; those of a file with
    several are added up."""
    data, at, total = _bytes(path), 0, None
    while (m := re.compile(rb"\s*\{(.*?)\}[^\n{]*\n", re.S).match(data, at)) is not None:
        head = {k.strip().lower(): v.strip() for k, v in
                re.findall(r"([^=;]+)=([^;]*);", m.group(1).decode("latin1"))}
        kind = EDF.get(head.get("datatype", "").lower())
        if kind is None or "dim_1" not in head or "dim_2" not in head:
            raise ValueError(f"{path}: an EDF image of numbers {head.get('datatype', '?')} "
                             "is not read")
        if head.get("compression", "none").lower() not in ("none", "nocompression", ""):
            raise ValueError(f"{path}: compressed EDF images are not read")
        cols, rows = int(head["dim_1"]), int(head["dim_2"])
        order = ">" if head.get("byteorder", "").lower().startswith("high") else "<"
        start, size = m.end(), cols * rows * int(kind[1])
        if start + size > len(data):
            raise ValueError(f"{path}: the image ends too early")
        counts = np.frombuffer(data, order + kind, cols * rows, start).reshape(rows, cols)
        total = counts.astype(np.float32) + (0 if total is None else total)
        at, first = start + size, head if at == 0 else first
    if total is None:
        raise ValueError(f"{path}: not an EDF image")

    def number(*names):
        for name, unit in names:
            try:
                if (v := float(first[name.lower()].split()[0]) * unit) > 0:
                    return v
            except (KeyError, ValueError, IndexError):
                pass
    # metres in the headers of the ESRF; other writers have microns, millimetres and Angstrom
    pixel = [number((f"PSize_{k}", 1e3), (f"pixel_size_{x}", 1e-3))
             for k, x in ((1, "x"), (2, "y"))]
    long = number(("WaveLength", 1))
    known = {"wavelength": long and (long * 1e10 if long < 1e-7 else long),
             "distance": number(("SampleDistance", 1e3), ("refined_distance", 1e3))}
    for k, x in ((1, "x"), (2, "y")):
        if pixel[k - 1]:
            known[x] = number((f"Center_{k}", pixel[k - 1]), (f"beam_center_{x}", 1))
    return Image(total, Path(path).name, tuple(pixel) if all(pixel) else None,
                 {k: v for k, v in known.items() if v})


def _raxis(path):
    """Rigaku's image plates: a header of one record, then a record for each row."""
    data = _bytes(path)
    order = next((o for o in "><" if len(data) > 1400
                  and all(0 < v < 20000 for v in struct.unpack_from(o + "2i", data, 768))), None)
    if order is None:
        raise ValueError(f"{path}: not an image of an R-AXIS")
    cols, rows = struct.unpack_from(order + "2i", data, 768)
    pixel = struct.unpack_from(order + "2f", data, 776)
    record, = struct.unpack_from(order + "i", data, 784)
    ratio, = struct.unpack_from(order + "f", data, 800)
    if struct.unpack_from(order + "i", data, 448)[0] == 1:
        raise ValueError(f"{path}: a curved image plate; only flat ones can be used")
    record = record if 2 * cols <= record < 1e6 else 2 * cols
    if len(data) < 1400 + record * rows:
        raise ValueError(f"{path}: the image ends too early")
    v = np.frombuffer(data, order + "u2", record // 2 * rows, len(data) - record * rows)
    v = v.reshape(rows, -1)[:, :cols].astype(np.float32)
    # the highest bit says that the rest was divided
    counts = np.where(v >= 2**15, (v - 2**15) * (ratio if 1 < ratio < 1e4 else 8), v)
    known = {"wavelength": struct.unpack_from(order + "f", data, 292)[0],
             "distance": struct.unpack_from(order + "f", data, 344)[0]}
    return Image(counts, Path(path).name, tuple(pixel) if min(pixel) > 0 else None,
                 {k: float(v) for k, v in known.items() if 0.01 < v < 1e4})


def _picture(path):
    """PNG and the like, which say nothing of the measurement."""
    try:
        from PIL import Image as pictures
    except ImportError as e:
        raise ValueError(f"{path}: needs the package pillow, which comes with matplotlib") from e
    counts = np.asarray(pictures.open(path))
    if counts.ndim == 3:                # grey, saved as if it had colours
        if np.ptp(counts[..., :3].astype(int), axis=2).any():
            raise ValueError(f"{path}: a coloured picture, not what a detector counted")
        counts = counts[..., 0]
    return Image(counts.astype(np.float32), Path(path).name)


def _of_scan(path):
    """What images.py reads for single crystals, taken as one image."""
    from .images import open_scans
    scan = open_scans([str(path)])[0]
    counts = np.asarray(scan.read(scan.frames[0]), np.float32)
    for frame in scan.frames[1:]:
        counts = counts + scan.read(frame)
    pixel = tuple(float(np.linalg.norm(v)) for v in (scan.fast, scan.slow))
    along = float(scan.origin @ scan.normal)
    known = {"wavelength": scan.wavelength, "distance": along}
    use = counts >= 0
    if scan.bad is not None:
        use &= ~scan.bad
    return Image(counts, Path(path).name, pixel, known, use if not use.all() else None)


def read(path, pixel=None, turned=None):
    """An image. `pixel` (mm) is needed where the file does not hold it; `turned` is one of
    "x", "y", "xy" to mirror it along its rows, its columns or both, or has a "t" to exchange
    them first."""
    name = str(path).lower()
    start = _bytes(path, 600)
    if start[:2] in (b"II", b"MM"):
        image = _tiff(path)
    elif re.search(r"\.ge\d*$", name):
        image = _ge(path)
    elif start[:4] in (struct.pack("<i", 1234), struct.pack(">i", 1234)):
        image = _mar(path)
    elif start.lstrip()[:1] == b"{" and b"HEADER_BYTES" not in start:
        image = _edf(path)
    elif start.upper().startswith((b"RAXIS", b"R-AXIS", b"RAPID")):
        image = _raxis(path)
    elif start.startswith((b"\x89PNG", b"\xff\xd8\xff")):
        image = _picture(path)
    else:
        image = _of_scan(path)
    if pixel is not None:
        image.pixel = tuple(np.broadcast_to(np.asarray(pixel, float), 2).tolist())
    if not (there := np.isfinite(image.counts)).all():      # as image-combine marks pixels
        image.counts = np.where(there, image.counts, 0)
        image.use = there if image.use is None else image.use & there
    if image.pixel is None:
        raise ValueError(f"{path} does not say how large its pixels are: give --pixel (mm)")
    for part in ("counts", "use"):
        v = getattr(image, part)
        if v is None or not turned:
            continue
        v = v.T if "t" in turned else v
        v = v[:, ::-1] if "x" in turned else v
        setattr(image, part, np.ascontiguousarray(v[::-1] if "y" in turned else v))
    if turned and "t" in turned:
        image.pixel = image.pixel[::-1]
    return image


# The rings -------------------------------------------------------------------------------------
def middle(image, detector, use=None):
    """Where rings are centred: the point about which the image looks most the same when it is
    turned by half (mm). Good enough to start from, also for the ellipses of a tilted one. Pixels
    out of `use` count as neither bright nor dark: a round detector has a middle of its own."""
    step = max(1, min(image.shape) // 512)
    rows, cols = (s // step * step for s in image.shape)
    blocks = rows // step, step, cols // step, step
    small = image[:rows, :cols].reshape(blocks).mean((1, 3))
    there = np.ones(small.shape, bool)
    if use is not None:
        there = use[:rows, :cols].reshape(blocks).all((1, 3))
        there = there if there.any() else np.ones(small.shape, bool)
    low, high = np.percentile(small[there], (20, 99))
    small = np.sqrt(np.clip(small - low, 0, max(high - low, 1e-9)))
    small = np.where(there, small - small[there].mean(), 0)
    shape = [2 * s for s in small.shape]
    F = np.fft.rfft2(small, shape)
    like = np.fft.irfft2(F * F, shape)
    # few pixels overlap where the middle is near an edge
    j, i = np.unravel_index(like.argmax(), like.shape)
    return (i + 1) / 2 * step * detector.pixel[0], (j + 1) / 2 * step * detector.pixel[1]


def _tops(profile, least):
    """Maxima of a profile that stand out of its surroundings: places and heights over noise."""
    from scipy.ndimage import median_filter, uniform_filter1d
    level = median_filter(profile, 61, mode="nearest")
    noise = 1.4826 * median_filter(np.abs(profile - level), 101, mode="nearest") + 1e-9
    seen = uniform_filter1d((profile - level) / noise, 3)
    top = np.r_[False, (seen[1:-1] > seen[:-2]) & (seen[1:-1] >= seen[2:]), False]
    i = np.nonzero(top & (seen > least))[0]
    return i, seen[i]


def trace(image, detector, centre, use=None, least=6.0, step=1.0):
    """The rings around `centre` followed from ray to ray: for each its points (mm), innermost
    first. Only those that go round at least half of the way are kept."""
    size = min(detector.pixel)
    far = np.hypot(*(np.multiply(detector.size, detector.pixel))) / size
    flat = replace(detector, x=centre[0], y=centre[1], distance=1e6 * size, tilt_x=0.0, tilt_y=0.0,
                   depth=0.0)
    one = math.degrees(1e-6)            # one pixel, seen from so far
    n = int(far)
    count, total, _ = cake(image, flat, (0, one, n), (0, step, round(360 / step)), use, split=1)
    rays = []
    for c, s in zip(count, total):
        there = c > 0
        if there.sum() < 80:
            rays.append((np.zeros(0), np.zeros(0)))
            continue
        k = np.arange(n)
        i, seen = _tops(np.interp(k, k[there], s[there] / c[there]), least)
        ok = there[i] & (i > 5)
        rays.append((i[ok] + 0.5, seen[ok]))
    # follow: each chain expects to go on as it went
    chains, done = [], []
    for j in list(range(len(rays))) + list(range(len(rays))):
        r, seen = rays[j]
        free = np.ones(len(r), bool)
        for chain in sorted(chains, key=lambda c: -len(c)):
            (j0, r0) = chain[-1]
            gap = (j - j0) % len(rays)
            back = chain[-min(len(chain), 6)]
            turned = max(1, (j0 - back[0]) % len(rays))
            slope = (r0 - back[1]) / turned if len(chain) > 3 else 0.0
            near = np.abs(r - r0 - slope * gap) if len(r) else np.zeros(0)
            near = np.where(free, near, np.inf)
            if len(near) and near.min() < 2 + 0.006 * r0 * gap:
                k = near.argmin()
                chain.append((j, r[k]))
                free[k] = False
        done += [c for c in chains if (j - c[-1][0]) % len(rays) > 8]
        chains = [c for c in chains if (j - c[-1][0]) % len(rays) <= 8]
        chains += [[(j, v)] for v in r[free]]
    rings = []
    for chain in sorted(done + chains, key=lambda c: -len(c)):
        points = dict(chain)            # a second round goes over the first
        if len(points) < len(rays) / 2:
            continue
        j, r = np.array(sorted(points)), np.array([points[k] for k in sorted(points)])
        if any(len(set(j) & set(a)) and np.median(np.abs(
                r - np.interp(j, a, b, period=len(rays)))) < 3 for a, b in rings):
            continue
        rings.append((j, r))
    out = []
    for j, r in sorted(rings, key=lambda c: np.median(c[1])):
        a = np.radians((j + 0.5) * step)
        out.append(np.c_[centre[0] + r * size * np.cos(a), centre[1] + r * size * np.sin(a)])
    return out


def _angle_of(wavelength, d):
    s = wavelength / 2 / np.asarray(d, float)
    return 2 * DEG * np.arcsin(np.where(s < 1, s, np.nan))


def _settle(detector, free, points, d, weights=None, loss="soft_l1", scale=1.0):
    """The detector whose rays through `points` (mm) have the angles that lines of `d` ask for:
    the distances left between them, in pixels, are made small."""
    from scipy.optimize import least_squares
    start = np.array([getattr(detector, k) for k in free], float)
    size = min(detector.pixel)
    natural = {"x": size, "y": size, "distance": detector.distance * 1e-3, "tilt_x": 0.1,
               "tilt_y": 0.1, "wavelength": detector.wavelength * 1e-3, "depth": 0.1}
    unit = np.array([natural[k] for k in free])
    w = 1.0 if weights is None else weights

    def off(p):
        there = replace(detector, **dict(zip(free, map(float, start + p * unit))))
        if there.distance <= 0 or there.wavelength <= 0 or there.tilt > 85:
            return np.full(len(d), 1e3)
        t = there.angles(points[:, 0], points[:, 1])[0]
        one = DEG * size / there.distance
        return np.nan_to_num((t - _angle_of(there.wavelength, d)) / one * w, nan=1e3)

    r = least_squares(off, np.zeros(len(free)), loss=loss, f_scale=scale, x_scale="jac",
                      method="trf", tr_solver="lsmr", max_nfev=60)
    found = replace(detector, **dict(zip(free, map(float, start + r.x * unit))))
    return found, off(r.x), r.jac * (1 / unit)


def _first(detector, free, ring, d):
    """All places of the detector for which one ring is the line d: the two directions in which it
    can be tilted look alike."""
    x, y = ring.mean(0)
    spread = np.linalg.eigh(np.cov((ring - [x, y]).T))
    ratio = math.sqrt(spread[0][0] / spread[0][1])
    t = float(_angle_of(detector.wavelength, d))
    radius = math.sqrt(2 * spread[0][0])
    base = replace(detector, x=x, y=y, tilt_x=0.0, tilt_y=0.0)
    if "distance" in free:
        base.distance = radius / math.tan(math.radians(t))
    elif "wavelength" in free:
        base.wavelength = 2 * d * math.sin(math.atan(radius / detector.distance) / 2)
    out = []
    tilts = [0.0] if ratio > 0.995 else [math.degrees(math.acos(ratio)) * s for s in (1, -1)]
    across = spread[1][:, 0]            # the short axis is the one about which it is turned
    for tilt in tilts:
        start = replace(base, tilt_x=tilt * across[0], tilt_y=tilt * across[1])
        few = ring[::4] if len(ring) > 100 else ring
        found, left, _ = _settle(start, free, few, np.full(len(few), d))
        out.append((found, np.sqrt(np.mean(np.minimum(np.abs(left), 20)**2))))
    return out


def recognise(detector, free, rings, lines, about=None):
    """Which line of the sample is each ring: the detector for which most of the lines have one.
    `free` are its terms not known yet; the distance is within a tenth of `about`, if given."""
    first = [k for k in FREE + ("wavelength",) if k in free]
    best = None
    for ring in rings[:5]:
        for d in lines[:5]:
            for found, left in _first(detector, first, ring, d):
                if left > 5 or about and abs(found.distance / about - 1) > 0.1:
                    continue
                one = DEG * min(detector.pixel) / found.distance
                seen, fits = [], []
                for r in rings:
                    t = found.angles(r[:, 0], r[:, 1])[0]
                    seen.append(np.median(t))
                    fits.append(1.4826 * np.median(np.abs(t - seen[-1])) / one)
                want = _angle_of(found.wavelength, lines)
                want = want[np.nan_to_num(want, nan=1e9) < max(seen) + 2 * one]
                if not len(want):
                    continue
                gap = np.abs(np.subtract.outer(want, seen))
                near = gap.min(1) < np.maximum(2 * one, 0.002 * want)
                # rings that go with lines, less the lines without a ring and what is uneven
                score = near.sum() - 0.7 * (~near).sum() - 0.1 * np.median(fits)
                if best is None or score > best[0]:
                    best = score, found, near.sum()
    if best is None or best[2] < min(2, len(rings)):
        raise ValueError("the rings of the image do not fit the lines of this sample: give the "
                         "wavelength and distance, the beam's place, or points on a ring")
    return best[1]


def assign(detector, rings, lines):
    """The points of the rings that lie on a line, and the d of that line."""
    points, ds = [], []
    want = _angle_of(detector.wavelength, lines)
    one = DEG * min(detector.pixel) / detector.distance
    for r in rings:
        t = np.median(detector.angles(r[:, 0], r[:, 1])[0])
        k = np.nanargmin(np.abs(want - t))
        if abs(want[k] - t) < max(3 * one, 0.003 * t):
            points.append(r)
            ds.append(np.full(len(r), lines[k]))
    return np.concatenate(points), np.concatenate(ds)


def fit_tops(t, y, middle, width):
    """Gaussians on straight backgrounds, one for each row of y (rows, points) over t: their
    middles, the esds of these from what is left, heights over noise, widths (sigma) and areas."""
    rows = len(y)
    weight = np.isfinite(y).astype(float)
    y = np.nan_to_num(y)
    u = t - t.mean(1, keepdims=True)
    width = np.full(rows, float(width))
    c = np.asarray(middle, float) - t.mean(1)
    limit = np.ptp(t, axis=1) / 2

    def basis(c, s):
        g = np.exp(-0.5 * ((u - c[:, None]) / s[:, None])**2)
        return np.stack([g, np.ones_like(u), u], 2)

    def linear(c, s):
        B = basis(c, s)
        N = np.einsum("rpi,rp,rpj->rij", B, weight, B) + 1e-12 * np.eye(3)
        a = np.linalg.solve(N, np.einsum("rpi,rp,rp->ri", B, weight, y)[..., None])[..., 0]
        left = y - np.einsum("rpi,ri->rp", B, a)
        return a, left, (weight * left**2).sum(1), B[..., 0]

    a, left, chi, g = linear(c, width)
    damp = np.full(rows, 1e-2)
    for _ in range(25):
        z = (u - c[:, None]) / width[:, None]
        D = np.stack([a[:, :1] * g * z / width[:, None], a[:, :1] * g * z**2 / width[:, None], g,
                      np.ones_like(u), u], 2)
        N = np.einsum("rpi,rp,rpj->rij", D, weight, D)
        diag = np.einsum("rii->ri", N) + 1e-12
        step = np.linalg.solve(N + (damp[:, None] * diag)[:, :, None] * np.eye(5)
                               + 1e-12 * np.eye(5),
                               np.einsum("rpi,rp,rp->ri", D, weight, left)[..., None])[..., 0]
        c1 = np.clip(c + step[:, 0], -limit, limit)
        w1 = np.clip(width + step[:, 1], width / 2, width * 2)
        w1 = np.clip(w1, limit * 0.02, limit)
        a1, left1, chi1, g1 = linear(c1, w1)
        better = chi1 <= chi
        for old, new in ((c, c1), (width, w1), (a, a1), (left, left1), (chi, chi1), (g, g1)):
            old[better] = new[better]
        damp = np.where(better, damp / 5, damp * 10)
        if (np.abs(step[:, 0]) < 1e-3 * width).all():
            break
    noise = np.sqrt(chi / np.maximum(weight.sum(1) - 5, 1))
    inverse = np.linalg.inv(N + np.eye(5) * 1e-9 * np.maximum(diag.max(1), 1e-9)[:, None, None])
    return (c + t.mean(1), noise * np.sqrt(np.maximum(inverse[:, 0, 0], 0)),
            a[:, 0] / np.maximum(noise, 1e-9), width, a[:, 0] * width * math.sqrt(2 * np.pi))


@dataclass
class Picks:
    """Where the rings are: for each line and each part of the azimuth one point."""
    line: np.ndarray                    # its number among the lines
    azimuth: np.ndarray                 # degrees
    points: np.ndarray                  # mm on the image
    tth: np.ndarray                     # degrees, with the detector they were measured with
    esd: np.ndarray                     # pixels
    height: np.ndarray                  # over the noise
    width: np.ndarray                   # degrees, sigma
    error: np.ndarray                   # the esd in degrees
    area: np.ndarray                    # counts times degrees


def pick(image, detector, lines, use=None, step=2.0, reach=10.0, least=5.0):
    """The points of the rings at `lines` (d), looked for within `reach` pixels. Rings nearer to
    each other than that are looked for up to half of the way; the ones too near are left out."""
    size = min(detector.pixel)
    one = DEG * size / detector.distance        # degrees 2theta of one pixel, near the beam
    want = _angle_of(detector.wavelength, lines)
    widest = detector.widest()
    ok = np.isfinite(want) & (want < widest)
    number, want = np.nonzero(ok)[0], want[ok]
    if not len(want):
        raise ValueError("no ring of this sample lies on the image")
    # a pixel is a smaller angle far from the beam, and the more so if the detector is tilted
    fine = 0.5 * one
    first = max(want[0] - (reach + 5) * one, 0.0)
    n = int((min(want[-1] + (reach + 5) * one, widest) - first) / fine) + 1
    m = round(360 / step)
    count, total, _ = cake(image, detector, (first, fine, n), (0, 360 / m, m), use)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(count > 0.2, total / count, np.nan)
    centre = first + (np.arange(n) + 0.5) * fine
    full = np.median(count, 0)
    azimuth = (np.arange(m) + 0.5) * 360 / m
    between = np.r_[np.inf, np.diff(want), np.inf]
    out = []
    for k, t in enumerate(want):
        room = min(reach * one, 0.45 * between[k], 0.45 * between[k + 1])
        # one pixel in 2theta where this ring is
        x, y = detector.locate(np.array([t]), azimuth[:, None])
        local = np.hypot(*(np.subtract(a, b) for a, b in zip(
            detector.locate(np.array([t + one]), azimuth[:, None]), (x, y)))) / size
        room = max(room, 0.0)
        if room < 3 * one / max(np.nanmedian(local), 1e-9):
            continue
        i = np.nonzero(np.abs(centre - t) <= room)[0]
        if len(i) < 8:
            continue
        there = detector.inside(x[:, 0], y[:, 0], 2 * size)
        there &= (count[:, i] > 0.2 * full[i]).mean(1) > 0.8
        j = np.nonzero(there)[0]
        if not len(j):
            continue
        part = mean[np.ix_(j, i)]
        smooth = np.nan_to_num(part, nan=-np.inf)
        guess = centre[i][smooth.argmax(1)]
        T = np.broadcast_to(centre[i], part.shape)
        c, esd, high, width, area = fit_tops(T, part, guess, max(room / 5, 1.2 * fine))
        # nothing is narrower than the pixels, whose own sigma is 0.29 of their size
        good = (high > least) & (np.abs(c - t) < 0.9 * room) & (width < 0.6 * room)
        good &= width > 0.25 * one / local[j, 0]
        px, py = detector.locate(c, azimuth[j])
        out.append((np.full(good.sum(), number[k]), azimuth[j][good], np.c_[px, py][good],
                    c[good], np.maximum(esd * local[j, 0] / one, 0.01)[good], high[good],
                    width[good], esd[good], area[good]))
    if not out or not sum(len(o[0]) for o in out):
        raise ValueError("no ring of this sample stands out of the image where it is expected")
    return Picks(*(np.concatenate(v) for v in zip(*out)))


@dataclass
class Fit:
    """Detectors as their rings say, one for each image."""
    detectors: list
    esds: list                          # of each, a dict
    picks: list
    missed: list                        # pixels, for each pick: seen farther out than calculated
    weights: list
    shared: dict                        # terms common to all images: (value, esd)
    goof: float
    names: list = field(default_factory=list)

    def rms(self, k):
        w = self.weights[k] > 0
        return float(np.sqrt(np.mean(self.missed[k][w]**2))) if w.any() else np.nan


def adjust(detectors, picks, lines, own, shared=(), cycles=30, outlier=6.0):
    """Least squares of the detectors on the points of their rings. `own` are the terms free for
    each image, `shared` the ones common to all; "shift" there is what must be added to all of
    the distances as they are given."""
    detectors = [replace(d) for d in detectors]
    steps = {"x": 1e-2, "y": 1e-2, "distance": 1e-2, "shift": 1e-2, "tilt_x": 1e-3,
             "tilt_y": 1e-3, "wavelength": 1e-6, "depth": 1e-3, "curve": 1e-3}
    place = {("own", k, name): None for k in range(len(detectors)) for name in own}
    place.update({("shared", 0, name): None for name in shared})
    place = {key: i for i, key in enumerate(place)}
    shift = 0.0
    n = len(place)

    def moved(d, name, by):
        name = "distance" if name == "shift" else name
        return replace(d, **{name: float(getattr(d, name) + by)})

    def missed(d, p):
        t = d.angles(p.points[:, 0], p.points[:, 1])[0]
        return (t - _angle_of(d.wavelength, lines[p.line])) / p.one

    for p, d in zip(picks, detectors):
        x, y = d.locate(p.tth, p.azimuth)
        # degrees 2theta that one pixel is at each point, across the ring
        x1, y1 = d.locate(p.tth + 1e-3, p.azimuth)
        p.one = 1e-3 * min(d.pixel) / np.maximum(np.hypot(x1 - x, y1 - y), 1e-9)
    floor, before = 0.05, np.inf
    for cycle in range(cycles):
        r = [missed(d, p) for d, p in zip(detectors, picks)]
        both = np.concatenate(r)
        middle = 1.4826 * np.median(np.abs(both))
        floor = max(middle, 0.01)
        w = []
        for v, p in zip(r, picks):
            s = np.hypot(p.esd, floor)
            own_s = max(1.4826 * np.median(np.abs(v)), floor)
            z = v / np.hypot(p.esd, own_s)
            w.append(np.where(np.abs(z) < outlier, 1 / np.maximum(s, 1e-9)**2, 0.0))
        N, g = np.zeros((n, n)), np.zeros(n)
        for k, (d, p) in enumerate(zip(detectors, picks)):
            names = [("own", k, a) for a in own] + [("shared", 0, a) for a in shared]
            at = [place[a] for a in names]
            D = np.stack([(missed(moved(d, a[2], steps[a[2]]), p)
                           - missed(moved(d, a[2], -steps[a[2]]), p)) / (2 * steps[a[2]])
                          for a in names], 1)
            N[np.ix_(at, at)] += (D * w[k][:, None]).T @ D
            g[at] -= D.T @ (w[k] * r[k])
        size = np.sqrt(np.maximum(np.diag(N), 1e-300))
        values, vectors = np.linalg.eigh(N / np.outer(size, size))
        if values[0] < 1e-12 * values[-1]:
            raise ValueError("these rings do not determine all of the terms: free fewer, or give "
                             "more images")
        inverse = vectors / values @ vectors.T / np.outer(size, size)
        step = inverse @ g
        for k in range(len(detectors)):
            for name in own:
                detectors[k] = moved(detectors[k], name, step[place["own", k, name]])
            for name in shared:
                detectors[k] = moved(detectors[k], name, step[place["shared", 0, name]])
        if "shift" in shared:
            shift += step[place["shared", 0, "shift"]]
        if (np.abs(step) < 1e-3 * np.sqrt(np.diag(inverse))).all() and cycle > 2:
            break
    r = [missed(d, p) for d, p in zip(detectors, picks)]
    chi = sum((a * b**2).sum() for a, b in zip(w, r))
    used = sum((a > 0).sum() for a in w)
    goof = math.sqrt(chi / max(used - n, 1))
    esd = goof * np.sqrt(np.diag(inverse))
    esds = [{name: float(esd[place["own", k, name]]) for name in own}
            for k in range(len(detectors))]
    values = {}
    for name in shared:
        v = shift if name == "shift" else getattr(detectors[0], name)
        values[name] = float(v), float(esd[place["shared", 0, name]])
    return Fit(detectors, esds, picks, r, w, values, goof)


def start_of(image, wavelength=None, distance=None, x=None, y=None, given=None):
    """A detector as the file and the user describe it, and which of its terms nobody did."""
    known = {**image.known, **{k: v for k, v in (("wavelength", wavelength),
                                                 ("distance", distance)) if v}}
    size = image.counts.shape[::-1]
    d = Detector(size[0] * image.pixel[0] / 2 if x is None else x,
                 size[1] * image.pixel[1] / 2 if y is None else y,
                 known.get("distance", 0.0), known.get("wavelength", 0.0), pixel=image.pixel,
                 size=size)
    return d, [k for k in ("distance", "wavelength") if not known.get(k)]


def _best(image, start, free, ring, lines, about, use):
    """Which line one given ring is: that with which the image has most of the other ones."""
    best = None
    first = [k for k in FREE + ("wavelength",) if k in free]
    for d in lines[:8]:
        for found, left in _first(start, first, ring, d):
            if left > 5 or about and abs(found.distance / about - 1) > 0.1:
                continue
            want = _angle_of(found.wavelength, lines[:12])
            want = want[np.isfinite(want)]
            there = found.inside(*found.locate(want[:, None], np.arange(2, 360, 5.0)))
            try:
                picks = pick(image, found, lines[:12], use, 5.0, 6.0)
            except ValueError:
                continue
            miss = np.abs(picks.tth - _angle_of(found.wavelength, lines[picks.line]))
            seen = (miss < 2 * DEG * min(found.pixel) / found.distance).sum()
            score = seen - 0.5 * (there.sum() - seen)
            if best is None or score > best[0]:
                best = score, found
    if best is None:
        raise ValueError("these points are on no ring of this sample")
    return best[1]


def calibrate(image, start, lines, free, centre=None, use=None, ring=None, step=2.0, reach=10.0,
              fixed=False, about=None):
    """The detector of one image. `free`: what is refined, `ring` some points of any one ring
    (mm), where the program does not find them. With `fixed` the start is good already."""
    detector = start
    if not fixed:
        if ring is None:
            rings = trace(image, start, centre or middle(image, start, use), use)
            if not rings:
                raise ValueError("no rings were found that go half round: give the beam's place "
                                 "or points on a ring")
        else:
            rings = [np.asarray(ring, float)]
        first = [k for k in ("x", "y", "tilt_x", "tilt_y", "distance", "wavelength")
                 if k in free]
        if "distance" in first and "wavelength" in first:
            first.remove("distance" if start.distance else "wavelength")
        if ring is not None:
            detector = _best(image, start, first, rings[0], lines, about, use)
        else:
            detector = recognise(start, first, rings, lines, about)
            points, d = assign(detector, rings, lines)
            detector, _, _ = _settle(detector, first, points, d)
    near = max(reach / 2, 4.0)
    for far, terms in ((reach, [k for k in free if k not in ("depth", "curve")]), (near, free),
                       (near, free)):
        picks = pick(image, detector, lines, use, step, far)
        fit = adjust([detector], [picks], lines, terms)
        detector = fit.detectors[0]
    return fit
