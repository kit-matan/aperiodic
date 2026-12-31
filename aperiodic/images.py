"""Detector images: what the files hold and where each pixel and each angle is in space.

A `Scan` is a run of images taken while one axis turns. A vector x of the crystal (1/A) stands
in the laboratory at

    r(phi) = outer . turn(axis, phi) . inner . x

where `inner` holds the axes the turning one carries and `outer` those that carry it; the
incident beam runs along `beam`, and the pixel (i, j), fast index first, lies at
`origin` + (i + 1/2) `fast` + (j + 1/2) `slow` from the crystal (mm). The readers below fill this
in from the headers of the files:

* Bruker .sfrm (formats 86 and 100), with the goniometer angles of the header;
* CBF with byte-offset compression, as Dectris' Pilatus and Eiger write it, with the axes of an
  imgCIF header or only the few lines of a short one;
* SMV (.img), with the axes that d*TREK writes or without any, as ADSC does;
* CrysAlis .img and .rodhypix of flat detectors;
* HDF5 after the NXmx rules (.nxs, _master.h5), if h5py is there.

Where a header does not say about which axis the crystal turns, the scan has `guesses`, and the
spots decide.
"""
from __future__ import annotations

import bz2
from dataclasses import dataclass, field, replace
from functools import lru_cache
import gzip
from pathlib import Path
import math
import re
import struct

import numpy as np

from . import kernels

X, Y, Z = np.eye(3)


def cross(a, b):
    """The vector product of two vectors; np.cross takes ten times as long."""
    (a, b, c), (x, y, z) = a.tolist(), b.tolist()
    return np.array([b * z - c * y, c * x - a * z, a * y - b * x])


def turn(axis, degrees):
    """Rotation matrices about `axis`; `degrees` may be an array."""
    a = np.asarray(axis, float)
    x, y, z = (a / math.sqrt(a @ a)).tolist()
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.radians(np.asarray(degrees, float))[..., None, None]
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def warping(u, v):
    return np.array([u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3])


@dataclass
class Scan:
    name: str
    frames: list                        # what `read` is called with, one for each image
    read: object                        # -> array [slow, fast] of counts, offset taken off
    wavelength: float
    beam: np.ndarray                    # unit vector, from the source to the crystal
    axis: np.ndarray                    # unit vector, before `outer` is applied
    outer: np.ndarray
    inner: np.ndarray
    start: float                        # degrees, at the beginning of the first image
    step: float                         # degrees an image
    origin: np.ndarray                  # mm
    fast: np.ndarray                    # mm for one pixel
    slow: np.ndarray
    size: tuple                         # pixels: (fast, slow)
    top: float = np.inf                 # counts above which a pixel is overloaded
    gain: float | None = None           # counts for one photon
    noise: float = 0.0                  # counts, standard deviation of an empty pixel
    exposure: float = 1.0               # seconds an image
    polarization: tuple = (0.0, None)   # share of the horizontal over the vertical, normal
    sensor: tuple | None = None         # mu t of the layer that detects, straight through
    window: float = 0.0                 # mu t of what lies before it
    air: float = 0.0                    # mu of the air, 1/mm
    alpha: tuple | None = None          # wavelengths of Ka1 and Ka2, both weighed 2 : 1
    bad: np.ndarray | None = None       # pixels never to be used
    guesses: list = field(default_factory=list)     # other values of fields, to be tried
    detector: str = "0"                 # scans with the same one share its corrections
    warp: np.ndarray | None = None      # 2 x 7: its distortion, see `bend`
    notes: list = field(default_factory=list)

    def __len__(self):
        return len(self.frames)

    @property
    def normal(self):
        n = cross(self.fast, self.slow)
        n /= math.sqrt(n @ n)
        return n if n @ self.origin > 0 else -n

    def bend(self, i, j):
        """How far, in pixels, a distorted detector shows what belongs at (i, j): a polynomial
        of second and third order in the distance from its middle, in halves of its longer
        side."""
        half = max(self.size) / 2
        return self.warp @ warping((i - self.size[0] / 2) / half, (j - self.size[1] / 2) / half)

    def place(self, i, j):
        """Pixel coordinates (0 at the outer edge of the first pixel) to mm."""
        if self.warp is not None:
            i, j = np.asarray(i, float), np.asarray(j, float)
            di, dj = self.bend(i, j)
            di, dj = self.bend(i - di, j - dj)
            i, j = i - di, j - dj
        return self.origin + np.multiply.outer(i, self.fast) + np.multiply.outer(j, self.slow)

    def goniometer(self, phi):
        """From the crystal to the laboratory at the angles phi (degrees)."""
        return self.outer @ turn(self.axis, phi) @ self.inner


# Bruker ----------------------------------------------------------------------------------------
def _bruker_header(path):
    head = {}
    with open(path, "rb") as fh:
        raw = fh.read(512 * 5)
        if raw[:6] != b"FORMAT":
            raise ValueError(f"{path}: not a Bruker image")
        blocks = int(re.search(rb"HDRBLKS:\s*(\d+)", raw).group(1))
        raw += fh.read(512 * (blocks - 5))
    for k in range(0, len(raw), 80):
        line = raw[k:k + 80].decode("latin1")
        if line[7:8] == ":":
            head.setdefault(line[:7].strip(), []).append(line[8:].strip())
    return {k: " ".join(v).split() for k, v in head.items()}, 512 * blocks


def _bruker_image(path, head=None, size=None):
    if head is None:
        head, size = _bruker_header(path)
    data = open(path, "rb").read()
    rows, columns = int(head["NROWS"][0]), int(head["NCOLS"][0])
    each = int(head["NPIXELB"][0])
    kinds = {1: "u1", 2: "<u2", 4: "<u4"}
    if each not in kinds:
        raise ValueError(f"{path}: {each} bytes a pixel")
    n = rows * columns
    pixels = np.frombuffer(data, kinds[each], n, size)
    image = pixels.astype(np.float32)
    at = size + n * each
    if head["FORMAT"][0] == "100":
        def table(count, width):
            nonlocal at
            values = np.frombuffer(data, kinds[width], count, at)
            at += -(-count * width // 16) * 16
            return values.astype(np.int64)
        at = size + -(-n * each // 16) * 16
        under, over1, over2 = (int(v) for v in head["NOVERFL"][:3])
        base = int(float(head["NEXP"][2])) if "NEXP" in head else 0
        low = table(under, each) if under > 0 else None
        # where there are low ones every other pixel is stored without the base
        off = base if low is None else 0
        image -= off
        full = np.flatnonzero(pixels == 255 if each == 1 else pixels == 65535)
        if each == 1 and len(full) == over1:
            values = table(over1, 2)
            image[full] = values - off
            full = full[values == 65535]
        if over2:
            image[full] = table(over2, 4) - off
        if low is not None:
            image[pixels == 0] = low - base
    else:                                               # 86: a list of value and position
        for k in range(int(head["NOVERFL"][0])):
            word = data[at + 16 * k:at + 16 * k + 16]
            image[int(word[9:])] = int(word[:9])
    slope = [float(v) for v in head.get("LINEAR", ["1", "0"])[:2]]
    image = image.reshape(rows, columns)
    return image if slope == [1, 0] else image * slope[0] + slope[1]


def _value(word):
    """A number, or the word itself: '8.5.0.27' is the version of a program."""
    try:
        return float(word) if re.match(r"[-+.\d]", word) else word
    except ValueError:
        return word


def _bruker(files):
    """The angles are Bruker's: the crystal is turned by phi about z, tilted by chi about the
    beam (x) and turned by omega about z, the first two left-handed; the detector swings by
    2-theta about z. An image's columns run along -y and its rows along -z. The meaning was
    fixed on the peak list SAINT wrote for a kappa diffractometer, to 0.35 pixels; SAINT's own
    orientation matrix comes back from it, and with it the hand of the crystal."""
    head, size = _bruker_header(files[0])
    v = {k: [_value(x) for x in w] for k, w in head.items()}
    swing, omega, phi, chi = v["ANGLES"][:4]
    which = int(v["AXIS"][0])
    step = v.get("INCREME", v["RANGE"])[0]
    if which == 2:
        axis, outer, inner, start = Z, np.eye(3), turn(X, -chi) @ turn(Z, -phi), omega
    elif which == 3:
        axis, outer, inner, start = -Z, turn(Z, omega) @ turn(X, -chi), np.eye(3), phi
    else:
        raise ValueError(f"{files[0]}: turns about axis {which}, not omega or phi")
    kind = v.get("DETTYPE", ["", 0, 0])
    numbers = [x for x in kind if isinstance(x, float)]
    columns, rows = int(v["NCOLS"][0]), int(v["NROWS"][0])
    per_cm = numbers[0] if numbers and numbers[0] > 0 else 0
    if not per_cm:
        raise ValueError(f"{files[0]}: its header does not state the size of a pixel")
    # stated for 512 pixels: a side of 1024 has them halved, one of 768 only has more of them
    side = max(rows, columns)
    pixel = 10 / (per_cm * (side // 512 if side >= 512 else side / 512))
    distance = 10 * (v["DISTANC"][1] if len(v["DISTANC"]) > 1 else
                     v["DISTANC"][0] + (numbers[1] if len(numbers) > 1 else 0))
    cx, cy = v["CENTER"][:2]
    R = turn(Z, swing)
    fast, slow = -R[:, 1] * pixel, -R[:, 2] * pixel
    origin = R[:, 0] * distance - cx * fast - cy * slow
    ccd = v.get("CCDPARM", [0, 1, 1, 0, np.inf])
    photon = ccd[2] / ccd[1] if ccd[1] and ccd[2] else 1.0
    base = v["NEXP"][2] if len(v.get("NEXP", [])) > 2 else 0
    waves = v["WAVELEN"]
    lab = len(waves) > 2 and waves[1] < waves[0] < waves[2]
    active = v.get("OCTMASK")
    out = Scan(Path(files[0]).name, list(files), _bruker_image, waves[0], X.copy(), axis, outer,
               inner, start, step, origin, fast, slow, (columns, rows),
               top=(ccd[4] - base if len(ccd) > 4 and ccd[4] > 0 else np.inf), gain=photon,
               noise=ccd[0] / ccd[1] if ccd[1] else 0, exposure=v["ELAPSDR"][0],
               sensor=2.526, window=0.0319, air=0.000125 if lab else 0.0,
               alpha=tuple(waves[1:3]) if lab else None, detector=f"Bruker {distance:.2f}")
    if active is None or not photon > 0:
        out.gain = photon if photon > 0 else None
    return out


def _bruker_angles(path):
    head, _ = _bruker_header(path)
    start = [float(v) for v in head["ANGLES"][:4]][{2: 1, 3: 2}[int(head["AXIS"][0])]]
    return start, float(head.get("INCREME", head["RANGE"])[0])


# What several formats need ---------------------------------------------------------------------
def _bytes(path, n=-1):
    path = str(path)
    opened = gzip.open if path.endswith(".gz") else bz2.open if path.endswith(".bz2") else open
    with opened(path, "rb") as fh:
        return fh.read(n)


def _chain(axes):
    """(rotation, shift) of axes that carry each other, the first one standing on the floor:
    each (kind, vector, value in degrees or mm, offset)."""
    R, t = np.eye(3), np.zeros(3)
    for kind, vector, value, offset in axes:
        t = t + R @ np.asarray(offset, float)
        if kind == "rotation":
            R = R @ turn(vector, value)
        elif kind == "translation" and value:
            v = np.asarray(vector, float)
            t = t + R @ v / np.linalg.norm(v) * value
    return R, t


SENSORS = {"si": ({"Si": 8}, 160.2), "cdte": ({"Cd": 4, "Te": 4}, 272.2),
           "gaas": ({"Ga": 4, "As": 4}, 180.7)}


def _attenuation(material, wavelength):
    """1/mm, of a sensor or of air."""
    from .scaling import absorption_coefficient
    if wavelength < .1:                                 # electrons, in vacuum
        return 0.0
    if material == "air":
        return absorption_coefficient({"N": 3.9, "O": 1.05, "Ar": .023}, 1e5, wavelength)
    key = re.sub("[^a-z]", "", material.lower()).replace("silicon", "si")
    return absorption_coefficient(*SENSORS[key], wavelength) if key in SENSORS else 0.0


def _around(fast, slow):
    """The four axes a crystal may turn about beside a detector, the horizontal ones first."""
    f, s = (np.asarray(v) / np.linalg.norm(v) for v in (fast, slow))
    return [f, -f, s, -s]


# CBF -------------------------------------------------------------------------------------------
MARK = b"\x0c\x1a\x04\xd5"


def byte_offset(data, n):
    """Differences of neighbours in one byte each, or behind a 0x80 in two, four or eight."""
    if kernels.loops is not None:
        out = kernels.loops.byte_offset(bytes(data), n)
        if out is None:
            raise ValueError("the image ends too early")
        return out
    raw = np.frombuffer(data, np.int8)
    value = raw.astype(np.int64)
    keep = np.ones(len(raw), bool)
    at = 0
    for k in np.flatnonzero(raw == -128).tolist():
        if k < at:
            continue
        v, end = struct.unpack_from("<h", data, k + 1)[0], k + 3
        if v == -2**15:
            v, end = struct.unpack_from("<i", data, k + 3)[0], k + 7
            if v == -2**31:
                v, end = struct.unpack_from("<q", data, k + 7)[0], k + 15
        value[k] = v
        keep[k + 1:end] = False
        at = end
    out = np.cumsum(value[keep][:n])
    if len(out) < n:
        raise ValueError("the image ends too early")
    return out


def _cbf_image(path):
    data = _bytes(path)
    at = data.find(MARK)
    if at < 0:
        raise ValueError(f"{path}: holds no image")
    head = data[:at].decode("latin1")

    def said(name):
        m = re.search(name + r":\s*(\d+)", head)
        return int(m.group(1)) if m else None
    wide, high = said("X-Binary-Size-Fastest-Dimension"), said("X-Binary-Size-Second-Dimension")
    body = data[at + 4:at + 4 + said("X-Binary-Size")]
    if "x-CBF_BYTE_OFFSET" not in head:
        raise ValueError(f"{path}: only CBF images with byte-offset compression can be read")
    return byte_offset(body, wide * high).reshape(high, wide).astype(np.float32)


def _loops(text):
    """{first word: list of rows} of the tables of a CIF without binary parts or long texts."""
    out = {}
    text = re.sub(r"(?m)^\s*#.*$", "", text)
    for part in re.split(r"(?mi)^\s*loop_\s*$", text)[1:]:
        names, rest = [], part
        while True:
            m = re.match(r"\s*(_\S+)", rest)
            if not m:
                break
            names.append(m.group(1).lower())
            rest = rest[m.end():]
        words = []
        for m in re.finditer(r"""'([^']*)'(?=\s|$)|"([^"]*)"(?=\s|$)|(\S+)""", rest):
            if m.group(3) is not None and re.match(r"_|;|data_|save_", m.group(3)):
                break
            words.append(next(g for g in m.groups() if g is not None))
        n = len(names)
        out[names[0].split(".")[0]] = [dict(zip((k.split(".")[1] for k in names if "." in k),
                                                words[k:k + n]))
                                       for k in range(0, len(words) - n + 1, n)]
    return out


def _number(text, name, default=None):
    m = re.search(rf"(?mi)^\s*#\s*{name}\s*[:=]?\s*\(?\s*([-+.\deE]+)", text)
    return float(m.group(1)) if m else default


def _cbf_axes(loops):
    """({id: (kind, vector, offset, what it stands on)}, {id: (value, change an image)})."""
    axes, now = {}, {}

    def real(v):
        return 0.0 if v in (None, ".", "?") else float(v)
    for r in loops["_axis"]:
        axes[r["id"]] = (r["type"], np.array([real(r.get(f"vector[{k}]")) for k in (1, 2, 3)]),
                         np.array([real(r.get(f"offset[{k}]")) for k in (1, 2, 3)]),
                         r.get("depends_on", "."))
    for r in loops.get("_diffrn_scan_axis", []):
        kind = axes[r["axis_id"]][0]
        a, b = ("angle_start", "angle_increment") if kind == "rotation" else \
            ("displacement_start", "displacement_increment")
        now[r["axis_id"]] = real(r.get(a)), real(r.get(b))
    for r in loops.get("_diffrn_scan_frame_axis", []):
        value = real(r.get("angle" if axes[r["axis_id"]][0] == "rotation" else "displacement"))
        now[r["axis_id"]] = value, now.get(r["axis_id"], (0, 0))[1]
    return axes, now


def _carried(axes, name):
    """The names of the axes that carry `name`, and itself, from the floor up."""
    out = []
    while name in axes:
        out.insert(0, name)
        name = axes[name][3]
    return out


def _cbf_text(path):
    data = _bytes(path)
    at = data.find(b"_array_data.data")
    return data[:at if at > 0 else data.find(MARK)].decode("latin1")


def _cbf_angles(path):
    text = _cbf_text(path)
    loops = _loops(text)
    if "_axis" in loops and "_array_structure_list_axis" in loops:
        axes, now = _cbf_axes(loops)
        turning = [k for k, (_, step) in now.items() if step and axes[k][0] == "rotation"]
        if turning:
            return now[turning[0]]
    return _number(text, "Start_angle", 0.0), _number(text, "Angle_increment")


def _cbf(files):
    """The axes of imgCIF: x lies along the main axis, z points to the source."""
    text, image = _cbf_text(files[0]), _cbf_image(files[0])
    loops = _loops(text)
    sensor = re.search(r"(?m)^#\s*(\w+) sensor, thickness ([\d.eE+-]+) m", text)
    full = "_axis" in loops and "_array_structure_list_axis" in loops
    wave = _number(text, "Wavelength")
    if "_diffrn_radiation_wavelength" in loops:
        wave = float(loops["_diffrn_radiation_wavelength"][0]["wavelength"])
    if not wave:
        raise ValueError(f"{files[0]}: its header does not state the wavelength")
    guesses = []
    if full:
        axes, now = _cbf_axes(loops)

        def stack(names):
            return _chain([(axes[k][0], axes[k][1], now.get(k, (0, 0))[0], axes[k][2])
                           for k in names])
        turning = [k for k, (_, step) in now.items() if step and axes[k][0] == "rotation"]
        if len(turning) != 1:
            raise ValueError(f"{files[0]}: {len(turning)} axes turn, not one")
        all_ = _carried(axes, turning[0])
        crystal = [k for k, a in axes.items() if a[2] is not None
                   and turning[0] in _carried(axes, k)]
        last = max(crystal, key=lambda k: len(_carried(axes, k)))
        carried = _carried(axes, last)[len(all_):]
        outer, inner = stack(all_[:-1])[0], stack(carried)[0]
        axis, (start, step) = axes[turning[0]][1], now[turning[0]]
        rows = {r["axis_set_id"]: r for r in loops["_array_structure_list_axis"]}
        order = sorted(loops["_array_structure_list"], key=lambda r: int(r["precedence"]))
        names = [rows[r["axis_set_id"]]["axis_id"] for r in order[:2]]
        size = [float(rows[r["axis_set_id"]]["displacement_increment"]) for r in order[:2]]
        first = [float(rows[r["axis_set_id"]]["displacement"]) for r in order[:2]]
        far = max(names, key=lambda k: len(_carried(axes, k)))
        R, origin = stack(_carried(axes, far))
        fast, slow = (stack(_carried(axes, k))[0] @ axes[k][1] * d for k, d in zip(names, size))
        # the first pixel's place is given for its outer corner
        origin = origin + fast * first[0] / size[0] + slow * first[1] / size[1]
        source = [k for k, a in axes.items() if k.lower() == "source"]
        beam = -axes[source[0]][1] if source else -Z
    else:
        beam, fast = -Z, _number(text, "Pixel_size")
        distance = _number(text, "Detector_distance")
        centre = re.search(r"(?mi)^#\s*Beam_xy\s*\(\s*([\d.+-]+)\s*,\s*([\d.+-]+)", text)
        step = _number(text, "Angle_increment")
        if not (fast and distance and centre and step):
            raise ValueError(f"{files[0]}: its header does not state pixel size, distance, beam "
                             "the angle of an image")
        tilt = turn(X, _number(text, "Detector_2theta", 0.0))
        fast, slow = tilt @ X * fast * 1e3, tilt @ -Y * fast * 1e3
        origin = tilt @ beam * distance * 1e3 - fast * float(centre.group(1)) \
            - slow * float(centre.group(2))
        outer = inner = np.eye(3)
        start = _number(text, "Start_angle", 0.0)
        axis, *others = _around(fast, slow)
        guesses = [{"axis": a} for a in others]
    share = _number(text, "Polarization", .99)
    top = _number(text, "Count_cutoff", np.inf)
    mu = _attenuation(sensor.group(1), wave) if sensor else 0
    return Scan(Path(files[0]).name, list(files), _cbf_image, wave, beam, axis, outer, inner,
                start, step, origin, fast, slow, image.shape[::-1], top=top, gain=1.0,
                exposure=_number(text, "Exposure_time", 1.0),
                polarization=(share, Y) if wave > .1 else (0.0, None),
                sensor=mu * float(sensor.group(2)) * 1e3 if mu else None,
                air=_attenuation("air", wave), bad=image < 0, guesses=guesses,
                detector=f"CBF {np.linalg.norm(origin):.2f} {fast.round(5)}")


# SMV -------------------------------------------------------------------------------------------
def _smv_header(data, path):
    m = re.match(rb"\{\s*HEADER_BYTES=\s*(\d+)\s*;", data[:200])
    if not m:
        raise ValueError(f"{path}: not an SMV image")
    size = int(m.group(1))
    text = data[:size].decode("latin1")
    return {k.strip(): v.strip() for k, v in re.findall(r"([^=;{}]+)=([^;]*);", text)}, size


def _smv_image(path):
    data = _bytes(path)
    head, size = _smv_header(data, path)
    wide, high = int(head["SIZE1"]), int(head["SIZE2"])
    order = "<" if head.get("BYTE_ORDER", "little_endian").startswith("little") else ">"
    kind = (head.get("Data_type") or head.get("TYPE") or "unsigned_short").lower() \
        .replace("_", " ")
    kinds = {"unsigned short": "u2", "unsigned short int": "u2", "short": "i2", "short int": "i2",
             "long int": "i4", "long": "i4", "unsigned long int": "u4", "unsigned long": "u4",
             "float": "f4", "float ieee": "f4", "unsigned int": "u4", "signed long": "i4"}
    if kind not in kinds:
        raise ValueError(f"{path}: numbers of the type {kind!r} are not known")
    image = np.frombuffer(data, order + kinds[kind], wide * high, size).astype(np.float32)
    ratio = float(head.get("RAXIS_COMPRESSION_RATIO", 1) or 1)
    if ratio > 1 and kinds[kind] == "u2":
        image = np.where(image >= 2**15, (image - 2**15) * ratio, image)
    base = float(head.get("IMAGE_PEDESTAL", 0) or 0)
    return (image - base).reshape(high, wide)


def _smv_angles(path):
    head, _ = _smv_header(_bytes(path), path)
    if "ROTATION" in head:
        a, _, step = (float(v) for v in head["ROTATION"].split()[:3])
        return a, step
    return float(head["OSC_START"]), float(head["OSC_RANGE"])


def _smv(files):
    head, _ = _smv_header(_bytes(files[0]), files[0])
    image = _smv_image(files[0])

    def numbers(name, default=None):
        if name not in head and default is not None:
            return default
        try:
            return np.array([float(v) for v in head[name].split()])
        except (KeyError, ValueError) as e:
            raise ValueError(f"{files[0]}: its header does not state {name}") from e
    size = image.shape[::-1]
    guesses, start_step = [], _smv_angles(files[0])
    if "CRYSTAL_GONIO_VECTORS" in head:                 # d*TREK: every axis with its vector
        beam = -numbers("SOURCE_VECTORS")[:3]
        wave = numbers("SCAN_WAVELENGTH" if "SCAN_WAVELENGTH" in head else
                       "SOURCE_WAVELENGTH")[-1]
        names = head["CRYSTAL_GONIO_NAMES"].split()
        units = head["CRYSTAL_GONIO_UNITS"].split()
        vectors = numbers("CRYSTAL_GONIO_VECTORS").reshape(-1, 3)
        values = numbers("CRYSTAL_GONIO_VALUES")
        at = names.index(head["ROTATION_AXIS_NAME"].strip())
        # from the floor up; the header has the values at the beginning of the scan
        part = [("rotation", v, x, np.zeros(3)) if u == "deg" else ("none", v, 0, np.zeros(3))
                for u, v, x in zip(units, vectors, values)]
        axis, outer, inner = vectors[at], _chain(part[:at])[0], _chain(part[at + 1:])[0]
        d = head["DETECTOR_NAMES"].split()[0]
        both = numbers(d + "DETECTOR_VECTORS")
        fast, slow = both[:3], both[3:6]
        info = numbers(d + "SPATIAL_DISTORTION_INFO", numbers(d + "SPATIAL_BEAM_POSITION",
                                                              np.zeros(0)))
        if len(info) < 4:
            raise ValueError(f"{files[0]}: its header does not state the size of a pixel")
        bend = numbers(d + "SPATIAL_DISTORTION_VECTORS", np.array([1., 0, 0, 1]))
        fast, slow = bend[0] * fast + bend[1] * slow, bend[2] * fast + bend[3] * slow
        fast, slow = fast * info[2], slow * info[3]
        origin = -info[0] * fast - info[1] * slow
        R, t = _chain([("rotation" if u == "deg" else "translation", v, x, np.zeros(3))
                       for u, v, x in zip(head[d + "GONIO_UNITS"].split(),
                                          numbers(d + "GONIO_VECTORS").reshape(-1, 3),
                                          numbers(d + "GONIO_VALUES"))])
        fast, slow, origin = R @ fast, R @ slow, R @ origin + t
        top = numbers("SATURATED_VALUE", np.array([np.inf]))[0]
        polar = numbers("SOURCE_POLARZ", np.array([.5, 0, 1, 0]))
        polarization = (2 * polar[0] - 1, polar[1:4]) if len(polar) > 3 and polar[0] > .5 \
            else (0.0, None)
        time = numbers("ROTATION")[3:4]
    else:
        beam, wave = -Z, numbers("WAVELENGTH")[0]
        pixel, distance = numbers("PIXEL_SIZE")[0], numbers("DISTANCE")[0]
        cx, cy = numbers("BEAM_CENTER_X")[0], numbers("BEAM_CENTER_Y")[0]
        fast, slow = X * pixel, -Y * pixel
        pixels = cx > pixel * max(size) or cy > pixel * max(size)       # they should be mm
        if pixels:
            cx, cy = cy * pixel, cx * pixel
        # which of the two is along the fast direction depends on who wrote the file
        origins = [beam * distance - a / pixel * fast - b / pixel * slow
                   for a, b in ((cy, cx), (cx, cy))]
        if pixels or abs(cx - cy) < pixel:
            origins = origins[:1]
        outer = inner = np.eye(3)
        both = [{"axis": a, "origin": o} for o in origins for a in _around(fast, slow)]
        axis, origin = both[0]["axis"], both[0]["origin"]
        guesses = both[1:]
        top = 65534 - float(head.get("IMAGE_PEDESTAL", 0) or 0) \
            if (head.get("TYPE", "") or "").startswith("unsigned_short") else np.inf
        polarization = (.99, Y) if wave > .1 and wave not in (1.5418, .71073) else (0.0, None)
        time = numbers("TIME", np.array([1.0]))
    gain = float(head["GAIN"]) if "GAIN" in head else 1.0 if image.min() < 0 else None
    out = Scan(Path(files[0]).name, list(files), _smv_image, float(wave), beam, axis, outer, inner,
               *start_step, origin, fast, slow, size, top=float(top), gain=gain,
               exposure=float(time[0]) if len(time) and time[0] > 0 else 1.0,
               polarization=polarization, air=_attenuation("air", wave),
               bad=image < 0 if gain == 1 else None, guesses=guesses,
               detector=f"SMV {np.linalg.norm(origin):.2f} {fast.round(5)}")
    return out


# CrysAlis --------------------------------------------------------------------------------------
def _crysalis_header(data, path):
    """The places of the numbers in the header are those that dxtbx (BSD licence) lists."""
    if data[:11] != b"OD SAPPHIRE":
        raise ValueError(f"{path}: not a CrysAlis image")
    text = data[:256].decode("latin1")
    head = {}
    for k, v in re.findall(r"([A-Z]+)=\s*(\d+)", text):
        head.setdefault(k, int(v))                      # NS comes twice; the first counts
    head["compression"] = re.search(r"COMPRESSION=\s*(\S+)", text).group(1)
    head["version"] = float(text.splitlines()[0].split()[-1])
    special = 256 + head.get("NG", 512)
    gonio = special + head.get("NS", 768)

    def at(where, kind):
        v = struct.unpack_from("<" + kind, data, where)
        return v[0] if len(v) == 1 else np.array(v, float)
    scale = np.nan_to_num(at(gonio + 368, "10d"))
    head.update(
        gain=at(special + 56, "d"), top=at(special + 472, "l"), time=at(special + 480, "d"),
        kind=at(special + 548, "l"), pixel=at(special + 568, "2d"), bin=at(256, "2h"),
        first=np.degrees(at(gonio + 284, "10l") * scale),
        last=np.degrees(at(gonio + 324, "10l") * scale),
        waves=at(gonio + 568, "3d"), turned=at(gonio + 640, "3d"), centre=at(gonio + 664, "2d"),
        alpha=at(gonio + 680, "d"), distance=at(gonio + 712, "d"))
    return head


def _lines(data, at, n, blocks):
    """The lines of a CrysAlis image that begin at `at`, all taken forward together: differences
    in a byte, or behind 254 or 255 in two or four; `blocks` of 16 pack the differences of two
    halves in as many bits as they need."""
    if kernels.loops is not None:
        return kernels.loops.crysalis(bytes(data), np.ascontiguousarray(at, np.int64), n, blocks)
    data = np.concatenate([np.frombuffer(data, np.uint8), np.zeros(64, np.uint8)])
    at = at.copy()
    out = np.empty((n, len(at)), np.int32)              # the differences, added up at the end

    def escaped(steps, where):
        """Differences of 127 and 128 stand for longer ones, which follow in the file."""
        size = np.where(steps == 127, 2, np.where(steps > 127, 4, 0))
        if size.any():
            begin = where + np.cumsum(size, axis=0) - size
            for bytes_, kind in ((2, "<i2"), (4, "<i4")):
                here = size == bytes_
                steps[here] = data[begin[here][:, None] + np.arange(bytes_)].copy() \
                    .view(kind)[:, 0]
            where = where + size.sum(axis=0)
        return where

    def one(k):
        nonlocal at
        steps = data[at].astype(np.int32)[None] - 127
        at = escaped(steps, at + 1)
        out[k] = steps[0]
    one(0)
    done = 1
    if blocks:
        eight = np.arange(8, dtype=np.uint64)[:, None]
        for _ in range((n - 1) // 16):
            both = data[at]
            at = at + 1
            steps = out[done:done + 16]
            for half, bits in enumerate((both & 15, both >> 4)):
                word = data[at[:, None] + np.arange(8)].view("<u8")[:, 0]
                at = at + bits
                bits = bits.astype(np.uint64)
                mask = (np.uint64(1) << bits) - np.uint64(1)
                zero = np.where(bits > 1, (mask >> np.uint64(1)).astype(np.int32), 0)
                steps[8 * half:8 * half + 8] = ((word >> (bits * eight)) & mask) \
                    .astype(np.int32) - zero
            at = escaped(steps, at)
            done += 16
    for k in range(done, n):
        one(k)
    return np.cumsum(out, axis=0, dtype=np.int32).T


def _crysalis_image(path):
    data = _bytes(path)
    head = _crysalis_header(data, path)
    wide, high, at = head["NX"], head["NY"], head["NHEADER"]
    kind = head["compression"]
    if kind.startswith("TY6"):
        size = struct.unpack_from("<l", data, at)[0]
        at += 4
    elif kind.startswith("TY5"):
        size = wide * high + 2 * head["OI"] + 4 * head["OL"]
    else:
        raise ValueError(f"{path}: compression {kind} is not known")
    where = np.frombuffer(data, "<u4", high, at + size).astype(np.int64)
    if (where > size).any():
        raise ValueError(f"{path}: the file is damaged")
    return _lines(data, at + where, wide, kind.startswith("TY6")).astype(np.float32)


def _crysalis_angles(path):
    head = _crysalis_header(_bytes(path), path)
    k = 0 if head["first"][0] != head["last"][0] else 3
    return head["first"][k], head["last"][k] - head["first"][k]


def _crysalis(files):
    """Here z points to the source and y up. Theta, omega and phi turn clockwise seen from above;
    kappa's axis is tilted by alpha."""
    head = _crysalis_header(_bytes(files[0]), files[0])
    if head["kind"] in (12, 14):
        raise ValueError(f"{files[0]}: a curved detector (HyPix-Arc); only flat ones can be used")
    image = _crysalis_image(files[0])
    first = head["first"]
    a = np.radians(head["alpha"])
    axes = [("rotation", -Y, first[0], np.zeros(3)),
            ("rotation", np.array([0, -np.cos(a), np.sin(a)]), first[2], np.zeros(3)),
            ("rotation", -Y, first[3], np.zeros(3))]
    start, step = _crysalis_angles(files[0])
    if not step:
        raise ValueError(f"{files[0]}: the crystal stands still")
    at = 0 if first[0] != head["last"][0] else 2
    R = turn(-Y, first[1]) @ turn(-X, head["turned"][1]) @ turn(Z, head["turned"][0])
    fast, slow = R[:, 0] * head["pixel"][0], R[:, 1] * head["pixel"][1]
    origin = R @ [*(-head["centre"] * head["pixel"] / head["bin"]), -head["distance"]]
    one, two, wave = head["waves"]
    lab = one < wave < two and two - one < .01
    photon = 1.0 if head["kind"] >= 10 else None        # HyPix count photons
    return Scan(Path(files[0]).name, list(files), _crysalis_image, wave, -Z, axes[at][1],
                _chain(axes[:at])[0], _chain(axes[at + 1:])[0], start, step, origin, fast, slow,
                image.shape[::-1], top=float(head["top"]) if head["top"] > 0 else np.inf,
                gain=photon, exposure=head["time"] or 1.0, air=_attenuation("air", wave),
                alpha=(one, two) if lab else None, bad=image < 0,
                detector=f"CrysAlis {head['distance']:.2f}")


# HDF5, NXmx ------------------------------------------------------------------------------------
def _h5():
    try:
        import h5py
    except ImportError as e:
        raise ValueError("HDF5 images need the package h5py (and hdf5plugin for Eiger): "
                         "pip install h5py hdf5plugin") from e
    try:
        import hdf5plugin                               # noqa: F401  the Eiger compressions
    except ImportError:
        pass
    return h5py


@lru_cache(maxsize=4)
def _h5_file(path):
    return _h5().File(path, "r")


def _h5_image(frame):
    path, name, k, high = frame
    try:
        image = _h5_file(path)[name][k]
    except OSError as e:
        raise ValueError(f"{path}: image {k + 1} cannot be read; the files it refers to have to "
                         f"lie beside it, and Eiger's need hdf5plugin ({e})") from e
    # what the detector marks as useless holds the largest number
    out = image.astype(np.float32)
    out[image >= high] = -1
    return out


UNITS = {"m": 1e3, "metre": 1e3, "meter": 1e3, "mm": 1.0, "cm": 10.0, "um": 1e-3, "micron": 1e-3,
         "deg": 1.0, "degree": 1.0, "degrees": 1.0, "rad": 180 / np.pi, "radians": 180 / np.pi}


def _word(v):
    v = v[()] if hasattr(v, "shape") and hasattr(v, "file") else v
    v = np.ravel(v)[0] if isinstance(v, np.ndarray) else v
    return v.decode() if isinstance(v, bytes) else str(v)


def _nexus_chain(fh, node):
    """The axes from the floor up to `node`: (kind, vector, values, offset, name)."""
    out = []
    while node is not None:
        a = node.attrs
        kind = _word(a.get("transformation_type", b"translation"))
        unit = UNITS[_word(a.get("units", b"mm" if kind == "translation" else b"deg"))]
        offset = np.array(a.get("offset", np.zeros(3)), float) \
            * UNITS[_word(a.get("offset_units", b"mm"))]
        out.insert(0, (kind, np.array(a["vector"], float), np.ravel(node[()]) * unit, offset,
                       node.name))
        on = _word(a.get("depends_on", b"."))
        node = None if on in (".", "") else fh[on] if on.startswith("/") else node.parent[on]
    return out


def _nexus(files):
    """NeXus: the beam runs along z, y points up."""
    if len(files) > 1:
        raise ValueError("a scan in HDF5 is one master file")
    h5py = _h5()
    fh = _h5_file(files[0])
    entry = next((g for g in fh.values() if isinstance(g, h5py.Group)
                  and "instrument" in g and "data" in g), None)
    if entry is None:
        raise ValueError(f"{files[0]}: no NXmx entry with instrument and data; give the master file")

    def find(*names):
        for n in names:
            if n in entry:
                return entry[n]
        return None
    det = find("instrument/detector")
    det = det if det is not None else next(
        g for g in entry["instrument"].values() if _word(g.attrs.get("NX_class", b""))
        == "NXdetector")
    data = entry["data"]
    main = [k for k in (_word(data.attrs.get("signal", b"data")), "data") if k in data]
    names = main[:1] or sorted(k for k in data if re.match(r"data_\d+$", k))
    frames = []
    for n in names:
        try:
            block = data[n]
        except (KeyError, OSError):
            continue                                    # listed, but never written
        # the largest number of the detector's own type, also if the master file widens it
        high = min(np.iinfo(block.dtype).max, 2**32 - 1) if block.dtype.kind in "ui" else np.inf
        # (block.name is the name in the data file, if the master only refers to it)
        frames += [(files[0], f"{data.name}/{n}", k, high) for k in range(block.shape[0])]
    if not frames:
        raise ValueError(f"{files[0]}: no images; the data files have to lie beside the master file")
    size = data[names[0]].shape[:0:-1]
    wave = find("instrument/beam/incident_wavelength", "sample/beam/incident_wavelength",
                "instrument/monochromator/wavelength")
    if wave is None:
        raise ValueError(f"{files[0]}: the wavelength is not stated")
    wave = float(np.ravel(wave[()])[0])
    guesses = []
    modules = [g for g in det.values() if isinstance(g, h5py.Group)
               and "fast_pixel_direction" in g]
    start_at = find("sample/depends_on")
    chain = []
    if start_at is not None and _word(start_at) != ".":
        chain = _nexus_chain(fh, fh[_word(start_at)] if _word(start_at).startswith("/")
                             else entry["sample"][_word(start_at)])
    n = len(frames)
    turning = [k for k, c in enumerate(chain) if c[0] == "rotation" and len(c[2]) > 1
               and np.ptp(c[2])]
    if len(turning) > 1:
        raise ValueError(f"{files[0]}: more than one axis turns")
    if len(modules) > 1:
        raise ValueError(f"{files[0]}: a detector of several separate parts")
    if turning and modules:
        k = turning[0]
        values = chain[k][2][:n]
        if len(values) < n:
            frames, n = frames[:len(values)], len(values)
        start, step = values[0], (values[-1] - values[0]) / max(n - 1, 1)
        fixed = [(kind, v, x[0], o) for kind, v, x, o, _ in chain]
        axis, outer, inner = chain[k][1], _chain(fixed[:k])[0], _chain(fixed[k + 1:])[0]
        both = []
        for name in ("fast_pixel_direction", "slow_pixel_direction"):
            node = modules[0][name]
            c = _nexus_chain(fh, node)
            R, t = _chain([(kind, v, x[0], o) for kind, v, x, o, _ in c[:-1]])
            both.append((R @ c[-1][1] / np.linalg.norm(c[-1][1]) * c[-1][2][0], t + R @ c[-1][3]))
        (fast, origin), (slow, _) = both
    else:                                               # Dectris' own file without axes
        def value(name, default=None):
            at = det.get(name)
            if at is None:
                if default is None:
                    raise ValueError(f"{files[0]}: {name} of the detector is not stated")
                return default
            unit = _word(at.attrs.get("units", b"m"))
            return float(np.ravel(at[()])[0]) * UNITS.get(unit, 1.0)
        at = next((entry["sample"]["goniometer"][k] for k in ("omega", "phi", "chi", "kappa")
                   if "sample/goniometer/" + k in entry
                   and np.ptp(np.ravel(entry["sample"]["goniometer"][k][()]))), None)
        if at is None:
            raise ValueError(f"{files[0]}: no axis turns")
        values = np.ravel(at[()])[:n]
        start, step = values[0], (values[-1] - values[0]) / (len(values) - 1)
        fast, slow = X * -value("x_pixel_size"), Y * -value("y_pixel_size")
        origin = Z * value("detector_distance", value("distance", 0.0) or None) \
            - fast * value("beam_center_x") - slow * value("beam_center_y")
        outer = inner = np.eye(3)
        axis, *others = _around(fast, slow)
        guesses = [{"axis": a} for a in others]
    mask = next((det[k][()] for k in ("pixel_mask", "detectorSpecific/pixel_mask") if k in det),
                None)
    bad = _h5_image(frames[0]) < 0
    if mask is not None:
        bad |= (mask if mask.ndim == 2 else mask[0]) != 0
    top = next((float(np.ravel(det[k][()])[0]) for k in
                ("saturation_value", "countrate_correction_count_cutoff",
                 "detectorSpecific/countrate_correction_count_cutoff") if k in det), np.inf)
    source = find("instrument/source/type", "source/type", "instrument/source/name")
    ring = source is None or "synchrotron" in _word(source).lower() or \
        "light source" in _word(source).lower()
    thick = det.get("sensor_thickness")
    mu = _attenuation(_word(det["sensor_material"]), wave) if "sensor_material" in det else 0
    time = det.get("count_time")
    return Scan(Path(files[0]).name, frames, _h5_image, wave, Z.copy(), axis, outer, inner,
                float(start), float(step), origin, fast, slow, size,
                top=top if top > 0 else np.inf, gain=1.0,
                exposure=float(np.ravel(time[()])[0]) if time is not None else 1.0,
                polarization=(.99, Y) if ring and wave > .1 else (0.0, None),
                sensor=mu * float(np.ravel(thick[()])[0])
                * UNITS[_word(thick.attrs.get("units", b"m"))] if mu and thick is not None else None,
                air=_attenuation("air", wave), bad=bad, guesses=guesses,
                detector=f"NXmx {np.linalg.norm(origin):.2f} {fast.round(5)}")


# All of them -----------------------------------------------------------------------------------
# (how a file begins, reader of a scan, the angle at the beginning of an image and its width)
READERS = [(b"FORMAT", _bruker, _bruker_angles), (b"###CBF", _cbf, _cbf_angles),
           (b"{", _smv, _smv_angles), (b"OD SAPPHIRE", _crysalis, _crysalis_angles),
           (b"\x89HDF", _nexus, None)]
ENDINGS = (*(e + z for e in (".sfrm", ".cbf", ".img", ".rodhypix", ".rod_img")
             for z in ("", ".gz", ".bz2")), ".nxs", "_master.h5")


def _kind(path):
    path = str(path)
    opened = gzip.open if path.endswith(".gz") else bz2.open if path.endswith(".bz2") else open
    with opened(path, "rb") as fh:
        begin = fh.read(16)
    for k, (mark, *_) in enumerate(READERS):
        if begin.startswith(mark):
            return k
    raise ValueError(f"{path}: not an image of a known kind (Bruker .sfrm, CBF, SMV, CrysAlis, "
                     "HDF5)")


def _one_scan(files, reader, angles):
    scan = reader(files)
    if angles and len(files) > 1:
        a, step = angles(files[-1])
        want = scan.start + scan.step * (len(files) - 1)
        if abs(step - scan.step) > .01 * abs(scan.step) or \
                abs((a - want + 180) % 360 - 180) > .05 * abs(scan.step) + 1e-3 * len(files):
            raise ValueError(f"{files[0]} to {Path(files[-1]).name}: not one scan; the last image "
                             f"begins at {a:g} degrees, not {want:g}")
    return scan


def open_scans(paths):
    """The scans among `paths`: images, or folders of them. Images whose names differ only in
    their last number and whose numbers follow each other are one scan."""
    files = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        p = Path(p)
        if not p.exists():
            raise ValueError(f"{p}: no such file or folder")
        files += sorted(q for q in p.iterdir() if q.is_file()
                        and q.name.lower().endswith(ENDINGS)) if p.is_dir() else [p]
    groups = {}
    for f in dict.fromkeys(files):
        m = re.match(r"(.*?)(\d+)(\D*?(?:\.bz2)?)$", f.name) \
            if not f.name.lower().endswith((".nxs", ".h5")) else None
        key = (f.parent, m.group(1), m.group(3)) if m else (f, "", "")
        groups.setdefault(key, []).append((int(m.group(2)) if m else 0, f))
    scans = []
    for found in groups.values():
        found.sort()
        _, reader, angles = READERS[_kind(found[0][1])]
        part = []
        for a, b in zip([None, *found], found):
            if a and b[0] != a[0] + 1:
                scans.append(_one_scan([str(f) for _, f in part], reader, angles))
                part = []
            part.append(b)
        scans.append(_one_scan([str(f) for _, f in part], reader, angles))
    if not scans:
        raise ValueError("no detector images found")
    return scans


def without(scan, rectangles):
    """The scan with parts of its detector left out: rectangles (i1, i2, j1, j2) in pixels."""
    bad = np.zeros(scan.size[::-1], bool) if scan.bad is None else scan.bad.copy()
    for i1, i2, j1, j2 in rectangles:
        bad[slice(max(int(j1), 0), int(j2)), slice(max(int(i1), 0), int(i2))] = True
    return replace(scan, bad=bad)
