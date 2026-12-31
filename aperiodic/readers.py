"""Measured powder patterns from the files that instruments and other programs write.

Every reader returns the positions, the counts and their sigma. The positions are degrees
2theta, or microseconds for time of flight; the counts of time-of-flight files that hold sums
over channels are divided by the width of the channel, as GSAS does.
"""
from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ElementTree
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")


def _numbers(line):
    """The numbers a line starts with."""
    out = []
    for word in re.split(r"[,;\s]+", line.strip()):
        if not _NUMBER.match(word):
            break
        out.append(float(word.replace("D", "E").replace("d", "e")))
    return out


def _lines(path):
    return Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()


def _poisson(y, factor=1.0):
    """Sigma of `factor` times a number of counts."""
    return np.sqrt(np.maximum(np.asarray(y, float) / factor, 1)) * factor


def _data_lines(path):
    """The lines without comments, and where the header of text ends."""
    lines = [ln for ln in _lines(path) if ln.strip() and ln.lstrip()[0] not in "#!'"]
    start = next((k for k, ln in enumerate(lines)
                  if len(_numbers(ln)) >= 2 and len(_numbers(ln)) == len(
                      re.split(r"[,;\s]+", ln.strip().rstrip(",;")))), None)
    return lines, start


# Columns ------------------------------------------------------------------------------
def read_xy(path, bank=None):
    """Two or three columns after any header: position, counts and, optionally, sigma."""
    lines, start = _data_lines(path)
    if start is None:
        raise ValueError(f"{path}: expected 2theta, intensity and an optional sigma")
    rows = [_numbers(ln) for ln in lines[start:]]
    width = len(rows[0])
    for ln, row in zip(lines[start:], rows):
        if len(row) != width:
            raise ValueError(f"{path}: {width} columns, but the line '{ln.strip()[:40]}'")
    rows = np.array(rows)
    y = rows[:, 1]
    return rows[:, 0], y, rows[:, 2] if width > 2 and rows[:, 2].any() else _poisson(y)


def _start_step(path):
    """(start, step, end or None, the lines after) of a file whose header gives the angles."""
    lines = [ln for ln in _lines(path) if ln.strip() and ln.lstrip()[0] not in "#!"]
    for k, ln in enumerate(lines[:12]):
        head = _numbers(ln)
        if len(head) >= 3 and head[1] > 0 and head[0] < 180:
            return head[0], head[1], head[2], lines[k + 1:]
    raise ValueError(f"{path}: no line with the first angle, the step and the last angle")


def read_steps(path, bank=None):
    """FullProf's free format (INSTRM = 0) and the format of D1B: a line with the first angle,
    the step and the last angle, then the counts, which their sigmas may follow."""
    first, step, last, body = _start_step(path)
    values = []
    for ln in body:
        row = _numbers(ln)
        if not row:
            break
        values += row
    n = int(round((last - first) / step)) + 1
    if n < 2 or len(values) < n:
        raise ValueError(f"{path}: {len(values)} counts, but the angles promise {n}")
    y = np.array(values[:n])
    x = first + step * np.arange(n)
    second = np.array(values[n:2 * n])
    if len(second) == n and (second > 0).all():
        return x, y, second
    return x, y, _poisson(y)


def read_d1a(path, bank=None):
    """D1A and D2B: the first angle and the step, then pairs (I2, F6 or F8) of the number of
    detectors that were averaged and their mean count."""
    first, step, _, body = _start_step(path)
    width = 10 if len(body[0].rstrip()) > 80 else 8
    fields = [ln[k:k + width] for ln in body for k in range(0, 10 * width, width)
              if ln[k:k + width].strip()]
    counters, y = [], []
    for f in fields:
        value = _numbers(f[2:])
        if not value or value[0] < 0:            # -1000 ends the list
            break
        counters.append(float(f[:2]) if f[:2].strip() else 1.0)
        y.append(value[0])
    y = np.array(y)
    return (first + step * np.arange(len(y)), y,
            np.sqrt(np.maximum(y, 1) / np.maximum(counters, 1)))


# GSAS ---------------------------------------------------------------------------------
def _channels(head, n, path):
    """The start of each channel of a GSAS bank and one more, and whether it is a
    time-of-flight bank for certain. Angles are in 0.01 degrees."""
    binning, coefficients = head[4], [float(v) for v in head[5:9] if _NUMBER.match(v)]
    k = np.arange(n + 1)
    if binning in ("CONST", "CONS"):
        return coefficients[0] + coefficients[1] * k, False
    if binning == "SLOG":
        return coefficients[0] * (1 + coefficients[2]) ** k, True
    if binning == "RALF":                         # constant steps, then a constant dt/t; 1/32 us
        start, step, turn = np.array(coefficients[:3]) / 32
        t = [start]
        for _ in range(n):
            t.append(t[-1] + (step if t[-1] < turn else t[-1] * coefficients[3]))
        return np.array(t), True
    raise ValueError(f"{path}: the GSAS binning {binning} is not supported")


def read_gsas(path, bank=None, tof=False):
    """GSAS raw data: STD, ESD, ALT, FXY or FXYE, in channels CONST, SLOG or RALF."""
    lines = [ln.rstrip("\r\n") for ln in _lines(path)]
    start = [k for k, ln in enumerate(lines) if ln.split()[:1] == ["BANK"]
             and (bank is None or ln.split()[1:2] == [str(bank)])]
    if not start:
        raise ValueError(f"{path}: no BANK {bank or ''}")
    head = lines[start[0]].split()
    n, binning = int(head[2]), head[4]
    kind = head[-1] if head[-1].isalpha() and len(head) > 5 else "STD"
    body = []
    for ln in lines[start[0] + 1:]:
        if ln.startswith("BANK"):
            break
        if ln.strip() and not ln.startswith("#"):
            body.append(ln)
    if kind in ("FXY", "FXYE"):
        width = len(kind) - 1
        rows = np.array([ln.split()[:width] for ln in body[:n]], float)
        x, y = rows[:, 0], rows[:, 1]
        sigma = rows[:, 2] if width == 3 else _poisson(y)
        tof = tof or binning in ("SLOG", "RALF")
        edges = np.append(x, 2 * x[-1] - x[-2])
        centre = (edges[1:] + edges[:-1]) / 2 if tof else x       # a flight time is a bin's start
    elif kind == "ALT":                           # position x 32, count x 1000, sigma x 1000
        fields = [(ln[k:k + 8], ln[k + 8:k + 15], ln[k + 15:k + 20])
                  for ln in body for k in range(0, 80, 20) if ln[k:k + 20].strip()]
        rows = np.array(fields[:n], float) / [32, 1000, 1000]
        edges = np.append(rows[:, 0], 2 * rows[-1, 0] - rows[-2, 0])
        y, sigma, tof = rows[:, 1], rows[:, 2], True
        centre = (edges[1:] + edges[:-1]) / 2
    elif kind in ("STD", "ESD"):
        edges, certain = _channels(head, n, path)
        tof = tof or certain
        fields = [ln[k:k + 8] for ln in body for k in range(0, 80, 8) if ln[k:k + 8].strip()]
        if kind == "STD":                 # i2 = number of counters averaged, f6 = mean count
            counters = np.array([float(f[:2]) if f[:2].strip() else 1 for f in fields[:n]])
            y = np.array([float(f[2:]) for f in fields[:n]])
            sigma = np.sqrt(np.maximum(y, 1) / np.maximum(counters, 1))
        else:
            pairs = np.array(fields[:2 * n], float).reshape(-1, 2)
            y, sigma = pairs.T
        centre = (edges[1:] + edges[:-1]) / 2 if tof else edges[:-1]
    else:
        raise ValueError(f"{path}: GSAS data type {kind} is not supported")
    if len(y) != n:
        raise ValueError(f"{path}: {len(y)} points, but the header promises {n}")
    if tof:
        out = centre, y / np.diff(edges), sigma / np.diff(edges)
    else:
        out = centre / 100, y, sigma
    counted = np.flatnonzero(y)                 # zeros at the ends fill the last line up
    return tuple(v[counted[0]:counted[-1] + 1] for v in out) if len(counted) else out


# Diffractometers ----------------------------------------------------------------------
def _add_scans(scans, bank, path):
    """One of the scans, or the sum of all if they have the same angles. A scan is its angles,
    its counts and their variances."""
    if not scans:
        raise ValueError(f"{path}: no scan of 2theta")
    if bank is not None:
        if not 1 <= int(bank) <= len(scans):
            raise ValueError(f"{path}: no scan {bank}; there are {len(scans)}")
        scans = [scans[int(bank) - 1]]
    x = scans[0][0]
    if any(len(s[0]) != len(x) or abs(s[0] - x).max() > 2e-3 for s in scans):
        raise ValueError(f"{path}: {len(scans)} scans over different angles; choose one with "
                         "'bank: 1'")
    return x, sum(s[1] for s in scans), np.sqrt(sum(s[2] for s in scans))


def read_xrdml(path, bank=None):
    """PANalytical's XRDML. Scans over the same angles are added; `bank` takes one of them."""
    scans = []
    found = ElementTree.parse(path).getroot().findall(".//{*}scan")
    if bank is None:                                 # a repetition that was broken off is left out
        found = [s for s in found if s.get("status", "Completed") == "Completed"] or found
    for scan in found:
        x = attenuation = None
        for points in scan.findall("{*}dataPoints"):
            counts = points.find("{*}intensities")
            measured = points.find("{*}counts")      # XRDML 2; not corrected for attenuators
            if measured is not None:
                counts = measured
            if counts is None:
                continue
            y = np.array(counts.text.split(), float)
            factors = points.find("{*}beamAttenuationFactors")
            attenuation = np.array(factors.text.split(), float) if factors is not None else 1.0
            for place in points.findall("{*}positions"):
                if place.get("axis") != "2Theta":
                    continue
                listed = place.find("{*}listPositions")
                if listed is not None:
                    x = np.array(listed.text.split(), float)
                elif place.find("{*}startPosition") is not None:
                    x = np.linspace(float(place.find("{*}startPosition").text),
                                    float(place.find("{*}endPosition").text), len(y))
            if x is None:
                continue
            if measured is not None:
                y = y * attenuation
            scans.append((x, y, _poisson(y, attenuation)**2))
    return _add_scans(scans, bank, path)


def read_ras(path, bank=None):
    """Rigaku's .ras: angle, intensity and attenuator, in counts or counts per second."""
    scans, head, rows = [], {}, None
    for ln in _lines(path):
        if ln.startswith("*RAS_INT_START"):
            rows = []
        elif ln.startswith("*RAS_INT_END"):
            x, y, attenuation = np.array(rows).T
            time = 1.0
            if head.get("*MEAS_SCAN_UNIT_Y", "counts") == "cps":
                speed = float(head.get("*MEAS_SCAN_SPEED") or 0)       # degrees a minute
                if head.get("*MEAS_SCAN_MODE", "CONTINUOUS") == "CONTINUOUS" and speed:
                    time = 60 * abs(x[1] - x[0]) / speed
                elif speed:                                             # seconds a step
                    time = speed
            scans.append((x, y * attenuation, _poisson(y * attenuation, attenuation / time)**2))
            rows, head = None, {}
        elif rows is not None:
            row = _numbers(ln)
            rows.append((row + [1.0])[:3])
        elif ln.startswith("*"):
            key, _, value = ln.partition(" ")
            head[key] = value.strip().strip('"')
    return _add_scans(scans, bank, path)


def read_uxd(path, bank=None):
    """Bruker's .uxd: counts (_COUNTS, _2THETACOUNTS) or counts per second (_CPS, _2THETACPS)."""
    scans, head, kind, rows = [], {}, None, []

    def close():
        if kind and rows:
            values = np.array([v for row in rows for v in row])
            if kind.startswith("_2THETA"):
                x, y = values.reshape(-1, 2).T
            else:
                first = float(head.get("_START", head.get("_2THETA")))
                y, x = values, first + float(head["_STEPSIZE"]) * np.arange(len(values))
            time = float(head.get("_STEPTIME", 1)) if kind.endswith("CPS") else 1.0
            scans.append((x, y, _poisson(y, 1 / time)**2))

    for ln in _lines(path):
        ln = ln.strip()
        if ln.startswith("_"):
            key, _, value = (v.strip() for v in ln.partition("="))
            if key in ("_COUNTS", "_CPS", "_2THETACOUNTS", "_2THETACPS"):
                kind, rows = key, []
            elif key == "_DRIVE":               # a new range
                close()
                kind, rows = None, []
            elif not kind:
                head[key] = value
        elif kind and ln and ln[0] != ";":
            rows.append(_numbers(ln))
    close()
    return _add_scans(scans, bank, path)


def _raw4(data, path):
    """The scans over 2theta of a Bruker .raw of version 4. Its layout is not published; this is
    what other readers found out."""
    def get(kind, at):
        return struct.unpack_from("<" + kind, data, at)[0]

    def text(at):
        return re.sub("[^a-z0-9]", "", data[at:at + 24].split(b"\0")[0].decode("latin1").lower())

    scans, others, at = [], set(), 61
    while at + 8 <= len(data):
        if get("I", at) not in (0, 160):                     # a segment about the measurement
            if get("I", at + 4) < 8:
                raise ValueError(f"{path}: damaged RAW4 file")
            at += get("I", at + 4)
            continue
        kind, first, step = text(at + 32), get("d", at + 72), get("d", at + 80)
        n, stride, rest = get("I", at + 88), get("I", at + 136), get("I", at + 140)
        k, at = at + 160, at + 160 + rest
        moving = set()
        while k + 64 <= at and get("I", k + 4) >= 8:
            if get("I", k) == 50 and get("I", k + 8) and abs(get("d", k + 56) - first) < 1e-4:
                moving.add(text(k + 12))
            k += get("I", k + 4)
        if stride < 4 or at + n * stride > len(data):
            raise ValueError(f"{path}: damaged RAW4 file")
        if n and (moving & {"2theta", "twotheta"} or "coupled" in kind or kind == "detectorscan"):
            y = np.ndarray(n, "<f4", data, at, stride).astype(float)
            scans.append((first + step * np.arange(n), y, np.maximum(y, 1)))
        elif n:
            others.add(kind or "unknown")
        at += n * stride
    if others and not scans:
        raise ValueError(f"{path}: no scan of 2theta, only {', '.join(sorted(others))}")
    return scans


def read_brml(path, bank=None):
    """Bruker's .brml, an archive of XML files with one for each scan."""
    scans = []
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if re.search(r"RawData\d+\.xml$", n)]
        for name in sorted(names, key=lambda n: [int(v) for v in re.findall(r"\d+", n)]):
            for route in ElementTree.fromstring(archive.read(name)).iter("DataRoute"):
                scan = _brml_route(route)
                if scan:
                    scans.append(scan)
    return _add_scans(scans, bank, path)


def read_midas(path, bank=None):
    """What MIDAS integrated from area detectors (.zarr.zip): a pattern for each sum of images and
    each slice of the rings, numbered through; slices that the mask leaves empty are not counted."""
    with ZipFile(path) as box:
        names = set(box.namelist())
        sums = sorted({n.split("/")[1] for n in names if re.match(r"OmegaSumFrame/[^/.]+/", n)},
                      key=lambda n: [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", n)])
        if "REtaMap/.zarray" not in names or not sums:
            raise ValueError(f"{path}: not an archive of MIDAS")
        _, angle, _, area = _zarr(box, "REtaMap")
        slices = [k for k in range(area.shape[1]) if np.count_nonzero(area[:, k]) > 20]
        if not slices:
            raise ValueError(f"{path}: the mask leaves no pattern")
        n = int(bank or 1)
        if bank is None and len(sums) * len(slices) > 1:
            raise ValueError(f"{path}: {len(sums) * len(slices)} patterns; choose one with "
                             "'bank: 1'")
        if not 1 <= n <= len(sums) * len(slices):
            raise ValueError(f"{path}: no pattern {n}; there are {len(sums) * len(slices)}")
        which, k = sums[(n - 1) // len(slices)], slices[(n - 1) % len(slices)]
        note = f"OmegaSumFrame/{which}/.zattrs"
        frames = json.loads(box.read(note)).get("Number Of Frames Summed", 1) \
            if note in names else 1
        frames = float(np.ravel(frames)[0])
        counts = _zarr(box, f"OmegaSumFrame/{which}")[:, k]
    seen = area[:, k] > 0
    y, area = counts[seen], area[seen, k]       # y is the counts over the area
    return angle[seen, k], y / frames, np.sqrt(np.maximum(y * area, 1)) / area / frames


def _zarr(box, name):
    """An array of a zarr archive (version 2) in the open zip file `box`."""
    head = json.loads(box.read(f"{name}/.zarray"))
    if head.get("filters") or head.get("order", "C") != "C":
        raise ValueError(f"{box.filename}: {name} is stored in a way that is not read")
    shape, chunks, kind = head["shape"], head["chunks"], np.dtype(head["dtype"])
    out = np.full(shape, head.get("fill_value") or 0, kind)
    there, dot = set(box.namelist()), head.get("dimension_separator", ".")
    for at in np.ndindex(*(-(-s // c) for s, c in zip(shape, chunks))):
        part = f"{name}/{dot.join(map(str, at))}"
        if part in there:
            block = np.frombuffer(_unpacked(box.read(part), head.get("compressor"), chunks, kind),
                                  kind).reshape(chunks)
            place = tuple(slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(at, chunks, shape))
            out[place] = block[tuple(slice(p.stop - p.start) for p in place)]
    return out.astype(float)


def _unpacked(data, how, chunks, kind):
    how = (how or {}).get("id")
    if how is None:
        return data
    if how in ("zlib", "gzip"):
        return zlib.decompress(data, 47)            # either header
    if how != "blosc":
        raise ValueError(f"compression {how} is not read")
    from .images import _h5
    h5py = _h5()                    # its filters know Blosc: hand them the block as it is
    with h5py.File("block", "w", driver="core", backing_store=False) as fh:
        size = int(np.prod(chunks))
        d = fh.create_dataset("x", (size,), kind, chunks=(size,), compression=32001,
                              compression_opts=(0, 0, 0, 0, 5, 1, 1))
        d.id.write_direct_chunk((0,), data)
        return d[:].tobytes()


def _brml_route(route):
    """A scan in columns, whose views say which column is 2theta and which the counts."""
    if route.get("RouteFlag", "Measured") != "Measured":
        return None
    angle = counts = None
    for view in route.iter("RawDataView"):
        kind = next((v.split(":")[-1] for k, v in view.items() if k.endswith("type")), "")
        at = int(view.get("Start", 0))
        if kind == "VaryingRawDataView":
            axes = [(f.get("AxisId") or f.get("FieldName") or "").lower()
                    for f in view.iter("FieldDefinitions")]
            if "twotheta" in axes:
                angle = at + axes.index("twotheta")
        elif kind == "RecordedRawDataView" and counts is None and view.get("Length") == "1":
            counts = at
    rows = [d.text.split(",") for d in route.iter("Datum") if d.text]
    if angle is None or counts is None or not rows:
        return None
    x, y = np.array([[row[angle], row[counts]] for row in rows], float).T
    return x, y, np.maximum(y, 1)


def read_raw(path, bank=None):
    """Bruker's .raw of versions 1 to 4 (`RAW `, `RAW2`, `RAW1.01` and `RAW4`)."""
    data = Path(path).read_bytes()

    def get(kind, at):
        return struct.unpack_from("<" + kind, data, at)[0]

    scans = []
    if data.startswith(b"RAW1.01"):
        at = 712
        for _ in range(get("I", 12)):
            size, n, extra = get("I", at), get("I", at + 4), get("I", at + 256)
            first, step = get("d", at + 16), get("d", at + 176)
            y = np.frombuffer(data, "<f4", n, at + size + extra).astype(float)
            scans.append((first + step * np.arange(n), y, np.maximum(y, 1)))
            at += size + extra + 4 * n
    elif data.startswith(b"RAW2"):
        at = 256
        for _ in range(get("H", 4)):
            size, n = get("H", at), get("H", at + 2)
            step, first = get("f", at + 12), get("f", at + 16)
            y = np.frombuffer(data, "<f4", n, at + size).astype(float)
            scans.append((first + step * np.arange(n), y, np.maximum(y, 1)))
            at += size + 4 * n
    elif data.startswith(b"RAW "):
        at, more = 4, 1
        while more:
            n, step, first = get("I", at), get("f", at + 8), get("f", at + 20)
            more = get("I", at + 148)
            y = np.frombuffer(data, "<f4", n, at + 152).astype(float)
            scans.append((first + step * np.arange(n), y, np.maximum(y, 1)))
            at += 152 + 4 * n
    elif data.startswith(b"RAW4"):
        scans = _raw4(data, path)
    else:
        raise ValueError(f"{path}: not a Bruker RAW file of versions 1 to 4; export it as .uxd or "
                         "columns")
    return _add_scans(scans, bank, path)


# CIF ----------------------------------------------------------------------------------
_POSITIONS = ("_pd_proc_2theta_corrected", "_pd_meas_2theta_scan", "_pd_meas_time_of_flight")
_COUNTS = ("_pd_meas_counts_total", "_pd_meas_intensity_total", "_pd_proc_intensity_total",
           "_pd_proc_intensity_net")


def read_cif(path, bank=None):
    """The measured pattern of a powder CIF; `bank` chooses among several."""
    from gemmi import cif

    found = []
    for block in cif.read(str(path)):
        def column(tag):
            values = list(block.find_values(tag))
            return values if values and any(v not in "?." for v in values) else None

        counts = next((t for t in _COUNTS if column(t)), None)
        if counts is None:
            continue
        raw = column(counts)
        keep = np.array([v not in "?." for v in raw])
        y = np.array([cif.as_number(v) for v in raw])
        place = next((t for t in _POSITIONS if column(t) and len(column(t)) == len(y)), None)
        if place:
            x = np.array([cif.as_number(v) for v in column(place)])
        else:
            ends = [block.find_value(f"_pd_{a}_2theta_range_{b}") for a in ("meas", "proc")
                    for b in ("min", "inc")]
            ends = ends[:2] if ends[0] else ends[2:]
            if not all(ends):
                continue
            x = cif.as_number(ends[0]) + cif.as_number(ends[1]) * np.arange(len(y))
        spread = [re.search(r"\((\d+)\)$", v) for v in raw]
        weights = column("_pd_proc_ls_weight")
        if all(m for m, k in zip(spread, keep) if k):
            digits = [len(v.split("(")[0].partition(".")[2]) for v in raw]
            sigma = np.array([int(m[1]) / 10**d if m else 1 for m, d in zip(spread, digits)])
        elif weights and len(weights) == len(y):
            w = np.array([cif.as_number(v, 0.0) for v in weights])
            sigma = 1 / np.sqrt(np.where(w > 0, w, np.inf), out=np.ones(len(w)), where=w > 0)
            keep &= w > 0
        else:
            sigma = _poisson(y)
        found.append((x[keep], y[keep], sigma[keep]))
    if not found:
        raise ValueError(f"{path}: no measured powder pattern")
    if bank is None and len(found) > 1:
        raise ValueError(f"{path}: {len(found)} patterns; choose one with 'bank: 1'")
    if not 1 <= int(bank or 1) <= len(found):
        raise ValueError(f"{path}: no pattern {bank}; there are {len(found)}")
    return found[int(bank or 1) - 1]


# Igor ---------------------------------------------------------------------------------
def read_igor(path, bank=None):
    """Igor Pro's text, as the diffractometers of J-PARC write it: WAVES with the names, BEGIN, a
    line for each point, END. The first wave is the position, then the counts and the sigma."""
    blocks, rows = [], None
    for ln in _lines(path):
        word = ln.strip().upper()
        if word.startswith("WAVES"):
            names = re.split(r"[,\s]+", ln.strip())[1:]
        elif word == "BEGIN":
            rows = []
        elif word == "END":
            blocks.append((names, rows))
            rows = None
        elif rows is not None and word:
            rows.append([float("nan") if v.upper() == "NAN" else float(v)
                         for v in re.split(r"[,\s]+", ln.strip())])
    blocks = [(n, r) for n, r in blocks if r and len(r[0]) >= 2]
    if not blocks:
        raise ValueError(f"{path}: no WAVES of positions and counts side by side")
    k = int(bank or 1)
    if not 1 <= k <= len(blocks):
        raise ValueError(f"{path}: 'bank' is 1 to {len(blocks)}, a block of WAVES each")
    names, rows = blocks[k - 1]
    if len({len(r) for r in rows}) > 1:
        raise ValueError(f"{path}: the lines of {', '.join(names)} differ in length")
    rows = np.array(rows)[:, :3]
    rows = rows[np.isfinite(rows).all(axis=1)]
    y = rows[:, 1]
    return rows[:, 0], y, rows[:, 2] if rows.shape[1] > 2 and rows[:, 2].any() else _poisson(y)


# Which one ----------------------------------------------------------------------------
def recognise(path):
    """The name of the reader for a file, from what stands in it."""
    start = Path(path).read_bytes()[:20000]
    if start.startswith(b"RAW"):
        return "raw"
    if start.startswith(b"PK"):
        with ZipFile(path) as box:
            return "midas" if "REtaMap/.zarray" in box.namelist() else "brml"
    text = start.decode("utf-8-sig", errors="replace")
    if re.match(r"\s*IGOR\b", text):
        return "igor"
    for name, pattern in (("xrdml", r"<xrdMeasurements"), ("ras", r"^\*RAS_"),
                          ("gsas", r"^BANK +\d+ +\d+"), ("cif", r"^data_\S*\s"),
                          ("uxd", r"^_FILEVERSION|^_2THETA|^_STEPSIZE")):
        if re.search(pattern, text, re.M):
            return name
    lines, start = _data_lines(path)
    first = [_numbers(ln) for ln in lines[start:start + 3]] if start is not None else []
    if len(first) == 3 and len({len(row) for row in first}) == 1 and len(first[0]) in (2, 3):
        return "xy"
    for ln in lines[:12]:
        row = _numbers(ln)
        if len(row) >= 3 and row[1] > 0 and row[2] > row[0] + 2 * row[1]:
            return "steps"
    raise ValueError(f"{path}: unknown format; give 'format' ({', '.join(READERS)})")


def read_auto(path, bank=None, tof=False):
    kind = recognise(path)
    return READERS[kind](path, bank, **({"tof": tof} if kind == "gsas" else {}))


READERS = {"auto": read_auto, "xy": read_xy, "gsas": read_gsas, "steps": read_steps,
           "d1a": read_d1a, "xrdml": read_xrdml, "ras": read_ras, "uxd": read_uxd,
           "raw": read_raw, "brml": read_brml, "midas": read_midas, "igor": read_igor,
           "cif": read_cif}


def read(path, kind="auto", bank=None, tof=False):
    """(positions, counts, sigma) of a powder pattern."""
    if kind not in READERS:
        raise ValueError(f"unknown format '{kind}' ({', '.join(READERS)})")
    return READERS[kind](path, bank, **({"tof": tof} if kind in ("auto", "gsas") else {}))
