"""Files of powder patterns. Where xylib (`pip install xylib-py`) is there it reads them too."""
import json
import struct
from zipfile import ZipFile
import zlib

import numpy as np
import pytest

from aperiodic.project import Project
from aperiodic.readers import READERS, read, recognise

X = 10 + .05 * np.arange(12)
Y = np.array([100, 120, 90, 0, 300, 5000, 700, 80, 95, 101, 99, 100.])


def again(path, block=0):
    """The same scan, as xylib reads it."""
    xylib = pytest.importorskip("xylib")
    b = xylib.load_file(str(path)).get_block(block)
    return np.array([[b.get_column(c).get_value(i) for i in range(b.get_point_count())]
                     for c in (1, 2)])


def check(path, kind, bank=None, x=X, y=Y, sigma=None):
    assert recognise(path) == kind
    got = read(path, bank=bank)
    assert np.allclose(got, read(path, kind, bank))
    assert np.allclose(got[0], x, atol=1e-6) and np.allclose(got[1], y)
    assert np.allclose(got[2], np.sqrt(np.maximum(y, 1)) if sigma is None else sigma)


@pytest.mark.parametrize("text", [
    "\n".join(f"{x:.3f} {y:.0f}" for x, y in zip(X, Y)),
    "XYDATA\nINTER 1.0 1.0 2\nsample 3\n" + "\n".join(f"{x:.3f}, {y:.0f}" for x, y in zip(X, Y)),
    "2theta;counts;error\r\n" + "\r\n".join(f"{x:.3f};{y:.0f};0" for x, y in zip(X, Y))])
def test_columns(tmp_path, text):
    f = tmp_path / "a.xy"
    f.write_text(text)
    check(f, "xy")


def test_igor(tmp_path):
    """The text files of J-PARC, and a file with two blocks."""
    f, s = tmp_path / "a.histogramIgor", 1 + np.sqrt(Y)
    body = "\n".join(f"{x:.6f} {y:.0f} {e:.9f}" for x, y, e in zip(X, Y, s))
    f.write_text(f"IGOR\nWAVES/O tof, yint, yerr\nBEGIN\n{body}\nEND\n")
    check(f, "igor", sigma=s)
    two = "\n".join(f"\t{x:.6f}\t{2 * y:.0f}\tNaN\n\t{x:.6f}\t{2 * y:.0f}\t1" for x, y in zip(X, Y))
    f.write_text(f"IGOR\nX // a comment\nWAVES/D/O tof, yint, yerr\nBEGIN\n{body}\nEND\n"
                 f"X Display yint vs tof\nWAVES a, b, c\nBEGIN\n{two}\nEND\nX SetAxis left 0,1\n")
    check(f, "igor", sigma=s)
    check(f, "igor", bank=2, y=2 * Y, sigma=np.ones(len(Y)))
    with pytest.raises(ValueError, match="1 to 2"):
        read(f, bank=3)
    f.write_text("IGOR\nWAVES a\nBEGIN\n1\n2\nEND\n")
    with pytest.raises(ValueError, match="side by side"):
        read(f)


def test_angles_in_the_header(tmp_path):
    f = tmp_path / "a.dat"
    f.write_text("a sample\n10.0 0.05 10.55 T 4 K\n" + " ".join(f"{y:.0f}." for y in Y[:7]) + "\n"
                 + " ".join(f"{y:.0f}." for y in Y[7:]) + "\n")
    check(f, "steps")
    f.write_text(f.read_text() + " ".join(["3.5"] * 12))        # the sigmas follow
    check(f, "steps", sigma=3.5)
    f.write_text("10 .05 30\n1 2 3\n")
    with pytest.raises(ValueError, match="promise 401"):
        read(f, "steps")


def test_averaged_detectors(tmp_path):
    f = tmp_path / "a.dat"
    f.write_text("  10.00    0.05    0.05\n"
                 + "".join(f"{c:2d}{y:6.0f}" for c, y in zip([1] * 10, Y)) + "\n"
                 + "".join(f"{c:2d}{y:6.0f}" for c, y in zip([4, 4], Y[10:])) + "\n   -1000\n")
    x, y, s = read(f, "d1a")
    assert np.allclose(x, X) and np.allclose(y, Y)
    assert np.allclose(s, np.sqrt(np.maximum(Y, 1) / ([1] * 10 + [4, 4])))


def gsas(path, head, body):
    path.write_text(f"title\nBANK 1 12 {-(-len(body) // 80)} {head}\n" + "\n".join(
        f"{body[k:k + 80]:80}" for k in range(0, len(body), 80)) + "\n")


def test_gsas_angles(tmp_path):
    f = tmp_path / "a.gsa"
    gsas(f, "CONST 1000 5 0 0 STD", "".join(f"  {y:6.0f}" for y in Y))
    check(f, "gsas")
    f.write_text("title\nBANK 1 12 12 CONS 1000 5 0 0 FXY\n" + "\n".join(
        f"{100 * x:.2f} {y}" for x, y in zip(X, Y)))
    check(f, "gsas")


def test_gsas_time_of_flight(tmp_path):
    """The counts of a channel over its width, at its middle."""
    f = tmp_path / "a.gsa"
    edges = 2000 * 1.01**np.arange(13)
    x, w = (edges[1:] + edges[:-1]) / 2, np.diff(edges)
    pairs = "".join(f"{y:8.1f}{np.sqrt(max(y, 1)):8.4f}" for y in Y)
    gsas(f, "SLOG 2000 2253.65 0.01 0 ESD", pairs)
    got = read(f)
    assert np.allclose(got, [x, Y / w, np.sqrt(np.maximum(Y, 1)) / w], rtol=1e-4)
    gsas(f, "CONST 2000 8 0 0 ESD", pairs)          # only the pattern knows that these are times
    assert np.allclose(read(f, tof=True)[:2], [2004 + 8 * np.arange(12), Y / 8])
    assert np.allclose(read(f)[0], 20 + .08 * np.arange(12))
    gsas(f, "RALF 64000 320 65600 0.01 ALT", "".join(
        f"{32 * t:8.0f}{1000 * y / 10:7.0f}{1000 * .1:5.0f}" for t, y in zip(edges, Y)))
    x, y, s = read(f)
    assert np.allclose(x[:-1], (edges[1:-1] + edges[:-2]) / 2, atol=.05)
    assert np.allclose((y / s), Y / 10 / .1)
    # RALF: channels of 10 us up to 2050 us, then of 1 % of the time
    gsas(f, "RALF 64000 320 65600 0.01 ESD", pairs)
    x, y, _ = read(f)
    assert np.allclose(x[:3], [2005, 2015, 2025])
    assert np.allclose(Y, y * ([10] * 5 + [20.5 * 1.01**k for k in range(7)]))


def xrdml(path, *scans, unit="intensities"):
    path.write_text('<?xml version="1.0"?>\n<xrdMeasurements xmlns="http://www.xrdml.com/'
                    'XRDMeasurement/1.5" status="Completed">\n<xrdMeasurement measurementType="Scan" '
                    'status="Completed">\n' + "\n".join(
        f'<scan appendNumber="0" scanAxis="Gonio" status="{status}"><dataPoints>\n<positions '
        f'axis="2Theta" unit="deg"><startPosition>{first}</startPosition><endPosition>'
        f'{first + .55}</endPosition></positions>\n<positions axis="Omega" unit="deg">'
        f'<startPosition>5</startPosition><endPosition>5.275</endPosition></positions>\n{extra}'
        f'<commonCountingTime unit="seconds">1</commonCountingTime>\n<{unit} unit="counts">'
        f'{" ".join(f"{v:.0f}" for v in y)}</{unit}></dataPoints></scan>'
        for first, status, extra, y in scans) + "</xrdMeasurement></xrdMeasurements>")


def test_xrdml(tmp_path):
    f = tmp_path / "a.xrdml"
    xrdml(f, (10, "Completed", "", Y))
    check(f, "xrdml")
    xrdml(f, (10, "Completed", "", Y), (10, "Completed", "", 2 * Y), (10, "Aborted", "", Y[:3]))
    check(f, "xrdml", y=3 * Y, sigma=np.sqrt(np.maximum(Y, 1) + np.maximum(2 * Y, 1)))
    check(f, "xrdml", bank=2, y=2 * Y)
    xrdml(f, (10, "Completed", "", Y), (20, "Completed", "", Y))
    with pytest.raises(ValueError, match="different angles; choose one"):
        read(f)
    check(f, "xrdml", bank=2, x=X + 10)
    factors = np.where(Y > 1000, 10, 1)
    extra = f"<beamAttenuationFactors>{' '.join(map(str, factors))}</beamAttenuationFactors>\n"
    raw = np.round(Y / factors)
    sigma = factors * np.sqrt(np.maximum(raw, 1))
    xrdml(f, (10, "Completed", extra, Y))
    check(f, "xrdml", sigma=sigma)
    xrdml(f, (10, "Completed", extra, raw), unit="counts")
    check(f, "xrdml", sigma=sigma)


def test_rigaku(tmp_path):
    f = tmp_path / "a.ras"
    factors = np.where(Y > 1000, 10, 1)

    def write(unit, speed, scale):
        f.write_text('*RAS_DATA_START\n*RAS_HEADER_START\n*MEAS_SCAN_MODE "CONTINUOUS"\n'
                     f'*MEAS_SCAN_SPEED "{speed}"\n*MEAS_SCAN_UNIT_Y "{unit}"\n*RAS_HEADER_END\n'
                     "*RAS_INT_START\n" + "\n".join(
            f"{x:.4f} {y / a * scale:.4f} {a:.4f}" for x, y, a in zip(X, Y, factors))
                     + "\n*RAS_INT_END\n*RAS_DATA_END\n")
    sigma = factors * np.sqrt(np.maximum(Y / factors, 1))
    write("counts", 1, 1)
    check(f, "ras", sigma=sigma)
    write("cps", 6, 2)                              # 0.05 degrees at 6 degrees a minute: 0.5 s
    check(f, "ras", y=2 * Y, sigma=2 * sigma)


def test_uxd(tmp_path):
    f = tmp_path / "a.uxd"
    head = "; a comment\n_FILEVERSION=2\n_SAMPLE='x'\n; (Data for Range number 1)\n_DRIVE='COUPLED'\n"
    head += "_STEPTIME=2.0\n_STEPSIZE=0.05\n_STEPMODE='C'\n_START=10.0\n_2THETA=10.0\n"
    f.write_text(head + "_COUNTS\n" + "\n".join(
        " ".join(f"{y:.0f}" for y in Y[k:k + 5]) for k in range(0, 12, 5)) + "\n")
    check(f, "uxd")
    assert np.allclose(again(f), [X, Y])
    f.write_text(head + "_2THETACPS\n" + "\n".join(f"{x:.2f} {y / 2}" for x, y in zip(X, Y)))
    check(f, "uxd", y=Y / 2, sigma=np.sqrt(np.maximum(Y, 1)) / 2)
    f.write_text(head + "_COUNTS\n" + "\n".join(f"{y}" for y in Y) + "\n"
                 + head[head.index("_DRIVE"):] + "_COUNTS\n" + "\n".join(f"{y}" for y in Y))
    check(f, "uxd", y=2 * Y, sigma=np.sqrt(2 * np.maximum(Y, 1)))


def bruker(version, ranges):
    out = bytearray()

    def put(at, kind, *values):
        out[at:at + struct.calcsize("<" + kind)] = struct.pack("<" + kind, *values)

    if version == 3:
        out += b"RAW1.01\0" + bytes(704)
        put(8, "II", 1, ranges)
    elif version == 2:
        out += b"RAW2" + bytes(252)
        put(4, "H", ranges)
    else:
        out += b"RAW "
    for k in range(ranges):
        at = len(out)
        if version == 3:
            out += bytes(304 + 40)
            put(at, "IIdd", 304, 12, 5.0, 10.0)
            put(at + 176, "d", .05)
            put(at + 256, "I", 40)
        elif version == 2:
            out += bytes(256)
            put(at, "HH", 256, 12)
            put(at + 12, "ff", .05, 10)
        else:
            out += bytes(152)
            put(at, "I", 12)
            put(at + 8, "f", .05)
            put(at + 20, "f", 10)
            put(at + 148, "I", ranges - 1 - k)
        out += np.asarray((k + 1) * Y, "<f4").tobytes()
    return bytes(out)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_bruker_raw(tmp_path, version):
    f = tmp_path / "a.raw"
    f.write_bytes(bruker(version, 1))
    check(f, "raw")
    f.write_bytes(bruker(version, 2))
    check(f, "raw", bank=2, y=2 * Y)
    check(f, "raw", y=3 * Y, sigma=np.sqrt(np.maximum(Y, 1) + np.maximum(2 * Y, 1)))
    for k in 0, 1:
        assert np.allclose(again(f, k), [X, (k + 1) * Y], atol=1e-5)
    f.write_bytes(b"RAW5.00" + bytes(100))
    with pytest.raises(ValueError, match="versions 1 to 4"):
        read(f)


def raw4(scans, kind=b"Locked Coupled", drive=b"Theta"):
    """In the layout that the reader was written from; no real file was at hand."""
    out = b"RAW4.00".ljust(61, b"\0") + struct.pack("<II", 10, 20) + bytes(12)
    for factor in range(1, scans + 1):
        head = bytearray(160)
        struct.pack_into("<24s", head, 32, kind)
        struct.pack_into("<ddI", head, 72, X[0], X[1] - X[0], len(X))
        struct.pack_into("<II", head, 136, 8, 80)
        axis = bytearray(80)
        struct.pack_into("<III24s", axis, 0, 50, 80, 1, drive)
        struct.pack_into("<d", axis, 56, X[0])
        out += bytes(head + axis) + np.column_stack([factor * Y, 0 * Y]).astype("<f4").tobytes()
    return out


def test_bruker_raw_of_version_4(tmp_path):
    f = tmp_path / "a.raw"
    f.write_bytes(raw4(2))
    check(f, "raw", bank=2, y=2 * Y)
    check(f, "raw", y=3 * Y, sigma=np.sqrt(np.maximum(Y, 1) + np.maximum(2 * Y, 1)))
    f.write_bytes(raw4(1, b"Something", b"2Theta"))
    check(f, "raw")
    f.write_bytes(raw4(1, b"Rocking Curve"))
    with pytest.raises(ValueError, match="only rockingcurve"):
        read(f)
    f.write_bytes(raw4(1)[:-9])
    with pytest.raises(ValueError, match="damaged"):
        read(f)


def brml(folder, scans, axis="TwoTheta"):
    """In the layout that the reader was written from; no real file was at hand."""
    path = folder / "a.brml"
    with ZipFile(path, "w") as z:
        z.writestr("Experiment0/DataContainer.xml", "<DataContainer/>")
        for k in range(scans):
            rows = "".join(f"<Datum>1,1,{x:.4f},{x / 2:.4f},{(k + 1) * y:.0f}</Datum>"
                           for x, y in zip(X, Y))
            z.writestr(f"Experiment0/RawData{k}.xml", f"""<?xml version="1.0"?>
<RawData xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><DataRoutes>
<DataRoute RouteFlag="Measured"><DataViews>
<RawDataView Start="0" Length="2" xsi:type="FixedRawDataView"/>
<RawDataView Start="2" Length="2" xsi:type="VaryingRawDataView"><Varying>
<FieldDefinitions AxisId="{axis}"/><FieldDefinitions AxisId="Theta"/></Varying></RawDataView>
<RawDataView Start="4" Length="1" xsi:type="RecordedRawDataView"/></DataViews>{rows}</DataRoute>
<DataRoute RouteFlag="Final"><Datum>1,1,1,1,1</Datum></DataRoute></DataRoutes></RawData>""")
    return path


def test_bruker_brml(tmp_path):
    check(brml(tmp_path, 1), "brml")
    check(brml(tmp_path, 2), "brml", bank=2, y=2 * Y)
    with pytest.raises(ValueError, match="no scan of 2theta"):
        read(brml(tmp_path, 1, "Phi"))


def blosc(block):
    """A block as Blosc packs it, taken out of an HDF5 file."""
    h5py, plugin = pytest.importorskip("h5py"), pytest.importorskip("hdf5plugin")
    with h5py.File("a", "w", driver="core", backing_store=False) as fh:
        d = fh.create_dataset("x", data=block.ravel(), chunks=(block.size,),
                              **plugin.Blosc("zstd", 5, plugin.Blosc.SHUFFLE))
        return d.id.read_direct_chunk((0,))[1]


@pytest.mark.parametrize("how", ["zlib", "blosc", None])
def test_midas(tmp_path, how):
    rng, points, slices = np.random.default_rng(4), 90, 3
    where = np.zeros((4, points, slices))
    where[1] = np.linspace(2, 9, points)[:, None]
    where[3] = rng.uniform(50, 60, (points, slices))
    where[3, 10:, 1], where[3, :20, 2] = 0, 0           # a slice behind the mask, one half so
    counts = rng.poisson(900, (2, points, slices))
    y = counts / np.where(where[3] > 0, where[3], 1)
    pack = {"zlib": lambda b: zlib.compress(b.tobytes()), "blosc": blosc,
            None: lambda b: b.tobytes()}[how]

    def store(box, name, a, chunks):
        box.writestr(f"{name}/.zarray", json.dumps({
            "shape": a.shape, "chunks": chunks, "dtype": "<f8", "order": "C", "fill_value": 0.0,
            "filters": None, "compressor": how and {"id": how}, "zarr_format": 2}))
        for at in np.ndindex(*(-(-s // c) for s, c in zip(a.shape, chunks))):
            block = np.zeros(chunks)                    # those at the edge are whole too
            part = a[tuple(slice(i * c, (i + 1) * c) for i, c in zip(at, chunks))]
            block[tuple(map(slice, part.shape))] = part
            box.writestr(f"{name}/" + ".".join(map(str, at)), pack(block))
    file = tmp_path / "a.zarr.zip"
    with ZipFile(file, "w") as box:
        store(box, "REtaMap", where, (2, 40, 2))
        for k, name in enumerate(("LastFrameNumber_9", "LastFrameNumber_19")):
            store(box, f"OmegaSumFrame/{name}", y[k], (50, 3))
            box.writestr(f"OmegaSumFrame/{name}/.zattrs", '{"Number Of Frames Summed": 10}')
    assert recognise(file) == "midas"
    for bank, (k, s) in enumerate(((0, 0), (0, 2), (1, 0), (1, 2)), 1):
        x, got, sigma = read(file, bank=bank)
        seen = where[3, :, s] > 0
        assert np.array_equal(x, where[1, seen, s])
        assert got == pytest.approx(y[k][seen, s] / 10)
        assert got / sigma == pytest.approx(np.sqrt(counts[k][seen, s]))
    with pytest.raises(ValueError, match="4 patterns; choose one"):
        read(file)
    with pytest.raises(ValueError, match="no pattern 5"):
        read(file, bank=5)


def test_cif(tmp_path):
    f = tmp_path / "a.cif"
    f.write_text("data_a\n_cell_length_a 5\ndata_b\nloop_\n_pd_meas_2theta_scan\n"
                 "_pd_meas_counts_total\n" + "\n".join(f"{x:.2f} {y:.0f}" for x, y in zip(X, Y)))
    check(f, "cif")
    f.write_text("data_b\n_pd_proc_2theta_range_min 10\n_pd_proc_2theta_range_inc 0.05\nloop_\n"
                 "_pd_proc_intensity_total\n" + "\n".join(f"{y:.1f}(25)" for y in Y))
    check(f, "cif", sigma=2.5)
    f.write_text("data_b\nloop_\n_pd_proc_2theta_corrected\n_pd_proc_intensity_total\n"
                 "_pd_proc_ls_weight\n10.0 . .\n" + "\n".join(
        f"{x + .05:.2f} {y:.1f} 0.04" for x, y in zip(X, Y)))
    check(f, "cif", x=X + .05, sigma=5)


def test_a_project_takes_any_of_them(tmp_path):
    (tmp_path / "a.raw").write_bytes(bruker(3, 2))
    job = """
phases:
  - {name: A, cell: [5, 5, 5, 90, 90, 90], symmetry: P 1, lebail: true}
patterns:
  - {file: a.raw, bank: 2, wavelength: 1.54, background: 1, profile: {W: 0.01}, phases: {A: {}}}
"""
    (tmp_path / "job.yaml").write_text(job)
    p, = Project.load(tmp_path / "job.yaml").patterns()
    assert np.allclose(p.y, 2 * Y)
    (tmp_path / "job.yaml").write_text(job.replace("bank: 2", "format: nothing"))
    with pytest.raises(ValueError, match="unknown format 'nothing'"):
        Project.load(tmp_path / "job.yaml").patterns()
    (tmp_path / "b.txt").write_text("nothing here\n")
    with pytest.raises(ValueError, match="unknown format; give"):
        read(tmp_path / "b.txt")
    assert "auto" in READERS


def test_gsas_zeros_that_fill_the_last_line(tmp_path):
    f = tmp_path / "a.gsa"
    gsas(f, "CONST 1000 5 0 0 STD", "".join(f"  {y:6.0f}" for y in [0, 0, 7, 0, 5, *[0] * 7]))
    x, y = READERS["gsas"](f)[:2]
    assert np.allclose(x, [10.1, 10.15, 10.2]) and y.tolist() == [7, 0, 5]


@pytest.mark.parametrize("kind", ["FXY", "FXYE"])
def test_gsas_flight_times_are_the_starts_of_their_channels(tmp_path, kind):
    f = tmp_path / "a.gsa"
    x = 2000 * 1.01**np.arange(12)
    rows = [f"{t:12.3f}{v:10.2f}" + (f"{np.sqrt(max(v, 1)):10.4f}" if kind == "FXYE" else "")
            for t, v in zip(x, Y)]
    f.write_text(f"title\nBANK 3 12 12 SLOG 2000 2300 0.01 0 {kind}\n" + "\n".join(rows) + "\n")
    got = read(f, tof=True)[0]                      # bank 3 is the first and the only one
    assert np.allclose(got[:-1], (x[1:] + x[:-1]) / 2, rtol=1e-4)
    assert np.allclose(read(f, tof=True, bank=3)[0], got)
    with pytest.raises(ValueError, match="no BANK 1"):
        read(f, tof=True, bank=1)


FCF = """data_a
_cell_length_a 5
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_squared_calc
_refln_F_squared_meas
_refln_F_squared_sigma
_refln_observed_status
 1 0 0 10.1 9.5 0.5 o
 0 0 -2 4.0 -0.3 0.4 <
 0 1 0 0.0 7.0 0.4 x
 0 1 1 3.0 ? ? o
"""


def test_intensities_of_a_cif(tmp_path):
    """An .fcf of SHELXL, and one with F: the square, and twice F times its esd."""
    from aperiodic.data import read_cif
    path = tmp_path / "a.fcf"
    path.write_text(FCF)
    data = read_cif(path)
    assert data.H[:, :3].tolist() == [[1, 0, 0], [0, 0, -2]]
    assert np.allclose(data.I, [9.5, -0.3]) and np.allclose(data.sigma, [0.5, 0.4])
    path.write_text(FCF.replace("F_squared_", "F_"))
    data = read_cif(path)
    assert np.allclose(data.I, [9.5**2, -0.09]) and np.allclose(data.sigma, [9.5, 0.24])
    path.write_text("data_a\n_cell_length_a 5\n")
    with pytest.raises(ValueError, match="no observed intensities"):
        read_cif(path)
