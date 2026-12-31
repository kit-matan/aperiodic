"""Detector images written here in each format, and what the readers make of them.

`GRAM` was computed from the same files by dxtbx 3.31 of DIALS: the products of the reciprocal
vectors seen at four places of the detector, which do not depend on the axes of the laboratory,
and the volume of three of them, whose sign tells the hand. For Bruker's images the sign is not
that of dxtbx but the one with which SAINT's own orientation matrix comes back from the
positions in its .p4p file."""

import gzip
import importlib.util
from pathlib import Path
import struct

import numpy as np
import pytest

from aperiodic import images
from aperiodic.images import open_scans, without

WIDE, HIGH = 96, 64
WAVE = 0.71073
POINTS = ((3.5, 5.5), (90.5, 10.5), (20.5, 60.5), (70.5, 40.5))         # pixels, fast and slow


def picture(top, k=0, low=0):
    """Counts of every size up to `top`, with steep and with small steps."""
    rng = np.random.default_rng(k)
    image = rng.poisson(5, (HIGH, WIDE)).astype(np.int64)
    at = rng.integers(0, WIDE * HIGH, 60)
    image.ravel()[at] = np.exp(rng.uniform(0, np.log(top), 60))
    image.ravel()[at[0]] = top
    if low:
        image[10:12, 30:50] = low
    return image


# Writers ----------------------------------------------------------------------------------------
def byte_offset(image):
    out, last = bytearray(), 0
    for v in image.ravel().tolist():
        d, last = v - last, v
        if abs(d) < 128:
            out += struct.pack("<b", d)
        elif abs(d) < 2**15:
            out += b"\x80" + struct.pack("<h", d)
        else:
            out += b"\x80\x00\x80" + struct.pack("<i", d)
    return bytes(out)


def cbf(path, k, image, more=""):
    body = byte_offset(image)
    text = f"""###CBF: VERSION 1.5, CBFlib v0.7.8 - SLS/DECTRIS PILATUS detectors

data_{path.stem}

_array_data.header_convention "PILATUS_1.2"
_array_data.header_contents
;
# Detector: PILATUS 100K, S/N 1-0001
# 2026-01-01T00:00:00.000
# Pixel_size 172e-6 m x 172e-6 m
# Silicon sensor, thickness 0.000320 m
# Exposure_time 0.2000000 s
# Exposure_period 0.2030000 s
# Tau = 0 s
# Count_cutoff 1048500 counts
# Threshold_setting: 8000 eV
# N_excluded_pixels = 40
# Wavelength {WAVE} A
# Detector_distance 0.06000 m
# Beam_xy (50.50, 30.25) pixels
# Start_angle {10 + .5 * k:.4f} deg.
# Angle_increment 0.5000 deg.
;
{more}
_array_data.data
;
--CIF-BINARY-FORMAT-SECTION--
Content-Type: application/octet-stream;
     conversions="x-CBF_BYTE_OFFSET"
Content-Transfer-Encoding: BINARY
X-Binary-Size: {len(body)}
X-Binary-ID: 1
X-Binary-Element-Type: "signed 32-bit integer"
X-Binary-Element-Byte-Order: LITTLE_ENDIAN
X-Binary-Number-of-Elements: {image.size}
X-Binary-Size-Fastest-Dimension: {WIDE}
X-Binary-Size-Second-Dimension: {HIGH}
X-Binary-Size-Padding: 0

"""
    path.write_bytes(text.replace("\n", "\r\n").encode() + b"\x0c\x1a\x04\xd5" + body
                     + b"\r\n--CIF-BINARY-FORMAT-SECTION----\r\n;\r\n")


def axes(k):
    """A kappa goniometer that turns about phi, and a detector swung by 2-theta."""
    return f"""_diffrn.id TEST
_diffrn.crystal_id xtal001
loop_
_diffrn_source.diffrn_id
_diffrn_source.source
_diffrn_source.type
TEST synchrotron 'none'

loop_
_diffrn_radiation.diffrn_id
_diffrn_radiation.wavelength_id
_diffrn_radiation.monochromator
_diffrn_radiation.polarizn_source_ratio
_diffrn_radiation.polarizn_source_norm
_diffrn_radiation.div_x_source
_diffrn_radiation.div_y_source
_diffrn_radiation.div_x_y_source
TEST WAVELENGTH1 'Si 111' 0.8 0.0 0.08 0.01 0.00

loop_
_diffrn_detector.diffrn_id
_diffrn_detector.id
_diffrn_detector.type
_diffrn_detector.number_of_axes
TEST DETECTOR 'drawn' 2

loop_
_diffrn_detector_axis.detector_id
_diffrn_detector_axis.axis_id
DETECTOR DETECTOR_2THETA
DETECTOR DETECTOR_Z

loop_
_diffrn_detector_element.id
_diffrn_detector_element.detector_id
ELEMENT1 DETECTOR

loop_
_diffrn_data_frame.id
_diffrn_data_frame.detector_element_id
_diffrn_data_frame.array_id
_diffrn_data_frame.binary_id
FRAME1 ELEMENT1 ARRAY1 1

loop_
_diffrn_scan.id
_diffrn_scan.frame_id_start
_diffrn_scan.frame_id_end
_diffrn_scan.frames
SCAN1 FRAME1 FRAME1 1

loop_
_diffrn_measurement.diffrn_id
_diffrn_measurement.id
_diffrn_measurement.number_of_axes
_diffrn_measurement.method
_diffrn_measurement.sample_detector_distance
TEST GONIOMETER 3 rotation 60.00

loop_
_diffrn_measurement_axis.measurement_id
_diffrn_measurement_axis.axis_id
GONIOMETER GONIOMETER_OMEGA
GONIOMETER GONIOMETER_KAPPA
GONIOMETER GONIOMETER_PHI

loop_
_diffrn_radiation_wavelength.id
_diffrn_radiation_wavelength.wavelength
_diffrn_radiation_wavelength.wt
WAVELENGTH1 {WAVE} 1

loop_
_diffrn_scan_frame.frame_id
_diffrn_scan_frame.frame_number
_diffrn_scan_frame.integration_time
_diffrn_scan_frame.exposure_time
_diffrn_scan_frame.scan_id
_diffrn_scan_frame.date
FRAME1 1 0.2 0.2 SCAN1 2026-01-01T00:00:00

loop_
_axis.id
_axis.type
_axis.equipment
_axis.depends_on
_axis.vector[1]
_axis.vector[2]
_axis.vector[3]
_axis.offset[1]
_axis.offset[2]
_axis.offset[3]
GONIOMETER_OMEGA rotation goniometer . 1 0 0 . . .
GONIOMETER_KAPPA rotation goniometer GONIOMETER_OMEGA 0.64279 0.76604 0 . . .
GONIOMETER_PHI rotation goniometer GONIOMETER_KAPPA 1 0 0 . . .
SOURCE general source . 0 0 1 . . .
GRAVITY general gravity . 0 -1 0 . . .
DETECTOR_2THETA rotation detector . 1 0 0 . . .
DETECTOR_Z translation detector DETECTOR_2THETA 0 0 -1 0 0 0
ELEMENT_X translation detector DETECTOR_Z 1 0 0 -8.6860 5.2030 0
ELEMENT_Y translation detector ELEMENT_X 0 -1 0 0 0 0

loop_
_diffrn_scan_axis.scan_id
_diffrn_scan_axis.axis_id
_diffrn_scan_axis.angle_start
_diffrn_scan_axis.angle_range
_diffrn_scan_axis.angle_increment
_diffrn_scan_axis.displacement_start
_diffrn_scan_axis.displacement_range
_diffrn_scan_axis.displacement_increment
SCAN1 GONIOMETER_OMEGA 25.0 0.0 0.0 0.0 0.0 0.0
SCAN1 GONIOMETER_KAPPA -40.0 0.0 0.0 0.0 0.0 0.0
SCAN1 GONIOMETER_PHI {10 + .5 * k} 0.5 0.5 0.0 0.0 0.0
SCAN1 DETECTOR_2THETA 15.0 0.0 0.0 0.0 0.0 0.0
SCAN1 DETECTOR_Z 0.0 0.0 0.0 60.0 0.0 0.0
SCAN1 ELEMENT_X 0.0 0.0 0.0 0.0 0.0 0.0
SCAN1 ELEMENT_Y 0.0 0.0 0.0 0.0 0.0 0.0

loop_
_diffrn_scan_frame_axis.frame_id
_diffrn_scan_frame_axis.axis_id
_diffrn_scan_frame_axis.angle
_diffrn_scan_frame_axis.displacement
FRAME1 GONIOMETER_OMEGA 25.0 0.0
FRAME1 GONIOMETER_KAPPA -40.0 0.0
FRAME1 GONIOMETER_PHI {10 + .5 * k} 0.0
FRAME1 DETECTOR_2THETA 15.0 0.0
FRAME1 DETECTOR_Z 0.0 60.0
FRAME1 ELEMENT_X 0.0 0.0
FRAME1 ELEMENT_Y 0.0 0.0

loop_
_array_structure_list.array_id
_array_structure_list.index
_array_structure_list.dimension
_array_structure_list.precedence
_array_structure_list.direction
_array_structure_list.axis_set_id
ARRAY1 1 {WIDE} 1 increasing ELEMENT_X
ARRAY1 2 {HIGH} 2 increasing ELEMENT_Y

loop_
_array_structure_list_axis.axis_set_id
_array_structure_list_axis.axis_id
_array_structure_list_axis.displacement
_array_structure_list_axis.displacement_increment
ELEMENT_X ELEMENT_X 0.0 0.172
ELEMENT_Y ELEMENT_Y 0.0 0.172

loop_
_array_element_size.array_id
_array_element_size.index
_array_element_size.size
ARRAY1 1 0.000172
ARRAY1 2 0.000172

loop_
_array_intensities.array_id
_array_intensities.binary_id
_array_intensities.linearity
_array_intensities.gain
_array_intensities.gain_esd
_array_intensities.overload
_array_intensities.undefined_value
ARRAY1 1 linear 1.0 . 1048500 -1

loop_
_array_structure.id
_array_structure.encoding_type
_array_structure.compression_type
_array_structure.byte_order
ARRAY1 "signed 32-bit integer" CBF_BYTE_OFFSET little_endian
"""


def adsc(path, k, image):
    head = f"""{{
HEADER_BYTES=  512;
DIM=2;
BYTE_ORDER=little_endian;
TYPE=unsigned_short;
SIZE1={WIDE};
SIZE2={HIGH};
PIXEL_SIZE=0.1024;
BIN=2x2;
DETECTOR_SN=900;
DATE=Thu Jan  1 00:00:00 2026;
TIME=1.00;
DISTANCE=60.000;
PHI={10 + .5 * k:.3f};
OSC_START={10 + .5 * k:.3f};
OSC_RANGE=0.500;
WAVELENGTH={WAVE};
BEAM_CENTER_X=3.1000;
BEAM_CENTER_Y=5.0000;
}}
"""
    path.write_bytes(head.encode().ljust(512, b" ") + image.astype("<u2").tobytes())


def dtrek(path, k, image):
    """The detector swung by 2-theta, the crystal turned about omega with chi and phi set."""
    stored = np.where(image < 2**15, image, 2**15 + (image // 32)).astype(">u2")
    fields = dict(
        HEADER_BYTES=" 4096", DIM="2", BYTE_ORDER="big_endian", TYPE="unsigned short",
        Data_type="unsigned short int", COMPRESSION="None", SIZE1=WIDE, SIZE2=HIGH,
        RAXIS_COMPRESSION_RATIO=32, DETECTOR_NUMBER=1, DETECTOR_NAMES="CCD_",
        CCD_DETECTOR_DESCRIPTION="Saturn, drawn", CCD_DETECTOR_DIMENSIONS=f"{WIDE} {HIGH}",
        CCD_DETECTOR_SIZE="9.6 6.4", CCD_DETECTOR_VECTORS="1 0 0 0 1 0",
        CCD_GONIO_DESCRIPTION="Eulerian", CCD_GONIO_NAMES="RotZ RotX/Swing RotY TransX TransY "
        "TransZ/Dist", CCD_GONIO_UNITS="deg deg deg mm mm mm",
        CCD_GONIO_VECTORS="0 0 1 -1 0 0 0 1 0 1 0 0 0 1 0 0 0 -1",
        CCD_GONIO_NUM_VALUES=6, CCD_GONIO_VALUES="0.3 12 -0.2 0.4 0.1 60",
        CCD_SPATIAL_DISTORTION_TYPE="Simple_spatial",
        CCD_SPATIAL_DISTORTION_INFO="50.5 30.25 0.1 0.1",
        CCD_SPATIAL_DISTORTION_VECTORS="1 0 0 -1", CCD_SPATIAL_BEAM_POSITION="50.5 30.25",
        CCD_UNBINNED_BEAM_POSITION="50.5 30.25", CCD_UNBINNED_DIMENSIONS=f"{WIDE} {HIGH}",
        CRYSTAL_GONIO_DESCRIPTION="Eulerian 3 circle", CRYSTAL_GONIO_NAMES="Omega Chi Phi",
        CRYSTAL_GONIO_NUM_VALUES=3, CRYSTAL_GONIO_UNITS="deg deg deg",
        CRYSTAL_GONIO_VALUES="10 45 30", CRYSTAL_GONIO_VECTORS="1 0 0 0 0 1 1 0 0",
        ROTATION=f"{10 + .5 * k} {10.5 + .5 * k} 0.5 2.0 0 0 0 0 0 0",
        ROTATION_AXIS_NAME="Omega", ROTATION_VECTOR="1 0 0", SATURATED_VALUE=1000000,
        SCAN_ROTATION="10 11.5 0.5 2.0 0 0 0 0 0 0", SCAN_ROTATION_AXIS_NAME="Omega",
        SCAN_ROTATION_VECTOR="1 0 0", SCAN_WAVELENGTH=WAVE, SCAN_DET_RELZERO="0 0 0",
        SOURCE_CROSSFIRE="0 0 0 0", SOURCE_POLARZ="0.5 1 0 0", SOURCE_VECTORS="0 0 1 0 1 0 1 0 0",
        SOURCE_WAVELENGTH=f"1 {WAVE}", SCAN_CRYSTAL_RELZERO="0 0 0", DTREK_DATE_TIME="01-Jan-2026 "
        "00:00:00", DTREK_VERSION="d*TREK version 9.9D", SCAN_TEMPLATE="d?.img",
        DETECTOR_IDENTIFICATION="", OPTICS_NAME="", CCD_SERIAL_NUMBER="1", FILENAME=path.name)
    head = "{\n" + "".join(f"{a}={b};\n" for a, b in fields.items()) + "}\n\f"
    path.write_bytes(head.encode().ljust(4096, b" ") + stored.tobytes())


def bruker(path, k, image, form=100, turning="omega", program="", words=()):
    """One byte a pixel, with lists of what does not go into it."""
    side = 128                                          # only square ones are common
    whole = np.zeros((side, side), np.int64) + 5
    whole[:HIGH, :WIDE] = image
    omega = 10 + .5 * k if turning == "omega" else 25.0
    phi = 10 + .5 * k if turning == "phi" else 40.0
    axis = 2 if turning == "omega" else 3
    base, lists = 32 if form == 100 else 0, b""
    shown = whole + base
    if form == 100:
        two = shown[shown >= 65535]
        middle = shown[shown >= 255]
        pad = lambda b: b.ljust(-(-len(b) // 16) * 16, b"\0")
        lists = pad(np.where(middle < 65535, middle, 65535).astype("<u2").tobytes()) \
            + pad(two.astype("<u4").tobytes())
        over = f"-1 {len(middle)} {len(two)}"
        shown = np.minimum(shown, 255)
    else:
        at = np.flatnonzero(whole.ravel() >= 255)
        lists = "".join(f"{whole.ravel()[a]:9d}{a:7d}" for a in at).encode()
        over = f"{len(at)}"
        shown = np.minimum(whole, 255)
    lines = [
        ("FORMAT", form), ("VERSION", 18 if form == 100 else 9), ("HDRBLKS", 15),
        ("TYPE", "Some frame"), ("SITE", ""), ("MODEL", "D8"), ("USER", ""), ("SAMPLE", ""),
        ("SETNAME", ""), ("RUN", 1), ("SAMPNUM", 1), *[("TITLE", "")] * 8,
        ("NCOUNTS", f"{whole.sum()} 0"), ("NOVERFL", over), ("MINIMUM", 0),
        ("MAXIMUM", whole.max()), ("NONTIME", 0), ("NLATE", 0), ("FILENAM", path.name),
        ("CREATED", "01-Jan-2026 00:00:00"), ("CUMULAT", "2.0"), ("ELAPSDR", "2.0"),
        ("ELAPSDA", "2.0"), ("OSCILLA", 0), ("NSTEPS", 1), ("RANGE", "0.5"),
        ("START", 10 + .5 * k), ("INCREME", "0.5"), ("NUMBER", k + 1), ("NFRAMES", 3),
        ("ANGLES", f"-12.0 {omega} {phi} 54.7"), ("NOVER64", "0 0 0"), ("NPIXELB", "1 1"),
        ("NROWS", side), ("NCOLS", side), ("WORDORD", 0), ("LONGORD", 0), ("TARGET", "Mo"),
        ("SOURCEK", 50), ("SOURCEM", 30), ("FILTER", "Graphite"), ("CELL", "1 1 1 90 90"),
        ("CELL", "90"), ("MATRIX", "1 0 0 0 1"), ("MATRIX", "0 0 0 1"), ("LOWTEMP", "0 0 0"),
        ("ZOOM", "0.5 0.5 1"), ("CENTER", "50.5 60.25 50.5 60.25"), ("DISTANC", "5.5 6.0"),
        ("TRAILER", 0), ("COMPRES", "NONE"), ("LINEAR", "1.0 0.0"), ("PHD", "0 0"),
        ("PREAMP", 0), ("CORRECT", ""), ("WARPFIL", "LINEAR"),
        ("WAVELEN", f"{WAVE} 0.70930 0.71359 0.63229"), ("MAXXY", "1 1"), ("AXIS", axis),
        ("ENDING", f"-12.0 {omega + .5 * (axis == 2)} {phi + .5 * (axis == 3)} 54.7"),
        ("DETPAR", "0 0 0 0 0"), ("DETPAR", "0"), ("LUT", ""), ("DISPLIM", "0 63"),
        ("PROGRAM", program), ("ROTATE", 0), ("BITMASK", "$NULL"),
        ("OCTMASK", f"0 0 0 {side - 1} {side - 1} {2 * side - 2}"),
        ("OCTMASK", f"{side - 1} {side - 1}"), ("ESDCELL", "0 0 0 0 0"), ("ESDCELL", "0"),
        ("DETTYPE", "CMOS-PHOTONII 10.0 0.5 0 0.425 0.035 1"), ("NEXP", f"1 0 {base} 0 0"),
        ("CCDPARM", "2.0 36.6 36.6 0 163810"), ("CHEM", ""), ("MORPH", ""), ("CCOLOR", ""),
        ("CSIZE", ""), ("DNSMET", ""), ("DARK", ""), ("AUTORNG", "0 0 0 0 163809"),
        ("ZEROADJ", "0 0 0 0"), ("XTRANS", "0 0 0"), ("HKL&XY", "0 0 0 0 0"),
        ("AXES2", "0 0 0 0"), ("ENDING2", "0 0 0 0"), ("FILTER2", "0 0 0 1"), ("LEPTOS", "")]
    lines = [(a, dict(words).get(a, b)) for a, b in lines]
    head = b"".join(f"{a:<7}:{b}".ljust(80).encode() for a, b in lines)
    path.write_bytes(head.ljust(15 * 512, b".") + shown.astype(np.uint8).tobytes() + lists)


@pytest.mark.parametrize("rows, columns, per_cm", [
    (512, 512, 74.074), (1024, 1024, 37.037), (1024, 768, 37.037), (768, 512, 74.074),
    (512, 768, 74.074)])
def test_the_pixels_of_an_oblong_bruker_detector(tmp_path, rows, columns, per_cm):
    """Those of the Photon detectors are 0.135 mm, whatever part of the sensor is there. The
    version of a program looks like a number and is none."""
    file = tmp_path / "a_01_0001.sfrm"
    bruker(file, 0, np.zeros((HIGH, WIDE), int), program="BIS V6.2.12/2019-10-28 8.5.0.27", words={
        "NROWS": rows, "NCOLS": columns, "DETTYPE": f"PHOTON {per_cm} 0.5 0 0.425 0.035 1"})
    scan = images._bruker([file])
    assert scan.size == (columns, rows)
    assert np.linalg.norm(scan.fast) == pytest.approx(.135, rel=1e-4)
    assert np.linalg.norm(scan.slow) == pytest.approx(.135, rel=1e-4)


def packed(line, blocks):
    """One line of a CrysAlis image."""
    steps = np.diff(line, prepend=0).tolist()

    def one(d):
        if -127 <= d < 127:
            return bytes([d + 127])
        return b"\xfe" + struct.pack("<h", d) if abs(d) < 2**15 else b"\xff" + struct.pack("<i", d)
    out, k = bytearray(one(steps[0])), 1
    while blocks and k + 16 <= len(steps):
        heads, bodies, tail = [], [], b""
        for half in (steps[k:k + 8], steps[k + 8:k + 16]):
            low, high = min(half), max(half)
            bits = next((b for b in range(8) if (-(2**(b - 1) - 1) if b > 1 else 0) <= low
                         and high <= (2**(b - 1) if b else 0)), 8)
            zero, word = 2**(bits - 1) - 1 if bits > 1 else 0, 0
            for n, d in enumerate(half):
                if bits == 8 and not -127 <= d < 127:
                    short = abs(d) < 2**15
                    tail += struct.pack("<h" if short else "<i", d)
                    d = 127 if short else 128
                word |= (d + zero) << (bits * n)
            heads.append(bits)
            bodies.append(word.to_bytes(bits, "little"))
        out += bytes([heads[0] | heads[1] << 4]) + bodies[0] + bodies[1] + tail
        k += 16
    for d in steps[k:]:
        out += one(d)
    return bytes(out)


def crysalis(path, k, image, blocks=True):
    lines = [packed(row, blocks) for row in image]
    starts = np.cumsum([0] + [len(v) for v in lines])
    body = b"".join(lines)
    escapes = 0
    if not blocks:                                      # its size follows from the lists' lengths
        steps = np.diff(image, prepend=0, axis=1)
        escapes = int(((steps < -127) | (steps >= 127)).sum()), 0
        wide = int((abs(steps) >= 2**15).sum())
        escapes = escapes[0] - wide, wide
    oi, ol = escapes or (0, 0)
    text = (f"OD SAPPHIRE  4.0\r\nCOMPRESSION=TY{6 if blocks else 5}\0\r\nNX={WIDE:4d} NY={HIGH:4d}"
            f" OI={oi:7d} OL={ol:7d} \r\nNHEADER=   6576 NG=    512 NS=    768 NK=   1024 NS="
            "    512 NH=   2048\r\nNSUPPLEMENT=      0\r\nTIME=Thu Jan  1 00:00:00 2026")
    head = bytearray(text.encode().ljust(256, b" ").ljust(6576, b"\0"))

    def put(at, kind, *values):
        struct.pack_into("<" + kind, head, at, *values)
    special = 256 + 512
    gonio = special + 768
    put(256, "2h", 1, 1), put(278, "4h", WIDE, HIGH, WIDE, HIGH)
    put(292, "l", WIDE * HIGH), put(296, "h", 1)
    put(special + 56, "d", 1.0), put(special + 472, "l", 1000000), put(special + 480, "d", 2.0)
    put(special + 548, "l", 11), put(special + 568, "2d", .1, .1)
    # omega, theta, kappa, phi in steps of a motor
    angles = np.array([10 + .5 * k, 20.0, -60.0, 35.0, 0, 0, 0, 0, 0, 0])
    scale = np.radians(1 / 1280)
    put(gonio + 284, "10l", *np.rint(angles * 1280).astype(int))
    angles[0] += .5
    put(gonio + 324, "10l", *np.rint(angles * 1280).astype(int))
    put(gonio + 368, "10d", *[scale] * 10)
    put(gonio + 568, "3d", .70930, .71359, WAVE)
    put(gonio + 640, "3d", .5, -.3, 0), put(gonio + 664, "2d", 50.5, 30.25)
    put(gonio + 680, "d", 50.0), put(gonio + 712, "d", 60.0)
    size = struct.pack("<l", len(body)) if blocks else b""
    path.write_bytes(bytes(head) + size + body + starts[:-1].astype("<u4").tobytes())


def nexus(path, images):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as fh:
        def group(at, name, kind):
            g = at.create_group(name)
            g.attrs["NX_class"] = kind
            return g

        def axis(at, name, value, kind, vector, on, unit, offset=(0, 0, 0)):
            d = at.create_dataset(name, data=value)
            d.attrs.update(transformation_type=kind, vector=vector, depends_on=on, units=unit,
                           offset=offset, offset_units="mm")
        entry = group(fh, "entry", "NXentry")
        entry["definition"] = "NXmx"
        data = group(entry, "data", "NXdata")
        data.attrs["signal"] = "data"
        data["data"] = np.array(images).astype("<u4")
        sample = group(entry, "sample", "NXsample")
        sample["depends_on"] = "/entry/sample/transformations/phi"
        turns = group(sample, "transformations", "NXtransformations")
        axis(turns, "omega", 10 + .5 * np.arange(len(images)), "rotation", (-1, 0, 0), ".", "deg")
        axis(turns, "chi", [45.0], "rotation", (0, 0, 1), "/entry/sample/transformations/omega",
             "deg")
        axis(turns, "phi", [30.0], "rotation", (-1, 0, 0), "/entry/sample/transformations/chi",
             "deg")
        beam = group(sample, "beam", "NXbeam")
        beam["incident_wavelength"] = WAVE
        beam["incident_wavelength"].attrs["units"] = "angstrom"
        group(entry, "source", "NXsource")["type"] = "Synchrotron X-ray Source"
        instrument = group(entry, "instrument", "NXinstrument")
        instrument["beam"] = beam
        det = group(instrument, "detector", "NXdetector")
        for k, v in dict(saturation_value=1000000, count_time=.2, sensor_material="Si",
                         description="drawn", type="Pixel").items():
            det[k] = v
        det["sensor_thickness"] = .45
        det["sensor_thickness"].attrs["units"] = "mm"
        mask = np.zeros((HIGH, WIDE), "<u4")
        mask[40:43] = 1
        det["pixel_mask"] = mask
        det["depends_on"] = "/entry/instrument/detector/transformations/far"
        moves = group(det, "transformations", "NXtransformations")
        axis(moves, "two_theta", [12.0], "rotation", (-1, 0, 0), ".", "deg")
        axis(moves, "far", [60.0], "translation", (0, 0, 1),
             "/entry/instrument/detector/transformations/two_theta", "mm")
        module = group(det, "module", "NXdetector_module")
        module["data_origin"], module["data_size"] = np.array([0, 0]), np.array([HIGH, WIDE])
        far = "/entry/instrument/detector/transformations/far"
        axis(module, "module_offset", [0.0], "translation", (1, 0, 0), far, "mm", (4.0, 3.0, 0))
        axis(module, "fast_pixel_direction", [.075], "translation", (-1, 0, 0),
             "/entry/instrument/detector/module/module_offset", "mm")
        axis(module, "slow_pixel_direction", [.075], "translation", (0, -1, 0),
             "/entry/instrument/detector/module/module_offset", "mm")


KINDS = {
    "short.cbf": (cbf, 1000000, {}), "full.cbf": (cbf, 1000000, {}),
    "adsc.img": (adsc, 60000, {}), "dtrek.img": (dtrek, 900000, {}),
    "omega.sfrm": (bruker, 100000, {}), "phi.sfrm": (bruker, 100000, {"turning": "phi"}),
    "old.sfrm": (bruker, 60000, {"form": 86}),
    "od.rodhypix": (crysalis, 900000, {}), "od5.img": (crysalis, 900000, {"blocks": False}),
    "nx.nxs": (nexus, 900000, {})}


def written(folder, kind, count=3):
    """The images of a scan in this format, written into `folder`."""
    write, top, more = KINDS[kind]
    stem, end = kind.split(".")
    images = [picture(top, k, -2 if end == "cbf" else 0) for k in range(count)]
    if write is nexus:
        nexus(folder / kind, images)
        return images
    for k, image in enumerate(images):
        extra = {"more": axes(k)} if stem == "full" else more
        write(folder / f"{stem}_{k + 1:04d}.{end}", k, image, **extra)
    return images


def gram(scan):
    """Products of the vectors seen at POINTS on the first images, by their middles."""
    r = []
    for n, (i, j) in enumerate(POINTS):
        at = scan.place(i, j)
        s = at / np.linalg.norm(at) - scan.beam
        G = scan.goniometer(scan.start + scan.step * (n % 3 + .5))
        r.append(G.T @ s / scan.wavelength)
    r = np.array(r)
    return np.append((r @ r.T)[np.triu_indices(4)], np.linalg.det(r[:3]))


GRAM = {
    "short.cbf": [0.0451192, -0.0220131, 0.0107774, -0.0191117, 0.0319834, -0.0286538,
                  0.00965, 0.0292019, -0.0046442, 0.0081911, -0.0009088],
    "full.cbf": [0.2503697, 0.1755749, 0.1361273, 0.1358052, 0.2233533, 0.0902118,
                 0.1576167, 0.0749102, 0.0709924, 0.1127743, 0.0039512],
    "adsc.img": [0.0152971, -0.0079878, 0.0030969, -0.0070854, 0.012211, -0.0101766,
                 0.0040294, 0.0098586, -0.0017479, 0.0033071, -0.000121],
    "dtrek.img": [0.0638146, 0.0470739, 0.0898916, 0.0679305, 0.0718238, 0.08276,
                  0.084022, 0.1342169, 0.1107712, 0.1033172, 0.0008403],
    "omega.sfrm": [2.6461183, 1.5854928, 1.3766614, 0.978601, 3.5755696, -0.3514239,
                   3.0330431, 1.4911378, -0.6388307, 2.6527245, -1.3124489],
    "phi.sfrm": [2.6461183, 1.5669967, 1.3937466, 0.978601, 3.5755696, -0.3253172,
                 3.0385878, 1.4911378, -0.5952606, 2.6527245, -1.341674],
    "od.rodhypix": [0.1473348, 0.2224822, 0.1551428, 0.2013771, 0.3388539, 0.2395689,
                    0.3092416, 0.1810121, 0.2257195, 0.2866764, -0.0018429],
    "nx.nxs": [0.1329866, 0.1166007, 0.0963059, 0.1011393, 0.1236171, 0.0853581,
               0.103269, 0.0699764, 0.0739359, 0.0868984, 0.0007434],
}
GRAM["old.sfrm"], GRAM["od5.img"] = GRAM["omega.sfrm"], GRAM["od.rodhypix"]


@pytest.mark.parametrize("kind", KINDS)
def test_what_was_written_is_read(tmp_path, kind):
    images = written(tmp_path, kind)
    scan, = open_scans(tmp_path)
    assert len(scan) == 3 and scan.step == pytest.approx(.5) and scan.start == pytest.approx(10)
    assert scan.wavelength == pytest.approx(WAVE)
    for frame, image in zip(scan.frames, images):
        got = scan.read(frame)[:HIGH, :WIDE]
        if kind == "dtrek.img":                         # large counts are stored in steps of 32
            image = np.where(image < 2**15, image, image // 32 * 32)
        assert (got == image).all()
    assert gram(scan) == pytest.approx(GRAM[kind], abs=2e-7)


def test_useless_pixels(tmp_path):
    """What the detector marks: a mask in the file, and the largest number of a pixel's type."""
    h5py = pytest.importorskip("h5py")
    nexus(tmp_path / "a.nxs", [picture(900000)] * 2)
    with h5py.File(tmp_path / "a.nxs", "r+") as fh:
        fh["entry/data/data"][0, 5, 7] = 2**32 - 1
    scan, = open_scans(tmp_path / "a.nxs")
    assert scan.read(scan.frames[0])[5, 7] == -1
    assert scan.bad[40:43].all() and scan.bad[:40].sum() <= 1
    assert without(scan, [(2, 6, 0, 5)]).bad[:5, 2:6].all()


def test_eiger_master_file(tmp_path):
    """The images lie in data files of their own, each packed in another way."""
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("h5py")
    path = Path(__file__).parents[1] / "tools" / "installer" / "check.py"
    spec = importlib.util.spec_from_file_location("installer_check", path)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    images = np.random.default_rng(1).integers(0, 9000, (8, check.N, check.N))
    images[5, 7, 9] = 2**32 - 1
    scan, = open_scans(check.write_eiger(tmp_path, images))
    assert len(scan) == 8 and scan.step == pytest.approx(1) and scan.wavelength == check.WAVE
    for k, frame in enumerate(scan.frames):
        assert (scan.read(frame) == np.where(images[k] < 2**32 - 1, images[k], -1)).all()
    middle = scan.place(check.N / 2, check.N / 2)
    assert middle == pytest.approx(scan.beam * check.FAR, abs=1e-9)


def test_scans_are_told_apart(tmp_path):
    """By their names, and by an angle that starts again; packed images open as well."""
    for k in range(4):
        cbf(tmp_path / f"a_{k + 1:04d}.cbf", k, picture(1000, k))
        cbf(tmp_path / f"b_{k + 1:04d}.cbf", k, picture(1000, k))
        adsc(tmp_path / f"c_{k + 1:03d}.img", k, picture(1000, k))
        name = tmp_path / f"c_{k + 1:03d}.img"
        with gzip.open(str(name) + ".gz", "wb") as fh:
            fh.write(name.read_bytes())
        name.unlink()
    scans = open_scans(tmp_path)
    assert [len(s) for s in scans] == [4, 4, 4]
    assert (scans[2].read(scans[2].frames[1]) == picture(1000, 1)).all()
    assert [len(s) for s in open_scans([tmp_path / "b_0002.cbf", tmp_path / "b_0003.cbf"])] == [2]


def test_what_is_no_image_is_named(tmp_path):
    (tmp_path / "notes_1.img").write_bytes(b"nothing of the kind" * 100)
    with pytest.raises(ValueError, match="notes_1.img"):
        open_scans(tmp_path / "notes_1.img")
