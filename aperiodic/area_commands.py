"""aperiodic image-calibrate | image-integrate | image-strain: powders on area detectors."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import re
import struct
import time

import numpy as np

from . import area, cake, combine, strain
from .area import STANDARDS
from .plots import plot_calibrated_image, plot_line, plot_slices, plot_strain
from .project import dump, number

FREE = {"centre": ("x", "y"), "tilt": ("tilt_x", "tilt_y"), "distance": ("distance",),
        "wavelength": ("wavelength",), "depth": ("depth",), "curve": ("curve",)}


# What the commands share -----------------------------------------------------------------------
def mask_of(words):
    """--mask spot 100 90 5, as in a file: {spot: [100, 90, 5]}."""
    if len(words) == 1:                         # in quotes
        words = words[0].split()
    kind, values = words[0], words[1:]
    if kind == "image":
        return {kind: " ".join(values)}
    try:
        values = [float(v) for v in values]
    except ValueError:
        raise ValueError(f"--mask {' '.join(words)}: numbers are needed after {kind}") from None
    need = {"above": 1, "below": 1, "outliers": 1, "frame": 4, "box": 4, "spot": 3, "ring": 2,
            "arc": 4, "sector": 2}
    if kind in need and len(values) != need[kind]:
        raise ValueError(f"--mask {kind} needs {need[kind]} number{'s' * (need[kind] > 1)}")
    if kind == "polygon":
        if len(values) < 6 or len(values) % 2:
            raise ValueError("--mask polygon needs x and y of three corners at least")
        return {kind: [values[k:k + 2] for k in range(0, len(values), 2)]}
    return {kind: values[0] if need.get(kind) == 1 else values}


def _masks(args, given=(), folder=".", out="."):
    """The masks of the detector's file and of the command line; images among them by the names
    that they have from the folder of the new file."""
    masks = []
    for mask, base in [(m, folder) for m in given] + [(mask_of(w), ".") for w in args.mask or ()]:
        if "image" in mask:
            mask = {"image": str((Path(base) / mask["image"]).resolve())}
        masks.append(mask)
    return masks


def _name(args, ending):
    """The new files: -o, or the first image (or its folder) without its ending."""
    first = Path(args.images[0]).resolve()
    if args.output:
        out = Path(args.output)
    elif first.is_dir():
        out = first.with_name(first.name + ending)
    elif any(c in first.name for c in "*?["):
        out = first.parent.with_name(first.parent.name + ending)
    else:
        out = Path(args.images[0]).with_name(first.stem + ending)
    return out.with_suffix("") if out.suffix == ".yaml" else out


def _cell(values):
    if len(values) in (1, 2, 3):
        a, b, c = {1: values * 3, 2: [values[0], *values], 3: values}[len(values)]
        return [a, b, c, 90, 90, 90]
    if len(values) != 6:
        raise ValueError("--cell needs one, two, three or six numbers")
    return values


def describe(d):
    straight = d.distance * math.cos(math.radians(d.tilt))
    return [f"  wavelength {d.wavelength:.6f} A",
            f"  distance {d.distance:.3f} mm along the beam, {straight:.3f} mm at right angles "
            "to the detector",
            f"  the beam meets it at {d.x:.3f} {d.y:.3f} mm, pixel {d.x / d.pixel[0]:.2f} "
            f"{d.y / d.pixel[1]:.2f}",
            f"  tilt {d.tilt:.4f} deg about an axis {d.rotation:.3f} deg from the rows"]


# Calibration -----------------------------------------------------------------------------------
def _full(picks):
    """The points of the rings that go all the way round."""
    n = np.bincount(picks.line)
    whole = n[picks.line] >= 0.94 * n.max()
    return area.Picks(**{k: getattr(picks, k)[whole] for k in picks.__dataclass_fields__})


def image_calibrate(args):
    """Where the detector is, from the rings of a known sample."""
    if args.cell:
        sample = _cell(args.cell), args.group or "P 1"
    elif args.sample in STANDARDS:
        sample = args.sample
    else:
        raise ValueError(f"--sample is one of {', '.join(STANDARDS)}; or give --cell and --group")
    lines = area.lines_of(sample, args.shortest)
    out = _name(args, "_detector")
    given, masks = None, []
    if args.start:
        first = area.read(args.images[0], args.pixel, args.turned)
        given, masks = cake.read_detector(args.start, first)
        masks = _masks(args, masks, Path(args.start).parent)
    else:
        masks = _masks(args)
    several = len(args.images) > 1
    distances = args.distance or []
    if len(distances) not in (0, 1, len(args.images)):
        raise ValueError("--distance needs one number, or one for each image")
    if len(distances) == 1:
        distances = distances * len(args.images)
    detectors, picks, names, settings = [], [], [], []
    for k, path in enumerate(args.images):
        image = area.read(path, args.pixel, args.turned)
        distance = distances[k] if distances else None
        if given is None:
            start, unknown = area.start_of(image, args.wavelength, distance)
        else:
            known = {a: v for a, v in (("wavelength", args.wavelength), ("distance", distance))
                     if v}
            start, unknown = replace(given, **known), []
        if len(unknown) == 2:
            raise ValueError(f"{image.name} says neither the wavelength nor the distance: give "
                             "--wavelength or --distance")
        words = args.free or ["centre", "tilt", unknown[0] if unknown else "distance"]
        free = [t for w in words for t in FREE[w]]
        if missing := [w for w in unknown if w not in words]:
            raise ValueError(f"the {missing[0]} is not known: give it, or let it be free")
        if args.centre:
            start = replace(start, x=args.centre[0], y=args.centre[1])
        use = cake.pixels_in_use(image, start, [m for m in masks
                                                if not {"ring", "arc", "sector"} & set(m)])
        ring = None
        if args.ring:
            if len(args.ring) < 10 or len(args.ring) % 2:
                raise ValueError("--ring needs x and y of five points at least")
            ring = np.reshape(args.ring, (-1, 2))
        about = distance if "distance" in free and distance else None
        try:
            fit = area.calibrate(image.counts, start, lines, free, args.centre, use, ring,
                                 args.step, args.reach, given is not None and not args.search,
                                 about)
        except ValueError as e:
            raise ValueError(f"{image.name}: {e}") from None
        if args.full:
            fit = area.adjust(fit.detectors, [_full(fit.picks[0])], lines, free)
        d = fit.detectors[0]
        detectors.append(d)
        picks.append(fit.picks[0])
        names.append(image.name)
        settings.append(start.distance)
        used = fit.weights[0] > 0
        print(f"{image.name}: {used.sum()} points on {len(set(fit.picks[0].line[used]))} rings, "
              f"usual miss {fit.rms(0):.3f} pixels")
        print("\n".join(describe(d)))
        print("  esds: " + ", ".join(f"{a} {v:.2g}" for a, v in fit.esds[0].items()))
        if fit.rms(0) > 1:
            print("  THE RINGS DO NOT FIT: some may belong to something else in the beam. Look at "
                  "the picture, and give points on one ring with --ring, or fewer lines with "
                  "--shortest")
        for a in ("depth", "curve"):
            if a in free:
                print(f"  {a} {number(getattr(d, a), fit.esds[0][a])} mm")
        if several:
            name = out.with_name(f"{out.name}_{Path(path).stem}")
            _write(name, d, masks, image, fit, lines)
    if several:
        _together(args, out, detectors, picks, names, np.array(settings), lines, free)
    else:
        _write(out, d, masks, image, fit, lines)
    return 0


def _write(out, d, masks, image, fit, lines):
    cake.write_detector(f"{out}.yaml", d, masks, f"from {image.name} by aperiodic image-calibrate")
    cake.write_poni(f"{out}.poni", d)
    plot_calibrated_image(f"{out}.png", image.counts, d, fit, lines)
    print(f"wrote {out}.yaml, {out}.poni, {out}.png")


def _together(args, out, detectors, picks, names, settings, lines, free):
    """What a series of distances has in common."""
    distance = np.array([d.distance for d in detectors])
    if "distance" in free:
        off = distance - settings
        if settings.all():
            scatter = off.std(ddof=1)
            print(f"distances found less those given: {off.mean():.3f} mm on average, "
                  f"scatter {scatter:.3f}")
        return
    if "wavelength" not in free or len(set(np.round(settings, 3))) < 3:
        return
    waves = np.array([d.wavelength for d in detectors])
    line = np.polyfit(1 / settings, waves, 1)
    print("the wavelength of each image, over 1 / distance, is a straight line if all of the "
          "distances are wrong by the same amount:")
    print(f"  wavelength {line[1]:.6f} A, the distances {line[0] / line[1]:+.3f} mm longer than "
          "given")
    own = [t for t in free if t not in ("wavelength", "depth", "curve")]
    shared = ["wavelength", "shift", *(t for t in ("depth", "curve") if t in free)]
    start = [replace(d, wavelength=float(line[1])) for d in detectors]
    fit = area.adjust(start, picks, lines, own, shared)
    print("all images refined together:")
    for name, unit in (("wavelength", "A"), ("shift", "mm"), ("depth", "mm"), ("curve", "mm")):
        if name in fit.shared:
            print(f"  {name:10s} {number(*fit.shared[name])} {unit}")
    print("  usual miss of each, pixels: " + " ".join(f"{fit.rms(k):.2f}"
                                                     for k in range(len(start))))
    np.savetxt(f"{out}.txt", np.c_[settings, waves, np.polyval(line, 1 / settings)],
               fmt="%.4f %.7f %.7f", header="distance wavelength line\n" + " ".join(names))
    plot_line(f"{out}.png", 1000 / settings, waves, None, (line[0] / 1000, line[1]),
              "1 / distance (1/m)", "wavelength (Å)")
    print(f"wrote {out}.txt, {out}.png")


# Integration -----------------------------------------------------------------------------------
def _less(image, args):
    """The image without what is not the sample's, and the counts that make its noise."""
    noise = None
    if args.noise:
        noise = _alike(args.noise, args, image).counts * args.gain
    for name, times in ((args.dark, args.dark_scale), (args.background, args.background_scale)):
        if name:
            other = _alike(name, args, image).counts
            noise = (image.counts if noise is None else noise) + times**2 * other
            image.counts = image.counts - times * other
    if args.flat:
        noise = image.counts if noise is None else noise
        image.counts = image.counts - args.flat
    if args.response:
        value = _alike(args.response, args, image)
        value = np.where(combine.usable(value), value.counts, 0)
        value = value / np.median(value[value > 0])         # some are kept as 1000 times it
        divided = np.where(value > 0, value, np.inf)
        noise = (image.counts if noise is None else noise) / divided**2
        image.counts = image.counts / divided
        image.use = (value > 0) & combine.usable(image)
    return noise


def _alike(name, args, image):
    """Another image of the same detector."""
    other = area.read(name, args.pixel, args.turned)
    if other.counts.shape != image.counts.shape:
        raise ValueError(f"{name} is not as large as {image.name}")
    return other


def _edges(args, detector):
    """Edges of the bins in 2theta, for bins that are even in Q or in its logarithm."""
    widest = 4 * np.pi * math.sin(math.radians(detector.widest() / 2)) / detector.wavelength
    first, last = args.q[0], min(args.q[1], widest)
    if first >= last:
        raise ValueError(f"the detector ends at Q = {widest:.4f} 1/A")
    n = args.bins or max(int((last - first) / widest * detector.widest()
                             / math.degrees(min(detector.pixel) / detector.distance)), 1)
    q = np.geomspace(first, last, n + 1) if args.log else np.linspace(first, last, n + 1)
    return np.degrees(2 * np.arcsin(q * detector.wavelength / (4 * np.pi)))


def image_integrate(args):
    """Powder patterns from images."""
    doc = {"patterns": []}
    base = _name(args, "_integrated")
    corrections = cake.Corrections(args.polarization, args.plane, not args.no_solid_angle,
                                   args.sensor, args.cylinder, args.axis, args.plate)
    if args.q and args.limits:
        raise ValueError("--limits or --q, not both")
    if args.q and not 0 < args.q[0] < args.q[1]:
        raise ValueError("--q needs two rising numbers above zero")
    if args.log and not (args.q and args.bins):
        raise ValueError("--log goes with --q and --bins")
    if args.transmission and not all(0 < t <= 1 for t in args.transmission):
        raise ValueError("--transmission is between 0 and 1")
    places = args.images
    if args.watch is None:
        args.images = [str(f) for place in places for f in images_at(place, base)]
        if len(args.transmission or [0]) not in (1, len(args.images)):
            raise ValueError("--transmission needs one number, or one for each image")
        for k, path in enumerate(args.images):
            if args.transmission:
                t = args.transmission[k if len(args.transmission) > 1 else 0]
                corrections = replace(corrections, plate=-math.log(t))
            stem = base if len(args.images) == 1 else _stem(base, path)
            doc["patterns"] += _integrated(path, stem, args, corrections)
    else:
        if len(args.transmission or [0]) > 1:
            raise ValueError("--watch: one --transmission for all images")
        if args.watch <= 0:
            raise ValueError("--watch: how many seconds to wait between two looks")
        if args.transmission:
            corrections = replace(corrections, plate=-math.log(args.transmission[0]))
        doc["patterns"] = _watch(places, base, args, corrections)
        if not doc["patterns"] and not args.q:
            print("no images came")
            return 0
    if args.q:
        print("wrote a .png of each image")
        return 0
    if args.polarization is None:
        print("the polarization was left in the intensities: the project takes the beam for "
              "unpolarised")
    dump(doc, f"{base}.yaml")
    print(f"wrote {base}.yaml and a .png of each image")
    return 0


def _stem(base, path):
    return base.with_name(f"{base.name}_{Path(path).stem}")


def _integrated(path, stem, args, corrections):
    """Integrate one image, write its patterns and a drawing: their blocks for the project."""
    image = area.read(path, args.pixel, args.turned)
    detector, given = cake.read_detector(args.detector, image)
    edges = _edges(args, detector) if args.q else None
    masks = _masks(args, given, Path(args.detector).parent)
    use = cake.pixels_in_use(image, detector, masks)
    noise = _less(image, args)
    if args.response:
        use &= image.use
    parts = cake.integrate(image, detector, use, args.limits, args.bins,
                           args.azimuth or (0.0, 360.0), args.slices, corrections, args.gain,
                           noise, args.spread, edges=edges)
    print(f"{image.name}: {use.mean():.1%} of the pixels used", flush=True)
    blocks = []
    for part in parts:
        if len(part.tth) < 2:
            print(f"  azimuth {part.azimuth:g}: no pixels, left out")
            continue
        angle = part.azimuth % 360
        name = stem if len(parts) == 1 else stem.with_name(f"{stem.name}_{angle:g}")
        if args.q:
            q = 4 * np.pi * np.sin(np.radians(part.tth / 2)) / detector.wavelength
            np.savetxt(f"{name}.dat", np.c_[q, part.intensity, part.esd], fmt="%.6g",
                       header=f"{image.name}, azimuth {part.azimuth:g} +- {part.width / 2:g} "
                       f"deg\nWavelength = {detector.wavelength:.6f}\nQ (1/A) intensity esd")
            print(f"  azimuth {part.azimuth:g}: {len(q)} points from {q[0]:.5f} to "
                  f"{q[-1]:.5f} 1/A, {name.name}.dat")
            continue
        head = f"{image.name}, azimuth {part.azimuth:g} +- {part.width / 2:g} deg\n" \
               "2theta intensity esd"
        np.savetxt(f"{name}.xye", np.c_[part.tth, part.intensity, part.esd],
                   fmt="%.6f %.6g %.4g", header=head)
        blocks.append({"name": name.name, "file": f"{name.name}.xye", "radiation": "xray",
                       "wavelength": round(detector.wavelength, 7),
                       **({"polarization": 0} if args.polarization is not None else {}),
                       **({"orientation": {"azimuth": round(angle, 6)}} if len(parts) > 1 else {}),
                       "background": 8})
        print(f"  azimuth {part.azimuth:g}: {len(part.tth)} points from {part.tth[0]:.3f} to "
              f"{part.tth[-1]:.3f} deg, {name.name}.xye")
    plot_slices(f"{stem}.png", image.counts, detector, use, parts)
    return blocks


# Images as they arrive -------------------------------------------------------------------------
IMAGE = re.compile(r"\.(tiff?|edf|ge\d*|mar\d*|mccd|img|osc|stl|cbf|sfrm|h5|hdf5|nxs|png)$", re.I)
PART = re.compile(r"_data_\d+\.h5$", re.I)            # belongs to a master file


def images_at(place, base=None):
    """The images of a folder or that fit a pattern (run_*.tif), without the drawings written by
    `base`; or the one file that it names."""
    place = Path(place)
    if place.is_dir():
        found = [f for f in place.iterdir() if IMAGE.search(f.name) and not PART.search(f.name)]
    elif any(c in place.name for c in "*?[") and not place.exists():
        found = list(place.parent.glob(place.name))
    else:
        return [place]
    drawn = f"{base.name}_" if base is not None else None
    return sorted(f for f in found if f.is_file() and not (
        drawn and f.suffix == ".png" and f.name.startswith(drawn)
        and f.resolve().parent == base.resolve().parent))


def arriving(places, every=2.0, idle=None, only_new=False, base=None, wait=time.sleep):
    """The images of the places as they come: lists of those that are complete, which is when
    their size and time have not changed from one look to the next. One that is written anew
    comes again. An empty list says that there is none now. Whoever takes them can put one back
    by adding it to `again`, sent as the answer. Ends when none came for `idle` seconds."""
    done, before, last = {}, {}, time.monotonic()
    first = True
    while True:
        now = {}
        for place in places:
            for f in images_at(place, base):
                try:
                    state = f.stat()
                except OSError:                     # gone, or not there yet
                    continue
                now[f] = state.st_size, state.st_mtime_ns
        if first and only_new:
            done = dict(now)
        ready = [f for f, state in now.items() if state != done.get(f) and state[0] and (
            before.get(f) == state or first and time.time() - state[1] / 1e9 > 10)]
        ready.sort(key=lambda f: (now[f][1], f))
        done.update((f, now[f]) for f in ready)
        before, first = now, False
        for f in (yield ready) or ():
            done.pop(f, None)
        if ready:
            last = time.monotonic()
        elif idle is not None and time.monotonic() - last >= idle:
            return
        wait(every)


def _watch(places, base, args, corrections):
    """Integrate images as they arrive until stopped by Ctrl-C or --idle: the blocks of all."""
    _, given = cake.read_detector(args.detector)            # what is wrong with these is so for all
    _masks(args, given)
    blocks, tries = {}, {}
    comes = arriving(places, args.watch, args.idle and 60 * args.idle, args.new, base)
    print(f"watching {', '.join(map(str, places))}: Ctrl-C ends it", flush=True)

    def write():
        if not args.q:
            dump({"patterns": [b for one in blocks.values() for b in one]}, f"{base}.yaml")

    again, written = None, time.monotonic()
    try:
        while True:
            try:
                ready = comes.send(again)
            except StopIteration:
                break
            again = []
            for path in ready:
                try:
                    blocks[path] = _integrated(path, _stem(base, path), args, corrections)
                    tries.pop(path, None)
                except (OSError, ValueError, KeyError, IndexError, struct.error) as e:
                    # half written, or the files that it refers to are yet to come
                    tries[path] = tries.get(path, 0) + 1
                    if tries[path] < 10:
                        again.append(path)
                    else:
                        tries.pop(path)
                        print(f"{path}: left out, {e}", flush=True)
                if time.monotonic() - written > 20:
                    write()
                    written = time.monotonic()
            if len(again) < len(ready):
                write()
                written = time.monotonic()
    except KeyboardInterrupt:
        print("stopped")
    for path in tries:
        print(f"{path}: could not be read, left out")
    print(f"{len(blocks)} images")
    return [b for one in blocks.values() for b in one]


# Strain ----------------------------------------------------------------------------------------
def image_strain(args):
    """Strain from rings that are no longer round."""
    loads = args.loads or []
    if loads and len(loads) != len(args.images):
        raise ValueError("--loads needs one number for each image")
    if args.spacings:
        wanted = args.spacings
    elif args.cell:
        wanted = area.lines_of((_cell(args.cell), args.group or "P 1"), args.shortest)
    else:
        raise ValueError("give the rings: --spacings, or --cell and --group")
    out = _name(args, "_strain")

    def rings(path, spacings):
        image = area.read(path, args.pixel, args.turned)
        detector, given = cake.read_detector(args.detector, image)
        use = cake.pixels_in_use(image, detector, _masks(args, given, Path(args.detector).parent))
        found = strain.rings_of(image.counts, detector, spacings, args.offset, use, args.step,
                                args.reach)
        if not found:
            raise ValueError(f"{image.name}: none of these rings goes round far enough")
        if lost := [d for d in spacings if d not in {q.given for q in found}]:
            print(f"{image.name}: not seen, or too little of them: "
                  + " ".join(f"{d:.5f}" for d in lost))
        return found, detector

    if args.reference:
        found, _ = rings(args.reference, wanted)
        wanted = [q.mean for q in found]
        print(f"spacings without load, from {Path(args.reference).name}: "
              + " ".join(f"{d:.5f}" for d in wanted))
    table, seen = [], []
    for k, path in enumerate(args.images):
        found, detector = rings(path, wanted)
        seen.append(found)
        load = f", load {loads[k]:g}" if loads else ""
        print(f"{Path(path).name}{load}")
        print("       d0      seen        e11           e12           e22       x 10^6    "
              "S   texture")
        for q in found:
            print(f"  {q.given:8.5f} {q.mean:8.5f} "
                  + " ".join(f"{number(a, b):>13s}" for a, b in zip(q.strain, q.esds))
                  + f" {q.goof:14.2f} {q.spread:8.3f}")
            table.append([k + 1, loads[k] if loads else np.nan, q.given, q.mean, *q.strain,
                          *q.esds, q.goof, q.spread])
    lines = {}
    if len(set(loads)) > 2:
        print("strain over load, x 10^6: what one more unit of the load does, and what is there "
              "without load")
        for d in dict.fromkeys(q.given for found in seen for q in found):
            at = [(loads[k], q) for k, found in enumerate(seen) for q in found if q.given == d]
            if len(at) < 3:
                continue
            fits = [strain.against([a for a, _ in at], [q.strain[i] for _, q in at],
                                   [q.esds[i] for _, q in at]) for i in range(3)]
            lines[d] = fits
            print(f"  {d:8.5f}  " + "  ".join(
                f"{name} {number(*f[0])}, {number(*f[1])}" for name, f in zip(strain.NAMES, fits)))
    np.savetxt(f"{out}.txt", table, fmt="%d %.6g %.5f %.6f" + " %.2f" * 6 + " %.3f %.5f",
               header="image load d0 seen e11 e12 e22 esd11 esd12 esd22 S texture; strains x 1e6\n"
               + " ".join(Path(p).name for p in args.images))
    plot_strain(f"{out}.png", seen, [Path(p).stem for p in args.images], loads, lines,
                detector.wavelength)
    print(f"wrote {out}.txt, {out}.png")
    return 0


# The command line ------------------------------------------------------------------------------
def add(sub):
    def common(c):
        c.add_argument("--pixel", type=float, nargs="+", metavar="MM", help="size of the pixels, "
                       "along the rows and the columns if they differ, where the file has none")
        c.add_argument("--turned", metavar="HOW", choices=("x", "y", "xy", "t", "tx", "ty", "txy"),
                       help="mirror the image first: x along its rows, y along its columns; t "
                       "exchanges the two before that")
        c.add_argument("--mask", nargs="+", action="append", metavar="MASK", help="leave out "
                       "pixels, such as 'above 60000' or 'spot 210 180 6' (mm); once for each")
        c.add_argument("-o", "--output", help="name of the new files, without ending")

    c = sub.add_parser("image-calibrate", help="where an area detector is, from the rings of a "
                       "known powder; with several distances also the wavelength")
    c.add_argument("images", nargs="+", help="TIFF, EDF, GE, mar345, R-AXIS, "
                   "PNG, or what integrate reads")
    c.add_argument("--sample", default="LaB6", metavar="NAME",
                   help="the standard: " + ", ".join(STANDARDS) + " (LaB6)")
    c.add_argument("--cell", type=float, nargs="+", metavar="LENGTH", help="cell of another "
                   "sample: a, a c, a b c or all six")
    c.add_argument("--group", help="its space group")
    c.add_argument("--shortest", type=float, default=.7, help="use rings down to this d, A (0.7)")
    c.add_argument("--start", metavar="FILE", help="a detector to start from: a .yaml of this "
                   "command, .poni of pyFAI or .imctrl of GSAS-II; the rings are then looked for "
                   "where it has them")
    c.add_argument("--search", action="store_true", help="find the rings anew all the same")
    c.add_argument("--wavelength", type=float, help="in A; otherwise that of the file")
    c.add_argument("--distance", type=float, nargs="+", metavar="MM", help="along the beam, one or "
                   "one for each image; within a tenth if it is free")
    c.add_argument("--centre", type=float, nargs=2, metavar=("X", "Y"), help="about where the "
                   "beam meets the detector, mm from the corner, if it is not found")
    c.add_argument("--ring", type=float, nargs="+", metavar="X Y", help="five points or more on "
                   "any one ring, mm, if the rings are not found")
    c.add_argument("--free", nargs="+", choices=tuple(FREE), help="what to refine (centre tilt, "
                   "and the distance, or the wavelength if only the distance is known)")
    c.add_argument("--full", action="store_true", help="use only rings that go all the way round")
    c.add_argument("--step", type=float, default=2, help="degrees of azimuth to a point (2)")
    c.add_argument("--reach", type=float, default=10, help="pixels within which a ring is looked "
                   "for (10)")
    common(c)
    c.set_defaults(run=image_calibrate)

    c = sub.add_parser("image-integrate", help="powder patterns from the images of an area "
                       "detector, all round or in slices; writes .xye and a project")
    c.add_argument("detector", help="from image-calibrate, or a .poni or .imctrl")
    c.add_argument("images", nargs="+", help="the images; a folder stands for all in it")
    c.add_argument("--watch", type=float, nargs="?", const=2, metavar="SECONDS", help="go on, look "
                   "so often (2) for new images in these folders or that fit these patterns, in "
                   "quotes: 'run/*.tif', and integrate each when it is complete; Ctrl-C ends it")
    c.add_argument("--idle", type=float, metavar="MINUTES", help="--watch: end when no image came "
                   "for so long")
    c.add_argument("--new", action="store_true", help="--watch: leave out the images that are "
                   "there already")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="2theta, degrees")
    c.add_argument("--bins", type=int, help="points of the pattern (one for each pixel)")
    c.add_argument("--q", type=float, nargs=2, metavar=("FROM", "TO"), help="for small angles: "
                   "points even in Q, over these 1/A, and files of Q, intensity and esd")
    c.add_argument("--log", action="store_true", help="with --q: points even in the logarithm")
    c.add_argument("--azimuth", type=float, nargs=2, metavar=("FROM", "TO"), help="degrees, from "
                   "the rows towards the columns (0 360)")
    c.add_argument("--slices", type=int, default=1, help="divide that into so many patterns (1)")
    c.add_argument("--dark", help="an image without beam, to subtract")
    c.add_argument("--dark-scale", type=float, default=1, help="so many times (1)")
    c.add_argument("--background", help="an image without the sample, to subtract")
    c.add_argument("--background-scale", type=float, default=1, help="so many times (1)")
    c.add_argument("--flat", type=float, default=0, help="counts to subtract from each pixel")
    c.add_argument("--noise", help="an image with the variance of each pixel, from "
                   "image-combine, in place of the counts, for the esds")
    c.add_argument("--response", help="how strongly each pixel answers, from image-response, to "
                   "divide by")
    c.add_argument("--polarization", type=float, help="(horizontal - vertical) / all of the "
                   "beam, to correct for: 0.99 or so at a synchrotron, 0 for a tube; without it "
                   "nothing is corrected")
    c.add_argument("--plane", type=float, default=0, help="azimuth of the horizontal, degrees (0)")
    c.add_argument("--no-solid-angle", action="store_true", help="the image was corrected for "
                   "the smaller angle that far pixels take in")
    c.add_argument("--sensor", type=float, default=0, metavar="MUT", help="thickness of the "
                   "detector's sensitive layer times its absorption: slanting rays leave more")
    c.add_argument("--cylinder", type=float, default=0, metavar="MUR", help="mu R of a capillary "
                   "across the beam, to correct for")
    c.add_argument("--axis", type=float, default=0, help="azimuth of the capillary, degrees (0)")
    c.add_argument("--plate", type=float, default=0, metavar="MUT", help="mu t of a flat sample "
                   "at right angles to the beam, to correct for")
    c.add_argument("--transmission", type=float, nargs="+", metavar="T", help="in place of it, "
                   "how much of the beam goes through the sample, one or one for each image")
    c.add_argument("--gain", type=float, default=1, help="photons to a count, for the esds (1)")
    c.add_argument("--spread", action="store_true", help="esds from how much the pixels of a "
                   "point differ, in place of the counts")
    common(c)
    c.set_defaults(run=image_integrate)

    c = sub.add_parser("image-strain", help="strain of a loaded sample from the shape of its "
                       "rings, and its change with the load")
    c.add_argument("detector", help="from image-calibrate, or a .poni or .imctrl")
    c.add_argument("images", nargs="+", help="the images")
    c.add_argument("--spacings", type=float, nargs="+", metavar="D", help="of the rings without "
                   "load, A")
    c.add_argument("--cell", type=float, nargs="+", metavar="LENGTH", help="take all the rings of "
                   "this cell: a, a c, a b c or all six")
    c.add_argument("--group", help="its space group")
    c.add_argument("--shortest", type=float, default=.9, help="rings down to this d, A (0.9)")
    c.add_argument("--reference", metavar="IMAGE", help="an image without load: its spacings are "
                   "used in place of the ones given")
    c.add_argument("--offset", type=float, default=0, help="how much farther from the detector "
                   "than the calibrant the sample stood, mm (0)")
    c.add_argument("--loads", type=float, nargs="+", metavar="LOAD", help="of each image, in any "
                   "unit: also fits a straight line through the strains")
    c.add_argument("--step", type=float, default=5, help="degrees of azimuth to a point (5)")
    c.add_argument("--reach", type=float, default=5, help="pixels within which a ring is looked "
                   "for (5)")
    common(c)
    c.set_defaults(run=image_strain)
