"""aperiodic combine | image-combine | image-response: new data from several measurements."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import area, cake
from .area_commands import _masks
from .combine import combine, on_points, response, stem, usable, write_tiff
from .plots import plot_response
from .readers import READERS, read


def _said(args, names):
    """How the new data were made, in words."""
    if args.times:
        return " + ".join(f"{t:g} x {n}" for t, n in zip(args.times, names))
    return f"{'average' if args.average else 'sum'} of {', '.join(names)}" + (
        f"; monitors {' '.join(f'{m:g}' for m in args.monitors)}" if args.monitors else "")


def _agreement(found, names):
    if np.isnan(found.ratio).all():
        return
    width = max(len(n) for n in names)
    print(f"{'':<{width}s}  to all of them     S")
    for name, ratio, goof in zip(names, found.ratio, found.goof):
        print(f"{name:<{width}s}  {ratio:14.4f} {goof:5.2f}")
    if np.nanmax(found.goof) > 1.5:
        print("NOTE: S well above 1: they are not the same but for chance (another sample, beam or "
              "position), and\nthe esds of what follows know nothing of that")


def combine_patterns(args):
    """Sum, average or difference of powder patterns."""
    sets = [read(f, args.format, args.bank) for f in args.files]
    if args.join and args.times:
        raise ValueError("--join goes with sums and averages, not with --times")
    x, y, v, there = on_points(sets, args.limits, args.join)
    if args.join and not args.average:
        raise ValueError("--join goes with --average: a sum would have steps")
    found = combine(y, v, there, args.times, args.monitors, args.average, args.outliers)
    names = [Path(f).name for f in args.files]
    _agreement(found, names)
    if left := int((there & ~found.used).sum()):
        print(f"{left} points were left out, each more than {args.outliers:g} esds from the median")
    ok = np.isfinite(found.y)
    if not ok.all():
        print(f"{(~ok).sum()} points that none of the patterns has were left out")
    out = stem(args.output)
    np.savetxt(f"{out}.xye", np.c_[x, found.y, np.sqrt(found.variance)][ok],
               fmt="%.8g %.8g %.5g", header=_said(args, names) + "\nposition intensity esd")
    print(f"wrote {out}.xye: {ok.sum()} points from {x[ok][0]:g} to {x[ok][-1]:g}")
    if (found.y[ok] < 0).any():
        print(f"{(found.y[ok] < 0).sum()} of them are negative")
    return 0


def image_combine(args):
    """Sum, average or difference of images."""
    images = [area.read(f, args.pixel, args.turned) for f in args.images]
    for image in images[1:]:
        if image.counts.shape != images[0].counts.shape:
            raise ValueError(f"{image.name} is not as large as {images[0].name}")
    names = [i.name for i in images]
    counts = np.array([i.counts for i in images])
    use = np.array([usable(i) for i in images])
    rows, parts = counts.shape[1], []
    for low in range(0, rows, 512):                          # large images do not fit many times
        k = slice(low, low + 512)
        parts.append(combine(counts[:, k], np.maximum(counts[:, k], 0) / args.gain, use[:, k],
                             args.times, args.monitors, args.average, args.outliers))
    y, variance = (np.concatenate([getattr(p, a) for p in parts]) for a in ("y", "variance"))
    used = np.concatenate([p.used for p in parts], axis=1)
    if left := int((use & ~used).sum()):
        print(f"{left} pixels were left out, each more than {args.outliers:g} esds from the median "
              f"({', '.join(str(int(n)) for n in (use & ~used).sum(axis=(1, 2)))})")
    if not args.times:
        beam = args.monitors or [1] * len(images)
        there = used.all(axis=0)
        total = [float(c[there].sum(dtype=float)) for c in counts]
        rate = sum(total) / sum(beam)
        for name, one, m in zip(names, total, beam):
            print(f"{name}: {one / m / rate:.4f} of the mean" if rate else name)
    out = stem(args.output)
    write_tiff(f"{out}.tif", y, images[0].pixel, _said(args, names))
    write_tiff(f"{out}_noise.tif", variance, images[0].pixel, f"variances of {out.name}.tif")
    print(f"wrote {out}.tif and, for image-integrate --noise, {out}_noise.tif")
    if bad := int((~np.isfinite(y)).sum()):
        print(f"{bad} pixels have no value and are not used")
    return 0


def image_response(args):
    """How evenly the pixels of a detector answer."""
    if len(args.detector) not in (1, len(args.images)):
        raise ValueError("--detector needs one file, or one for each image")
    corrections = cake.Corrections(args.polarization, args.plane, not args.no_solid_angle,
                                   args.sensor)
    sets, centres = [], []
    for k, path in enumerate(args.images):
        image = area.read(path, args.pixel, args.turned)
        file = args.detector[k if len(args.detector) > 1 else 0]
        detector, given = cake.read_detector(file, image)
        use = cake.pixels_in_use(image, detector, _masks(args, given, Path(file).parent))
        counts = image.counts.astype(float)
        if args.dark:
            dark = area.read(args.dark, args.pixel, args.turned)
            if dark.counts.shape != counts.shape:
                raise ValueError(f"{args.dark} is not as large as {image.name}")
            counts, use = counts - args.dark_scale * dark.counts, use & usable(dark)
        sets.append((counts, detector, use))
        centres.append([detector.x, detector.y, detector.distance])
    found = response(sets, corrections, args.gain, args.cycles)
    ok = np.isfinite(found.value)
    esd, spread = float(np.median(found.esd[ok])), found.value[ok]
    low, high = np.percentile(spread, (15.87, 84.13))
    real = np.sqrt(max(((high - low) / 2)**2 - esd**2, 0))
    print(f"{found.cycles} cycles, last change {found.change:.2g}")
    if found.goof > 1.2:
        print(f"the images differ {found.goof:.1f} times more than the counts allow: perhaps a unit "
              "of the image is not one\nphoton (--gain), or the rings are not even all round")
    print(f"{ok.mean():.1%} of the pixels have a response; its spread is {(high - low) / 2:.2%}, of "
          f"which chance {esd:.2%}: the pixels differ by {real:.2%}")
    if real < esd:
        print("NOTE: chance is the larger part, so correcting by this adds noise: more counts or "
              "more images are needed")
    if np.ptp(centres, axis=0).max() < 5 * max(sets[0][1].pixel):
        print("NOTE: the detector did not move between the images: only how the pixels differ "
              "around each ring\nis known, not from one ring to the next")
    odd = abs(found.value - 1) > 0.5
    if odd[ok].any():
        print(f"{int(odd[ok].sum())} pixels answer by more than half too much or too little")
    out = stem(args.output)
    write_tiff(f"{out}.tif", found.value, sets[0][1].pixel, "response of each pixel, 1 on average")
    plot_response(f"{out}.png", found.value, found.esd)
    print(f"wrote {out}.tif, for image-integrate --response, and {out}.png")
    return 0


def add(sub):
    def common(c, what):
        c.add_argument("--times", type=float, nargs="+", metavar="T", help="add up so many times "
                       f"each {what}: 1 -1 is their difference")
        c.add_argument("--average", action="store_true", help="the average in place of the sum")
        c.add_argument("--monitors", type=float, nargs="+", metavar="M", help="how much beam each "
                       "one had; the average is then for that of the first")
        c.add_argument("--outliers", type=float, metavar="N", help="leave out what lies more than "
                       "N esds from the median of three or more, and make up for it")

    def pixels(c):
        c.add_argument("--pixel", type=float, nargs="+", metavar="MM", help="size of the pixels, "
                       "along the rows and the columns if they differ, where the file has none")
        c.add_argument("--turned", metavar="HOW", choices=("x", "y", "xy", "t", "tx", "ty", "txy"),
                       help="mirror the images first, as in image-calibrate")
        c.add_argument("--gain", type=float, default=1, help="photons to a count, for the esds (1)")

    c = sub.add_parser("combine", help="the sum, average or difference of powder patterns, with "
                       "its esds, and whether they agree")
    c.add_argument("files", nargs="+", help="patterns of any format that is read")
    common(c, "pattern")
    c.add_argument("--join", action="store_true", help="with --average: over all that any of them "
                   "covers, as for a pattern measured in parts")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"), help="only between "
                   "these positions")
    c.add_argument("--format", default="auto", choices=sorted(READERS), help="of the files (auto)")
    c.add_argument("--bank", type=int, help="which bank or scan of each file")
    c.add_argument("-o", "--output", default="combined", help="name of the new file, a .xye "
                   "(combined)")
    c.set_defaults(run=combine_patterns)

    c = sub.add_parser("image-combine", help="the sum, average or difference of the images of an "
                       "area detector, as a TIFF")
    c.add_argument("images", nargs="+", help="images of one detector")
    common(c, "image")
    pixels(c)
    c.add_argument("-o", "--output", default="combined", help="name of the new files (combined)")
    c.set_defaults(run=image_combine)

    c = sub.add_parser("image-response", help="how evenly the pixels of an area detector answer, "
                       "from several images: a gain map for image-integrate")
    c.add_argument("images", nargs="+", help="of samples with even rings, best of a glass, with "
                   "the detector moved between them")
    c.add_argument("--detector", nargs="+", required=True, metavar="FILE", help="from "
                   "image-calibrate, or a .poni or .imctrl: one, or one for each image")
    c.add_argument("--dark", help="an image without beam, to subtract")
    c.add_argument("--dark-scale", type=float, default=1, help="so many times (1)")
    c.add_argument("--polarization", type=float, help="of the beam, as in image-integrate; needed "
                   "unless the rings are close to the beam")
    c.add_argument("--plane", type=float, default=0, help="azimuth of the horizontal, degrees (0)")
    c.add_argument("--no-solid-angle", action="store_true", help="the images were corrected for it")
    c.add_argument("--sensor", type=float, default=0, metavar="MUT", help="thickness of the "
                   "detector's sensitive layer times its absorption")
    c.add_argument("--mask", nargs="+", action="append", metavar="MASK", help="leave out pixels, "
                   "as in image-integrate; once for each")
    c.add_argument("--cycles", type=int, default=50, help="at most so many (50)")
    pixels(c)
    c.add_argument("-o", "--output", default="response", help="name of the new files (response)")
    c.set_defaults(run=image_response)
