"""Writes aperiodic/xray.dat with the numbers that xraylib gives:

    python tools/xray_table.py folder/that/holds/xraylib
"""
import sys
from pathlib import Path

import numpy as np

HEAD = """\
# Incoherent (Compton) scattering functions of free atoms for X-rays: how many of an atom's
# electrons scatter incoherently at sin(theta)/lambda (1/A), before the factors for the loss of
# energy. Below them the form factors f0 beyond 2 1/A, where the usual sums of Gaussians end.
# Calculated with xraylib 4.3.0 (BSD licence, Copyright 2009 B. Golosio, A. Brunetti,
# M. Sanchez del Rio, T. Schoonjans and A. Simionovici), whose tables are the Evaluated Photon Data
# Library of D. E. Cullen et al. (1997), Lawrence Livermore National Laboratory.
# Written by tools/xray_table.py.
"""
GRID = np.r_[0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7,
             0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]
FAR = np.r_[2.0, 2.2, 2.4, 2.7, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0]


def main(folder):
    sys.path.insert(0, folder)
    import xraylib
    from scipy.interpolate import PchipInterpolator
    lines, worst = [HEAD.rstrip(), "> compton " + " ".join(f"{s:g}" for s in GRID)], 0
    for Z in range(1, 99):
        values = [xraylib.SF_Compt(Z, float(s)) for s in GRID]
        lines.append(xraylib.AtomicNumberToSymbol(Z) + " " + " ".join(f"{v:.4g}" for v in values))
        curve = PchipInterpolator(np.r_[0, GRID], np.r_[0, values])
        fine = np.arange(0.005, 7, 0.013)
        worst = max(worst, np.abs(curve(fine) - [xraylib.SF_Compt(Z, float(s))
                                                 for s in fine]).max() / Z)
    lines.append("> far " + " ".join(f"{s:g}" for s in FAR))
    for Z in range(1, 99):
        lines.append(xraylib.AtomicNumberToSymbol(Z) + " " + " ".join(
            f"{xraylib.FF_Rayl(Z, float(s)):.4g}" for s in FAR))
    target = Path(__file__).parents[1] / "aperiodic" / "xray.dat"
    target.write_text("\n".join(lines) + "\n")
    print(target, len(lines), f"lines; between its points within {100 * worst:.2f} % of Z")


if __name__ == "__main__":
    main(*sys.argv[1:])
