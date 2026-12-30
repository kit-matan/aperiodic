"""Writes aperiodic/attenuation.npz: the mass attenuation coefficients of the elements in cm2/g
against the photon energy in keV, from the tables of NIST (J. H. Hubbell & S. M. Seltzer, NISTIR
5632), which cctbx carries. An absorption edge is a pair of points at one energy."""
from pathlib import Path

from cctbx.eltbx import attenuation_coefficient
import gemmi
import numpy as np

energy, mu, end = [], [], [0]
for z in range(1, 93):
    table = attenuation_coefficient.get_table(gemmi.Element(z).name)
    energy += [v * 1000 for v in table.energy()]
    mu += list(table.mu_rho())
    end.append(len(energy))
np.savez_compressed(Path(__file__).parents[1] / "aperiodic/attenuation.npz", end=np.array(end, np.int16),
                    energy=np.array(energy, np.float32), mu=np.array(mu, np.float32))
