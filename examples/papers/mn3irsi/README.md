# Mn3IrSi: a magnetic structure on a chiral lattice

Mn3IrSi is cubic and has no mirror, and its manganese atoms form triangles that share corners. Below 230 K their moments order. The paper finds a structure that keeps the full
symmetry of the crystal, with moments on each triangle that do not lie in one plane.

- Paper: O. V. Hall et al., Phys. Rev. Materials 7, 114402 (2023), https://doi.org/10.1103/PhysRevMaterials.7.114402
- Data: https://doi.org/10.5281/zenodo.10026585, CC BY 4.0; runs 47732 (300 K) and 47698 (5 K) of WISH.
  `300K_153.gss` is the bank at 153 degrees with the best resolution, `300K_58.gss` and `5K_58.gss` the bank at 58 degrees, which sees the long spacings where magnetic peaks are

## 1. The crystal at 300 K

    aperiodic refine nuclear_300K.yaml --plot

Rwp 6.3 %. Two things in the project are worth a look.

- `muR` is the absorption of a cylinder. Iridium swallows neutrons, and more of the slow ones: without this line Rwp stays at 16 % and the displacement parameters go negative.
  A negative U is a sign of something missing in the model, never a value. `muR` and the U values are correlated, so their esds are large.
- `exclude` leaves out five places with peaks of an unknown impurity, which the paper mentions too. They do not belong to any cell that is refined here.

| | Paper | Aperiodic |
|---|---|---|
| a (A) | 6.50407(7) | 6.50963(11) |
| Mn x, y, z | 0.1179(13), 0.2073(8), 0.4549(7) | 0.1172(7), 0.2074(5), 0.4563(5) |
| Ir x | 0.6831(3) | 0.68314(18) |
| Si x | 0.0662(8) | 0.0683(5) |
| Rwp (%) | 7.61 | 6.32 |

## 2. What is new at 5 K

    aperiodic refine bank58_300K.yaml
    aperiodic refine nuclear_5K.yaml --plot

The first gives the shape of the peaks in the bank at 58 degrees. The second holds that shape and the atoms and refines the cell and the scale against 5 K: Rwp 20.6 %. In the picture the
measured peaks are where the crystal has them, but several are stronger than calculated. No new places, more intensity: the magnetic order has the period of the crystal, k = 0.

## 3. Which magnetic structure?

    aperiodic magnetic nuclear_5K_refined.yaml -k 0 0 0 --atoms Mn=Mn2+ --solve 8 --output models

This lists the structures that symmetry allows and tries each from eight random starts:

| Group | Parameters | Rwp (%) | Largest moment |
|---|---|---|---|
| R3 (4b) | 12 | 6.42 | 4.7 |
| **P2_13 (1)** | **3** | **6.88** | **2.92** |
| P2_12_12_1 (2+3) | 9 | 6.87 | 3.07 |
| P2_1'2_1'2_1 (4a) | 9 | 8.82 | 4.95 |

The lowest Rwp is not the answer. R3 needs four times as many parameters for half a per cent and gives equal atoms between 1.5 and 4.7 Bohr magnetons. P2_13 explains the same peaks
with three numbers, found from seven of the eight starts. The paper chose it as well.

## 4. The result

    aperiodic refine magnetic_5K.yaml --plot

![the fit at 5 K](magnetic_5K.png)

| | Paper | Aperiodic |
|---|---|---|
| Moment along a, b, c | 1.51(2), 1.8(3), -1.8(2) | 1.41(5), 1.94(17), -1.66(15) |
| Its size (Bohr magnetons) | 2.92(1) | 2.92 |
| a (A) | 6.49081(7) | 6.49747(12) |
| Rwp (%) | 7.11 | 6.85 |

## 5. From the difference alone

    aperiodic refine difference_5K.yaml --plot

`difference: {file: 300K_58.gss}` takes the pattern without order off the one with it, and only the moments are left to refine. The scale stays as the refinement above gave it. The program finds
from the nuclear lines that the spacings changed by -0.215 % (the two refined cells say -0.211 %), and moves the pattern at 300 K accordingly.

| | Difference | Full pattern | Paper |
|---|---|---|---|
| Moment along a, b, c | 1.41(2), 1.97(8), -1.70(7) | 1.41(5), 1.94(17), -1.66(15) | 1.51(2), 1.8(3), -1.8(2) |

The misfit is 12.9 esds without moments and 1.75 with them. It is not 1: the two temperatures are far apart, and atoms that vibrate less at 5 K make the nuclear lines a little stronger too. The esds
are smaller than those of the full pattern because scale, cell and atoms are held, not because the difference knows more.

Neutrons without polarization cannot tell this structure from the one with all moments turned round.
