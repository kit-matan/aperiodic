# The tutorials of GSAS-II

The data are those of the [tutorials of GSAS-II](https://advancedphotonsource.github.io/GSAS-II-tutorials/), copied under the licence in
[`GSAS-II_LICENSE`](GSAS-II_LICENSE); some files have shorter names here. The projects are Aperiodic's own.
This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.

Go into a folder, put `aperiodic` before the command, and add `--plot` to a refinement for its picture. A project starts near its result, so that one run is enough;
the text of the tutorial tells how to get there. R factors are in per cent, with the tutorial's own value in brackets; the comparison in full is in
[`docs/checks.md`](../../docs/checks.md).


## Powders

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`garnet`](garnet) | StartingGSASII | `refine job.yaml` | Rwp 5.1 (GSAS-II 5.18) |
| [`fluoroapatite`](fluoroapatite) | CWNeutron | `refine job.yaml` | Rwp 10.4 (10.38) |
| [`lab6-laboratory`](lab6-laboratory) | LabData | `lines lines.yaml`<br>`refine rietveld.yaml` | Rwp 4.4 single lines, 4.6 (4.9) from the structure |
| [`lab6-cell`](lab6-cell) | FPAfit, FitPeaks | `lines lines.yaml`<br>`refine lebail.yaml` | Rwp 6.2; 6.7 |
| [`powgen-lab6`](powgen-lab6) | TOF Calibration | `lines job.yaml` | Rwp 3.13 (3.24); two lines on top of each other keep it from converging |
| [`carbidopa`](carbidopa) | RigidBody | `refine job.yaml` | Rwp 2.49 (2.5); a molecule with torsions |
| [`cucr2o4-temperatures`](cucr2o4-temperatures) | SeqParametric | `refine start.yaml`<br>`series series.yaml` | Rwp 13.4; 17 temperatures in two minutes |
| [`steel-under-load`](steel-under-load) | TOF Sequential Single Peak Fit | `lines line.yaml`<br>`series series.yaml` | strain for each MPa 4.0 10^-6; 13 of the 61 loads |
| [`niti-texture`](niti-texture) | 2DTexture | `refine job.yaml` | Rwp 7.2 (7.96); ten slices of one ring image, one minute |

## Structures solved from powders

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`jadarite`](jadarite) | CFjadarite | `refine lebail.yaml`<br>`refine rietveld.yaml` | Rwp 8.6; 9.90 (10.69) |
| [`sucrose`](sucrose) | CFsucrose | `refine lebail.yaml`<br>`refine rietveld.yaml` | Rwp 7.2 (7.65) with all hydrogens |
| [`quinoline`](quinoline) | MCsimanneal | `refine lebail.yaml`<br>`refine rietveld.yaml` | Rwp 7.7 (7.9) |
| [`lactose`](lactose) | MCsimanneal | `refine lebail.yaml`<br>`refine rietveld.yaml` | Rwp 6.9; 8.8 with restraints |

## Single crystals

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`dipyridyl-disulfide`](dipyridyl-disulfide) | CFXraySingleCrystal | `solve solve.yaml --contents "C10 H8 N2 S2"`<br>`refine refine.yaml` | P 21/c; R1 2.90 (3.21) |
| [`rubrene`](rubrene) | TOF Charge Flipping, TOF Single Crystal Refinement | `solve solve.yaml --contents "C42 H28" --seed 1`<br>`refine refine.yaml` | C m c a; R1 5.58 (5.47) |
| [`twins`](twins) | MerohedralTwins | `refine 1b.yaml`<br>`refine 2b.yaml`<br>`refine 3a.yaml` | R1 2.06, 4.32, 1.90 |
| [`sapphire`](sapphire) | TOF Single Crystal Refinement | `refine job.yaml` | R1 4.10; 31 settings, extinction |

## Magnetic structures

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`propagation-vectors`](propagation-vectors) | Magnetic-I | `find-k er2ge2o7.yaml`<br>`find-k ba6co6.yaml`<br>`find-k srtio3.yaml` | k = (0 0 0), (0 0 1/2), (0 0 1/2) |
| [`lamno3-magnetic`](lamno3-magnetic) | SimpleMagnetic | `refine job.yaml` | Rwp 6.31 (6.29); 3.65 Bohr magnetons (3.657) |
| [`lacamno3-magnetic`](lacamno3-magnetic) | Magnetic-I | `refine bbb.yaml`<br>`refine rbr.yaml`<br>`refine rrb.yaml` | Rwp 11.82, 7.68, 7.54 (11.85, 7.72, 7.62): three of the magnetic groups |
| [`cr2wo6`](cr2wo6) | Magnetic-II | `refine job.yaml` | Rwp 9.6 (11) |
| [`ba6co6`](ba6co6) | Magnetic-III | `refine job.yaml` | Rwp 7.3 (7.48); the moments differ, see `docs/checks.md` |
| [`prsrmno3`](prsrmno3) | Magnetic-IV | `refine job.yaml` | Rwp 6.05 (6.15) |
| [`mn3o4`](mn3o4) | Magnetic-V | `refine nuclear.yaml`<br>`refine magnetic-1.yaml`<br>`refine magnetic-2.yaml` | Rwp 22 to 24 without moments; 15.8 and 15.7 with two of the possible groups (15.2) |

## Small angles

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`alumina-small-angle`](alumina-small-angle) | SAfit, SAsize | `small-angle levels.yaml`<br>`small-angle two-sizes.yaml`<br>`sizes alumina.dat --limits 0.00103 0.0968 --errors 5 --formula Al2O3 --density 3.99 --wavelength 1.2418 --background 0.12` | radii of gyration 718 and 101 A (718, 100); tops at 1607 and 165 A |
| [`silica-small-angle`](silica-small-angle) | SAseqref | `small-angle 40pct.yaml` | Rwp 3.53 (3.54); so for 30, 20, 10, 5 and 1 per cent: `30pct.yaml` and so on |

## Pair distributions and boxes of atoms

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`nickel-pdf`](nickel-pdf) | PDFfit-I | `refine neutron.yaml`<br>`refine both.yaml` | Rwp 6.95 (6.975); 7.10 (7.00) |
| [`lamno3-pdf`](lamno3-pdf) | PDFfit-II, PDFfit-III | `refine job.yaml` | Rwp 11.10 (11.08); seven symmetry modes |
| [`cdse-pdf`](cdse-pdf) | PDFfit-IV | `refine bulk.yaml`<br>`refine 3nm.yaml` | Rwp 16.2 (17); 28.9 (30), diameter 29.8 A |
| [`nickel-box`](nickel-box) | fullrmc-Ni | `rmc box.yaml` | Rw of G(r) near 4 |
| [`sf6`](sf6) | fullrmc-SF6, RMCProfile-I | `refine fit.yaml`<br>`refine shell.yaml`<br>`rmc box.yaml` | Rwp 0.56; 0.48; a box of molecules |
| [`srtio3-5k`](srtio3-5k) | RMCProfile-II | `refine fit.yaml`<br>`rmc box.yaml` | Rwp 7.07; the box takes three minutes |
| [`gapo4`](gapo4) | RMCProfile-III, RMCProfile-IV | `refine fit.yaml`<br>`rmc box.yaml`<br>`rmc box-potentials.yaml` | Rwp 5.21; each box takes five minutes or more |

## Stacking faults

| Folder | Tutorial | Commands | What comes out |
|---|---|---|---|
| [`diamond-faults`](diamond-faults) | StackingFaults-I | `simulate diamond.yaml`<br>`simulate clusters.yaml` | calculated patterns |
| [`kaolinite-faults`](kaolinite-faults) | StackingFaults-II, StackingFaults-III | `refine georgia.yaml`<br>`refine keokuk.yaml` | Rwp 15.7; 25.9 |

## Left out for their size

The images of area detectors (2DCalibration, 2DIntegration, 2DStrain, DeterminingWavelength, SAimages), 48 of the 61 loads of the steel, the 11-BM pattern of TOF-CW Joint Refinement
and the series of LaMnO3 with temperature. The data are at https://github.com/AdvancedPhotonSource/GSAS-II-tutorials; `aperiodic manual image-calibrate` says how to go on from an image, and
`aperiodic import-gsas` opens the `.gpx` projects of the tutorials.
