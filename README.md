# Aperiodic

Aperiodic refines and solves crystal structures: ordinary, modulated, composite and magnetic ones, from single crystals, powders and electron
diffraction, with X-rays, neutrons or electrons. It is free, runs on Mac, Windows and Linux, and is used through a window in the browser, from the command
line, from Python or by an AI assistant.

![A powder fit](docs/window.png)

- **[The manual](docs/manual.md)** begins with two worked refinements and explains every setting and command.
- **[How it was checked](docs/checks.md)**: compared part by part with Jana2020, GSAS-II, FullProf, SHELXL, DIALS, cctbx and published structures.
- **[What has changed](CHANGELOG.md)**, and [how to take part](CONTRIBUTING.md).

**This is a young program.** It was written in December 2026, with an AI assistant (Claude) under the direction of its author, and has had few users so far. Its
results were compared with other programs wherever that was possible, but look at your own critically, and check what you publish with a second program.
Please [report](https://github.com/kit-matan/aperiodic/issues) what goes wrong.

## Install

**Without Python**: download the program for Mac (Apple processors), Windows or Linux from the [releases](https://github.com/kit-matan/aperiodic/releases). It is
not signed by Apple or Microsoft; the [manual](docs/manual.md#installing) says how to open it all the same.

**With Python**: you need [Python](https://www.python.org/downloads/) 3.11 or later and, to download it this way, [Git](https://git-scm.com/downloads):

```bash
pip install "aperiodic-crystals[gui] @ git+https://github.com/kit-matan/aperiodic"
aperiodic --version
```

- **Do not type `pip install aperiodic`**: that is another program, about financial markets, which has nothing to do with this one.
- With a [Rust compiler](https://rustup.rs) installed beforehand, the inner loops are compiled, and long refinements run 5 to 50 times faster. The results are the same without.
- `[gui,images,magnetic]` in place of `[gui]` adds HDF5 detector images and the names of magnetic groups; `hirshfeld` adds Hirshfeld atoms (not on Windows).
- To have the examples too, clone the repository and run `pip install -e ".[gui]"` in it.

## Try it

```bash
aperiodic init first.yaml --example powder    # a small project with simulated data of rutile; also: crystal, magnetic, modulated
aperiodic check first.yaml                    # the model as built, and every mistake there may be
aperiodic refine first.yaml --plot            # writes first_refined.yaml, a CIF, tables and a picture of the fit
aperiodic gui                                 # the same in a window, for all projects of this folder
```

With your own data, begin with a CIF and a pattern, or with the reflections of a crystal:

```bash
aperiodic init job.yaml --phase structure.cif --pattern data.xy --wavelength Cu
aperiodic init job.yaml --phase structure.cif --hkl data.hkl
```

Structures and projects of SHELXL, Jana2006, Jana2020, GSAS-II and PETS2 can be opened directly. [`examples/pbso4`](examples/pbso4) refines measured neutron and X-ray
patterns, [`examples/papers`](examples/papers) are tutorials from published papers with their open data,
and [`examples`](examples/README.md) lists 36 tutorials of GSAS-II and 38 published structures from SHELXL that can be run with their data.

## What it does

| | |
|---|---|
| **Crystals** | all space groups, superspace groups with up to three modulation vectors, magnetic groups; twins, extinction, disorder, anharmonic displacements, charge densities, Hirshfeld atoms |
| **Powders** | Rietveld and Le Bail, constant wavelength and time of flight, many phases and patterns together, fundamental parameters, strain, texture, series of temperatures or pressures |
| **Magnetism** | representation analysis for one or several propagation vectors, magnetic space and superspace groups, spin groups, ranking of all possible models |
| **Without a structure** | cells and modulation vectors from peaks; structure solution of crystals, twins, powders and modulated structures by charge flipping |
| **Detector images** | integration of crystals and twins, calibration and integration of powder rings |
| **Electrons** | dynamical scattering frame by frame |
| **Local order** | pair distribution functions, magnetic ones too, 3D-ΔPDF, reverse Monte Carlo, stacking faults |
| **Large structures** | small-angle scattering; reflectivity, polarised too |
| **Symmetry** | subgroups and supergroups, symmetry modes, layer and rod groups, tensors of physical properties, vibrations, comparison of structures |
| **Results** | density maps, distances and angles with uncertainties, voids, bond valences, drawings, films, figures and CIFs for publication; files for SHELXL, FullProf, ISODISTORT, pyMagCalc |

[A full list](docs/features.md), and [what it cannot do yet](docs/checks.md#not-there-yet).

## With an AI assistant

Every command takes `--json`, and `check` finds all mistakes of a project at once. [A short guide](aperiodic/guide.md) tells an assistant how to work and how to judge a fit;
`aperiodic mcp FOLDER` offers the program to AI apps (Model Context Protocol), confined to one folder. The program itself sends nothing over the internet.

## Licence, and how to cite

Free under the [MIT licence](LICENSE): use, change and pass it on, with its notice. A few tables come from others and have
[their own terms](THIRD_PARTY.md); the bond valence parameters among them are for non-profit purposes only.

If it was of use in your work, please cite it as in [CITATION.cff](CITATION.cff) ("Cite this repository" on GitHub), with the version.

Aperiodic was written from the published theory. It contains no code of Jana, GSAS-II, FullProf, SHELXL or DIFFaX and is not affiliated with their authors.
