# The manual of Aperiodic

Aperiodic refines and solves crystal structures, ordinary, modulated, composite and magnetic ones, from single-crystal
intensities, powder patterns and electron diffraction. How well it does so, compared with Jana2020 and others, is told in the
[list of checks](checks.md). This manual says how to use it.

A **project** is one text file (YAML) with the structure, the names of the data files and the settings of the refinement.
Every **command** reads a project and writes a new one or a result beside it. The **window** does the same with buttons.
A project is never overwritten by a command.

[TOC]

## Installing

There are two ways.

**As a program of its own.** `github.com/kit-matan/aperiodic/releases` has a disk image for Macs with Apple processors, a setup
program for Windows and an archive for Linux (`tools/installer/build.py` makes them), with Python and all that is needed inside, detector images in HDF5 files included. Started by a double click it opens the window on the folder `Aperiodic` in your
home folder, which it makes the first time, with the examples in it. *Quit* at the top right ends it. The program is not
signed by Apple or Microsoft, so the system warns: on a Mac open it the first time with a right click and *Open*, or allow it
in *System Settings, Privacy & Security*; on Windows choose *More info, Run anyway*. The commands below work with it too:

```bash
/Applications/Aperiodic.app/Contents/MacOS/Aperiodic refine job.yaml      # Mac
```

**With Python** 3.11 or later, and Git:

```bash
pip install "aperiodic-crystals[gui] @ git+https://github.com/kit-matan/aperiodic"
```

or, from a copy of the repository, which has the examples too, `pip install -e ".[gui]"`. (`pip install aperiodic` is another program, about financial
markets.) Without `[gui]` matplotlib is left out, which draws. `[gui,images]` adds h5py and hdf5plugin, for detector images in HDF5 files
(Eiger). Two more packages are used if they are there: `spglib` names magnetic
space groups, and `irreptables` has the standard names of representations at special points of k. It is under the GPL
and therefore not in the stand-alone program; for the names at every k, in either program, see [below](#standard-names-of-the-representations). `aperiodic movie` needs `ffmpeg` for anything but a .gif.

### Speed

The inner loops are written in Rust. `pip` compiles them where it finds a Rust compiler (rustup.rs, version 1.85 or later) and
installs the program without them where it does not; the stand-alone programs have them. `aperiodic --version` tells:

```
aperiodic 0.80.0, with the compiled loops
```

Without them the results are the same and take several times longer. The loops share the work among all processors.
`RAYON_NUM_THREADS=2` in the environment leaves the others alone, and `APERIODIC_KERNELS=off` does without the
loops, to compare. After an update run the `pip install` again: loops of another version are not used.

What this and other changes made faster, in seconds, from the start of the program to the last file, on four processors:

| | 0.32 | 0.33 |
|---|---|---|
| Rietveld refinement, X-rays (PbSO4, in `examples`) | 12.8 | 2.1 |
| Rietveld refinement, neutrons (the same) | 4.2 | 1.1 |
| the same with two phases, 5,788 points and 88 parameters | 57 | 5.4 |
| modulated Na2CO3, 9,843 reflections and 193 parameters | 5.9 | 0.7 |
| modulated YP2O7, 3,952 and 112 | 17 | 1.1 |
| melilite with two modulation vectors, 15,407 and 85 | 52 | 4.0 |
| modulated ephedrine, 9,619 and 193 | 315 | 5.5 |
| `solve`: CrPO with sawtooth waves | 46 | 6.7 |
| `integrate`: thiourea, 787 images | 77 | 23 |
| `integrate`: fampridine, 728 images | 101 | 28 |

The refinements print the same figures to the last digit. Small models take half a second, as before: that is the start of
the program.

## First steps

### A modulated magnetic crystal

`examples/modulated_magnet` holds simulated neutron intensities `data.hkl`, one line `h k l m I sigma` for each reflection, and
a project `job.yaml` whose structure is a little wrong:

```yaml
title: simulated modulated magnet
cell: [5.1, 6.3, 7.7, 90, 103, 90]
q: [0, 0.2871, 0]
symmetry:
- -x1,x2,-x3+1/2,x4+1/2,+1
- -x1,-x2,-x3,-x4,+1
radiation: neutron
wavelength: 1.5
atoms:
- label: Fe1
  element: Fe
  ion: Fe3+
  x: [0.123, 0.227, 0.372]
  U: [0.012, 0.015, 0.011, 0.002, -0.001, 0.003]
  moment: [0.7, 1.7, -0.2]
  moment_mod:
  - sin: [1.2, 0.1, 1.7]
    cos: [-0.4, 0.8, 0.0]
  disp:
  - sin: [0.01, -0.018, 0.004]
    cos: [0.002, 0.007, -0.009]
- ...
data: {file: data.hkl, format: hklm}
refine:
  fix: ['*.occ']
  weights: [0.0, 0.0]
```

First look at what the program makes of it:

```
$ aperiodic check job.yaml
simulated modulated magnet: 4 operations, V = 241.06 A^3, q = [0.0, 0.2871, 0.0]
  Fe1    Fe    multiplicity   4  x = [0.123, 0.227, 0.372]  moment [0.7, 1.7, -0.2] muB  modulation: displacive, moment
  O1     O     multiplicity   4  x = [0.41, 0.62, 0.14]  modulation: displacive
data: 927 measured, 927 used, R_int 0.0000, 0 systematically absent
R1 0.1050, wR2 0.2463 before refinement; 35 free parameters:
  Fe1.x Fe1.y Fe1.z Fe1.U11 ...
```

Look at the multiplicities, the number of absent reflections and R_int: they tell whether symmetry and data belong together. Then
refine:

```
$ aperiodic refine job.yaml
  cycle   1  R1 0.0242  wR2 0.0778  S 1.663  max shift/esd 10.534 Fe1.y
  ...
converged: R1 0.0161 (587 observed), wR2 0.0464, S 0.991, 927 reflections, 35 parameters
  |m| = 0: R1 0.0104 (185 observed of 186)
  |m| = 1: R1 0.0210 (336 observed of 363)
  |m| = 2: R1 0.1118 (66 observed of 378)
  Fe1.x          0.12005(6)
  ...
wrote job_refined.yaml, job_refined.cif, job_refined.fcf.txt
```

`job_refined.yaml` is a project again, with the refined values: go on from there, for example with

```bash
aperiodic distances job_refined.yaml --plot                        # bonds, and how they change along t
aperiodic fourier job_refined.yaml --type observed --section x2,x4 --at Fe1
aperiodic gui job_refined.yaml                                     # the Structure tab has a slider for t
```

### A powder pattern

`examples/pbso4/xray.yaml` refines PbSO4 from a laboratory X-ray pattern. A powder has `phases` and `patterns`, and
`refine: free` lists what to refine, here in five stages, each added to those before:

```yaml
refine:
  free:                          # each line adds to those before
    - ["b*", "PbSO4:scale"]
    - [zero, "PbSO4:[abc]"]
    - [W]
    - [X, Y]
    - ["PbSO4:*.x", "PbSO4:*.y", "PbSO4:*.z", "PbSO4:*.Uiso"]
```

```
$ aperiodic refine xray.yaml --plot
stage 1, b*, PbSO4:scale: Rwp 0.1643 after 3 cycles
...
stage 5, PbSO4:*.x, PbSO4:*.y, PbSO4:*.z, PbSO4:*.Uiso: Rwp 0.0973 after 6 cycles
converged: Rwp 0.0973, Rexp 0.0485, S 2.005, 5695 points, 30 parameters, max shift/esd 0.004
```

The picture `xray_refined.png` shows the fit and its difference. `lebail.yaml` beside it extracts intensities without a model, and
`joint.yaml` fits X-rays and neutrons together.

### Where to begin with your own data

| you have | begin with |
|---|---|
| a CIF, a SHELXL job or a Jana structure | `import-cif`, `import-shelx` or `import-jana` (see *Other programs*) |
| a structure from the literature | copy the example nearest to it, or *New* in the Model tab of the window |
| intensities, cell and formula, no structure | `solve` (see *Solving a structure*) |
| detector images | `integrate`, which finds the cell, the modulation vectors and the intensities, then `scale` |
| rings of a powder on an area detector | `image-calibrate` with a standard, then `image-integrate` (see *Powders on area detectors*) |
| several runs of one powder or image | `combine` or `image-combine` |
| intensity at small angles | `small-angle` for a model of particles, `sizes` without one (see *Small angles*) |
| the reflectivity of a film | `reflectivity` for a model of layers, `fringes` for a first thickness (see *Reflectometry*) |
| only a list of peaks | `index`, which finds the cell and the modulation vectors |
| unmerged intensities that were not scaled | `scale` |
| a nuclear structure and magnetic peaks | `find-k`, then `magnetic` |
| the same sample at many temperatures | `series` |
| an AI agent that should do the work | `guide`, or `mcp` (see *AI agents and scripts*) |

If a refinement goes wrong: free fewer parameters first, look at `check`, and look at a difference map. The program names
combinations of parameters that the data cannot tell apart, and says NOT CONVERGED when it stopped without an end.

## The window

`aperiodic gui [project or folder]` opens a page in the browser.

![A powder fit](window.png)

- **Parameters**: every parameter with its value and whether it is refined, held (and by which line), tied to another or
  fixed by symmetry. Tick, untick or type, then Apply. What symmetry and links tie to a new value moves with it.
  *Correlations* draws how the refined parameters hang together (red with each other, blue against each other), lists the strongest pairs, and names
  combinations that the data do not determine.
- **Structure**: the atoms, bonds and moments in one or more cells, along an axis or turned by hand; click two atoms
  for a distance, three for an angle. A modulated structure has a slider for t. The atoms are balls, or ellipsoids within which an
  atom is found half (or 90 %) of the time, with a red square where U is not positive. *Polyhedra* are drawn around every atom with four or more bonded
  neighbours that are all more electronegative. *Save picture* writes what is seen as a PNG.
- **Fit**: the powder pattern with its difference curve and reflection marks, drag to enlarge, wheel for the intensities. *Mouse* says what it does
  instead: drag the range that is used (`limits`), drag over ranges to leave out (`exclude`; click in one to take it back), set, move and remove
  points of the background (`background_points`, in place of the polynomial, with a constant), or mark single lines for the command `lines`,
  also in a project without a phase. Each is written to the project at once, and Undo takes it back. A crystal shows calculated against
  observed intensities, where pointing at one gives its indices, and *Leave out* takes it out of the refinement
  (a line in `data: omit`, or back in with the same button). With dynamical scattering it is calculated on request.
- **Model**: forms that build a structure or change it: the cell, the space group (a symbol or operations), modulation
  vectors, atoms with U, occupancy, moment and numbers of waves, the phases and patterns of a powder, the data file.
  *New* begins a project. *Extend by q* writes the superspace operations of a space group for the vectors, without
  shifts along x4, which you add. New waves start with a small amplitude that the site allows. An atom or phase that is renamed
  is renamed in the refinement settings too. Rigid bodies, riding atoms, restraints and the domains of a twin have
  forms as well; links, multipoles and anharmonic terms are written in Text.
- **Patterns**: many patterns together, of projects and of files of data in the folder: above each other, or as a map with a row for each. The projects can show
  what was observed, calculated, or the difference; over the measured axis, d or Q, for which files need their wavelength.
  Drag to enlarge. Names are sorted by the numbers in them, so 9K comes before 10K. At most 500 are drawn.
- **Images**: the image of an area detector, with the rings of a standard or of a cell drawn over it, and the place, count, 2θ, azimuth and d under
  the mouse. Without a file of the detector, type the wavelength and the distance (what the image itself says is shown in grey) and click the centre
  of the beam, or five points or more on any one ring; *Calibrate* then fills in the form of `image-calibrate`, and the file that it writes is
  chosen by itself. *Mouse* also leaves out circles, rectangles, polygons, rings, parts of rings and sectors; other masks are typed, such as
  `above 60000`. They are written to the detector's `.yaml` at once; for `.poni` and `.imctrl` files, and before there is one, they stay on the page
  and go along with the command. *Integrate* fills in `image-integrate`. The picture is coarser than the image until a part is enlarged.
- **Commands**: a form for every command of the command line, with its output as it appears, and buttons to open what
  it wrote. Beside a CIF there is a link to the IUCr's checkCIF, which opens in the browser; the program sends it nothing, you
  choose the file there.
- **Text**: the project file itself.

The window changes nothing but the project file, and Undo takes back what was changed since it was opened. Apply keeps the
notes at the top of a file but loses comments further down, and asks first; so does Save model. The program answers only this computer and only the address that it printed,
which holds a random key; it reaches no files outside its folder except through the commands, and nothing on
the internet. It was tried in Chromium only.

## The project file

A key that the program does not know is an error, and the message lists those it knows. File names are relative to the project.

### A single crystal

| key | meaning |
|---|---|
| `title` | any text |
| `information` | files of information for `publish`, see "The whole refinement as one CIF" |
| `cell` | a, b, c in A, alpha, beta, gamma in degrees; three numbers are the lengths of a cell with right angles |
| `cell_esd` | their six standard uncertainties, used by `distances` and the CIF |
| `symmetry` | a Hermann-Mauguin symbol, `P 21/c`, in any setting of the tables; or a list of generators, `-x,y+1/2,-z+1/2`, with `,-1` at the end for time reversal. Modulated: superspace operations in `x1` to `x6` |
| `q` | the modulation vector, or a list of up to three |
| `waves` | with several q: which combination of them each wave has |
| `commensurate` | `{t0: .., supercell: ..}`, see *Modulated structures* |
| `subsystems` | the W matrices of a composite crystal |
| `radiation` | `xray` (if left out), `neutron` or `electron` |
| `wavelength` | in A; needed for extinction, dispersion, dynamical scattering, and nuclei that absorb neutrons |
| `atoms` | the list of atoms |
| `riding`, `restraints`, `rigid` | see *Molecules* |
| `bonds` | what the distances do not tell about bonds, see *Disorder and bonds* |
| `tables` | torsion angles, planes and other values for the CIF, see *Torsion angles, planes and stacked rings* |
| `data` | the intensities; a list for several sets |
| `scaling` | how the intensities were measured, for `aperiodic scale` |
| `hirshfeld` | form factors from calculated densities, see *Hirshfeld atoms: calculated densities* |
| `solvent` | the scattering of a disordered solvent, see *A solvent without order* |
| `dynamical` | frames and orientation, for dynamical electron diffraction |
| `refine` | settings of the refinement |
| `grid` | points along x4 (or along each of x4, x5 ..) for the integrals of a modulated structure; 64 (16), more for high orders |

### Atoms

| key | meaning |
|---|---|
| `label` | a name of its own, without spaces |
| `element` | `Fe`, an ion such as `Fe3+` for X-rays, or an isotope such as `Li7` for neutrons |
| `x` | the three fractional coordinates |
| `U` | one number, or `[U11, U22, U33, U12, U13, U23]`, in A^2 |
| `occ` | the occupancy of the site, 1 if it is full, on special positions too |
| `part` | which part of a disorder it belongs to: 1, 2 .., negative for one that does not meet its own symmetry images; 0 if left out. See *Disorder and bonds* |
| `dispersion` | X-rays: `[f', f'']`; without it they come from tables, by the wavelength |
| `ion`, `g` | the ion for the magnetic form factor, and its g (2 without it): the Lande factor of a rare earth or an actinide, `<j0> + (2-g)/g <j2>`, or that of a transition metal with some orbital moment left, `<j0> + (g-2)/g <j2>` |
| `moment` | `[mx, my, mz]` in Bohr magnetons along a, b and c |
| `disp`, `U_mod`, `occ_mod`, `moment_mod` | waves of position, U, occupancy and moment: a list of `{sin: [..], cos: [..]}`, the n-th for n x4 |
| `crenel` | `[centre, width]` along x4: the atom is there only in this interval |
| `strips` | with several q: along which combinations the crenels run |
| `anharmonic` | Gram-Charlier tensors `{C: .., D: .., E: .., F: ..}` |
| `multipole` | the aspherical atom, see *Charge densities* |
| `shell` | the atoms that a spinning molecule carries round, see *Molecules that spin* |
| `subsystem` | which part of a composite crystal it belongs to: 1 if left out |
| `nuclear` | `false`: the atom has a moment and nothing else, for a magnetic phase beside the nuclear one of the same crystal |

### Neutrons: isotopes and absorbers

`element: Li` is natural lithium, with the scattering length of its mixture of isotopes. One isotope is written with its mass number,
`Li7`, `B11`, `Ni58`, `Sm154`; `D` is the same as `H2`. An isotope that is not in the table is an error. X-rays see
no difference. A sample enriched to 98 % has two atoms at one place, with occupancies 0.98 and 0.02.

- The scattering length of an absorber has an imaginary part. It is there for every isotope, and for every natural element where it
  is 0.01 fm or more (Li, B, Rh, Cd, In, Ir, Hg, the absorbing lanthanides ...). In a structure without a centre of inversion it makes H and -H differ, as f'' does with
  X-rays; the peaks of a powder take that into account.
- Near a resonance both parts go with the wavelength: natural Sm, Eu, Gd, Er, Yb, Lu and Cd, and Cd113, Sm149, Eu151, Gd155,
  Gd157, Dy164, Er167, Yb168, Yb174 and Lu176. Time-of-flight patterns, and crystals measured with a wavelength for each reflection, use the length at
  the wavelength of each reflection. `aperiodic check` prints it.
- The numbers: isotopes from the tables of Rauch and Waschkowski (2003), resonances from Lynn and Seeger (1990), 113Cd from
  the formula of Breit and Wigner for its level at 0.178 eV. Natural elements keep the values of Sears (1992).
- The tables go from 0.3-0.4 to 1.3-2.9 A (Gd: 6 to 9 A). Beyond them the value at their end stands. A single crystal without `wavelength` takes the length at 1.798 A, and `check` says so.
- The absorption of the beam in the sample is another matter: see `scaling` for crystals and `muR` for powders.
- Pair distribution functions use the real part at 1.798 A, whatever the instrument, so they are not right for Gd, Sm, Eu and Cd.
- Formulas for small-angle scattering take isotopes in brackets: `"[10B]4C"`.

### Data of a single crystal

| key | meaning |
|---|---|
| `file` | the file of intensities |
| `format` | `shelx` (HKLF 4, if left out) or free columns `hkl`, `hklm`, `hklmn`, `hklmnp`, then I and sigma. With a 5 at the end, `shelx5`, `hkl5` .., every line names the domain it belongs to. `cif`: the observed intensities of a CIF, such as SHELXL's `.fcf` |
| `merge` | `true` averages equivalents with weights 1/sigma^2, `plain` as Jana does, `shelx` as SHELXL does, `false` not at all |
| `friedel` | `false` keeps Friedel opposites apart |
| `transform` | a matrix that acts on the measured indices |
| `omit` | reflections to leave out, `[[1, 0, 2], [0, 2, 1, -1]]`, with the indices of the file after `transform`; equivalents go with them |
| `omit_equivalents` | `false`: `omit` leaves out exactly those indices (the last component's, for overlapped spots) and not their equivalents, as SHELXL does with data that it does not average |
| `absences` | `false`: also leaves out what the space group forbids when `merge` is `false` |
| `resolution` | the smallest d used, `0.8`, or the largest and the smallest, `[10, 0.8]` |
| `batches` | `scale` gives every batch number a scale of its own; `false` ignores the numbers |
| `wavelengths` | `true`: the line ends with the wavelength of that reflection (Laue and time-of-flight crystals; HKLF 2 in SHELX's format). Extinction uses it, and nothing is averaged |
| `paths` | `true`: after the batch number and the wavelength, if there are any, the line has the way of the beam through the crystal, in cm. Extinction uses it, and nothing is averaged. Free columns only; what follows on the line is ignored |
| `name`, `radiation`, `wavelength`, `refine` | of one of several sets, see *Several sets of data for one structure* |
| `above` | `3` leaves out the reflections with I < 3 sigma. Weak reflections carry information too: use it only to compare with a program that does so |
| `floor` | `-1` raises an intensity below -1 sigma to that, after the averaging, as SHELXL does |
| `amplitudes` | `true`: the file has F and its sigma instead of the intensity (HKLF 3). A negative F gives a negative intensity |
| `factor`, `sigma_factor` | multiply the intensities with their sigmas, and the sigmas alone |

### Settings of the refinement

| key | meaning |
|---|---|
| `fix` | parameters that are held; `*` stands for any text, `*.U*`. A crystal refines all others, except the occupancies of full sites |
| `free` | parameters that are refined although `fix` covers them, or although they are the occupancy of a full site. An `occ` of exactly 1 is held without being named, because all occupancies together do what the scale does; `free: [Pb.occ]` refines one. An `occ` other than 1 is refined, and so is one that a link, an equation, a bound or a restraint names. In a powder project nothing is refined but what `free` names |
| `links` | `{target: O2.x, source: O1.x, factor: -1, offset: 0.5}`: one parameter follows another |
| `equations`, `parameters` | the same with any formula, see *Equations* |
| `bounds` | `{"*.U*": [0, 0.1], "Fe1.occ": [null, 1]}`: the lowest and highest value of parameters, `null` for none. One that comes to its bound is held there and named in the output, without an esd; it is set free again if the data pull it back |
| `scale` | of \|F\|; if left out it is found from the data |
| `extinction`, `extinction_model`, `extinction_by_domain` | see *Extinction and weights* |
| `twin` | `{laws: [..], fractions: [..]}`, see *Twins* |
| `half_wave`, `third_wave` | see *Extinction and weights* |
| `batches` | the scales of batches, `{2: 0.62}` |
| `weights` | a and b of SHELXL: w = 1/(sigma^2 + (aP)^2 + bP); up to six numbers, see *Extinction and weights* |
| `weights_on` | `mean`, P = (Fo^2 + 2Fc^2)/3, or `observed`, P = Fo^2 |
| `outliers` | `20` leaves out the reflections that are more than so many weighted esds from the model, once it has converged, and goes on; at least 3. They are listed |
| `least_extinction` | `0.5` does the same with those that extinction weakens to less than half of their intensity, where its formula is least certain |
| `esds` | `laue` counts Friedel opposites that are kept apart, and equivalents that were not averaged, as one observation in the esds, as SHELXL does, which makes them larger, up to 1.4 times for Friedel opposites alone; `all` counts every reflection, if left out |
| `observed` | a reflection counts as observed if I is more than so many sigma: 3 |
| `cycles` | the most cycles |
| `tolerance` | it stops when no parameter moves by more than so many esds: 0.01. If the cycles end before that, a last shift below 0.1 counts as converged too; the log gives it |
| `thickness`, `frame_scales`, `frame_turns`, `mosaicity` | see *Dynamical electron diffraction* |

A powder project has `free`, `links`, `equations`, `parameters`, `bounds`, `cycles` and `tolerance` only.

### The names of parameters

`aperiodic check` lists them all; the window shows them with their values.

| name | parameter |
|---|---|
| `Fe1.x`, `Fe1.occ`, `Fe1.Uiso`, `Fe1.U12` | of an atom |
| `Fe1.xs1`, `Fe1.zc2`, `Fe1.U11s1`, `Fe1.occc1` | sine and cosine of the first, second .. wave |
| `Fe1.mx`, `Fe1.mzs1` | moment, and its waves |
| `Fe1.x40`, `Fe1.delta` | centre and width of a crenel; `Fe1.x40_2` of the second strip. `Fe1.t40` in links |
| `Fe1.xp1`, `Fe1.U33p2` | Legendre polynomials |
| `Fe1.C111`, `Fe1.D1123` | anharmonic terms |
| `Fe1.Pv`, `Fe1.kappa`, `Fe1.kappa1`, `Fe1.P20` | multipoles |
| `F.radius`, `F.K4_0`, `F.K4_4+` | the shell of a molecule that spins, and the harmonics of its density |
| `scale`, `extinction`, `half_wave`, `twin2`, `batch2`, `thickness`, `frame3`, `turn3a` | of the crystal and its data |
| `xray/scale` | with several sets of data: the name of the set first |
| `zero`, `W`, `b0`, `d1a/zero` | of a pattern of a powder; with its name if there are several |
| `PbSO4:a`, `PbSO4:Pb.x`, `PbSO4:scale`, `d1a/PbSO4:scale` | of a phase |

What symmetry ties or forbids is worked out by the program and needs no line here.

### Equations

A link is linear. An equation gives one parameter as any function of others:

```yaml
refine:
  equations:
    - O2.z = 0.5 - O1.z
    - O.x = r*cos(phi)
    - O.y = r*sin(phi)
    - U1.U22 = {U1.U11}*cos(tilt)^2
  parameters: {r: 0.2, phi: -70, tilt: 10}
```

- `parameters` are new ones that only the equations know, with their starting values. They are refined, get esds, and may be fixed.
- Names with other characters than letters, digits, `.`, `:` and `_` stand in braces: `{n/scale}`.
- `+ - * / ^`, brackets, and `sin cos tan asin acos atan sqrt exp log abs`. Angles are in degrees.
- `A if x < x0 else B` takes one of two expressions, with `<`, `<=`, `>`, `>=`, `and`, `or`, `not`: for a function that changes at a transition.
- An equation may use the result of another, but not in a circle. What symmetry holds cannot be set.

### Several sets of data for one structure

X-rays and neutrons, two wavelengths or two crystals: `data` becomes a list, and what belongs to a measurement moves into its set.

```yaml
data:
  - {name: mo, file: mo.hkl, radiation: xray, wavelength: 0.71073}
  - {name: neutron, file: n.hkl, format: hkl, radiation: neutron, wavelength: 1.17,
     refine: {extinction: 0.01, weights: [0.03, 0]}}
refine:
  fix: ["*.occ", "neutron/extinction"]
```

A set takes every key of `data`, and `name`, `radiation`, `wavelength` and `refine`. Its `refine` holds `scale`, `extinction`, `twin`,
`batches` and the weights; the weights, `observed` and the kind of extinction may also stand once for all in the common `refine`. All sets
share the atoms. R values are printed for each set. `fourier --data neutron` chooses one for a map. Electrons do not go with
other data; powder patterns of different radiation stand in one powder project instead.

## Crystals

### Modulated structures

- Any (3+1)-dimensional superspace group with time reversal is given by generators such as `-x1,x2,-x3+1/2,x4+1/2,-1`. An operation that
  does not fit q is refused. Site-symmetry constraints of waves are worked out automatically.
- Two or three modulation vectors: `q: [[0.278, 0.278, 0], [-0.278, 0.278, 0]]`, operations up to `x5` or `x6`, and
  data in `format: hklmn` or `hklmnp`. `waves: [[1, 0], [0, 1], [1, 1], [-1, 1]]` says what the first, second ..
  wave of every atom is: the third here has the argument x4 + x5. Without it there is one wave for each vector.
  An operation that turns one wave into another ties the two; if the other is missing, the model is refused.
  R values are given for each kind of satellite.
- Harmonic modulation of position, U, occupancy and magnetic moment; crenel occupation. An atom with a
  crenel can have Legendre polynomials for position and U, as in Jana: `disp: [{odd: [..], even: [..]}]`
  gives P1 and P2 on the crenel's interval, the next entry P3 and P4. A crenel of width 1 is a full site.
  A sawtooth is P1 alone: `odd` holds the displacement at the upper end of the interval.
  With several modulation vectors a crenel is one strip or more: `crenel: [[0.25, 0.5], [0.1, 0.4]]` are the centre and
  width along x4 and along x5, and `strips: [[1, 1], [0, 1]]` lays them along x4 + x5 and x5 instead. The atom is where
  all strips are. Polynomials then come strip by strip: P1 and P2 of the first, of the second, then P3 and P4 of the
  first. A strip of width 1 limits nothing but can carry polynomials.
- Crenels of two atoms can be tied, so that one begins where the other ends: `{target: P2.t40, source: P1.t40, offset: 0.5}`
  under `refine: links`. `t40` is the centre in t, x40 - q.x, as in Jana, so the tie holds while the atoms move.
- Commensurate superspace structures: `commensurate: {t0: 0.125}` beside `q`, whose components must then
  be simple fractions. The structure is the section of superspace at t0: satellites that fall together are one
  reflection, and absences, equivalents, constraints, distances and maps are those of the ordinary supercell.
  With several vectors `t0` has one number for each.
  `supercell` gives its axes as rows; without it the smallest is taken. In a powder it belongs to the
  phase, which then has all its satellites, and q stays as it is. `aperiodic transform --modulated` writes a
  superstructure in this way, and `--supercell` a commensurate structure as an ordinary one, see *A superstructure as a
  modulated structure*.

### Extinction and weights

`refine: extinction` is SHELXL's x, or with one of the models of Becker and Coppens a g:

| `extinction_model` | weakened by |
|---|---|
| `shelx` | SHELXL's formula, if left out |
| `becker-coppens` | blocks turned against each other (secondary, type I) with a Gaussian spread; g is Jana's; 1.06e6 times it is the g of the paper in 1/rad |
| `becker-coppens-lorentzian` | the same with a Lorentzian spread; 1.5e6 times g is that of the paper |
| `becker-coppens-2`, `becker-coppens-2-lorentzian` | small blocks (secondary, type II) |
| `becker-coppens-primary` | scattering within one block (primary) |

The way through the crystal is that of each reflection with `data: paths: true`, and otherwise 0.015 cm for all, as
in Jana; primary extinction does not need it. If the refinement says that the extinction is too strong, start from a
smaller g. The formulas are good to about 0.03 of the intensity down to a third of it, and get worse below:
`least_extinction` leaves such reflections out. `extinction_by_domain: true` weakens the beam of every domain of a
twin on its own instead of their sum. `weights_on: observed` takes Fo^2 instead of (Fo^2 + 2 Fc^2)/3 in the
weights, as Jana does for magnetic crystals.

Equivalent reflections are averaged with weights 1/sigma^2, and the sigma of the mean is the larger of the
propagated one and their scatter. `data: {merge: plain}` takes the plain mean and the propagated sigma, as Jana
does; `merge: shelx` weights with I/sigma^2, or 3/sigma for I below 3 sigma, as SHELXL does; `merge: false` averages nothing.

The weights may have all six numbers of SHELXL, `weights: [a, b, c, d, e, f]`: w = q / (sigma^2 + (aP)^2 + bP + d + e sin(theta)), with
P = f max(0, Fo^2) + (1 - f) Fc^2. f is 1/3 if left out. q is 1 for c = 0, exp(c s^2) for a positive c, which gives more weight to
high angles, and 1 - exp(c s^2) for a negative one, which gives less to low angles; s is sin(theta)/lambda.

After every refinement of a crystal, `refine` prints the a and b with which w (Fo^2 - Fc^2)^2 averages 1 in each of ten groups of
reflections from the weakest to the strongest. Put them into `weights` when the model is complete, not before, and refine again; two or three rounds settle them.
A large a, above 0.1, or a large b points to a fault of the data or the model that the weights then hide.

`half_wave: 0.002` is for a monochromator that lets some of half the wavelength through: this share of
\|F(2h)\|^2 is added to the intensity of every reflection h. It is refined unless it is fixed; `third_wave` does the same with 3h. The share holds what
the beam and the detector do to that wavelength. Dispersion is taken as that of the main wavelength, and extinction is not applied to the added
part. In a powder pattern give the short wavelength as a second one, `wavelength: [2.4, 1.2], ratio: 0.01`.

### Twins

For a twin, `refine: twin` gives `laws`, matrices acting on index rows (the transpose of the
matrices Jana prints), and `fractions`. A spot is kept if any domain contributes to it, and only
what is equivalent in every domain is averaged. `data: transform` takes the measured indices to
the cell of the first domain; they may become fractions there. `data: batches: scale` gives every batch
number after the first an intensity scale of its own, `refine: batches: {2: 0.62}` (parameters `batch2`...; without
`refine: batches` they start from the data), as BASF does for HKLF 4 data without a twin. `false` averages
equivalents across the batch numbers of a SHELX file.

Data that say what each spot of a twin is made of, as in SHELX's HKLF 5: `format: shelx5`, or `hkl5` and
`hklm5` for free format, with `refine: twin: {fractions: [..]}` and no laws. In free format such data may have batches with
scales of their own: the batch number is the last column. `integrate` and `scale` write such data for a twin.

A structure without inversion symmetry has two hands, which dispersion tells apart if Friedel opposites were measured.
`aperiodic hand crystal.yaml` keeps the opposites apart, refines both hands, and then the share of the other one (Flack's
parameter): near 0 the model has the right hand, near 1 the other, which `-o other.yaml` writes, and in between the crystal is a
twin of both. Its law is then `[[-1, 0, 0], [0, -1, 0], [0, 0, -1]]`, with `data: friedel: false`.

X-ray data with `friedel: false` give the parameter in every `refine` and `hand` also from the quotients
(I+ - I-)/(I+ + I-) of Friedel opposites, by the method of Parsons, Flack and Wagner (2013). Faults of the scale, absorption, extinction and the model
hardly touch a quotient, so its esd is often several times smaller than that of the refined share. Both opposites have to
be above 3 sigma; quotients more than 5 esds off (more, if the esds of the data are too small) are left out and counted. Report this value, and use the refined
share only where the crystal is a twin of both hands. Above an esd of about 0.1 the data say little.

`aperiodic refine crystal.yaml --anisotropic '*'` gives every atom but hydrogen six U before it refines.

### Anharmonic displacements

Anharmonic displacements in the Gram-Charlier expansion of the structure factor: `anharmonic: {C: [10 numbers],
D: [15], E: [21], F: [28]}` for an atom with anisotropic U, in Jana's order (111 112 113 122 ...) and units
(times 10^3 to 10^6). `check` prints how much of the atom's density comes out negative: much more than 1 % says
that the data do not support the tensors. `aperiodic probability` draws what the
tensors mean.

### Composite crystals

Two or more sublattices that do not fit together share one set of indices h k l m. Each has a matrix W whose rows give
its own a*, b*, c* and q in terms of the common ones, as in the msCIF dictionary:

```yaml
cell: [5.0, 6.0, 4.1, 90, 90, 90]      # the common basis: here that of the first subsystem
q: [0, 0, 0.6154]
subsystems:
  - [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
  - [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]    # its c* is q
atoms:
  - {label: Ti, element: Ti, x: [0.02, 0.05, 0.1], U: 0.01}
  - {label: S, element: S, x: [0.35, 0.2, 0.3], U: 0.015, subsystem: 2}
```

An atom's position, displacement tensor and modulation are in the cell and q of its own subsystem. The operations are
those of the common basis. R values are given for the main reflections common to all, those of each subsystem and the
satellites. `distances` between subsystems are to the nearest atom at each t, since no neighbour stays one; their
symmetry codes name the operation without a translation. Rigid bodies, riding atoms, multipoles and restraints work inside
each subsystem, in its own cell; a body, a hydrogen with its parent, or the atoms of one restraint belong to one subsystem.

The amplitudes were compared with sums over the individual atoms of a piece of the crystal (13 cells against 8, at 24
phases), for two matrices and an oblique cell: they agree to 2 parts in 10^4 of the largest. Distances were compared
with the same lists of atoms. Up to three modulation vectors are possible; two were checked in the same way.

Composites are imported from Jana (`ndim 4 ncomp 2` and its W matrices). The measured example of the cookbook, bezcox
(cobalt oxide chains among strontium, a crenel and Legendre polynomials for oxygen), was built up from the average structure as
the tutorial does, with equivalent reflections averaged as Jana does (`data: {merge: plain}`). With 48 parameters, among
them four waves for the position of the first oxygen:

| bezcox, per cent | R observed | wR2 observed | wR2 all | GOF | third order, R and wR2 |
|---|---|---|---|---|---|
| Jana2020, as printed in the tutorial | 4.4 | 9.8 | 11.1 | 2.2 | 26.6, 47.0 |
| Aperiodic | 4.4 | 9.8 | 11.1 | 2.20 | 26.4, 47.0 |

Jana's 685 observed reflections, and their numbers for each order of satellite, come out exactly.
A composite with a rational q is a commensurate one:
with `commensurate: {t0: ...}` each subsystem is summed over its own cells of the common supercell, and distances
are those of these cells. This is checked against a sum over the atoms of the supercell, not against a Jana example
(there is none among them).

### Charge densities

An atom of an X-ray structure can have a `multipole` block, the model of Hansen and Coppens:

```yaml
- label: O1
  element: O
  x: [0.41, 0.62, 0.14]
  U: [0.012, 0.015, 0.011, 0.002, -0.001, 0.003]
  multipole:
    valence: {2s: 2, 2p: 4}        # electrons that kappa and Pv act on; from the free atom if left out
    Pv: 6.1
    kappa: 0.98
    kappa1: 1.1                    # of the deformation functions; hold it with `fix` unless the data are very good
    deformation: {n: [2, 2, 3], zeta: 4.5}      # r^n exp(-zeta r) for l = 0, 1, 2; zeta in 1/bohr
    axes: {z: C1, x: C2}           # two directions, to atoms or points; the third axis completes them
    symmetry: mm2                  # optional: point group in these axes, or cyl for a bond along z
    P: {"00": 0.01, "10": 0.02, "20": 0.05}     # up to l = 4; lmax: 2 starts the others at zero
```

- With `Pv` and `kappa` alone it is a kappa refinement. Site symmetry is applied in addition to `symmetry`.
- The sum of all charges is held while the populations are refined, so a crystal that starts neutral stays neutral.
- Core and valence are Hartree-Fock orbitals of the free atoms H to Xe, computed by `tools/orbital_table.py`. A neutral
  spherical atom scatters exactly as it does without the block. `kappa` can be shared by atoms with `links`.
- `refine` prints the charge of every atom, `fourier --type deformation` maps the density less that of
  spherical neutral atoms, and the CIF carries the parameters under names of this program's own.
- In a modulated or commensurate structure the `axes` point to where their atoms are at each t, so the density turns with
  the molecule, as Rekis (2027) proposes: an atom without waves of its own then has satellites as well. Take atoms of the
  same molecule for the axes. On a special position the turn is the mean of what the symmetry of the site makes of it.
  Without `axes` the density stays as it is. The populations themselves do not change with t. Such a model has no critical points.
- Not for neutrons or electrons, magnetic atoms, or powders with these.

```bash
aperiodic critical job.yaml                 # the bond critical points
aperiodic critical job.yaml --all           # ring and cage points too
```

adds up the atoms at rest in direct space and finds where the gradient of the density vanishes. For every bond point it lists the
density, the Laplacian, the three curvatures, the ellipticity, the distances to both atoms, and the kinetic and potential energy
density by Abramov's formula; the table goes to a text file as well, with the length of the bond path. `--all` starts from a grid through the cell and
counts the points: nuclei - bonds + rings - cages is 0 in a crystal, and it says so if some are missing. Atoms
without a `multipole` block count as free neutral atoms, so the command also works for the promolecule. Elements up to Xe; no uncertainties are given.

### Hirshfeld atoms: calculated densities

Free spherical atoms have no bonds, so with them a hydrogen atom comes out about 0.1 A too near to its neighbour, and
the density of bonds and lone pairs is left in the difference map. The block `hirshfeld` of a molecular crystal
replaces them: a quantum chemical calculation gives the density of each molecule, every atom gets its share of it
(Hirshfeld's: as in a molecule of free atoms), and the form factors come from these shares. No parameter is added.

```yaml
hirshfeld:                      # `hirshfeld: true` takes all of this as it stands here
  method: pbe0                  # hf, or a functional that PySCF knows: pbe, b3lyp, r2scan, ..
  basis: def2-svp               # def2-tzvp is better and much slower
  charges: {N1: 1, Cl1: -1}     # of a molecule or ion, by the label of any of its atoms; 0 if not given
  spins: {Cu1: 1}               # its number of unpaired electrons
  surroundings: 8.0             # A; charges and dipoles of the molecules around it; 0: each by itself
  rounds: 10                    # at most
```

`refine` calculates and refines by turns, until no parameter moves by more than 0.05 esds between two rounds. The densities
belong to the positions for which they were calculated, so the first round alone is not the result. They are
saved beside the refined project, which names them as `file`: the next `refine` begins with them, and with `rounds: 0` it only
refines, without PySCF. Other commands (`fourier`, `distances`, `check`) use the file too, and
`fourier --type deformation` maps the calculated density less that of free atoms.

- It needs PySCF: `pip install pyscf`, on Linux and macOS (on Windows inside WSL).
- **Let the hydrogen atoms go free**: take out the `riding` of those whose position is wanted. If the data are good, give them six U.
- `check` lists the molecules with their charges before anything is calculated. A molecule on a symmetry element is
  completed. Networks without molecules, disorder, modulated structures and atoms with multipoles are refused.
- Occupancies are held: the calculation is of whole atoms. Neutrons see nuclei; in a joint refinement the block acts on the X-ray data only.
- The time grows steeply with the size of the molecule; see the list of checks for what was measured. More processors help: set
  `OMP_NUM_THREADS` to limit them.
- Free atoms, whose densities divide the molecule, are known up to Xe. Beyond Kr the inner electrons come from a pseudopotential
  and are put back as those of the free atom.

## Molecules

### Molecules that spin

In a plastic crystal (C60, SF6, CBr4, adamantane) the molecules turn round their centres, and their atoms are smeared over a sphere.
One atom in the middle, with a `shell`, stands for all of a kind:

```yaml
atoms:
- {label: S, element: S, x: [0, 0, 0], U: 0.05}
- label: F
  element: F
  x: [0, 0, 0]
  U: 0.06
  shell:
    atoms: 6             # on the sphere of one molecule
    radius: 1.56         # A
    lmax: 8              # harmonics that are refined; 0, or left out: the same density all round
    K: {"4_0": 0.5}      # where to start, optional
```

- The density on the sphere is its mean times 1 + sum K_lm y_lm, with y_lm real spherical harmonics whose square is 1 on
  average, in Cartesian axes with x along a and z along c*. l goes up to 16. The symmetry of the site ties the K or
  forbids them: a cubic site has none at l = 1 and 2, and one free number each at l = 4, 6 and 8.
- `F.radius`, `F.K*` and U are refined like other parameters. U is for the motion of the whole molecule and across the
  sphere. A density that is sharp on the sphere needs high l: go up as long as the fit gets better by more than the parameters it costs.
- After a refinement the density is printed where it is least and most, and the share of the sphere where it is below zero. A few percent
  that disappear with more harmonics are cut-off; much of it means that the model or the data are not good enough.
- A molecule with several kinds of atoms, or atoms at several distances, has a shell for each, at the same place.
- For X-rays, neutrons and electrons, crystals and powders. Not modulated, magnetic, in a commensurate structure, or for pair distribution
  functions. The CIF carries the shell under names of this program's own, and other programs get one atom in the middle.

### Restraints and riding hydrogens

Both are lists beside `atoms`: at the top level for a crystal, inside the phase for a powder. An atom in
another asymmetric unit is written `C9 3_655`, operation 3 and then the cell.

```yaml
riding:
  - {atoms: [H1], on: C1, neighbours: [C2, C6], shape: planar, distance: 0.93, U: 1.2}
  - {atoms: [H7A, H7B, H7C], on: C7, neighbours: [C6], shape: tetrahedral, distance: 0.96, U: 1.5}
  - {atoms: [H8], on: O8, U: 1.5}                    # only U rides
restraints:
  - {distance: 1.39, esd: 0.01, atoms: [[C1, C2], [C2, C3]]}
  - {distance: equal, atoms: [[P1, O1], [P1, O2]]}
  - {distance: equal, ratio: [1, 1.633], atoms: [[P2, F1], [F1, F2]]}   # the second 1.633 times the first
  - {apart: 2.8, atoms: [[C9, O7]]}                  # no nearer than that; further away it says nothing
  - {bump: ["*"]}                                    # the same for all atoms that are not bonded
  - {angle: 109.5, atoms: [[C1, C2, C3]]}
  - {chiral: 2.5, atoms: [[C2, N1, C1, C3]]}         # an atom and three neighbours: which hand it has
  - {planar: [C1, C2, C3, C4, C5, C6]}
  - {rigid_bond: ["C*"]}
  - {similar_U: ["C*", N1], within: 2.0}             # atoms closer than this, or bonded, or with a common neighbour
  - {sum: {Fe.occ: 1, Co.occ: 1}, value: 1}          # factors of parameters
```

- `shape` is `planar`, `tetrahedral` or `apical` (along the resultant of the bonds to three neighbours). A lone methyl
  or hydroxyl can turn about its bond as one parameter; `torsion: held` stops that. In a powder it is held until a
  coordinate of its hydrogens is released.
- Hydrogens follow modulated parents at every t. Their part in the derivatives goes to the parents, so the esds are right.
- Steps are shortened where chi^2 is steeper than least squares assumes, which very weak reflections can cause.
- Restraints: `distance`, `apart`, `bump`, `angle`, `torsion` (a number or `equal`), `chiral`, `planar`, `similar_U`, `rigid_bond`
  (`shear: true` as in SHELXL's RIGU), `isotropic_U` and `sum`. A modulated distance is restrained over t. Default esds:
  0.02 A for the first three, 2 and 5 degrees, 0.1 A^3, 0.02 A, 0.04, 0.01 (0.004 with `shear`), 0.1 and 0.01. Patterns with `*` leave out hydrogen.
- `bump` takes atoms that are more than three bonds apart, in the neighbouring molecules too, and keeps them from coming nearer than the sum of
  their van der Waals radii less 0.5 A, or 0.9 A where a hydrogen bond may be. Metals and atoms of different parts are left out. SHELXL has a table
  of its own, so its limits differ a little. Which pairs are watched is settled at the start of a refinement.
- `waves` holds the moments of magnetic atoms to a kind of order: `{waves: circle, atoms: ["Fe*"]}`. `line`: each atom's modulated moment stays on a line
  of its own; `circle`: it goes round a circle, with the size constant; `collinear`: the moments of all these atoms have one direction; `coplanar`: they lie
  in one plane. Several go together: `{waves: [circle, coplanar]}`. Without `atoms` all magnetic atoms are meant. The atoms that symmetry makes of them count
  too, so a direction across a twofold axis can be impossible. The esd is 0.02 Bohr magnetons. In reckoning the goodness of fit, one restraint counts as many observations
  as it takes parameters away: a circle takes 2 of the 6 of a wave.
- `esd` may be a list, one for each group of `atoms`. `{similar_U: pairs, atoms: [[C1, C21], [C2, C22]]}` compares atoms two by two.
- `chiral` is the volume in A^3 spanned by the vectors from the first atom to the three others, a·(b×c): about 2.5 for the CA of an
  amino acid, with the sign turned when two neighbours change places; 0 keeps an atom in the plane of its neighbours.
- `aperiodic restrain job.yaml mogul.csv new.yaml` adds a restraint for each bond and angle in the table exported by the
  CSD's program Mogul, with the mean and the standard deviation it found in known structures. Lines without hits, and atoms
  that are not bonded where the project lists them, are printed and left out.
- `shape: given` leaves the atoms in the direction they now have (one neighbour or none). `length: free` refines one
  X-H distance for the group. Six hydrogens on one neighbour are a methyl group in two orientations.
- `import-shelx` reads the AFIX codes and HFIX: riding, rotating and stretching
  hydrogens, held atoms, rigid groups (as given, pentagon, hexagon, Cp*, naphthalene, FRAG). Also PART, EQIV, RESI (an
  atom becomes `C1_3`), DFIX and DANG (with free variables and negative distances too), SADI, SAME, FLAT, CHIV, BUMP, NCSY, SIMU, DELU, RIGU, ISOR,
  SUMP, ABIN with its .fab file, DEFS, EXYZ, EADP, free variables on any parameter, BIND, FREE and CONN, MOVE, ANIS, OMIT, SHEL, HKLF 2 to 5 with its factors, WGHT with
  six numbers, `+file`, TWIN, BASF, EXTI, DISP, NEUT and MERG. The data are then averaged and cut off as SHELXL does it, and R values are those
  that it prints. STIR, BLOC, XNPD and SPEC are said to have been left out. HOPE, SWAT, ANSC, ANSR, LAUE, BEDE and LONE are refused.
- HFIX places hydrogens by geometry alone: a methyl group staggered, a hydroxyl towards the best acceptor. SHELXL looks at the density for the
  codes that end in 7 or 8. The turn is a parameter, so the refinement ends at the same place unless the start is more than about 60 degrees off.
- The esd of FLAT is applied as a distance from the plane, while SHELXL uses a volume, so planes are held somewhat differently.
- `import-jana` reads `keep hydro`, `keep ADP`, `distfix`, `anglefix` and `torsfix`. `keep geom` is only noted.
- Where symmetry leaves the origin free, as along b in P2_1, the centre of mass is held automatically, unless
  something else already fixes it.

### Disorder and bonds

Atoms are bonded when they are nearer than their covalent radii and 0.4 A. The hydrogens that ride, some restraints and the tables all go by
these bonds. Two keys say more:

```yaml
atoms:
  - {label: C7, element: C, x: [0.21, 0.30, 0.44], U: 0.03, occ: 0.6, part: 1}
  - {label: C7B, element: C, x: [0.25, 0.33, 0.44], U: 0.03, occ: 0.4, part: 2}
bonds:
  join: [[Zn1, "O5 2_655"]]                         # bonded, however far apart; the second may have a symmetry code
  cut: [[Na1, C3]]                                  # not bonded, though near
  most: {O9: 0}                                     # its longest bonds are left out; 0 for an atom alone
  radius: {Cs1: 2.1}                                # A, in place of the covalent radius
```

- Atoms of different parts do not meet. Part 0, or no part, meets all others.
- A negative part does not meet its own symmetry images either: for a molecule disordered about a centre or a mirror. Such an atom is not
  held on the element of symmetry when it comes near it.
- `part` does not touch the occupancies. Tie them with `links`, or with a restraint of the kind `sum`.
- These are SHELXL's PART, BIND, FREE and CONN.

### Rigid bodies

A list `rigid`, in the same place as `riding`. A body has no parameters of its own: its atoms keep their
coordinates, U and occupancies, and only the shifts that a rigid body allows are refined.

```yaml
rigid:
  - {atoms: [C1, C2, C3, C4, C5, C6], shape: fixed}          # turns and moves as a whole
  - {atoms: [I1a, B1a, C1a], copies: [[I1b, B1b, C1b]], occ: same}    # one shape, two places
  - {atoms: [P1, O1, O2, O3, O4], shape: fixed, U: tls}
```

- `copies` lists further bodies, atom by atom in the same order. They share one shape, which is refined; mirrored
  copies are recognised. `shape: fixed` holds the shape as given, and a list of Cartesian coordinates sets it;
  `size: free` then lets the body grow or shrink as a whole.
- `U: same` gives the copies the U of the first body, turned with it. `U: tls` makes the U follow from T, L and S, for
  each body its own, or shared as in `motion: [1, 2, 1, 2]`. `occ: same` is one occupancy for each body.
- `torsions: [[C3, C7], [C7, O1]]` lets a body of fixed shape turn about these bonds, each copy by angles of its own;
  `all` stands for every bond outside rings that has atoms on both sides. `check` and `refine` print the angles.
- `U: libration` is one number for the translation and one for the libration of each body, alike in all directions;
  `U: one` is one isotropic U. They are for powders, where T, L and S are too much to ask for.
- `within` is how far the atoms may be from the shape at the start, rms: 0.9 A. A larger distance mostly means that they are listed in
  the wrong order.
- `symmetry` keeps the shape in a point group, whatever the crystal around it does: `{atoms: [Fe, C1, ..., C10],
  symmetry: -5m}`, any Hermann-Mauguin symbol, also of an icosahedron (`m-3-5`), or `highest` for all that the atoms
  show. The axes are found from where the atoms are, each at most 0.35 A from the image of another (`{group: mmm,
  tolerance: 0.5}`); `{group: 2, maps: {C1: C4}}` chooses between several axes. The shape stays free within the group,
  unless it is `fixed`, and `U: same` then also gives equivalent atoms of a body one U, turned. All atoms of the body
  have to be named; those that the space group makes from others already obey it.
- Bodies in modulated structures move and turn as a whole at every t (to first order in the angle). With `waves: free`
  the displacement waves of their atoms are refined one by one, and only the average structure is rigid.
- `aperiodic body job.yaml molecule.xyz new.yaml` puts a molecule from a file, such as an idealised one, in place of the atoms that a
  structure has, and writes the `rigid` block. It takes `.xyz`, `.mol`, `.sdf` and `.pdb`, with the atoms in the order of the structure or of
  `--atoms`.
- Bodies may lie on special positions. Atoms with an `U` that rides may belong to a body that leaves the U alone.

## Powder patterns

A project with `phases` and `patterns` is a powder refinement, constant wavelength or time of flight.

- Any number of phases and patterns, X-ray, neutron and electron. Main reflections, satellites
  (`mmax`) and magnetic scattering of a phase come from the same structure factors as above. With several q,
  `satellites: [[1, 0], [0, 1], [1, 1]]` in place of `mmax` names those that are calculated (and their negatives).
- `lebail: true`, or a phase without atoms, extracts the intensities. They start from Le Bail's
  partition and are then least-squares unknowns kept at zero or above, so the esds of the cell
  allow for them.
- Pseudo-Voigt profile (Thompson-Cox-Hastings) with axial divergence (Finger-Cox-Jephcoat,
  S = H, `SHL` = (S+H)/L); widths are FWHMs in degrees, Gaussian^2 = U tan^2 + V tan + W and
  Lorentzian = X/cos + Y tan, for the instrument and for each phase.
- Peak asymmetry of Berar and Baldinozzi with four parameters, as Jana defines it (`asym1` to `asym4`): the peak
  is multiplied by 1 + (asym1 F1 + asym3 F3)/tan(theta) + (asym2 F1 + asym4 F3)/tan(2theta), with
  F1 = 2z exp(-z^2), F3 = (8z^3 - 12z) exp(-z^2) and z = (peak - 2theta)/FWHM.
- Howard's asymmetry by Simpson's rule, `profile: {howard: P}` in degrees: a sum of peaks at 2theta - P f^2 cot(2theta),
  f = 0 to 1, over `simpson` points (31; Howard used few). At 15 points and more it gives P = 0.0858(3) and 0.0859(3) for
  Jana's Y2O3 example, where Jana has 0.0859(3); 5 points give 0.0820.
- A phase can have Gaussian widths of its own in a pattern, `profile: {U: .., V: .., W: ..}` (time of flight:
  `sig0` to `sig2`, `gam0` to `gam2`), in place of the pattern's. They are refined as `PbSO4:W`.
- Fundamental parameters, in place of an empirical instrument function: `emission: CuKa` (five lines), `CuKa1`, or
  a list of `[wavelength in A, weight, width in mA]`, and `instrument: {radius: 217.5, slit: 0.1, divergence: 0.5,
  source: 12, sample: 15, slit_length: 12, soller_in: 2.5, soller_out: 2.5, mu: .., thickness: ..}` (mm, degrees and
  1/mm; only `radius` is required). `focus` is the width of the tube's focus as the sample sees it, and `tail`, `tail_left` and
  `tail_right` are the weak glow beside it: its brightness over that of the focus, and how far it goes on each side. `U`, `W`, `X` and `Y` then describe the sample alone, and `check` and `refine`
  print a crystallite size, lambda/(FWHM cos theta), and a strain, the FWHM of delta d/d (half the number Jana
  writes, which is FWHM/tan theta). Terms are refined as `instrument:divergence`. Constant wavelength only.
- Anisotropic strain broadening (Stephens, 1999) for a phase in a pattern: `strain: {st400: .., st220: ..}` with the
  terms of a quartic form in h k l, or in h k l m for a modulated phase (`st2002`). 1/d^2 is spread with a FWHM of
  0.01 sqrt(sum of st_HKL h^H k^K l^L). `strain: 0.2` starts from the isotropic tensor in which delta d/d has a FWHM
  of 0.2 %. `eta` is the Lorentzian share of the width. Refine `phase:st*` and `phase:eta`; terms that symmetry ties
  or forbids are held, and `check` and `refine` print the narrowest and widest reflections. Do not refine `Y`, or
  `U`, together with all the terms: the isotropic strain is among them. Constant wavelength and time of flight.
- Needles and plates: `width_axis: [0, 0, 1]` of a phase in a pattern makes `X` and `Y` the widths at right angles to this axis, and `XA` and
  `YA` those along it. In between, the size follows an ellipsoid. The symmetry has to leave the axis as it is.
- `abs_width: true` takes the absolute value where the squared width comes out negative, as Jana does; `zero` takes no width at all, as
  GSAS-II does.
- Time of flight: give the pattern `two_theta` (the bank's angle) and a `profile`. Position =
  zero + difC d + difA d^2 + difB/d (us). Back-to-back exponentials (`alpha0`, `alpha1`, `beta0`,
  `beta1`: alpha = alpha0 + alpha1/d, beta = beta0 + beta1/d^4) with a pseudo-Voigt of Gaussian
  variance sig0 + sig1 d^2 + sig2 d^4 and Lorentzian FWHM gam0 + gam1 d + gam2 d^2. Banks are
  patterns of one project. All of them share the cell, so refine difC on all banks but one. Patterns taken at
  other temperatures can have a cell of their own, `phases: {R: {cell: true}}` in the pattern (or six numbers to start
  from), which is refined as `name/R:a`; the atoms stay common.
- `extinction` for each phase and pattern (Sabine).
- `weight: 0.5` lets the points of a pattern count half as much beside those of the other patterns.
- The intensities of further wavelengths over the first are refined as `ratio` (with more than two `ratio2`, `ratio3`).
- Several wavelengths, zero, sample displacement, cylinder absorption, March-Dollase
  orientation, Chebyshev or point background, excluded regions, weight fractions.
- Background: `background_function: legendre` or `cosine` in place of `chebyshev`; `background_inverse: 0` adds a
  term in 1/x (parameter `bx`), for air scattering at small angles; `points` and polynomial can be used together.
  `linear`, `logarithmic` and `inverse` are straight lines between nodes at even steps of x, log x or 1/x; `b0`, `b1` .. are then the heights at
  the nodes.
- More under the peaks: `background_peaks: [[21.5, 900, 0, 4]]` are broad peaks with position, area, and the Gaussian and the Lorentzian
  FWHM (`peak0_x`, `peak0_area`, `peak0_G`, `peak0_L`), for glass or a polymer. `background_debye: [[50, 1.6, 0.05]]` are the terms
  a sin(QR)/(QR) exp(-U Q^2) of atoms that stay a distance R apart (`debye0_a`, `debye0_R`, `debye0_U`). `background_file: empty.xye`
  is a pattern measured without the sample, in `background_format` if it differs, times `background_scale` (`bscale`).
- `offset: [0.1, -0.05]` moves a capillary off the centre of the goniometer, in mm, to the side where 2theta grows and towards the source
  (`offset_x`, `offset_y`), with its `radius`. `Z` in `profile` is a Lorentzian width that does not change with the angle.
- Sample: `plate: transmission` or `reflection` with `mut`, the thickness times the absorption coefficient; `slit:
  variable` for a slit that keeps the illuminated length. For a phase in a pattern: `roughness: suortti` or `pitschke`
  with `rough1` and `rough2`; `texture: exponential` in place of March and Dollase's function; `random`, the share of
  crystallites that are not oriented.
- Electron powders (`radiation: electron`) with `thickness` of the crystallites in A for a phase: Blackman's
  two-beam factor. Without it the scattering is kinematical.
- Time of flight with thermal and epithermal neutrons (function 10 of FullProf): `wcross`, `tcross`, `zerot`, `difCt`, `difBt`,
  `alpha0t`, `alpha1t`, `beta0t` and `beta1t` in `profile`. Import from Jana reads them.
- `free` lists what to refine. Give a list of lists for a strategy; each stage adds to the ones
  before. Names are `zero`, `W`, `b0` for a pattern, `d1a/zero` when there are several,
  `PbSO4:a`, `PbSO4:Pb.x` and `PbSO4:scale` for a phase; `*` works, but in a time-of-flight pattern `b*` also
  frees `beta0` and `beta1`; write `b[0-9]*` for the background. Symmetry-related
  parameters follow. `aperiodic check` prints them all.
- Data are recognised by what stands in the file: columns, GSAS (STD, ESD, ALT, FXY and FXYE in CONST, SLOG and RALF
  binning), FullProf's free format, D1A/D2B and D1B, PANalytical `.xrdml`, Rigaku `.ras`, Bruker `.uxd`, `.raw` and
  `.brml`, what MIDAS integrated (`.zarr.zip`; `bank` counts the slices of the rings of each sum of images), the text files of Igor Pro that J-PARC's diffractometers
  write (`bank` counts their blocks of WAVES), and powder CIF. `format` names one if needed, `bank` chooses a scan. Bruker has not published the layout of
  `.brml` and version 4 of `.raw`; they follow what other readers found, and were not tried with real files. Not read:
  other GSAS binnings. The times of a time-of-flight file of GSAS (FXY, FXYE) are where its bins start; the middles are used. Points
  with 0 counts and an uncertainty of 0 were not measured and are left out.
- A project can do without `phases`. Its pattern then serves for the commands [before the structure is known](#a-powder-pattern-without-a-cell).

`polarization` is K in (1 + K cos^2 2theta), 1 for an unpolarised X-ray beam. GSAS-II's `Polariz.`
P corresponds to K = (1-P)/P.

### The keys of a powder project

At the top: `title`, `phases`, `patterns` and `refine` with `free`, `links`, `equations`, `parameters`, `bounds`, `cycles` and `tolerance`.

| key of a phase | meaning |
|---|---|
| `name` | without spaces; parameters start with it |
| `cell`, `symmetry`, `atoms`, `q`, `waves`, `commensurate`, `subsystems`, `grid`, `riding`, `rigid`, `restraints`, `bonds`, `tables` | as for a crystal. The cell is refined with `PbSO4:[abc]`, q with `PbSO4:q*` |
| `lebail` | `true` extracts the intensities instead of calculating them |
| `mmax`, `satellites` | the highest order of satellites, or the list of those that are calculated |
| `texture` | orientation of the crystallites, common to all patterns: see [Texture](#texture) |
| `laue`, `layers`, `stacking`, `thickness` | in place of symmetry and atoms: [layers stacked with faults](#crystals-with-stacking-faults) |

| key of a pattern | meaning |
|---|---|
| `name`, `file`, `format`, `bank` | the data; `format` is one of `auto`, `xy`, `gsas`, `steps`, `d1a`, `xrdml`, `ras`, `uxd`, `raw`, `brml`, `midas`, `igor`, `cif` |
| `radiation` | `xray`, `neutron` or `electron` |
| `wavelength`, `ratio` | in A, or several with the intensities of the others over the first |
| `emission`, `instrument` | fundamental parameters in place of an empirical profile |
| `two_theta` | the angle of the detector bank: makes it a time-of-flight pattern |
| `polarization` | K in (1 + K cos^2 2theta) |
| `profile` | constant wavelength `U V W X Y Z SHL`, `howard`, `asym1` to `asym4`; time of flight `difC difA difB`, `alpha0 alpha1 beta0 beta1 betaq`, `sig0 sig1 sig2 sigq`, `gam0 gam1 gam2`, and for thermal neutrons `wcross tcross zerot difCt difBt alpha0t alpha1t beta0t beta1t` |
| `zero`, `displacement`, `radius` | shift of the scale; displacement of the sample and radius of the goniometer in mm |
| `transparency` | 1/mu in mm of a flat sample in reflection, when it is thick: the rays come from below its surface on average, which shifts the lines by -sin(2theta) / (2 mu `radius`) |
| `offset` | of a capillary from the centre, two numbers in mm |
| `background` | the number of terms, or their values: `b0`, `b1` .. |
| `background_function`, `background_points`, `background_inverse` | the kind of polynomial, fixed points `[[x, y], ..]`, a term in 1/x |
| `background_peaks`, `background_debye` | broad peaks; scattering of short-range order |
| `background_file`, `background_format`, `background_scale` | a pattern measured without the sample |
| `difference` | a pattern without magnetic order that is taken off, so that only moments are refined, see [below](#the-magnetic-part-alone-a-difference) |
| `limits`, `exclude` | the range that is used, and `[[from, to], ..]` left out of it |
| `muR`, `plate`, `mut`, `slit` | absorption of a cylinder, a flat plate and its mu t, a variable slit |
| `weight` | of its points beside the other patterns |
| `orientation` | how the sample stood, for a texture: `azimuth`, `omega`, `chi`, `phi`, `follows` |
| `window` | how many widths a peak reaches: 40, time of flight 20 |
| `abs_width`, `simpson` | absolute value of a negative squared width, or `zero`; points of Howard's asymmetry |
| `gsas_shape` | `true`: time-of-flight peaks as GSAS-II calculates them, see below |
| `phases` | what a phase has of its own in this pattern |
| `lines`, `lines_free` | single lines, `[{x: 21.36, area: 830}, ..]`, and what was refined with them; `aperiodic lines` writes both |

| key of a phase in a pattern | meaning |
|---|---|
| `scale` | found from the data if left out |
| `X`, `Y`, `S` | widths by size and strain (`S`: the Gaussian one by size, time of flight) |
| `profile` | widths that replace those of the pattern |
| `width_axis`, `XA`, `YA` | the axis of needles or plates, and the widths along it |
| `strain`, `eta` | anisotropic strain and its Lorentzian share |
| `axis`, `r`, `texture`, `random` | preferred orientation about h k l; or `texture: {order: 6}`, harmonics of this pattern alone |
| `extinction` | Sabine's, time of flight |
| `roughness`, `rough1`, `rough2` | of the surface |
| `thickness` | of the crystallites in A, electrons |
| `cell` | a cell of its own in this pattern |

Two more terms for time of flight, as in Jana2020: `betaq` adds betaq/d^2 to beta, and `sigq` adds sigq/d to the Gaussian
variance. `sigd` adds sigd/d^2, which is GSAS-II's `sig-q`.

GSAS-II puts the rising edge of the Lorentzian part of a time-of-flight peak behind the peak instead of before it. Instrument
parameters that were calibrated with it are right only with the same shape: `gsas_shape: true`, which its import sets. For a
calibration of your own leave it out.

### A crystal beside the powder

Reflections of a single crystal can be refined together with powder patterns of the same phase. For a magnetic structure the two complete each other: the powder has nuclear and magnetic peaks on one scale and
says how large the moments are; the crystal has apart what overlaps in a powder and says where they point, even if only satellites were measured. The crystal is a block among the `patterns`:

```yaml
patterns:
  - {name: powder, file: powder.xye, radiation: neutron, wavelength: 2.4, background: 6}
  - name: crystal
    crystal: Fe                      # the phase
    radiation: neutron
    wavelength: 1.2
    data: {file: satellites.hkl, format: hklm}
    refine: {scale: 1.0, twin: {laws: [[[1, 0, 0], [0, -1, 0], [0, 0, 1]]], fractions: [0.5]}}
refine:
  free:
    - ["powder/b*", "*:scale"]
    - ["Fe:*.m*", "crystal/Fe:twin2"]
```

| key | meaning |
|---|---|
| `crystal` | name of its phase, which gives it the cell, the symmetry, the atoms and the moments |
| `data` | as in [the project of a crystal](#data-of-a-single-crystal), one set for each block; several blocks are several crystals |
| `refine` | what belongs to these data alone: `scale`, `extinction`, `twin`, `weights` and the like. `free` and `fix` belong to the whole project |
| `radiation`, `wavelength`, `name`, `weight` | as for a pattern; `weight` multiplies all its weights |

The parameters of the crystal are named `crystal/Fe:scale`, `crystal/Fe:extinction`, `crystal/Fe:twin2`. chi^2 is the sum over both sets of data, each point and each reflection with its own weight, so sigmas
that are too small in one of them give it too much say: compare the S of each, and correct the `weights` of the crystal or its `weight` first. The indices of the reflections do not depend on
the cell and q, which the powder alone determines. `refine` prints R1 and wR2 of the crystal, also by the order of the satellites, and writes its intensities to `NAME_crystal.hkl.txt`.

`magnetic --solve` takes such a project too: every arrangement is refined against both, the crystal with equal amounts of the domains that its order gives it (`--single-domain` if it
has one only). Often one arrangement is left of those that a powder alone allows.

### The magnetic part alone: a difference

Weak magnetic lines are easier to see, and do not depend on errors of the nuclear model, if a pattern without magnetic order is taken off the one with it. Give the second file as `difference`:

```yaml
patterns:
  - name: d
    file: 2K.xye
    difference: {file: 30K.xye}          # above the ordering temperature
    radiation: neutron
    wavelength: 2.4
    background: 6
    profile: {U: 0.05, V: -0.05, W: 0.1}
    phases:
      Fe: {scale: 0.0123}                # from the refinement of the nuclear lines
refine:
  free:
    - ["b*", "Fe:*.m*"]
```

| key of `difference` | meaning |
|---|---|
| `file`, `format`, `bank` | the pattern that is taken off, as for the first one |
| `times` | how many times it is taken, 1 if left out: the ratio of the counting times or monitors. `fit` takes the number with which the nuclear lines vanish best |
| `moved` | the relative change of the d-spacings from the second pattern to the first. Found from the nuclear lines if left out; `false` for none, or a number |
| `error` | the part of the nuclear intensity that does not repeat, 0.02 for 2 %. Found from the pattern if left out |

The model has the intensity of the moments and nothing else; moments, magnetic symmetry and k are given as always. What to know:

- **The scale has to be given**, in `phases` as above or by a link. Without nuclear lines the data hold only scale times moment squared. Refine the nuclear structure from the full pattern first,
  and take cell, atoms, `profile` and `scale` from there. The esds of the moments do not contain that of the scale: 2 % of the scale are 1 % of the moments.
- **The cells differ.** A crystal shrinks when it cools, and each nuclear line leaves a rise beside a fall. The second pattern is therefore moved by one relative change of all spacings before
  it is taken off. If the axes change by different amounts, a part of this stays.
- **Strong lines never repeat to better than a per cent or so**, far worse than their counts say. This error, and one of the positions, are found from the points where the difference is *below*
  its background - magnetic scattering of a beam without polarisation only adds - and are added to the esds. `refine` prints both, and how far off the strong nuclear lines are with and without them.
  Points of one line share such an error, so the esds of the parameters are still a little small.
- **Vibrations** grow with temperature and take intensity from nuclear lines at small d. With patterns far apart in temperature a positive remainder stays there: use one just above the ordering
  temperature, end the range with `limits` where no magnetic line is seen any more, or try `times: fit`.
- **The R factors** count the magnetic lines alone, without the background, so they are high for weak ones. Compare the misfit in esds with and without the moments, which is printed as well.
- Magnetic intensity on top of nuclear lines (k = 0) counts in full. If the nuclear lines would rather have another `times`, `refine` says so; for k = 0 that can be the magnetism itself.
- The phase cannot have `extinction`, and layers that are stacked with faults are not possible.

`find-k --profile` takes such a project too; so does `magnetic --solve`, which then holds the scale. The full pattern holds the same information and more, and has the last word: refine it as well, and compare.

### Drawings for publications

`refine --plot` draws a quick picture. `aperiodic plot` draws the refined project again, without refining it, as a journal wants it, or writes the same drawing for
another plotting program:

```
aperiodic plot job_refined.yaml -o fit.pdf fit.svg                          # .png, .tif and .eps too
aperiodic plot job_refined.yaml --difference both --magnify 40 1.5 --magnify 60 2.5 --text 14
aperiodic plot job_refined.yaml --write-style style.yaml                    # every key of the style, to be changed
aperiodic plot other_refined.yaml --style style.yaml -o other.pdf           # the same look for the next pattern
aperiodic plot job_refined.yaml -o fit.csv fit.agr fit.itx                  # a table, Grace, Igor Pro
```

The options cover what changes most often; the keys of the style file cover the rest, and those that are left out keep their usual values:

| key | meaning |
|---|---|
| `size`, `text`, `font`, `dpi` | width and height in inches, `[7, 5]`; letters in points, 10; name of an installed font; points per inch of the pictures that are not drawn as lines, 400 |
| `title`, `xlabel`, `ylabel` | texts; without labels, those of the axes |
| `axis` | `own`, as measured; `d`; or `Q` |
| `intensity` | `linear`, `sqrt` or `log`; the difference is that of the values drawn |
| `limits`, `heights` | the ends of the two axes |
| `magnify` | `[[40, 1.5], [60, 2.5]]`: the intensities, background and difference 1.5 times higher from 40 on, 2.5 times from 60 on |
| `difference` | `curve`, below the pattern; `weighted`, a panel with (observed - calculated)/sigma, whose square the refinement minimises; `both`; `none` |
| `background` | false leaves it out |
| `difference_at`, `ticks_at` | the height of the difference's zero and of the first row of reflections, in shares of the highest point, such as -0.1; by themselves they stand clear of each other |
| `row` | the distance between the rows of two phases, a share of the height, 0.04 |
| `legend`, `place` | what it names, `[observed, calculated, background, difference, phases]`, a phase by its name also, `[]` for none; and where it is: `upper right`, `upper left`, ... or `outside` |
| `labels`, `colors` | for `observed`, `calculated`, `background`, `difference` and every phase; labels may hold mathematics as `$\alpha$-LaB$_6$`, colours are names or `#1f77b4` |
| `symbol`, `symbol_size`, `symbol_width` | of the measured points: `+` `x` `o` `.` `s` `d` `^` `v`, and points |
| `line`, `tick`, `tick_length` | widths of the curves and of the marks of the reflections, and the length of these, in points |

The .csv holds the pattern as measured, without shifts and magnification, with sigma, (observed - calculated)/sigma and the places of each phase's reflections. The files for Grace and
Igor Pro hold the drawing itself, to be changed there. With several patterns each gets its own file, or `--pattern` chooses one.

### The whole refinement as one CIF

The CIF that `refine` writes holds the structure. Journals and databases ask for more, and `aperiodic publish` writes it: the structure
with its distances and angles, the formula and density, the R values, every reflection, the measured and calculated points and all
other parameters. It calculates the refined project again without refining it:

```
aperiodic publish job_refined.yaml                                          # writes job_refined_full.cif
aperiodic publish job_refined.yaml --write-information d1a.cif              # an empty form for what only you know
aperiodic publish job_refined.yaml --information d1a.cif sample.cif -o paper.cif
```

A powder of one phase and one pattern makes one block. With several there is a block for the refinement and one for each phase and each
pattern, which name each other by `_pd_block_id`, as the powder dictionary wants it; `import-cif --block` reads a phase again, and
`format: cif` with `bank` a pattern. A single crystal makes one block, with its reflections.

What the refinement cannot know, such as the temperature, the instrument, the sample and the authors, stands in **files of information**.
`--write-information` writes one with the usual questions: a CIF with a question mark for every answer. Fill in what you know and leave
the rest. Its blocks are:

| block | what it tells |
|---|---|
| `data_publication` | authors, title, journal |
| `data_phase`, `data_phase_NaCl` | of all phases (or of the crystal's structure), and of the one with this name |
| `data_pattern`, `data_pattern_d1a` | of all patterns, and of the one with this name |
| `data_crystal` | the crystal, its diffractometer and the measurement |

- Any item of the CIF dictionaries may be added. What the refinement tells itself is not replaced, and `publish` says so.
- Keep one file for each instrument and give it with every project measured there. Of several files the later one counts, and a block
  with a name counts more than that without. `information: [d1a.cif, sample.cif]` in the project spares the option.
- `_geom_bond_publ_flag` and `_geom_angle_publ_flag` say which distances and angles belong into the table of a publication: all, but those
  that a table in `data_phase` says `no` to. `. . no` in its first row and `S O1 yes` below keep only S-O1.
- `--tolerance` lists distances up to this much (0.4 Å) beyond the sum of the covalent radii.
- `publish` says when the temperature is missing, and when one cycle more would still shift a parameter.

For a crystal the CIF also tells:

- how much was measured: the number of reflections, their limits, and which part of the possible ones is there, up to the largest angle
  and up to sin(theta)/lambda = 0.6, by the Laue class and by the point group; Friedel pairs; R of equivalents;
- how it was refined: the R factors of all and of the strong reflections, the formula of the weights, extinction, Flack's parameter,
  whether hydrogens ride, twin laws and shares;
- F(000), absorption, and f' and f'' of each element.

These agree with SHELXL's own CIFs for 37 refinements from open archives, except where SHELXL had averaged differently. With extinction
SHELXL's R1 compares Fo corrected for it, and ours does not: it differs in the third decimal.

The project and the measured reflections are in the CIF too, so that anybody can repeat the refinement; `--without-files` leaves them
out. They come out again with

```
aperiodic unpack paper.cif                       # into a folder paper; -o names another one
aperiodic unpack from_shelxl.cif -o there        # also SHELXL's .res, .hkl and .fab
```

`unpack` never writes over a file that exists, nor outside of the folder.

The other parameters and what no dictionary has a name for stand under names that begin with `_aperiodic_`. A CIF is refused by nobody
for these.

### Patterns added up or subtracted

```bash
aperiodic combine run1.xye run2.xye run3.xye --outliers 6 -o all
aperiodic combine sample.xye empty.xye --times 1 -0.92 -o sample_less_can
aperiodic combine low.xye high.xye --average --monitors 1 3 --join -o joined
```

`combine` reads every kind of pattern that a project can, and writes 2theta or time of flight, intensity and esd. It prints what each pattern is of the
mean, and its S against the others: 1 if they differ by chance alone. If S is well above 1, the sample or the beam changed, and refining the
patterns together, each with its own scale, is better than adding them. `--monitors` holds how much beam or time each had, so that all points count for what
they are. A pattern on other points than the first is interpolated to them, with esds that keep the information the same. `--average --join`
puts patterns together that cover different ranges.

### What is wrong with a fit

A refinement ends with `look at this first:` if something in it is hardly right, and is silent otherwise. Among others it names

- **several atoms with a negative U together.** Then it is not the atoms, but something that makes all intensities fall off with the angle more slowly than calculated: absorption that is left out, a background that is too low at
  high angles. For a cylinder without `muR` it says which mu R would do it (Hewat 1979); calculate the true one with [`absorption`](#which-wavelength-absorption-and-dispersion);
- **a phase whose lines are broader or sharper than in the model**, if `X` and `Y` of the phase are held and one of them would lower Rwp by more than chance and by more than 0.5 % of itself. An impurity with the widths of the
  main phase is the usual case: free `CuO:Y`, say, or give it a `profile` of its own;
- an S above 3 or below 0.7, distances that are too short, occupancies above 1, moments that no ion has.

`aperiodic fit-check job.yaml` refines a project, of powders or of a crystal, and looks at what is
left. Nothing but a drawing, `job_check.png`, is written.

- **Are the esds of the data right?** The normal probability plot sets the sorted differences,
  in esds, against those of a normal distribution. If only chance is left, it is a line of slope 1
  through 0. A straight line that is steeper means esds that are too small; one that is straight in
  the middle and bends at the ends, a few bad data or a model that fails in places.
- **Where is the misfit?** chi^2 added up through the pattern climbs where the model fails. The
  parts that add most are listed with the reflections there that differ most. For a crystal the
  reflections are put in shells, by resolution and by intensity: a ratio Io / Ic that falls
  towards the strong ones is extinction, one that rises at the weak ones is a wrong background.
- **Is more than chance at work in a crystal?** The weights of SHELXL enlarge the esds until S is 1, so S does not say. Three numbers do. The *wR2 at best* is what
  the esds of the data alone allow; how many times larger wR2 is, is Henn's (2025) agreement factor gap: 1 if only chance is left, and in half of the 314 published data sets that he
  looked at 3.3 or more. The *share of the variance* that is not in the esds. And the *mean difference* with the number above the model, each against what
  chance gives: beyond 3 the intensities are too high or too low on the whole, as with a wrong background (Henn and others, 2026). A mean below the model with most reflections above it is the
  mark of esds that are too small, made up for by the weights (their second number is then far from 0; Henn, 2025): displacements then come out too large. Keep weak and negative intensities in the file, or these numbers mean nothing.
- **Which parameter would mend it?** For each one that is held, what it would become and by how much
  chi^2 would fall if it alone were freed, the others following. The fall is in units of the goodness
  of fit squared, so 9 is a change of 3 esds, and only those above that are listed. It is worked out
  from the slopes at the minimum and costs no refinement. The step is then made once: where chi^2
  does not fall as expected, the line says `too far for an estimate`, as for the asymmetry of peaks
  that starts near 0. `--try 5` refines with each of the first five.
- **Do the intensities of a crystal look right?** Wilson's plot gives the scale and the overall B from
  the contents of the cell alone. The mean |E^2 - 1| tells whether there is a centre of symmetry, and
  the mean |L| of Padilla and Yeates (2003) whether the crystal is a twin of nearly equal parts.
  Heavy atoms, atoms on special positions and pseudosymmetry shift both, so they are hints. `--wilson` stops
  there, before any refinement. Only main reflections count, and in a group without a centre only those
  that no operation maps on their opposite.
- **Does an atom come and go in steps?** A crenel is there or not. `--waves` refines the same model
  with a smooth wave of the occupancy in place of every crenel, compares both with the same weights,
  and writes the second as `job_check_waves.yaml`. An atom that is disordered along a channel often
  fits better so. Satellites of low order see little of the difference: without displacements, those of
  the first order are the same for a step and for its first harmonic, and a step half a period
  wide has no second harmonic either. The command says when that is so. Crenels with Legendre
  polynomials, in links or with several modulation vectors are left alone.

A parameter that lowers chi^2 is not for that reason right: an occupancy often makes up for a wrong
element, absorption or displacement, and a negative width for a shape that is wrong.

### Neutron data in barn

The scale of the Bragg reflections measures how much of the sample is in the beam, so a refined neutron powder pattern can be put on an absolute scale without a
standard. What lies between the reflections can then be compared with a calculation: the diffuse scattering of moments without order, or how much of a moment is ordered.

```bash
aperiodic cross-section job_refined.yaml                 # per cell
aperiodic cross-section job_refined.yaml --per Mn        # per Mn atom; or --per atom
```

The table `job_refined_barn.dat` has Q, the pattern, its esd, the calculated pattern and the background, all in barn per steradian. The formula is Paddison's (2025),
but for the scale of this program: constant wavelength and time of flight, with the absorption that the project has. As a check
the command prints what all nuclei would give by themselves, coherent and incoherent. At high Q the background of a sample without a container tends to it. If it is far above, there is
other scattering (hydrogen, container, air) to be measured and subtracted first.

The scale must be right for this. Occupancies, displacements, absorption and extinction shift it, and amorphous parts are not in it. With several phases the
whole pattern is given for each cell of one, the largest or `--phase`. Magnetic reflections alone cannot give it unless the moment is known.

### Several models against the same data

```bash
aperiodic rank models/*.yaml                              # as `magnetic --output models` or `distort` write them
aperiodic rank a.yaml b.yaml --data 2K.xye 10K.xye 30K.xye -o ranked
```

`rank` refines each project from its own start, several at a time, and prints one table for all. It writes the refined projects and `ranking.csv` to a folder.
With `--data` every model is refined against each of the files, one table for each. Powder models of the same files with different `limits` or `exclude` get the range that they have in common, or else
chi^2 could not be compared; `--own-range` leaves them as they are.

```
  model              Rwp        S  param.       chi^2  worse by
  b               0.1146    1.487      18      5303.8       0.0  the best
  a               0.1357    1.752       9      7389.0       6.1  worse
  c               0.2734    3.565      15     30519.8     586.9  much worse
the misfit goes up and down in runs: 2416 points tell as much as 127 independent ones, and a useless parameter takes 41.9 from chi^2
b fits best for its number of parameters
  against a, each of its 9 more parameters takes 5.5 times what a useless one would
  where a is worse than b: 29601.3-30949.4 us (32 %), 47778.5-49917.4 us (30 %)
```

- **More parameters always fit better.** The question is by how much. With independent points and right errors a useless parameter takes 1 from chi^2 on average. In a profile neighbouring points are
  wrong together, and S is above 1, so a useless one takes much more: S^2 t, where t is the number of points that say the same thing, found from the misfit itself.
- **`worse by`** is the difference in Schwarz's criterion chi^2 / (S^2 t) + p ln(n / t), with p parameters and n points. Below 2 the data do not tell the two models apart; 2 to 6 is weak evidence, 6 to 10 is good, and
  more than 10 is strong (Kass & Raftery 1995). No model needs to be a special case of another.
- A model that has not converged is shown but never chosen. Combinations of parameters that the data do not determine are not counted, and are named below the table. Values that no atom can have, such as a negative U, are listed below the table: a model that fits best with one is not right yet.
- **It weighs chance, and nothing else.** Free parameters also take up errors that all models share: a wrong peak shape, an impurity, absorption. So look where the models differ. If one or two short parts of the
  pattern decide, ask first what else could be there. A model with 1.5 and 4.7 Bohr magnetons on equal atoms is not made right by its chi^2.
- Crystals need the same list of reflections. Models of different symmetry merge them differently, so give all of them `merge: false` under `data`.

### A refinement in steps, and from Python

`free: [[..], [..]]` in a project frees parameters stage by stage. When more has to change between the refinements, or the same treatment is
wanted for several samples, write the steps into a file of their own and run `aperiodic steps start.yaml steps.yaml -o out`:

```yaml
- name: background
  free: ["*/b[0-9]*", "*:scale"]
- name: cell
  free: "PbSO4:[abc]"
- name: a cell of its own for the X-ray pattern
  copy: {patterns/xray/phases/PbSO4/cell: phases/PbSO4/cell}
  free: "xray/PbSO4:[abc]"
- name: range and widths
  set: {patterns/xray/limits: [16, 158.4], patterns/neutron/limits: [19, 153]}
  free: "*/W"
  save: step4.yaml
```

Each step begins with the values that the one before ended with. It may have:

| key | meaning |
|---|---|
| `name` | for the report |
| `copy` | `{to: from}`: gives one setting the present value of another |
| `set` | `{setting: value}` |
| `fix`, `free` | parameters no longer refined, and refined from now on, besides those of the project. A crystal refines all that is not fixed, except the occupancies of full sites; `free` names those too |
| `cycles` | at most so many, in place of those of the project |
| `save` | the project after this step, a file in the folder of the project |

A setting is named by the way to it through the project. A phase, pattern, atom or set of data goes by its name or label, or by its number from 1:
`phases/PbSO4/atoms/O1/U`, `patterns/2/limits`, `refine/cycles`. `steps` prints the R values after each step and writes in the end what `refine` does.

The same from a Python program, with the package installed by `pip`:

```python
from aperiodic.script import Job

job = Job.from_files("PBSO4.XRA", "INST_XRY.PRM", "PBSO4.CWN", "inst_d1a.prm", "PbSO4.cif",
                     output="pbso4.yaml", names=["xray", "neutron"])     # or Job("pbso4.yaml")
job["patterns/xray/limits"] = [16, 158.4]
job.free("PbSO4:[abc]")
result = job.refine()
print(result.Rwp, result.values["PbSO4:a"], result.esds["PbSO4:a"], job.figures())
job.write("out", plot=True)                    # the files of `refine -o out --plot`

p = job.pattern("xray")                        # p.x, p.observed, p.calculated, p.background, p.sigma
peaks = job.reflections("PbSO4", "xray")       # peaks["H"], ["d"], ["Io"], ["Ic"], ..
```

| of a `Job` | |
|---|---|
| `Job(file)`, `Job(dictionary, folder)`, `Job.from_files(..)` | a project; one from patterns, instrument files and CIFs as `import-gsas` takes them |
| `job[path]`, `del job[path]`, `job.doc` | its settings; all of them |
| `free(..)`, `fix(..)`, `refine(cycles)`, `calculate()` | least squares, or only the pattern or structure factors. The refined values go into the settings |
| `step(free=.., set=..)`, `run([..])` | steps as above |
| `figures()`, `pattern(name)`, `reflections(phase, pattern)`, `result`, `refinement` | what came out |
| `simulate(limits, step, peak=.., background=.., seed=..)` | patterns calculated on points of their own: `Job.from_files("inst_d1a.prm", "PbSO4.cif", output="sim.yaml").simulate((5, 120), 0.01, peak=10000)` |
| `save(file)`, `write(name, plot)` | the project alone; all files of a refinement |

A new `Job` for each sample, in a loop, treats many alike. For a series whose results are to be compared `series` is less work.

### Texture

March and Dollase's function (`axis`, `r`) is for one pattern of needles or plates. How the crystallites of a wire or a rolled
sheet lie is a distribution over all orientations, and it takes patterns of the sample from several directions. It is described by spherical
harmonics (Bunge, 1982):

```yaml
phases:
  - name: B2
    cell: [3.01, 3.01, 3.01, 90, 90, 90]
    symmetry: P m -3 m
    atoms: [..]
    texture: {symmetry: cylindrical, order: 8}
patterns:
  - {name: n_0, file: n_0.xye, orientation: {azimuth: 0}, ..}
  - {name: n_10, file: n_10.xye, orientation: {azimuth: 10}, ..}
refine: {free: ["*:scale", "*/b[0-9]*", "B2:odf*"]}
```

- `symmetry` is that of the sample: `cylindrical` for a wire or fibre along z, `mmm` for a rolled sheet with its normal along z, `2/m` with
  the axis along z, `none`. The symmetry of the crystal comes from the space group.
- `order` is the highest order of the harmonics, an even number. A higher order draws sharper features and needs more directions: `cylindrical` has a
  few terms, `none` soon has hundreds. The terms are refined as `B2:odf4_1` (order, and the number of the function of the crystal) and with other
  symmetries as `B2:odf4_1_2`, with the number of the function of the sample. The result stands under `terms`.
- Order 2 and the like, that the symmetry of the crystal does not allow, are not there: a cubic phase begins with order 4.
- `orientation` of a pattern says where its diffraction vector points in the sample, in degrees. With all of them at zero the sample's z points to
  azimuth 0, its x to azimuth 90 and its y along the beam. `phi` turns the sample about its z, then `chi` turns that about the beam towards azimuth 90,
  then `omega` turns everything about azimuth 90. `azimuth` is that of the slice of the detector, as `image-integrate` writes it for a slice.
  `follows: true` is for a reflection scan, in which the sample turns with theta. These angles are not refined.
- The scale of a phase in one pattern and its texture go together badly. If the parts of the phases are the same everywhere, tie them with
  `equations`, such as `"n_10/B19:scale": "{n_10/B2:scale} * share"`: the texture is then much better fixed.
- `texture: {order: 6}` under `phases` of a pattern is for this pattern alone, whatever way the sample stood: the intensities are right with it, the
  orientation of the sample is not asked for. It always counts as `cylindrical`, about the diffraction vector. Terms are `n_0/B2:po4_1`.

`check` and `refine` print the texture index J, the mean square of the distribution: 1 without texture. Then

```bash
aperiodic texture wire_refined.yaml --pole 1 1 0 --pole 1 0 0
aperiodic texture a_refined.yaml b_refined.yaml --order 6           # from patterns refined each with `po` terms
```

draws pole figures (how many of the planes h k l face each direction of the sample) and inverse pole figures (which planes face its axes), in multiples
of a sample without texture, and writes the numbers. In the second form the harmonics that each pattern had for itself are taken together: a texture
of the sample is fitted to them, and a project to go on with is written. That is a good start for the refinement of all together.

Densities below zero cannot be. They are printed if they occur, and mean that the order is too high for the directions that were measured, or too low for a sharp
texture. `positive: true` in the block of a texture holds them back in the refinement: each direction (every 10 degrees, for the planes with indices up to
2) in which the density is below zero counts as an observation of zero with an esd of 0.05, or the number given in place of `true`.

### A series of measurements

One sample at many temperatures, pressures or compositions is refined one measurement after the other, each from the
result of its neighbour. A file of its own says how:

```yaml
vary: T
unit: K
files: data/run_{}K.xye             # {} is the temperature; several names for several patterns, or {300: a.xye, 310: b.xye}
starts: {300: start300.yaml, 500: start500.yaml}       # or one project, for the lowest
distances: [[Ti, O]]
plot: ["*:a", "*:V", "*:Ti-O"]
```

```bash
aperiodic series temperatures.yaml
aperiodic series temperatures.yaml --table --plot "*:V"            # draw again without refining
```

- Each start is used at its own value; from there the series goes up to the next start, and from the lowest also down. Give a second start
  where a phase transition changes the model.
- If one does not converge or fits much worse than its neighbour, it is tried from the start as well (`retry: false` does not).
- `output` names the folder. It gets a project for every value, `series.csv` with everything refined, its esds, the volume, the weight fractions and
  the chosen `distances`, and the drawings of `plot`. For cells and distances the mean relative change per unit is printed, which for temperatures is
  the thermal expansion.
- `read: Temp (K)` in place of `{}` in the names: the files are `OH_*.fxye`, and the temperature is the number after these words at the head of each.
- `table: {file: loads.csv, value: Stress, name: File}` takes the numbers from a table with one line for each file, separated by commas,
  semicolons, tabs or spaces. `value` and `name` are the headings of the columns, or their numbers from 1; `name` is the first if left out. Files of the
  pattern in `files` that the table does not have are an error, so none is lost.
- In file names `m` or `-` is minus and `p` the decimal point: `run_m20`, `run_1p5`. `cycles` limits each refinement, `title` is any text.
- It works for single crystals too, and for [single lines](#a-powder-pattern-without-a-cell): a start without phases follows
  `line1.x`, `line1.area` and the others, which `fits` can then use.

Formulas of the results, and functions of what varies:

```yaml
formulas: {b/c: "CuCr2O4:b / CuCr2O4:c"}
fits:
  - {y: CuCr2O4:V, function: m*T + n}
  - {y: b/c, function: d + A*((Tc-T)/Tc)^beta if T < Tc else d, start: {Tc: 120}, range: [null, 250]}
```

- `formulas` take the columns of `series.csv`, with esds from the whole covariance matrix of each refinement. They are drawn, and written to
  `formulas.csv`.
- `fits` go through a column or a formula, weighted by its esds. Every name in `function` that is not a column is a parameter: the program lists the
  columns that it took. `start` gives starting values, and only those that are hard to guess are needed, such as the place of a transition;
  `range` limits the values used. Two fits with a parameter of the same name share it. They are drawn as lines and written to `fits.csv`.
- If chi^2 is larger than the degrees of freedom, the esds are multiplied by its square root, and the factor is printed.
- `aperiodic series temperatures.yaml --table` does formulas and fits again without refining. It needs `covariances.npz`, which the series leaves in
  its folder.

## Powders on area detectors

Rings on an image become a powder pattern in two steps: a sample with a known cell says where the detector is, then any image taken there can be integrated.

```bash
aperiodic image-calibrate LaB6.tif --sample LaB6 --wavelength 0.413 --distance 250 -o detector
aperiodic image-integrate detector.yaml sample.tif --limits 1 40 --polarization 0.99 -o patterns
aperiodic refine patterns.yaml               # after phases were added to the project that it writes
```

Images are TIFF, EDF (the ESRF's; the images of one file are added up), GE, mar345, flat Rigaku R-AXIS plates, grey PNG, and all that
[`integrate`](#from-detector-images-to-intensities) reads. If the file does not say how large the pixels are, give `--pixel`: 0.04 for the PNG
images of CheMin on Mars, with `--distance 18 --wavelength 1.78892`, and 0.062 for the TIFF images of a Pixirad. `--turned` mirrors or turns an image that was stored another way round.

### Where the detector is

`image-calibrate` finds the rings by itself, sees which lines of the sample they are, and refines the detector to them.

- One of wavelength and distance has to be known, from the file or from you; the other is refined. A rough `--distance` helps where the wavelength is known.
- Standards are `LaB6`, `Si`, `CeO2` and `Al2O3` with the cells of their certificates. Any other sample goes by `--cell` and `--group`.
- Always look at the picture and at the usual miss: a few tenths of a pixel are good. Above one pixel the program says that the rings do not fit.
- Where the image has rings of something else as well, points on one ring of the standard, `--ring x y x y ..` in mm, say which are meant, and `--shortest` leaves
  out lines that lie on the others. If the beam does not meet the image, or only pieces of rings are there, give `--centre` too.
- `--start` takes an earlier detector: a `.yaml` of this command, a `.poni` of pyFAI or an `.imctrl` of GSAS-II.
- `depth` is how far behind its surface the detector stops the rays, and `curve` how much farther out than they are it shows things. Free them only with
  many rings at wide angles and a small error; both go together with the distance.
- Several images of one sample at different `--distance` give the wavelength: a scale of the distances and the wavelength look alike in one image, but a
  detector moved by known steps tells them apart. It is found from a straight line through the images and, better, by refining all together with one error that
  all the distances share. The steps have to be right.

```bash
aperiodic image-calibrate Si_*.tif --sample "Si 640c" --distance 450 500 550 600 --free centre tilt wavelength --full
```

`detector.yaml` holds the result, and `detector.poni` the same for pyFAI:

```yaml
detector:
  wavelength: 0.413            # A
  distance: 250.31             # mm, along the beam to where it meets the detector
  centre: [98.299, 91.7]       # mm from the corner of the first pixel: along the rows, along the columns
  tilt: [3.0, -5.0]            # degrees: the turn away from square to the beam, about the rows and the columns
  pixel: [0.2, 0.2]            # mm
  size: [2048, 2048]           # pixels in a row, in a column
masks:
  - above: 60000
  - spot: [210, 180, 6]
```

`depth` and `curve` stand there too if they are not zero. pyFAI and GSAS-II give the distance at right angles to the detector, which is shorter if it is tilted; both are printed.

### Masks

Under `masks` of the detector, `- spot: [210, 180, 6]` and the like (a polygon as `[[x1, y1], [x2, y2], ..]`), or with
`--mask`, once for each.
 Places are in mm as above, angles in degrees; the azimuth runs from the rows (0) to the columns (90).

| mask | leaves out |
|---|---|
| `above 60000`, `below 0` | pixels with more or fewer counts |
| `box x1 y1 x2 y2`, `frame x1 y1 x2 y2` | what is inside, or outside, of a rectangle |
| `spot x y r` | a circle |
| `polygon x1 y1 x2 y2 x3 y3 ..` | what is inside |
| `ring 2theta width` | a ring |
| `arc 2theta width from to` | a part of one, between two azimuths |
| `sector from to` | everything between two azimuths |
| `image mask.tif` | pixels that are not zero in this image |
| `outliers 5` | pixels so many esds away from the median of their ring: grains, cosmic rays |

### Images added up, and pixels that are not alike

```bash
aperiodic image-combine sample_*.tif --outliers 8 --average -o sample
aperiodic image-response glass_*.tif --detector glass_*.yaml --mask "below 1" -o response
aperiodic image-integrate detector.yaml sample.tif --noise sample_noise.tif --response response.tif -o patterns
```

`image-combine` adds images, averages them, or subtracts them (`--times 1 -1`). With three or more, `--outliers` leaves out what one image has far from
the median, such as cosmic rays, and makes up for it from the others. Give `--monitors` if the images did not have the same beam. A second image holds
the variance of each pixel, for `--noise`, so that the esds stay those of the counts.

`image-response` finds how strongly each pixel answers (GSAS-II calls that a gain map), to divide by with `--response`. Measure a strong, evenly
scattering sample: glass is best. The sharp rings of a standard count for little, as a small error of the place matters there. The detector must
have moved between the images, by many pixels; from one place the pixels of a ring can be compared with each other only. Calibrate each place, and
give one detector file for each image. The command says how much of the differences chance explains, by the counts and by how well the images agree:
if that is most of it, dividing by the map makes patterns worse. Shadows of the beam stop come out as pixels that answer weakly, so mask them.

### Integration

`image-integrate` writes a pattern (2theta, intensity, esd) for each image, or for each of `--slices` of the azimuth, and one project with all of
them, `orientation` included, ready for `phases`. Intensities are the mean counts of the pixels.

- Pixels are divided among the points that they cover. The smaller angle that far and slanting pixels take in is corrected for unless `--no-solid-angle`.
- `--polarization` corrects for the beam, which matters on an area detector because the effect changes round the ring; the project then has
  `polarization: 0`. Without it the project takes the beam as unpolarised.
- `--dark`, `--background` (each with a scale) and `--flat` are subtracted first; the esds allow for it.
- `--response` then divides by what each pixel gives for the same radiation, and `--noise` takes the esds from an image of variances.
- `--sensor`, `--cylinder` and `--plate` correct for absorption in the detector, a capillary and a flat plate. Do not give `muR` or `mut` to the refinement as well.
- The esds are those of counting. `--gain` is for detectors whose counts are not photons, and `--spread` takes the scatter of the pixels
  instead, which includes the graininess of the sample. A detector that smears a photon over several pixels makes the esds too small, and
  neighbouring points alike.

During a measurement the patterns can be made as the images arrive:

```bash
aperiodic image-integrate detector.yaml run_12/ --watch --polarization 0.99 -o run_12_patterns
aperiodic image-integrate detector.yaml 'run_12/sample_*.tif' --watch 5 --idle 30 --polarization 0.99
```

- Every 2 seconds, or as many as follow `--watch`, the folder is looked through for new images (its subfolders are not). Names with `*` go in quotes. An image is
  taken when its size has stayed the same from one look to the next, and taken anew if it is written again. One that cannot be read is tried ten times and then named and left out.
- Images that are there at the start are integrated first, unless `--new` is given. The project is written after each round, so it can be used meanwhile.
- Ctrl-C ends it, as does *Stop* in the window, and `--idle` when no image came for so many minutes.
- PNG files that start with the name of the output are taken for its own drawings. In a folder, the `_data_` files of an Eiger are left to their master file.

### Strain of a loaded sample

```bash
aperiodic image-strain detector.yaml load_*.tif --spacings 2.078 1.800 1.273 --loads 0 235 446
aperiodic image-strain detector.yaml load_*.tif --cell 3.6 --group "F m -3 m" --reference load_0.tif
```

A sample under load has ellipses in place of rings. For each image and ring the strain in the plane of the detector is found, in millionths: `e11` along
the rows, `e22` along the columns, `e12` between them (the sample at right angles to the beam). `seen` is the mean spacing. S is the misfit over the noise of the points; esds are
multiplied by it, so grainy rings have large ones. `texture` is the scatter of the ring's intensity over its mean. With `--loads` a straight line goes through the strains, and its slope is
the inverse of a modulus.

- `--offset` is for a calibrant that was not where the sample was. Otherwise all spacings are off by the same part.
- Strains hang on `--spacings`: a wrong one adds the same to e11 and e22. `--reference` takes them from an image without load.
- Rings that are not seen, or over too little of the azimuth, are named and left out.

## Crystals with stacking faults

Clays, close-packed metals, diamond and many layered crystals are built of layers that are perfect in themselves but do not always follow each
other in the same way. Their powder patterns have sharp and smeared lines side by side, which no unit cell explains. Such a phase is
described by its kinds of layers and by how likely each follows the other:

```yaml
phases:
- name: carbon
  cell: [2.522, 2.522, 2.059, 90, 90, 120]     # c is normal to the layers, and as long as one layer is thick
  laue: -3m
  layers:
  - {name: A, centre: true, atoms: [{label: C1, element: C, x: [-0.333333, -0.166667, -0.125], U: 0.01}]}
  - {name: B, centre: true, atoms: [{label: C1, element: C, x: [0.333333, 0.166667, -0.125], U: 0.01}]}
  stacking:
  - {from: A, to: A, p: 0.7, shift: [0.666667, 0.333333, 1]}
  - {from: A, to: B, p: 0.3, shift: [0, 0, 1]}
  - {from: B, to: A, p: 0.3, shift: [0, 0, 1]}
  - {from: B, to: B, p: 0.7, shift: [-0.666667, -0.333333, 1]}
```

This is diamond with 30 % of faults: `A` always after `A` is diamond, `A` and `B` in turn lonsdaleite. The phase then goes into a
pattern as any other, beside ordinary ones, and `refine`, `simulate`, `series` and the window work with it.

### From a structure to layers

```bash
aperiodic stacking kaolinite.cif -o job.yaml --laue -1     # one layer A, always followed by itself
```

cuts the cell parallel to a and b where the gap between the atoms is widest. The layer scatters like the crystal as long as `A` follows `A`
with p = 1, which is worth checking first. Then add what the faults do: more steps, or a second kind of layer. For a pattern that was measured
replace the simulated one in `job.yaml`.

| key of the phase | meaning |
|---|---|
| `cell` | a, b and gamma of the layer; c is the distance of the layers, alpha and beta are 90. A crystal whose own c is inclined has it in the shifts |
| `laue` | the symmetry of the intensities, with c along the normal: `-1`, `2/m`, `mmm`, `4/m`, `4/mmm`, `-3`, `-3m`, `6/m` or `6/mmm`. It decides which cell parameters are free and which rods are calculated. If in doubt take the lower one: too high a class gives a wrong pattern, too low a one only takes longer |
| `layers` | the kinds. `atoms` with `label`, `element`, `x`, `U`, `occ`, `dispersion`; `centre: true` adds the atoms inverted through the origin; `like: A` in place of atoms makes another kind of the same layer |
| `stacking` | the steps: `from`, `to`, the probability `p` and the `shift` of the next layer in fractions of the cell, of which the last is nearly always 1. The probabilities of the steps from one layer add up to 1; steps that are left out don't occur |
| `thickness` | the number of layers in a column, 200. Few of them broaden the lines with l |

- Only the layer before decides on the next one. Where faults come in clusters, or two in a row are unlikely, make several kinds `like` the same layer
  and let the kinds remember: diamond with blocks of lonsdaleite has `A` and `B` in cubic surroundings, `C` like `A` and `D` like `B` in hexagonal ones.
- Two kinds of layers that are mirror images or shifted copies need each its own atoms, or `like` and other shifts.

### What is refined

| parameter | |
|---|---|
| `carbon:a`, `carbon:b`, `carbon:c`, `carbon:gamma` | those that the Laue class leaves free |
| `carbon:A>B.p` | the probability of a step; those that leave the same layer always add up to 1 |
| `carbon:A>B.dx`, `.dy`, `.dz` | its shift |
| `carbon:A.C1.x`, `.y`, `.z`, `.Uiso`, `.occ` | an atom of layer `A` |

Equations need braces around names with `>`: a stacking that has no hand is `"{K:B>B.p} = {K:A>A.p}"`.

- Begin with scale, background and width, then the cell and the shifts, and then the probabilities. A single probability
  is found from far away; shifts only from within some tenths of an A.
- Preferred orientation (`axis: [0, 0, 1]` and `r`) matters more for layered crystals than for others.
- U is one number for each atom. Moments, waves and textures by harmonics are left out, and so are density maps, distances and CIF files
  of such a phase; the ordinary phases beside it have them.
- The intensity along each rod is added up exactly, for perfect order too: with p = 1 the pattern is that of the ordinary crystal.

### To look at the faults

```bash
aperiodic stacking job.yaml --draw 40 --view 0 1                 # 40 layers stacked at random
aperiodic stacking job.yaml --sequence A A A B B B               # these layers
aperiodic stacking job.yaml --area 4 --zone 1 0                  # the electron diffraction of the plane of h00 and 00l
aperiodic stacking job.yaml --rod 1 0 --rod 2 0 --top 5          # the intensity along rods
aperiodic stacking job.yaml --vary 'A>A' 'B>B' --steps 10        # powder patterns from all faults to none
```

Each writes a picture beside the project, or where `-o` says, and rods and patterns also as columns of numbers. Reflections that stay sharp have
shifts that do not matter to them, such as h - k = 3n in close packings; the others are drawn out along l.

## Small angles

Intensity at small angles shows the size of particles, not their structure. The data are columns of Q (4 pi sin(theta) / lambda, 1/A), intensity
(1/cm, if volumes are to come out right) and esd; without a third column 3 % is taken. Q in 1/nm has to be divided by ten first.

### A model of particles

```yaml
title: alumina powder
file: alumina.dat
limits: [0.0002, 0.6]
errors: 2                    # multiplies the esds
wavelength: 1.2418           # for the dispersion corrections, if near an edge
substances:
  alumina: {formula: Al2O3, density: 3.99}     # g/cm^3
  water: {sld: 9.47}                           # or the scattering length density, 10^10 cm^-2
matrix: water                # what is around the particles; without it nothing
background: 0.12
components:
  large: {of: alumina, volume: 0.004, radius: 700, width: 0.35}
  small: {of: alumina, volume: 0.0002, radius: 75, width: 0.35}
  clumps: {type: porod, porod: 0.0001, power: 3.25, cutoff: 1300}
free: [background, "*:volume", "*:radius", "clumps:*"]
```

```bash
aperiodic small-angle alumina.yaml
```

prints the refined values and writes `alumina_fitted.yaml` with them, the curve of each component in `.txt`, and a picture.
The intensity is the sum of the components, times `scale`, plus `background`. `radiation` is `xray` or `neutron`. `slit` is half the length of a slit
in 1/A, for data that are smeared by it.

Particles have a `type`, which says how their radii (A) are distributed, by volume:

| `type` | values |
|---|---|
| `lognormal`, taken if none is given | ln of the radius is normal about ln `radius`, with the esd `width` (0.3); `smallest` is added to every radius (0) |
| `gaussian` | mean `radius`, esd `width` in A |
| `schulz` | the same for a gamma distribution |
| `ripening` | grains that grew at the cost of smaller ones (Lifshitz, Slyozov and Wagner), `radius` the critical one |
| `single` | one `radius` |

- `of` names their substance and `volume` is the part of the sample that they fill. Together with the contrast, which the program prints, it gives the intensity,
  so a wrong density is a wrong volume. For volumes near a half remember that the true contrast term is volume times (1 - volume).
- `shape` is `sphere`, `spheroid` (half axes radius, radius, `aspect` times radius), `cylinder` (`length` in A, or `aspect` times the diameter)
  or `shell`: a core of `core` times the radius, made of `core_of` or, without it, of the matrix, inside a shell of `of`.
- `packing` says how they stand to each other. `hard` spheres that fill the part `packed` and touch at two `contact` radii (Percus and Yevick);
  `sticky` ones attract each other as well, the more the smaller `stick` is; `shells` is the simple form 1 / (1 + packed F). Freeing `volume` and `packed`
  at once is right: the first comes from the intensity, the second from the shape of the curve, and they need not agree if the scale is not absolute.

Other components have no particles and no substance:

| `type` | values |
|---|---|
| `unified` | a level of Beaucage's fit: `guinier` and radius of gyration `gyration`, going over into a power law `porod` Q^-`power`, which ends at the radius `cutoff` of the next smaller level |
| `porod` | the power law alone |
| `peak` | `area` under a peak at `position` with `fwhm`; `lorentz` is its Lorentzian part (0) |

Values in `free` are named `component:value`, and `*` stands for any text. What a model does without, such as a `cutoff` or `smallest` that was not written, is
not freed by `*`, only by its full name. Volumes, radii and most others stay positive.

- Start with volumes and radii, then widths. A wide distribution of small particles and a power law can look alike.
- The program names pairs of values with a correlation above 0.98.
- A good fit does not say that the model is the only one: compare with `sizes`, below.

Several files and one model make a series, such as a dilution:

```bash
aperiodic small-angle silica.yaml s40.dat s30.dat s20.dat s10.dat --values 40 30 20 10 --by percent --line silica:volume -o dilution
```

Each fit starts from the one before. `dilution.txt` has all values, and `--line` draws a straight line through one of them.

### Sizes without a formula

```bash
aperiodic sizes alumina.dat --limits 0.001 0.1 --background 0.12 --errors 5 --formula Al2O3 --density 3.99
```

finds the volume in each of `--bins` classes of the diameter, and lists the tops of the distribution with their share. It also writes a model
with one lognormal component for each top, to go on with `small-angle`.

- `maxent` takes the smoothest distribution whose misfit equals the esds. Its answer hangs on the background and the esds: if the misfit cannot be reached, raise
  `--errors`; if peaks appear that look like noise, the esds are too small.
- `ipg` goes towards least squares without negative values and stops as soon as the misfit is that of the esds; `nnls` goes all the way, and gives a few sharp
  spikes. It shows where particles are, not how wide their distribution is.
- The esds of `--errors 1` are often too small for data of high counts, because the model of spheres is not exact.
- Particles larger than about 6 / Q of the first point are hardly seen; do not trust what is found there. The program does not warn of it.

### Patterns of small angles from images

Calibrate the detector with silver behenate, `--sample AgBe`, whose lines are the orders of 58.38 A; then integrate against Q:

```bash
aperiodic image-calibrate AgBe.tif --sample AgBe --wavelength 1.0332 --shortest 10 --mask "below 1"
aperiodic image-integrate detector.yaml glass.tif sample.tif --q 0.05 0.9 --log --bins 250 --transmission 0.82 0.66 \
    --polarization 0.99 -o patterns
aperiodic absolute standard.dat patterns_glass.dat patterns_sample.dat --limits 0.1 0.4
```

- At small angles the tilt of the detector cannot be told from its centre; it is best left out with `--free centre distance`.
- `--q` makes the bins in Q, `--log` of equal ratio. `--transmission` divides each image by the part of the beam that came through the sample, longer ways
  at higher angles allowed for. An empty holder given as `--background` is subtracted before that, so its `--background-scale` has to hold the transmission. The files are `.dat`,
  ready for `small-angle` and `sizes`.
- Mask the beam stop and its holder. Their shadow lowers the first points, and the esds do not show it.
- `absolute` compares a standard as measured, such as glassy carbon, with its certified curve, and multiplies the samples by the ratio. `--longer 8` is for samples
  that were exposed eight times as long as the standard.

## Reflectometry

A flat film reflects X-rays and neutrons at grazing angles. How much, against Q (4 pi sin(theta) / lambda, 1/A), shows the thickness, density and roughness of each
layer. The program knows only what comes back in the direction of the mirror, not what is scattered beside it.

### A model of layers

```yaml
title: a polymer film in water
data:
  heavy: {file: d2o.txt, background: 2.0e-6, resolution: 0.05}
  light: {file: h2o.txt, background: 5.0e-6, resolution: 0.05, swap: {d2o: h2o}}
substances:
  silicon: {formula: Si, density: 2.329}       # g/cm^3
  oxide: {formula: SiO2, density: 2.2}
  polymer: {sld: 1.0}                          # or the scattering length density, 10^-6 A^-2
  d2o: {formula: D2O, density: 1.107}
  h2o: {formula: H2O, density: 0.997}
layers:                                        # from the side of the beam to the substrate
- silicon
- {name: oxide, thickness: 10, roughness: 4}
- {name: polymer, thickness: 210, roughness: 4, solvent: d2o, share: 0.05}
- {name: d2o, roughness: 4}
free: ["polymer:*", oxide:thickness, d2o:roughness, "*:background"]
between: {"polymer:thickness": [150, 300]}
```

```bash
aperiodic reflectivity film.yaml
```

prints the refined values and writes `film_fitted.yaml` with them, a picture, and for each set of data the curve and the density against depth in `.txt`.
The model may stand for several sets of data at once, as above: the same film in two waters.

**Layers.** The first is what the beam comes through, the last the substrate; both have no end. Thicknesses and roughnesses are in A.

- `of` names the substance, if the layer is not called after it. `vacuum` is always known and stands for air.
- `roughness` is the rms width of the interface on the side of the *beam*. The first layer has none.
- `solvent` and `share` fill a part of the layer, between 0 and 1, with another substance.
- `{repeat: 30, layers: [...]}` is a multilayer. Its layers have one set of values, whatever the number of times.
- `interfaces: sliced` calculates the smooth profile itself, in thin steps. The usual way, `rough`, lowers the reflection of each interface by a factor (Nevot and Croce). It
  is faster, and wrong where a roughness is not much smaller than the layers beside it.

**Substances** have `formula` and `density`, or `sld` with an `absorption` that is not negative, or `neutron` and `xray` if one model has to fit both. The density of a thin film
is often below that of the crystal: free it as `name:density`.

**Data.** Each set has a name and these keys, all but `file` with a usual value:

| key | meaning |
|---|---|
| `file` | columns of Q, reflectivity, esd and width of Q; the ORSO files `.ort` and `.orb`; or a scan of an X-ray diffractometer |
| `set` | which one, by name or number, if the file has several |
| `across` | what the first column is: `q`, `q/nm`, `theta` or `2theta`; angles need the `wavelength` |
| `column` | `dq`, if the third column is the width of Q and there are no esds |
| `dq` | whether the widths in the file are `sigma` or `fwhm`, or `none` to forget them |
| `limits` | first and last Q that count |
| `range` | without a file: first Q, last Q and number of points to calculate |
| `errors`, `systematic` | multiplies the esds (1); part of the reflectivity that is added to them (0), such as 0.05 |
| `radiation` | `neutron` or `xray` (`neutron`) |
| `wavelength` | A |
| `swap` | `{d2o: h2o}` puts one substance in the place of another in this set |
| `scale`, `background`, `shift` | multiplies, is added, moves Q (1, 0, 0) |
| `resolution`, `divergence` | width of Q as part of Q, and of theta in degrees, both FWHM. The first stands in place of the widths in the file |
| `sample`, `beam` | length of the sample and height of the beam (FWHM), in the same unit, for a beam that is wider than what the sample shows at small angles |
| `spin`, `polarizer`, `analyzer` | see *Magnetic layers* |

**Free values** are named `layer:thickness`, `substance:density` or `data:scale`; `*` stands for any text, but does not free what the model does without.
`between` gives limits, and `same: {"top:roughness": "0.5 * base:roughness + 1"}` makes one value follow others.

- X-rays often count so well that a few strong points decide alone. Then give `systematic` (0.02 to 0.1), or `weights: log`, which counts the logarithm.
- The scale is found by itself if it is free and the model does not state it: raw counts will do.
- A thickness that is wrong by more than a fringe does not come right by itself. `fringes` below gives a start, or let `--search` look over the whole range of each free value first;
  without `between` that is half of a thickness to either side.
- `--fourth` draws R Q^4, in which the fringes at high Q are as large as those near the edge.
- Two profiles can give the same curve. The program names pairs of values with a correlation above 0.98; more contrasts or a second radiation decide between them.

Several files and one model with one set of data make a series:

```bash
aperiodic reflectivity film.yaml t0.dat t5.dat t10.dat --values 0 5 10 --by minutes --line film:thickness -o growth
```

Without files, `reflectivity` calculates what the model would give, with noise if `--noise 0.03` says so: a way to find out before an experiment whether it can tell two models apart.

### Magnetic layers

Neutrons see the magnetisation in the plane of the film. `magnetic` is its scattering length density in 10^-6 A^-2, and `angle` its direction in the plane, in degrees from the field.
The program prints it in kA/m and, for a substance with a formula, in Bohr magnetons for each formula.

```yaml
data:
  up: {file: up.dat, spin: "++", polarizer: 0.98, analyzer: 0.97}
  down: {file: down.dat, spin: "--", polarizer: 0.98, analyzer: 0.97}
  flip: {file: flip.dat, spin: "+-", polarizer: 0.98, analyzer: 0.97}
layers:
- {name: air, of: vacuum}
- {name: iron, thickness: 250, roughness: 6, magnetic: 5.0, angle: 20}
- {name: silicon, roughness: 5}
```

- `spin` is that before and after the sample, such as `"+-"`, or only that before it, `"+"`, if there is no analyzer. Without it the beam is not polarised.
- `polarizer` and `analyzer` are how well they work: 1 is perfect, 0 not at all.
- `++` and `--` see mostly the part of the magnetisation along the field, `+-` and `-+` only that across it. Without the latter a magnetisation that turns looks like a weaker one.
- An angle and its negative, in all layers at once, cannot be told apart.
- A field at the sample so strong that the two spins have a different energy outside of the film is not taken into account.

### Without a model of layers

```bash
aperiodic fringes film.dat --sld 4.1
```

finds the distances between interfaces from the period of the fringes, good to a few percent. `--sld` or `--critical` corrects for the refraction in the film. A film of several layers gives
their sums as well.

```bash
aperiodic stitch low.dat middle.dat high.dat --plateau 0.012 -o film.dat
```

puts scans with different slits or attenuators on one scale by the Q that they share. `length-density` prints the scattering length densities of a substance for neutrons and X-rays, with the critical Q.

## Pair distribution functions

G(r), the Fourier transform of a powder's total scattering, shows how often two atoms are at the distance r. It holds the diffuse scattering as well as the
Bragg peaks, and so the local structure, which may differ from the average one. It is a pattern like any other in a powder project, marked with `pairs`:

```yaml
phases:
- name: Ni
  cell: [3.52, 3.52, 3.52, 90, 90, 90]
  symmetry: F m -3 m
  atoms: [{label: Ni, element: Ni, x: [0, 0, 0], U: 0.005}]
patterns:
- pairs: true
  file: nickel.gr
  radiation: neutron         # or xray
  qmax: 27                   # 1/A, where the measurement ended
  qdamp: 0.03
  limits: [2, 20]            # A
  phases: {Ni: {delta2: 2.0}}
refine:
  free: ["Ni:scale", "Ni:a", "Ni:*.Uiso", "Ni:delta2", qdamp]
```

The file has the columns r, G(r) and perhaps its esd, or r, G, dr, dG as PDFgetX and PDFgetN write it. `refine` prints the same R values as for a powder
pattern; without esds every point weighs the same. Rexp and S then say nothing, and the esds of the parameters are only relative: neighbouring points of G(r) are not independent.

| of the pattern | |
|---|---|
| `qmax` | the end of the Fourier transform; it widens the peaks of G(r) and puts ripples beside them. Without it, the `qmax=` in the head of the file is taken, or none |
| `qmin` | where the measurement began (0) |
| `window` | how the Fourier transform ended, if not sharply: `lorch`, sin(x)/x with x = pi Q / qmax; or `fermi`, which falls to 0 at qmax within a few times `window_width` (0.5 1/A) |
| `magnetic` | what a neutron measurement holds of the moments, see below |
| `qdamp`, `qbroad` | the resolution in Q: G(r) fades as exp(-(qdamp r)^2 / 2), and its peaks widen by qbroad r. Determine them once with a standard, such as nickel |

| of a phase, under `phases` | |
|---|---|
| `scale` | 1 if G(r) is properly normalised and the sample is all of this phase |
| `delta1`, `delta2` | neighbours move together: the mean square width of a peak is multiplied with 1 - delta1 / r - delta2 / r^2. Refine one of them, delta2 at low and delta1 at high temperature |
| `sratio`, `rcut` | the same in another way: peaks nearer than `rcut` are narrower by the factor `sratio` |
| `diameter` | of particles that are spheres, in A: G(r) ends there |
| `cell` | `true`, or six numbers: a cell for this pattern alone, if there are several |

- Free the scale and the cell first, then U and `delta2`, then coordinates. `qdamp` and `diameter` both make G(r) fade: free only one.
- X-rays and neutrons, or a diffraction pattern of the same sample, are two entries of `patterns` with a `name`; all share the atoms.
- X-ray scattering is taken as proportional to the number of electrons at every Q. Dispersion is left out.
- With several phases the scales are turned into weights, as for other powders. This supposes that all of them scatter in the same G(r).
- A structure too large for few parameters is better described by its modes, below. `series` refines many temperatures, one after the other.
- A G(r) has no reflections: Le Bail fits, solution, maps and single lines need a diffraction pattern, and so do modulated atoms; modulated moments are possible.

`aperiodic simulate job.yaml --pairs --radiation neutron --qmax 25` calculates the G(r) of any ordinary structure.

### Magnetic pair distribution functions

Moments make their own pair distribution function, which shows how neighbouring ones are turned to each other, also where no long-range order is
left. A neutron G(r) holds it beside the nuclear one: if atoms of a phase have `ion` and `moment`, it is calculated and refined together with the rest.
`magnetic` of the pattern says what the data are:

| `magnetic` | |
|---|---|
| `true`, or left out | the whole G(r) of a neutron measurement, nuclear and magnetic |
| `false` | the nuclear part only |
| `only` | the magnetic part alone, d(r), smeared by the form factors: a difference of G(r), or of temperatures, or from `magnetic-pairs` |
| `normalised` | f(r), without the form factors: positive peaks for parallel moments, negative ones for antiparallel moments |

```yaml
patterns:
- {pairs: true, file: mno.gr, radiation: neutron, qmin: 0.5, qmax: 25, qdamp: 0.018, phases: {MnO: {xi: 15}}}
refine:
  free: ["MnO:scale", "MnO:*.M*", "MnO:xi", "MnO:*.Uiso"]
```

| of a phase, under `phases` | |
|---|---|
| `xi` | A: correlations that fade as exp(-r / xi). Left out, the order is a long-range one |
| `xi_axial`, `xi_axis` | another length along a direction of the cell, such as `xi_axis: [0, 0, 1]`: layers or chains; `xi` is then the length across it |
| `xi_side`, `xi_side_axis` | a third length, along a second direction; only what lies across `xi_axis` counts of it |
| `correlations` | no order at all, but neighbours that know of each other: `{3.14: -0.2, 4.44: 0.1}` gives m_i.m_j / mu^2 for all pairs at these distances. They are refined as `corr1`, `corr2`; the moments themselves are not used then |
| `mu_eff` | the effective moments, `{Mn2+: 5.92}`, with which each atom scatters alone. Without it the free ion's: g sqrt(S(S+1)), for rare earths g sqrt(J(J+1)) |
| `para` | how much of the single atoms' scattering is in the data (1). 0 for a difference of two temperatures between which only the order changes; may be refined |

- The moments, their modulations and U are those of the phase, as in any other pattern. A diffraction pattern of the same sample can stand beside it: its Bragg peaks
  hold the long-range order, G(r) also what is left of it nearby.
- The magnetic part is on the scale of the nuclear one, so the size of the moments comes out without another scale. All atoms of the magnetic cell have to be in the phase. With `only`
  or `normalised` the data have their own scale; then hold either `scale` or the moments.
- The magnetic cell is the phase's cell. For an order with a propagation vector use the larger cell, or a modulated phase, whose vector need not fit the lattice.
- A single crystal's direction cannot be told: moments turned together with the crystal give the same powder average. Moments parallel and across the bonds differ.
- Each pair of ions is folded with its own two form factors. Programs that fold all with one mean form factor differ by some percent if there are two kinds of ions.

`aperiodic simulate job.yaml --pairs --radiation neutron --magnetic only` calculates the curve of any magnetic structure.

```
aperiodic magnetic-pairs difference.xye --q --ion Mn2+ --difference --limits 0.4 7 --rmin 2.5
aperiodic magnetic-pairs 10K.xye --q --subtract 150K.xye --ion Mn2+ --limits 0.4 7
```

makes the curves from a magnetic intensity: `_d.gr` with d(r), and with `--ion` also `_f.gr` with f(r), and a picture. It prints the lines for a project that say
how the data were transformed. The intensity comes from polarised neutrons, or is the difference of two temperatures.

- For f(r) the intensity is divided by the squared form factor, and the scattering of the single atoms is taken away: as much as makes f(r) a straight line below
  `--rmin`, nearer than any two moments. Give `--scale` if it is known. In a difference of temperatures its amount says nothing about the scale, so
  the scale of f(r) is then free.
- End the data where the form factor is still well above the noise. d(r) needs no such division and is the safer one to refine; f(r) is the one to look at.
- `--smooth 1` takes away what changes slowly with Q, such as an imperfect subtraction, by a polynomial. It also takes what is real below that distance, and part of
  a strong signal beyond it: leave it out unless f(r) needs it.
- `--back` turns d(r), or f(r) with `--ion`, into the intensity I(Q).

### G(r) from the measured intensity

```
aperiodic total-scattering sample.xye --formula SrTiO3 --density 5.12 --wavelength 0.2114 \
    --container empty.xye --limits 0.6 24 --energy --polarization 0
```

makes `sample_total.gr`, ready for `file:` above, `sample_total.sq` with S(Q), and `sample_total.png` with every step. Several files on the line are
treated alike, such as those of a temperature series. Images come first through `image-integrate`, which also subtracts dark ones and masks pixels.

What it does: the container is taken away; the rest is the coherent scattering, that of each atom alone (with Compton scattering for X-rays, and the
incoherent cross-sections for neutrons), and a constant for fluorescence and stray light. The scale and the constant are those with which
G(r) lies on the line -4 pi rho r below `--rmin`, where no two atoms can be. Errors that change slowly with Q show at short distances
only, and are taken away as a polynomial in S(Q) until r = `--smooth`.

- Measure an X-ray pattern to 20 1/A or more: with Mo radiation, Ag radiation or at a synchrotron. Cu radiation ends at 8 1/A.
- Look at the picture. F(Q) has to go around zero to the end, and G(r) has to lie on its line before the first peak. `NOT GOOD` is printed if it misses the line by
  more than 15 % of the highest peak; the command then ends with an error, but writes the files.
- `--density` is that of the crystal, not of the powder. Without it the density comes from G(r) too; the shape is then as good, but the scale less certain.
- The container needs the same exposure or `--container-scale`, which also holds that the sample lets less of it through. `--container-scale fit`
  works only for a container that scatters much.
- `--energy` for flat panels with a scintillator, which weigh a photon by its energy. `--accepts` for detectors with energy
  resolution, or an analyser crystal, that reject part of the Compton scattering.
- `--polarization 0` for patterns that are already corrected, as by `image-integrate --polarization`, or 0.5 for a tube.
- Data that an instrument's own programs have normalised go in with `--data S`, `S-1`, `F` or `barn`, and `--q`: only the Fourier transform is left to do. Raw
  time-of-flight data have to be reduced at the instrument first.
- The esds in the `.gr` file come from those of the intensity. They hold the noise, not the ripples that the end of the data at Qmax makes; `--window lorch` damps
  these and makes the peaks wider. For a refinement leave the window out, for the refinement knows Qmax.
- Not corrected: multiple scattering, and the angles at which the beam goes through the sensor of a flat panel. The latter
  can cost a fifth of the scale if the panel is near; fit the scale in the refinement then.

## Large disordered models

Reverse Monte Carlo takes the average structure many cells large and moves single atoms at random. Moves that bring the calculated G(r), F(Q) and Bragg peaks
nearer to the measured ones stay, the others mostly not. What comes out is one possible picture of the disorder, with thousands of
atoms, each on its own place. The Bragg peaks hold the average structure in place while G(r) and F(Q) decide on the neighbours.

```yaml
structure: job_refined.yaml       # of a powder pattern, for its Bragg peaks; or any project or CIF
box: [6, 6, 6]                    # cells
data:
- {kind: G, file: sample.gr, sigma: 0.02}
- {kind: F, file: sample.fq, sigma: 0.02, scale: [0.8, 1.2]}
- {kind: Bragg}
moves: {S: 0.05, F: 0.1}          # the largest step, A
closest: {S-S: 4, F-F: 2}         # A
bonds: {S-F: [1.37, 1.74]}        # A
tries: 200
```

```bash
aperiodic rmc job.yaml -o box --copies 4
aperiodic rmc job.yaml -o box --copies 4 --start box.rmc6f box_2.rmc6f box_3.rmc6f box_4.rmc6f      # go on
```

It prints chi^2 on the way, then how well the data fit, the bonds and angles with their spread, by how much groups such as octahedra have turned, and
the atoms folded back into one cell. The spread of a bond over the box is its real one; the folded atoms show what the average structure makes of it.

| file | |
|---|---|
| `box.rmc6f`, `box_2.rmc6f` | the atoms of each copy, as RMCProfile writes them; `--start` reads them |
| `box.cif`, `box_cell.cif` | the first copy as a crystal without symmetry, and all its atoms in one cell |
| `box.png`, `box_distances.png` | the fits; the pairs of elements, bonds and angles |
| `box_partials.txt`, `box_<data>.txt` | g(r) of each pair of elements; the curves |

### The keys of a box

| | |
|---|---|
| `structure`, `phase` | the average structure; its phase, if the project has several |
| `box` | the number of cells along a, b and c. Distances are counted up to half the smallest width of the box; `reach` sets less |
| `step` | of the distances that are counted, 0.02 A |
| `data` | what is compared, below |
| `moves` | the largest step of each element in A. Elements that are not listed stay. About half of the moves should be kept |
| `closest` | the least distance of each pair of elements |
| `bonds` | the least and greatest length of a bond, `A-B: [low, high]`. All pairs that are so far apart in the average structure stay bonded |
| `stretch`, `angles` | instead of strict limits potentials, in eV: `Ga-O: {length: 1.81, strength: 2}` is a Morse potential of this depth, whose `steepness` is 2.55 1/A, for the pairs `within` 1.3 times the length; `O-Ga-O: {angle: 109.5, strength: 2}` is half the strength times the square of the change of the cosine |
| `temperature` | of the potentials, 300 K |
| `molecules` | move as a whole: `bonds: {S-F: 1.6}` joins all atoms nearer than this, `shift` and `turn` are the largest steps in A and degrees; `spread: {S: 0.02, F: 0.03}` is the U of the vibrations inside the molecules, which the box does not show |
| `swap` | `{between: [Au, Cu], share: 0.2}`: a fifth of the moves let two atoms of these elements change places. Shared places of the average structure are filled at random to begin with |
| `tries` | moves for each atom or molecule, 200 |
| `copies`, `seed` | independent boxes from the same start; the start of the random numbers |
| `start` | boxes to go on from, as `--start` |

| of an entry of `data` | |
|---|---|
| `kind` | `G`: Keen's G(r), in barn; `D`: the G(r) of PDFgetX and of the section above; `F`: F(Q), in barn; `S`: S(Q) - 1; `Bragg`: the refined pattern itself, with its own background, profile and scale |
| `file` | columns x, y; lines of text before them do not matter |
| `radiation` | `neutron` or `xray` |
| `sigma` | of each point, 2 % of the largest value by default; for `Bragg` a factor on the esds of the pattern. It says how much this set counts |
| `scale` | a number, or the least and greatest value between which it is fitted |
| `limits` | the first and last x |
| `qmax`, `qdamp` | of a G(r) that shows the ripples of its Fourier transform. Leave `qmax` out if the file is smooth below the first peak, as RMCProfile's are: the bonds become too wide otherwise |
| `pattern` | the number of the powder pattern in the project, 1 by default |
| `name` | in the output |

- Refine the average structure first, with U of all atoms. In the box the atoms begin on their mean places, and the disorder grows until the data are met.
- F(Q) sees no further than the box: the measured one is convoluted with the transform of the sphere of this size, as the calculated one is.
- The sigmas of the sets are not their errors but a choice. If one curve fits well at the expense of the others, raise its sigma. Scales that end at their
  limits, or that differ much between G(r) and F(Q) of the same measurement, show wrong units or a wrong normalisation.
- Repeat with `--copies` and see what stays the same: bonds, angles and partial g(r) do, single atoms do not. Without limits, bonds
  that the data do not resolve fall apart; with narrow limits their spread is that of the limits.
- Bonds and angles that nobody asked for are worth a look in `box_distances.png`: atoms pushed against `closest` or the ends of `bonds` pile up there.
- X-ray G(r) is taken as if each element scattered with its number of electrons; S(Q) and F(Q) use the form factors at each Q.
- Moments, modulated structures and the resolution of F(Q) are left out.

## Diffuse scattering of single crystals

Between the Bragg peaks a crystal scatters where neighbours do something together that the average structure does not show: an atom that prefers certain
neighbours, two atoms that move together, moments that are turned to each other without long-range order. Two commands deal with a map of this
intensity on a regular grid of h, k and l.

```bash
aperiodic delta-pdf map.h5 job_refined.yaml            # the pair function of the map, without a model
aperiodic diffuse pairs.yaml                           # refine the correlations; writes pairs_refined.yaml
aperiodic diffuse pairs.yaml --calculate model.npz --to 6 6 4 --step 0.1
```

The three-dimensional difference pair distribution function (3D-ΔPDF, Weber & Simonov, Z. Krist. 227 (2012) 238) is the Fourier transform of the diffuse
scattering alone. Around each vector between two atoms it says how their pair differs from the average structure:

- one positive peak: scatterers of the same sign are found together more often than at random; one negative peak: less often;
- a positive peak in a negative ring: the two atoms move together; a negative one in a positive ring: against each other;
- positive on one side and negative on the other: the distance differs from the average one;
- nothing: the two know nothing of each other. How far the peaks go is how far the order goes.

Neutrons see the moments too. Peaks where these are parallel are positive, where antiparallel negative (3D-mΔPDF, Roth et al., IUCrJ 5 (2018) 410); without an
unpolarised map above the order, or polarised neutrons, they lie on top of the nuclear ones.

`delta-pdf` averages the map over the Laue group, cuts out what lies nearer than `--bragg` to whole h, k and l, fills these holes from round them, transforms, and lists the strongest
maxima and minima with the atoms that have this vector. It writes the whole function as `.xsf` for VESTA (the origin is in the middle) and `.npz`, and a picture.

### Refining pairs

```yaml
structure: job_refined.yaml         # the average structure: a project or a CIF
data:
- {file: map.h5, bragg: 0.12, background: 2}
pairs:
- {from: Cu, to: Cu, vector: [1, 0, 0], correlation: true, shift: true}       # Cu shares its place with Mn
- {from: Cu, to: O, vector: [0.5, 0.5, 0.5], together: true}
```

or, for all pairs up to a distance:

```yaml
neighbours: {within: 4.5, correlation: true, together: same}
```

| | |
|---|---|
| `structure`, `phase` | the average structure, with occupancies and U of all atoms; its phase, if the project has several |
| `radiation`, `wavelength` | if they differ from those of the structure; also for each entry of `data` |
| `moments` | `{Mn2+: 5.9}`, the size of the moment in Bohr magnetons, for neutrons; that of the free ion if it is not given |
| `data` | the maps, below. Several are refined together |
| `pairs` | what is refined, below |
| `neighbours` | `within` a distance in A all pairs that are not in `pairs`, with `correlation`, `shift`, `together` and `spins` where they make sense |
| `fix` | names of parameters that are held; `*` stands for anything, as in `"*.shift[Cu-Mn].x"` |
| `cycles` | at most, 40 |

| of an entry of `pairs` | |
|---|---|
| `from`, `to`, `vector` | the labels of two atoms and the vector from the first to the second, in units of the cell. Atoms on the same place belong to the pair. The space group makes all equivalent pairs: list one |
| `correlation` | of the occupancies, from -1 to 1: 0 at random. For places with more than two kinds of atoms one for each independent combination, `{Cu-Cu: 0.1}` |
| `shift` | what is added to the vector for each combination of atoms, `{Cu-Cu: [-0.01, 0, 0]}`, in units of the cell |
| `together` | the mean product of the two displacements in A^2: `same` in all directions, or `tensor` with the six components in the order of U. Equal to U if the atoms move as one, negative if against each other |
| `spins` | the mean product of the two moments beyond that of the ordered ones: `same` for their scalar product, in squared Bohr magnetons, or `tensor` for the products of the components along a, b and c |

A value of `true` starts at zero (`together` and `spins` then are `same`); a number is the start.

| of an entry of `data` | |
|---|---|
| `file` | HDF5 as Yell has it (`data`, `lower_limits`, `step_sizes`) or NeXus (`signal`, `axes`, `..._errors`); `.npz` with `h`, `k`, `l`, `data` and `sigma`; or columns h k l I (sigma). What was not measured is NaN |
| `sigma` | of each point, if the file has none. Without any errors all points weigh alike, and esds come from the misfit |
| `bragg` | the radius that is left out round whole h, k, l: one number or three; 0.1. 0 leaves out nothing |
| `qmin`, `qmax` | 1/A |
| `background` | the number of terms in even powers of Q, 1 (a constant); 0 for none |
| `average`, `friedel` | `false`: do not average over the Laue group; not over h k l and -h -k -l |
| `radiation`, `wavelength`, `name` | of this map |

What comes out: every parameter with its esd; how often each combination of atoms is there, against chance, and its mean distance; `pairs_refined.yaml` to go on from;
the calculated map; the pair functions of the data, the model and the difference, on absolute scale, with a list of what is left; and a picture of all six.

- Refine the average structure from the Bragg peaks first. Only the pairs are refined here, not U and occupancies.
- Begin with `delta-pdf` and put in the pairs that have peaks. Then look at what is left in the difference, and add those.
- Between two places that are always filled the shifts of all combinations cancel, weighted by how often they are there. So one of them follows from the others, and
  the parameter `shift[..]` counts from the mean over a random arrangement. The distances that are printed are the final ones.
- With one radiation, the shifts of the combinations at one vector are hard to tell apart: hold some, or refine maps of X-rays and neutrons together.
- `WARNING .. less than never` says that a joint probability is below zero: a correlation goes too far, or intensity of another origin is taken for it.
- The intensity must be corrected for the background, polarization and absorption, and laid on a grid; Aperiodic does not make the map from images.
- Not for modulated structures: use a larger cell. Left out are thermal diffuse scattering as phonons give it (it is described by `together`), and anharmonic motion.

## A distorted structure as symmetry modes

Below a transition most atoms move a little, and most coordinates become free, but often only one or two patterns of shifts are behind it. Each such mode belongs to
one representation of the parent's group. A structure has as many modes as free coordinates, so nothing is lost by refining the modes
instead, and one sees which of them matter.

```bash
aperiodic modes job.yaml cubic.cif                 # the amplitudes
aperiodic modes job.yaml cubic.cif -o modes.yaml   # refine them in place of the coordinates
```

- The first file is the distorted structure, a project or a CIF, the second its parent. All atoms have to be in both. The cell in the axes of the parent is found by
  itself, as the one with the smallest shifts; `--axes a+b,b-a,2c --origin 1/2,1/2,0` says it, and so do the comments of a CIF from ISODISTORT.
- The amplitude is the root of the sum of the squared shifts of all atoms in the primitive cell of the distorted structure, in A, as ISODISTORT and AMPLIMODES give it.
  Its sign is a matter of definition and can differ from theirs. If a representation has several modes of the same atoms, they are orthogonal, but
  other programs can choose them turned among each other.
- `-o` writes the amplitudes as `parameters` and the coordinates as `equations`. `--irreps R4+ M3+` keeps only the modes of these representations. Fixing single
  amplitudes at zero, one after the other, shows whether the data need them.
- The names are those of the [representations](#standard-names-of-the-representations). Without a table modes are called by their k and a number.
- The strain of the cell follows the amplitudes: the tensor that takes the parent's cell to the distorted one, its principal values, and how much of it
  keeps the parent's symmetry (a change of volume, say) and how much breaks it.
- Order of atoms on their sites is not taken apart.

## Dynamical electron diffraction

```
aperiodic import-pets data.cif_pets start.yaml            # then `solve start.yaml`
aperiodic import-pets data.cif_pets dyn.yaml --model solved.yaml
aperiodic thickness dyn.yaml --to 2000 -o best.yaml       # wR2 against thickness
aperiodic hand best.yaml -o other.yaml                    # the two hands of the structure
aperiodic refine best.yaml
```

For precession and continuous-rotation data, reduced frame by frame. Electrons scatter so strongly that an
intensity depends on the thickness and on all other beams, and not on |F|^2 alone. Each frame is calculated with Bloch waves,
averaged over the movement of the beam or crystal and over the thickness:

```yaml
radiation: electron
wavelength: 0.0251
data: {file: data.hkl, format: hkl}      # h k l I sigma frame; nothing is averaged
dynamical:
  orientation: [[..], [..], [..]]        # a*, b*, c* as columns, 1/A
  frames: {1: [u, v, w, angle], ..}      # zone axis, and the angle to either side of it
  geometry: rotation                     # or precession
  shape: plate                           # or wedge, cylinder: how the thickness is distributed
  resolution: 1.6                        # beams up to this |g|, 1/A
  excitation: 0.01                       # and this excitation error, 1/A, the least during the frame
  steps: 64                              # orientations in a frame
  satellites: 1                          # of a modulated crystal: beams up to this order (as in the data if left out)
  bethe: [0.3, 0.05]                     # optional: weak beams through Bethe potentials (or true)
  absorption: true                       # optional: by thermal diffuse scattering (or a factor)
  rsg: 0.66                              # leaves out reflections too far from the Bragg condition
  dsg: 0.0                               # the same, by an excitation error in 1/A
  omega: 0                               # rotation: angle from x to the axis the crystal turns about, degrees
  tilt: 1                                # a tilted plate is thicker along the beam; 0: it is not
refine:
  thickness: 400
  frame_scales: {1: 1.0}
  frame_turns: {}                        # refines the orientation of every frame; or {3: [0.02, -0.01], ..}, degrees
  mosaicity: 0.03                        # the spread of the blocks of the crystal, degrees
  twin: {laws: [..], fractions: [0.4]}
```

The structure, the thickness and a scale for each frame are refined with analytic derivatives; `fix`, `links`, restraints,
riding hydrogens and rigid bodies work as elsewhere. Start from the best `thickness`, since there are false minima.
Both hands of a chiral structure should be refined and compared.

- `frame_turns` turns each frame about two axes across the beam; `frame_turns` and `mosaicity` are refined only if they are
  given. `fix: ["turn12*"]` holds a frame. Refine them last, from a good thickness.
- A modulated crystal has q and superspace operations as elsewhere, and data as `format: hklm`; its satellites are beams
  like the others. `import-pets` reads satellites too. Commensurate and composite crystals work as well.
- `bethe` calculates only the beams that are strongly excited; weaker ones correct the potential, and the weakest are left
  out. For slottaite this takes 8 s in place of 20 for one calculation. A third number is the limit for measured beams.
- `absorption` follows from the U of the atoms. A modulated atom counts with its mean U, and the atoms are taken to vibrate
  independently. The factor is given and not refined.
- The moments of a magnetic structure act through their vector potential alone.
- The domains of a twin are taken to lie beside each other, so that their intensities add up. Where their lattices are
  separate, a spot of the second domain has fractional indices in the cell of the first.

Time grows with the cube of the number of beams.

Abiraterone acetate (79 frames, 4781 reflections, 196 parameters) takes about 40 s for a cycle on four cores; slottaite,
with 23959 reflections, about two minutes.

Checked in the test suite against the formula for two beams, a multislice calculation in real space (which fixes the
signs of the phases) and finite differences; modulated, commensurate and composite crystals against their supercells calculated
as ordinary ones; absorption and magnetic moments against independent calculations; a domain against the crystal turned;
turns and mosaicity by recovering those of simulated data. Twins whose domains share one lattice were calculated with
Jana2020 too: the intensities differ by R 0.6 and 0.75 %, as much as without a twin (0.7 %). For absorption, magnetic
and modulated crystals, turns and mosaicity there is no measured example here to compare with Jana. In abiraterone, turning the frames
lowers R of the observed reflections from 10.6 to 9.8 % and wR2 from 22.4 to 20.4 %, by 0.06 degrees in the median and
less than 0.2 for all but the last frame. That one fits badly in any case (R1 0.6) and turns by 0.8, which should not be
believed. The mosaicity goes to zero. Against the examples of the Jana2020 cookbook, whose files
are not in the repository, R of the observed reflections in per cent ("refined further" was done before the beams were
chosen by their least excitation error, as they are now):

| Example | Jana | Aperiodic |
|---|---|---|
| Abiraterone acetate, start of the refinement (step 4), as given | 23.93 | 23.76 |
| the same, inverted structure | 20.8 | 20.69 |
| step 6, as given | 10.65 | 10.63 |
| step 6, refined further | 10.65 | 10.58 |
| step 7, as given | 15.92 | 15.87 |
| Slottaite, a wedge, as given, with its Bethe potentials | 6.76 | 6.48 |
| the same, refined further, without Bethe potentials | 6.76 | 7.12 |
| L-tyrosine without hydrogen, every second frame, refined | 11.37 | 10.21 |

For tyrosine the hand is found as well (R1 0.218 against 0.244 before refinement). `solve` finds slottaite and tyrosine from
these data.

## Before the structure is known

### From detector images to intensities

```bash
aperiodic integrate frames/ -o crystal              # crystal.raw.hkl, crystal.yaml, crystal.png
aperiodic scale crystal.yaml                        # scaled and corrected for absorption
aperiodic solve crystal_scaled.yaml --contents "C4 S4 N8 H16"
```

`integrate` reads the images of one crystal, given as files or as a folder, and does everything in one run: it tells the scans apart, looks for spots,
finds the cell, up to three modulation vectors and the orientation, refines them with the position of the detector, and adds up
the counts of every reflection, satellites too, above the background around it.

The spots that were found also tell how the crystal turned a little, or moved the spots, in the course of each scan; the predictions follow that.
A spot is taken to be visible over the longer a turn the farther it is from the beam, as for a crystal made of blocks. Its intensity is the scale of the mean spot
of its region that fits it best; a very strong one is added up instead. Where spots touch, all of them are fitted together.

```
$ aperiodic integrate mo_18MPC001*.sfrm -o thiourea
mo_18MPC001_rampT250K_29_0001.sfrm: 100 images of 1 degrees, 1553 spots
...
cell 5.4698 7.5564 8.5499 90.0000 90.0000 90.0000, centring P
q1 = 0 0 0.11267   (satellites to order 1)
75.9 % of the spots are indexed; the strong ones are predicted to 0.11 and 0.09 pixels and 0.12 images
44735 reflections to d = 0.677 A; 283 left out, overloaded or not wholly on usable pixels
order   measured   different   I > 3 sigma   mean I / sigma
    0      14881        4476        51.6 %           12.8
    1      29854        8956        36.0 %            3.7
```

| files | tried with |
|---|---|
| Bruker `.sfrm`, formats 86 and 100 | a modulated crystal of thiourea; format 86 with images made here only |
| CBF, with the axes of an imgCIF header or the short one of Dectris | a crystal of cytidine (Pilatus, 6250 images) |
| SMV `.img`, from ADSC and d\*TREK | mordenite, electrons |
| CrysAlis `.img` and `.rodhypix`, `.rod_img` | a crystal of fampridine (HyPix); older `.img` with images made here only |
| HDF5 after the NXmx rules: `.nxs`, `_master.h5` | a copper compound at a synchrotron (Eiger), and drawn images in Dectris' own `_master.h5`; with Python it needs `pip install -e ".[images]"` |

Look at three things in what it prints. **The share of spots that are indexed** should be well above half; the rest are ice, a second crystal, or satellites
that were missed. **The prediction** should be good to a few tenths of a pixel. **The picture** shows the spots in one cell: what stands in a
cluster away from the corners and from the vectors found is a vector that was missed.

**Twins, and crystals grown together.** If what one lattice leaves over lies on the same lattice turned another way, the crystal has
a second part, and so on up to four. In a cell that is nearly hexagonal, the spots of a second part can pass for satellites; so
several vectors in a single crystal are held against fewer vectors in two parts, and the latter are taken when they explain as many spots. Every part is measured. Spots that touch are divided by their shapes; those that lie
together, with more than 0.3 of their profiles in common, are measured as one, and the table says what each is made of:

```
the crystal has 2 parts, a twin or crystals grown together
...
part 2: turned by 179.94 degrees about [1 0 0]; as rows of indices 1.000 -0.000 -0.953 ...
shares of the parts, from the spots of one alone: 0.796 0.204
```

Which rotations of the lattice the intensities obey is told by the large parts, those with at least half the share of the largest: a small part's
intensities carry what its neighbours leak into it, and that looks like a symmetry that is broken. The table of what was measured gives the mean
I / sigma of each part's own spots besides, since all parts together look weaker than the largest one is.

`scale` corrects such a table too, each part by itself if the beam does not light them alike while the crystal turns, and gives the corrected intensities as HKLF 5 data with the shares in `refine: twin: fractions`; `solve`
and `refine` go on from there. `--domains 1` measures the largest part only, and `--domains 6` looks for more than four. The program does not see a twin whose lattices coincide
altogether, since no spot is left over: that takes a law (see Twins).

If it goes wrong:

- A known cell helps: `--cell`, and `--q` for the vectors. Give `--cell` also when satellites near simple fractions are taken for
  a larger cell, or `--vectors 0` when the crystal has none.
- Read what it says about the vectors it found. A vector near half a lattice vector, or more than one vector, is more often a further part of a twin or a larger cell
  than a modulation; then give `--cell`, `--q` or `--vectors 1`. A part of a twin that is turned so that its spots sit at half a lattice vector is looked for
  before such a vector is kept, but one of a few per cent on weak images can still be missed. In the table of orders the main reflections must be the strongest:
  if they are weaker than the satellites it is said, and if they have no intensity at all the run ends with an error, since the cell and the vectors are then
  not those of the crystal.
- `--mask` leaves out the shadow of the beam stop or of the cryostat; pixels that the file marks as useless are left out anyway.
- Headers are often wrong. `--wavelength`, `--distance`, `--centre`, `--axis` and `--polarization` replace what they say. `--axis` is the
  direction of the axis of rotation in the axes of the header; for the short headers of Dectris and ADSC, which name none, y is up, the beam runs along -z
  and x points to the right as seen from the source. If the header names no axis, the program tries the likely ones and lets the spots decide.

The symmetry in the project is that of the intensities, with an inversion taken for granted; `solve` finds the space group. The
hand of the crystal follows the header. For Bruker's files it is that of SAINT, checked with SAINT's own orientation matrix; if a header has
the axis the wrong way round, the anomalous signal tells (see `hand`).

What it was compared with: on the images of thiourea with the files of SAINT that came with them. As measured, before any scaling, equivalent
main reflections agree to 7.7 % here and to 21 % there; the strong ones scatter by 5 to 17 % about those of SAINT, run by run, and where
the two differ by more than half (8 of 396), all but one of ours agree with their equivalents. On those of cytidine with DIALS: the strong reflections of the scan
that can be compared one by one differ by 1.1 %, and R_meas after scaling is 9.3 % against 7.8 % for DIALS. From
these images the program goes on by itself to all 17 atoms and R1 = 0.045. The cell of the copper compound agrees with DIALS to 0.04 %.

Two published twins, from the images to the refined model without help:

| | o-nitroaniline | L-aspartic acid |
|---|---|---|
| share of the second part, from the images | 0.209 | 0.463 |
| the same, refined | 0.2061(4) | 0.4629(9) |
| published | 0.200(10) | 0.463(3) |
| R1; wR2, everything that was measured | 0.044; 0.094 | 0.034; 0.079 |
| R1; wR2, reflections and model as published | 0.033; 0.096 | 0.028; 0.076 |
| published | 0.031; 0.086 | 0.026; 0.069 |
| R1; wR2 with the larger part alone (`--domains 1`) | 0.086; 0.214 | |
| the same, published R1 | 0.079 | |

Only the third and the fourth line compare like with like. The published values leave out the spots that belong to the smaller part alone, which are weak, and
what lies beyond sin(theta)/lambda = 0.655 and 0.71; the hydrogens on N and O are refined there, and the weights as well. Done in the same way, R1 comes
within 0.003 of the published one. Equivalents agree to 3.6 and 3.4 % after scaling.

What it does not do: divide spots that lie together altogether, which only the refinement can; follow a crystal that jumps during a scan
(one that turns slowly it follows; a jump is taken for a slow turn over a few degrees);
Laue images; and curved detectors. Rings of powders have [commands of their own](#powders-on-area-detectors). For electrons the intensities go straight into the project, since `scale` is not for them.

### Cell and modulation vectors from a list of peaks

```bash
aperiodic index peaks.tabbin --wavelength Mo --plot       # the cell, then q of what it leaves out
aperiodic index peaks.txt --keep-cell --vectors 1
```

reads a CrysAlis `.tabbin`, a Bruker `.p4p` (whose own cell, lattice and q are printed for comparison) or lines `x y z` (and an intensity) in reciprocal space. It finds the cell, then folds the peaks
that the cell leaves out into one reciprocal cell and looks for up to three vectors that explain them, with satellites up to `--order`.
It prints how many peaks each explains, and which components the lattice symmetry fixes, and writes the indices of every peak. `--plot`
draws all peaks in one cell: satellites stand as clusters around the corners. A vector needs `--least` per cent of all peaks, so
weak satellites that the peak search did not find cannot be found here either.

### A powder pattern without a cell

Data and an instrument are enough to begin, here with the files of GSAS-II; by hand it is a project with `patterns` alone.

```bash
aperiodic import-gsas data.fxye 11bmb.instprm job.yaml
aperiodic background job.yaml --terms 8                    # a background below the peaks: job_background.yaml
aperiodic lines job_background.yaml --limits 2 25          # finds the lines and fits them: job_background_lines.yaml
aperiodic cell job_background_lines.yaml                   # the cell and the space groups: .._cell.yaml
aperiodic refine job_background_lines_cell.yaml --plot     # a Le Bail fit with them
```

- `background` draws a smooth curve that follows everything broader than `--width` and stays under the rest, and fits the terms of the
  background to it. `--peaks 5 14` adds broad peaks near these places, as of a glass capillary. `--fix` keeps the curve itself as fixed points. `--at` takes the
  background at places of your choice. Look at the picture before going on.
- `lines` looks for what stands out of the fit, adds it, and fits again until nothing does. Positions, areas, and the widths `W` and `X` of
  the profile are refined together (`sig1` and `gam1` for time of flight); `--free U W Y` names others, and `--own G` lets every line have a width of
  its own, which later runs keep. A second run goes on from the lines of the first, with `--add`, `--drop` and `--find` for more. Positions are those in the pattern as measured, a `zero` is not taken off.
- `cell` tries random cells of each lattice, the most symmetric first, and stops at a merit of 50. The merit is de Wolff's M: 20 lines
  explained with M above 20 are seldom chance, below 10 they often are. A cell that is a multiple of the true one can explain the lines too; the smaller cell
  inside it is looked for. Lines of an impurity go by `--without`, or `--spare 1` allows that one is among
  the first. Space groups are ranked by the same merit; those with the same absences stand together, and the last of the first row is written into the new project, unless `--group` names one.
- Triclinic and monoclinic cells need good positions and take the longest. If nothing is found, use 20 lines or more from the low angles on, `--zero`, or `--trials 5`.

### Many patterns: which are alike

A temperature series or the wells of a sample changer can hold hundreds of patterns. `aperiodic clusters` compares them point by point, before any model, and says which
belong together, which one stands for each group, and which are like none:

```
aperiodic clusters run_*.xye --limits 20 80 -o groups
```

- The distance between two patterns is that of their intensities, `--distance euclidean`. If the counting times or the amounts of sample differ, use `--scale sum` or
  `--distance correlation`, which do not see the scale. Leave out ranges without peaks with `--limits`.
- The clusters are branches of a tree that joins the nearest groups step by step (`--linkage`). Without `--number`, the number with
  the largest mean silhouette is taken: near 1 the clusters are well apart, below about 0.25 there are none. `--method` takes another way:

| method | clusters are | good for |
|---|---|---|
| `tree` | branches | most sets, and to see groups within groups |
| `means` | round about their means (k-means) | many patterns of a few kinds |
| `spectral` | patterns that hang together through others | temperature series, in which a phase drifts, so that its ends are no longer alike |
| `shift` | about the places where patterns lie densest (mean shift) | an unknown number of kinds; `--width` says how far one reaches |
| `affinity` | about patterns that stand for others (affinity propagation) | choosing a few patterns to be refined; it makes many small clusters |

- Outliers are the patterns that lie `--outside` 1.5 times farther from their nearest neighbours than these do from theirs. A cluster smaller than `--neighbours` counts as outliers.
  `--outliers forest` takes those that random cuts part soonest from all others (an isolation forest), and `--outliers border` draws a smooth border that leaves about `--share` of
  the patterns outside (support vectors), also if none of them is odd.
- `-o` writes a table, the distances and a drawing: the distances as a map, the patterns as points in the two directions in which they vary most (the principal components),
  the tree, and the distance of each pattern from the one before, where a transition shows as a peak.
- Patterns measured on other points are interpolated to those of the first. Patterns of G(r) and projects with several patterns are read as well.

### Calibrating an instrument

```bash
aperiodic lines lab6.yaml --cell 4.15689 --group "P m -3 m" --free U V W X Y SHL
aperiodic calibrate lab6_lines.yaml --cell 4.15689 --group "P m -3 m" --free zero wavelength
aperiodic calibrate tof_lines.yaml --cell 4.15689 --group "P m -3 m"           # difC, difA, difB and zero
```

With `--cell`, `lines` puts a line at every reflection of a known cell, and `calibrate` refines the terms that turn d into 2theta or time to
their positions. The list and the picture that it writes show what is left at each line, and which were not used. Displacement of the sample and zero are nearly the same thing over a
short range of angles: free one of them. The project it writes has the new instrument; the final values are better taken from a Rietveld or Le Bail
fit of the same pattern with the cell fixed.

```bash
aperiodic profile fundamental.yaml --range 10 140
```

goes from [fundamental parameters](#powder-patterns) to the empirical profile: it calculates lines alone with the first and fits `U V W Y SHL` to them. What the
empirical profile cannot follow, mostly at the lowest angles, is in the picture and in the two widths that are printed.

### The propagation vector of a powder

```bash
aperiodic find-k nuclear.yaml --phase Fe2O3 --range 5 40
aperiodic find-k spacings.txt --cell 5.0 5.0 13.7 90 90 120 --centring R
```

takes the lines that stand out of the difference of a refined project without satellites, or a list of spacings, and searches the reciprocal
cell for the k that has a satellite at every line. The merit compares the misfit with that of chance: near 1 it says nothing. A
few lines are often explained by several vectors; the list shows them all. The profile of the phase tells lines that overlap apart. If k = 0 explains
some of them, the program says how many: lines on the cell itself come from a lower symmetry, from magnetic order with k = 0, or from a misfit of the model. Refine a Le Bail fit with each, or let `aperiodic magnetic` decide.

#### From the whole pattern

```bash
aperiodic find-k nuclear_refined.yaml --profile                      # lines of symmetry, and the whole zone if it is small enough
aperiodic find-k nuclear_refined.yaml --profile --along 0 1 0        # only (0 k 0), k from 0 to 1/2
```

uses every point of the pattern and not only the lines that stand out by themselves, so that weak and overlapping satellites count too. It needs a refined
project of the crystal without satellites. For each trial vector all satellites get free heights that cannot be negative; the background and the heights of the main lines are
free as well, so that what the nuclear model lacks under its own lines counts for no vector. All patterns with the phase are used together (`--pattern` picks one), down to
`--dmin`; `--range` limits the positions.

- `stands out` is what a vector takes off chi^2 over what as many free heights take off noise, in standard deviations. If so many vectors would find a fit like the best one in
  noise, the program says that none stands out. This knows the noise only: lines of an impurity can make a vector stand out. Give the impurity as a phase, or leave its lines out with `exclude`.
- The number in brackets is the standard uncertainty of k from the whole profile, with the heights free. Cell, zero and calibration are held at the values of the project, so
  refine them first; k then has their errors too.
- Near a simple fraction (denominators up to 6) chi^2 is compared with that of the fraction itself. Where the two are close, `--draws` patterns are drawn with the fraction and fitted in
  the same way: the share of them that prefer another vector as much says whether the data exclude it.
- `PROJECT_k.txt` has chi^2 along the line through the best vector, `PROJECT_k.png` draws it, with the pattern that is left and the satellites in it.

A vector on a line or a plane of symmetry has fewer satellites than one beside it, which fits a little better and stands out less: the list shows both, and the simpler one is the one to begin with. A vector so near to 0 that its satellites
lie within the main lines comes last: a profile that is not quite right makes one. The whole zone takes about a minute; if it would take longer, it is tried with the lines of large d only, or not at all, and the program says so. `--whole` asks for all of it.

### Scaling and absorption of measured intensities

Intensities as they come from the integration, unmerged and with the direction of the beams, are scaled frame by frame and corrected for absorption
by `aperiodic scale job.yaml`:

```yaml
scaling:
  file: raw.hkl
  format: cosines              # SAINT and CrysAlis: HKLF 4 lines with six direction cosines
  crystal:                     # optional: absorption by the shape
    faces: [[1, 0, 0, 0.05], [-1, 0, 0, 0.05], [0, 1, 0, 0.11], ...]      # h k l, and the distance from the centre in mm
  harmonics: [4, 1]            # what the shape leaves, by equivalents: highest even and odd order
```

| key | meaning |
|---|---|
| `file`, `format` | `cosines`; `xds` for `XDS_ASCII.HKL` without its own corrections; `columns` for any table |
| `columns` | what the columns of the table are: `h k l m n p I sigma domain run frame sx sy sz dx dy dz`, and `-` for others. With `domain`, the part of a twin, a spot has a line for each part that adds to it, and all but the last carry a minus sign there. `s` points to the source, `d` along the diffracted beam |
| `crystal` | `{faces: ..}`, `{sphere: radius}` or `{cylinder: radius, axis: [u, v, w], height: ..}` in mm |
| `mu`, `contents` | the absorption coefficient in 1/mm, or the contents of the cell, `{Na: 8, Cl: 8}`; without them the atoms of the project give it |
| `harmonics` | spherical harmonics of both beams; chosen by the program if left out (half of the groups of equivalents tell what the corrections from the other half are worth), `0` for none |
| `frames` | how many frames share one point of the scale curve, `0` for one scale for each run; chosen in the same way if left out |
| `parts` | of a twin: `true` gives each part scales of its own, since the beam may not cover them alike, `false` one for all; chosen in the same way if left out |
| `errors` | `false` leaves the sigmas alone; otherwise they are made to agree with the scatter of equivalents |
| `friedel` | `false` keeps Friedel opposites apart |
| `reject` | leaves out what differs from its equivalents by more than so many sigma, 3 or more |
| `wavelength` | if it is not that of the project |

R_int and R_meas are printed as measured, after the shape and at the end. A table then tells, for shells of d with equal numbers of possible reflections, for each
order of satellites and for the spots of each part of a twin alone, how many reflections were measured and how many are different, the share of the possible ones,
the mean I / sigma, R_int, R_meas and CC1/2, the correlation between the means of two random halves of the equivalents (Karplus and Diederichs, 2012). Satellites need their own line:
they are weak, and an R_int of all reflections is that of the strong main ones.

The table does not show absorption. If the crystal turns about one axis, equivalents often go through about the same thickness, so R_int is low while the intensities are wrong by a factor that changes with the angle;
it goes into U. Give `crystal`, even if only the radius of a sphere. With `mu` or `contents` but no `crystal`, nothing is corrected and the program says how much a sphere of 0.05 mm would absorb.

The new intensities are in `_scaled.hkl`, a project with them in `_scaled.yaml`,
and `_scaled.png` shows the scales. The symmetry of the project must be right, since the scales come from its equivalents. Not for composite
or commensurate crystals or electrons. Files of CrysAlis and SAINT were tried and those of
`integrate`; the layout of XDS follows its description.

### Solving a structure

`aperiodic solve job.yaml --contents "Na2 C O3"` needs a project with `cell`, `data` and, for a modulated crystal,
`q`; symmetry and atoms are ignored if they are there. It

1. takes the symmetry of the intensities from the R values of all rotations that the cell and q allow;
2. finds phases by charge flipping without any symmetry, in superspace if there are satellites;
3. finds the space group and its origin from these phases, among all settings of the tables, and the internal
   translations of the superspace group from the satellites;
4. averages the density over the group and puts atoms at its maxima, the strongest scatterer first, with the number
   of formula units that fits the data best (`-Z` sets it), and follows each maximum along t for its displacement wave;
5. writes `job_solved.yaml`, ready for `aperiodic refine`.

**A plain single crystal**, without satellites and twins, is judged by its atoms: every start ends with a refined model,
and the search stops when R1 is low for the number of parameters, or when two starts lead to the same atoms. Every other start
sharpens the intensities. A group that is lower than the intensities demand is not believed, and at the end the atoms are
tested for more symmetry. What the esds explain of the differences between equivalent reflections does not count against a
symmetry, and one or two strong reflections that a screw axis or glide plane forbids do not either, if it empties the others. If the
atoms obey a group only nearly (R above 0.10), its subgroups without some of the operations are tried, and one is taken if it fits clearly better. The strongest scatterers of the formula go to the atoms whose refined occupancies ask for them.

**Without the formula**, `aperiodic solve job.yaml --elements C N O S` needs only the names of the elements. How many atoms of each
there are is read from the density and the refined occupancies, and printed. C, N and O differ by one electron: with
good data most come out right, so look at the bond lengths, and at each name, before you go on. It needs X-rays or electrons.

It prints the agreement of each operation with the phases (1 is perfect), the next best groups, and groups that fit
as well as the chosen one; `--group "P 21/c"` takes another. `--tries`, `--cycles` and `--seed` give more or other
random starts. Check the result: elements of similar weight can be exchanged, hydrogens are left to `complete` (below),
and a heavy atom that is almost centrosymmetric can make an acentric group look centrosymmetric. With neutrons the
nuclei that scatter with a negative length, such as hydrogen and titanium, are minima of the density; they are looked for as such.

Started from the data of Jana's examples, without their symmetry or atoms, and refined at once with isotropic U and
the first displacement waves (the finished models have anisotropic U, hydrogens and more waves, so these R values
are starting points):

| example | group found, as in the example | formula units | R1 |
|---|---|---|---|
| Zn | Pnma | 4 | 0.064 |
| naphthalene | P2<sub>1</sub>/c | 2 | 0.122 |
| oxalic acid (Oxa) | P2<sub>1</sub>/n | 2 | 0.141 |
| bipyridine | P2<sub>1</sub>/n | 2 | 0.128 |
| AgSbS | R3c | 6 | 0.118 |
| PtCu | P4<sub>2</sub>/m | 2 | 0.096 (disordered) |
| YPO, one q | C2/c, x4+1/2 for the two-fold axis | 4 | 0.090 |
| Na2CO3, one q | C2/m, x4+1/2 for the two-fold axis | 4 | 0.167 |
| CrPO, one q, with waves and four crenels | C2/m, x4+1/2 for the two-fold axis | 2 | 0.072 |
| melilite, two q | P-42<sub>1</sub>m | 2 | 0.124 |
| ephedrine, one q | P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub> | 4 | not refined to the end |

32 published crystals from open data (SHELXL jobs of the Zenodo records in the list of checks) were solved from their reflections, cell
and formula alone, in 1 to 100 seconds each, and compared with the published atoms:

| | crystals |
|---|---|
| the published space group and 97 to 100 % of the sites, up to 108 independent atoms; two of them are twins (HKLF 5) | 30 |
| the published space group; the model is disordered over two places, of which the main atoms were found | 1 |
| wrong: one set of electron data | 1 |

With `--elements` instead of the formula, 28 of the 32 came out as well, and one more with 92 % of its sites; one twin of weak spots, the
disordered one and the one from electrons did not. In 22 of these 29 at least 91 % of the elements are right, in seven 59 to 86 %. None of the
crystals was taken for a twin by mistake.

**Small structures of light atoms** often resist charge flipping, above all from electron diffraction. If it finds
nothing, a second method starts: atoms are placed at random in the space group, phases follow from them, and the
highest maxima of the new density are the next atoms, some of them left out at random (after Miller, Weeks and Sheldrick).
It solves L-tyrosine from the electron data of the cookbook, all 13 atoms in P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, in
47 seconds.

**Crenels.** `solve` also looks along t for atoms that are there for a part of x4 only
(crenels), for sawtooth waves, for atoms that jump between two places, and for two elements that take turns on a site. Each
suggestion is refined beside the model with harmonic waves, and kept if it fits clearly better. In simulated
crystals of each kind all were found, with wR2 near 0.028. A jump of a few tenths of an Angstrom shows only once
the other atoms are described well, so at the end all atoms get a third wave and small jumps are tried again. In CrPO it
finds Jana's four crenels, the last one a jump of P by 0.2 Å; with anisotropic U the model reaches R1 0.072 and
wR2 0.241 with 123 parameters, Jana's 0.073 and 0.249 with 117 on the same data. In YPO and Na2CO3, which have none, it
adds none. A sawtooth needs data beyond about 0.5 1/Å.

Twins get the same search, with the fractions of the domains refined beside each model. The best three groups are
compared by the finished models, and the refined fractions go to the project. It was tried on simulated twins, and on
twins of CrPO put together from its measured intensities, with a two-fold axis as the twin law:

| twin of CrPO | fractions found | crenels |
|---|---|---|
| all spots shared, 0.8 and 0.2 | 0.793, 0.207 | Jana's four |
| all spots shared, 0.6 and 0.4 | 0.597, 0.403 | Jana's four |
| some spots shared, 0.8 and 0.2 | 0.788, 0.212 | Jana's four |
| some spots shared, 0.6 and 0.4 | 0.594, 0.406 | three, that of O3 just off the two-fold axis; the jump of P by 0.2 Å stays a wave |

All four came out in C2/m, in one to two minutes. Where nothing alone fits clearly better, the best suggestions for several
atoms are tried together; they have to beat one more wave for each of these atoms.

With two or three vectors an atom may come and go along one of them, or along their sum or difference: each direction is
tried. In simulated crystals with two vectors, crenels along one or along both and sawtooth waves were found. Melilite, the example of the
cookbook with two vectors, gets none, as in Jana's model.

**Light elements and hydrogens.** `aperiodic complete job_solved.yaml --contents "C9 H11 N O3" -o full.yaml` tells
C, N, O and other elements of similar weight apart and places the hydrogens as riding atoms. It weighs what each choice
does to the fit against the bond orders that the distances imply, keeps the formula, refines, and judges anew until
nothing changes.

| example, from Jana's model without hydrogens or from `solve` | R1 at the end | |
|---|---|---|
| bipyridine, oxalic acid, boroncage, ephedrine, PyNi, naphthalene | 0.027 to 0.054 | every element and hydrogen as in the finished model |
| naphthalene from the intensities alone | 0.041 (0.122 after `solve`) | complete |
| oxalic acid from the intensities alone | 0.031 (0.141 after `solve`) | complete |
| L-tyrosine, electron data | | all 13 elements right, one of eleven hydrogens on the wrong atom |

Without `--contents` nothing says how many hydrogens there are. In modulated crystals the waves are held while the
choices are weighed. Not for powders (see `hydrogens`, below), dynamical projects, rigid bodies or magnetic structures.

**Molecules in a powder.** A powder often shows too few peaks for the phases, but the shape of the molecule is known. Then
`aperiodic place project.yaml molecule.mol O --torsions all` looks for its place in the cell: here one molecule, whose
bonds may turn, and the oxygen of a water. The project has the cell, the space group and a profile from a Le Bail refinement.
Each start puts everything at random and goes down to the next minimum, first with the peaks of low angle and, if that
looks good, with all. The fit counts peaks that overlap as the pattern does, not one by one. The search ends when the best answer has been
found three times, or after `--tries` starts.

It prints the places by their R value, how often each was found and the shortest distances to other molecules, and
writes the best one, or that of `--take`, with the molecules as rigid bodies whose bonds turn, ready for `refine`. Trust an
answer that was found several times, is clearly better than the next one and has no distance that is too short. A
molecule drawn by hand has wrong bond lengths; if the fit stays poor, refine the atoms one by one with `restraints`
instead of `rigid`.

**Hydrogens by geometry.** Powders and many other data do not show hydrogens. `aperiodic hydrogens project.yaml --contents "C12 H22 O11"`
counts them from the lengths of the bonds and the angles between them, such that the formula is met, and adds them as riding atoms.
O-H, methyl groups and water are turned to the nearest acceptors of a hydrogen bond, away from other atoms, and to where the
difference density shows something; NH2 and NH on a flat group stay in its plane. After a refinement `--replace` does it
again from the better structure. `aperiodic distances --hydrogen` lists the bonds that came out: check them.

**Twins** whose domains share their spots are solved with the `twin` laws of the project, or as the data tell, where they say what each
spot is made of (`shelx5`, `hkl5`). The intensities are divided between the domains, the structure is solved from those of one
domain, the fractions are refined with its atoms, and the spots are divided again with the new fractions and with what the atoms say, up to six
times. The fractions need not be known: without them the search starts from equal domains, or for two domains from the largest second one that the
data allow. The formula or `--elements` will do. If this finds nothing, and for modulated twins, the spots are divided again and
again while the phases are found. The fractions go to `refine: twin` of the solved project.

**A twin that nobody noticed** shows after a plain single crystal is solved, or not solved: every rotation of the lattice that is
not a symmetry of the intensities is tried as a twin law. If the atoms fit clearly better with a second domain, or if there are no good atoms and
a twin has some, `solve` says that the crystal is probably a twin and writes the law and the fraction into the solved project. In
simulated twins of a P2<sub>1</sub>/c crystal with a right angle, second domains of 10, 25 and 40 % came out as 0.101, 0.250 and 0.400, and none was
reported for the single crystal. Two things it does not see: domains of exactly equal size, whose spots have the higher symmetry of the lattice
(the mean |L| of `fit-check --wilson` points to them; give the law under `twin` and the lower group with `--group`), and lattices that coincide only in part, which need `integrate` for each domain.

**Powders** need `phases` and `patterns`, with a first profile: the intensities are extracted
by Le Bail refinement, and peaks that lie together are divided in the same way. `--phase` and `--pattern` choose. The
known symmetry of the phase, if it is given, only says which reflections are absent. Without it the peaks themselves say
so: for every space group, the peaks that it would leave empty are weighed against those that are empty, and only the
groups that explain them best are tried.

Each start is tried in two ways: as it is, which finds heavy atoms, and with the amplitudes brought to one size at
every angle and the weak reflections left free, which finds the light atoms of an organic crystal. A start whose
density falls flat is skipped. The atoms of a powder are then completed by maps with their own phases, as long as
they fit the peaks better: this is what finds oxygen beside lanthanum. If you know the group of a powder, give it with
`--group`: it is then put where it fits the phases best, also when a heavy atom alone would suggest another one.

| example | atoms within 0.5 Å of the finished model |
|---|---|
| CsLiSO4, twin | 28 of 28 |
| AD3, twin | 140 of 140, without hydrogen |
| kamotoite, twin | 188 of 196, 172 of them as the right element |
| PyNinit, twin whose spots overlap only in part (HKLF 5) | 140 of 140 without hydrogen, 124 as the right element (some C and N are exchanged) |
| PbSO4, powder | 24 of 24 |
| LaPO4, powder; P2<sub>1</sub>/n is found | 24 of 24, each the right element |
| 17equ, powder of an organic molecule (C18H22O2) | 80 of 80 without hydrogen, each the right element; P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub> is found |
| Y2O3, powder; Ia-3 is found | every atom, with 16 formula units, each the right element, 0.007 Å from the known structure on average |

For a powder the maps are redrawn
with the phases of the atoms found so far; each time the atoms are moved to fit the peak sums, sites that the formula
has no atoms for are taken away, and the three most likely numbers of formula units are tried to the end.
PyNinit takes a few minutes, with 23,247 spots, 17equ about five and Y2O3 two. A magnetic structure starts from the nuclear one: see
`aperiodic magnetic --solve` below.

**Modulated structures from powders** need `q` in the phase, and nothing else: neither a group nor a model. The empty peaks,
of satellites too, name the superspace groups that are possible. The average structure is solved first, with the part of
each peak that is likely to belong to main reflections; then its atoms get waves of random size and phase, and all peaks
together are fitted in every possible superspace group. Schwarz's criterion chooses, since a group with more parameters
always fits better. Where two elements have to share a site, their occupancies get opposite waves, and the project
that is written ties them. Beside heavy atoms the peaks one by one say little about light ones, since only the total of
overlapping peaks is known well. So at the end the atoms are fitted to the pattern itself, also from random
places of the light atoms, and of those that are still missing: 12 (`--tries`) for the best three models, then 48 more for those
that are still in the running. An atom that ends on top of its own image is put between the two. Two examples of the cookbook
were tried, from the cell, q and formula alone:

| example | result |
|---|---|
| CrPO | C2/m with x4+1/2 for the two-fold axis, Z = 2, as in Jana, with all atoms of the formula, 0.04 Å from Jana's on average apart from O3, which jumps by 1.1 Å and is described by a wave here, in 5 minutes. The project that is written refines by itself to Rwp 5.80 % with 53 parameters; Jana's model, with crenels, reaches 5.65 % with 54 on the same points |
| KSm(MoO4)2 | I2/b as in Jana (written I 1 1 2/a, with another origin), Z = 2, every atom found, Sm and K on one site with opposite waves, in 6 minutes. The project refines to Rwp 5.06 %, with the atoms 0.03 Å from Jana's on average; Jana's model reaches 5.17 % on the same points |

Two examples are few: check distances and a difference map. For the best three models crenels and sawtooth waves are tried
beside the harmonic waves, on the pattern itself, and kept if Schwarz's criterion prefers them. In simulated patterns they were found. In the
measured pattern of CrPO they were not, although the single crystal has them: Jana's crenels fit a little better in the end
(Rwp 5.65 % against 5.80 %), but one more wave for each atom does as much as the jumps of three atoms together
(weighted R 0.553 against 0.560), so that pattern alone cannot tell. In patterns simulated from Jana's model, `solve`
finds two of its three sawtooth waves and crenels; that of Cr is too small to show. Legendre polynomials have to be
put in by hand.

## Which magnetic structures are possible

```
aperiodic magnetic job.yaml -k 0 1/2 0 --atoms Mn1=Mn2+
aperiodic magnetic job.yaml -k 1/2 0 0.27 --atoms Fe1=Fe3+ Cu1 --basis -o models
```

takes the nuclear structure of a project, a propagation vector and the magnetic atoms, and prints

- the irreducible representations of the little group, how often each occurs on each site, and with `--basis` the
  basis vectors. They have their [standard names](#standard-names-of-the-representations) too (mGM5+, mDT3), as in ISODISTORT and Jana, if you have
  the tables, or else only the program's own numbers;
- the magnetic groups that one representation can lead to, one line for each kind of direction in its space, with the
  number of free moment parameters. Maximal groups are listed first; `--all` adds the others. "Allows" says if the order permits a net moment, a
  polarisation or a linear magnetoelectric effect that the paramagnetic crystal has not: a measured one rules out the groups without it.
  [`aperiodic tensor`](#which-properties-the-symmetry-allows) prints the tensors.

`--irreps 2,5` or `--irreps mGM2+,mGM5+` keeps these representations only. Two more options widen the search:

- `--irreps 2+5` is for moments that mix representations 2 and 5, both different from zero; `--mix` adds every pair.
  In the antiperovskites Mn3AN, for example, mGM4+ and mGM5+ alone lead to R-3m' and R-3m, and mixed to R-3.
- `--star` lets all arms of the star of k order together (multi-k structures), `--star 2` every inequivalent
  choice of two of them. For UO2, `-k 0 0 1 --star` finds the 3-k structure Pa-3. The names of the projects then start with
  the arms, such as `k1k3-2a`, if there are several choices.

With `-o` it writes a project for every group, with starting moments (`--moment`, in Bohr magnetons) that follow the
representation, ready for `aperiodic refine`. For k = 0 the cell stays; where 2k is a reciprocal-lattice vector the
project is written in the magnetic supercell; otherwise it is a (3+1)D magnetic superspace group with q = k.
Powder data stay in the project, with the scale and extinction converted to the new cell. Single-crystal data
stay too, with their indices taken to the new cell or to q; several vectors at once need data that already have
satellite indices.

`--seen` and `--absent` sort the groups by the magnetic reflections that you know of, in the indices of the nuclear cell:

```
aperiodic magnetic job.yaml -k 0 0 0 --atoms Mn1=Mn3+ --seen 0,1,0 --absent 1,0,0 0,0,1
```

A group in which a reflection of `--seen` is impossible for these atoms is left out. A reflection that is missing proves less, because it can be weak, or the
moments may point along the scattering vector: the list only says which groups explain it. All domains are considered, without `--single-domain`.
For LaMnO3 these three reflections leave Pn'ma' as the only group that explains everything, which is the published one.

`--solve` fits the moments of every listed group to the data of the project, from 8 random starts or as many as you
say, and ranks the groups:

```
aperiodic magnetic job.yaml -k 0 0 1/2 --atoms Fe1=Fe3+ --solve -o models
```

The nuclear structure stays as it is. A single crystal is taken to have equal amounts of the domains that the order can
form (`--single-domain`: only one). Without nuclear reflections in the data, the scale of the project fixes the size of the moments.
The projects written hold the fitted moments. From random starts, with the cookbook's data:

| example | first in the ranking | the others |
|---|---|---|
| MnWO4 AF4, k = 1/2 0 0 | the tutorial's group, wR2 0.107 | 0.70, 0.85, 0.99 |
| MnWO4 AF2, k = 0.217 1/2 -0.46 | the tutorial's among the highest groups, wR2 0.339 (Jana 0.341) | 0.428 (Jana 0.438) |
| HoNi, k = 0 0 1 | C<sub>B</sub>mc2<sub>1</sub>, wR2 0.425; the tutorial's better model fits as well | 0.515 tetragonal; 0.653 without moments |
| Cr2WO6 powder, k = 0 | two groups that the powder cannot tell apart, Rwp 0.116 | from 0.189; 0.216 without moments |
| DyMn6Ge6 powder, two vectors | the published group P6<sub>2</sub>'2' (the cookbook's subgroup 3): Rwp 0.0588 with 7 moment parameters (Jana's model, refined here, 0.0589) | the other highest groups from 0.067; lower groups 0.0582 with 10; 0.163 without moments |

Groups with more parameters fit better, so compare the numbers of parameters and the size of the moments as well:
in MnWO4 AF2 the lower groups reach 0.298, and some of DyMn6Ge6's have moments above 10 muB. When several groups
fit within 3 % of the best, the ranking names the one among them with the fewest moment parameters: the highest
symmetry that fits is the one to take. Every second start gives the atoms moments of different sizes. With equal
ones DyMn6Ge6 ended in a minimum with the large moment on Mn instead of Dy (Rwp 0.067), and the published group
was not told from the others.

With `-k` given several times the vectors order together:

```
aperiodic magnetic job.yaml -k 0 0 0 -k 0 0 0.165 --atoms Dy1=Dy3+ Mn1=Mn3+ --irreps 2,3 5 -o models
aperiodic magnetic job.yaml -k 1 0 0 -k 0 1 0 -k 0 0 1 --atoms U1=U4+
```

- They may be different vectors, arms of one star, or both. Those that a symmetry operation exchanges form a set; each
  set has one representation, or a mixture of them, and every vector carries a moment.
- `2-5a` in the list is representation 2 for the first set and 5 for the second. There are many such combinations;
  `--irreps` limits them, with one entry for each set: `2,3 5+6`.
- Vectors with 2k in the reciprocal lattice lead to a supercell. The others become one to three modulation
  vectors, so a (3+1)D to (3+3)D magnetic superspace group; one may be the double or the sum of others.
- Symmetry-equivalent atoms that the group no longer relates get names such as `Mn1_2`.
- A group may allow more components than the representations contain, in their higher harmonics for example. The list
  counts both. In the projects these start at a fiftieth of `--moment`, because at zero the intensity does not change with
  them to first order and a refinement would leave them there.

- Without `--star` only the arms given with `-k` are considered; the program says how many the star has.
- The numbers of the representations are the program's own order, not that of Miller and Love, Kovalev or BasIreps.
  Where there is no standard name, compare the characters or the groups. Arms that together have a lower symmetry than
  the space group get no names.
- The names of magnetic space groups are printed if `spglib` is installed.

### All the arrangements that fit

Data of a modulated order, of a powder above all, often fit several arrangements of the moments. After the ranking `--solve` therefore lists every minimum that its
starts found with chi^2 within 5 % of the best (`--within 2`: another percentage; never less than three standard deviations), each arrangement once:

```
aperiodic magnetic job.yaml -k 0 0.31 0 --atoms Fe1=Fe3+ --solve 20 --waves free line circle collinear -o models
```

- `--waves` fits every group once for each of these kinds of order: `free` (no condition), `line`, `collinear`, `circle`, `coplanar` and `circle+coplanar`, as in the restraint
  `waves`. The projects written, such as `magnetic_1a_circle.yaml`, contain this restraint. For groups without modulation there is only `free`.
- Two arrangements are the same if one becomes the other by an operation of the structure before it ordered (another domain), by turning all moments round or
  by a shift of the phase: neutrons without polarisation cannot tell these apart. With `--single-domain` only the inversion makes them the same.
- Each comes with the root mean square moment of every atom and how the moment moves: on a line, round a circle or along two half-axes of an ellipse. Directions are parts along
  a, b and c, the largest 1. At the end stands what all of them have in common: only that is known from these data.
- Further minima of one group are written as `magnetic_1a_2.yaml` and so on. More starts find more of them; that no other was found proves nothing.

### Standard names of the representations

The names come from ISO-IR, the tables behind ISODISTORT, which cover every k of all 230 space groups. They may be
downloaded for nothing, but state no licence, so they are not in this program: get `CIR_data.zip` from
`https://iso.byu.edu/irtables.php` (Table 3, “Computer Readable Data”) and put it, as it is or unpacked, in the folder
`Aperiodic` of your home folder. Another place can be named in the environment variable `APERIODIC_IRREPS`. If you publish the
names, cite H. T. Stokes, B. J. Campbell & R. Cordes, Acta Cryst. A69, 388–395 (2013). Without that file, the package
`irreptables` gives the same names at the special points of k only.

The program brings the space group to its standard setting and names a representation only if all its characters agree with
one, and only one, of the table. It says which kind of k it found:

```
standard names: k is SM (a 0 0) of P n m a, a = 0.27
```

- Where two representations always come together, the list of groups has both, as in `mC1 + mC4`. ISODISTORT writes
  C1C4.
- Where no operation turns k into -k, ISODISTORT adds the name at -k: its LD1LE1 is LD1 here. `--irreps` takes both.
- In some groups, such as P 63, the names depend on the sign or size of the free number. k is then taken as you gave it, and
  the program says so: `g = 0.2; seen as g = -0.2, the same wave, they are in another order`.

## Which distortions are possible

The same analysis for shifts of atoms: the subgroups that a transition with a wave vector can lead to.

```bash
aperiodic distort parent.yaml -k 1/2 1/2 1/2                       # list them
aperiodic distort parent.yaml -k 0 0 1/2 --solve -o subgroups      # refine each against the powder pattern
```

- It lists the group, its index, the size of the cell and the free shifts for every representation, for one arm of the star of k and
  for several together (`--star N` takes only N). `--all` adds the lower subgroups, `--irreps` and `--atoms` choose.
- `-o` writes a project for each. Their starting shifts are random, up to `--shift` (0.05 A).
- `--solve 5` refines each from five starts and ranks them by Rwp. Where the data hardly tell some apart, it names the one with the fewest
  coordinates. The parent's Rwp stands above the list.
- Waves that fit no supercell give superspace groups. Strain, that is a change of the shape of the cell, is refined afterwards, once the group is
  chosen; order of atoms on their sites is not considered.

## From one structure to another: family trees and common subgroups

`aperiodic tree` compares a structure with a distorted one of lower symmetry and lists every group between the two.

```bash
aperiodic tree cubic.cif pnma.cif                                    # the groups between, and the shortest chain
aperiodic tree cubic.cif pnma.cif --through Cmcm -o tree.svg --graph graph.svg
aperiodic tree cubic.cif pnma.cif --model Imma imma.cif              # only the shifts that Imma allows
aperiodic tree "P m -3 m" "P n m a" --axes a+b,2c,a-b --origin 0,0,1/2     # groups without structures
aperiodic tree wurtzite.cif rocksalt.cif --common --write way --images 3   # neither is a subgroup of the other
```

- **The list** has the index of each group, how many like it the symmetry makes equal, its axes and origin in the parent, and the largest
  subgroups below it, with t (rotations are lost), k (translations are lost) or i (the same, and the type of the group stays) and the index.
  `shifts` says which part of the distortion the group allows, as a share of the squared shifts. A representation in brackets is
  one whose modes alone would leave this group: the candidates for a first step of the transition.
- **The chain** is the shortest one from the parent to the distorted structure; of equally short ones it is the one whose groups allow
  the most of the distortion. `--through` asks for another. For each group it gives every atom's multiplicity, Wyckoff letter, site
  symmetry and coordinates: first the undistorted ones, then, after `now`, those with the shifts that the group allows.
- `-o` draws the chain as a Bärnighausen tree. The origin beside a step is that of the lower group in the axes of the upper one. `--graph`
  draws all groups. A symbol that occurs twice, for groups with different origins, can be given by its number in the list.
- `--model` writes the structure with those shifts, in the cell of the parent. This is a start for a refinement in an intermediate group.
- The axes of the distorted structure are searched for as `aperiodic modes` does it, or given with `--axes` and `--origin`.

With `--common` the two structures need the same composition and nothing else. Supercells of both are laid on each other, the atoms are
paired so that their squared shifts add up to the least, and the symmetry kept all the way is the common subgroup.

- The table gives the index in both structures, S (the degree of lattice distortion), the change of the volume, the shifts, and the smallest
  distance between two atoms on the way. The order is by S/0.1 + rms shift in A, a rule of thumb. **It is geometry: no energies are
  calculated**, so take the list as candidates for a calculation of the barrier.
- `--stretch`, `--shift`, `--atoms` and `--index` widen the search. A stretch of 0.2 is enough for wurtzite to rock salt; CsCl to NaCl along
  [111] needs 0.45.
- `--choose 2` describes the second path; `--write` puts both structures in the common subgroup into a folder, with `--images` steps between
  them, atom by atom in the same order, as programs for barriers expect them.

## Layers of reciprocal space

```bash
aperiodic layer job.yaml hk0
aperiodic layer job.yaml h1/2l --calculated             # rings for the calculated intensities
```

draws the measured reflections that lie in a plane, with areas that grow with the intensity; satellites have a colour of their own, and what is below 3 sigma is a cross.
Every equivalent place gets the mean; `--raw` shows only what was measured, each measurement by itself. The lines of the drawing are also written
as a table. A project without data draws the calculated intensities.

## Which wavelength: absorption and dispersion

```bash
aperiodic absorption LaB6 --density 4.72 --wavelength 1.5406 --radius 0.15 --packing 0.6
aperiodic absorption job.yaml --energy 12.4 16 --radius 0.25          # density from the cell
aperiodic absorption CoFe2O4 --density 5.3 --range 6 9                # a table and a drawing
aperiodic absorption job.yaml --neutrons --range 0.5 5                # over wavelengths
```

For X-rays it lists f' and f'' of the elements, their part in the absorption, how thick a sample may be, and the absorption edges.
Put `radius` times the attenuation, the mu R that is printed, into a powder project as `muR`. For neutrons it gives the scattering lengths, and what is absorbed and
what is scattered out of the beam; near a resonance, as of Cd or Gd, these go with the wavelength.

Weigh the powder and measure how high it stands in the can, and no packing has to be guessed:

```bash
aperiodic absorption job.yaml --mass 4.8 --height 45 --radius 4.6     # g and mm; the inner radius, not the diameter
```

It says how much of the crystal's density this is; more than all of it is refused. For time of flight it calculates at 1 A, as `muR` is meant there. The wall of the can is not included.
Hold this `muR`: a refined one does nearly the same to a pattern as the U of all atoms together, so that neither can be believed.

Two atoms such as Fe and Co, or two that share a site, are told apart best just below the edge of one of them, where its f' is lowest. The f' and f'' are those of
free atoms (D. T. Cromer & D. A. Liberman). Within some 50 eV of an edge they depend on the neighbours of the atom and on its charge, and have to be measured: give them
to the atom as `dispersion: [f', f'']`. The attenuation comes from the tables of NIST and includes scattering; that of neutrons ignores that Bragg peaks end where the wavelength is longer
than twice the largest distance.

## A pattern without data

```bash
aperiodic simulate job.yaml --range 5 100 --wavelength 1.54056
aperiodic simulate powder.yaml --noise 1 --background 50
```

calculates the powder pattern of any project, with its reflections. From a single-crystal project it takes the structure, or with `--measured` the
measured intensities, and gives the peaks one width, `--width`. A powder project uses its own profile; its pattern needs no `file`, and phases without a `scale`
get equal weights. `--noise` adds counting statistics, always the same ones for the same number. Le Bail phases have
no intensities to simulate and are refused. `--pairs` calculates the pair distribution function, up to `--qmax` if that is given.

## Fourier maps, distances and angles

```
aperiodic fourier job.yaml                                   # difference map: extremes and peaks
aperiodic fourier job.yaml --type observed --section x2,x4 --at C1
aperiodic fourier job.yaml --plane O1 C1 O2 --t 0.25         # a plane of the crystal at one t
aperiodic fourier job.yaml --map job.xsf                     # for VESTA; .ccp4 for others
aperiodic distances job.yaml --atom C1 --plot                # modulated: distances against t
```

- Maps: `difference`, `observed`, `calculated`, `patterson` and `deformation`, from single-crystal data or one phase
  of a powder pattern, in 3D or in superspace with the satellites. X-ray maps are in e/A^3, neutron maps in
  fm/A^3. The coefficients are cleaned of dispersion and extinction; a spot shared by twin domains,
  magnetic scattering or overlapping peaks is divided as the model divides it. Every measured reflection counts,
  weak ones too, up to the end of the data; `--stol 0.5` stops where Jana's default does.
- Peaks are refined off the grid, listed once per symmetry-equivalent set, and given with the nearest atom,
  in a modulated crystal at the phase where the peak is. With several vectors `--t 0.2,0.5` gives one phase for
  each, and `--section x1,x5` works as with x4.
- Bonds are found by covalent radii (metal-metal contacts only with `--max`). In a modulated crystal
  a distance or angle is a function of t, given as mean, smallest and largest over the t at which its
  atoms exist. The uncertainties use the full covariance matrix. For a single crystal the cell's come from
  `cell_esd: [a, b, c, alpha, beta, gamma]` in the project, which `import-shelx` and `import-jana` fill in.
- `distances --valence` gives bond valence sums, exp((R0 - d)/B) over the bonds of every atom, against its charge; the last line is
  the global instability index. The charges come from `ion`, from `--ions Fe1=Fe3+ O=-2`, or are those that fit best, which is marked with a `*`.
  In a modulated crystal the sums are functions of t, and `--plot` draws them. R0 and B come from I. D. Brown's table of 2020, as
  the IUCr distributes it; `--parameters` takes another one. Of several values for a pair the first is used, and those the table calls
  unchecked only without another, which is then said. The table is copyright of I. D. Brown: it may be passed on, without a fee and for
  non-profit purposes, with the notice at its head. The sums mean little for organic molecules, and an
  O-H distance from X-rays is too short, so that hydrogen comes out too high.
- `distances --hydrogen` lists hydrogen bonds D-H...A: H...A shorter than the van der Waals radii less 0.12 A, D...A shorter than these
  plus 0.5 A, and an angle above 100 degrees. D is N, O, F, S or Cl; `--donors C` adds others.
- `refine` writes the bonds, the angles and, for a single crystal, the extremes of the difference map into the CIF.
- Those extremes, and the root mean square, are printed twice. The first figures are of the plain difference map. For the second, in
  the CIF, each reflection counts with Fc^4 / (Fc^4 + 4 sigma^2), so that weak ones, which carry mostly noise, count less. These come
  within about 0.05 e/A^3 of what SHELXL reports, which seems to do something like it: this was inferred from its results.

### Torsion angles, planes and stacked rings

```
aperiodic tables job.yaml                                  # what the project asks for, or all torsion angles and rings
aperiodic tables job.yaml --torsions C1 C2 C3 C4 C5        # along a chain
aperiodic tables job.yaml --plane N1 "N1 7_555" C1 --off S1
aperiodic tables job.yaml --of C1 "O2 2_655" --of N1 C1 N2 --of C7      # a distance, an angle, a chiral volume
aperiodic tables job.yaml --rings 4.5
```

- An atom with a symmetry code, `"N1 7_555"`, is an equivalent one, by the numbers that `distances` prints.
- A torsion angle A-B-C-D is positive if, seen from B to C, A has to turn clockwise to cover D. All of them are those with a bond B-C up
  to 1.9 A and angles up to 170 degrees at its ends, without hydrogen; `--with-hydrogen` adds it.
- A plane has the smallest sum of squared distances from its atoms, which all count the same. Its equation goes with fractional
  coordinates. The atoms marked `*` define it; `--off` lists others. Planes one after the other get the angle between them.
- Rings are the flat ones of five and six atoms. Two are stacked if their centres are closer than the distance given and
  their planes within 30 degrees of parallel; the shift is how far one centre slid along the plane of the other.
- The chiral volume is that of an atom with three neighbours beside hydrogen, taken in the order of their names.
- All have esds from the full covariance matrix and the cell's. In a modulated crystal they are functions of t, given as mean,
  smallest and largest.

What stands in the project goes into every CIF that `refine` and `publish` write:

```yaml
tables:
  torsions: all                                   # or a list of chains, [[C1, C2, C3, C4], ..]
  planes:
    - {atoms: [C1, C2, C3, C4, C5, C6], with: [N1]}
  values: [[C1, "O2 2_655"], [N1, C1, N2], [C7]]
```

`import-shelx` reads SHELXL's CONF, MPLA and RTAB into this block, and `export` writes them. A few differences: RTAB's names of the
quantities are lost, and SHELXL's HTAB is not needed, because hydrogen bonds are always listed.

### Densities of maximum entropy

```bash
aperiodic entropy job.yaml --plane O1 C1 O2
aperiodic entropy job.yaml --prior atoms --baymem job.BayMEM        # only the input file for BayMEM
```

A Fourier map cuts off at the last reflection and shows ripples for it. The density of maximum entropy is the smoothest one, always positive, that agrees with
the observed structure factors to chi^2 = 1 per reflection (`--aim`), with the phases of the model. It works for the same data as `fourier`, in 3D
and in superspace, takes the same options for maps and drawings, and for neutrons splits the density into a positive and a negative one if there
are negative scattering lengths. Where chi^2 cannot be reached, because the data contradict each other or the model's phases, it stops and says how
far it came. From a powder the uncertainties include the overlap of peaks and the misfit of the pattern. `--prior atoms` starts from the free atoms instead of a flat
density, `--weighting 4` gives low orders more weight, as is usual for accurate X-ray data.

### Where the atoms are: probability and potential

A Fourier map shows the data. `aperiodic probability` shows what the refined parameters say: the joint probability density of all atoms, with their
anharmonic terms and occupancies, at one t in a modulated structure.

```bash
aperiodic probability job.yaml --plane Ag1 S1 Sb1                    # a plane through three atoms
aperiodic probability job.yaml --path Ag1 Ag1:-y,x-y,z+1/3            # along the way from one site to the next
aperiodic probability job.yaml --path Ag1 Ag2 --temperature 300       # as a potential, in meV
```

The potential is -kT ln(p/p_max), which is right for atoms of one kind that move classically and by themselves; `--atoms` limits it to
those. It is as good as the density: where that is very low or negative nothing is given, and a barrier through such a place should not be trusted.

### Cavities and channels

```bash
aperiodic voids job.yaml                                    # what a ball of radius 1.2 A can reach
aperiodic voids job.yaml --without Ow --probe 1.4           # without the water that is in there
aperiodic voids job.yaml --radii O=1.35 Si=1.35 --map job.xsf
```

The atoms are balls of their van der Waals radii, or those of `--radii`. For the space between them the command gives

- the largest sphere that fits anywhere, and the largest that gets from cell to cell without end, with the directions in which it does;
- every connected cavity that a ball of radius `--probe` can sit in: its volume, the part that the ball's centre can reach, its widest place, and
  whether it is closed, a channel along [u v w], a layer or open in all directions. Cavities related by symmetry are listed once, with their number.

The volume is all that the ball sweeps, which is what programs for disordered solvent call the solvent accessible volume. A ball that sits in a cavity need not
have a way in from the next one, so a closed cavity can hold a molecule that never leaves. Occupancies are ignored: of disordered parts leave all but one out
with `--without`. The largest sphere is refined off the grid. The rest is as good as the grid (`--step`): halve it to see how much changes.
`--map` writes the distance of every point from the nearest atom's surface, for VESTA or another viewer: its surface at the ball's radius bounds the places
of the ball's centre. A modulated structure is taken by its average atoms, which is then said.

### A solvent without order

```bash
aperiodic solvent job.yaml                       # writes job_solvent.yaml and job_solvent.fab
aperiodic refine job_solvent.yaml                # goes on with them
```

The voids of a crystal often hold a solvent with so little order that atoms do not describe it. `solvent` finds its scattering from the data instead, with the
method of van der Sluis and Spek (*Acta Cryst.* A46, 194, 1990) that is known as SQUEEZE: the density that the atoms leave over is kept in the voids and set to
zero elsewhere, which gives better phases, and so on until it stays. This takes turns with a refinement of the atoms until both have settled. For every void it
gives the volume and the electrons (for neutrons the scattering length in fm), and the structure factors of the solvent go into a file with the lines
`h k l A B`, which the project names:

```yaml
solvent: {file: job_solvent.fab, voids: [{x: [0, 0.5, 0.25], alike: 4, volume: 118.6, scattering: 20.3}]}
```

| key | |
|---|---|
| `file` | the structure factors, h k l A B, in electrons (fm for neutrons); equivalents need not be there. SHELXL's .fab files are of this kind |
| `scale` | a factor for all of them (1) |
| `U` | an additional displacement parameter in A^2: a factor exp(-8 pi^2 U sin^2(theta)/lambda^2) (0) |
| `inverted` | `true`: they were found with the other hand of the structure. `hand` sets this |
| `voids` | what `solvent` found, for `publish`; it does not enter the calculation |

- **Finish the ordered part first**, with its hydrogens and its disorder. Whatever is missing there counts as solvent if it is in a void, and spoils the phases if it
  is not. Do not remove a solvent that has order, or half of it: a model with atoms says more.
- The electrons tell what may be in there: water has 10, methanol 18, acetonitrile 22, ethanol 26, acetone 32, tetrahydrofuran 40, dichloromethane 42, dimethyl sulfoxide 42,
  hexane 50, toluene 50, chloroform 58. A small molecule takes about 40 A^3 as water and 100 to 200 A^3 as toluene or hexane. Say in the paper what was assumed.
- **The strong reflections at low angles carry most of it.** A few that are missing, behind the beam stop for instance, make the electrons uncertain, because their values can
  only be taken from the model; the command says so.
- The voids are those of `voids`, with the same radii, `--probe` and `--step`; those under 20 A^3 are left out (`--smallest`).
- The refinement keeps the structure factors as they are. After larger changes of the model run `solvent` again: it starts anew, from the atoms.
- The structure must be an ordinary one with one set of data. Twins are allowed; every reflection counts by the share of the domain.
- `import-shelx` reads ABIN with its .fab file, `export` writes them, and `publish` describes the voids and puts the file into the CIF.

### Films of modulated structures

```bash
aperiodic movie job.yaml --along a --cells 3 3 1 -o job.gif
```

lets the phase t run through one period. The picture is the one of the Structure tab, where *Play* does the same. `--vector 2` moves the
second of several modulation vectors, `--complete` draws whole molecules.

## Another description of the same crystal

`aperiodic transform` writes a project in other axes, with another origin or another q, with its data, twin laws, links and restraints.

```bash
aperiodic transform job.yaml --axes a-b,a+b,2c --origin 0,1/2,1/4 -o new.yaml
aperiodic transform job.yaml --q 0,1.27,0                     # the same satellites, counted from another main reflection
aperiodic transform job.yaml --subgroups --index 4            # list them
aperiodic transform job.yaml --group 7 --twin                 # the seventh of the list, its lost operations as twin laws
```

A larger cell alone changes nothing in the calculated intensities: the lost lattice translations become centring operations. `--group` is what
lowers the symmetry; atoms that are no longer equivalent are written one by one, `O1_2`, and can then be refined apart. They start at equal
positions, where the derivatives of the distortion may vanish, so move one a little.

### The standard setting, and the equivalent descriptions

```bash
aperiodic transform job.yaml --standard -o standard.yaml      # the setting of International Tables A
aperiodic transform job.yaml --group 7 --standard             # the same for a subgroup
aperiodic transform job.yaml --equivalent                     # the other origins and axes with the same operations
aperiodic transform job.yaml --equivalent 3 -o other.yaml     # the third of them
```

`--standard` takes the second origin of a centrosymmetric group that has two, hexagonal axes for a rhombohedral lattice, and the unique axis b. A magnetic
structure goes to the setting of the tables by Belov, Neronova and Smirnova (BNS), whose cell is that of the lattice without the primed translations; its atoms keep their
moments. A modulated structure has to be transformed by hand.

Most structures can be described in several ways with exactly the same operations: in P m -3 m the atom at 0,0,0 may as well be at 1/2,1/2,1/2.
`--equivalent` lists them all, with the coordinates of the first atoms and their Wyckoff letters. It also says along which axes the origin is free,
and if the mirror image is another crystal.

### What the tables say about a group

```bash
aperiodic group Pnma                          # a space group, by symbol or number
aperiodic group 62.448                        # a magnetic group, by its BNS or OG number or symbol: "Pn'ma'"
aperiodic group job.yaml                      # the group of a project or CIF, in its own axes, and its atoms
aperiodic group 62.448 --at 0,1/4,0.13        # site symmetry, allowed moment and equivalent points of one place
```

It prints the names, every operation with what it is and where, the Wyckoff positions with their site symmetry, the moment that each position
allows (`--points`: at each of its points), and the reflection conditions:

```
    4 c  m         x,1/4,z  0,my,0
magnetic reflections are possible for
  h 0 0     h=2n
  0 k 0     k=2n+1
  0 0 l     l=2n
```

- `2 (0,1/2,0) [0 1 0] 0,y,0` is a twofold screw axis: the translation along it, its direction and the points it lies on. A glide plane has the
  direction of its normal; it is called a, b or c if it moves by half of that axis, and otherwise g.
- Moments are given along the axes a, b and c, in Bohr magnetons, as in a project. A space group by its ordinary name says nothing about moments; the magnetic
  group with the same operations and no primes is 62.441, for example.
- Of equivalent zones only one is listed, and a condition that follows from those above it is left out. Magnetic conditions are for neutrons, which see only the
  moment across the scattering vector. They hold for any atom; a special position can make further reflections vanish.
- Everything is worked out from the operations, so any setting will do.

### Which properties the symmetry allows

`aperiodic tensor` prints the tensors of physical properties as the point group leaves them, by Neumann's principle:

```bash
aperiodic tensor 62.448                                  # all properties, and how many components each has free
aperiodic tensor job.yaml piezomagnetic                  # one of them, for the group of a project or CIF
aperiodic tensor 136.499 piezomagnetic --domain="x,y,z'" # and in the domain with all moments turned round
aperiodic tensor "P 31 2 1" elastic "V[V3]"              # any other kind by its Jahn symbol
```

```
magnetic group Pn'ma' (BNS 62.448; OG 62.8.509 Pn'ma'), type III (primed rotations, no primed translation)
axes: x along a, z along c*, y perpendicular to both
magnetisation, 1 free; net magnetic moment: M_i
   0 M2  0
```

- The properties are polarisation, magnetisation, toroidal, dielectric, gyration, hall, magnetoelectric, piezoelectric, piezomagnetic, elastic and photoelastic.
  A name such as `dielectric` stands for every property with that symmetry: thermal expansion and strain too.
- In a Jahn symbol V stands for each index, `[V2]` for two that may be exchanged, `{V2}` for two whose exchange changes the sign, `a` in front for a property
  that changes sign with time and `e` for an axial one.
- A group without magnetic order contains time reversal itself, so magnetisation, Hall, magnetoelectric and piezomagnetic effect are zero. For a magnetic crystal
  give the magnetic group, or a project with moments. Of a modulated structure the rotations count.
- Components are those of the tensor in x, y, z. Two symmetric indices share a column (23, 13, 12) without the factors of 2 that matrix notation adds to some of them.
- `--domain` takes an operation of the parent group that was lost, in the axes of the group: `-y,x,z` for a tetragonal parent, `1/2x-3/2y,1/2x+1/2y,z` for the
  C-centred cell in a hexagonal one. The letters mean the same numbers as in the first domain, so it shows which components change sign or place.
- Symmetry says what may be there, not how large it is: an allowed moment can be too small to be seen, and often is in a canted antiferromagnet.

### All magnetic structures of the spin groups

`magnetic` above goes through the representations of the space group. `spin-models` starts from exchange instead: it finds every
spin group in which **all atoms of a site have moments of one size**, turns each pattern into the directions that symmetry singles out in the crystal, and writes a project for each.
These are few, also where the moments lie in a plane or in no plane, or where the magnetic cell has several propagation vectors:

```bash
aperiodic spin-models job.yaml --atoms Mn=Mn2+                              # the magnetic cell is that of the crystal
aperiodic spin-models job.yaml --atoms Co=Co2+ -k 1/2 0 0 -k 0 1/2 0        # the cell of these vectors
aperiodic spin-models job.yaml --atoms Co=Co2+ --times 4 --kinds non-coplanar   # every cell of 4 primitive cells
aperiodic spin-models job.yaml --atoms Mn=Mn2+ --seen 1,0,1 --absent 0,0,1 --moment 3 -o models
```

For MnTe:

```
magnetic cell that of the crystal: 1 primitive cell, 2 magnetic atoms, 24 rotations keep it
    1  collinear, no moment turns in P-3m1; free: 1 Mn
       1.1    BNS 194.268 P6_3'/m'm'c, along [0 0 1]
       1.2    BNS 63.462 Cm'c'm, along [1 -1 0]
       1.3    BNS 63.457 Cmcm, along [0 1 0]
       and 3 between these, with a free angle: --angles
```

- **1, 2, ... are the spin groups.** They tell how the moments lie to each other. "No moment turns in" names the operations of the crystal that leave
  every moment as it is; "free" counts the patterns of each site whose sizes a refinement has to find.
- **1.1, 1.2, ... are the directions in the crystal.** Spin-orbit coupling chooses among them, and it is weak. At these directions its energy is stationary whatever the
  coupling is, because a magnetic group fixes them; so one of them is the first guess. The energy may also have its minimum between two of them:
  `--angles` lists these lower groups too, with the angle as a parameter `turn` in degrees.
- **Some directions in the list have a free angle all the same**: four of the eight for a triangle of Mn3Sn, whose group lets the plane of the moments tilt. The published method
  lists them, so they are here too. "The magnetic group of 1.1 again" marks a direction with the same magnetic group as an earlier one.
- **In the projects** the moments are sums of a few sizes, `M_Mn` (or `M1_Mn`, `M2_Mn`, ...), by `refine: equations`, wherever the magnetic group alone would leave more free. That
  is what makes the moments equal. To see whether the data want more, refine the same model with `--relaxed` and compare R and the number of parameters.
- **`--seen`** leaves out what cannot have a magnetic reflection that was seen, **`--absent`** says which models explain a missing one. Both are in the indices of the nuclear cell and hold for all domains.
- **Several labels after `--atoms`** order together. A site that the magnetic cell splits into parts gets a size for each part, `Mn(1)` and `Mn(2)`.
- **What is not in the list**: moments of different size on one site, such as a wave of moments or a cell with half of its atoms without a moment, and incommensurate structures.
  `magnetic` finds these. Equal intensities for two of these models are possible; a powder often cannot tell the direction in a hexagonal or cubic plane.
- The next step is to refine each project, or to look at the calculated patterns; the best one can go to `spin` and to `export .. magcalc`.

The method is that of T. Nomoto, K. Shinohara, H. Watanabe and R. Arita, Phys. Rev. X (2026), doi 10.1103/8n3w-h2t1. They
start from tables of groups; here the patterns come from the permutations of the magnetic atoms by the operations. For the crystals that the paper counts, the numbers are the same.
The list here can be longer: it has the patterns that mix several arrangements, such as canted ones, which the paper leaves out, and in crystals of low symmetry more directions.

### Without spin-orbit coupling: spin groups and altermagnets

A magnetic group turns the moments together with the crystal. Exchange does not care how the moments lie in the crystal, only how they
lie to each other, so as long as spin-orbit coupling is weak the symmetry is higher: a *spin group*, whose operations turn
the moments by themselves. `aperiodic spin` finds it from a magnetic structure and puts what it allows beside what the magnetic group allows:

```bash
aperiodic spin job.yaml                                  # a project, or a magnetic CIF
aperiodic spin canted.mcif --moments 0.2                 # leave a canting of up to 0.2 uB out of account
aperiodic spin job.yaml --operations                     # every operation, and what it does to the moments
aperiodic spin job.yaml --tensor spin-current --tensor "[V2]M"
```

```
moments: collinear, moments along [0 0 1]
kind: altermagnet, d wave
spin group, without spin-orbit coupling
  symmetry of the crystal in it            136  P4_2/mnm
  of this, without any turn of the moments  65  Cmmm
...
  d wave: up - down = A*(kx*ky)
    no splitting in the planes through k = 0 across (0 1 0), (1 0 0)*
    largest near the direction (1 1 0)
```

- **Kind.** A collinear antiferromagnet has bands without a splitting if a translation or the inversion takes the moments up into those down.
  If only a rotation or a mirror does, it is an *altermagnet*: its net moment is zero and its bands are split all the same, with a sign that changes across 2 (d wave), 4 (g) or 6 (i)
  planes. The planes without a splitting and the direction near which it is largest are in the indices of the reciprocal lattice. The magnons of a collinear magnet
  follow the same rule: this is where neutrons should look for the two branches. Symmetry does not say how large it is.
- **Not collinear.** The splitting is then a vector. The list has the lowest even and the lowest odd wave: a coplanar structure may have an odd one only across its plane.
  Odd waves go up to the ninth order: p, f, h (5) in tetragonal crystals, j (7) in hexagonal and l (9) in cubic ones.
- **Free moments.** What a refinement may leave free if exchange alone holds the order, against what the magnetic group leaves free. The lines `Mn2.mx, .my, .mz = ...`
  tie atoms that the magnetic group does not; they can go under `refine: equations` to fit with fewer parameters.
- **Reflections.** The conditions are for the present direction of the moments, so what vanishes only because they lie along Q counts too.
  A magnetic reflection with a `*` that the spin group forbids and the magnetic group allows shows what spin-orbit coupling does, a canting for instance.
- **Properties.** An index M belongs to spins and turns with them, V to the crystal. `spin-current` changes sign with the moments, `spin-hall` does not. An anomalous Hall
  effect without spin-orbit coupling needs moments that are not in one plane.
- The symmetry is searched with two tolerances, `--places` for atoms and `--moments` for moments. The refined moments of a real structure are canted a little;
  if the kind comes out as less symmetric than you expect, raise `--moments` above the canting.
- The program names the group by the two space groups in it and its index. There is no number from the lists of spin groups, whose last figure needs their tables.
- Give an incommensurate structure as a commensurate one close to it.

### Planes, slabs and chains: layer and rod groups

A plane through a crystal keeps the operations that leave it where it is: one of the 80 *layer groups*. It is the symmetry of a surface slab, of an interface or a twin
boundary at that height, and of a two-dimensional crystal. A line keeps one of the 75 *rod groups*: a chain, a channel, a dislocation.

```bash
aperiodic section 194 --plane 0,0,1                      # every height of the planes (0 0 1) of P 63/m m c
aperiodic section rutile.cif --plane 1,1,0               # with a structure: the atoms in each plane too
aperiodic section 194 --plane 0,0,1 --at 1/4 --operations
aperiodic section 136 --line 0,0,1                       # every place of the lines along [0 0 1]
aperiodic section monolayer.cif --slab                   # the layer group of a slab in a cell with empty space
aperiodic group "layer 78"                               # operations, positions, reflection conditions
aperiodic tensor "layer 78" piezoelectric                # and what properties it allows
```

```
space group 194, P 63/m m c
planes (0 0 1): z = s; after 1 in s, 7.8294 A, the same comes again
  s          layer group        faces      axes; origin   equivalent planes
  0          72 p -3 m 1        alike      a, b; 0,0,0    1/2
  1/4        78 p -6 m 2        alike      a, b; 0,0,1/4  3/4
  any other  69 p 3 m 1         different  a, b           3
```

- **Height.** s = h x + k y + l z. A plane at a special height has operations that turn it over, so a slab with its middle there has two equal faces: no dipole across it, and
  one surface to calculate instead of two. In the example a slab of MoS2 has its middle at 1/4 (an odd number of sandwiches) or at 0 (an even number). For all other heights the faces differ;
  the last column then counts the equivalent planes.
- **Axes and origin** are those of the layer group in the axes of the crystal. To list its positions use `group "layer 78"`; z is measured from the plane and does not repeat.
- **`--slab`** is for calculations and monolayers written in a cell with empty space above them, often in P 1. The symmetry that the atoms have to within `--shift` (0.05 A) is found first, then the operations that
  hold for the slab alone. `--plane` says what it lies across (0,0,1). A cell without at least `--empty` (4 A) of space is reported.
- **Lines** go through a point; `x,2x,0` in the list means every point of that kind. If the ends are different the line is polar.
- `group "rod 38"` gives the positions of a rod group. Their letters are ordered by the rule that holds for the layer groups; they were not compared with another program.
- Rod and layer groups are known by their number or by the symbol of the standard setting, such as `"layer p 4/n m m"`.
- Moments are left out: the groups are those of the crystal without time reversal.

### Vibrations: infrared, Raman, neutrons

`aperiodic phonons` sorts the lattice vibrations by symmetry. It needs the structure and no forces:

```bash
aperiodic phonons quartz.cif                               # the modes at k = 0 and the Raman tensors
aperiodic phonons quartz.cif --porto "z(xy)-z" "x(zy)-x"   # which of them these polarisations show
aperiodic phonons si.cif --neutron 0,0,4.3 0,0,2.3         # which phonons neutrons see at these points
aperiodic phonons si.cif -k 0,0,1 --qmax 5                 # and at all points of one k up to |Q| = 5 1/A
aperiodic phonons cubic.cif --to tetragonal.cif            # what the modes become after a transition
```

```
k = (0 0 0): 27 modes, 18 frequencies
  modes     each  number   Si   O
  A1 (GM1)     1       4    1   3  Raman
  A2 (GM2)     1       5    2   3  infrared; 1 acoustic
  E (GM3)      2       9    3   6  infrared, Raman; 1 acoustic
```

- `each` is the number of modes with the same frequency and `number` how many such frequencies there are, with the part of each atom. At k = 0 the symbols are
  Mulliken's, with the [standard name](#standard-names-of-the-representations) in brackets. Two representations that have one frequency because forces are real
  share a line.
- Where books differ on symbols: x is along a, y perpendicular to it and z along c*, or along the twofold axis of mm2. B1 of 422 and 622 keeps its sign under the
  twofold axis along a. In other settings of an orthorhombic group B1, B2 and B3 change places.
- Each Raman tensor belongs to one partner of a degenerate mode. The letters are free numbers, not the same ones in different modes. The choice of
  partners, and so signs, is a convention; intensities do not depend on it.
- `--porto` takes ki(ei es)ks: the direction and polarisation of the light, then those of what is seen. x' and y' are x and y turned by 45 degrees.
  The intensity of a degenerate mode is the sum over partners. For infrared modes TO and LO say how the dipole stands to the phonon, whose direction
  is ki - ks.
- `--neutron` and `--qmax` give each representation's share of the sum of |F|^2 over all modes at Q, with F the sum of b/sqrt(m) (Q . e) exp(-2 pi i Q . x).
  This share does not depend on the forces, and 0 means that no phonon of this kind scatters there: a choice of zone can separate branches that have
  nearly the same energy. How the share divides among several modes of one kind does depend on the forces. The factors 1/frequency, of
  temperature and of Debye and Waller are left out.
- `alike` counts the points of the list that symmetry makes equal. At k = 0 acoustic modes are part of the sum.
- `--to` finds the cell of the second structure as [`aperiodic modes`](#a-distorted-structure-as-symmetry-modes) does (`--axes` and `--origin` give it), and
  lists what every mode of the parent becomes, those of other k that the larger cell brings to k = 0 included, and what light sees of it for the first time.
- Moments are not taken into account, and modulated structures are refused.

### Are two structures the same?

`aperiodic compare` lays the second structure on the first, whatever cells, origins and equivalent coordinates the two files use:

```bash
aperiodic compare first.cif second.cif
aperiodic compare first.cif second.cif -o second.yaml         # the second in the axes of the first
aperiodic compare srtio3.cif batio3.cif --replace Ba=Sr       # of the same type?
```

- It prints the axes and the origin that make the second like the first, whether their groups are the same, how the cell is strained, and how far every atom is
  from its partner. The distances are measured in the cell of the first, so the strain is not part of them.
- *S* is the degree of lattice distortion: the root of the sum of the squared principal strains, divided by 3. Values below 0.01 and distances below 0.1 A are what two
  determinations of one structure or a change of temperature give; distances of 0.3 A and more mean another arrangement.
- Moments are compared too. The moments all turned round are the other domain of time reversal, and count as the same. `--nuclear` leaves the moments out.
- If only the mirror image fits, the crystal is of the other hand, and the program says so.
- Different elements may stand for each other if their numbers agree, by themselves or as `--replace` says. The primitive cells must hold
  the same number of atoms: a superstructure is compared with its parent by `aperiodic modes`.
- `--lattice 0.2` allows lattices that are less alike: the lengths of the primitive cells may differ by this part after both have the same volume.

### A superstructure as a modulated structure

A structure solved in a supercell often needs far fewer parameters as a modulated one, because the superspace group ties together
atoms that no operation of the supercell does. `--modulated` writes it so, and `--supercell` goes the other way:

```
aperiodic transform job.yaml --modulated                        # the strongest q, the shortest axes that fit
aperiodic transform job.yaml --modulated 0,2/5,0 --axes a,b/5,c # this q, by this basic cell
aperiodic transform job.yaml --modulated --harmonics 1 --tolerance 0.05
aperiodic transform job_modulated.yaml --supercell              # an ordinary structure again
```

- The atoms that nearly repeat with the basic cell become one atom with waves through all their positions, U, occupancies and moments. An atom that some
  of the cells lack gets a crenel; its edges are only known to lie between two cells. Without `--harmonics` the structure stays the same,
  and the command calculates |F| of both and says how far they agree.
- It then looks for operations of superspace that the supercell does not show. `--tolerance` says how far, in A, the atoms may be from them; after a refinement take something like
  the esds of the positions, 0.01 to 0.1. The atoms are averaged over what is found, so |F| changes a little. Compare the refinements of both: if the waves tell all, the R factors
  are hardly higher with many parameters fewer. `aperiodic rank` puts them side by side.
- U that differ from cell to cell by less than a fifth of the tolerance (in A^2) are averaged. If they differ by more they get waves, which `--harmonics` or a larger tolerance avoids.
- The project has `commensurate: {t0: ...}`. For a structure that is in truth incommensurate take this line out, give the measured q, and give the data their
  satellite indices. The indices of single-crystal data go on through `transform` in the block `data`; a powder pattern needs nothing, and where the positions
  are refined the waves of displacement join them.
- Restraints, riding atoms, twin laws, and what `refine` says of single atoms are not carried over; the command names what it left out.
- Only one q is possible. If none tells the basic cells apart, choose a larger basic cell, for example `--axes a,b/2,c` in place of `a/2,b/2,c`.

### Subgroups that explain a pattern

Lines that the space group of a model forbids can mean a lower symmetry with the same cell. `--subgroups --lines` counts, for every subgroup, how many of the lines
fitted by `aperiodic lines` it explains and how many it allows in their range:

```
aperiodic lines pattern.yaml --limits 15 80 -o found
aperiodic transform model.yaml --subgroups --lines found.yaml
```

The best candidate explains all lines, allows few more, and has the highest symmetry of those that do. If the lines lie nowhere in the lattice of the model, look for
a larger cell (`--axes a,b,2c`) or for a second phase.

### A symmetry that was overlooked

`aperiodic symmetry` finds the space groups of higher symmetry that a structure has when each atom may move by up to `--shift` (0.5 Angstrom) and the axes may change by up to
`--cell` (0.02 of their length). It lists all of them with the shifts that they need, also those that need a smaller or a larger conventional cell:

```
aperiodic symmetry job.yaml                                 # the list; the highest are marked with *
aperiodic symmetry job.yaml --take 1 -o higher              # the atoms of the first, and its project
aperiodic symmetry job.yaml --shift 0.1 -o higher           # a project for each group that needs less than 0.1 A
```

The projects hold the structure averaged over the operations of the group, with its data, ready to be refined and compared with the lower symmetry. Look at the shifts:
an overlooked symmetry needs a few hundredths of an Angstrom, about the errors of the coordinates, while a tenth and more is a real distortion of a higher parent, such
as that of a ferroelectric. A group is not listed if the structure averaged over it has even more symmetry, for then that one stands in the list. Modulated and
magnetic structures are not tried. When the cell becomes smaller, the reflections of a single crystal must be indexed again; the patterns of a powder go along.

## Other programs

### Opening CIF files

```
aperiodic import-cif structure.cif job.yaml [--block NAME] [--ions Fe1=Fe3+] [--radiation neutron]
```

reads cell, symmetry, atoms, U or B, Gram-Charlier tensors, up to three modulation vectors with waves of position, U, occupancy
and moment, crenels, and magnetic structures. Without a list of operations it takes the space-group symbol, and says which
origin that means. Reflections in the file (`_refln` with F^2, or SHELXL's `_shelx_hkl_file`) are written
beside the project. The number of atoms of each kind in the cell is checked where the file gives it. For a phase of a powder, copy `cell`,
`symmetry` and `atoms`. A moment without a charge on its atom gets the form factor of the neutral atom: name the
ion with `--ions`. Refused: waves given as modulus and phase, and rotation or
orthogonalised functions. All 24 CIFs among Jana's examples open, three of them after a fault that the program names. msCIF files of
other programs were not at hand.

### Opening SHELXL jobs

```bash
aperiodic import-shelx a.ins a.hkl job.yaml
```

See *Molecules* for the instructions that are understood.

### Opening Jana files

```
aperiodic import-jana structure.m50 project.yaml
```

reads the `.m50`, `.m40`, `.m41` and `.m90` files of a Jana2020 structure (Jana2006 used the same files) and writes a project
with its data beside it. It takes single crystals and powders (constant wavelength and time of flight), in 3D and
(3+1)D, single crystals up to (3+3)D, nuclear and magnetic, twins, several phases, the refinement flags, and the ties made with `restric`,
`keep`, `equation` and `fixed`. What a project cannot hold is listed at the top of the file and on the screen.
Commensurate structures and HKLF 5 data are read. With `overlap N overdiff A`, satellites up to order N that are less than A degrees
apart are written as one spot.
Projects for dynamical electron diffraction (`.m42`) are read if Jana calculated them dynamically, with their Bethe
potentials, and twins whose laws are whole numbers.
Powders may have several modulation vectors, with Jana's choice of satellites, and several data blocks with different
radiation, and each with a cell of its own (no file of Jana's with that was at hand). Data blocks of single crystals
become one set of data for each radiation and wavelength, X-rays and neutrons for example, each with its own scales, extinction and
twin fractions; blocks of the same kind go into one set, with the extinction and twin fractions of the first. `--block Block2` takes one
alone, which is needed where one of them is of electrons. A crystal may have any number of scales, also as a twin.
Refused, with the reason: magnetic atoms in rigid molecules (Jana2020 itself gives the same moment there whatever the
file says), dynamical twins with separate lattices or HKLF 5 data.
Rough surfaces, `illum`, `focusBB`, flat-plate absorption, Jana's mosaicity and refined frame orientations are left out,
and the import says so.
Molecules become ordinary atoms (C1a and C1b in the first and second position) with `rigid` blocks, and commands on
the atoms of the model are repeated for each position. Their TLS tensors and every kind of wave, of the molecule and of
its atoms, are read, in composites and in mixtures too.

### Opening GSAS-II files

```bash
aperiodic import-gsas PbSO4.gpx PbSO4.yaml
aperiodic import-gsas OH_00.fxye 11bmb.instprm CuCr2O4.cif CuO.cif start.yaml       # data, instrument, phases
aperiodic import-gsas bank.instprm rutile.EXP simulated.yaml                        # without data, for `simulate`
```

- From a `.gpx` it takes the powder patterns with their limits, background with its peaks, Debye terms and fixed points, the instrument, size and
  strain, preferred orientation, phases with their moments, constraints, and what was being refined. `--pattern` chooses some of the patterns,
  `--bank` one bank of a file.
- `.instprm`, GSAS's `.prm` and `.EXP` are read too. Several patterns take one instrument file each, or one for all.
- What it does not carry over is printed. That is so for rigid bodies (`aperiodic body` makes them again), textures in spherical harmonics and a
  pattern of the empty container. Single-crystal data are not read. Sizes and strains become the widths `X` and `Y`.
- A `.gpx` is a file of Python's `pickle`, which can hold commands. Only numbers, text and lists are read from it; nothing in it is run.

### Structures from PDB, XYZ, RRUFF and RMCProfile files

```bash
aperiodic import-structure quartz.txt quartz.yaml                 # a DIF text of RRUFF or the American Mineralogist
aperiodic import-structure molecule.xyz job.yaml --cell 7.1 8.3 11.9 --group "P 21 21 21"
aperiodic import-structure box.rmc6f mean.yaml                    # all atoms of the box in one cell
```

The new project has no data. These files say little, so look at the notes on the screen:

- **RRUFF** files name the space group but not its origin. Where there are two, the one that keeps the atoms further apart is taken.
- **XYZ** files need `--cell`, unless they carry a `Lattice`. Without `--group` the structure has no symmetry.
- **RMCProfile** boxes are laid into one cell: the mean place of each atom and how far it spreads. `aperiodic symmetry` then finds the
  group. `--whole` keeps the box as it is.

### Files for SHELXL, SHELXT, SIR, FullProf and ISODISTORT

```bash
aperiodic export job.yaml shelxl            # .ins and .hkl
aperiodic export job.yaml shelxt            # the same without atoms
aperiodic export job.yaml sir               # .sir and .hkl
aperiodic export powder.yaml pcr            # .pcr and .dat for FullProf
aperiodic export magnet.mcif pcr            # .pcr of a structure from a CIF or magnetic CIF
aperiodic export job.yaml cif               # the model as it stands, for ISODISTORT and others
aperiodic export job.yaml pdb               # the same for programs that draw molecules
aperiodic export powder.yaml xye            # the measured patterns: position, counts, uncertainty
aperiodic export powder.yaml fxye           # the same for GSAS and GSAS-II, constant wavelength only
aperiodic adopt parent.yaml distorted.cif new.yaml --ions Fe1=Fe3+
```

What a file cannot say, such as a modulation in a SHELXL file, is listed on the screen or refused. `adopt` goes the other way: it
takes the symmetry, the moments and the displacements from a CIF of a distorted or magnetic structure, as ISODISTORT writes it, and keeps
the data, displacement parameters and settings of the parent. The relation of the two cells is read from the comments of
ISODISTORT; for other files give it with `--axes a-b,a+b,2c` and `--origin`. SHELXL files were checked by reading them back. None of these
programs was run here.

A `.pcr` for FullProf holds every phase with atoms, or the one that `--phase` names:

- A magnetic structure becomes one phase with nuclei and moments together (`Jbt` 10, `Isy` 2). Its magnetic space group is written with
  all operators and centring vectors, so that it works in any setting. Moments are in Bohr magnetons along a, b and c, as in Aperiodic. This needs a
  FullProf that knows magnetic space groups; the layout is that of versions 7.30 and 7.95.
- An ordinary space group is written by its symbol. Where the symbol could mean two origins, or no table lists the setting, the file
  lists the operators.
- With a powder of constant wavelength the file has its profile, limits and excluded regions, and `.dat` has the counts with their
  uncertainties. Scales and a background of six terms are refined; the rest waits for you to set the codes. Refine the background first, because the
  one of the project isn't carried over. `--pattern` takes another pattern than the first.
- Without data the file simulates a pattern, with the wavelength of the project or the CIF, or 1.5 A.
- Commensurate structures are written as supercells. Incommensurate ones are refused.
- Not in the file: preferred orientation, strain and widths with directions, absorption, rigid bodies and restraints, multipoles. Magnetic
  atoms get isotropic displacements. Each file lists on the screen what it left out.
- The form factor of a magnetic ion is <j0> alone (`MCU2`), or with <j2> for a trivalent rare earth whose `g` is that of the free
  ion (`JHO3`). Check these names, as FullProf's list doesn't cover every ion.

### Spin waves with pyMagCalc

```bash
aperiodic export magnet_refined.yaml magcalc                      # magnet_refined_magcalc.yaml
aperiodic export magnet.mcif magcalc --spin Cu=1/2 --within 7.2   # from a magnetic CIF, with all bonds up to 7.2 A
magcalc check magnet_magcalc.yaml                                 # then, in pyMagCalc
magcalc run magnet_magcalc.yaml
```

This turns a refined magnetic structure into a project of pyMagCalc, which computes spin waves.

- **What comes from the refinement:** the cell, the places of the magnetic atoms with their ions, the directions of the moments and the propagation
  vector.
- **The symmetry is that of the crystal** without its moments, because that decides which exchange constants are equal. It is found from all the
  atoms, so keep the ones without moments in the model. The cell stays that of your project where its axes have the symmetry.
- **An order with a larger cell** is written as a propagation vector with a turn about an axis: antiferromagnets, helices, cycloids and cones with one
  angle. Helices may be incommensurate. If the moments do not turn about one axis, the whole magnetic cell is written and every bond is listed.
- **Bonds:** one parameter `J1`, `J2` ... for each class of equal bonds, the shortest first, until they hold all spins together in three dimensions.
  `--within` sets the distance instead.
- **The exchange constants are not measured.** The file holds starting values: 1 meV for the shortest bonds and 0.1 meV for others, with
  the sign that suits the refined angles, and adjusted so that every spin rests in its refined direction. Put in your own before you use a result.
  If no such values exist, the screen says so; the order then needs a Dzyaloshinskii-Moriya vector or an anisotropy, which `magcalc symmetry` helps
  to find.
- **Spins:** those of free 3d ions with high spin, Gd3+, Eu2+ and Tb4+ are known. For all others, and for low spin, give `--spin Co=1/2`, by the element, the ion or
  the site. The length of the refined moment is compared with g S on the screen and is not used.
- **`--path`** sets the points of the dispersion: `--path 0,0,0 X=1/2,0,0 0,0,1/2`.

Refused are moments that change their length from cell to cell (sine waves), incommensurate orders with several propagation vectors, and composites: linear
spin-wave theory in pyMagCalc has no exact form for them.

## AI agents and scripts

Everything can be done without the window, and in a form that a program can read.

- **`--json` with any command** prints one JSON object and nothing else, whatever happens: `status` (`completed`, `not converged`, `no result`
  or `error`), `errors`, `warnings`, `data` with the numbers, `files` with what was written, and `report`, the usual text. After a
  refinement the warnings name what to look at before the numbers are believed: parameters that the data do not
  determine or hardly tell apart, bounds that were reached, negative U, atoms too close to each other, S far from 1.
- **`check`** finds every mistake in a project at once and says where each one is. If there is none, it shows the model as built; compare the contents
  of the cell, the density and the shortest distances with the crystal that was meant.
- **`init`** writes a project from a structure (CIF, another project, PDB, XYZ) and data, with a first width of the lines and the
  stages in which to refine: `aperiodic init job.yaml --phase PbSO4.cif --pattern data.xy --wavelength Cu`. With `--example` it makes a small
  project with simulated data.
- **`keys`, `commands`, `manual`** print parts of this manual as text: what a project may hold, the arguments of a command, a section, or what has some words.
- **`guide`** is a short instruction for AI agents: the workflow, the usual mistakes, and how to judge a refinement. `AGENTS.md` in the repository leads
  there too.

**From an AI app.** `aperiodic mcp FOLDER` is a server of the Model Context Protocol over standard input and output, for apps on the same
computer. It has tools to check and write projects, run commands, wait for long ones, and look at pictures. In the settings of the app
it looks like this, with full paths:

```json
{"mcpServers": {"aperiodic": {"command": "/path/to/aperiodic", "args": ["mcp", "/path/to/my/refinements"]}}}
```

The app can name no file outside the folder, and writes only projects itself; the commands write their results beside them, and may replace earlier results.
A project can still name data files elsewhere, so give it only projects that you trust. What the app reads goes to
the company that runs its model: keep data out of the folder that must not leave your computer.

## Commands

`--json` works with all of them, see *AI agents and scripts*.

`aperiodic COMMAND --help` prints the same.

<!-- commands -->

### check

The model as built, the data, and the free parameters.

| argument | meaning |
|---|---|
| `project` | the project file |

### refine

Least squares; writes \_refined.yaml and .cif.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--cycles CYCLES` | the most cycles |
| `-o`, `--output OUTPUT` | output name without extension |
| `--plot` | also draw the fit (.png); of a crystal observed against calculated intensities |
| `--anisotropic ATOM [ATOM ...]` | crystals: give these atoms six U first; '\*' is every atom but hydrogen |

### series

Refine a series of measurements, such as temperatures, one after the other.

| argument | meaning |
|---|---|
| `series` | a file with 'files' and 'starts' |
| `--plot NAME [NAME ...]` | parameters to draw, such as '\*:V' |
| `--table` | only draw and fit again, from series.csv |
| `-o`, `--output OUTPUT` | folder for the results |

### complete

Molecular crystals: tell C, N and O apart and place the hydrogens.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--contents CONTENTS` | the formula, such as 'C9 H11 N O3'; without it nothing says how many hydrogens there are |
| `--isotropic` | leave the atoms isotropic, for few or weak data |
| `-o`, `--output OUTPUT` | the project to write |

### fcalc

List calculated intensities.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--stol STOL` | largest sin(theta)/lambda |
| `--mmax MMAX` | highest satellite order |

### fourier

Density maps: peaks, drawings, and files for VESTA.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--type {difference,observed,calculated,patterson,deformation}` | the coefficients (difference) |
| `--peaks PEAKS` | how many maxima to list |
| `--stol STOL` | largest sin(theta)/lambda to use |
| `--grid GRID` | largest distance between grid points, Angstrom |
| `--phase PHASE` | powder: which phase |
| `--pattern PATTERN` | powder: which pattern |
| `--data NAME` | several sets of single-crystal data: which one |
| `--map MAP` | write one cell of physical space to this .xsf or .ccp4 file |
| `--t T[,T..]` | phase of the modulation, one for each modulation vector, for --map, --plane and sections without x4 |
| `--plane A B C` | draw the plane through three atoms, points x,y,z, or atoms moved by an operation, Ag1:-y,x-y,z+1/3 |
| `--section SECTION` | draw a section along two axes, such as x1,x4 or x1,x2 |
| `--at AT` | centre of the section: an atom or x,y,z |
| `--span SPAN` | width of the drawing in Angstrom |
| `-o`, `--output OUTPUT` | start of the names of the drawings |

### entropy

The maximum-entropy density: the smoothest one that agrees with the data.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--prior {flat,atoms}` | what the density is where the data say nothing: flat, or that of the model's free atoms (flat) |
| `--aim AIM` | chi^2 per reflection to reach (1) |
| `--weighting N` | let deviations count as 1/\|H\|^N, 3 to 5 for accurate X-ray data (0) |
| `--baymem FILE` | only write the input file for BayMEM |
| `--peaks PEAKS` | how many maxima to list |
| `--stol STOL` | largest sin(theta)/lambda to use |
| `--grid GRID` | largest distance between grid points, Angstrom |
| `--phase PHASE` | powder: which phase |
| `--pattern PATTERN` | powder: which pattern |
| `--data NAME` | several sets of single-crystal data: which one |
| `--map MAP` | write one cell of physical space to this .xsf or .ccp4 file |
| `--t T[,T..]` | phase of the modulation, one for each modulation vector, for --map, --plane and sections without x4 |
| `--plane A B C` | draw the plane through three atoms, points x,y,z, or atoms moved by an operation, Ag1:-y,x-y,z+1/3 |
| `--section SECTION` | draw a section along two axes, such as x1,x4 or x1,x2 |
| `--at AT` | centre of the section: an atom or x,y,z |
| `--span SPAN` | width of the drawing in Angstrom |
| `-o`, `--output OUTPUT` | start of the names of the drawings |

### probability

Where the atoms spend their time (j.p.d.f.), and the one-particle potential.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--atoms A,B` | only these atoms, for example those that share a place; without it all |
| `--temperature K` | give the potential -kT ln(p/p\_max) in meV instead |
| `--phase PHASE` | powder: which phase |
| `--t T[,T..]` | phase of the modulation |
| `--plane A B C` | draw the plane through three atoms, points x,y,z, or atoms moved by an operation, Ag1:-y,x-y,z+1/3 |
| `--at AT` | centre of the drawing: an atom or x,y,z |
| `--span SPAN` | width of the drawing in Angstrom |
| `--path A [A ...]` | draw the values along straight lines from atom (or point) to atom |
| `--map MAP` | write one cell to this .xsf or .ccp4 file |
| `--grid GRID` | distance between the points of --map, Angstrom (0.1) |
| `-o`, `--output OUTPUT` | start of the names of the drawings |

### simulate

The powder pattern of a structure, without measured data.

| argument | meaning |
|---|---|
| `project` | of a single crystal or a powder; the patterns of a powder project need no 'file' here |
| `--range FROM TO` | degrees 2theta (5 120), microseconds, or Angstrom (1 30) of a pair distribution function |
| `--step STEP` | degrees (0.02); time of flight: relative (0.0005); pair distribution function: Angstrom (0.01) |
| `--pairs` | single crystal: the pair distribution function G(r) in place of a powder pattern |
| `--qmax QMAX` | with --pairs: where its Fourier transform ended, 1/Angstrom; without it, nowhere |
| `--magnetic {only,normalised}` | with --pairs: only the part of the moments, d(r), or f(r), which is without their form factors |
| `--wavelength WAVELENGTH` | single crystal: another than the project's |
| `--radiation {xray,neutron,electron}` | single crystal: another than the project's |
| `--width WIDTH` | single crystal: FWHM of the peaks in degrees (0.1) |
| `--order ORDER` | single crystal: satellites up to this order |
| `--measured` | single crystal: from its measured intensities, which needs no atoms |
| `--peak PEAK` | height of the strongest peak (1000; a powder project with scales keeps them) |
| `--weight PHASE=SHARE [PHASE=SHARE ...]` | shares of the phases by weight, in place of the project's scales |
| `--background BACKGROUND` | a constant background |
| `--noise SEED` | with counting statistics |
| `-o`, `--output OUTPUT` | start of the names of the files |

### layer

Draw a layer of reciprocal space.

| argument | meaning |
|---|---|
| `project` | the project file |
| `plane` | two of h, k, l and a number: hk0, h1l, 1/2kl |
| `--calculated` | with rings for the calculated intensities; without measured data they are drawn anyway |
| `--only-calculated` | without the measured ones |
| `--raw` | only the places that were measured, each measurement by itself, instead of means at all equivalent places |
| `--thickness THICKNESS` | of the layer, 1/A (0.01) |
| `--stol STOL` | calculated up to this sin(theta)/lambda (that of the data, or 0.6) |
| `--order ORDER` | calculated satellites up to this order |
| `-o`, `--output OUTPUT` | start of the names of the files |

### distances

Bond lengths and angles with uncertainties.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--atom ATOM` | only this atom |
| `--max MAX` | list everything closer than this, in Angstrom; without it, bonds by covalent radii |
| `--no-angles` | distances only |
| `--phase PHASE` | powder: which phase |
| `--plot` | modulated: draw distances against t, or with --valence the sums |
| `--valence` | bond valence sums instead; with --atom each of its bonds |
| `--ions ATOM=CHARGE [ATOM=CHARGE ...]` | valences: charges of atoms or elements, Fe1=Fe3+ or O=-2; without it those that fit best |
| `--parameters CIF` | valences: another table of R0 and B than that of I. D. Brown (2020), laid out like it |
| `--hydrogen` | hydrogen bonds instead |
| `--donors DONORS` | hydrogen bonds: further elements as donors, such as C or C,P |
| `-o`, `--output OUTPUT` | start of the name of the drawing |

### critical

Bond critical points of the model's charge density.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--all` | also ring and cage points, in the whole cell; this takes up to a few minutes |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | the table (PROJECT\_critical.txt) |

### movie

A film of a modulated structure as its phase t runs through a period.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--phase PHASE` | powder: which phase |
| `--along {a,b,c}` | the line of sight (b) |
| `--cells NA NB NC` | how many cells are drawn (1 1 1) |
| `--vector N` | which modulation vector, if there are several |
| `--frames FRAMES` | pictures in one period (50) |
| `--rate RATE` | pictures in a second |
| `--complete` | whole molecules and coordinations |
| `-o`, `--output OUTPUT` | .gif, or .mp4 and others if ffmpeg is there |

### magnetic

Representation analysis: the magnetic groups possible with one or several propagation vectors, and a project to start from for each.

| argument | meaning |
|---|---|
| `project` | with the nuclear structure in an ordinary space group |
| `-k KX KY KZ` | numbers or fractions, such as 1/2 0 0.27; again for each further vector |
| `--irreps N [N ...]` | only these representations, for several vectors one entry for each set of them: 2 5,6. By number or by standard name: mGM5+. Moments that mix two of them: 2+5 |
| `--mix` | also the moments that mix two representations, for every pair of them (or of those of --irreps) |
| `--star [N]` | the arms of the star of k order together: all of them, or every inequivalent choice of N |
| `--atoms ATOM [ATOM ...]` | the magnetic atoms, with their ions if the project has none: Fe1=Fe3+ |
| `--basis` | list the basis vectors |
| `--all` | also the lower groups |
| `--moment MOMENT` | largest starting moment, muB |
| `--seen H,K,L [H,K,L ...]` | magnetic reflections that were seen, in the indices of the nuclear cell: 1/2,0,1. Groups in which one of them is impossible for these atoms are left out |
| `--absent H,K,L [H,K,L ...]` | magnetic reflections that are missing: does the group explain it? A missing one rules no group out |
| `--solve [STARTS]` | fit the moments of every group to the data of the project from this many starts (8), and rank the groups |
| `--waves {free,line,collinear,circle,coplanar,circle+coplanar} [{free,line,collinear,circle,coplanar,circle+coplanar} ...]` | --solve with moments of these kinds, each in turn: every atom on a line of its own, all on one direction, every atom round a circle, all in one plane |
| `--within PERCENT` | --solve: list the different arrangements of the moments whose chi^2 is within this of the best (5) |
| `--single-domain` | single crystal: without it, --seen and --absent look at all domains, and --solve takes equal amounts of the domains that the order can form |
| `--seed SEED` | another number gives other starts |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | folder for the projects |

### distort

The subgroups that a structural transition with a propagation vector can lead to, and which of them fits a powder.

| argument | meaning |
|---|---|
| `project` | with the parent structure in an ordinary space group |
| `-k KX KY KZ` | numbers or fractions, such as 0 1/2 0; again for each further vector |
| `--star N` | only this many arms of the star of k together; without it every number, or one if the star has more than 4 |
| `--irreps N [N ...]` | only these representations, by number or by standard name: X3-; for several vectors one entry for each: 2 5,6 |
| `--atoms ATOM [ATOM ...]` | only these atoms move |
| `--all` | also the lower subgroups |
| `--shift SHIFT` | largest starting shift, Angstrom |
| `--solve [STARTS]` | powder: refine every subgroup from this many starts (3), and rank them |
| `--seed SEED` | another number gives other starts |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | folder for the projects |

### solve

Charge flipping: the space or superspace group and a first model from the data and the formula.

| argument | meaning |
|---|---|
| `project` | with cell, q if modulated, and data, of a twin with its laws; symmetry and atoms, if there are any, are ignored. Of a powder a project that extracts the intensities (lebail), whose symmetry only says what is absent |
| `--phase PHASE` | powder: which phase |
| `--pattern PATTERN` | powder: which pattern; without it, the first |
| `--contents CONTENTS` | the formula, such as 'Na2 C O3' |
| `--elements ELEMENTS [ELEMENTS ...]` | a single crystal: only the elements, such as C N O S; how many atoms of each there are is then read from the density |
| `-Z Z` | formula units in the cell |
| `--group GROUP` | the space group (of the average structure), such as 'P 21/c' |
| `--tries TRIES` | largest number of random starts |
| `--cycles CYCLES` | cycles of each start |
| `--seed SEED` | another number gives other starts |
| `--harmonics HARMONICS` | displacement waves of each atom; up to 2 if the satellites reach that order |
| `-o`, `--output OUTPUT` | the new project; without it \_solved.yaml |

### hydrogens

Add the hydrogens of a molecule from its bonds and angles, for data that don't show them.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--contents CONTENTS` | the formula, such as 'C12 H22 O11'; without it the bond lengths alone tell how many hydrogens an atom has |
| `--atoms ATOMS [ATOMS ...]` | only on these atoms |
| `--replace` | take out the hydrogens that are there and place them anew, such as after a refinement |
| `--no-map` | turn O-H and methyl groups by their surroundings alone, without the difference density |
| `--deuterium` | D instead of H |
| `--phase PHASE` | which phase of a powder |
| `--pattern PATTERN` | whose difference density; without it, the first |
| `-o`, `--output OUTPUT` | the new project; without it \_h.yaml |

### place

A powder of molecules: where they lie in the cell, by a search in direct space.

| argument | meaning |
|---|---|
| `project` | with the cell, the space group and a profile that fits, such as after a Le Bail refinement |
| `molecules` | for each in the asymmetric unit an .xyz, .mol, .sdf or .pdb file, or an element for a single atom, such as O for water |
| `--torsions TORSIONS [TORSIONS ...]` | the bonds that can turn: all, or pairs of atoms of the first file, counted from 1, such as 5,7 7,9 |
| `--no-hydrogens` | leave out the hydrogens of the files |
| `--tries TRIES` | largest number of random starts (20000) |
| `--seed SEED` | another number gives other starts |
| `--U U` | displacement of all atoms at the start, A^2 (0.04) |
| `--take TAKE` | write this one of the places found (1) |
| `--phase PHASE` | which phase |
| `--pattern PATTERN` | which pattern; without it, the first |
| `-o`, `--output OUTPUT` | the new project; without it \_placed.yaml |

### thickness

Dynamical electron diffraction: wR2 for a range of thicknesses of the crystal.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--from LOW` | Angstrom |
| `--to HIGH` | Angstrom |
| `--step STEP` | Angstrom |
| `-o`, `--output OUTPUT` | write the project with the best thickness and scales |

### hand

Which of the two hands (enantiomorphs) of the structure the data favour, from dispersion or dynamical electron diffraction.

| argument | meaning |
|---|---|
| `project` | the project file |
| `-o`, `--output OUTPUT` | write the project with the structure inverted |

### index

The cell and the modulation vectors of the peaks of a single crystal.

| argument | meaning |
|---|---|
| `peaks` | CrysAlis .tabbin, Bruker .p4p, or lines of x y z and perhaps an intensity |
| `--wavelength WAVELENGTH` | A, or Cu, Mo, Ag...: the positions are in units of 1/wavelength; without it a text file is read in 1/A |
| `--keep-cell` | keep the cell the file names |
| `--longest LONGEST` | longest axis to look for, A (60) |
| `--vectors VECTORS` | look for so many vectors at most (3) |
| `--order ORDER` | highest satellite order to try (4) |
| `--within WITHIN` | a peak is indexed when each index is so close to a whole number (0.05) |
| `--least LEAST` | per cent of all peaks a vector has to explain (2) |
| `--plot` | draw all peaks folded into one cell |
| `-o`, `--output OUTPUT` | file for the indexed peaks (.index.txt) |

### background

Find the background below the peaks of a powder pattern and fit its functions to that.

| argument | meaning |
|---|---|
| `project` | a powder project; it needs no phase |
| `--pattern PATTERN` | which pattern of the project; without it all, one after the other |
| `--width WIDTH` | features narrower than this are peaks, in the units of the pattern (8 times the width of the lines of the first) |
| `--at X [X ...]` | take the background at these places instead |
| `--points POINTS` | places at which the curve is taken (100) |
| `--terms TERMS` | terms of the function (6) |
| `--function {chebyshev,legendre,cosine,linear,logarithmic,inverse}` | its kind (chebyshev) |
| `--peaks X [X ...]` | broad peaks of the background, near these places |
| `--peak-width PEAK_WIDTH` | their width to start from (a tenth of the pattern) |
| `--fix` | keep the curve itself as fixed points, with a constant to refine, in place of functions |
| `-o`, `--output OUTPUT` | name of the new project, without ending (\_background) |

### lines

Find and fit the single lines of a powder pattern, without a cell.

| argument | meaning |
|---|---|
| `project` | a powder project; it needs no phase |
| `--pattern PATTERN` | which pattern of the project |
| `--limits FROM TO` | fit only this range; it is kept in the project |
| `--find` | search for more lines beside those that the project has; without any this is done anyway |
| `--least LEAST` | standard deviations a line has to stand out by (6) |
| `--faintest FAINTEST` | height a line needs, in per cent of the highest (0.2) |
| `--shoulder SHOULDER` | height a line needs next to another, in per cent of that (10) |
| `--cell LENGTH [LENGTH ...]` | put a line at each reflection of this cell, in place of a search: a, a c, a b c or all six |
| `--group GROUP` | its space group |
| `--own {G,L,alpha,beta} [{G,L,alpha,beta} ...]` | each line gets this width of its own, in place of the one that the profile gives |
| `--add X [X ...]` | put lines here |
| `--drop X [X ...]` | take away the lines nearest to these places |
| `--free NAME [NAME ...]` | terms of the profile to refine with the lines (W X, or sig1 gam1 for time of flight) |
| `--cycles CYCLES` | of the last fit, at most (30) |
| `-o`, `--output OUTPUT` | name of the new project and list, without ending |

### profile

U, V, W, Y and SHL that come nearest to fundamental parameters, from isolated lines calculated with them.

| argument | meaning |
|---|---|
| `project` | a powder project with 'emission' or 'instrument'; its data are not needed |
| `--pattern PATTERN` | which pattern of the project |
| `--range FROM TO` | 2theta of the first and the last line (3 123) |
| `--count COUNT` | how many lines (13) |
| `--wide WIDE` | degrees calculated for each (2) |
| `--step STEP` | in degrees (a tenth of the narrowest line) |
| `--free NAME [NAME ...]` | the terms to use (U V W Y SHL; X and Z are the others) |
| `-o`, `--output OUTPUT` | name of the new project, without ending (\_profile) |

### calibrate

Zero, wavelength, displacement or the flight-time constants from the fitted lines of a known cell.

| argument | meaning |
|---|---|
| `project` | a powder project after `lines` |
| `--pattern PATTERN` | which pattern of the project |
| `--cell LENGTH [LENGTH ...]` | the known cell: a, a c, a b c or all six; without it that of the phase in the project |
| `--group GROUP` | its space group |
| `--free NAME [NAME ...]` | zero, wavelength, displacement, transparency, offset\_x, offset\_y (zero); for time of flight difC, difA, difB, zero (all) |
| `-o`, `--output OUTPUT` | name of the new project, without ending (\_calibrated) |

### cell

The unit cell of a powder pattern from its fitted lines.

| argument | meaning |
|---|---|
| `project` | a powder project after `lines` |
| `--pattern PATTERN` | which pattern of the project |
| `--zero` | refine the zero of the angles too, up to 0.1 degree |
| `--without X [X ...]` | leave out the lines at these places |
| `--spare SPARE` | so many of the first lines may belong to something else (0) |
| `--first FIRST` | lines that the merit counts (20) |
| `--lattice LATTICE [LATTICE ...]` | try only these, such as cP, tI, hR, oC, mP or aP |
| `--longest LONGEST` | longest axis, A (30) |
| `--volume FROM TO` | of the primitive cell, A^3; without it the number of lines tells |
| `--trials TRIALS` | so many times the usual number of random cells (1) |
| `--seed SEED` | another number gives other random cells |
| `--least LEAST` | merit that is worth listing (5) |
| `--enough ENOUGH` | with a merit like this, lower crystal systems are not tried (50) |
| `--take TAKE` | the cell of the list to go on with (1) |
| `--group GROUP` | space group for the new project; without it that of the best merit |
| `-o`, `--output OUTPUT` | the new project (\_cell.yaml) |

### find-k

Search the propagation vector that explains extra lines of a powder pattern.

| argument | meaning |
|---|---|
| `source` | a powder project without the satellites, or a list of spacings (A) |
| `--cell A B C AL BE GA` | of the main reflections, for a list of spacings |
| `--centring {P,A,B,C,I,F,R}` | of that cell |
| `--wavelength WAVELENGTH` | the list holds 2theta at this wavelength |
| `--pattern PATTERN` | which pattern of the project |
| `--phase PHASE` | which phase of the project |
| `--range FROM TO` | use the lines in this range only |
| `--least LEAST` | standard deviations a line has to stand out by (5) |
| `--step STEP` | mesh of the search in single lines (0.02) |
| `--best BEST` | how many to list (10) |
| `--profile` | use the whole pattern instead of single lines: free heights at every trial vector |
| `--along K1 K2 K3` | with --profile: only vectors along this line, such as 0 1 0 |
| `--start K1 K2 K3` | where that line begins (0 0 0) |
| `--end END` | so many times --along is its length (0.5) |
| `--whole` | with --profile: try the whole zone also if that takes long |
| `--dmin DMIN` | with --profile: lines down to this d in A (1.4) |
| `--draws N` | with --profile: patterns to draw for the comparison with simple fractions (100); 0 for none |
| `-o`, `--output OUTPUT` | with --profile: name of the table and the drawing (PROJECT\_k) |

### integrate

Cell, modulation vectors, orientation and intensities from detector images; writes a project for scale.

| argument | meaning |
|---|---|
| `images` | files or folders: Bruker .sfrm, CBF, SMV .img, CrysAlis, HDF5 (NXmx, the master file) |
| `-o`, `--output OUTPUT` | name of the new files (crystal) |
| `--cell a b c alpha beta gamma` | if it is known; otherwise it is found |
| `--q Q1 Q2 Q3` | a known modulation vector; once for each |
| `--vectors VECTORS` | modulation vectors to look for, at most (3) |
| `--order ORDER` | satellites to integrate, up to this order; otherwise those that the peaks showed |
| `--dmin DMIN` | smallest d in A; otherwise as far as there are spots |
| `--domains DOMAINS` | parts of a twin to look for, at most (4); 1: take the crystal for single |
| `--mask I1 I2 J1 J2` | pixels to leave out, such as the shadow of the beam stop: columns I1 to I2, rows J1 to J2; once for each |
| `--wavelength WAVELENGTH` | in A, or Mo, Cu, .., if the header is wrong |
| `--distance DISTANCE` | of the detector, mm, if the header is wrong |
| `--polarization POLARIZATION` | share of the horizontal over the vertical: 0 for a tube, about 0.99 at a synchrotron, if the header is wrong |
| `--centre I J` | pixel that the beam would hit, if the header is wrong |
| `--axis X Y Z` | the axis of rotation in the axes of the header, if it is wrong or missing |
| `--processes PROCESSES` | at a time; otherwise as many as there are processors |

### image-calibrate

Where an area detector is, from the rings of a known powder; with several distances also the wavelength.

| argument | meaning |
|---|---|
| `images` | TIFF, EDF, GE, mar345, R-AXIS, PNG, or what integrate reads |
| `--sample NAME` | the standard: LaB6, LaB6 660c, LaB6 660b, LaB6 660a, Si, Si 640e, Si 640c, Si 640b, CeO2, Al2O3, AgBe (LaB6) |
| `--cell LENGTH [LENGTH ...]` | cell of another sample: a, a c, a b c or all six |
| `--group GROUP` | its space group |
| `--shortest SHORTEST` | use rings down to this d, A (0.7) |
| `--start FILE` | a detector to start from: a .yaml of this command, .poni of pyFAI or .imctrl of GSAS-II; the rings are then looked for where it has them |
| `--search` | find the rings anew all the same |
| `--wavelength WAVELENGTH` | in A; otherwise that of the file |
| `--distance MM [MM ...]` | along the beam, one or one for each image; within a tenth if it is free |
| `--centre X Y` | about where the beam meets the detector, mm from the corner, if it is not found |
| `--ring X Y [X Y ...]` | five points or more on any one ring, mm, if the rings are not found |
| `--free {centre,tilt,distance,wavelength,depth,curve} [{centre,tilt,distance,wavelength,depth,curve} ...]` | what to refine (centre tilt, and the distance, or the wavelength if only the distance is known) |
| `--full` | use only rings that go all the way round |
| `--step STEP` | degrees of azimuth to a point (2) |
| `--reach REACH` | pixels within which a ring is looked for (10) |
| `--pixel MM [MM ...]` | size of the pixels, along the rows and the columns if they differ, where the file has none |
| `--turned HOW` | mirror the image first: x along its rows, y along its columns; t exchanges the two before that |
| `--mask MASK [MASK ...]` | leave out pixels, such as 'above 60000' or 'spot 210 180 6' (mm); once for each |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### image-integrate

Powder patterns from the images of an area detector, all round or in slices; writes .xye and a project.

| argument | meaning |
|---|---|
| `detector` | from image-calibrate, or a .poni or .imctrl |
| `images` | the images; a folder stands for all in it |
| `--watch [SECONDS]` | go on, look so often (2) for new images in these folders or that fit these patterns, in quotes: 'run/\*.tif', and integrate each when it is complete; Ctrl-C ends it |
| `--idle MINUTES` | --watch: end when no image came for so long |
| `--new` | --watch: leave out the images that are there already |
| `--limits FROM TO` | 2theta, degrees |
| `--bins BINS` | points of the pattern (one for each pixel) |
| `--q FROM TO` | for small angles: points even in Q, over these 1/A, and files of Q, intensity and esd |
| `--log` | with --q: points even in the logarithm |
| `--azimuth FROM TO` | degrees, from the rows towards the columns (0 360) |
| `--slices SLICES` | divide that into so many patterns (1) |
| `--dark DARK` | an image without beam, to subtract |
| `--dark-scale DARK_SCALE` | so many times (1) |
| `--background BACKGROUND` | an image without the sample, to subtract |
| `--background-scale BACKGROUND_SCALE` | so many times (1) |
| `--flat FLAT` | counts to subtract from each pixel |
| `--noise NOISE` | an image with the variance of each pixel, from image-combine, in place of the counts, for the esds |
| `--response RESPONSE` | how strongly each pixel answers, from image-response, to divide by |
| `--polarization POLARIZATION` | (horizontal - vertical) / all of the beam, to correct for: 0.99 or so at a synchrotron, 0 for a tube; without it nothing is corrected |
| `--plane PLANE` | azimuth of the horizontal, degrees (0) |
| `--no-solid-angle` | the image was corrected for the smaller angle that far pixels take in |
| `--sensor MUT` | thickness of the detector's sensitive layer times its absorption: slanting rays leave more |
| `--cylinder MUR` | mu R of a capillary across the beam, to correct for |
| `--axis AXIS` | azimuth of the capillary, degrees (0) |
| `--plate MUT` | mu t of a flat sample at right angles to the beam, to correct for |
| `--transmission T [T ...]` | in place of it, how much of the beam goes through the sample, one or one for each image |
| `--gain GAIN` | photons to a count, for the esds (1) |
| `--spread` | esds from how much the pixels of a point differ, in place of the counts |
| `--pixel MM [MM ...]` | size of the pixels, along the rows and the columns if they differ, where the file has none |
| `--turned HOW` | mirror the image first: x along its rows, y along its columns; t exchanges the two before that |
| `--mask MASK [MASK ...]` | leave out pixels, such as 'above 60000' or 'spot 210 180 6' (mm); once for each |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### image-strain

Strain of a loaded sample from the shape of its rings, and its change with the load.

| argument | meaning |
|---|---|
| `detector` | from image-calibrate, or a .poni or .imctrl |
| `images` | the images |
| `--spacings D [D ...]` | of the rings without load, A |
| `--cell LENGTH [LENGTH ...]` | take all the rings of this cell: a, a c, a b c or all six |
| `--group GROUP` | its space group |
| `--shortest SHORTEST` | rings down to this d, A (0.9) |
| `--reference IMAGE` | an image without load: its spacings are used in place of the ones given |
| `--offset OFFSET` | how much farther from the detector than the calibrant the sample stood, mm (0) |
| `--loads LOAD [LOAD ...]` | of each image, in any unit: also fits a straight line through the strains |
| `--step STEP` | degrees of azimuth to a point (5) |
| `--reach REACH` | pixels within which a ring is looked for (5) |
| `--pixel MM [MM ...]` | size of the pixels, along the rows and the columns if they differ, where the file has none |
| `--turned HOW` | mirror the image first: x along its rows, y along its columns; t exchanges the two before that |
| `--mask MASK [MASK ...]` | leave out pixels, such as 'above 60000' or 'spot 210 180 6' (mm); once for each |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### clusters

Groups and outliers among many patterns of the same kind, before any of them is refined.

| argument | meaning |
|---|---|
| `files` | patterns, or projects with patterns |
| `--limits FROM TO` | the range that is compared, in the units of the files |
| `--scale {none,sum,max}` | bring the patterns to the same sum or highest point first (none) |
| `--distance {euclidean,correlation,cosine,cityblock,chebyshev,canberra,braycurtis}` | between two patterns (euclidean); correlation and cosine do not see their scales |
| `--linkage {average,complete,single,ward,weighted,centroid,median}` | the distance between two groups of the tree (average) |
| `--number NUMBER` | of clusters; without it, the one with the largest silhouette |
| `--most MOST` | without --number: look for so many at most (10) |
| `--method {tree,means,affinity,shift,spectral}` | branches of the tree (tree), clusters about their means (k-means), about patterns that stand for others (affinity propagation), about the densest places (mean shift), or of patterns linked through others (spectral) |
| `--means` | the same as --method means |
| `--width WIDTH` | --method shift: patterns so near count as one place |
| `--outliers {density,forest,border}` | found by how thin the patterns lie about one (density), how easily random cuts part it from the others (isolation forest), or by a border about most of them (one-class support vectors) |
| `--share PART` | --outliers border: about so many of them lie outside (0.1) |
| `--neighbours NEIGHBOURS` | outliers by density: compare each pattern with so many (a third of the patterns, 20 at most); --method spectral: link it to so many (4 at most) |
| `--outside OUTSIDE` | outliers: so many times farther from their neighbours than these from theirs (1.5); for the forest its value, 0.5 to 1 (0.6), and for the border 1 on it |
| `--bank BANK` | of GSAS files with several |
| `--tof` | GSAS files hold times of flight |
| `-o`, `--output OUTPUT` | name of the table, the distances and the drawing, without ending |

### modes

The displacements of a distorted structure as symmetry modes of its parent, to look at or to refine.

| argument | meaning |
|---|---|
| `project` | of the distorted structure, or its CIF |
| `parent` | CIF or project of the undistorted structure |
| `-o`, `--output OUTPUT` | a project whose parameters are the amplitudes of the modes; the coordinates follow from them |
| `--irreps IRREPS [IRREPS ...]` | with -o: only the modes of these representations; the others stay zero |
| `--axes AXES` | of the distorted cell in those of the parent, such as a+c,a-c,2b; without it the cell with the smallest displacements is found |
| `--origin ORIGIN` | of that cell in the parent, such as 1/2,0,1/2 |
| `--phase PHASE` | of the project, if it has several |
| `--parent-phase PARENT_PHASE` | the same for a project of the parent |

### compare

Are two structures the same, whatever cells and origins describe them, and how far do they differ.

| argument | meaning |
|---|---|
| `first` | CIF or project |
| `second` | CIF or project |
| `--lattice PART` | how much a length of the primitive cell may differ, after both are made of equal volume (0.1) |
| `--replace ELEMENT=ELEMENT [ELEMENT=ELEMENT ...]` | which element of the second stands for which of the first: Ba=Sr; without it, by their numbers |
| `--nuclear` | without the moments |
| `--phase PHASE` | of the first project, if it has several |
| `--second-phase SECOND_PHASE` | of the second one |
| `-o`, `--output OUTPUT` | a project of the second structure in the axes and with the origin of the first |

### group

A space group or a magnetic group as in the tables: operations, Wyckoff positions, allowed moments and reflection conditions.

| argument | meaning |
|---|---|
| `group` | a symbol or number, such as Pnma, 62 or "P 1 21/n 1"; of a magnetic group the BNS or OG number or symbol, such as 62.448 or "Pn'ma'"; "layer 64" or "rod 75"; or a CIF or project, for its own group |
| `--points` | every point of every position, with its moment |
| `--at X,Y,Z [X,Y,Z ...]` | only these places: site symmetry, allowed moment and equivalent points |
| `--phase PHASE` | of a project with several |

### tensor

The physical properties that a space group or a magnetic group allows, and the form of their tensors.

| argument | meaning |
|---|---|
| `group` | a symbol or number, such as Pnma, 62 or "P 1 21/n 1"; of a magnetic group the BNS or OG number or symbol, such as 62.448 or "Pn'ma'"; "layer 64" or "rod 75"; or a CIF or project, for its own group |
| `property` | which tensors to print: polarisation, magnetisation, toroidal, dielectric, gyration, hall, magnetoelectric, piezoelectric, piezomagnetic, elastic, photoelastic; or a Jahn symbol for any other, such as "ae[V2]V". Without one, a list of all |
| `--domain OPERATION` | the tensors in another domain too, made by an operation of the parent that the group has lost: --domain=-y,x,z or, for time reversal, --domain="x,y,z'". Again for further ones |
| `--phase PHASE` | of a project with several |

### phonons

The lattice vibrations by symmetry: how many of each kind, seen by infrared light, Raman scattering and neutrons, and through a transition.

| argument | meaning |
|---|---|
| `structure` | a CIF or a project |
| `-k KX,KY,KZ` | wave vector, such as 1/2,0,0; without it k = 0. Before a minus sign: -k=-1/2,0,0 |
| `--porto GEOMETRY [GEOMETRY ...]` | which modes Raman scattering shows in these, in Porto's notation: "z(xy)-z"; x' and y' are x and y turned by 45 degrees about z |
| `--neutron H,K,L [H,K,L ...]` | which modes neutrons see at these points, such as 2.5,0,0, and which are extinct there |
| `--qmax Q` | the same at all points of k up to this \|Q\| = 4 pi sin(theta) / wavelength (1/A) |
| `--to STRUCTURE` | CIF or project of the structure after a transition: what the modes become there |
| `--axes AXES` | with --to: of its cell in those of the first structure, such as a+c,a-c,2b; without it the cell with the smallest displacements is found |
| `--origin ORIGIN` | with --to: of that cell, such as 1/2,0,1/2 |
| `--phase PHASE` | of the project, if it has several |
| `--to-phase TO_PHASE` | the same for a project after --to |

### spin

The spin group of a magnetic structure: what exchange alone allows, without spin-orbit coupling; altermagnets, free moments, reflections and properties, next to the magnetic group.

| argument | meaning |
|---|---|
| `model` | a project or a magnetic CIF |
| `--phase PHASE` | of a project with several |
| `--places A` | how far an atom may be from its symmetric place (default 0.005 A) |
| `--moments UB` | how far a moment may be from its symmetric value; larger than a canting for the symmetry without it (default 0.02 uB) |
| `--operations` | list the operations |
| `--tensor PROPERTY` | the form of a property: magnetisation, orbital, hall, magnetoelectric, piezomagnetic, spin-current, spin-hall; or a Jahn symbol with M for an index of spins, such as "[V2]M". Again for further ones |

### spin-models

All magnetic structures that a spin group allows, with equal moments on the atoms of a site, and a project to start from for each.

| argument | meaning |
|---|---|
| `project` | with the nuclear structure in an ordinary space group |
| `--atoms ATOM [ATOM ...]` | the magnetic atoms, with their ions if the project has none: Mn1=Mn2+ |
| `-k KX KY KZ` | propagation vectors that are seen, such as 1/2 0 0, again for each further one; without -k and --times the magnetic cell is that of the crystal |
| `--times N` | instead of -k: every magnetic cell of N primitive cells of the crystal |
| `--kinds {collinear,coplanar,non-coplanar} [{collinear,coplanar,non-coplanar} ...]` | only these (all three) |
| `--angles` | also the lower magnetic groups that leave one angle of the moments free |
| `--seen H,K,L [H,K,L ...]` | magnetic reflections that were seen, in the indices of the nuclear cell: 1/2,0,1. Spin groups that cannot have one of them are left out |
| `--absent H,K,L [H,K,L ...]` | magnetic reflections that are missing: does the spin group explain it? |
| `--moment MOMENT` | starting moments, muB (1) |
| `--relaxed` | with -o: only the magnetic group, without the relations that the spin group adds |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | folder for the projects |

### section

The symmetry of planes and lines through a crystal: layer groups and rod groups, and the layer group of a slab.

| argument | meaning |
|---|---|
| `group` | a symbol or number of a space group, or a CIF or project |
| `--plane H,K,L` | the layer groups of the planes with these indices, for each height |
| `--line U,V,W` | the rod groups of the lines along this direction, for each place |
| `--at PLACE` | only the plane at this height s = h x + k y + l z, or the line through this point x,y,z |
| `--slab` | the structure is a slab or a two-dimensional crystal with empty space above it: its own layer group. --plane says across what, without it across c |
| `--shift A` | with --slab: look for the symmetry that the atoms have to this distance in Angstrom (0.05); 0 takes the group that is given |
| `--empty A` | with --slab: warn if the empty space is thinner (4 A) |
| `--operations` | with --at or --slab: every operation |
| `--phase PHASE` | of a project with several |

### tree

The groups between a structure and a distorted one, the splitting of the atomic places along a chain (a Baernighausen tree), and common subgroups of two structures.

| argument | meaning |
|---|---|
| `parent` | the structure of higher symmetry: a CIF or a project; with --common any structure. Or the symbol of a space group |
| `child` | the distorted structure; with --common any other one. Or a space group, with --axes and --origin |
| `--phase PHASE` | the phase of the first project |
| `--to-phase TO_PHASE` | the phase of the second project |
| `--axes AXES` | axes of the distorted structure in those of the parent, such as a-b,a+b,2c; searched for without it |
| `--origin ORIGIN` | origin of the distorted structure in the parent, such as 0,0,1/2 |
| `--through GROUP` | a group that the chain must contain: its symbol without spaces or its number in the list; may be given several times |
| `-o`, `--output FILE` | draw the family tree with the atomic places (.svg, .pdf, .png) |
| `--graph FILE` | draw the graph of all groups |
| `--model GROUP FILE` | write a CIF of the structure with the shifts that this group allows |
| `--common` | neither structure is a distortion of the other: search for common subgroups through which one can be turned into the other |
| `--stretch STRETCH` | with --common: the largest change of a length after the volumes are made equal (default 0.2) |
| `--shift SHIFT` | with --common: the largest root mean square shift, A (default 1.5) |
| `--atoms ATOMS` | with --common: atoms in the common primitive cell at most (default 8, or as many as are needed) |
| `--index INDEX` | with --common: the largest index, in the structure where it is smaller (default 12) |
| `--most MOST` | with --common: paths to list (default 12) |
| `--choose NO` | with --common: the path to describe and write (default 1) |
| `--write FOLDER` | with --common: write both structures in the common subgroup as CIF files |
| `--images N` | with --write: also N structures between the two |

### plot

Draw a refined powder pattern for a publication, or for other plotting programs, without refining it again.

| argument | meaning |
|---|---|
| `project` | the refined project |
| `--style FILE` | what the drawing looks like; the options here go before it |
| `--write-style FILE` | write the style, with every key, to change it and use it again |
| `--pattern PATTERN` | only this one of several |
| `--limits FROM TO` | of the horizontal axis, in its units |
| `--magnify FROM TIMES` | draw the intensities so many times higher from here on; repeat it for further regions, with 1 to end one |
| `--difference {curve,weighted,both,none}` | observed less calculated: a curve below (the default), a panel with it over sigma, both or none |
| `--intensity {linear,sqrt,log}` | scale (linear) |
| `--axis {own,d,Q}` | as measured (own), d or Q |
| `--size WIDTH HEIGHT` | inches (7 5) |
| `--text TEXT` | size of the letters, points (10) |
| `--title TITLE` | above the drawing |
| `-o`, `--output OUTPUT [OUTPUT ...]` | files, whose endings name the formats: .pdf .svg .eps .png .tif, or .csv, .agr for Grace and .itx for Igor Pro (a .pdf beside the project) |

### publish

The whole refinement as one CIF: structure, distances, reflections and the measured points, with what you tell of the sample and the instrument.

| argument | meaning |
|---|---|
| `project` | a refined project |
| `-o`, `--output OUTPUT` | the CIF (\_full.cif beside the project) |
| `--information FILE [FILE ...]` | files of information, later ones first in rank; without it those that the project names |
| `--write-information FILE` | write an empty file of information with the usual questions, and stop |
| `--tolerance A` | list distances up to the sum of the covalent radii plus this (0.4) |
| `--without-files` | leave out the project and the measured reflections, with which anyone can repeat the refinement (see `unpack`) |

### unpack

Write the files of the refinement that a CIF holds: the project and data of `publish`, or SHELXL's .res, .hkl and .fab.

| argument | meaning |
|---|---|
| `cif` | a CIF of `publish`, of SHELXL, or from a database |
| `-o`, `--output FOLDER` | where to (a folder with the name of the CIF beside it) |

### tables

Torsion angles, least-squares planes, stacked rings, and any distance or angle, with uncertainties.

| argument | meaning |
|---|---|
| `project` | without options: what its block `tables` names, or, if it has none, all torsion angles and rings |
| `--phase PHASE` | name of the phase, for a powder with several |
| `--torsions [ATOM ...]` | torsion angles along this chain of atoms; without atoms all of them |
| `--with-hydrogen` | also those that hydrogens take part in |
| `--plane ATOM [ATOM ...]` | the least-squares plane through these atoms; an equivalent one is 'N1 7\_555' |
| `--off ATOM [ATOM ...]` | also list how far these are from the plane |
| `--of ATOM [ATOM ...]` | the distance of two atoms, the angle of three, the torsion angle of four, or the chiral volume of one; may be given several times |
| `--rings [A]` | flat rings, and which are stacked with their centres closer than this (4.2) |

### steps

Refine again and again, freeing parameters and changing the project between, as a file says.

| argument | meaning |
|---|---|
| `project` | the project to begin with; it is not changed |
| `steps` | a list of steps, as .yaml or .json |
| `-o`, `--output OUTPUT` | output name without extension |
| `--plot` | powder: also draw the last fit (.png) |

### rank

Refine several models against the same data, side by side, and tell which fits best for its number of parameters.

| argument | meaning |
|---|---|
| `projects` | two projects or more; they are not changed |
| `-o`, `--output OUTPUT` | folder for the refined projects and the table (ranked) |
| `--data FILE [FILE ...]` | refine every model against each of these files in place of its own, one table for each: several temperatures, say |
| `--own-range` | leave each model its own limits and exclude; otherwise all get the range that they have in common |
| `--cycles CYCLES` | most cycles of each refinement |
| `--processes PROCESSES` | how many at a time (as many as there are processors) |
| `--plot` | write what `refine --plot` writes for each model, not only its project |

### rmc

Reverse Monte Carlo: a large box of atoms, moved at random until its G(r), F(Q) and Bragg peaks are those measured.

| argument | meaning |
|---|---|
| `project` | what is in the box and what it is compared with (see the manual) |
| `-o`, `--output OUTPUT` | names of the results begin with this; by default the project's name and \_box |
| `--tries TRIES` | moves for each atom or molecule, in place of the project's |
| `--copies COPIES` | independent boxes from the same start, run at the same time |
| `--start BOX [BOX ...]` | go on from these boxes (.rmc6f), one for all copies or one for each |
| `--seed SEED` | of the random numbers |

### delta-pdf

The three-dimensional pair function (3D-delta-PDF) of a map of diffuse scattering: averaged, freed of its Bragg peaks, transformed.

| argument | meaning |
|---|---|
| `map` | the map: .h5 or .nxs (Yell, NeXus), .npz with h, k, l and data, or columns h k l I (sigma) |
| `structure` | project or CIF of the average structure |
| `--phase PHASE` | of a project with several |
| `--bragg RADIUS [RADIUS ...]` | what is cut out round whole h, k and l: one radius or three, in units of h, k, l (0.1) |
| `--keep-bragg` | cut nothing out |
| `--smooth STEPS` | width of the Gaussian that fills holes from round them, in steps of the map (1.5) |
| `--as-measured` | do not average over the Laue group |
| `--peaks PEAKS` | how many maxima and minima are listed (20) |
| `--window {gauss,hann,none}` | how the map falls off to its ends before it is transformed (gauss) |
| `--finer N` | N times more points of the pair function along each axis (1) |
| `--reach CELLS` | how far the pair function goes along u, v and w (as far as the steps of the map let it) |
| `--layer LAYER` | of the map in the picture, such as k=0.5 (l=0) |
| `--section SECTION` | of the pair function in the picture (w=0) |
| `-o`, `--output OUTPUT` | the names of the results begin with this |

### diffuse

Refine how neighbours in a crystal are correlated, in occupancy, displacement and spin, against maps of diffuse scattering.

| argument | meaning |
|---|---|
| `project` | average structure, pairs and maps (see the manual) |
| `--cycles CYCLES` | at most (40) |
| `--calculate MAP` | no refinement: write the intensity of the model, in e^2 or fm^2 for a cell, to MAP (.npz or .h5) |
| `--to TO [TO ...]` | the last h, k and l of --calculate, one number or three (5) |
| `--step STEP` | of --calculate along h, k and l (0.1) |
| `--window {gauss,hann,none}` | how the map falls off to its ends before it is transformed (gauss) |
| `--finer N` | N times more points of the pair function along each axis (1) |
| `--reach CELLS` | how far the pair function goes along u, v and w (as far as the steps of the map let it) |
| `--layer LAYER` | of the map in the picture, such as k=0.5 (l=0) |
| `--section SECTION` | of the pair function in the picture (w=0) |
| `-o`, `--output OUTPUT` | the names of the results begin with this |

### small-angle

Fit particles, power laws and peaks to small-angle data, of one sample or of several in turn.

| argument | meaning |
|---|---|
| `model` | the model, a .yaml |
| `data` | Q (1/A), intensity, esd, in place of the model's file; with several, each starts from the one before |
| `--free [NAME ...]` | what to refine, in place of the model's list, such as background '\*:volume'; nothing: only calculate |
| `--values VALUE [VALUE ...]` | what differs from file to file, such as the concentration |
| `--by NAME` | its name (value) |
| `--line NAME` | a parameter through which to put a straight line over the values |
| `--cycles CYCLES` | at most (200) |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### sizes

The distribution of particle sizes behind small-angle data, without a formula for it.

| argument | meaning |
|---|---|
| `data` | Q (1/A), intensity, esd |
| `--limits FROM TO` | Q, 1/A |
| `--background BACKGROUND` | flat, in the units of the data (0) |
| `--errors ERRORS` | multiply the esds (1) |
| `--formula FORMULA` | of the particles |
| `--density DENSITY` | of the particles, g/cm^3 |
| `--around FORMULA` | of what they are in (nothing) |
| `--around-density DENSITY` | of that, g/cm^3 |
| `--contrast CONTRAST` | in place of these, 10^20 cm^-4 |
| `--radiation {xray,neutron}` | (xray) |
| `--wavelength WAVELENGTH` | A, for the dispersion corrections |
| `--diameters FROM TO` | A (50 10000) |
| `--bins BINS` | (100) |
| `--aspect ASPECT` | axis of a spheroid over its equatorial one: more than 1 is long, less is flat (1) |
| `--method {maxent,ipg,nnls}` | maximum entropy; interior-point gradient; or least squares without negative volumes (maxent) |
| `--floor FLOOR` | maxent: the volume expected of a bin before the data, over the mean (0.001) |
| `--power POWER` | ipg and nnls: weights Q^power in place of the esds |
| `--slit SLIT` | half of the length of the slit, 1/A (0) |
| `--cycles CYCLES` | of ipg, at most (1000) |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### absolute

Put small-angle data on an absolute scale by a standard, such as glassy carbon.

| argument | meaning |
|---|---|
| `known` | the standard as it should be, 1/cm |
| `seen` | the standard as it was measured |
| `data` | samples measured in the same way |
| `--limits FROM TO` | Q over which the two are compared, 1/A |
| `--longer TIMES` | the samples were exposed so many times longer than the standard (1) |
| `-o`, `--output OUTPUT` | folder for the new files |

### reflectivity

Fit layers on a substrate to the reflectivities of X-rays and neutrons, polarised too, or calculate them.

| argument | meaning |
|---|---|
| `model` | the layers and how they were measured, a .yaml |
| `data` | files in place of the model's one; with several, each starts from the one before |
| `--free [NAME ...]` | what to refine, in place of the model's list, such as film:thickness '\*:scale'; nothing: only calculate |
| `--search [ROUNDS]` | look over the whole range of each free value first, by differential evolution (100) |
| `--seed SEED` | of the random numbers (0) |
| `--values VALUE [VALUE ...]` | what differs from file to file, such as the temperature |
| `--by NAME` | its name (value) |
| `--line NAME` | a parameter through which to put a straight line over the values |
| `--fourth` | draw R Q^4 in place of R |
| `--noise PART` | without data: add noise, such as 0.03 of the strong ones |
| `--points POINTS` | without data: how many (400) |
| `--cycles CYCLES` | at most (100) |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### fringes

The thicknesses in a film from the fringes of its reflectivity, without a model.

| argument | meaning |
|---|---|
| `data` | Q (1/A), reflectivity, esd |
| `--across {q,q/nm,theta,2theta}` | what the first column is (q, or 2theta in the files of a diffractometer) |
| `--wavelength WAVELENGTH` | A, for angles |
| `--limits FROM TO` | Q, 1/A |
| `--critical CRITICAL` | critical Q of the film, 1/A (0) |
| `--sld SLD` | in its place: scattering length density of the film, 10^-6 A^-2 |
| `--longest LONGEST` | A (what the steps in Q allow) |
| `--least LEAST` | height of a top over that of the highest (0.15) |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### stitch

Put scans of a reflectivity over different ranges on one scale, by the Q that they share.

| argument | meaning |
|---|---|
| `data` | Q (1/A), reflectivity, esd |
| `--across {q,q/nm,theta,2theta}` | what the first column is (q, or 2theta in the files of a diffractometer) |
| `--wavelength WAVELENGTH` | A, for angles |
| `--plateau Q` | make the reflectivity below this Q one, 1/A |
| `-o`, `--output OUTPUT` | name of the new file |

### length-density

Scattering length density of a substance and its critical Q.

| argument | meaning |
|---|---|
| `formula` | such as SiO2, or '[10B]4C' with an isotope |
| `density` | g/cm^3 |
| `--wavelength WAVELENGTH` | A, for the dispersion corrections and the critical angle |

### magnetic-pairs

Magnetic pair distribution functions from the magnetic intensity of a powder: of polarised neutrons, or a difference of temperatures.

| argument | meaning |
|---|---|
| `files` | magnetic intensities: Q (or 2theta), intensity, esd |
| `--ion ION [ION ...]` | magnetic ions, such as Mn2+, or Mn2+=0.7 Fe3+=0.3 with their shares of the squared moment: gives also f(r), without the form factors |
| `--g G` | Lande's factor, for the orbital part of the form factor (2) |
| `--subtract FILE` | the same sample at another temperature, or its nuclear scattering, to be taken away first |
| `--subtract-scale TIMES` | how much of it (1) |
| `--difference` | the files are differences of two temperatures already |
| `--scale SCALE` | the scattering of the single atoms at Q = 0 in the units of the intensity (found from f(r) below rmin) |
| `--wavelength WAVELENGTH` | A, for files with 2theta |
| `--q` | the files have Q in 1/A, not 2theta |
| `--limits FROM TO` | of Q, 1/A |
| `--rmin RMIN` | A: no two moments are nearer (2) |
| `--rmax RMAX` | A: where the curves end (30) |
| `--step STEP` | A: of the curves (0.01) |
| `--smooth R` | take away what shows in f(r) at distances shorter than R, A, by a polynomial in I(Q)/f(Q)^2 (0: a constant only) |
| `--window {lorch,fermi}` | let the data end softly, for fewer ripples and wider peaks |
| `--window-width WINDOW_WIDTH` | 1/A, of the window fermi (0.5) |
| `--back` | the other way: the files are d(r), or f(r) if --ion is given, and the intensity I(Q) is made of them, within --limits |
| `--format FORMAT` | of the files (auto) |
| `--bank BANK` | which pattern of the file |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### total-scattering

The pair distribution function G(r) from the intensity of a powder, liquid or glass, of one sample or of several.

| argument | meaning |
|---|---|
| `files` | patterns: 2theta (or Q), intensity, esd, or any format that refine reads; all are treated alike |
| `--formula FORMULA` | of the sample, such as SrTiO3 |
| `--density DENSITY` | g/cm^3, of the material and not of the powder; without it, it is found from G(r) |
| `--radiation {xray,neutron}` | X-rays unless given |
| `--wavelength WAVELENGTH` | A |
| `--q` | the files have Q in 1/A, not 2theta |
| `--data {intensity,S,S-1,F,barn}` | what the files have: the intensity, or S(Q), S(Q) - 1, F(Q) = Q (S - 1), or <b>^2 (S - 1) in barn, made by an instrument's own programs |
| `--limits FROM TO` | of Q, 1/A |
| `--rmin RMIN` | A: no two atoms are nearer (0.75 of the shortest covalent bond) |
| `--rmax RMAX` | A: where G(r) ends (30) |
| `--step STEP` | A: of G(r) (0.01) |
| `--container FILE` | the pattern of the empty container |
| `--container-scale TIMES` | how much of it to take away, for as long an exposure and what the sample lets through; or fit (1) |
| `--constant CONSTANT` | fluorescence and stray light for each atom, electrons^2 (X-rays: fitted; neutrons: 0) |
| `--scale SCALE` | of the intensity (fitted) |
| `--smooth R` | take away what shows at distances shorter than R, A, by a polynomial in S(Q); 0: nothing (0.9, or 0.7 rmin if that is less; 0 for data that are no intensities) |
| `--window {none,lorch}` | lorch: damp F(Q) towards its end, for fewer ripples and wider peaks |
| `--polarization SHARE` | how much of the X-rays is polarised in the plane of scattering: 0.5 for a tube, 0 for a vertical plane at a synchrotron or a pattern already corrected (0.5) |
| `--muR MUR` | absorption of a cylindrical sample, not corrected before (0) |
| `--energy` | the detector weighs a photon by its energy, as flat panels with a scintillator do |
| `--accepts SHARE` | of a detector with energy resolution or an analyser: the loss of energy, relative, at which it counts only half of the Compton scattering |
| `--format FORMAT` | of the files (auto) |
| `--bank BANK` | which pattern of the file |
| `-o`, `--output OUTPUT` | name of the new files, without ending |

### cross-section

Neutron powder data in barn per steradian, from the scale of the refined Bragg reflections.

| argument | meaning |
|---|---|
| `project` | refined |
| `--per WHAT` | cell (default), atom, or an element or label, such as the magnetic one |
| `--phase PHASE` | the phase to go by; without it, that with the largest mass |
| `-o`, `--output OUTPUT` | name of the table (PROJECT\_barn.dat) |

### fit-check

Where a fit is bad, whether its esds are right, and which held parameters would mend it.

| argument | meaning |
|---|---|
| `project` | refined, or it is refined first; nothing but the drawing is written |
| `--as-is` | do not refine first |
| `--only NAME [NAME ...]` | look at these parameters, such as '\*.occ' |
| `--most N` | how many parameters to list (15); 0 leaves them out, which is quicker with 'dynamical' |
| `--try N` | refine with each of the first N of them, to see what they really do (0) |
| `--waves` | refine also with a wave of the occupancy in place of every crenel, and compare |
| `--wilson` | only the statistics of a crystal's intensities |
| `-o`, `--output OUTPUT` | name of the drawing (PROJECT\_check.png) |

### combine

The sum, average or difference of powder patterns, with its esds, and whether they agree.

| argument | meaning |
|---|---|
| `files` | patterns of any format that is read |
| `--times T [T ...]` | add up so many times each pattern: 1 -1 is their difference |
| `--average` | the average in place of the sum |
| `--monitors M [M ...]` | how much beam each one had; the average is then for that of the first |
| `--outliers N` | leave out what lies more than N esds from the median of three or more, and make up for it |
| `--join` | with --average: over all that any of them covers, as for a pattern measured in parts |
| `--limits FROM TO` | only between these positions |
| `--format {auto,brml,cif,d1a,gsas,igor,midas,ras,raw,steps,uxd,xrdml,xy}` | of the files (auto) |
| `--bank BANK` | which bank or scan of each file |
| `-o`, `--output OUTPUT` | name of the new file, a .xye (combined) |

### image-combine

The sum, average or difference of the images of an area detector, as a TIFF.

| argument | meaning |
|---|---|
| `images` | images of one detector |
| `--times T [T ...]` | add up so many times each image: 1 -1 is their difference |
| `--average` | the average in place of the sum |
| `--monitors M [M ...]` | how much beam each one had; the average is then for that of the first |
| `--outliers N` | leave out what lies more than N esds from the median of three or more, and make up for it |
| `--pixel MM [MM ...]` | size of the pixels, along the rows and the columns if they differ, where the file has none |
| `--turned HOW` | mirror the images first, as in image-calibrate |
| `--gain GAIN` | photons to a count, for the esds (1) |
| `-o`, `--output OUTPUT` | name of the new files (combined) |

### image-response

How evenly the pixels of an area detector answer, from several images: a gain map for image-integrate.

| argument | meaning |
|---|---|
| `images` | of samples with even rings, best of a glass, with the detector moved between them |
| `--detector FILE [FILE ...]` | from image-calibrate, or a .poni or .imctrl: one, or one for each image |
| `--dark DARK` | an image without beam, to subtract |
| `--dark-scale DARK_SCALE` | so many times (1) |
| `--polarization POLARIZATION` | of the beam, as in image-integrate; needed unless the rings are close to the beam |
| `--plane PLANE` | azimuth of the horizontal, degrees (0) |
| `--no-solid-angle` | the images were corrected for it |
| `--sensor MUT` | thickness of the detector's sensitive layer times its absorption |
| `--mask MASK [MASK ...]` | leave out pixels, as in image-integrate; once for each |
| `--cycles CYCLES` | at most so many (50) |
| `--pixel MM [MM ...]` | size of the pixels, along the rows and the columns if they differ, where the file has none |
| `--turned HOW` | mirror the images first, as in image-calibrate |
| `--gain GAIN` | photons to a count, for the esds (1) |
| `-o`, `--output OUTPUT` | name of the new files (response) |

### voids

Cavities and channels between the atoms: their volumes, the largest sphere in each, the largest that gets through, and a map.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--phase PHASE` | powder: which phase |
| `--probe A` | radius of the ball that must find room (1.2, about that of water; nitrogen 1.8) |
| `--step A` | of the grid (0.2) |
| `--radii NAME=A [NAME=A ...]` | radii of elements or atoms in place of the van der Waals radii, such as O=1.35 |
| `--without NAME [NAME ...]` | leave out these atoms or elements, such as the guests in the cavities |
| `--map MAP` | write the map of the empty space to this .xsf or .ccp4 file |

### solvent

A disordered solvent that cannot be described with atoms: its electrons in the voids of a crystal, and its structure factors for the refinement of the rest (the method that is known as SQUEEZE).

| argument | meaning |
|---|---|
| `project` | the project file |
| `--probe A` | radius of the ball that must find room in a void (1.2) |
| `--step A` | of the grid (0.2) |
| `--radii NAME=A [NAME=A ...]` | radii of elements or atoms in place of the van der Waals radii, such as O=1.35 |
| `--smallest A^3` | leave out voids with less volume (20; a water molecule in a hydrogen bond needs 40) |
| `--rounds ROUNDS` | at most so many rounds of a search and a refinement (10) |
| `--cycles CYCLES` | at most so many cycles of each refinement |
| `-o`, `--output OUTPUT` | name of the new project, without .yaml (<project>\_solvent) |

### absorption

How strongly a substance absorbs X-rays or neutrons, the dispersion corrections of its elements and its absorption edges, at a wavelength or over a range.

| argument | meaning |
|---|---|
| `sample` | a formula such as 'LaB6', or a project |
| `--phase PHASE` | powder project: which phase |
| `--density DENSITY` | g/cm^3; a project's follows from its cell |
| `--wavelength A [A ...]` | one or several (that of the project) |
| `--energy E [E ...]` | in place of wavelengths: keV, for neutrons meV |
| `--range FROM TO` | a table and a drawing over these energies in keV, for neutrons over wavelengths in A |
| `--neutrons` | in place of X-rays |
| `--packing PART` | of the volume that the powder fills, about 0.6 (1) |
| `--radius RADIUS` | of a capillary or can inside, mm |
| `--mass G` | of the powder in a can, g: with --height and --radius in place of --packing |
| `--height MM` | to which the powder fills the can, mm |
| `--thickness THICKNESS` | of a plate, mm |
| `-o`, `--output OUTPUT` | start of the names of the table and the drawing |

### stacking

Layers with stacking faults: describe, draw, simulate, or make a layer of an ordinary structure.

| argument | meaning |
|---|---|
| `file` | project with a phase of layers; or a CIF or project of an ordinary structure, for -o |
| `-o`, `--output OUT` | start of the names of the files written; for an ordinary structure the project to write |
| `--phase NAME` | which phase, if there are several |
| `--laue CLASS` | Laue class of the new layer, such as -1, -3m or 6/mmm; as high as its symmetry is sure to allow if not given |
| `--draw COUNT` | draw so many layers stacked at random |
| `--sequence LAYER [LAYER ...]` | draw these layers one on the other; can be given several times |
| `--view U V` | draw as seen along u a + v b |
| `--seed SEED` | for the random layers |
| `--area L` | draw the electron diffraction pattern of the rods n(h, k) of --zone, up to this l |
| `--zone H K` | for --area (1 0) |
| `--rod H K` | write and draw the intensity along this rod; can be given several times |
| `--top L` | largest l of --rod (5) |
| `--vary STEP [STEP ...]` | powder patterns for several probabilities of these steps, such as 'A>A'; the others that leave the same layer share the rest |
| `--start P` | first probability (0) |
| `--stop P` | last probability (1) |
| `--steps STEPS` | steps between them (10) |
| `--range LOW HIGH` | of the patterns of --vary; those of the project if not given |
| `--step STEP` | between the points of those patterns |

### symmetry

A higher symmetry that a structure has within a tolerance.

| argument | meaning |
|---|---|
| `project` | with the structure, of a crystal or a powder |
| `--shift SHIFT` | an atom may move so far, Angstrom (0.5) |
| `--cell CELL` | the axes may differ by this part of their lengths, and the angles accordingly (0.02) |
| `--occ OCC` | occupancies of equivalent places may differ by this (0.1) |
| `--take N` | show the atoms of this structure of the list, and write only it |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | folder for the projects with the averaged structures |

### texture

Pole figures and the texture index of a refined powder project, or the texture that the corrections of its single patterns make together.

| argument | meaning |
|---|---|
| `projects` | refined projects; several are taken together |
| `--phase PHASE` | only this one |
| `--order ORDER` | fit a texture up to this order to the harmonics that were refined for each pattern alone (without a texture of the phase: up to theirs) |
| `--symmetry {cylindrical,2/m,mmm,none}` | of the sample, for that fit (cylindrical) |
| `--pole H K L` | draw the pole figure of these planes; repeat for more (the three strongest reflections) |
| `--along {x,y,z}` | draw which planes face this axis of the sample; repeat for more (z, or all three) |
| `--step STEP` | degrees between the points (3) |
| `-o`, `--output OUTPUT` | name for the new files |

### scale

Scale the frames of a measurement and correct absorption, by the faces of the crystal or by equivalent reflections; writes \_scaled.hkl and \_scaled.yaml.

| argument | meaning |
|---|---|
| `project` | with a block 'scaling' |
| `-o`, `--output OUTPUT` | name of the new files |

### export

Files for other programs: SHELXL, SHELXT, SIR, FullProf (pcr, magnetic structures too), pyMagCalc (spin waves of a magnetic structure), a CIF or PDB of the model as it stands, for ISODISTORT for instance, or the measured patterns of a powder as columns (xye) or for GSAS (fxye).

| argument | meaning |
|---|---|
| `project` | or a CIF or magnetic CIF, for cif, pdb, pcr and magcalc |
| `to` | shelxl, shelxt, sir, pcr, magcalc, cif, pdb, xye, fxye |
| `-o`, `--output OUTPUT` | name of the files, without ending |
| `--phase PHASE` | of a powder |
| `--pattern PATTERN` | of a powder, for pcr: the first one otherwise |
| `--spin [ION=S ...]` | for magcalc, such as Cu=1/2: that of the free ion otherwise, high spin, for ions of the first transition row |
| `--within A` | for magcalc: exchange constants for all bonds up to this length; otherwise until the bonds hold all spins together |
| `--path [Q ...]` | for magcalc: the points of the path, such as 0,0,0 X=1/2,0,0 |

### adopt

Put a distorted or magnetic structure of a CIF, such as ISODISTORT writes, into the project of its parent.

| argument | meaning |
|---|---|
| `project` | of the parent, with the data |
| `cif` | with the distorted or magnetic structure |
| `output` | the new project |
| `--phase PHASE` | of a powder |
| `--axes AXES` | of the CIF's cell in those of the parent, such as a-b,a+b,2c, if the file does not say |
| `--origin ORIGIN` | of that cell in the parent, such as 0,1/2,0 |
| `--ions [IONS ...]` | such as Fe1=Fe3+, by the labels of the project |

### body

Put a molecule of a file, such as an idealised one, in place of the atoms of a structure, as a rigid body.

| argument | meaning |
|---|---|
| `project` | the project file |
| `molecule` | an .xyz, .mol, .sdf or .pdb file |
| `output` | the new project |
| `--atoms ATOMS [ATOMS ...]` | the atoms of the structure in the order of the file; once for each molecule. Without it, wherever the elements follow each other as in the file |
| `--torsions TORSIONS [TORSIONS ...]` | the bonds that can turn: all, or pairs of atoms of the file, counted from 1, such as 3,5 5,7 |
| `--U {free,one,libration,tls,same}` | how the displacements of the atoms belong together |
| `--anisotropic` | give the atoms six U, with --U libration or tls |
| `--within WITHIN` | how far the atoms may be from the molecule, rms in Angstrom (1.5) |
| `--hydrogens` | the hydrogens of the file too |
| `--phase PHASE` | of a powder |

### restrain

Restraints on bonds and angles from the table (.csv) of the CSD's program Mogul: means and standard deviations in known structures.

| argument | meaning |
|---|---|
| `project` | the project file |
| `table` | the .csv file that Mogul exported |
| `output` | the new project |
| `--phase PHASE` | of a powder |

### transform

The same crystal in another cell, origin or modulation vector, and the subgroups of its symmetry.

| argument | meaning |
|---|---|
| `project` | the project file |
| `--axes AXES` | the new axes by the old ones: a-b,a+b,2c |
| `--origin ORIGIN` | where the new origin lies in the old cell: 0,1/2,1/4 (and x4 ...); with a minus sign first, --origin=-1/4,0,0 |
| `--q Q` | the modulation vector in the new axes, if another than the same one: 0,1.27,0; it may differ by whole numbers |
| `--group GROUP` | keep only this subgroup: a symbol, operations in the new axes with ; between them, or a number from --subgroups |
| `--standard` | the setting of the International Tables, or for a magnetic group that of the BNS tables; with --group the one of the subgroup |
| `--equivalent [N]` | list the other origins and axes for which the operations are the same; with N take one of them |
| `--subgroups` | list the subgroups, for the cell given by --axes and --origin |
| `--index INDEX` | the largest index to list (4) |
| `--lines PROJECT` | with --subgroups: how many lines of a powder pattern each explains; the project is one after `lines` |
| `--pattern PATTERN` | which pattern of that project |
| `--twin` | single crystal: with the lost point operations as twin laws, all domains equal |
| `--modulated [Q]` | write a superstructure as a modulated one, with this q in the basic cell that --axes gives, 0,1/3,0; without them the strongest q and the shortest axes that fit |
| `--harmonics N` | with --modulated: no waves above this order; the structure is then only nearly the same |
| `--tolerance A` | with --modulated: operations of superspace that hold within this distance are symmetry (0.01 A) |
| `--supercell` | the other way: write a commensurate modulated structure as an ordinary one in its supercell |
| `--phase PHASE` | powder: which phase |
| `-o`, `--output OUTPUT` | the new project; its data are written beside it |

### import-cif

Make a project from a CIF, msCIF or magCIF.

| argument | meaning |
|---|---|
| `cif` | the CIF |
| `output` | the new project |
| `--block BLOCK` | which data block, if several hold a structure |
| `--ions ATOM=ION [ATOM=ION ...]` | the ions of magnetic atoms, for their form factors: Fe1=Fe3+ |
| `--radiation {xray,neutron,electron}` | if the file does not say, or for another experiment |

### import-structure

Make a project from the atoms in a PDB, XYZ or RMCProfile (.rmc6f) file, or in a DIF text of RRUFF.

| argument | meaning |
|---|---|
| `file` | the structure |
| `output` | the new project |
| `--cell CELL [CELL ...]` | for a file without one: a, a c, a b c, or all six numbers |
| `--group GROUP` | the space group, if the file has none (P 1) |
| `--radiation {xray,neutron,electron}` | of the experiment (xray) |
| `--whole` | a box of RMCProfile as it is, not laid into one cell |

### import-shelx

Make a project from a SHELXL .ins/.res and .hkl.

| argument | meaning |
|---|---|
| `ins` | the .ins or .res |
| `hkl` | the intensities |
| `output` | the new project |

### import-jana

Make a project from a Jana2020 or Jana2006 structure.

| argument | meaning |
|---|---|
| `structure` | its name, or any of its files |
| `output` | the new project |
| `--block BLOCK` | the name of the data block to take, such as Block2; without it all, if they can be refined together |

### import-gsas

Make a project from one of GSAS-II, a .gpx file, or from its instrument files with data and phases.

| argument | meaning |
|---|---|
| `file` | a .gpx; or patterns, the .instprm or .prm of each (or one for all), and phases as CIFs or an .EXP; without patterns it is for `simulate` |
| `output` | the new project |
| `--pattern PATTERN` | take only the patterns whose names contain this text |
| `--bank BANK` | the bank to take of the data and instrument files |
| `--names NAME [NAME ...]` | names for the patterns, in place of those of their files |

### import-pets

Make a project from a .cif\_pets file of PETS2: electron diffraction, frame by frame.

| argument | meaning |
|---|---|
| `cif_pets` | the file of PETS2 |
| `output` | the new project |
| `--model MODEL` | a project with the structure, for dynamical refinement; without it, the new project is for `solve` |

### gui

Open the graphical interface, a page in the browser.

| argument | meaning |
|---|---|
| `target` | a project, or a folder with projects |
| `--port PORT` | without it, any free one |
| `--no-browser` | only print the address |

### init

Write a new project from a structure and data, or an example to be refined.

| argument | meaning |
|---|---|
| `output` | the project to write, .yaml; one that exists is not replaced |
| `--phase FILE` | the structure: a CIF, another project, PDB, XYZ or RMCProfile; for a mixture once for each phase |
| `--pattern FILE` | a measured powder pattern; several times for several patterns |
| `--hkl FILE` | the intensities of a crystal |
| `--wavelength A` | in A, or an X-ray tube such as Cu, with both its lines; once for all patterns or once for each |
| `--radiation {xray,neutron,electron}` | xray if left out |
| `--format FORMAT` | of the data, if it is not recognised: see `keys format` |
| `--lebail` | only the cells and space groups of the phases: extract the intensities |
| `--example {powder,crystal,magnetic,modulated}` | a small project with simulated data |

### keys

What can be written into a project file, with the meanings.

| argument | meaning |
|---|---|
| `words` | only what has all of these words; a block is one too: crystal, atom, data, refine, parameters, phase, pattern, phase in a pattern |

### commands

The list of commands, or the arguments of one.

| argument | meaning |
|---|---|
| `words` | a command, or words that its description has |

### manual

The manual as text: its contents, a section, or what has some words.

| argument | meaning |
|---|---|
| `words` | the title of a section, or words to look for |
| `--titles` | only the titles of what was found |

### guide

How to work with this program, in short, for AI agents.

| argument | meaning |
|---|---|

### mcp

Let an AI app use this program directly: a server of the Model Context Protocol over standard input and output.

| argument | meaning |
|---|---|
| `folder` | the only folder it may use |

<!-- end of commands -->

## Conventions

- Wyckoff letters, in `check` and the CIF, belong to the coordinates as they are: another choice of equivalent origin can exchange letters,
  as a and b in P -1. A modulated structure gets those of its average, and a setting that no table lists gets none.
- Structure factors: F = sum of f exp(2 pi i h.x). Phases run as x4 = t + q.x.
- U_ij as in CIF, exp(-2 pi^2 sum h_i a*_i U_ij a*_j h_j), in A^2; moments in Bohr magnetons along the unit vectors a/|a|, b/|b|, c/|c|.
- `scale` multiplies |F| of a crystal and |F|^2 of a powder phase.
- An esd in brackets belongs to the last digits. It is multiplied by the goodness of fit S where that is above 1, as SHELXL does.
- The full list stands at the top of `aperiodic/structure.py`.
