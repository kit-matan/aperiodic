# What has changed

What a user notices. The numbers before 1.0 may still bring changes of the project file; they are named here.

## 0.92.0

- `integrate` finds a faint further part of a twin where its spots sit at half a lattice vector of the first part, as they do when two axes are nearly as 1 to the
  root of 3 and the parts are turned by 120 degrees. Before, a part of a few per cent could pass for a second modulation vector.
- A vector that was found counts as half a lattice vector within its error, so that its double is the main reflection it falls on and takes nothing from it.
- Main reflections without intensity, and weaker than the satellites, end `integrate` with an error, however weak the satellites are; before, weak satellites made it a warning only.
- The symmetry of a twin's intensities is told by its large parts, those with at least half the share of the largest. Before, a part of a few per cent, whose
  intensities carry what its neighbours leak into it, could make a true mirror or axis come out as "not obeyed". The line that follows the rotations says which parts were used.
- The table of what `integrate` measured gives, for a twin, the mean I / sigma of each part's own spots by order: taken together, the small parts made a good crystal look weak.

## 0.91.0

- `integrate` without `--q` or `--vectors` no longer gives main reflections without intensity when it takes the spots of a twin's further part for a second vector near
  half a lattice vector: orders of satellites that lie on the same place are counted once, parts are looked for before further vectors, and also with twice a vector
  that was found.
- `integrate` without `--cell` finds the cell where satellites near a third of a lattice vector are as strong as the main reflections; before, it took a cell three times as long.
- What is still doubtful is said, and reaches `warnings` of `--json`: a vector near half a lattice vector, more than one vector, main reflections weaker than the satellites.
  Main reflections without intensity beside satellites with intensity end the run with an error that names `--cell`, `--q` and `--vectors`.
- `integrate` of a centred cell with satellites no longer stops with an error of the program.

## 0.90.0

- `transform --modulated` writes a structure in a supercell as a modulated one: it finds the basic cell, q, the waves, crenels where atoms are missing, and the operations of superspace that the
  supercell does not show. Data and powder settings go along, and |F| of both is compared. `transform --supercell` writes a commensurate modulated structure as an ordinary one.
- A change of the cell that leaves out restraints or ties says so rightly when there are fewer atoms than before.

## 0.89.0

- `refine` ends with `look at this first:` where something is hardly right: an S far from 1, distances and occupancies that cannot be, correlations in the answer for programs. New among them: several atoms with a
  negative U together, with what may be behind it for these data, and a phase whose lines are broader or sharper than in the model while its widths are held.
- `absorption` takes `--mass`, `--height` and `--radius` of a powder in its can in place of a packing that has to be guessed, so that `muR` can be calculated and held.

## 0.88.0

- `rank` refines several models against the same data, side by side, and prints one table: figures, parameters, whether each converged, values that cannot be right. It tells whether a better fit is worth its
  parameters, counting with misfits that go up and down in runs, and in which parts of the pattern two models differ. `--data` does it for several measurements.

## 0.87.0

- `difference` in a pattern takes off a second one, measured without magnetic order, and refines the moments alone. The second pattern is moved to the cell of the first; what the nuclear lines still
  leave behind is measured where the difference falls below its background, and goes into the esds. R factors count the magnetic part only.

## 0.86.0

- `find-k --profile` finds the propagation vector from the whole powder pattern: free heights of all satellites at every trial vector, on lines of symmetry and in the whole zone, or `--along` a line.
  It gives k with its standard uncertainty, says when chance does as well, and tells whether the data exclude the nearest simple fraction (with patterns drawn with that fraction). A table and a drawing are written.
- `find-k` no longer leaves out some of the trial vectors of hexagonal and trigonal cells.

## 0.85.0

- `integrate`: satellites of a smaller part of the crystal are no longer taken for a second vector when the crystal has three parts; an angle near 90 degrees stays free where the lattice needs it, and
  the parts are then turned the right way; a given `--q` goes with the right choice among the axes that a nearly orthogonal cell allows. Cell and vectors have standard uncertainties, and those of the cell go into the project.
- `integrate` tells which rotations of the lattice the intensities obey, each with its R.
- `scale` prints a table by resolution, by order of the satellites and by part of a twin: reflections measured and possible, I / sigma, R_int, R_meas, CC1/2.
- `scale` with `mu` or `contents` but without `crystal` is no error any more; it says how much absorption may be left in the data.
- `check` knows that atoms with crenels take turns: the contents of the cell count the share that is there, and two places that are never filled together are not called too near.
- `fit-check --waves` compares a smooth wave of the occupancy with the sharp steps of a crenel.
- `manual scale` and the like show, after the arguments, the sections on how the command is used.

## 0.84.0

- Powder patterns and reflections of a crystal in one refinement: a block with `crystal: PHASE` among the `patterns`. `magnetic --solve` uses both, too.
- `refine --plot` draws observed against calculated intensities of a crystal; it was refused.

## 0.83.0

- `magnetic --solve` lists every different arrangement of the moments that fits nearly as well as the best (`--within`), says how the moments move in each, and what all have in common.
- `magnetic --solve --waves line collinear circle coplanar` fits these kinds of modulated order one after the other. The new restraint `waves` keeps to one in a refinement.

## 0.82.0

- `integrate` tells a second part of a crystal from a second modulation vector: with b near c times the square root of 3, the spots of a part turned by 60 degrees were taken for
  satellites. A cell that is given is also found when the lattice of the spots is two or three times as large.
- Bruker frames of oblong detectors (768x512 and the like) get the right pixel size, and those whose header names a program version such as 8.5.0.27 can be read.
- `find-k` and the maps work with a project of several patterns; they ended in a traceback.
- Powder data in Igor's text format, as J-PARC writes them, can be read (`format: igor`).
- The log tells how large a modulated moment is from place to place; it showed only the mean, which is zero for a wave.
- `refine: tolerance` sets the largest shift, in esds, at which a refinement may stop. One that cannot go further while its last shift is below a tenth of an esd now counts as converged.

## 0.81.0

- Tutorials [from published papers](examples/papers/README.md) with their measured data and the numbers of the paper beside ours: the magnetic structure of Mn3IrSi, the long-period one of
  Mn3RhGe from 195 to 225 K, and the helix of electric dipoles in BiCu0.1Mn6.9O12 from 150 to 377 K.
- A project that is not YAML, for instance because of a colon in its title, is an error with the line in it for every command; `refine` ended in a traceback.
- A command that needs a package that is not installed says how to install it.

## 0.80.0

Methods from papers of 2024 to 2027:

- `fit-check` tells whether more than chance is at work in a crystal: the wR2 that the esds of the data allow, the share of the weights, and which way the differences go.
- `cross-section`: a refined neutron powder pattern in barn per steradian, by the scale of its own Bragg reflections.
- `spin-models`: every magnetic structure in which all atoms of a site have equal moments, from the spin groups of the crystal, as projects ready to refine.
- `spin` finds bands that split in waves up to the ninth order (h, j and l waves); before, up to the sixth.
- Atoms with a `multipole` block can be modulated. Their densities turn with the molecule from cell to cell.

Corrected: refining an atom with multipoles in a commensurate structure ended in a traceback.

## 0.79.0

- Prepared for the public: licence, terms of the tables of others, installation from GitHub, tests on Mac, Windows and Linux.
- [Examples](examples/README.md): 36 tutorials of GSAS-II and 38 published SHELXL jobs with their data, a file for FullProf, and how to open the cookbook of Jana2020.
- A pattern whose starting values lead beyond all numbers is an error that says what to do; `lines` ended in a traceback.
- `solve` with several modulation vectors makes up to three more searches while the model does not fit; before, it depended on luck whether it was found.
- On a Mac the window starts without a pause of many seconds. A molecule from a `.pdb` file could come out with wrong atoms; no longer.
- Files with accented letters are read and written in the same way on Windows as elsewhere (UTF-8).
- Raman tensors get the same signs on every computer.
- Python 3.11 or later, and spglib 2.8 or later: before, spglib gave some magnetic groups of family 37 wrong names.
- The package is called `aperiodic-crystals` for `pip`, because `aperiodic` there is another program. The command and the Python module are `aperiodic`, as before.
  After an installation of an earlier version: `pip uninstall aperiodic` first.

## 0.78.0

- In a crystal the occupancies of full sites (exactly 1) are held unless the project frees them: `refine: {free: [Pb.occ]}`. Before, they were refined with the scale.

## 0.74.0 to 0.77.0

- Spin waves: a refined magnetic structure as a project for pyMagCalc.
- Magnetic pair distribution functions, the three-dimensional pair function of diffuse scattering (3D-ΔPDF), Hirshfeld atoms.

## 0.67.0 to 0.73.0

- For AI assistants: `--json` for every command, `check`, `init`, `keys`, `manual`, and a server for AI apps (`aperiodic mcp`).
- Jobs of SHELXL read as SHELXL means them; Flack's parameter, weights, disorder, torsion angles, CIFs for archives, disordered solvent; `solve` without a formula and for twins.

## 0.51.0 to 0.66.0

- Reflectometry; structures compared and groups looked up; tensors, vibrations and transitions by symmetry; spin groups, layer and rod groups; files for FullProf.

## 0.34.0 to 0.50.0

- Projects of GSAS-II opened; texture, strain, area detectors, small angles, stacking faults, pair distribution functions, large models by reverse Monte Carlo, many patterns compared.

## 0.33.0

- Inner loops in Rust: long refinements up to 58 times faster.

## Before

- Crystals and powders, modulated, composite and magnetic structures, representation analysis, structure solution, dynamical electron diffraction, detector images,
  the window, the import from Jana2006 and Jana2020.
