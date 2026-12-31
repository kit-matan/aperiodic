# What is in which file

| File | Contents |
|---|---|
| `symmetry.py` | superspace operations and groups |
| `structure.py` | atoms, parameters, site constraints, structure factors and derivatives |
| `anharmonic.py`, `jpdf.py` | the Gram-Charlier expansion; probability densities and potentials |
| `hirshfeld.py` | Hirshfeld atoms: molecules in the crystal, their densities from PySCF, the rounds of calculation and refinement |
| `multipole.py`, `orbitals.npz`, `radial.npz` | aspherical atoms; orbitals of the free atoms, made by `tools/orbital_table.py` |
| `critical.py` | the density in direct space and its critical points |
| `refine.py` | constraints, least squares, statistics |
| `combine.py` | sums, averages and differences of patterns and images; the response of each pixel |
| `crosssection_commands.py` | neutron powder patterns in barn per steradian |
| `diagnose.py` | what a finished fit tells: held parameters, normal differences, where the misfit lies, Wilson statistics |
| `equations.py`, `joint.py`, `series.py`, `parametric.py` | equations between parameters; several sets of data; series of measurements; functions fitted to their results |
| `commensurate.py` | a commensurate structure written as the ordinary one it is |
| `unfold.py` | a structure in a supercell as a modulated one, and back |
| `transform.py`, `distortion.py` | other cells, origins and subgroups; distorted structures from a CIF |
| `lookup.py`, `group_commands.py` | what the tables say about a group: operations, positions, moments, reflection conditions |
| `tensors.py` | the tensors of physical properties that a group allows |
| `spin_groups.py` | the symmetry of magnetic structures without spin-orbit coupling |
| `spin_models.py` | every pattern of moments that a spin group allows, and its directions in the crystal |
| `subperiodic.py`, `section_commands.py` | layer groups and rod groups: of planes and lines through a crystal, of slabs, and as tables |
| `phonons.py` | vibrations by symmetry: activity, Raman tensors, neutrons, correlations |
| `tree.py`, `common.py`, `tree_drawing.py` | groups between two structures and what each allows; common subgroups and paths; their drawings |
| `magcalc.py` | projects for pyMagCalc: crystal symmetry, bonds, spins |
| `fullprof.py` | .pcr files of crystal and magnetic structures |
| `peaks.py` | cell and modulation vectors from peak lists, propagation vectors from powder lines |
| `satellites.py`, `satellite_commands.py` | the propagation vector from the whole powder pattern: `find-k --profile` |
| `ranking.py`, `ranking_commands.py` | several models against the same data, and which is worth its parameters: `rank` |
| `difference.py` | the magnetic part of a powder pattern: another one moved and taken off, and the errors that remain |
| `images.py`, `integrate.py` | detector images; spots, orientation and intensities |
| `area.py`, `cake.py`, `strain.py` | powders on area detectors: where the detector is; masks, corrections, integration; strain |
| `texture.py` | spherical harmonics for the orientation of the crystallites |
| `pairs.py`, `total.py`, `xray.dat` | pair distribution functions; made from measured intensities; form factors far out and Compton scattering, made by `tools/xray_table.py` |
| `magnetic_pairs.py`, `magnetic_total.py` | magnetic pair distribution functions; made from measured magnetic intensities |
| `diffuse.py`, `diffuse_map.py`, `diffuse_job.py` | diffuse scattering of correlated neighbours; maps of it and their transform, the 3D-ΔPDF; the refinement of both |
| `bigbox.py`, `rmc.py` | large boxes of atoms and their random moves; what they are compared with and what is learnt from them |
| `stacking.py` | layers stacked with faults: what a column of them scatters, and drawings |
| `modes.py` | distorted structures as symmetry modes of their parent |
| `likeness.py`, `normalizer.py` | one structure laid on another; all descriptions with the same operations |
| `magnetic_groups.py`, `magnetic_groups.txt` | the magnetic space groups by name and their settings; the table is made by `tools/magnetic_table.py` |
| `smallangle.py`, `sizes.py` | small angles: models of particles; distributions of their sizes |
| `reflectometry.py` | reflectivity of layers, polarised too; resolution, files and fits |
| `scaling.py`, `attenuation.npz` | scaling and absorption; coefficients made by `tools/attenuation_table.py` |
| `representation.py` | representation analysis and the magnetic groups it leads to |
| `several.py`, `subgroups.py` | the same for several propagation vectors, all arms of a star, and mixed representations; the subgroups that shifts lead to |
| `rust/`, `kernels.py`, `threads.py` | the compiled inner loops, and what calls them; every one has its twin in NumPy, which `tests/test_kernels.py` compares it with |
| `labels.py` | the standard names of representations |
| `solve.py` | charge flipping, the space or superspace group from the phases, atoms from the density |
| `single.py` | a plain single crystal: which start, group and elements the atoms speak for |
| `dual.py` | the second method of `solve`: random atoms, recycled |
| `crenels.py` | crenels, sawtooth waves and alternating elements from the density along t |
| `complete.py` | light elements told apart, hydrogens placed |
| `modulate.py` | modulated structures from the peaks of a powder |
| `moments.py` | the moments of every magnetic group fitted from random starts |
| `beside.py` | reflections of a crystal beside powder patterns in one refinement |
| `arrangements.py` | whether two arrangements of moments are the same, and an arrangement in words |
| `composite.py` | the subsystems of a composite crystal |
| `dynamical.py`, `pets.py` | dynamical electron diffraction; the files of PETS2 |
| `gui.py`, `gui.html`, `views.py`, `model.py`, `compare.py`, `detectorview.py` | the window: its server, its page, what it shows of a project, the forms of the model, many patterns together, and images of detectors |
| `manual.html` | the manual as a page, made from `docs/manual.md` by `tools/manual.py` |
| `app.py`, `tools/installer` | the stand-alone program, and what makes it |
| `bonding.py`, `bvparm.cif` | bond valences and hydrogen bonds; I. D. Brown's table of 2020, unchanged from the IUCr |
| `entropy.py` | densities of maximum entropy, and the files of BayMEM |
| `layers.py`, `simulate.py` | layers of reciprocal space; patterns without data |
| `wyckoff.py`, `wyckoff.npz` | Wyckoff letters; the positions, made by `tools/wyckoff_table.py` |
| `restraints.py`, `riding.py`, `rigid.py`, `local.py`, `molecules.py` | restraints; riding hydrogens; rigid bodies; their local symmetry; molecules from files |
| `fourier.py`, `geometry.py`, `plots.py`, `movie.py` | density maps and their peaks; distances and angles; drawings; films |
| `voids.py`, `solvent.py` | cavities and channels; the scattering of a disordered solvent in them |
| `fundamental.py` | emission spectra and what a diffractometer does to a peak |
| `place.py`, `hydrogens.py` | molecules placed in the cell of a powder; hydrogens from geometry |
| `lines.py`, `indexing.py`, `calibration.py` | single lines of a powder pattern; the cell from them; an instrument from a known cell |
| `profile.py`, `pattern.py`, `background.py`, `readers.py`, `powder.py` | peak shapes; measured patterns, what lies under their peaks, and their files; Le Bail and Rietveld refinement |
| `scattering.py`, `magnetic_table.py` | scattering and magnetic form factors |
| `data.py`, `cif.py`, `shelx.py`, `instructions.py`, `jana.py`, `jana_molecules.py`, `gsas.py`, `project.py` | reflection files, CIF and SHELXL input, Jana and GSAS-II files, YAML projects, CIF output |
| `export.py` | files for other programs |
| `supergroups.py` | the symmetry a structure has beyond its group |
| `clusters.py` | how alike many patterns are |
| `figures.py`, `publish.py`, `archive.py` | fit plots for publication; the whole refinement as one CIF; what an archive asks for, and the files in it |
| `tables.py` | torsion angles, planes, stacked rings |
| `script.py` | refinements from Python and in steps |

After a change of the command line or of `docs/manual.md` run `python tools/manual.py`; a test says if it was forgotten.

Conventions are at the top of `structure.py`. cctbx must be imported before numpy, or Python
crashes; `tests/conftest.py` does that.
