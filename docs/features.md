# What Aperiodic does

The [manual](manual.md) tells how, and [this page](checks.md) how each part was checked.

- **Crystals**: every space group and superspace groups with up to three modulation vectors and time reversal; waves of position,
  U, occupancy and moment, crenels, sawtooth and Legendre waves; commensurate and composite crystals; a supercell written as a modulated structure and back; twins, HKLF 5 data, extinction,
  anharmonic displacements, multipoles for charge densities, in modulated structures too; X-rays, neutrons and electrons;
  X-ray and neutron data together for one structure; isotopes, and nuclei that absorb neutrons, with resonances that go with the wavelength.
  Everything is refined that the project does not hold, except the occupancies of full sites.
- **Powders**: Rietveld and Le Bail refinement at constant wavelength and time of flight, any number of phases and patterns, fundamental
  parameters, anisotropic strain, magnetic and modulated phases, and series of temperatures or pressures, with functions fitted to the results.
  Texture from patterns in several directions, with pole figures. From the images of area detectors: calibration, integration (also of each image as it arrives in a folder), strain under load,
  maps of how strongly each pixel answers. Sums, averages and differences of patterns and of images. Flat samples that the beam goes through.
  Without a cell: backgrounds, single lines found and fitted, the cell and space group from them, calibration of instruments.
- **Pair distribution functions**: G(r) made from the measured intensity; X-rays and neutrons together, small particles, series; alone or with
  diffraction patterns. Magnetic ones too: long-range, short-range and modulated order, and from the measured magnetic intensity.
- **Diffuse scattering of single crystals**: the three-dimensional pair function (3D-ΔPDF, with moments 3D-mΔPDF) of a measured map, and the refinement of
  what neighbours do together: who stands next to whom, how distances depend on it, common displacements, spins.
- **Hirshfeld atoms**: form factors from the calculated electron density of the molecules in the field of the crystal (with PySCF), calculated and
  refined by turns, so that X-rays give hydrogen atoms where neutrons see them
- **Checks of a fit**: which held parameters would lower chi^2 and by how much, normal probability plots, where in the data the misfit
  lies, Wilson statistics with tests for a centre and for twins
- **Large disordered models**: reverse Monte Carlo against G(r), F(Q) and Bragg peaks together, with bonds, potentials, rigid molecules and
  atoms that change places.
- **Stacking faults**: layers that follow each other by chance, in powders; probabilities and shifts refined, drawings, electron diffraction, rods.
- **Small angles**: spheres, spheroids, cylinders and shells of many sizes, how closely they stand, unified fits and power laws; distributions of
  sizes without a formula; series of samples; the absolute scale.
- **Reflectometry**: films and multilayers with X-rays and neutrons, several contrasts together, magnetic layers with polarised neutrons, series,
  thicknesses from fringes, scans put together; the ORSO files and those of X-ray diffractometers.
- **Electrons**: dynamical scattering frame by frame, with thickness, orientation, absorption, magnetic moments and the hand of the structure.
- **Models**: symmetry constraints worked out by the program; links, equations with parameters of your own, limits, restraints, riding
  hydrogens, rigid bodies with TLS, symmetry modes of a distorted structure, bonds that turn, waves and any point group as local symmetry; molecules from files;
  restraints on bonds, angles, torsions, planes, chiral volumes and contents, also from a table of Mogul;
  molecules that spin, as density on a sphere.
- **Without a structure**: intensities from detector images (Bruker, CBF, SMV, CrysAlis, HDF5) of crystals and twins, with cell and modulation vectors found on the
  way; the same from peak lists, propagation vectors from powder lines or the whole pattern, scaling and absorption
  of measured intensities, `solve` for crystals, twins, powders and modulated structures, light elements told apart and hydrogens placed;
  molecules of known shape placed in the cell of a powder, and hydrogens from the geometry alone.
- **Magnetism**: representation analysis for one or several propagation vectors, a project for each possible group, and a ranking of them by the data;
  the same for the shifts of a structural transition.
- **Comparing models**: many projects refined side by side, with a table that says which is worth its parameters and where they differ.
- **Results**: density maps, also of maximum entropy, probability maps and one-particle potentials, critical points of charge densities,
  distances and angles with uncertainties, bond valence sums and hydrogen bonds, along t too, cavities and channels, disordered solvent in them, layers of reciprocal space,
  absorption and dispersion against energy, simulated powder patterns, CIF with Wyckoff letters, drawings and films. Torsion angles, least-squares planes and stacked rings. Fit plots for publications, the whole refinement as one CIF with the files to repeat it,
  higher symmetry in a structure, subgroups that explain a pattern, structures compared whatever axes and origins describe them, any space group or
  magnetic group looked up with its positions, moments and reflection conditions, the tensors of physical properties that a group allows, in every domain, the spin group of a magnetic structure (what exchange alone allows, without spin-orbit coupling: altermagnets, free moments, reflections, properties), every magnetic structure that a spin group allows as a project to refine, the layer groups of planes, slabs and two-dimensional crystals and the rod groups of lines and chains, lattice vibrations by symmetry (infrared, Raman tensors and polarisations, what neutrons see of phonons at each Q, and what modes become through a transition), every group between a structure and a distorted one with the splitting of the atomic places as a drawn family tree, common subgroups and paths between two structures that are not so related, the standard setting and the equivalent descriptions, strain between two cells, clusters and outliers among many patterns.
  Signs of systematic errors in a crystal's data, and neutron powder patterns in barn per steradian.
- **In the window**: all commands; structures built from forms and drawn with ellipsoids, polyhedra and moments; limits, background, marked lines and
  outliers set with the mouse; many patterns above each other or as a map; the correlations of a refinement; detector images with rings,
  masks and calibration.
- **By program**: every command from the command line; refinements in steps from a file, or from Python.
- **Other programs**: opens CIF, msCIF, magCIF, SHELXL jobs, Jana2006 and Jana2020 structures, GSAS-II projects and PETS2 files; writes files for SHELXL, SHELXT,
  SIR, FullProf (crystal and magnetic structures, with the data of a powder), ISODISTORT and BayMEM, and projects for spin waves in pyMagCalc; changes cell, origin and symmetry.
