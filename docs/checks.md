# How Aperiodic was checked, and its limits

Every part was compared with something that is independent of the program: a published value, an identity, a sum written out in full, or another
program. This page lists what it was compared with, how far the two agree, and what is [not there yet](#not-there-yet).

## How it was checked

`pytest` runs those that need no other data. The two outside packages are needed only for tests. What `solve`, `magnetic --solve` and dynamical refinement
make of the cookbook's examples stands in the [manual](manual.md) beside each of them.

| Part | Reference |
|---|---|
| Refinement on measured data (THPP, 2975 intensities, disorder occupancies held fixed) | cctbx: every parameter within 0.001 esd, esds within 0.1 % |
| Site constraints and multiplicities, 7 space groups x 10 sites | cctbx |
| Neutron scattering lengths of isotopes and absorbers | their natural mixtures give the natural element within 0.12 fm (Li, Ni, Cd); complex structure factors as a plain sum over the atoms, single crystals and time of flight |
| Area detectors: angles of a tilted detector; an integrated image; `.poni` files | pyFAI 2026.9: the angles to 3 in 10^6 degrees, the pattern to 0.1 %, files both ways |
| Texture: densities, the texture index, pole figures | numerical integrals over the sphere and over all orientations; refinement of simulated patterns |
| Modulated nuclear and magnetic structure factors, 5 superspace groups | plain sum over the atoms of the commensurate supercell |
| Two modulation vectors, nuclear, magnetic and X-ray, 3 superspace groups | plain sum over the atoms of the commensurate supercell, within 1e-6 |
| Waves of two and three vectors, and a wave of their sum | products of Bessel functions |
| Derivatives, symmetry, tied waves and distances with two vectors | finite differences; equivalent reflections; the crystal atom by atom |
| Displacement wave, crenel | Bessel functions, sinc |
| Legendre waves for position and U, 5 superspace groups | plain sum over the commensurate supercell; Jana2020 (CrPO, see below) |
| Commensurate structures, nuclear, magnetic and crenel, 9 combinations of q and t0 | the plain supercell: intensities, absences, equivalents, distances and map; cctbx for one of them; Jana2020 (see below) |
| `transform --modulated` and `--supercell` | random structures in 3 to 6 cells, and structures with crenels, waves of moment and occupancy unfolded from superspace: structure factors within 1e-7 of the strongest, the superspace group and q found again; simulated crystal (`hkl` and `hklm`) and powder data give the same R both ways |
| Crenels and polynomials with two and three vectors, nuclear and magnetic, incommensurate and commensurate, in crystals and powders | their Fourier series; the plain supercell; the crystal atom by atom; finite differences |
| Crenels tied in t | the tie holds through a refinement in which cell, q and atoms move; Jana's CrPO |
| Commensurate refinement; twin whose spots are listed one by one | recovery of simulated structures |
| Derivatives of commensurate structures and of such a twin | finite differences |
| Magnetic structure factor at k = 0 | pyMagCalc `diffraction.py` |
| Rietveld refinement of measured PbSO4 patterns, neutron (D1A) and X-ray (Cu Ka) | GSAS-II: every coordinate, U and cell length within 0.5 esd (neutron 0.1), esds within 1 % |
| Time-of-flight structure factors, neutron and magnetic, on a measured sample (not in the repository) | FullProf: magnetic F^2 within 0.001 for 80 reflections of four models; nuclear intensities within 2.3 % (median 0.3 %) in the backscattering bank |
| Rietveld refinement of three measured time-of-flight banks of that sample | FullProf: Rwp 4.1, 4.7, 5.6 % (FullProf 4.3, 4.7, 6.2). With FullProf's bank weights the coordinates differ by 0.0015 A rms (1.3 FullProf esds, largest 4.2); with equal weights by 0.0028 A |
| Time-of-flight peak shape | numerical convolution |
| Axial-divergence peak shape | direct integration of the published formula |
| Anisotropic strain | the number of independent quartic terms in 11 space groups; the average pattern of crystals with a spread of cells, within 0.4 % of the peak height |
| Fundamental parameters: whole peaks at 15, 40 and 100 degrees, sharp lines | NIST's FPAPC program, within 0.3 % of the peak height with Soller slits |
| Axial divergence of line source, sample and slit | 200,000 traced rays, within 0.15 % of the peak height |
| Readers of detector images, ten kinds of file: pixels, and where each points in space | dxtbx of DIALS, equal to seven digits; for Bruker's files the hand is SAINT's instead |
| Bruker frames of oblong Photon detectors; Igor's text files of powder data | the pixel of 0.135 mm that all sizes of the detector have; files as J-PARC writes them |
| A second part of a crystal or a second vector, where b is near c times the square root of 3 | drawn images: the turn of 60 degrees, one vector and more than 92 % of the spots, with the cell given or not |
| A crystal and a powder in one refinement | intensities, weights and chi^2 are those of the two separate refinements together; derivatives by finite differences; from simulated data, where the crystal has satellites only, the size of the moments, their directions and the scale of the crystal come back |
| `integrate` where the cell or the vectors are not given | drawn images, whose cell, vector and parts are known: satellites at 0.313 b\* as strong as the main reflections give the cell and not one three times as long; orders that lie on each other (m = 2 of a half on a main reflection) are counted once, against all places in a block of the lattice counted by hand, and a vector of a half given besides the true one leaves the intensities of the true one as they are (median ratio 1 within 3 %); parts of 9 and 5 % are found as parts before further vectors; a twin of 60, 25 and 15 % with satellites 0.6 as strong and no cell comes back with its cell, one vector and three parts. Main reflections without intensity that are weaker than the satellites are an error, vectors near a half and several vectors a warning. Parts of 9 and 5 % on weak images, with the cell and without it, come back as three parts turned by 120 degrees and one vector; the search for a part on the lattice that has halves of lattice vectors too finds twelve points of a lattice drawn at 119.4 degrees among 400 at random, nothing in points at random, and nothing where that part is known; a vector 0.004 from (0 1/2 1/2) keeps the same orders as the exact half; intensities drawn with 2/m, on a part of 85 % and on one of 5 % whose values scatter by a factor of two, come back as 2/m (R 0.03 for the axis, 0.4 for the two that were not drawn), where all parts together gave the inversion only |
| Images of a crystal of three parts with a nearly hexagonal net | drawn images: one vector, beta 90.18 and turns of 120 degrees come back, with the cell given and without; the esds of cell and q against the scatter of 30 drawn crystals (0.7 to 1.2 times it with intensities enough) |
| Statistics of scaled data | counts and sums made by hand; CC1/2 of equal signal and noise is 2/3 |
| Crenels in `check` and `fit-check --waves` | least distances by stepping through t; the electrons of the cell from F(0); simulated crystals of both kinds are told apart, and first satellites, which see one harmonic, are not |
| Different magnetic arrangements that fit the same data | the likeness against moments moved cell by cell under all eight operations of Pnma; a helix found again as the only one from a simulated crystal, and one of several from a weak simulated powder |
| Moments held to a line, a circle or a plane | the number of parameters left, counted by hand; slopes against differences |
| Intensities from images of modulated thiourea (Bruker, 787 images) | as measured, equivalent main reflections agree to 7.7 % (in SAINT's files to 21 %); scatter against SAINT's 5 to 17 % for strong ones |
| Intensities from images of cytidine (Pilatus, 6250 images) | DIALS: strong reflections of the scan that can be compared differ by 1.1 %; R_meas 9.3 % (DIALS 7.8 %); solved and refined from them to R1 0.045 |
| Share of the second part of two twins, from their images, then refined | 0.209, 0.2061(4) against the published 0.200(10); 0.463, 0.4629(9) against 0.463(3) |
| R1 of the two twins, from their images, with the reflections and the kind of model that were published | 0.033 (published 0.031); 0.028 (0.026) |
| Integration of a drawn modulated crystal | cell and q come back; intensities within 0.2 % on average, scatter 1.7 % |
| Orbitals of the multipole model | published Hartree-Fock energies of He, Ne and Ar, within 5e-5 |
| Multipole form factors, l = 0 to 4 | the density itself, integrated numerically |
| Allowed multipoles in 9 point groups | character theory |
| Multipoles in modulated structures, axes that turn | sum over the atoms of the supercell, each with its own axes, for q = c*/3 as incommensurate (1e-5 of the strongest) and commensurate (1e-9); a molecule that swings by 20 degrees about one axis, and about three at once, against the integral of Rekis (2027) written out in the test (1e-8; the paper prints no structure factors); finite differences; four special positions |
| Deformation map | the density of the model less that of spherical atoms |
| Hirshfeld atoms: the sum of the atoms of urea (PBE0/def2-SVP) | the exact transform of the molecule's density, from PySCF's integrals: within 0.0014 e of 32 up to sin(theta)/lambda = 1.2 |
| Hirshfeld atoms: structure factors of a molecule on m m 2 | the exact transform of both molecules of the cell; the same crystal in P 1, where every atom is calculated |
| Refinement with Hirshfeld atoms | simulated data of urea: from N-H 0.83 and 0.84 A to 1.006(3) and 0.999(3), true 1.007 and 0.998; R1 0.005, S 1.01. Free atoms stop at 0.85(1) and 0.82(1), R1 0.022 |
| Hirshfeld atoms, measured naphthalene, 62 parameters both times | R1 3.21 to 1.98 %, wR2 11.98 to 6.06 %; C-H 0.94 to 1.05 A with free atoms, 1.082(2) to 1.089(3) A with Hirshfeld atoms (neutrons give about 1.08 to 1.09); difference density 0.059 to 0.027 e/A^3 rms |
| Hirshfeld atoms, a published salt of meloxicam (57 atoms, two S; Zenodo 18338500), 399 parameters both times | R1 3.48 to 2.57 %, wR2 9.08 to 6.59 % (published 3.52 with riding H; 3.52 here); mean C-H 0.95 to 1.08 A, N-H 0.85 to 0.88 and then 1.04 to 1.06 A; four rounds, 13 minutes on four cores |
| Derivatives with multipoles, local axes and symmetry included | finite differences |
| Commensurate phase in a powder, with orientation, strain and magnetic scattering | pattern of the ordinary supercell, 1e-7 |
| Multiplicity, Lorentz factor, preferred orientation, satellites | sum over every reflection of the sphere |
| Irreducible representations and their number on a site, 31 combinations of space group, k and position | spgrep; multiplication and transformation of the basis vectors |
| Standard names of the representations, for points, lines, planes and the general k (4,141 kinds) of all 230 groups, in all 564 settings of gemmi | the characters agree with one and only one of ISOTROPY's table; the same names as Bilbao's table for the 5,296 representations at special points; the pairs that ISOTROPY joins for real moments; the lists of names and groups that Jana2020 shows for Ba5Co5ClO13, Cr2WO6, NiTe2O5, HoNi, Ba6Co6 and PrSrMnO; published names for NaFeSi2O6 and SrFeO3 |
| Mixed representations, 9 cases; arms of a star | the lowest group of a mixture is what those of its parts have in common; the sum of the waves, atom by atom; Mn3AN, R-3; UO2, Pa-3 |
| Magnetic groups of these, for k = 0 and 2k a lattice vector | spglib's group of the crystal as built; the site constraints of `structure.py` |
| Incommensurate models | the wave drawn from the superspace group is the basis vector |
| Several propagation vectors: 20 sets, among them two to four arms, k with 2k, and k = 0 with k | the sum of the waves, atom by atom; the number of free moments; spglib's group; for one vector, the analysis above in 31 cases |
| UO2, three arms of (1 0 0); DyMn6Ge6, k = 0 with (0 0 0.165) | the published groups Pa-3 and Pn-3m' (MAGNDATA); the four of the Jana2020 cookbook |
| Published analyses: jarosites (Wills, Phys. Rev. B 63, 064430), MnWO4 (Urcelay-Olabarria et al., Phys. Rev. B 87, 014419), NiO/MnO, Er2Ti2O7-type pyrochlore | the same representations and groups |
| Derivatives of a powder pattern | finite differences, every parameter |
| Howard's asymmetry; a sawtooth | numerical integration; satellites as sinc functions |
| CIF input: 16 files of Jana's examples; msCIF and magCIF | structure factors of cctbx, within 1e-5; this program's own CIFs, read back |
| Riding hydrogens, single crystals from SHELXL (ephedrine salt, sucrose) | SHELXL's own positions, within 0.0001 A |
| Riding hydrogens in 17 Jana refinements | Jana's own positions, within 0.0004 A; in incommensurate ephedrine the waves of a methyl group differ by up to 0.025 A, because its turn along t is held differently |
| Refinement of the ephedrine salt with 960 parameters (SHELXL: 961 and a floating-origin restraint) | SHELXL's coordinates on the same 49,964 unmerged intensities within 0.17 esd rms, largest 0.63 |
| Derivatives of riding atoms and of every kind of restraint | finite differences |
| Chiral volumes in restraints | cctbx |
| Atoms on a shell, their harmonics and derivatives | SciPy's harmonics; plain sums over atoms written out on the sphere; a molecule that rocks; finite differences |
| Absorption, f' and f'' against energy | f'' and attenuation, from two separate tables, agree by the optical theorem; the International Tables at Mo and Cu K-alpha; neutron cross-sections of V. F. Sears; absorption edges of the X-ray Data Booklet |
| Cavities and channels | holes and windows of close-packed and cubic lattices by hand; cctbx's solvent masks (0.541 and 0.537 of a cell); zeolite LTA with ideal bond lengths: largest sphere in it and through it 10.99 and 4.15 A, 11.05 and 4.21 A in the IZA's database |
| A disordered solvent (`solvent`) | simulated crystal with 20.0 electrons in each void, spread over 3 A: 19.9 found, R1 0.122 becomes 0.001, structure factors those of the atoms that were taken; two published structures: 2 voids of 407 A^3 with 125.5 electrons each and R1 0.039, where PLATON's SQUEEZE has 383 A^3, 124 and 0.044 (its own .fab file, atoms not refined further); 85 electrons in a cell where the published mask has 102, but a quarter of the reflections above 3.3 A were not measured there |
| A free origin | P1, P2_1 and Pm: converges, distances recovered |
| Difference map | cctbx: equal to rounding |
| Map values, sections and physical space at a given t, X-ray, neutron and electron | plain sums; superspace symmetry of the map |
| Observed, difference and Patterson peaks | the atoms of the model, a deleted atom, the vectors between heavy atoms |
| Distances and their uncertainties | cctbx |
| Uncertainties of angles and of modulated distances | the scatter of 1500 structures drawn from the covariance matrix |
| Modulated distances | 1200 cells of the crystal, atom by atom |
| A modulated magnetic phase mixed with silicon | recovery from simulated patterns, with errors as large as the esds say |
| Jana's extinction | the factors in two of Jana2020's outputs, X-ray and neutron, within 0.0007 |
| Derivatives with extinction on the sum of twin domains and on each | finite differences; each domain refined as a crystal of its own |
| The weight of a powder pattern | the same pattern given twice |
| One structure with several sets of data, and reflections with a wavelength each | finite differences; the sets one by one; recovery of simulated structures; Jana2020 (X-ray and neutron blocks, below) |
| Equations between parameters | links and symmetry constraints that say the same; finite differences |
| Cell, origin, q and subgroup transformations, 447 of them | the intensities of every reflection stay what they were |
| `find-k --profile`: the propagation vector from the whole pattern | drawn vectors in three cells; its uncertainty against 200 drawn patterns (scatter 0.99 of it, chi^2 of the true vector higher by 0.99 on average; it should be 1); the law of chance against 200 000 drawn sets of heights; four patterns without satellites, where nothing stands out |
| the same on measured patterns | Mn3RhGe at 200 K: (0 0 0.0605(2)), 0.061 from single peaks of another bank; BiCu0.1Mn6.9O12 at 300 K, without its satellites: (0 0 0.0960(2)), 0.0968(2) from the refined modulation and 0.0974(5) in the paper |
| `rank`: what a useless parameter takes from chi^2 | noise with neighbours correlated by 0, 0.5 and 0.9, where t is (1 + r) / (1 - r) = 1, 3 and 19: found within 3 %; five smooth curves that have nothing to do with it take 0.92 to 1.04 of the unit each. Polynomials of order 1 to 7 on points drawn with order 3: 3 is chosen in more than 90 % |
| `difference`: the magnetic part of a pattern | drawn pairs of patterns, 10 to 14 of each kind: a change of the cell of -0.12 % comes back to 0.001 %, an error of 3 % of the nuclear lines as 2.8 %; the moment within its esd (mean 3.1996 for 3.2, S 0.98); derivatives by finite differences; an offset of 5000 counts leaves the R factors as they are |
| the same on measured patterns | Mn3IrSi, 5 K less 300 K: moment 1.41(2), 1.97(8), -1.70(7), from the full pattern 1.41(5), 1.94(17), -1.66(15), in the paper 1.51(2), 1.8(3), -1.8(2); Mn3RhGe, 200 K less 240 K: 2.180(11) and k = 0.05995(6), from the full pattern 2.224(17) and 0.06006(9). The change of the cell, found from the lines alone, is that of the refined cells: -0.215 and -0.211 %, -0.075 and -0.074 % |
| Cell and modulation vectors of peak lists; propagation vectors of powders | simulated peaks with noise and strangers; Jana2020's indexing example; MnWO4 and DyMn6Ge6 |
| Probability maps and potentials | numerical Fourier transforms; Monte Carlo displacements |
| Local symmetry of molecules, icosahedral groups too | the group acting on the refined molecule; finite differences |
| Absorption by faces, sphere and cylinder; harmonics of the beams | numerical integration, published tables of spheres and cylinders; recovery of simulated errors |
| GSAS-II's widths, strains, constraints and magnetic groups | by hand for a project made for the test; the reflection lists and calculated patterns of finished projects |
| Limits on parameters | the least squares with those parameters held there; the slopes at the limit |
| Isotropy subgroups | nine tilt systems of perovskites after Howard and Stokes; the pattern of a tilted one tells its representation |
| Functions fitted to a series, with correlations | generalised least squares by hand; recovery of simulated transitions |
| Bodies whose bonds turn; molecules from files | finite differences; the bond lengths and angles of the file |
| SHELXL's jobs: thiourea at 180 K, with the listing of SHELXL 2018/3; two more with their results from CIFs | thiourea: averaged intensities and sigmas, R(int) 0.0779, R1 0.0591, wR2 0.1167, S 1.218, parameters and esds as SHELXL prints them; the others: R1 0.0403 and 0.0164 (SHELXL 0.0403 and 0.0162) |
| 58 finished SHELXL jobs from open data on Zenodo (records 3131053, 5078454, 5078513, 7156704, 7829142, 11481470, 13934145, 15240563, 15400170, 15922334, 17017796, 17812268, 18338500, 18899706, 19660309, 20445260, 22811273, 23497076), not refined further | 53 have SHELXL's number of reflections, R1 within 0.0002 and wR2 within 0.0004. Of the rest one has another definition of R1 with extinction, one differs by one reflection, one in its form factors for electrons, one is not explained (wR2 0.1389, SHELXL 0.1411), and one with a solvent mask, electrons and extinction has wR2 0.4885, SHELXL 0.4895 |
| `solve` on 32 of these crystals, from reflections, cell and formula alone | 30 with the published space group and 97 to 100 % of the sites, two of them twins; one disordered; one wrong (from electrons). With the elements alone 28 |
| `solve` on a measured twin of 27 sites (HKLF 5), without its fractions; on simulated twins that it was not told of | every site and element, second domain 0.369 (published 0.360); shares of 0.10, 0.25 and 0.40 found as 0.101, 0.250 and 0.400, none for a single crystal |
| Flack's parameter from quotients, simulated; five of these jobs | shares of 0, 0.3 and 1 come out within their esds, with 15 % errors of absorption too; -0.02(4), 0.024(5), 0.02(4), 0.12(6), 0.07(5), SHELXL -0.03(4), 0.021(6), 0.00(5), 0.10(5), 0.07(5) |
| esds with Friedel opposites apart; suggested weights | in five jobs 0.98 to 1.00 of SHELXL's; in 52 jobs a and b within 0.0035 and 0.056 of what SHELXL suggests (medians) |
| Hydrogens placed by HFIX, ephedrine salt | SHELXL's positions within 0.001 A for CH, CH2 and aromatic CH; methyl and hydroxyl before their turn is refined within 0.13 and 0.22 A |
| Torsion angles, planes, chiral volumes, stacked rings | gemmi; a singular value decomposition; a crystal of known shape; esds by sampled parameters; planes of thiourea as in SHELXL's listing; torsion angles as in SHELXL's CIFs of these jobs, esds 0.97 to 1.02 of theirs |
| The CIF for an archive | completeness by listing every orbit; the printed formula of the weights calculated; the project and data in it give the same refinement again; 37 of these jobs against SHELXL's CIFs: completeness, angles, Friedel pairs, F(000), R factors and Flack's parameter agree, absorption within 3 % |
| SHELXL files | about 28 projects written, read back and calculated: the same R |
| Bond valence sums; hydrogen bonds | by hand; at every t the sums over the atoms of a piece of the crystal; cctbx |
| Densities of maximum entropy | a density whose exact solution is known; the condition of the maximum in four space groups; the five atoms of PbSO4 from its powder pattern, within 0.14 A |
| Critical points of charge densities | the density transformed numerically gives the form factors of the refinement; two hydrogen atoms by hand; nuclei - bonds + rings - cages = 0 in diamond, NaCl, CuZn and a molecular crystal |
| Equivalent descriptions of a structure | cctbx's Euclidean normalisers, all 230 groups; the same intensities |
| Structures compared | the same structure in other axes, origins and of the other hand; known strains and shifts; the change of axes of the server's COMPSTRU example Pb3(PO4)2 |
| Reflection conditions of every space group and setting, and of all 1651 magnetic groups | cctbx; structure factors of an atom anywhere with any moment |
| Tensors allowed by symmetry | the characters of all 122 magnetic point groups, and how many of them allow a moment, polarisation, magnetoelectric and piezomagnetic effect (31, 31, 58, 66); Nye's elastic and piezoelectric constants; random tensors averaged over a group |
| Spin groups | MnF2, MnTe, NiO, Mn3Sn and NiCr2O4 as published, with their tensors; 168 random and known magnetic structures: every operation the same as from spinspg; electrons that hop between the moments: degenerate where the group says so, split elsewhere, spins along the allowed polynomial |
| All magnetic structures of the spin groups | the paper of Nomoto and others (2026), number by number: MnTe, 3 directions with collinear antiparallel and 3 with parallel moments, with their magnetic groups; Mn3Sn, 3 + 3 + 8 + 8 = 22 structures; CoTa3S6, six groups that are not coplanar in cells of 4, and the three magnetic groups of the one with P2_1; CoSO4, 4; DyB4, 3, and 5 in the lower group; the helix of CsCoCl3. In seven crystals: with random couplings of the symmetry of the crystal, no moment feels a torque in any listed direction, except about the axis named as free; the spin group found from the finished structure. Two refinements against simulated data give the size and the angle back |
| Bands split in waves of high order | Tables I, II, III and V of Elcoro and others (2027): the kind of wave of all 1249 groups that they count, built in the test from the point groups; their polynomials of the h, j and l waves of coplanar moments; the number of free terms of each order from Molien's formula |
| Layer and rod groups | the 80 layer groups in random axes and the letters of all their 477 positions as from spglib; 2,344 planes in all 230 space groups: slabs cut from random crystals have the same layer group in spglib; 4,312 lines: axes and origin bring the operations to the standard ones, and the atoms around the line have the matching space group; graphene, BN, MoS2, TaS2, MoSSe, FeSe and phosphorene as published |
| Vibrations by symmetry | the published infrared and Raman modes of ten crystals, Loudon's tensors, the seven Raman lines of SrTiO3 below 105 K; Mulliken's symbols of all 32 point groups from phonopy; random force constants at 31 wave vectors: every degeneracy, and the neutron intensity of every representation |
| Family trees and common subgroups | the 98, 54, 35 and 16 subgroups of m-3m, 6/mmm, 4/mmm and mmm in their 33, 32, 27 and 16 classes; seven published chains; for a tilted perovskite spglib finds in each symmetrised structure the group it was made for; the paths of Burgers, Bain and Buerger, zincblende and wurtzite to rock salt |
| Magnetic pair distribution functions | the amplitudes of a cluster averaged over all directions of Q, one by one; the magnetic Bragg peaks of the program, transformed (within 0.5 %: P2_1/c, ferromagnet, antiferromagnet, spiral); diffpy.mpdf 1.1.0, run on ten models without any free scale: f(r) to 0.7-2.4 %, which is the rounding of its distances to a grid, d(r) to 0.3-2 %. Where d(r) differs more, by 6 %, the reason is known: mpdf folds two kinds of ions with one mean form factor, and its form factor of Ho3+ differs from the one used here |
| Magnetic pair functions from intensities | sums over the moments written by hand (scale within 0.4 %, f(r) within 1 %); diffpy.mpdf 1.1.0 from the same intensities: the same d(r) to all digits |
| Diffuse scattering of correlated neighbours | the squared structure factors of simulated boxes with known disorder of occupancies, distances, displacements and moments, added atom by atom; for two crystals (F m -3 m, P 3_2 2 1) all pairs written out without symmetry; every slope by differences; the transform of one pair by hand |
| Refinement of diffuse maps | simulated maps only: with noise on 101 x 101 x 101 points a correlation of -0.25, one of 0.3, a shift of -0.012 and a common displacement of 0.004 A^2 come back as -0.25002(2), 0.30001(3), -0.012002(2) and 0.00400(1), from zero. No measured map has been tried, nor another program |
| Neutron powders in barn | Paddison's (2025) formulas for the scale of FullProf, constant wavelength and time of flight, to 2 in 10^5, and the worked example at 5 A, 1.80(3) (the one of time of flight cannot be repeated: the numbers printed in the preprint, 2 theta = 9.39 degrees and DIFC = 2814.83, give 0.0136 by its own formula and not the printed 0.0513; they would need a flight path of 68 m, and 0.0513 one of 18 m, so one of the two seems misprinted); the Bragg part of a calculated pattern integrated over Q against a sum over the reflections by hand, within 0.6 %; the background of PbSO4 on D1A is 0.33 barn / sr / atom, where the nuclei by themselves give 0.39 |
| Errors that are no chance | with the weights 1/sigma^2 the gap is S, exactly; five published excesses of positive differences with their significance, and the example of the weights, as Henn (2025) and Henn and others (2026) print them; a simulated crystal with an offset in its intensities, or with sigmas five times too small, shows the signs that they found in theirs. Their data sets themselves were not refined again; 38 other published crystals: gaps of 1.2 to 4.9 |
| Projects for pyMagCalc | pyMagCalc, run on them: the spins and bonds are those of the magnetic CIF, and its spin waves agree with the formulas for a helix (J1-J2 chain), an antiferromagnetic chain, MnO (J2) and the kagome 120 degree order. A project of a kagome antiferromagnet has the same bonds as one written by hand and the same energies to 1e-13 meV |
| Files for FullProf | a separate reader of the .pcr, with FullProf's conventions, gives the nuclear and magnetic intensities of the model for 11 magnetic space groups of types I, III and IV and ten ordinary settings; the convention of its anisotropic parameters was measured on 827 reflections of a real FullProf refinement |
| Magnetic groups from reflections seen and missing | the published groups of MnF2 and LaMnO3 |
| Magnetic groups: names, settings | the operations of Stokes and Campbell's tables, for all 1651; MnF2, Cr2O3, NiO as in MAGNDATA |
| Wyckoff letters | cctbx, for 12 other settings; a place on each of the 1731 positions |
| Half wavelength | cctbx; finite differences; recovery of a simulated share |
| Films of modulated crystals | they cover one period evenly, one vector at a time |
| Modulated magnetic, crenel, twin and extinction refinements | recovery of simulated structures, with errors as large as the esds say |

The magnetic phase of the same sample was refined on the three measured banks at once, with the moment directions fixed as in the
FullProf refinement. The moments agree within their uncertainties, and the same one of four models fits best. The orientation,
absorption and extinction models differ from FullProf's, which is likely behind part of the differences above. In parts of the two low-angle
banks the intensities differ by more; with a smaller alpha in the peak shape this goes away, and it changes the moment by less than its error. No outside program has checked displacement or weight fractions.
The CIF loops for modulations parse, but have not been opened in Jana, VESTA or Jmol.

## Against the Jana2006 cookbook

Seven worked examples of the 2013 Jana2006 cookbook were run on its own data and compared with the
R values it prints (per cent; not part of the tests, and the data are not in the repository).

| Example | Jana2006 | Aperiodic |
|---|---|---|
| 1.1 Zn compound: Rint; R isotropic, anisotropic, with H, with extinction | 3.97; ~6, ~4, 2.5, 2.24 | 3.94; 5.93, 3.79, 2.35, 2.14 |
| 2.1 PbSO4, Le Bail Rp: Gauss, +Y, +X, +asymmetry | 11.5, 8, 6, 5.8 | 11.34, 7.69, 6.10, 5.07 |
| 2.1 PbSO4, Rietveld Rp; R | 6.7; 3.5 | 6.28; 3.3 |
| 2.2 Y2O3, Le Bail Rp: Gauss, +Y, +U, +axial divergence | 7.7, 7.1, 6.9, 4.8 | 7.65, 7.13, 7.05, 4.68 |
| 3.3 CsLiSO4, threefold twin: Rint; R before and after twinning | 6.3; 9, 2.5 | 6.35; 8.2, 2.33 |
| 3.4 Ca2Fe2O5, (3+1)D: R all, main, satellites | 5.98, 4.48, 9.12 | 5.99, 4.57, 8.95 |
| 12.1 Ba5Co5ClO13, magnetic: Rp of P6_3'/m'm'c and P6_3/mm'c' | ~2.8, ~3.0 | 2.26, 2.53 |
| 12.4 MnWO4, incommensurate magnetic, P2/c.1'(a1/2g)0ss: Rp; R all, main, satellites | 5.0; 4.3, 3.0, 6.4 | 4.32; 4.77, 2.47, 8.33 |
| 12.4 MnWO4, the other group, 00s: Rp; R all, main, satellites | 5.6; 5.8, 3.5, 9.5 | 4.90; 6.07, 2.31, 11.86 |

Both magnetic examples favour the same group as in Jana. Limits of the comparison: PbSO4 and
Ca2Fe2O5 started from known models; the steps that solve a structure or find hydrogen in a Fourier
map were done outside the program; for MnWO4 the 2013
text gives R over observed reflections, where Aperiodic's is over all (over all, Jana2020 gives 5.06, 3.08 and
8.13 for the better group); and the peak asymmetry, weights and goodness of fit are defined
differently, so a lower Rp is not by itself a better model.

## Against the Jana2020 cookbook

Jana's own final parameters were put into Aperiodic and the calculated amplitudes compared with those in
Jana's output, as the sum of the differences over the sum of the amplitudes, with one common scale. This tests the
structure factors, not the refinement. It was done before commensurate structures and HKLF 5 data were
supported. It needs scripts and files that are not in the repository. Jana lists only
part of the reflections (10 to 130) for many examples.

| 56 example folders | Number |
|---|---|
| At least one refinement agrees within 0.1 % (X-ray, neutron, magnetic, twinned, two-phase, modulated) | 26 |
| Agree within 0.1 % once overlapping reflections are summed (Ephedrine, Boroncage; the import does it now) | 2 |
| Differ: CsLiSO4 by 0.3 %, HoNi by 0.4 to 3 % | 2 |
| Need a model Aperiodic lacks (rigid molecules, two modulation vectors, anharmonic U, multipoles, commensurate superspace; most were added since) or have no usable Jana output | 26 |

- Jana's extinction formula was worked out afterwards from nine of its outputs, and gives the factors printed there to
  the last digit. It weakens each twin domain on its own. The differences of CsLiSO4 and HoNi came from Aperiodic
  using SHELXL's formula on the sum of the domains. At Jana's parameters CsLiSO4 now has Jana's R values. HoNi differs
  by 0.6 to 0.7 %, at least partly from another Ho3+ form factor; its nuclear amplitudes agree within
  0.002 %. Every example has the same crystal radius, 0.01, so that the import scales g with it is an assumption.
- Commensurate superspace structures agree if the reflections that coincide are added with their phases, which
  was also done outside the program: Na2CO3 and Ephedrine within 0.3 %, CrPO within 0.7 %.
- Written out as an ordinary structure, commensurate Na2CO3 has the 36 atoms of the supercell that Jana made
  from it, within 0.00003 A.
- The electron-diffraction chapter was examined later: see "Dynamical electron diffraction".

Refinements with the same data, Jana's value first (per cent):

| Example | Jana2020 | Aperiodic |
|---|---|---|
| Na2CO3, (3+1)D, 193 parameters: R observed; wR2 all; goodness of fit | 4.18; 11.95; 1.68 | 4.18; 11.94; 1.68 |
| Na2CO3, commensurate, 326 parameters: the same | 3.72; 12.16; 1.51 | 3.71; 12.16; 1.51 |
| CrPO, commensurate, 104 parameters | 2.11; 7.15; 2.68 | 2.11; 7.15; 2.68 |
| Ephedrine, commensurate twin, 206 parameters, first model | 3.65; 9.62; 2.18 | 3.66; 9.63; 2.18 |
| The same, second model | 3.66; 9.66; 2.20 | 3.68; 9.67; 2.20 |
| Ephedrine, q = c*/4, coinciding satellites summed | 3.82; 10.00; 2.27 | 3.82; 10.02; 2.27 |
| Ephedrine, (3+1)D twin, 205 parameters, first model | 3.58; 10.15; 2.76 | 3.59; 10.12; 2.71 |
| The same, second model | 3.76; 10.54; 2.87 | 3.76; 10.51; 2.85 |
| Melilite, (3+2)D, 238 parameters: R observed; wR2 all; goodness of fit | 4.89; 13.58; 2.67 | 4.85; 13.06; 2.52 |
| YPO, (3+1)D, 189 parameters | 5.05; 10.81; 1.83 | 5.05; 10.79; 1.83 |
| PyNinit, two twin laws | 4.07; 7.24; 1.17 | 4.07; 7.23; 1.17 |
| PyNinit, HKLF 5, 317 parameters | 5.42; 10.65; 1.32 | 5.42; 10.64; 1.32 |
| Zn compound, 74 parameters | 2.20; 5.50; 1.36 | 2.20; 5.50; 1.36 |
| CsLiSO4, threefold twin, 43 parameters | 2.05; 6.65; 2.21 | 2.05; 6.64; 2.21 |
| Kamotoite, twin, 218 parameters | 5.01; 11.50; 1.42 | 5.01; 11.51; 1.42 |
| AD3, twin, 317 parameters | 3.62; 13.00; 2.53 | 3.62; 12.98; 2.52 |
| NaNiFe, 93 parameters | 3.55; 10.27; 3.08 | 3.54; 10.27; 3.08 |
| PtCu, 76 parameters | 1.41; 3.68; 1.21 | 1.41; 3.67; 1.20 |
| AgSbS, anharmonic Ag, 32 parameters (Jana 33) | 1.16; 4.05; 1.92 | 1.16; 4.05; 1.91 |
| HoNi, magnetic with extinction, 4 parameters: R; wR2; goodness of fit | 17.35; 44.22; 17.75 | 17.16; 43.81; 17.57 |
| PhenanTin, the supercell as an ordinary structure, 1611 parameters, 2 cycles | 2.58; 6.49; 1.80 | 2.58; 6.49; 1.80 |
| Naphthalene, kappa refinement, 55 parameters (Jana 56): R observed; wR2 all | 3.29; 12.99 | 3.36; 12.91 |
| Naphthalene, multipoles, 106 parameters (Jana 107), 12 cycles, not quite converged | 1.87; 6.04 | 1.78; 5.53 |
| Naphthalene, multipoles from a database, 122 parameters (Jana 123) | 1.64; 5.12 | 1.65; 5.11 |
| Naphthalene, free atoms, all H free, 62 parameters | not in the cookbook | 3.21; 11.98 |
| The same with Hirshfeld atoms, 62 parameters | not in the cookbook | 1.98; 6.06 |
| CrPO powder, Jana's structure, profile and cell refined: Rwp; R all, main, satellites | 5.55; 10.84, 9.91, 12.58 | 5.63; 10.67, 8.57, 13.34 |
| CrPO powder, everything Jana refined, with its ties and distances | as above | 5.65; 9.25, 8.40, 10.75 |
| Ba5Co5ClO13, magnetic, P6_3'/m'm'c: Rp, Rwp; R all | 2.99, 4.94; 5.28 | 2.50, 3.77; 9.02 |
| Ba5Co5ClO13, P6_3/mm'c' | 3.21, 5.10; 7.51 | 2.73, 4.02; 9.11 |

The weights are Jana's, 1/(sigma^2 + (2 a P)^2) with P = (Fo^2 + 2 Fc^2)/3 and a the instability factor of the
refinement (0.01 unless changed). This was found from the weights in 16 of Jana's outputs, which it reproduces to every
printed digit; `import-jana` fills it in. The naphthalene amplitudes, at Jana's own parameters, agree within 0.12 to 0.24 %.
What is left comes from the carbon wavefunction: Jana's free atom scatters 5.127 electrons at sin(theta)/lambda = 0.1, the
International Tables and Aperiodic 5.115.
The refined CrPO powder model keeps Jana's P-O distances near 1.5 and 1.6 A and its tie between two crenels, and its
atoms end 0.006 A rms from Jana's; the amplitudes of the waves differ by up to 0.07 A. The U of chromium comes out slightly
negative, -0.0013(6) against Jana's 0.0026. For Ba5Co5ClO13 the group with the lower
Rwp is the same and the moments agree (Co4, Co5, Co6: -0.31(20), 0.08(18), -2.35(11) against -0.30, 0.23, -2.39 Bohr
magnetons). R is higher than Jana's there, with the largest differences in weak reflections; the backgrounds differ,
but this has not been traced further.

Bond lengths of C1 in Na2CO3 (mean, smallest, largest over t; A), with the parameters of Jana's file:

| | Jana2020 | Aperiodic |
|---|---|---|
| C1-O1 | 1.2860(13), 1.2821(13), 1.2889(13) | 1.2860(5), 1.2821(10), 1.2889(10) |
| C1-O2 | 1.2853(17), 1.2744(17), 1.2934(17) | 1.2853(3), 1.2744(10), 1.2934(10) |

Jana gives the mean the uncertainty of a single distance; Aperiodic's is that of the mean itself. The others
differ in how the program propagates them, since Jana's uncertainties of the coordinates are the smaller ones.

Highest and lowest difference density with the parameters of Jana's file and its limit of 0.5 for
sin(theta)/lambda (e/A^3; Jana's from its CIF output):

| Example | Jana2020 | Aperiodic |
|---|---|---|
| 17equ (powder) | 0.20, -0.25 | 0.20, -0.24 |
| Na2CO3, (3+1)D | 0.49, -0.57 | 0.47, -0.58 |
| Ephedrine, (3+1)D | 0.71, -0.33 | 0.67, -0.47 |
| PyNinit, two twin laws | 0.26, -0.24 | 0.27, -0.25 |
| AD3, twin | 0.10, -0.10 | 0.10, -0.12 |
| NaNiFe | 1.08, -0.84 | 0.97, -0.82 |
| Kamotoite, twin | 2.28, -2.28 | 2.61, -2.42 |
| CrPO, crenels | 2.40, -1.33 | 1.78, -1.10 |
| PbSO4 (powder) | 1.55, -1.91 | 1.26, -0.95 |

The agreement is worst for CrPO, PbSO4 and other powders not listed. Jana weights the coefficients of poorly measured or
badly fitting reflections, which Aperiodic does not; whether that is the whole difference was not established.

## Against the GSAS-II tutorials

The tutorials of GSAS-II are being worked through on their own data. Most of them are in [`examples/gsas2`](../examples/gsas2/README.md), ready to run. So far these are done: Rietveld
refinement, series, magnetic structures, rigid bodies, limits, simulation and searches for k; single lines, cells, Le Bail fits,
backgrounds, instrument profiles and calibration; the solution of structures; single crystals; area detectors, strain and texture; small angles;
pair distribution functions; large disordered models.
Rwp in per cent.

Finished projects of GSAS-II, opened with `import-gsas` and refined further from there:

| Project | GSAS-II | Aperiodic |
|---|---|---|
| PbSO4, X-rays and neutrons together | 6.17 | 6.14 |
| Fluoroapatite; garnet | 10.38; 5.18 | 9.24; 5.1 |
| NAC with CaF2, X-rays and time of flight | 7.70 | 7.55 |
| CuCr2O4 at 7 K | 13.99 | 13.72 |
| Carbidopa, rigid body | 2.19 | 2.14 |
| LaMnO3, magnetic; moment in Bohr magnetons | 6.29; 3.657 | 6.31; 3.65(2) |
| (La,Ca)MnO3, four magnetic groups | 7.55, 11.85, 7.72, 7.62 | 7.53, 11.82, 7.68, 7.54 |
| Cr2WO6 at 150 K; Ba6Co6 without its magnetic lines | 11.69; 15.43 | 11.04; 14.85 |

In the second of the four groups one component of the moment acts on the data only by its square, and is zero: 0.0(2) Bohr magnetons.
GSAS-II gives it as -0.03 with an error of 1.4.

Tutorials repeated from their data:

| Tutorial | It says | Aperiodic |
|---|---|---|
| CuCr2O4 at 17 temperatures | 12.94 to 16.54 | 12.75 to 16.47 |
| the same with limits on the size of the crystallites | 13.26 to 16.54 | 13.16 to 16.48 |
| Carbidopa built from a molecule, with torsions | 2.5 | 2.49 |
| Magnetic II, Cr2WO6 at 4 K, Pnn'm: Rwp; moment | ~11; 2.35(2) | 9.6; 2.15(2), 2.26(2) |
| Magnetic III, Ba6Co6, the same group first: Rwp; moments | 7.48; 3.30 to 3.35 | 7.40; 2.81(3), 2.95(4) |
| Magnetic IV, (Pr,Sr)MnO3: Rwp; moment | 6.15; 3.407(12) | 6.09; 3.406(16) |
| Magnetic V, Mn3O4 | 15.8 to 19.4, finally 15.2 | 15.4 to 15.8 for several models |
| k of Er2Ge2O7, Ba6Co6 and SrTiO3 (its pattern was simulated) | (0 0 0), (0 0 1/2), (0 1/2 0) | the same; in SrTiO3 (0 0 1/2), which is equivalent |

The moments of Ba6Co6 are 10 to 15 % smaller than the tutorial's at the same quality of the fit. GSAS-II 5.11, run on the tutorial's
data with the same models, does not give the tutorial's either: 2.71(4) to 3.01(3) with the moments on Co3 and 2.88(4) to 3.45(8)
with them on Co2, depending on whether the magnetic atom has a displacement parameter of its own. Its magnetic structure factors equal Aperiodic's.

Before there is a structure:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Cell of LaB6 from its lines | 4.15683 | 4.15686(3) |
| Cell of jadarite from its lines, then its Le Bail fit | 11.41 | 11.02; P 21/c, 6.7622, 13.8004, 6.8234, 111.07 |
| Sucrose: its cell, a Le Bail fit, the same with anisotropic strain | 6.0; 5.20 to 5.23 | 5.33; 5.03 |
| LaB6 on a laboratory diffractometer: Le Bail; and Kα2/Kα1 | ~5.8; ~4.9 | 4.79; 4.67 |
| LaB6 with fundamental parameters (NIST 660c): Rwp; SH/L | ~5; 0.063 | 5.04; 0.0635(2) |
| POWGEN calibrated with LaB6: Rwp | 3.24 | 3.13; difC 22596.5(9) |
| One line of steel under 61 loads | drawn only | 4.04(1) 10^-6 per MPa |

The empirical profile that stands for fundamental parameters came out a little different (U V W Y SH/L 0.00078, -0.00208, 0.00223, 0.0453,
0.0252 against 0.00140, -0.00250, 0.00278, 0.0349, 0.0238). Its lines are as wide as those it stands for within 2 % above 75 degrees and
10 % at the lowest angles; why the Gaussian and Lorentzian shares differ was not found.

Structures solved from the tutorials' data, then refined:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Dipyridyl disulfide, X-ray crystal: R1 | 3.205 | 2.90 (wR2 6.30) |
| Jadarite, synchrotron powder, without hydrogen | 10.69 | 9.90 |
| Rubrene, neutrons, time-of-flight crystal: R1 with isotropic U; anisotropic; with scales and extinction | ~10; ~5.9; 5.47 | 10.76; 6.94; 5.58 |
| Sucrose, synchrotron powder, with its 22 hydrogens | 7.65 | 7.31 |
| Quinoline, a rigid molecule placed by `place` | ~7.9 | 7.69 |
| Lactose and water, four bonds that turn, placed by `place` | solved, not refined | 8.7 with restraints; its Le Bail fit 6.85 |

`place` took 2 seconds for quinoline, found ten times, and 25 seconds for lactose with its water, found three times. The molecule of
lactose that comes with the tutorial is not accurate: as a rigid body it stays at 15.3. All the hydrogens of
sucrose were put on the right atoms, with and without the formula.

Crystals from the tutorials. Here R is GSAS-II's Rw, on |F| with weights 1/sigma^2:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Twin of both hands (1b), atoms as they are: one crystal; the twin; share | 2.85; 2.155; 0.433 to 0.44 | 2.89; 2.13; 0.446(10) |
| Merohedral twin of a trigonal crystal (2b), the same | ~25; 5.05; ~0.5 | 25.8; 3.74; 0.4957(9) |
| Twin by four laws (3a): one crystal; atoms as they are; refined | ~17; ~2.26; ~1.8 | 16.7; 2.11; 1.92 |
| Sapphire on TOPAZ, neutrons, 31 settings: type I Lorentzian extinction, without reflections weakened by half | 4.20 | 4.57; Gaussian 4.49 |

3a has a twin share of -0.01(3) beside one crystal of the other hand with 0.3389(13). For sapphire GSAS-II left out more reflections than
the same limits do here, 134 of the first setting against 159.

Powders on area detectors, and texture:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Detector tilted by 45 degrees: distance, tilt; centre (mm) | 1428.569, 44.704; 177.339, 209.759 | 1428.049, 44.719; 177.361, 209.750 |
| Wavelength from 12 images at known steps (A) | 0.241689 | 0.241716(3); 0.241696 from a straight line |
| Steel under load, calibrated on its CeO2 dust: distance, tilt | 1118.899, 1.225 | 1118.950, 1.196 |
| the same: strain along the load at 446 MPa, five steel rings (10^-6) | 1890(37), 2177(29), 2267(30), 1826(29), 1947(38) | 1946(52), 2200(26), 2241(27), 1806(25), 2076(85) |
| the same: strain for each MPa, ring at 2.078 A (10^-6) | 3.93(14) | 3.97(14) |
| NiTi wire, two phases, texture from 10 slices | 7.96 | 7.65 (169 parameters) |
| the same: texture index J of B2; its highest density | 3.44; not given | 3.32; 6.6 at [111] along the wire |
| the same: highest density of B19' along the wire | ~18 | 21.4 at (-1 3 0) |
| NiTi, each slice with harmonics of its own | 4.45 to 10.69 | 4.3 to 9.2 |
| the same, one texture then refined for all | 9.09 with orders 12 and 10 | 10.9 with order 6 |

- The images at known steps have rings that miss by 0.2 to 0.4 pixel, in a pattern that no simple distortion removes at all distances. The two
  ways to the wavelength therefore differ by more than the esds.
- J of B19' is badly determined: 13.2 here, 9.7 to 11.5 with GSAS-II's atoms at the same Rwp, 13.7 with one share of the phases for all slices (Rwp 7.82). GSAS-II
  gives 6.51. Its printed corrections for B2 are reproduced to 5 in 10^7, and J exactly. For the monoclinic phase they fit functions that
  are larger by the square root of 2 for m other than 0 and an azimuth that takes a* and b* as perpendicular; with normalised functions its solution has J near 10.
- Ten slices are few for order 10: densities of B19' go down to -7, where only zero and above is possible.

Small angles:

| Tutorial | GSAS-II | Aperiodic |
|---|---|---|
| Alumina, unified fit, two levels and a power law: radii of gyration (A) | 718(8), 100(4) | 718(8), 101(4) |
| the same: Guinier intensities (1/cm) | 1.017(24) x 10^6, 310(35) | 1.016 x 10^6, 316(38) |
| the same: power of the clumps | 2.73(8) | 2.73(8) |
| Alumina, two lognormal distributions of the same fixed width: radii (A) | 702, 77.8 | 703(7), 78(8) |
| the same: power of the clumps; chi^2 | 2.93(2); 132.3 | 2.93(2); 134.0 |
| Alumina without a formula, maximum entropy: tops of the distribution (A) | ~1600, ~160 | 1607, 165 |
| the same, interior-point gradient | ~1400, ~150 | 1371, 156 |
| Silica in water, 40, 30, 20, 10, 5, 1 %: Rwp | 3.54, 8.21, 3.60, 2.42, 1.80, 2.63 | 3.53, 8.22, 3.57, 2.38, 1.78, 2.64 |
| the same: packing of the hard spheres | 0.483, 0.367, 0.301, 0.191, 0.113, 0.035 | 0.483, 0.367, 0.300, 0.191, 0.113, 0.035 |
| Images: distance and centre from silver behenate (mm) | 564.92; 76.254, 90.02 | 563.54; 76.244, 89.963 |
| Images: absolute scale by glassy carbon | 0.0008519 | 0.0008516(7) |

- GSAS-II's radius of a lognormal distribution and its width mean something else, and were converted: its width is the esd of ln r times the square root of 2, its radius the
  mean of the distribution. Its volumes in the silica series are larger by the square root of 2 in all six samples.
- The rings of the silver behenate are smeared outwards from the second order on, so the distance hangs on how they are weighted: with equal
  weights it is 564.89. The tilt, 2.6 degrees in the tutorial and 0.6(2) here, is not determined by these rings.

Pair distribution functions, which GSAS-II gives to PDFfit2 and Aperiodic fits itself, with Qmax and range as in the tutorials:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Nickel, neutrons | 6.975 | 6.95 |
| Nickel, neutrons and X-rays together | 7.00 | 7.10 |
| the same: scales; Qdamp | 1.0544, 0.7324; 0.0304, 0.0631 | 1.0545, 0.7325; 0.0305, 0.0631 |
| the same: a; U; delta2 | 3.53157; 0.005445; 2.252 | 3.53157; 0.005445; 2.250 |
| LaMnO3 at 300 K, seven symmetry modes | 11.08 | 11.10 |
| the same: amplitudes (A) of two modes of La | 0.5453, 0.0865 | 0.5450, 0.0866 |
| the same: amplitudes of five modes of O | 0.1539, 0.3609, 0.9181, 1.2025, 0.0396 | 0.1540, 0.3615, 0.9186, 1.2028, 0.0393 |
| LaMnO3 from 300 to 1150 K, 11 temperatures | all ~10 | 11.1 to 9.0 |
| CdSe, bulk: Rwp; Qdamp | ~17; 0.04933 | 16.2; 0.04934 |
| CdSe, 3 nm: Rwp; diameter (A) | ~30; 27.3 | 28.9; 29.8 |

- PDFfit2 divides each peak of G(r) by r, Aperiodic by the distance of the two atoms, as the definition has it. That is the difference in Rwp for nickel together
  and LaMnO3: divided by r they fit to 7.00 and 11.07.
- With the diameter of the CdSe particles held at the tutorial's 27.3 A the fit is worse, 29.1: it was probably stopped before its minimum. Six U for each
  atom would fit much better, 12.2 for the bulk and 16.9 for the particles, whose diameter then comes out at 33.7 A.
- LaMnO3 changes between 730 and 750 K: the mode M2+ of O drops from 0.32 to 0.11 A.

G(r) made from measured data by `total-scattering`, on an absolute scale:

| Data | Should be | Aperiodic |
|---|---|---|
| Nickel, simulated intensities with noise: scale; density, if not given (atoms/A^3) | 1; 0.0914 | 0.99-1.01; 0.091 |
| the same: rms difference to the exact G(r); its esd | | 0.15-0.18; 0.17 |
| Silicon, image of a GSAS-II tutorial at 300 mm, no empty container, to 15.5 1/A: scale; U (A^2); Rwp | 1; ~0.006 | 0.97; 0.0056; 14 |
| the same at 200 mm, where the beam goes through the panel at larger angles | 1 | 0.77 |
| SrTiO3 at 5 K, F(Q) of ISIS: correlation with the published G(r); density (atoms/A^3) | 1; 0.08450 | 0.99996; 0.08450 |
| GaPO4, S(Q) of ISIS: correlation with the published G(r) | 1 | 1.0000 |

What `refine` says at its end: counts drawn with mu R = 0.8 and refined without give three negative U and the sentence on absorption, and none of it with the right mu R; the mu R that goes with a shift of all U
(Hewat 1979) agrees within 3 % with a cylinder integrated point by point; lines of a second phase drawn broader or sharper than in the model are named, and with the right width they are not. mu R from
mass and can: vanadium by hand from its cross-sections, 1 %.

Checks of a fit by `fit-check`:

| Check | Should be | Aperiodic |
|---|---|---|
| PbSO4, neutrons: chi^2 / S^2 falls if S.occ, O3.occ is freed; refined, estimated | 235.2, 25.1 | 239.7, 26.1 |
| the same, X-rays: the ratio of the two wavelengths | 73.3 | 72.6 |
| 40 atoms at random, U 0.04, I = 0.35 F^2, three groups: B; scale | 3.16; 0.35 | within 4 esds |
| mean \|L\| in P 1, ten crystals; the same as twins of equal parts | 0.5; 0.375 | 0.486-0.507; 0.366-0.384 |

Sums of patterns and images, and maps of the response of a detector, on simulated counts:

| Check | Should be | Aperiodic |
|---|---|---|
| esd of an average of two patterns on different points, over a window; scatter in 200 trials | the same | within 15 % |
| three images with a cosmic ray, added: (sum - true) / esd, mean and spread | 0, 1 | within 0.02 |
| the pattern of an average with its image of variances, and that of the sum: esds | the same | within 0.2 % |
| response of pixels that differ by 3 %, one part by 10 %, from six places: error, and what the counts allow | the same | 0.56 %, 0.55 % |

Large disordered models, which GSAS-II gives to RMCProfile and fullrmc and Aperiodic moves itself. The spread over the box is in brackets:

| Tutorial | It says | Aperiodic |
|---|---|---|
| SF6, neutrons, average structure: Rwp | ~0.56 | 0.56 |
| the same, F on a shell with harmonics up to l = 8: Rwp; R of the 15 intensities; S-F (A) | - | 0.48; 0.030, against 0.051; 1.546(3) |
| SF6, 378 atoms: S-F (A); turn of the molecules (deg) | 1.566(15); 28.6(13.2) | 1.571(59); 24.9(10.7) |
| the same: peaks of G(r) at S-F and F-F (A) | 1.58, 2.20 | 1.57, 2.19 |
| SrTiO3, neutrons, average structure: Rwp; a, c (A) | ~7.19; 5.5061, 7.7926 | 7.07; 5.5073(5), 7.7935(12) |
| SrTiO3, 2880 atoms: Ti-O (A) | 1.952(19) | 1.952(70) |
| the same: scales of G(r) and F(Q), 1/1.14 and 1/1.21 | 0.88, 0.83 | 0.84, 0.82 |
| GaPO4, neutrons, average structure: Rwp | ~5.25 | 5.21 |
| GaPO4, 2592 atoms, neutrons and X-rays: P-O (A) | 1.570(59) | 1.565(132) |
| the same: peaks of G(r) at P-O and Ga-O (A) | 1.53, 1.73 | 1.53, 1.81 |
| GaPO4, X-rays and potentials: Ga-O, P-O (A) | 1.817(43), 1.517(37) | 1.815(32), 1.520(33) |
| the same: O-Ga-O, O-P-O (deg) | 109.34(5.72), 109.36(5.82) | 109.34(6.14), 109.34(6.05) |
| Nickel, X-rays, 500 atoms: scale; peak at Ni-Ni (A) | 0.325; 2.49 | 0.328; 2.49 |

- The measured G(r) of GaPO4 has its Ga-O peak at 1.82 A, not at 1.73 as the tutorial says.
- How far bonds spread depends on the weights of the data and the limits, which are free choices; the means hardly do.
- The average structure of SF6 with six atoms at fixed places has S-F at 1.456 A, 0.1 A too short, because the molecules swing. On a shell the
  length comes out nearly right, from the Bragg peaks alone. With l = 12 the data no longer hold the harmonics (its density is
  below zero on 42 % of the sphere, against 8 % at l = 8).
- With molecules of SF6 that are rigid at the mean bond length of 1.456 A, G(r) cannot be met, in the tutorial neither: the thermal turning
  shortens the mean bond. At 1.561 A, with less spread and the scale left at 1, chi^2 of G(r) falls to a tenth.

Stacking faults, which GSAS-II gives to DIFFaX and Aperiodic calculates itself. In the tutorials the faults are changed by hand; Aperiodic refines them:

| Tutorial | It says | Aperiodic |
|---|---|---|
| Diamond: single-crystal streaks, powder pattern, series from lonsdaleite to diamond, clusters of faults | pictures | the same, compared by eye |
| Keokuk kaolinite, hardly any faults: shift of the layers along a and b | -0.368, -0.0246 | -0.36826(13), -0.02392(7) |
| the same: Rwp; of an ordinary Rietveld refinement | not given | 25.9; 24.7 |
| Georgia kaolinite, layers A and B: probability that a layer follows its own kind | 0.8 | 0.764(2) |
| the same: Rwp | not given | 15.7 |

- Regular stackings give the patterns of diamond and lonsdaleite calculated from their unit cells, to 1 % of the highest peak.

Symmetry, many patterns, plots, CIF files and scripts:

| Tutorial | It says | Aperiodic |
|---|---|---|
| BaTiO3, P4mm and R3m: higher symmetry | P4/mmm, Pm-3m; R-3m, P-43m, Pm-3m | the same but P-43m, in which the atoms lie as in Pm-3m |
| NIXQAM, published in P1: higher symmetry | Cc, C2, Fdd2 | the same |
| PbSO4 in a made-up Imma: subgroups with the same cell | 51 without the centring | 51, and 15 with it |
| the same: subgroups that explain the measured lines | Pnma, Pmma, Pn21a; Pnma to be tried first | Of index 2 Pnma and Pmma explain all 30 lines, Pnma with fewer lines that could be there |
| 34 time-of-flight patterns: patterns apart from the rest | 0, 26 and 1, 30 | the same four, in two clusters of two |
| Publication plot of LaB6, Le Bail fit: Rwp | 4.68 | 4.21 |
| Complete CIF of a refinement | a file for a journal | PbSO4 with X-rays and neutrons: every item and value valid by the IUCr's core and powder dictionaries |
| Script, PbSO4: Rwp after the background, X-rays and neutrons | 40.88, 18.65 | 38.33, 18.63 |
| the same: after the last of six steps | not given | 10.22, 4.56 |
| Script: a pattern of D1A simulated, 5 to 120 degrees in steps of 0.01 | a picture | done, 11501 points |

- Clusters and distances agree with those of scikit-learn to 1e-9. So do the clusters of affinity propagation and mean shift, the border
  of its support vector machine to 0.2 % and its isolation forest to 0.03, the scatter of random trees. On the 34 patterns k-means, linked patterns and the tree find
  the three groups; mean shift parts one pair, and affinity propagation cuts the 30 mixtures into four.
- Drawings for Grace were opened with it. Those for Igor Pro follow its text format and could not be tried in it; files for Origin are not
  written, the `.csv` opens there.
- With U, V and W of the X-ray pattern all free in the last step, its Gaussian width would become negative at the end. The value above has W alone free there.

## Against published reflectivities

Formulas first: the reflectivity of layers agrees with values of Motofit that come with refnx to 10^-15, with those of refl1d for absorbing layers to 3 x 10^-12 (relative), and
with ORSO's table for a stack whose magnetisation turns, in all four spin channels, to 1.5 x 10^-8. The tests compare it with the linear equations at the interfaces, solved directly.

Then measured data, which are not in the repository. Roughnesses and thicknesses are in A, scattering length densities (SLD) in 10^-6 A^-2:

| Data | Published fit | Aperiodic |
|---|---|---|
| Polymer film in three waters, neutrons (refnx): oxide, polymer | 8.1, 211.3 | 8.1(6), 211.3(4) |
| the same: SLD of the polymer, share of water in it; chi^2 of all three | 0.269, 0.039; 1496 | 0.269(14), 0.039(4); 1502 |
| SiO2 on silicon, neutrons (GenX, Zenodo 5770518): thickness, SLD | 1211.3(5), 4.109(20) | 1211.4(5), 4.112(19) |
| the same: roughnesses; background | 5.6(3), 4.5(12); 3.8(7) x 10^-6 | 5.7(3), 4(1); 3.7(7) x 10^-6 |
| Mirror of 30 Ru/C pairs, X-rays (X-Ray Calc, Zenodo 22788857): period, Ru base | 67.96 (mean), 130.25 | 68.03, 130.16(15) |
| the same: roughnesses | 3.34, 3.04, 2.81, 5.0 | 3.55(2), 3.28(2), 2.81(5), 4.82(9) |
| Au on Cr on silicon, synchrotron X-rays (Zenodo 18548583): thicknesses | 304.67, 82.39 | 304.86(6), 82.47(12) |
| the same: roughnesses; SLD of the gold | 5.3, 2.55, 6.0; 126.5 | 4.88, 2.65, 4.38; 129.4(7) |

- The mirror was fitted with all pairs alike, where the published one lets the thicknesses drift with depth, so its goodness of fit is 1.69 even with 10 % added to the errors.
- The gold film does not fit within its errors (goodness of fit 3.7), so the esds of its values say less than the differences do.
- Started 160 A off and with a wrong density, `--search` found the SiO2 film from three different seeds; without it the fit stayed in a wrong minimum.
- No open measured data with polarised neutrons were at hand. A simulated iron film with 3 % noise, started from wrong values, came back as 249.98(4) A (250),
  4.603(5) (4.6) and 24.96(4) degrees (25), goodness of fit 1.01.

## Against published papers with open data

Measured patterns that the authors gave away, refined from the beginning with projects written here; the steps are in [`examples/papers`](../examples/papers/README.md). Neutron powders of WISH, one bank each.

| Structure | Number | Paper | Aperiodic |
|---|---|---|---|
| BiCu0.1Mn6.9O12, 600 K | O y, z | 0.3126(2), 0.1755(2) | 0.3126(2), 0.1756(2) |
| | U of Bi (A^2) | 0.056(2) | 0.055(2) |
| the same, 300 K, helix | third component of q | 0.0974(5) | 0.0968(2) |
| | displacement of Bi (A) | 0.38 (table), 0.41(1) (text) | 0.36 |
| Mn3IrSi, 300 K | Mn x, y, z | 0.1179(13), 0.2073(8), 0.4549(7) | 0.1172(7), 0.2074(5), 0.4563(5) |
| the same, 5 K | group; moment (Bohr magnetons) | P2_13; 2.92(1) | P2_13; 2.92 |
| Mn3RhGe, 200 K | group | P2_12_12_1.1'(00g)000s | the same |
| | third component of k; moment | 0.0663(1); 1.8(2) | 0.0601(1); 2.22(2) |

- The cells are 0.09 to 0.12 % larger than in the papers, because the scale of the times of flight is that of the headers and was not calibrated.
- The vector of Mn3RhGe differs by far more than its esds. It changes by 0.002 per kelvin there, and the other temperatures of the same data lie on one curve with it; a different
  temperature of 3 K would explain it. This was not settled, nor was the difference of the moments. A second solution fits almost as well.

## Structures opened from Jana

With Jana's final parameters and only the scale (powders: scales and background) refined, against the R value
Jana printed (per cent; the files are not in the repository):

| Structure | Jana | Aperiodic |
|---|---|---|
| Crystals, R observed: NaNiFe, PtCu, CrPO (three models), YPO | 3.55, 1.41, 11.11, 10.86, 5.66, 5.05 | 3.55, 1.41, 11.10, 10.86, 5.66, 5.08 |
| Dinitros, a molecule in two orientations: R observed, everything refined | 3.9 | 3.91 |
| Boroncage, a molecule in two or four positions, three models: the same | 12.24, 6.92, 5.50 | 12.21, 7.01, 5.45 |
| PhenanTin, (3+1)D commensurate, molecule with translation and rotation waves: R observed, wR2 | 2.60, 6.45 | 2.61, 6.47 |
| PFPhenyl powder, four phenyl rings of one shape: wRp, 116 parameters in both | 3.17 | 3.17 |
| Twinned crystals, R observed: PyNinit, AD3 | 3.83, 18.33 | 3.82, 18.32 |
| Powders, wRp: Ba5Co5, Ba6Co6, MnWO4, mGM | - | within about 0.01 |
| CrPO powder, wRp | 5.55 | 5.54 |
| CandAt and Twoph powders, wRp; their phases have their own widths | 2.82, 3.50 | 2.80, 3.47 |
| Cr2WO6 (two patterns) and PbSO4 powders, wRp; asymmetric peaks | 20.76, 9.48; 8.71 | 20.77, 9.50; 8.75 |
| A structure on three banks, time of flight, wRp | 9.23, 7.10, 4.83 | 9.40, 7.04, 5.08 |
| The same with everything refined that Jana refined | as above | 9.30, 6.95, 4.96 |
| Two patterns, time of flight, Le Bail, wRp | 17.07, 4.01 | 16.87, 3.61 |

Powders that use fundamental parameters, refined here from Jana2020's own starting files:

| Structure | | Jana2020 | Aperiodic |
|---|---|---|---|
| LaPO4, sharp lines | wRp; crystallite size, nm | 4.22; 36.9 | 4.22; 37.3(3) |
| LaPO4, nanocrystals | wRp; crystallite size, nm | 3.28; 3.85 | 3.29; 3.87(3) |
| CaTeO3 (NB-LM01MO_030), two phases, Le Bail | wRp | 9.37 | 8.94 |

File types without an example were checked with Jana2020 itself: it calculated small test structures written for this
purpose, at given parameters (sum of the differences of |F| over the sum of |F|, per cent). Eight of them, with Jana's numbers,
are in `tests/jana2020`.

| Test structures | difference |
|---|---|
| rigid molecules: S; waves of occupancy, displacement, rotation, T, L and S; atoms with waves of their own | 0.031 to 0.035 |
| rigid molecules in composites; in mixtures of phases | 0.03; 0.025 to 0.046 |
| crenels with two and three q, also with waves or Legendre polynomials | 0.014 to 0.019 |
| powders with two q | 0.022 to 0.025, with the same satellites |
| powders with two data blocks, X-ray and neutron | up to 0.045; profiles 0.1 to 0.4 |
| crystals with two data blocks, more than six scales, twins with several scales | 0.02 to 0.03 of the intensities |
| a crystal with an X-ray and a neutron block, refined by Jana2020 on simulated intensities | the same R1 1.17 % and wR2 3.25 % |
| time-of-flight powders, ordinary and thermal peak positions, in Jana2020's new order of the terms | profiles 0.4; 0.1 to 0.23 |
| dynamical twins with whole-number laws | 0.6 to 0.75 of the observed amplitudes (0.7 without a twin) |

Powders with an anisotropic strain tensor, refined from Jana2020's final files:

| Structure | Jana2020, wRp | Aperiodic, wRp |
|---|---|---|
| MnWO4 (33.7 without the tensor) | 11.61 | 11.06 |
| KSm(MoO4)2, (3+1)D with 35 terms, Le Bail; only background and intensities refined | 4.89 | 3.5 |

- The units of Jana's strain terms were worked out from these two examples. Its terms are components of the
  symmetric tensor (st220 counts six times) for a FWHM in 0.01 degrees; both patterns fit best with exactly
  that scale. Of KSm's terms, five that the group forbids are left out, and the import says so. For time of flight no
  example was at hand, so there the tensor is reported and not imported. Spectra other than Cu Ka are taken 0.5 mA wide, and the import says so.
- Without Soller slits the axial peak shape differs from NIST's by up to 5 % of the peak height at 12 degrees for
  very sharp lines, and by less than 0.1 % from 60 degrees. Traced rays support Aperiodic's at 20 degrees; the
  reason for NIST's was not established.
- CaTeO3 at 14 temperatures, refined as a series: Rwp 8.3 to 9.1 %, Jana 8.7 to 9.5 %. The cells agree within 0.004 A up to 210 C and
  differ by up to 0.12 A from 240 to 300 C, which is not traced. Twelve cycles did not bring any of the 14 to convergence.
- CrPO from its reflections alone (`solve`, then anisotropic): R1 7.2 %, wR2 24.1 % with 123 parameters; Jana's model on the same data 7.3 %
  and 24.9 % with 117.
- Ba5Co5ClO13 with the two magnetic models of ISODISTORT in Jana's example: Rwp 3.27 and 3.05 %, ranked as in Jana.
- Scaling: kamotoite's R_int falls from 0.157 to 0.067 and its R1 from 5.0 to 3.7 %.
- Boroncage with icosahedral symmetry: R1 11.85 % with 77 parameters, against 11.80 % with 124.
- All 126 structures in the Jana2020 example files can be read.
- Melilite: at Jana's own parameters the R values are Jana's for the main reflections and for each kind of
  satellite, within 0.03, and wR2 within 0.1. Yet Jana prints 13.58 for the wR2 of all of them together, where its
  parts give 13.11 here. This is not traced.
- In Boroncage's last model Aperiodic refines S as well, 16 parameters more than Jana.
- Where a Jana example has one propagation vector and its cell can be compared directly, its magnetic group is
  among those `aperiodic magnetic` lists (22 of 22). Not compared: one MnWO4 model in a centred setting.
- DyMn6Ge6, k = 0 with (0, 0, 0.165): the four groups of the cookbook are in the list. Refined from the starting moments of
  `aperiodic magnetic`, wRp is 6.85, 6.70, 6.61 and 6.67 % for its subgroups 1 to 4, against Jana's 7.2, 6.8, 6.7 (5.9 in
  a second version) and 6.7. Both prefer subgroup 3, the published one. The form factor of Dy3+ differs (see the end of this list), and all
  moments the group allows were free here. Groups of lower symmetry fit slightly better (6.30 %), with more
  parameters and a Dy moment above 10 muB, and several of those did not converge.
- Three things were read off Jana's own calculated profiles or fits: the asymmetry formula (within about 0.2 %);
  that it uses the absolute value of a negative squared width; and that its absorption for time of flight is
  exp(-A d), with d and not the wavelength. The import converts A to `muR`.
- Not traced: the remaining 0.25 of one time-of-flight bank, and two Cr2WO6 refinements (`_cell`) that give 9.50 here
  against Jana's 9.24 and 9.18.
- In all three banks with everything refined, U of the second phase's F atom comes out negative, so its atoms
  are not determined by these data.
- Jana's own table of the Dy3+ form factor with `j0j2` is 1.133 at Q = 0 instead of 1. With that table
  Aperiodic's wRp for DyMn6Ge6 is Jana's; with the correct one it is 0.4 higher and moments come out larger.

## Not there yet

- `integrate` follows a crystal that jumps during a scan only roughly.
- `integrate` without `--cell` can still take a twin whose satellites are as strong as its main reflections for one crystal in a larger cell, or the spots of its parts for satellites of further vectors: of eight such drawn twins seven came back right, and one, with parts of 40, 35 and 25 % and satellites 1.5 times as strong as the main reflections, as one crystal in a hexagonal cell with three vectors near a half, which is said. A cell found this way can also come out with beta = 90 where it is 90.2.
- The readers for EDF, Rigaku R-AXIS and MIDAS files, and those for structures of RRUFF, PDB, XYZ and RMCProfile, were checked with files
  written for the purpose (EDF, R-AXIS and MIDAS against the packages fabio and zarr), not with files of the instruments.
- The reader of `scale` for XDS follows a description and was not tried with real files, like those for Bruker's `.brml` and version 4 of `.raw`.
- SHELXL, SHELXT, SIR, FullProf and ISODISTORT themselves were not run here (a listing of SHELXL came with open data); their files were checked by reading them back, or with files from elsewhere.
- Of HDF5 images, a real NXmx file was measured; Dectris' own `_master.h5` was tried with drawn images only.
- The files for BayMEM were written after its manual and not run in it. Critical points have no uncertainties.
- I. D. Brown's table of bond valences (`aperiodic/bvparm.cif`) may be passed on without a fee and for non-profit purposes only, with its notice.
- `solve` does not see a twin of exactly equal domains by itself: its intensities have the symmetry of the lattice.
- `solve` found crenels in twins that were simulated or put together from the measured intensities of CrPO; a measured twin with crenels
  was not at hand. From powders it found them in simulated patterns only: the measured one of CrPO does not distinguish
  them from smooth waves.
- Reflectometry with polarised neutrons was tried with simulated data only, and does not know the splitting of the two spins in a strong field.
- What the import from Jana refuses (see the manual). None of the 126 examples that were tried needs any of it.
- The stand-alone programs are made on GitHub (Actions, Installer), where each refines an example
  and measures drawn Eiger images. Their window was tried on Linux only.
  The one for Mac is for Apple processors, and none is signed.
