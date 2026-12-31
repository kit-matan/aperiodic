# Aperiodic for AI agents

Aperiodic refines crystal structures from diffraction data. A project is one YAML file with the model, the names of the data files and the settings. Every command
takes `--json` and then prints one JSON object and nothing else.

## Five commands

```bash
aperiodic init job.yaml --phase PbSO4.cif --pattern data.xy --wavelength Cu   # a powder; a crystal: --hkl data.hkl
aperiodic check job.yaml --json          # every mistake at once, or the model as built
aperiodic refine job.yaml --plot --json  # writes job_refined.yaml, .cif, tables and a picture of the fit
aperiodic fit-check job_refined.yaml     # where the fit is bad, and which held parameter would help
aperiodic distances job_refined.yaml     # are the bonds and angles possible?
```

- No data yet? `aperiodic init try.yaml --example powder` (or `crystal`, `magnetic`, `modulated`) makes a small project with
  simulated data that can be refined at once. Never present its numbers as a measurement.
- `aperiodic keys [words]` lists what a project can hold. Do not guess a key, and do not carry one over from another program.
- `aperiodic commands [words]` lists the commands, `aperiodic commands refine` the arguments of one,
  `aperiodic manual [words]` looks something up in the manual.
- A time-of-flight powder starts from `import-gsas` with the instrument's file; `import-shelx` and `import-jana` read those programs.

## The answer of `--json`

| part | meaning |
|---|---|
| `status` | `completed`; `not converged`; `no result`; `error`. The exit codes are 0, 1, 1 and 2 |
| `errors` | `[{where, message}]`; correct them all before the next run: `check` finds as many as it can at once |
| `warnings` | what to look at before the numbers are believed, also when the status is `completed` |
| `data` | the numbers: parameters with esds, R factors, atoms, distances |
| `files` | what was written, with the columns of tables |
| `report` | the text that is printed without `--json` |

## A project

```yaml
phases:
  - name: PbSO4
    cell: [8.48, 5.398, 6.958, 90, 90, 90]     # A and degrees
    symmetry: P n m a                          # with spaces; or a list of generators
    atoms:
      - {label: Pb, element: Pb, x: [0.188, 0.25, 0.167], U: 0.01}
patterns:
  - {name: cu, file: data.xy, radiation: xray, wavelength: [1.5405, 1.5443], ratio: 0.5,
     background: 6, profile: {W: 0.005, X: 0.03, Y: 0.05}}
refine:
  free:                                        # each line joins those before it
    - ["b*", "PbSO4:scale"]
    - [zero, "PbSO4:[abc]"]
    - [W]
    - ["PbSO4:*.x", "PbSO4:*.y", "PbSO4:*.z", "PbSO4:*.Uiso"]
```

A crystal has `cell`, `symmetry`, `atoms` and `data: {file: .., format: ..}` at the top, without `phases`; there everything is refined
except what `refine: fix` holds and the occupancies that are exactly 1; `refine: {free: [Pb.occ]}` refines such a one too.

1. **List each site once.** Symmetry makes the equivalent atoms. An atom that is given with its images is there twice.
2. **`occ` is the occupancy of the site**, 1 when it is full, on special positions too. SHELXL's 10.25 and FullProf's
   multiplicity over the general one are not used here.
3. **U is in A^2.** B = 8 pi^2 U = 78.96 U. Decimal numbers only: 0.25, not 1/4.
4. **Moments are in Bohr magnetons along a, b and c** (unit vectors along the axes), and time reversal is the last
   part of a generator: `-x,-y,z+1/2,-1`.
5. **Symmetry is worked out by the program.** Do not write links for special positions or for equal axes of the cell.
6. Names of files are relative to the project. Results go to `<name>_refined.*`; the project itself is never changed.

## Judging what comes out

- **After `check`, compare the model with the crystal that was meant:** `cell_contents` against the formula times Z, the density, the multiplicity of every atom, the
  shortest distances. A wrong origin or setting of the space group shows up here, and it cannot be refined away.
- **`not converged` means no result.** Go on from `job_refined.yaml`, or free fewer parameters. Never quote its values.
- **Free parameters in stages:** background and scale; zero and cell; widths; positions; U; last occupancies and preferred orientation.
  If a stage makes things worse, look at the picture before going on.
- **Compare Rwp with Rexp**, not with a number from memory. S = Rwp/Rexp much above 1 means that the model or the profile
  misses something; `fit-check` says where. Below 1 the sigmas are too large.
- **More parameters always lower Rwp.** Keep one only if the data determine it (its esd, `undetermined`, the correlations) and it makes sense.
- **A parameter at its bound, a negative U, an occupancy above 1 or a moment beyond the free ion's is a finding, not a value.** Find the cause.
  Do not hide it by fixing or bounding the parameter.
- **Look at the picture of the fit** (`--plot`). A misplaced cell can fit the background well and no peak.
- Say with every number what was held and what was assumed.

## Never

- invent data, a wavelength, a cell or coordinates. If they are missing, ask;
- change measured data, or leave out reflections or ranges because they fit badly. `exclude` is for lines of known origin; name them;
- report a refinement whose warnings you have not read;
- choose between space groups or magnetic models by R alone: `rank` counts the parameters, and says where they differ.

## Where to go from here

| task | begin with |
|---|---|
| a powder pattern without a cell | `lines`, then `cell` |
| no structure | `solve` with `--contents "C6 H6 O"`, or `--elements C O` if the formula is not known |
| magnetic peaks | `find-k`, then `magnetic` |
| magnetic models with equal moments on a site, several propagation vectors | `spin-models` |
| a superstructure with too many parameters | `transform --modulated`; `transform --supercell` goes back |
| many temperatures | `series` |
| several models of one crystal | `rank` |
| a refinement in steps from a script | `steps`, or `aperiodic.script.Job` in Python |
| data of neutrons and X-rays together | several `patterns`, or a list under `data` |
| a solvent without order in the voids | `voids`, then `solvent` |
| spin waves of a refined magnetic structure | `export job_refined.yaml magcalc`, then pyMagCalc; the exchange constants in the file are only starting values |
| hydrogen atoms of a molecular crystal from good X-ray data | the block `hirshfeld: true`, with these atoms not riding |
| diffuse scattering of a crystal | `delta-pdf`, then `diffuse` |
| detector images | `integrate` for crystals, `image-calibrate` and `image-integrate` for powders |

`aperiodic mcp FOLDER` offers all of this to an AI app directly (Model Context Protocol), confined to one folder.
