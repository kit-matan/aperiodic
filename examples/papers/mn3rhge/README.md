# Mn3RhGe: a magnetic structure 16 cells long

The sister of [Mn3IrSi](../mn3irsi) has a second magnetic phase between about 175 K and its ordering temperature. There the moments also turn slowly from cell to cell,
and the period does not fit the crystal.

- Paper: O. V. Hall et al., Phys. Rev. Materials 7, 114402 (2023), https://doi.org/10.1103/PhysRevMaterials.7.114402
- Data: https://doi.org/10.5281/zenodo.10026585, CC BY 4.0; runs 54165 to 54171 and 54174 of WISH, the bank at 90 degrees

## 1. The crystal above the transition

    aperiodic refine nuclear_240K.yaml --plot

Rwp 5.7 %. Like in Mn3IrSi there are a few peaks of an impurity, which `exclude` leaves out. Mn sits at 0.1199(16), 0.2011(7), 0.4572(7), Rh at 0.6854(6) and Ge at 0.0636(4); the paper
gives 0.117(2), 0.2017(10), 0.4572(11), 0.6861(9) and 0.0636(6) for 300 K.

## 2. The new peaks at 200 K

    aperiodic refine nuclear_200K.yaml --plot

Now Rwp is 17 %, and the picture shows peaks between those of the crystal: satellites. Their spacings give the propagation vector. `satellites.txt` holds six that are at 200 K and not at 240 K, read
from the bank at 58 degrees of the same runs, which sees longer spacings:

    aperiodic find-k satellites.txt --cell 6.6186 6.6186 6.6186 90 90 90

The best is k = (0, 0.061, 0), with a merit of 18 against 10 for the next. In a cubic crystal that is the same as (0, 0, 0.061): the structure repeats after 1/0.061 = 16 cells, 110 A.

`aperiodic find-k nuclear_200K_refined.yaml` looks for such peaks by itself. Here it also takes up remains of the impurity, so that several vectors fit about as well, and says so.

    aperiodic find-k nuclear_200K_refined.yaml --profile

uses the whole pattern and has (0, 0, 0.0605(2)) at the top, from this bank alone. The next, along [011] and [111], need more satellites for about the same fit; and a vector next to 0 only mends the shape of the main lines.

## 3. The structures that symmetry allows

    aperiodic magnetic nuclear_200K_refined.yaml -k 0 0 0.06 --atoms Mn=Mn2+ --solve 8 --output models

One direction is special now, so the cube is lost and the manganese atoms split into three kinds. There are two possibilities, with 18 parameters each: a sine and a cosine wave of the moment
along three axes on three atoms. The first gives Rwp 7.3 %, the second 8.7 %. The paper has the first, the superspace group P2_12_12_1.1'(00g)000s.

But look at the moments in `models`: they change between large and small along the wave, differently on each atom. Nothing
else speaks for that, and 18 numbers from a dozen weak
peaks are not well determined.

## 4. One constant moment, by equations

`helix_200K.yaml` says instead that the moment has the same size M everywhere and only turns. A moment turns in a plane at constant length if its sine and its cosine wave are M times two unit
vectors at right angles. Three angles describe such a pair, so `refine: equations` writes the 18 components with 10 parameters: M, and `spin`, `tilt` and `phase` for each atom.

    aperiodic refine helix_200K.yaml --plot

Rwp 7.7 %, for eight parameters fewer. Twelve starts with random angles were tried when this was written: five of them ended here, one more at almost the same Rwp with other planes, the others at
8.2 to 8.7 %. Try some yourself: change the numbers under `parameters`.

| | Paper | Aperiodic |
|---|---|---|
| Third component of k | 0.0663(1) | 0.0601(1) |
| Moment (Bohr magnetons), equal on all Mn | 1.8(2) | 2.22(2) |
| a (A) | 6.6106(1) | 6.6187(1) |
| Rwp (%) | 7.69 | 7.68 |

The two numbers of the wave are not the same as in the paper. The vector changes quickly here, by 0.002 per kelvin (see below), so the difference is that of 3 K. The peaks of the satellites are
wider than those of the crystal, which this model does not have; that may be part of the difference of the moments. As one more solution fits almost as well, the planes in which
the moments turn are less certain than their esds say.

## 5. Between 195 and 225 K

    aperiodic series temperatures.yaml

![the patterns from 195 to 225 K](temperatures.png)

| T (K) | 195 | 200 | 205 | 210 | 215 | 220 | 225 |
|---|---|---|---|---|---|---|---|
| k (third component) | 0.0498 | 0.0601 | 0.0688 | 0.0828 | 0.0869 | 0.0911 | 0.0986 |
| Moment | 2.30 | 2.22 | 2.12 | 1.87 | 1.74 | 1.57 | 1.16 |

The satellites move away from the crystal's peaks and fade: the period shrinks from 130 to 67 A while the moment goes down. In the paper k grows from about 0.03 to 0.1 between 175 and 225 K.
At lower temperatures the phase with k = 0 appears beside this one, and at 190 K and below a project with the long-period phase alone does not converge any more. That is a finding too.
