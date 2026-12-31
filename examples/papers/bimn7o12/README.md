# BiCu0.1Mn6.9O12: electric dipoles in a helix

The lone pair of bismuth pushes the atom off its place. In most crystals all of them go the same way or in turn up and down. Here the direction turns along the threefold axis, one full
turn in 67 A, as moments do in a magnetic helix. The wave does not fit the lattice, so the structure is described in superspace.

- Paper: D. D. Khalyavin et al., Science 369, 680 (2020), https://doi.org/10.1126/science.aay7356 (also https://arxiv.org/abs/2008.10517)
- Data: https://doi.org/10.5281/zenodo.3749292, CC BY 4.0; the bank at 153 degrees of WISH, at 150, 200, 250, 300, 339, 377 and 600 K

## 1. The cubic crystal at 600 K

    aperiodic refine cubic.yaml --plot

Rwp 7.0 %. All atoms are ordinary but one: U of bismuth is 0.055 A^2, two to four times that of the other atoms though bismuth is the heaviest. It is already off its place, without any order.

| | Paper | Aperiodic |
|---|---|---|
| a (A) | 7.47794(4) | 7.48456(12) |
| O y, z | 0.3126(2), 0.1755(2) | 0.3126(2), 0.1756(2) |
| U of Bi, Mn1, Mn2, O (A^2) | 0.056(2), 0.025(1), 0.017(1), 0.0226(7) | 0.055(2), 0.0226(12), 0.0150(9), 0.0216(4) |

## 2. The helix at 300 K

    aperiodic refine helix.yaml --plot

The cell is rhombohedral now, with a fourth coordinate x4 that counts along the wave: `q: [0, 0, g]`. The symmetry operations have a fourth part. The threefold axis moves x4 by a third, and this
is what makes the displacement turn: bismuth, on the axis, must go in a circle. In the project its wave has one free number, the amplitude; the other two follow from the symmetry (`links`). More
`links` keep the oxygen atoms in pairs across the centre that the cubic crystal had; the paper has their waves almost, not exactly, equal.

`free` lets the parameters go in stages, and Rwp tells what each contributes:

| Freed | Rwp (%) |
|---|---|
| background, scale, cell | 14.4 |
| the vector and the wave of Bi | 13.5 |
| the shape of the peaks | 11.1 |
| the waves of the oxygen atoms | 7.6 |
| everything else | 6.6 |

The heavy atom gives the idea, but the light ones carry most of the satellites: neutrons see oxygen as well as bismuth, and there are twelve of them.

![the fit at 300 K](helix.png)

| | Paper | Aperiodic |
|---|---|---|
| a, c (A) | 10.51635(8), 6.5148(1) | 10.5248(1), 6.5199(1) |
| g | 0.0974(5) | 0.0968(2) |
| Displacement of Bi (A) | 0.38 from its table, 0.41(1) in its text | 0.36 |

The paper refined the structure from X-rays of a synchrotron, where bismuth stands out, and has Rwp 3.1 %; these are its neutron data. A powder cannot tell a helix that turns to the left from
one that turns to the right: with 1/3 and 2/3 exchanged in the symmetry the fit is the same.

## 3. From 150 to 377 K

    aperiodic series temperatures.yaml

| T (K) | 150 | 200 | 250 | 300 | 339 | 377 |
|---|---|---|---|---|---|---|
| g | 0.0871(3) | 0.0895(2) | 0.0918(2) | 0.0968(2) | 0.0980(2) | 0.1030(2) |

Each temperature starts from the result of its neighbour. The vector changes smoothly with the temperature, so it is not locked to a fraction like 1/10. The paper has 0.1046(5) at 380 K.
