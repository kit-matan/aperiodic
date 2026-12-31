# Tutorials from published papers

Three structures from recent papers whose authors gave their measured data away. Each folder is a tutorial: it starts from the data, says at each step which command to run and
what to look at, and ends with the numbers beside those of the paper, also where they differ. The projects were written for this program; the authors used FullProf or Jana2006.

| Folder | What one learns | Time |
|---|---|---|
| [`mn3irsi`](mn3irsi) | a powder that absorbs neutrons; finding a magnetic structure with k = 0 and choosing between the groups | 1 minute |
| [`mn3rhge`](mn3rhge) | magnetic peaks that do not fit the cell: finding k, a structure with a period of 110 A, a moment held constant by equations, eight temperatures | 2 minutes |
| [`bimn7o12`](bimn7o12) | a wave of the atoms: superspace, waves freed in stages, a helix of electric dipoles, seven temperatures | 2 minutes |

All data were measured on the diffractometer WISH of the ISIS Neutron and Muon Source and are given under the licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are unchanged except for the names of the files. Please cite the record and the paper if you use them.

Two things hold for all three. The scale of the times of flight comes from the headers of the files (`DIFC`) and was not calibrated against a standard here. The cells come out
0.09 to 0.12 % larger than in the papers for that reason, all axes alike; ratios and changes with temperature are not touched by it. And S is far above 1 everywhere, because these
patterns were counted so well that the shape of the peaks is the limit, not the counting. The esds are therefore too small; differences of a few of them from the paper mean little.
