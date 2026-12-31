# What comes from others

Aperiodic itself is under the licence in [LICENSE](LICENSE). These files hold tables or data of other people, on their terms:

| File | What it is, and whose | Terms |
|---|---|---|
| `aperiodic/bvparm.cif` | Bond valence parameters, accumulated by I. D. Brown, Brockhouse Institute for Materials Research, McMaster University; the table of 2020-11-25 as the International Union of Crystallography distributes it, unchanged | **Free for non-profit purposes only**, without a fee, with the notice at the top of the file. The licence of Aperiodic does not cover it |
| `aperiodic/magnetic_groups.txt` | Symbols and settings of the 1651 magnetic space groups, made by `tools/magnetic_table.py` from a table in pymatgen, whose data come from H. T. Stokes and B. J. Campbell, ISO-MAG, ISOTROPY Software Suite, [iso.byu.edu](https://iso.byu.edu) | MIT licence of pymatgen, [below](#pymatgen) |
| `aperiodic/magnetic_table.py` | Magnetic radial integrals, from [pyMagCalc](https://github.com/kit-matan/pymagcalc), which took them from [Sunny](https://github.com/SunnySuite/Sunny.jl) | MIT licence of both, the text of pymatgen's [below](#pymatgen); Copyright (c) 2024 pyMagCalc Contributors |
| `aperiodic/wyckoff.npz` | Wyckoff positions, made by `tools/wyckoff_table.py` with the [cctbx](https://github.com/cctbx/cctbx_project) | licence of the cctbx, [below](#cctbx) |
| `aperiodic/attenuation.npz` | Attenuation coefficients of J. H. Hubbell and S. M. Seltzer, NIST (NISTIR 5632), made by `tools/attenuation_table.py` with the cctbx | licence of the cctbx, [below](#cctbx) |
| `aperiodic/xray.dat` | Compton scattering and form factors, calculated by `tools/xray_table.py` with [xraylib](https://github.com/tschoonj/xraylib) from the Evaluated Photon Data Library of D. E. Cullen and others (1997), Lawrence Livermore National Laboratory | licence of xraylib, [below](#xraylib) |
| `aperiodic/neutron.dat` | Scattering lengths of nuclei, from [periodictable](https://github.com/python-periodictable/periodictable) of P. A. Kienzle and others; after H. Rauch and W. Waschkowski, and J. E. Lynn and P. A. Seeger | public domain |
| `examples/pbso4/*.gsa`, `tests/data/pbso4_gsas2_*.json` | Test patterns of [GSAS-II](https://github.com/AdvancedPhotonSource/GSAS-II) with shifted angles, as told [there](examples/pbso4/README.md), and results of GSAS-II for them | [licence of GSAS-II](examples/pbso4/GSAS-II_LICENSE) |
| `examples/gsas2` | Data of the [tutorials of GSAS-II](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials); the projects were written for this program | [licence of GSAS-II](examples/gsas2/GSAS-II_LICENSE) |
| `examples/fullprof/pbso4.dat` | The neutron pattern of `examples/pbso4` in another format | [licence of GSAS-II](examples/pbso4/GSAS-II_LICENSE) |
| `examples/papers/*/*.gss` | Neutron powder patterns of WISH from two records on Zenodo, https://doi.org/10.5281/zenodo.10026585 and https://doi.org/10.5281/zenodo.3749292; the papers are named [there](examples/papers/README.md) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `examples/shelx` | Jobs of SHELXL from nine records on Zenodo; authors, titles and DOIs are [there](examples/shelx/README.md) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

`aperiodic/orbitals.npz` and `aperiodic/radial.npz` were calculated for this program, and the structures in `tests/jana2020` were written for its tests.

The program needs NumPy, SciPy, gemmi and PyYAML, and can use Matplotlib, h5py, hdf5plugin, spglib, irreptables (GPL) and PySCF. `pip` installs them
under their own licences. The compiled loops contain Rust libraries under the MIT, Apache 2.0 and BSD licences; `rust/Cargo.lock` lists them.
The stand-alone program contains Python and all of these except irreptables and PySCF; their licences are in its folder `licenses`.

## cctbx

```
*** License agreement ***

cctbx Copyright (c) 2006, The Regents of the University of
California, through Lawrence Berkeley National Laboratory (subject to
receipt of any required approvals from the U.S. Dept. of Energy).  All
rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

(1) Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

(2) Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

(3) Neither the name of the University of California, Lawrence Berkeley
National Laboratory, U.S. Dept. of Energy nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

You are under no obligation whatsoever to provide any bug fixes,
patches, or upgrades to the features, functionality or performance of
the source code ("Enhancements") to anyone; however, if you choose to
make your Enhancements available either publicly, or directly to
Lawrence Berkeley National Laboratory, without imposing a separate
written license agreement for such Enhancements, then you hereby grant
the following license: a  non-exclusive, royalty-free perpetual license
to install, use, modify, prepare derivative works, incorporate into
other computer software, distribute, and sublicense such enhancements or
derivative works thereof, in binary and source code form.
```

## pymatgen

```
The MIT License (MIT)
Copyright (c) 2011-2012 MIT & The Regents of the University of California, through Lawrence Berkeley National Laboratory

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## xraylib

```
Copyright (c) 2009, Bruno Golosio, Antonio Brunetti, Manuel Sanchez del Rio, Tom Schoonjans and Antonio Simionovici
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. The names of the contributors may not be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
