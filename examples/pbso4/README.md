# PbSO4

`neutron.gsa` (D1A, 1.909 A) and `xray.gsa` (Cu Ka) are PBSO4.CWN and PBSO4.XRA from the test
data of GSAS-II (https://github.com/AdvancedPhotonSource/GSAS-II, `tests/testinp`), distributed
under the licence in `GSAS-II_LICENSE`. One thing was changed: the first angle in the header.
0.1436 degrees were added to the neutron axis and 0.0452 to the X-ray axis, so that the refined
zero is 0. `tools/gsas2_reference.py` explains why the comparison with GSAS-II needs that.

    aperiodic refine neutron.yaml --plot     # Rietveld
    aperiodic refine xray.yaml --plot        # two wavelengths
    aperiodic refine lebail.yaml --plot      # intensities extracted, no structure
    aperiodic refine joint.yaml --plot       # one structure against both patterns
