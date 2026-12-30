# To FullProf

`pbso4.pcr` and `pbso4.dat` are input files of FullProf, written from the neutron pattern in [`../pbso4`](../pbso4) (data of GSAS-II, under the
licence in that folder) by

    aperiodic refine ../pbso4/neutron.yaml
    aperiodic export ../pbso4/neutron_refined.yaml pcr -o pbso4

`export` says what does not go into the file, here the shape of the background: free it first in FullProf. The refined structure goes along, with
Biso in place of U and FullProf's occupancies. Magnetic structures with one propagation vector and symmetry in time are exported in the same way.

There is no way back from a `.pcr` into a project. Start such a project from the CIF that FullProf writes: `aperiodic init job.yaml --phase X.cif --pattern data.xy`.
