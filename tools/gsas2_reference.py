"""Refine PbSO4 with GSAS-II, for tests/data/pbso4_gsas2_*.json. Run by GSAS-II's own Python:

    python tools/gsas2_reference.py GSAS-II/tests/testinp neutron|xray OUTPUT.json

The numbers in the repository are from GSAS-II build 5851. The data are those of
examples/pbso4, whose axes were corrected so that the zero is ~0: GSAS-II takes the Lorentz
factor at the angle that includes the zero shift, Aperiodic at the Bragg angle, and only then
do the two programs describe the same model.
"""
import json
from pathlib import Path
import sys
import tempfile

import GSASII.GSASIIscriptable as G2sc
import numpy as np

source, which, out = sys.argv[1:4]
example = Path(__file__).resolve().parent.parent / "examples" / "pbso4"
prm, limits, stages = {
    "neutron": ("inst_d1a.prm", [19.15, 153.14], ["U", "V", "W", "X"]),
    "xray": ("INST_XRY.PRM", [16.05, 158.44], ["W", "X", "Y"])}[which]

with tempfile.TemporaryDirectory() as folder:
    gpx = G2sc.G2Project(newgpx=f"{folder}/{which}.gpx")
    h = gpx.add_powder_histogram(f"{example}/{which}.gsa", f"{source}/{prm}",
                                 fmthint="GSAS powder")
    phase = gpx.add_phase(f"{source}/PbSO4-Wyckoff.cif", phasename="PbSO4", histograms=[h])
    inst = h.data["Instrument Parameters"][0]
    fixed = {"SH/L": 0.002, **({"U": 0.0, "V": 0.0} if which == "xray" else {})}
    for name, value in fixed.items():
        inst[name][0] = inst[name][1] = value
    hap = phase.data["Histograms"][h.name]
    hap["Size"][1][0] = 1e6             # no sample broadening: X and Y carry it
    hap["Mustrain"][1][0] = 0.0
    gpx.set_Controls("cycles", 10)

    def refine():
        gpx.refine(makeBack=False)
    h.set_refinements({"Limits": limits, "Background": {"no. coeffs": 6, "refine": True,
                                                        "type": "chebyschev-1"}})
    refine()
    phase.set_refinements({"Cell": True})
    h.set_refinements({"Instrument Parameters": ["Zero"]})
    refine()
    h.set_refinements({"Instrument Parameters": ["W"]})
    refine()
    h.set_refinements({"Instrument Parameters": stages})
    refine()
    phase.set_refinements({"Atoms": {"all": "XU"}})
    for _ in range(3):
        refine()

    cov = gpx.data["Covariance"]["data"]
    esd = dict(zip(cov["varyList"], np.sqrt(np.diag(cov["covMatrix"]))))
    values, esds = {}, {}

    def record(name, value, sigma):
        values[name], esds[name] = float(value), float(sigma)
    cell, cell_esd = phase.get_cell_and_esd()
    for axis in "abc":
        record(f"PbSO4:{axis}", cell[f"length_{axis}"], cell_esd[f"length_{axis}"])
    for k, atom in enumerate(phase.atoms()):
        for axis, x in zip("xyz", atom.coordinates):
            if f"0::dA{axis}:{k}" in esd:
                record(f"PbSO4:{atom.label}.{axis}", x, esd[f"0::dA{axis}:{k}"])
        record(f"PbSO4:{atom.label}.Uiso", atom.uiso, esd[f"0::AUiso:{k}"])
    # centidegrees and a Gaussian variance there, degrees and FWHM here
    factor = {"U": 8 * np.log(2) / 1e4, "X": 0.01, "Y": 0.01, "Zero": 1.0}
    factor["V"] = factor["W"] = factor["U"]
    for name in ["Zero", *stages]:
        record("zero" if name == "Zero" else name, inst[name][1] * factor[name],
               esd[f":0:{name}"] * factor[name])
    with open(out, "w") as fh:
        json.dump({"program": "GSAS-II build 5851", "Rwp": float(h.residuals["wR"]) / 100,
                   "values": values, "esds": esds}, fh, indent=1)
        fh.write("\n")
