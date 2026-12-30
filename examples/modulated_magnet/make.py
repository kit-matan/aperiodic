"""Simulate neutron data for an invented incommensurate magnet and write a perturbed start.

    python make.py && aperiodic refine job.yaml

The structure is made up; `true.yaml` holds the answer the refinement should return to.
"""
from pathlib import Path

import numpy as np

from aperiodic.data import Reflections, generate, write_free
from aperiodic.project import dump, structure_from

here = Path(__file__).parent
doc = {
    "title": "simulated modulated magnet", "cell": [5.1, 6.3, 7.7, 90, 103, 90],
    "q": [0, 0.2871, 0], "symmetry": ["-x1,x2,-x3+1/2,x4+1/2,+1", "-x1,-x2,-x3,-x4,+1"],
    "radiation": "neutron", "wavelength": 1.5,
    "atoms": [
        {"label": "Fe1", "element": "Fe", "ion": "Fe3+", "x": [0.12, 0.23, 0.37],
         "U": [.012, .015, .011, .002, -.001, .003], "moment": [1.0, 2.0, -0.5],
         "moment_mod": [{"sin": [1.5, .4, 2.0], "cos": [-.7, 1.1, .3]}],
         "disp": [{"sin": [.012, -.02, .006], "cos": [.004, .009, -.011]}]},
        {"label": "O1", "element": "O", "x": [0.41, 0.62, 0.14], "U": 0.012,
         "disp": [{"sin": [.02, .01, -.015], "cos": [-.008, .014, .01]}]}],
    "data": {"file": "data.hkl", "format": "hklm"},
    "refine": {"fix": ["*.occ"], "weights": [0.0, 0.0]}}

st = structure_from(doc)
H = generate(st, 0.45, 2)
I = 0.25 * st.intensity(H)[0]
sigma = np.sqrt((0.02 * I) ** 2 + 0.01 * I + (0.004 * I.mean()) ** 2)
rng = np.random.default_rng(1)
write_free(here / "data.hkl", Reflections.make(H, rng.normal(I, sigma), sigma),
           header="simulated: h k l m I sigma")
dump({k: v for k, v in doc.items() if k != "data"}, here / "true.yaml")
fe, o = doc["atoms"]
fe["x"], fe["moment"] = [0.123, 0.227, 0.372], [0.7, 1.7, -0.2]
fe["moment_mod"] = [{"sin": [1.2, .1, 1.7], "cos": [-.4, .8, 0.0]}]
fe["disp"] = [{"sin": [.010, -.018, .004], "cos": [.002, .007, -.009]}]
o["disp"] = [{"sin": [.018, .008, -.013], "cos": [-.006, .012, .008]}]
dump(doc, here / "job.yaml")
