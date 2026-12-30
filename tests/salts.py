"""A powder of two salts, whose pattern is calculated here, with the scatter of counts."""
import numpy as np

from aperiodic.project import PowderProject, dump


def salts(folder, lebail=False, neutron=False, free=("*scale", "*b[0-9]*", "NaCl:a"), seed=1):
    """The project file, beside its data."""
    phases = [{"name": "NaCl", "cell": [5.6402] * 3 + [90] * 3, "symmetry": "F m -3 m",
               "atoms": [{"label": "Na", "element": "Na", "x": [0, 0, 0], "U": 0.018},
                         {"label": "Cl", "element": "Cl", "x": [.5, .5, .5], "U": 0.016}]},
              {"name": "CsCl", "cell": [4.119] * 3 + [90] * 3, "symmetry": "P m -3 m",
               "atoms": [{"label": "Cs", "element": "Cs", "x": [0, 0, 0], "U": 0.025},
                         {"label": "Cl", "element": "Cl", "x": [.5, .5, .5], "U": 0.024}]}]
    x = np.arange(20, 70, 0.04)
    shape = {"U": 0.02, "V": -0.01, "W": 0.015, "X": 0.02, "Y": 0.05}
    patterns = [{"file": "x.xy", "format": "xy", "radiation": "xray", "wavelength": 1.5406,
                 "background": [60.0, -5.0], "profile": shape,
                 "phases": {"NaCl": {"scale": 4e-3}, "CsCl": {"scale": 1.5e-3}}}]
    if neutron:
        patterns[0]["name"] = "xray"
        patterns.append({**patterns[0], "name": "neutron", "file": "n.xy", "radiation": "neutron",
                         "wavelength": 1.9, "background": [40.0, 0.0],
                         "phases": {"NaCl": {"scale": 1.0}, "CsCl": {"scale": 1.0}}})
    for block in patterns:
        np.savetxt(folder / block["file"], np.c_[x, 100 + 0 * x])
    doc = {"title": "two salts", "phases": phases, "patterns": patterns,
           "refine": {"free": list(free)}}
    r = PowderProject(doc, folder).refinement()
    yc, rng = r.calculate()[0], np.random.default_rng(seed)
    for k, block in enumerate(patterns):
        part = yc[k * len(x):(k + 1) * len(x)]
        np.savetxt(folder / block["file"], np.c_[x, rng.poisson(part)], fmt="%.2f %d")
    if lebail:
        phases[1] = {**phases[1], "lebail": True}
        doc["refine"]["free"] = ["NaCl:scale", "*b[0-9]*"]
    dump(doc, folder / "salts.yaml")
    return folder / "salts.yaml"
