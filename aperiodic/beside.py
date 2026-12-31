"""Reflections of a single crystal beside the patterns of a powder, in one refinement.

The crystal is of one of the phases, and shares its atoms and moments with the powder. Its scale,
extinction and domains are its own. The powder says how large a magnetic moment is, because nuclear
and magnetic peaks have one scale there; the crystal says where the moments point, because it has
apart what falls together in the powder. The indices do not depend on the cell, so the crystal says
nothing of the cell and q.
"""
from __future__ import annotations

import numpy as np


class InCrystal:
    """What a crystal has of its own in place of the profile of a phase in a powder."""
    cell = strain = harmonics = axis = width_axis = None
    thickness = None
    names = ()

    def __init__(self, crystal):
        self.crystal = crystal

    @property
    def scale(self):
        return self.crystal.refinement.extra["scale"]


class CrystalPattern:
    """`project` is a `Project` whose structure is that of the phase `phase`."""

    axis_name, unit = "reflection", ""
    across, upward, signed = "reflection", "intensity", True
    orientation, auto_background, exclude, limits = None, False, (), (-np.inf, np.inf)

    def __init__(self, project, phase, name=None, weight=1.0):
        if not 0 < weight < np.inf:
            raise ValueError("the weight of a pattern must be positive")
        self.project, self.phase, self.name, self.weight = project, phase, name, float(weight)
        self.radiation = project.doc.get("radiation", "xray")
        self.wavelength = self.nominal = project.doc.get("wavelength")
        self.illuminate()
        self.refinement = None
        self.data, self.merging = project.reflections()
        if not len(self.data):
            raise ValueError("there are no reflections in the data of the crystal")
        self.x, self.y = np.arange(1.0, len(self.data) + 1), self.data.I
        self.sigma = self.data.sigma
        self.phases = {phase: InCrystal(self)}
        self.basis, self.background = np.zeros((len(self.x), 0)), np.zeros(0)

    def illuminate(self):
        st = self.project.structure
        st.radiation, st.wavelength, st.sine = self.radiation, self.nominal, None

    def start(self):
        """The scale is taken from the data where it was not given, so this comes when the
        structure is ready."""
        if self.refinement is None:
            self.refinement = self.project._refinement(self.data)

    # What a refinement asks of any pattern ---------------------------------------------
    def background_curve(self):
        return np.zeros(len(self.x))

    beside = background_curve

    def background_columns(self):
        return {}

    def parameters(self, phases):
        return {f"{self.phase}:{k}": v for k, v in self.refinement.extra.items()}

    def assign(self, p, phases):
        r = self.refinement
        r.extra = {k: float(p[f"{self.phase}:{k}"]) for k in r.extra}
        r.extra["scale"] = abs(r.extra["scale"])         # only its square matters

    def intensities(self, derivatives=False):
        """(the intensities, {name in the phase: slope}, {name of its own: slope})"""
        r, m = self.refinement, len(self.project.structure.names)
        I, J = r.calculate(derivatives)
        if not derivatives:
            return I, {}, {}
        return I, dict(zip(self.project.structure.names, J.T)), \
            {f"{self.phase}:{k}": column for k, column in zip(r.extra, J.T[m:])}

    def weights(self, Ic):
        return self.weight * self.refinement._weights(Ic)

    def statistics(self, Ic):
        s = self.refinement.statistics(Ic)
        w = self.refinement._weights(Ic)
        size = (w * self.y**2).sum()
        return {"Rwp": float(np.sqrt(s["chi2"] / size)),
                "Rp": float(abs(self.y - Ic).sum() / abs(self.y).sum()),
                "cRwp": float(np.sqrt(s["chi2"] / size)),
                **{k: s[k] for k in ("R1", "R1_all", "wR2", "goof", "n_observed", "by_order")},
                "crystal": True, "phases": {self.phase: {}}}

    def table(self, Ic):
        """Indices, observed and calculated intensities and their sigma."""
        return np.column_stack([self.data.H, self.y, Ic, self.sigma])


def powders(patterns):
    """Those that are measured along an axis, and no crystals."""
    return [p for p in patterns if not isinstance(p, CrystalPattern)]


def read_crystal(block, where, phases, folder):
    """The pattern of a block with `crystal: name of the phase`."""
    from .project import OF_SET, Project, _known
    _known(block, CRYSTAL, where)
    by_name = {ph.name: ph for ph in phases}
    phase = by_name.get(block["crystal"])
    if phase is None:
        raise ValueError(f"{where}: crystal is the name of its phase ({', '.join(by_name)})")
    if phase.stacked or phase.lebail:
        raise ValueError(f"{where}: {phase.name} needs its atoms, and no stacking faults, to be "
                         "refined against a crystal")
    if phase.texture is not None:
        raise ValueError(f"{where}: {phase.name} has a texture, which a crystal has not")
    if not isinstance(block.get("data"), dict):
        raise ValueError(f"{where}: 'data' is a block with the file of the reflections, as in the "
                         "project of a crystal")
    own = block.get("refine") or {}
    _known(own, OF_SET, f"{where}, refine")
    if block.get("radiation") == "electron":
        raise ValueError(f"{where}: electrons do not go with other data")
    doc = {"atoms": [], **{k: block[k] for k in ("radiation", "wavelength", "data") if k in block},
           "refine": own}
    return CrystalPattern(Project(doc, folder, phase.structure), phase.name, block.get("name"),
                          block.get("weight", 1.0))


CRYSTAL = {"name", "crystal", "data", "radiation", "wavelength", "refine", "weight"}


def updated_crystal(old, pat):
    """The block with the present values."""
    new = pat.project.updated(pat.refinement)["refine"]
    own = old.get("refine") or {}
    return {**old, "refine": {**own, **{k: v for k, v in new.items() if k in own or k != "free"}}}
