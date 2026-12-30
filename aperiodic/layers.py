"""Layers of reciprocal space: which reflections lie in one, and where."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import re

import numpy as np

from .data import generate, merge


@dataclass
class Layer:
    """The plane in which the free indices of a name such as hk0, h1l or 0.5kl run.

    Places in it are Cartesian, in 1/Angstrom, the first free axis along x."""
    name: str
    free: tuple                      # the two indices that run
    fixed: float                     # the value of the third

    @classmethod
    def named(cls, name):
        value = r"-?\d+(?:/\d+|\.\d+)?"
        found = re.fullmatch(rf"(h|{value})\s*(k|{value})\s*(l|{value})", name.strip())
        if found is None or sum(g in "hkl" for g in found.groups()) != 2:
            raise ValueError(f"'{name}' is not a layer: write two of h, k, l and a number, as in "
                             "hk0, h1l or 1/2kl")
        parts = found.groups()
        free = tuple(k for k in range(3) if parts[k] in "hkl")
        return cls(name.strip(), free, float(Fraction(parts[3 - sum(free)])))

    def axes(self, cell):
        """The free axes in the plane, and the normal, as rows of Cartesian components."""
        a, b = (cell.reciprocal[k] for k in self.free)
        x = a / np.linalg.norm(a)
        z = np.cross(a, b)
        z /= np.linalg.norm(z)
        frame = np.array([x, np.cross(z, x), z])
        return np.array([a, b]) @ frame[:2].T, frame

    def places(self, cell, hkl):
        """Coordinates within the layer of h + m q, and the distances from it."""
        _, frame = self.axes(cell)
        origin = np.zeros(3)
        origin[3 - sum(self.free)] = self.fixed
        away = np.atleast_2d(hkl) @ cell.reciprocal @ frame.T
        return away[:, :2], away[:, 2] - origin @ cell.reciprocal @ frame[2]


@dataclass
class Spots:
    H: np.ndarray
    I: np.ndarray
    sigma: np.ndarray                # None for calculated ones
    place: np.ndarray

    @property
    def order(self):
        return abs(self.H[:, 3:]).max(axis=1)


def _inside(layer, structure, H, thickness):
    place, away = layer.places(structure.cell, structure.group.scattering(H))
    return place, abs(away) <= thickness / 2


def everywhere(group, H, friedel=True):
    """All that is equivalent to each of the rows H, and the number of the row it comes from."""
    images = np.concatenate([group.canonical((H @ R).astype(int))
                             for R in group.laue_rotations(friedel)])
    origin = np.tile(np.arange(len(H)), len(images) // max(len(H), 1))
    unique, first = np.unique(images, axis=0, return_index=True)
    return unique, origin[first]


def measured(project, layer, thickness=0.01, raw=False):
    """The measured reflections in a layer, those that the space group forbids too.

    They are averaged and drawn at every equivalent place, or with `raw` as they were measured."""
    if project.sets:
        raise ValueError("choose a project with one set of data")
    st, doc = project.structure, project.doc
    whole = type(project)({**doc, "data": {**doc["data"], "merge": False}}, project.folder, st)
    refl, _ = whole.reflections()
    if refl.components is not None:
        raise ValueError("the spots of this twin have several places; separate its domains first")
    if refl.H.dtype.kind != "i":
        raise ValueError("the reflections of this twin are not all on the lattice of its first "
                         "domain, so there are no equivalent places; separate its domains first")
    if raw:
        H, row = refl.H, np.arange(len(refl))
    else:
        refl = replace(refl, batch=np.ones(len(refl), int))
        friedel = doc["data"].get("friedel", True)
        refl, _ = merge(refl, st.group, friedel, np.zeros(len(refl), bool))
        H, row = everywhere(st.group, refl.H, friedel)
    place, there = _inside(layer, st, H, thickness)
    return Spots(H[there], refl.I[row[there]], refl.sigma[row[there]], place[there])


def calculated(structure, layer, smax, order=0, thickness=0.01):
    """The reflections that the atoms give, up to sin(theta)/lambda = smax."""
    H = generate(structure, smax, order)
    H, row = everywhere(structure.group, H)
    place, there = _inside(layer, structure, H, thickness)
    H = H[there]
    return Spots(H, structure.intensity(H)[0], None, place[there])
