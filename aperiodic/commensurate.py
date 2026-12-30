"""The ordinary crystal in a supercell that a commensurate structure is.

With a rational q the modulation repeats after `period` basic cells. `SuperspaceGroup` keeps the
supercell, rows M in units of the basic cell, and the operations that hold in physical space;
here the atoms are written out. Points change as x = xs M, and h k l m becomes M (h k l + m q).
"""
from __future__ import annotations

import numpy as np

from .anharmonic import turned
from .cell import Cell
from .geometry import SAME_PLACE, across, displacement, images, polynomials, waves_at
from .structure import Atom, Structure, _Vector, u_matrix, u_vector
from .symmetry import Operation, SuperspaceGroup


def supercell_indices(structure, H):
    """h k l of the supercell, with a zero for the unused fourth index."""
    H = np.atleast_2d(H)
    K = structure.group.scattering(H) @ structure.group.supercell.T
    return np.column_stack([np.round(K).astype(int), np.zeros(len(H), int)])


def superstructure(structure):
    """The same crystal without a modulation. Its structure factors are `period` times those of
    the basic cell, and its atoms are independent of each other."""
    group = structure.group
    if not group.commensurate:
        raise ValueError("only a commensurate structure has a supercell")
    M = group.supercell
    turn = np.linalg.inv(M).T                                # columns: xs = turn x
    D = M @ structure.cell.direct
    a, b, c = lengths = np.linalg.norm(D, axis=1)
    angle = [np.degrees(np.arccos(D[i] @ D[j] / lengths[i] / lengths[j]))
             for i, j in ((1, 2), (0, 2), (0, 1))]
    cell = Cell(a, b, c, *angle)

    def operation(op, w):
        R = turn @ op.R3 @ M.T
        if abs(R - np.round(R)).max() > 1e-6:
            raise ValueError(f"the supercell {M.tolist()} does not have the symmetry {op}")
        R4 = np.eye(4, dtype=int)
        R4[:3, :3] = np.round(R)
        return Operation(R4, np.append(turn @ w, 0.0) % 1.0, op.time)
    symmetry = SuperspaceGroup([operation(op, w) for op, w in group.section])

    if any(a.multipole for a in structure.atoms):
        raise ValueError("a commensurate structure with multipoles is not supported")
    if any(a.shell for a in structure.atoms):
        raise ValueError("a commensurate structure with atoms on a shell is not supported")
    old, new = structure.cell, cell
    atoms, count = [], {}
    everything = [(image, v) for image in images(structure) for v in group.cells]
    for i, source in enumerate(structure.atoms):
        taken = np.zeros((0, 3))
        for image, v in everything:
            if image.atom != i:
                continue
            p = _Vector(source, image.p)
            x4 = structure.q @ (p.x + v) + group.t0
            waves = group.combinations
            occ = p.occ + waves_at(p.occ_mod, x4, waves)[0]
            U, moment = p.U, None
            if len(p.U_mod) and not source.legendre:
                U = p.U + waves_at(p.U_mod, x4, waves)
            if source.magnetic:
                moment = p.moment + waves_at(p.moment_mod, x4, waves)
                moment = turn @ (moment / old.lengths) * new.lengths
            u, _ = displacement(source, p, x4, waves)
            if source.crenel is not None:
                away, _ = across(source, p, x4)
                edges = p.crenel.reshape(-1, 2)
                beyond = (abs(away) - 1) * edges[:, 1] / 2
                if group.d > 1:                          # a strip of width 1 is no limit
                    beyond = beyond[edges[:, 1] < 1 - 1e-9]
                if (beyond > 1e-5).any():
                    continue
                occ *= 0.5**(beyond > -1e-5).sum()       # on an edge it is there by half
                if source.legendre:
                    away = np.clip(away, -1, 1)
                    u = polynomials(p.disp, away)
                    if len(p.U_mod):
                        U = p.U + polynomials(p.U_mod, away)
            x = turn @ (p.x + v + u)
            away = taken - x
            if (np.linalg.norm((away - np.round(away)) @ cell.direct, axis=1) < SAME_PLACE).any():
                continue
            taken = np.vstack([taken, [op.R3 @ x + op.v[:3] for op in symmetry.operations]])
            if not source.isotropic:
                T = u_matrix(U) * np.outer(old.reciprocal_lengths, old.reciprocal_lengths)
                U = u_vector(turn @ T @ turn.T
                             / np.outer(new.reciprocal_lengths, new.reciprocal_lengths))
            count[source.label] = number = count.get(source.label, 0) + 1
            atoms.append(Atom(f"{source.label}_{number}", source.element, x - np.floor(x + 1e-9),
                              float(U[0]) if source.isotropic else U, float(occ), source.ion,
                              source.g, source.dispersion, moment=moment,
                              anharmonic=turned(p.anharmonic, turn),
                              nuclear=source.nuclear))
    return Structure(cell, symmetry, atoms, structure.radiation, structure.wavelength)
