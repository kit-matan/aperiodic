"""The .cif_pets files of PETS2: electron diffraction data frame by frame."""
from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np

FREE_MODEL = ("title", "cell", "cell_esd", "q", "waves", "commensurate", "subsystems", "symmetry",
              "atoms", "riding", "restraints", "rigid", "bonds")


def _value(b, tag, path):
    text = b.find_value(tag)
    if text is None:
        raise ValueError(f"{path}: no {tag}")
    return gemmi.cif.as_number(text)


def _columns(b, prefix, names, path):
    table = b.find(prefix, names)
    if not len(table):
        raise ValueError(f"{path}: no loop with {prefix}{names[0]}")
    return np.array([[gemmi.cif.as_number(v) for v in row] for row in table])


def read_pets(path):
    """(cell, wave vectors, wavelength, `dynamical` block, rows h k l [m ..] I sigma frame)."""
    b = gemmi.cif.read(str(path)).sole_block()
    cell = [_value(b, f"_cell_{n}", path) for n in ("length_a", "length_b", "length_c", "angle_alpha",
                                                    "angle_beta", "angle_gamma")]
    # the matrix is rounded, so a right angle may be printed as 90.00002
    cell[3:] = [round(v) if abs(v - round(v)) < 2e-4 else v for v in cell[3:]]
    UB = [[_value(b, f"_diffrn_orient_matrix_UB_{i}{j}", path) for j in (1, 2, 3)]
          for i in (1, 2, 3)]
    zones = _columns(b, "_diffrn_zone_axis_", ("id", "u", "v", "w", "precession_angle"), path)
    orders = []
    while b.find_loop(f"_refln_index_m_{len(orders) + 1}"):
        orders.append(f"index_m_{len(orders) + 1}")
    waves = _waves(b, len(orders), path)
    rows = _columns(b, "_refln_", ("index_h", "index_k", "index_l", *orders, "intensity_meas",
                                   "intensity_sigma", "zone_axis_id"), path)
    if np.isnan(rows).any() or np.isnan(zones).any():
        raise ValueError(f"{path}: a frame or a reflection has no value")
    rows = rows[rows[:, -2] > 0]
    turning = "continuous rotation" in (b.find_value("_diffrn_reflns_reduction_process") or "")
    h = rows[:, :3] + rows[:, 3:-3] @ waves
    far = np.linalg.norm(h @ np.array(UB).T, axis=1).max()
    block = {"orientation": UB, "geometry": "rotation" if turning else "precession",
             "shape": "plate", "tilt": 1.0, "resolution": round(float(min(far, 1.6)) + 5e-3, 2),
             "excitation": 0.01, "steps": 64, "rsg": 0.66, "dsg": 0.0025}
    omega = b.find_value("_diffrn_pets_omega")
    if omega and gemmi.cif.as_number(omega):
        block["omega"] = gemmi.cif.as_number(omega)
    block["frames"] = {int(z[0]): [float(v) for v in z[1:]] for z in zones}
    return cell, waves, _value(b, "_diffrn_radiation_wavelength", path), block, rows


def _waves(b, d, path):
    """The wave vectors that belong to `d` satellite indices."""
    if not d:
        return np.zeros((0, 3))
    table = b.find("_cell_wave_vector_", ("seq_id", "x", "y", "z"))
    if len(table):
        table = sorted([gemmi.cif.as_number(v) for v in row] for row in table)
        waves = np.array(table)[:, 1:]
    else:
        waves = np.array([[_value(b, f"_cell_wave_vector_{x}", path) for x in "xyz"]])
    if len(waves) != d or np.isnan(waves).any():
        raise ValueError(f"{path}: {d} satellite indices, but {len(waves)} wave vectors")
    return waves


def convert(path, output, model=None):
    """Write the project `output` and its data file. With `model`, a project document, it is one
    for dynamical refinement of that structure; else one from which to solve the structure."""
    from .project import dump
    output = Path(output)
    cell, waves, wavelength, block, rows = read_pets(path)
    d = len(waves)
    if not np.isin(rows[:, -1], list(block["frames"])).all():
        raise ValueError(f"{path}: reflections of a frame that is not listed")
    if d > 3:
        raise ValueError(f"{path}: more than three wave vectors are not supported")
    data = {"file": output.with_suffix(".hkl").name, "format": "hklmnp"[:3 + d]}
    doc = {"title": Path(path).stem, "cell": [round(v, 5) for v in cell],
           **({"q": waves[0].tolist() if d == 1 else waves.tolist()} if d else {}),
           "symmetry": [",".join(f"x{i + 1}" for i in range(3 + d)) if d else "x,y,z"]}
    if model is not None:
        if "phases" in model:
            raise ValueError("the model must be a single crystal")
        own = np.atleast_2d(model["q"]) if model.get("q") is not None else np.zeros((0, 3))
        if d and (own.shape != waves.shape or abs(own - waves).max() > .02):
            raise ValueError(f"{path}: the satellites belong to q = {waves.tolist()}, those of the "
                             f"model to {own.tolist()}")
        if len(own) and not d:           # main reflections alone
            rows = np.hstack([rows[:, :3], np.zeros((len(rows), len(own))), rows[:, 3:]])
            d = len(own)
            data["format"] = "hklmnp"[:3 + d]
        doc |= {k: model[k] for k in FREE_MODEL if k in model}
    doc |= {"radiation": "electron", "wavelength": wavelength}
    if model is None:
        doc |= {"atoms": [], "data": data}
    else:
        doc["dynamical"], doc["data"] = block, data
        old = model.get("refine") or {}
        doc["refine"] = {"weights": [0.02, 0.0], **{k: old[k] for k in ("fix", "free", "links") if k in old}}
    dump(doc, output)
    np.savetxt(output.with_name(data["file"]), rows, 
               fmt=["%4d"] * (3 + d) + ["%14.7g", "%12.5g", "%5d"],
               header=" ".join([*"hklmnp"[:3 + d], "I", "sigma", "frame"]))
    return doc, len(rows)
