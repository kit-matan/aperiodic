"""The YAML project file: one readable file holds the model, the data and the settings."""
from __future__ import annotations

from difflib import get_close_matches
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
import re

import numpy as np
import yaml

from .anharmonic import LENGTHS, LETTERS, NAMES, SIZE
from . import difference
from .cell import Cell
from .data import (absent_in_twin, absent_spots, equivalent_to, exactly, merge, padded, read_batches,
                   read_cif, read_free, read_shelx, read_paths, read_wavelengths, transform,
                   with_wavelengths)
from .dynamical import KEYS as DYNAMICAL
from .dynamical import DynamicalRefinement, Experiment
from .geometry import Bonding
from .beside import CrystalPattern, read_crystal, updated_crystal
from .joint import JointData, JointRefinement
from .lines import LineFit
from .multipole import KEYS as MULTIPOLE
from .shell import KEYS as SHELL
from .pairs import InPairs, PairPattern, read_pairs
from .pattern import InPattern, Pattern, TofPattern
from .powder import CELL, Phase, PowderRefinement
from .readers import READERS, read
from .equations import Equation
from .refine import Link, Refinement, Twin
from .restraints import KEYS as RESTRAINT
from .riding import equivalent_u
from .structure import U_NAMES, XYZ, Atom, Structure
from .symmetry import Operation, SuperspaceGroup
from .wyckoff import wyckoff_letters

TOP = {"title", "cell", "q", "waves", "symmetry", "radiation", "wavelength", "atoms", "data", "refine",
       "grid", "cell_esd", "riding", "restraints", "rigid", "commensurate", "subsystems",
       "dynamical", "scaling", "information", "bonds", "tables", "solvent", "hirshfeld"}
ATOM = {"label", "element", "x", "U", "occ", "ion", "g", "dispersion", "disp", "U_mod",
        "occ_mod", "moment", "moment_mod", "crenel", "strips", "anharmonic",
        "multipole", "shell", "subsystem", "nuclear", "part"}
DATA = {"file", "format", "merge", "friedel", "transform", "batches", "wavelengths", "paths",
        "above", "omit", "resolution", "floor", "amplitudes", "factor", "sigma_factor",
        "omit_equivalents", "absences"}
SOLVENT = {"file", "scale", "U", "inverted", "voids"}
SET = DATA | {"name", "radiation", "wavelength", "refine"}       # one of several sets of data
OF_SET = {"scale", "extinction", "extinction_by_domain", "extinction_model", "twin", "weights",
          "weights_on", "observed", "batches", "half_wave", "third_wave"}
# what may be given for all sets at once
COMMON = OF_SET - {"scale", "extinction", "twin", "batches", "half_wave", "third_wave"}
TIES = {"links", "equations", "parameters", "bounds"}
REFINE = {"scale", "extinction", "extinction_by_domain", "extinction_model", "twin", "weights",
          "half_wave", "third_wave", "weights_on", "outliers", "least_extinction", "fix", "free", *TIES,
          "cycles", "tolerance", "observed", "batches", "thickness", "frame_scales", "frame_turns", "mosaicity",
          "esds"}

RIDING = {"atoms", "on", "neighbours", "shape", "distance", "angle", "U", "torsion", "length"}
RIGID = {"atoms", "copies", "shape", "U", "occ", "motion", "size", "waves", "symmetry",
         "torsions", "within"}
PHASE = {"name", "cell", "q", "waves", "commensurate", "symmetry", "atoms", "grid", "lebail",
         "mmax", "satellites", "riding", "rigid", "restraints", "subsystems", "texture", "bonds",
         "tables"}
STACKED = {"name", "cell", "laue", "layers", "stacking", "thickness"}     # of faulted layers
PATTERN = {"name", "file", "format", "bank", "radiation", "profile", "zero", "muR", "background",
           "background_points", "limits", "exclude", "window", "phases", "abs_width",
           "weight", "background_function", "background_inverse", "background_peaks",
           "background_debye", "background_file", "background_format", "background_scale",
           "lines", "lines_free", "orientation", "difference"}
CONSTANT_WAVELENGTH = {"wavelength", "ratio", "polarization", "displacement", "radius", "offset",
                       "transparency", "emission", "instrument", "simpson", "plate", "mut", "slit"}
OF_FLIGHT = {"two_theta", "gsas_shape"}
FREE = ("hkl", "hklm", "hklmn", "hklmnp")
IN_EVERY = {"scale", "X", "Y", "axis", "r", "texture", "random", "profile", "strain", "eta",
            "cell", "width_axis", "XA", "YA"}
IN_PATTERN = IN_EVERY | {"roughness", "rough1", "rough2", "thickness"}
IN_TOF = IN_EVERY | {"S", "extinction"}
# of a pair distribution function
PAIRS = {"name", "file", "pairs", "radiation", "qmin", "qmax", "window", "window_width", "qdamp", "qbroad", "limits",
         "exclude", "weight", "phases", "magnetic"}
IN_PAIRS = {"scale", "delta1", "delta2", "sratio", "rcut", "diameter", "cell", "xi", "xi_axial",
            "xi_axis", "xi_side", "xi_side_axis", "para", "mu_eff", "correlations"}


def _known(block, allowed, where):
    if not isinstance(block, dict):
        raise ValueError(f"{where}: a block of 'key: value' is wanted, not {block!r:.60}")
    extra = sorted(map(str, set(block) - allowed))
    if extra:
        meant = {k: _nearest(k, allowed) for k in extra}
        raise ValueError(f"{where}: unknown key(s) {', '.join(extra)}; "
                         + "".join(f"did you mean {v} for {k}? " for k, v in meant.items() if v)
                         + f"known: {', '.join(sorted(allowed))}")


OTHER_NAMES = {"uiso": "U", "uani": "U", "biso": "U", "b": "U", "occupancy": "occ", "name": "label",
               "position": "x", "xyz": "x", "coordinates": "x", "type": "element",
               "lattice": "cell", "space_group": "symmetry", "spacegroup": "symmetry",
               "sg": "symmetry", "lambda": "wavelength", "filename": "file", "datafile": "file",
               "range": "limits", "excluded": "exclude", "refined": "free", "vary": "free",
               "magmom": "moment", "propagation_vector": "q", "k": "q"}


def _nearest(key, allowed):
    """The key that was probably meant, or None."""
    other = OTHER_NAMES.get(key.lower().replace("-", "_"))
    if other in allowed:
        return other
    lower = {str(k).lower(): k for k in sorted(allowed, key=str)}
    found = get_close_matches(key.lower(), lower, 1, 0.7)
    return lower[found[0]] if found else None


def _harmonics(items, width, where, keys=("sin", "cos")):
    out = []
    for item in items:
        _known(item, set(keys), where)
        out.append([np.reshape(item.get(k, [0.0] * width), width) for k in keys])
    return np.array(out, float)


LEGENDRE = ("disp", "U_mod")         # what may be given as {odd: P1, even: P2}, {odd: P3...


def _is_legendre(atom):
    for key in LEGENDRE:
        if not isinstance(atom.get(key, []), (list, tuple)):
            raise ValueError(f"atom {atom.get('label', '?')}: {key} is a list of waves")
    return any({"odd", "even"} & set(item) for key in LEGENDRE for item in atom.get(key, ()))


def _tensors(block, where):
    """{C: 10 numbers, D: 15 numbers...} in one row."""
    _known(block, set(SIZE), where)
    given = [k for k in SIZE if k in block]
    if given != list(SIZE)[:len(given)]:
        raise ValueError(f"{where}: a higher tensor needs those before it, starting with C")
    for k in given:
        if np.shape(block[k]) != (SIZE[k],):
            raise ValueError(f"{where}: {k} needs {SIZE[k]} numbers")
    return np.concatenate([np.array(block[k], float) for k in given] or [[]])


def _whole(a):
    """Every atom needs these, and they are numbers."""
    missing = {"label", "element", "x"} - set(a)
    if missing:
        raise ValueError(f"atom {a.get('label', '?')}: missing {', '.join(sorted(missing))}")
    for key, counts, told in (("x", {3}, "three numbers"), ("U", {None, 1, 6}, "one number or six"),
                              ("occ", {None}, "one number"), ("moment", {3}, "three numbers")):
        if a.get(key) is None:
            continue
        try:
            value = np.asarray(a[key], float)
            right = (len(value) if value.ndim == 1 else None if value.ndim == 0 else -1) in counts
        except (ValueError, TypeError):
            right = False
        if not right:
            raise ValueError(f"atom {a['label']}: {key} needs {told}, not {a[key]!r:.60}"
                             + (" (write 1/4 as 0.25)" if "/" in str(a[key]) else ""))


def structure_from(doc):
    _known(doc, TOP, "project")
    missing = {"cell", "symmetry", "atoms"} - set(doc)
    if missing:
        raise ValueError(f"project: missing {', '.join(sorted(missing))}")
    if np.ndim(doc["cell"]) != 1 or len(doc["cell"]) not in (3, 6):
        raise ValueError("'cell' is six numbers, a, b, c in Angstrom and alpha, beta, gamma in "
                         f"degrees (the lengths alone if all angles are 90), not {doc['cell']!r:.80}")
    if not isinstance(doc["atoms"], (list, tuple)):
        raise ValueError("'atoms' is a list, one line '- {label: .., element: .., x: [..]}' for "
                         "each atom")
    sym, q = doc["symmetry"], doc.get("q")
    if isinstance(sym, str):
        if q is not None:
            raise ValueError("a modulated structure needs its superspace operations listed "
                             "under 'symmetry', not a space-group symbol")
        group = SuperspaceGroup.from_symbol(sym)
    else:
        lock = doc.get("commensurate")
        if lock is not None:
            _known(lock, {"t0", "supercell"}, "commensurate")
            lock = {"t0": 0.0, **lock}
        group = SuperspaceGroup(sym, q, **(lock or {}), waves=doc.get("waves"))
    atoms = []
    for a in doc["atoms"]:
        a = dict(a)
        _known(a, ATOM, f"atom {a.get('label', '?')}")
        _whole(a)
        legendre = _is_legendre(a)
        for key, width in (("disp", 3), ("U_mod", 6), ("occ_mod", 1), ("moment_mod", 3)):
            if key in a:
                a[key] = _harmonics(a[key], width, f"atom {a['label']}, {key}",
                                    ("odd", "even") if legendre and key in LEGENDRE
                                    else ("sin", "cos"))
        if "anharmonic" in a:
            a["anharmonic"] = _tensors(a["anharmonic"], f"atom {a['label']}, anharmonic")
        if "multipole" in a:
            _known(a["multipole"], MULTIPOLE, f"atom {a['label']}, multipole")
        if "shell" in a:
            _known(a["shell"], SHELL, f"atom {a['label']}, shell")
        atoms.append(Atom(**a, legendre=legendre))
    st = Structure(Cell(*doc["cell"]), group, atoms, doc.get("radiation", "xray"),
                   doc.get("wavelength"), doc.get("grid"), _listed(doc, "riding", RIDING),
                   _listed(doc, "restraints", RESTRAINT), _listed(doc, "rigid", RIGID),
                   doc.get("subsystems") or [], _bonds(doc), doc.get("tables") or {})
    if st.tables:
        from .tables import wanted
        wanted(st, st.tables)                                          # refuses what is wrong
    return st


def _bonds(doc):
    given = doc.get("bonds") or {}
    if not isinstance(given, dict):
        raise ValueError("'bonds' has the keys join, cut, most and radius")
    _known(given, Bonding.KEYS, "bonds")
    return given


def _listed(doc, key, allowed):
    out = doc.get(key) or []
    if not isinstance(out, list) or not all(isinstance(v, dict) for v in out):
        raise ValueError(f"'{key}' must be a list of blocks")
    for block in out:
        _known(block, allowed, key)
    return out


def with_paths(doc, folder, new):
    """The project for another folder: the names of its data files are made absolute."""
    folder, new = Path(folder).resolve(), Path(new).resolve()
    if folder == new:
        return doc

    def there(block):
        return {**block, **{key: str((folder / block[key]).resolve())
                            for key in ("file", "background_file") if block.get(key)},
                **({"difference": there(block["difference"])}
                   if isinstance(block.get("difference"), dict) else {})}
    doc = dict(doc)
    if doc.get("information"):
        doc["information"] = [str((folder / f).resolve()) for f in _files(doc)]
    if doc.get("data"):
        doc["data"] = [there(b) for b in doc["data"]] if isinstance(doc["data"], list) \
            else there(doc["data"])
    if doc.get("patterns"):
        doc["patterns"] = [{**there(b), "data": there(b["data"])} if "crystal" in b else there(b)
                           for b in doc["patterns"]]
    for key in "scaling", "solvent", "hirshfeld":
        if isinstance(doc.get(key), dict):
            doc[key] = there(doc[key])
    return doc


def _files(doc):
    """The files of information for `publish`: one name or a list of them."""
    given = doc.get("information") or []
    given = [given] if isinstance(given, str) else given
    if not isinstance(given, list) or not all(isinstance(f, str) for f in given):
        raise ValueError("'information' is the name of a file, or a list of names")
    return given


class Project:
    def __init__(self, doc, folder=".", structure=None):
        self.doc, self.folder = doc, Path(folder)
        self.information = _files(doc)
        self.sets = {}
        if isinstance(doc.get("data"), list):
            self._start_sets()
            return
        self.structure = structure or structure_from(doc)
        if doc.get("solvent") and structure is None:     # else the structure has it already
            self._add_solvent(doc["solvent"])
        if doc.get("hirshfeld") and structure is None:
            self._add_densities()
        self.cell_esd = doc.get("cell_esd")
        self.settings = dict(doc.get("refine") or {})
        _known(self.settings, REFINE, "refine")
        self.experiment = None
        own = {"thickness", "frame_scales", "frame_turns", "mosaicity"} & set(self.settings)
        if doc.get("dynamical"):
            _known(doc["dynamical"], DYNAMICAL, "dynamical")
            if {"orientation", "frames"} - set(doc["dynamical"]):
                raise ValueError("dynamical: 'orientation' and 'frames' are needed")
            self.experiment = Experiment(**doc["dynamical"])
            other = set(self.settings) & {"scale", "extinction", "extinction_by_domain",
                                          "extinction_model", "batches", "half_wave",
                                          "third_wave", "outliers",
                                          "least_extinction"}
            if other:
                raise ValueError(f"refine: '{min(other)}' does not go with 'dynamical'")
        elif own:
            raise ValueError(f"refine: '{min(own)}' needs the 'dynamical' block")

    def _add_solvent(self, block):
        from .solvent import Solvent
        if not isinstance(block, dict) or not block.get("file"):
            raise ValueError("'solvent' is a block with the 'file' of its structure factors")
        _known(block, SOLVENT, "solvent")
        if self.doc.get("dynamical"):
            raise ValueError("'solvent' does not go with 'dynamical'")
        self.structure.solvent = Solvent.read(self.structure, self.folder / block["file"],
                                              block.get("scale", 1.0), block.get("U", 0.0),
                                              block.get("inverted", False))

    def _add_densities(self):
        from .hirshfeld import attach, settings
        block = settings(self.doc["hirshfeld"])
        if self.structure.radiation != "xray":
            raise ValueError("'hirshfeld' is for X-rays: neutrons see nuclei, and electrons are not done yet")
        if self.doc.get("dynamical"):
            raise ValueError("'hirshfeld' does not go with 'dynamical'")
        if block.get("file"):
            attach(self.folder / block["file"], self.structure)

    def _start_sets(self):
        """A project for each of several sets of data, all with the same structure."""
        doc, sets = self.doc, self.doc["data"]
        self.settings, self.experiment = dict(doc.get("refine") or {}), None
        self.cell_esd = doc.get("cell_esd")
        if not sets or not all(isinstance(b, dict) for b in sets):
            raise ValueError("'data' is one block, or a list of them")
        for key in "dynamical", "solvent":
            if doc.get(key):
                raise ValueError(f"'{key}' does not go with several sets of data")
        _known(self.settings, COMMON | {"fix", "free", "cycles", "tolerance", *TIES},
               "refine, with several sets of data")
        names = [str(b.get("name", k)) for k, b in enumerate(sets, 1)]
        if len(set(names)) < len(names) or any(set(n) & set(":/* ") for n in names):
            raise ValueError("data: every set needs a name of its own, without spaces, ':', '/' "
                             "or '*'")
        if set(doc) & {"radiation", "wavelength"}:
            raise ValueError("with several sets of data, 'radiation' and 'wavelength' belong to "
                             "each of them")
        common = {k: self.settings[k] for k in COMMON & set(self.settings)}
        beams = [{k: b[k] for k in ("radiation", "wavelength") if k in b} for b in sets]
        if any(b.get("radiation") == "electron" for b in beams):
            raise ValueError("electrons do not go with other data")
        # neutrons do not mind multipoles, but a structure that has them is made for X-rays
        self.structure = structure_from({**doc, **next(
            (b for b in beams if b.get("radiation", "xray") == "xray"), beams[0])})
        if doc.get("hirshfeld"):
            self._add_densities()
        for name, beam, block in zip(names, beams, sets):
            _known(block, SET, f"data {name}")
            own = block.get("refine") or {}
            _known(own, OF_SET, f"data {name}, refine")
            block = {k: v for k, v in block.items() if k in DATA}
            self.structure.radiation = beam.get("radiation", "xray")
            self.structure.wavelength = beam.get("wavelength")
            self.sets[name] = Project({**doc, **beam, "data": block, "refine": {**common, **own}},
                                      self.folder, self.structure)
        self._illuminate(names[0])

    def _illuminate(self, name):
        doc, st = self.sets[name].doc, self.structure
        st.radiation, st.wavelength = doc.get("radiation", "xray"), doc.get("wavelength")

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
        if not isinstance(doc, dict):
            raise ValueError(f"{path}: not a project file")
        powder = "phases" in doc or "patterns" in doc
        return (PowderProject if powder else cls)(doc, path.parent)

    def reflections(self):
        """(the reflections, statistics); of several sets, a `JointData` and those of each."""
        if self.sets:
            found = {}
            for name, project in self.sets.items():
                self._illuminate(name)
                found[name] = project.reflections()
            self._illuminate(next(iter(self.sets)))
            return JointData({k: v[0] for k, v in found.items()}), {
                k: v[1] for k, v in found.items()}
        refl, stats = self._read()
        d = self.doc["data"]
        if "resolution" in d:
            ends = np.atleast_1d(np.asarray(d["resolution"], float))
            if len(ends) > 2 or not (ends > 0).all():
                raise ValueError("data: 'resolution' is the smallest d, or the largest and the "
                                 "smallest, in Angstrom")
            spacing = 0.5 / np.maximum(self.structure.cell.stol(
                self.structure.group.scattering(refl.H)), 1e-9)
            refl = refl[(spacing >= ends.min()) & (spacing <= (ends.max() if len(ends) > 1
                                                               else np.inf))]
        if "above" in d:
            strong = refl.I >= float(d["above"]) * refl.sigma
            refl, stats = refl[strong], {**stats, "weak": int((~strong).sum())}
        for key in "omit_equivalents", "absences":
            if d.get(key, True) not in (True, False):
                raise ValueError(f"data: '{key}' is true or false")
        if d.get("omit"):
            rows = [d["omit"]] if np.ndim(d["omit"][0]) == 0 else d["omit"]
            try:
                gone = self._chosen(refl, rows)
            except ValueError as e:
                raise ValueError(f"data: omit: {e}") from None
            refl = refl[~gone]
            stats = {**stats, "omitted": int(gone.sum())}
        if "floor" in d:
            refl.I = np.maximum(refl.I, float(d["floor"]) * refl.sigma)
        return refl, stats

    def _chosen(self, refl, rows):
        """Which reflections `omit` means."""
        d, group = self.doc["data"], self.structure.group
        if not d.get("omit_equivalents", True):
            return exactly(refl, group, rows)
        return equivalent_to(refl, group, rows, d.get("friedel", True),
                             (self.settings.get("twin") or {}).get("laws") or [])

    def _read(self):
        d = self.doc.get("data")
        if not d:
            raise ValueError("the project has no 'data' block")
        _known(d, DATA, "data")
        path = self.folder / d["file"]
        kind = d.get("format", "shelx")
        if self.experiment:
            group = self.structure.group
            lattice = "hklmnp"[:3 + (group.d if group.modulated else 0)]
            if kind != lattice or set(d) & {"merge", "friedel", "transform", "batches",
                                                 "omit", "resolution", "above", "paths", "floor",
                                                 "amplitudes", "factor", "sigma_factor",
                                                 "omit_equivalents", "absences"}:
                raise ValueError(f"data: for 'dynamical' the lines are {' '.join(lattice)} I sigma "
                                 f"frame, with 'format: {lattice}' and no further settings")
            refl = read_free(path, len(lattice), bool((self.settings.get("twin") or {})
                                                      .get("laws")))
            refl.batch[:] = read_batches(path, len(lattice))
            return padded(refl, self.structure.group), {"measured": len(refl)}
        laws = (self.settings.get("twin") or {}).get("laws") or []
        overlapped = str(kind).endswith("5")
        waves = d.get("wavelengths", False)
        if waves not in (True, False):
            raise ValueError("data: 'wavelengths' is true or false")
        if waves and overlapped:
            raise ValueError("data: spots with several components have one wavelength")
        paths = d.get("paths", False)
        if paths not in (True, False):
            raise ValueError("data: 'paths' is true or false")
        if paths and (overlapped or kind not in FREE):
            raise ValueError("data: 'paths' needs free columns, one component for each spot")
        if kind in ("shelx", "shelx5"):
            refl = read_shelx(path, overlapped, waves)
        elif kind == "cif":
            if waves or self.scales_batches:
                raise ValueError("data: of a CIF neither batches nor wavelengths are read")
            refl = read_cif(path)
        elif kind in FREE or overlapped and kind[:-1] in FREE:
            refl = read_free(path, len(kind) - overlapped, bool(laws) or "transform" in d,
                             overlapped)
        else:
            raise ValueError(f"data: unknown format '{kind}' (shelx, cif, hkl, hklm, hklmn or hklmnp, "
                             "and with a 5 added if each line names a domain)")
        if self.scales_batches:
            if kind == "shelx5":
                raise ValueError("data: a HKLF 5 file has no batch numbers; use 'hkl5'")
            if kind != "shelx":
                refl.batch[:] = read_batches(path, len(kind) - overlapped, overlapped)
        if waves and kind != "shelx":
            refl = with_wavelengths(refl, read_wavelengths(
                path, len(kind), self.scales_batches), path)
        if paths:
            refl.path = read_paths(path, len(kind), self.scales_batches, waves)
        if not self.scales_batches and not d.get("batches", True):        # equivalents of different batches are one
            refl.batch[:] = 1
        if d.get("amplitudes", False) not in (True, False):
            raise ValueError("data: 'amplitudes' is true or false")
        if d.get("amplitudes"):                          # the variance of a square, and its sign
            F, s = refl.I, refl.sigma
            refl.I, refl.sigma = F * abs(F), np.sqrt(4 * F**2 * s**2 + 2 * s**4)
        for key, both in ("factor", True), ("sigma_factor", False):
            if key in d:
                if not float(d[key]) > 0:
                    raise ValueError(f"data: '{key}' must be above 0")
                refl.sigma = refl.sigma * float(d[key])
                refl.I = refl.I * float(d[key]) if both else refl.I
        refl = padded(refl, self.structure.group)
        if "transform" in d:
            refl = transform(refl, d["transform"])
        how = d.get("merge", not (waves or paths))
        if (waves or paths) and how:
            raise ValueError("data: equivalents measured at different wavelengths or with paths of "
                             "their own are not averaged; leave out 'merge'")
        if how not in (True, False, "plain", "shelx"):
            raise ValueError("data.merge is true, false, plain or shelx")
        if how:
            st = self.structure
            absent = st.absent if overlapped else absent_in_twin(refl.H, laws, st.absent, st.group)
            return merge(refl, st.group, d.get("friedel", True), absent, laws,
                         {"plain": True, "shelx": "shelx"}.get(how, False))
        if not d.get("absences", True):
            gone = absent_spots(refl, self.structure.group, self.structure.absent, laws)
            return refl[~gone], {"measured": len(refl), "absent": int(gone.sum())}
        return refl, {"measured": len(refl)}

    @property
    def scales_batches(self):
        """Whether every batch of the data has a scale of its own."""
        value = (self.doc.get("data") or {}).get("batches", True)
        if value not in (True, False, "scale"):
            raise ValueError("data: 'batches' is true, false or scale")
        if "batches" in self.settings and value != "scale":
            raise ValueError("refine: 'batches' needs 'data: batches: scale'")
        return value == "scale"

    def refinement(self, data):
        r = _tied(self._refinement(data), self.settings)
        r.fix += [n for n in self.full_sites() if n in r.names]
        if free := listing(self.settings.get("free")):
            out = {k for q in free for k in r.matching(q, "free")}
            r.fix = [r.names[k] for k in sorted({k for q in r.fix for k in r.matching(q)} - out)]
        if self.doc.get("hirshfeld"):            # molecules have whole atoms
            r.fix.append("*.occ")
        return r

    def full_sites(self):
        """The occupancies that are held although `fix` does not say so: those that are 1, unless
        a link, an equation, a bound or a restraint names them. All of them together do what the
        scale does. `free` lets them go."""
        s, st = self.settings, self.structure
        names = [f"{a.label}.occ" for a in st.atoms
                 if a.occ == 1 and not len(a.occ_mod) and not a.shell]
        bounds = [str(q) for q in s.get("bounds") or {}]
        text = " ".join(str(b) for b in (s.get("links"), s.get("equations"), st.restraints) if b)
        used = {n for n in names if n in text and re.search(
            rf"(?<![\w.]){re.escape(n)}(?!\w)", text)} if ".occ" in text else ()
        return [n for n in names if n not in used and not any(fnmatchcase(n, q) for q in bounds)]

    def is_held(self, name):
        """Whether `fix`, or the rule for full sites, holds a parameter."""
        s = self.settings
        return (name in self.full_sites() or any(fnmatchcase(name, q) for q in listing(
            s.get("fix")))) and not any(fnmatchcase(name, q) for q in listing(s.get("free")))

    def _refinement(self, data):
        s = self.settings
        if not self.structure.atoms:
            raise ValueError("there are no atoms to refine: 'atoms' is empty. `aperiodic solve` finds them "
                             "from the intensities")
        if self.doc.get("hirshfeld") and not self.structure.uncalculated and any(
                a.hirshfeld is None for a in self.structure.atoms):
            raise ValueError("hirshfeld: the densities are not calculated yet. `aperiodic refine` does it "
                             "and names their file in the refined project; go on with that one")
        if self.sets:
            if set(s) & {"outliers", "least_extinction", "esds"}:
                raise ValueError("refine: 'outliers', 'least_extinction' and 'esds' are for a "
                                 "single set of data")
            return JointRefinement(self.structure, {
                name: (p.doc.get("radiation", "xray"), p.doc.get("wavelength"),
                       partial(p._refinement, data.sets[name])) for name, p in self.sets.items()},
                s.get("fix", ()), [Link(**ln) for ln in s.get("links", [])])
        twin = s.get("twin")
        if self.experiment:
            return DynamicalRefinement(
                self.structure, data, self.experiment, s.get("thickness", 400.0),
                s.get("frame_scales"), s.get("fix", ()), s.get("links", []),
                tuple(s.get("weights", (0.0, 0.0))), s.get("observed", 3.0),
                s.get("weights_on", "mean"), Twin(**twin) if twin else None,
                s.get("frame_turns"), s.get("mosaicity"))
        return Refinement(self.structure, data, scale=s.get("scale"),
                          extinction=s.get("extinction"), twin=Twin(**twin) if twin else None,
                          weights=tuple(s.get("weights", (0.0, 0.0))), fix=s.get("fix", ()),
                          links=[Link(**ln) for ln in s.get("links", [])],
                          observed=s.get("observed", 3.0),
                          batches=s.get("batches", {}) if self.scales_batches else None,
                          extinction_by_domain=s.get("extinction_by_domain", False),
                          extinction_model=s.get("extinction_model", "shelx"),
                          weights_on=s.get("weights_on", "mean"), outliers=s.get("outliers"),
                          least_extinction=s.get("least_extinction"),
                          half_wave=s.get("half_wave"), third_wave=s.get("third_wave"),
                          esds=s.get("esds", "all"))

    def updated(self, refinement):
        """The same project with refined values."""
        r = _rounded
        doc = {**self.doc, "atoms": _updated_atoms(self.doc["atoms"], self.structure.atoms),
               "refine": dict(self.settings)}
        if self.sets:
            doc["data"] = []
            for block, (name, project) in zip(self.doc["data"], self.sets.items()):
                new = project.updated(refinement.sets[name])["refine"]
                doc["data"].append({**block, "refine": {
                    k: v for k, v in new.items()
                    if k not in COMMON or k in (block.get("refine") or {})}})
            _keep_parameters(doc, refinement)
            if not doc["refine"]:
                del doc["refine"]
            return doc
        extra = {k: v for k, v in refinement.extra.items() if k not in refinement.local}
        _keep_parameters(doc, refinement)
        if self.experiment:
            new = doc["refine"]
            new["thickness"] = r(extra["thickness"])[0]
            new["frame_scales"] = {**(self.settings.get("frame_scales") or {}),
                                   **{k: r(extra[f"frame{k}"])[0] for k in refinement.frames}}
            if "frame_turns" in new:
                new["frame_turns"] = {**(new["frame_turns"] or {}), **{
                    k: r([extra[f"turn{k}a"], extra[f"turn{k}b"]]) for k in refinement.frames}}
            if "mosaicity" in new:
                new["mosaicity"] = r(abs(extra["mosaicity"]))[0]
            if refinement.twin:
                new["twin"] = {**new["twin"], "fractions": [
                    r(v)[0] for k, v in extra.items() if k.startswith("twin")]}
            return doc
        doc["refine"]["scale"] = round(extra.pop("scale"), 7)
        if "extinction" in extra:
            doc["refine"]["extinction"] = extra.pop("extinction")
        for name in {"half_wave", "third_wave"} & set(extra):
            doc["refine"][name] = float(f"{extra.pop(name):.9g}")
        if refinement.batches:
            doc["refine"]["batches"] = {int(name[5:]): r(extra.pop(name))[0]
                                        for name in refinement.batches}
        if refinement.twin:
            doc["refine"]["twin"] = {**self.settings["twin"], "fractions": r(list(extra.values()))}
        return doc


def listing(names):
    """The names of `fix` or `free`, which may be one alone."""
    return [names] if isinstance(names, str) else list(names or ())


def refines_full_sites(doc, folder="."):
    """The settings of a project made from one of another program, where every occupancy that is not
    held is refined: `free` says it of the full sites."""
    p = Project({k: v for k, v in doc.items() if k not in ("data", "solvent")}, folder)
    names = [n for n in p.full_sites() if not any(
        fnmatchcase(n, q) for q in listing(p.settings.get("fix")))]
    return {**doc["refine"], "free": names} if names else doc["refine"]


def _tied(refinement, settings):
    """With the equations and bounds of `refine`, where there are any."""
    if settings.get("equations") or settings.get("parameters"):
        refinement.relate(settings.get("equations"), settings.get("parameters"))
    refinement.bound(settings.get("bounds"))
    return _until(refinement, settings)


def _until(refinement, settings):
    """With the `tolerance` of `refine`, the shift in esds at which it may stop."""
    value = settings.get("tolerance", refinement.tolerance)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= .3:
        raise ValueError("refine: 'tolerance' is the largest shift in esds at which a refinement "
                         f"may stop, a number up to 0.3, not {value!r}")
    refinement.tolerance = float(value)
    return refinement


def _keep_parameters(doc, refinement):
    """The refined values of the parameters that only the equations know."""
    if refinement.local:
        values = dict(zip(refinement.names, refinement.get()))
        doc["refine"] = {**doc["refine"], "parameters": {
            k: float(f"{values[k]:.9g}") for k in refinement.local}}


def _rounded(v):
    return [round(float(t), 7) for t in np.ravel(v)]


def relabelled(block, names, prefix=""):
    """A block of a project, such as `fix` or `riding`, with {old label: new label}; parameters
    are written `prefix` + label.name."""
    if isinstance(block, dict):
        if isinstance(block.get("sum"), dict):
            block = {**block, "sum": {relabelled(k, names, prefix): v
                                      for k, v in block["sum"].items()}}
        for key in {"most", "radius"} & set(block):                 # of `bonds`, by atom
            if isinstance(block[key], dict):
                block = {**block, key: {names.get(k, k): v for k, v in block[key].items()}}
        return {relabelled(k, names, prefix) if "." in str(k) else k:
                v if k in ("shape", "kind", "type") else relabelled(v, names, prefix)
                for k, v in block.items()}
    if isinstance(block, (list, tuple)):
        return [relabelled(v, names, prefix) for v in block]
    if isinstance(block, str):
        if "=" in block:
            return Equation(block).renamed(lambda name: relabelled(name, names, prefix))
        if block in names and not prefix:
            return names[block]
        if " " in block and not prefix:                 # an equivalent atom, C9 3_655
            return " ".join([names.get(block.split()[0], block.split()[0]), *block.split()[1:]])
        label, point, rest = block.removeprefix(prefix).partition(".")
        if point and label in names and block.startswith(prefix):
            return f"{prefix}{names[label]}.{rest}"
    return block


def bonds_without(bonds, gone):
    """`bonds` of a project without the atoms `gone`."""
    return {key: [p for p in v if not gone & {str(n).split()[0] for n in p}]
            if isinstance(v, list) else {n: x for n, x in v.items() if n not in gone}
            for key, v in bonds.items()}


def tables_without(tables, gone):
    """The block `tables` of a project without what names one of the atoms `gone`."""
    def kept(row):
        return not gone & {str(a).split()[0] for a in row}
    out = {}
    for key, rows in tables.items():
        if key == "planes":
            rows = [{**p, **({"with": [a for a in p["with"] if kept([a])]} if "with" in p else {})}
                    for p in rows if kept(p["atoms"])]
        elif isinstance(rows, list):
            rows = [row for row in rows if kept(row)]
        out[key] = rows
    return {k: v for k, v in out.items() if v}


def _updated_atoms(before, atoms):
    r, out = _rounded, []
    for old, a in zip(before, atoms):
        new = {**old, "x": r(a.x), "occ": r(a.occ)[0], "U": r(a.U)[0] if a.isotropic else r(a.U)}
        for key in ("disp", "U_mod", "occ_mod", "moment_mod"):
            if key in old or len(getattr(a, key)):
                first, second = (("odd", "even") if a.legendre and key in LEGENDRE
                                 else ("sin", "cos"))
                new[key] = [{first: r(s), second: r(c)} for s, c in getattr(a, key)]
        if len(a.anharmonic):
            new["anharmonic"] = {k: r(a.anharmonic[start:start + SIZE[k]])
                                 for k, start in zip(SIZE, LENGTHS) if start < len(a.anharmonic)}
        if "moment" in old:
            new["moment"] = r(a.moment)
        if a.crenel is not None:
            new["crenel"] = [r(row) for row in a.crenel] if np.ndim(a.crenel) > 1 else r(a.crenel)
            if (a.strips != np.eye(*a.strips.shape)).any():
                new["strips"] = a.strips.tolist()
        if a.multipole:
            m = a.multipole
            new["multipole"] = {**old["multipole"], "Pv": r(m.Pv)[0], "kappa": r(m.kappa)[0]}
            if len(m.P):
                new["multipole"] |= {"kappa1": r(m.kappa1)[0], "lmax": m.lmax,
                                     "P": {k[1:]: v for k, v in zip(m.names[3:], r(m.P)) if v}}
        if a.shell:
            s = a.shell
            new["shell"] = {**old["shell"], "radius": r(s.radius)[0], "lmax": s.lmax,
                            "K": {k[1:]: v for k, v in zip(s.names[1:], r(s.K)) if v}}
        out.append(new)
    return out


def _updated_pattern(old, pat):
    """The block of a pattern with its present values."""
    if isinstance(pat, PairPattern):
        return _updated_pairs(old, pat)
    if isinstance(pat, CrystalPattern):
        return updated_crystal(old, pat)
    new = {**old, "profile": {k: round(v, 9) for k, v in pat.profile.items()},
           "zero": round(pat.zero, 7), "background": _rounded(pat.background)}
    if pat.background_inverse is not None:
        new["background_inverse"] = float(f"{pat.background_inverse:.8g}")
    for key, rows in (("background_peaks", pat.extras.peaks),
                      ("background_debye", pat.extras.terms)):
        if len(rows):
            new[key] = [[float(f"{v:.8g}") for v in row] for row in rows]
    if pat.extras.measured is not None:
        new["background_scale"] = float(f"{pat.extras.scale:.8g}")
    tof = isinstance(pat, TofPattern)
    if tof:
        new["muR"] = round(pat.muR, 9)
    else:
        wave = _rounded(pat.wavelength)
        if pat.line_width is None:
            new["wavelength"] = wave if len(wave) > 1 else wave[0]
            if len(wave) > 1:
                new["ratio"] = _rounded(pat.ratio) if len(wave) > 2 else round(pat.ratio[0], 7)
        else:
            new["emission"] = [list(v) for v in zip(
                wave, _rounded([1.0, *pat.ratio]), _rounded(pat.line_width))]
        if pat.instrument is not None:
            new["instrument"] = {k: float(f"{v:.8g}")
                                 for k, v in pat.instrument.terms.items()}
        if pat.displacement is not None:
            new["displacement"] = round(pat.displacement, 7)
        if pat.transparency is not None:
            new["transparency"] = round(pat.transparency, 7)
        if pat.offset is not None:
            new["offset"] = _rounded(pat.offset)
        if pat.plate:
            new["mut"] = round(pat.mut, 7)
    if pat.phases:
        new["phases"] = {}
    for name, own in pat.phases.items():
        entry = {"X": round(own.X, 7), "Y": round(own.Y, 7)}
        if own.scale is not None:
            entry = {"scale": float(f"{own.scale:.10g}"), **entry}
        if tof:
            entry["S"] = round(own.S, 7)
        if own.extinction is not None:
            entry["extinction"] = float(f"{own.extinction:.10g}")
        if own.axis is not None:
            entry.update(axis=list(own.axis), r=round(own.r, 7))
            if own.texture != "march":
                entry["texture"] = own.texture
            if own.random is not None:
                entry["random"] = round(own.random, 7)
        if own.harmonics is not None:
            entry["texture"] = own.harmonics.block()
        if own.roughness:
            entry.update(roughness=own.roughness, rough1=round(own.rough1, 7),
                         rough2=round(own.rough2, 7))
        if own.thickness:
            entry["thickness"] = float(f"{own.thickness:.8g}")
        if own.strain is not None:
            entry["strain"] = {k: float(f"{v:.8g}") for k, v in own.strain.items()
                               if abs(v) > 1e-12}
            entry["eta"] = round(own.eta, 7)
        if own.width_axis is not None:
            entry.update(width_axis=list(own.width_axis), XA=round(own.XA, 7),
                         YA=round(own.YA, 7))
        if own.cell is not None:
            entry["cell"] = _rounded(own.cell)
        if own.profile:
            entry["profile"] = {k: round(v, 9) for k, v in own.profile.items()}
        new["phases"][name] = entry
    return new


def _updated_pairs(old, pat):
    new = {**old, "qmax": pat.qmax, "qdamp": float(f"{pat.qdamp:.8g}"),
           "qbroad": float(f"{pat.qbroad:.8g}"), "phases": {}}
    for name, own in pat.phases.items():
        entry = {k: float(f"{v:.10g}") for k in own.names
                 if k not in own.correlation_names and (v := getattr(own, k)) is not None}
        entry.update({k: v for k in ("rcut", "xi_axis", "xi_side_axis", "mu_eff")
                      if (v := getattr(own, k)) is not None})
        if own.correlations:
            entry["correlations"] = {d: float(f"{v:.8g}") for d, v in own.correlations}
        if own.cell is not None:
            entry["cell"] = _rounded(own.cell)
        new["phases"][name] = entry
    return new


class PowderProject:
    """A project file with `patterns` and, unless only their lines are fitted, `phases`."""

    def __init__(self, doc, folder="."):
        self.doc, self.folder = doc, Path(folder)
        _known(doc, {"title", "phases", "patterns", "refine", "information"}, "powder project")
        self.information = _files(doc)
        self.settings = dict(doc.get("refine") or {})
        _known(self.settings, {"free", "cycles", "tolerance", *TIES}, "refine")
        for key in "phases", "patterns":
            if not isinstance(doc.get(key) or [], list):
                raise ValueError(f"'{key}' is a list: each starts with a dash, '- name: ..'")
        self.phases = []
        for block in doc.get("phases") or []:
            _known(block, set(block), "phases")
            block = dict(block)
            _known(block, STACKED if "layers" in block else PHASE,
                   f"phase {block.get('name', '?')}")
            if "name" not in block:
                raise ValueError("every phase needs a name")
            if set(block["name"]) & set(":/* "):
                raise ValueError(f"phase name '{block['name']}': no spaces, ':', '/' or '*'")
            if "layers" in block:
                from .stacking import Stacked, StackedPhase
                if "cell" not in block:
                    raise ValueError(f"{block['name']}: the cell of the layers is missing")
                self.phases.append(StackedPhase(block["name"], Stacked.read(block)))
                continue
            name, lebail = block.pop("name"), block.pop("lebail", False)
            orders = [block.pop("mmax", 0), block.pop("satellites", None),
                      block.pop("texture", None)]
            self.phases.append(Phase(name, structure_from({"atoms": [], **block}), lebail, *orders))

    def patterns(self, points=None):
        """The patterns with their data; for a simulation `points(block, path, read)` gives the x
        of each instead, and the file may be missing."""
        out = []
        for block in self.doc.get("patterns") or []:
            _known(block, set(block), "patterns")
            block = dict(block)
            where = f"pattern {block.get('name', '?')}"
            if "crystal" in block:
                out.append(read_crystal(block, where, self.phases, self.folder))
                continue
            if block.get("pairs"):
                out.append(self._pairs(block, where, points))
                continue
            tof = "two_theta" in block      # time of flight has a fixed angle
            _known(block, PATTERN | (OF_FLIGHT if tof else CONSTANT_WAVELENGTH), where)
            source = "two_theta" if tof else "emission" if "emission" in block else "wavelength"
            missing = ({"file"} if points is None else set()) | {source}
            missing -= set(block)
            if source != "emission" and "profile" not in block:
                missing.add("profile")
            if missing:
                raise ValueError(f"{where}: missing {', '.join(sorted(missing))}")
            kind = block.pop("format", "auto")
            if kind not in READERS:
                raise ValueError(f"{where}: unknown format '{kind}' ({', '.join(READERS)})")
            phases = block.pop("phases", None) or {}
            for name, own in phases.items():
                _known(own or {}, IN_TOF if tof else IN_PATTERN, f"{where}, phase {name}")
            path = self.folder / block.pop("file") if block.get("file") else None
            for key in "file", "lines", "lines_free":
                block.pop(key, None)
            bank = block.pop("bank", None)
            if points is None:
                data = read(path, kind, bank, tof)
            else:
                x = points(block, path, lambda: read(path, kind, bank, tof))
                data = x, np.ones(len(x)), np.ones(len(x))
            taken = block.pop("difference", None)
            if taken is not None:
                data, block["difference"] = self._taken_off(taken, data, block, kind, tof, where,
                                                            points is not None)
            empty = block.pop("background_file", None)
            of_empty = block.pop("background_format", kind), block.pop("background_scale", 1.0)
            if empty:
                measured = read(self.folder / empty, of_empty[0], None, tof)
                block["background_measured"] = measured[:2], float(of_empty[1])
            out.append((TofPattern if tof else Pattern)(
                *data, points=block.pop("background_points", None),
                phases={k: InPattern(**(v or {})) for k, v in phases.items()}, **block))
        return out

    def _taken_off(self, taken, data, block, kind, tof, where, dry):
        """The data less those of another pattern, and how that was done."""
        where += ", difference"
        _known(taken, difference.KEYS, where)
        if not taken.get("file"):
            raise ValueError(f"{where}: missing file, the pattern without magnetic order")
        if dry:
            return data, difference.Taken(taken["file"])
        other = read(self.folder / taken["file"], taken.get("format", kind), taken.get("bank"),
                     tof)
        *data, how = difference.take_off(
            data, other, **{k: taken[k] for k in ("times", "moved", "error") if k in taken},
            tof=tof, limits=block.get("limits"), exclude=block.get("exclude") or (),
            file=Path(taken["file"]).name)
        return data, how

    def _pairs(self, block, where, points):
        """A pair distribution function."""
        _known(block, PAIRS, where)
        if block.pop("pairs") is not True:
            raise ValueError(f"{where}: pairs is true for a pair distribution function")
        phases = block.pop("phases", None) or {}
        for name, own in phases.items():
            _known(own or {}, IN_PAIRS, f"{where}, phase {name}")
        path = self.folder / block.pop("file") if block.get("file") else None
        block.pop("file", None)
        if points is None:
            if path is None:
                raise ValueError(f"{where}: missing file")
            *data, qmax = read_pairs(path)
            block.setdefault("qmax", qmax)
        else:
            x = points(block, path, lambda: read_pairs(path))
            data = x, np.zeros(len(x)), np.ones(len(x))
        return PairPattern(*data, phases=phases, **block)

    def lines(self, name=None):
        """The fit of the single lines of one pattern, by its name if there are several."""
        blocks, names = self.doc.get("patterns") or [], []
        for block in blocks:
            names.append(block.get("name"))
        if name is None and len(blocks) != 1:
            raise ValueError("choose a pattern with --pattern: " + ", ".join(map(str, names)))
        k = 0 if name is None else names.index(name) if name in names else None
        if k is None:
            raise ValueError(f"no pattern '{name}' ({', '.join(map(str, names))})")
        if blocks[k].get("pairs"):
            raise ValueError("a pair distribution function has no lines")
        only = PowderProject({"patterns": [blocks[k]]}, self.folder)
        return LineFit(only.patterns()[0], blocks[k].get("lines") or (),
                       blocks[k].get("lines_free"))

    def with_lines(self, fit, name=None):
        """The document with what a fit of lines gave."""
        blocks = list(self.doc["patterns"])
        k = 0 if name is None else [b.get("name") for b in blocks].index(name)
        blocks[k] = {**_updated_pattern(blocks[k], fit.pat), "lines_free": list(fit.free),
                     "lines": [v.row() for v in fit.lines]}
        return {**self.doc, "patterns": blocks}

    def refinement(self):
        free = self.settings.get("free")
        if not self.phases:
            raise ValueError("this project has no phase; its lines are fitted by 'lines'")
        if not free:
            raise ValueError("refine: 'free' must list the parameters to refine")
        if not isinstance(free, list):
            raise ValueError(f"refine: 'free' is a list, such as [\"b*\", \"{self.phases[0].name}:"
                             "scale\"]")
        out = PowderRefinement(
            self.phases, self.patterns(), free,
            [Link(**ln) for ln in self.settings.get("links", [])],
            self.settings.get("equations"), self.settings.get("parameters"))
        out.bound(self.settings.get("bounds"))
        return _until(out, self.settings)

    def updated(self, refinement):
        r = _rounded
        doc = {**self.doc, "phases": [], "patterns": []}
        for old, ph in zip(self.doc["phases"], refinement.phases):
            new = {**old, "cell": r(ph.cell)}
            if ph.stacked:
                doc["phases"].append(ph.structure.updated(new))
                continue
            if ph.moving_q:
                q = ph.structure.q
                new["q"] = r(q) if q.ndim == 1 else [r(v) for v in q]
            if ph.texture is not None:
                new["texture"] = ph.texture.block()
            if "atoms" in old and not ph.lebail:
                new["atoms"] = _updated_atoms(old["atoms"], ph.structure.atoms)
            doc["phases"].append(new)
        for old, pat in zip(self.doc["patterns"], refinement.patterns):
            doc["patterns"].append(_updated_pattern(old, pat))
        _keep_parameters(doc, refinement)
        return doc


class _Dumper(yaml.SafeDumper):
    pass


_Dumper.add_multi_representer(np.generic, lambda d, v: d.represent_data(v.item()))
_Dumper.add_representer(list, lambda d, v: d.represent_sequence(
    "tag:yaml.org,2002:seq", v, flow_style=all(isinstance(i, (int, float)) for i in v)))


def dump(doc, path):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(doc, fh, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)


def _drop_idle(st, notes):
    """Leave out the restraints that have nothing to act on: SHELXL passes over them."""
    every, st.restraints = st.restraints, []
    from .restraints import Restraints
    kept = []
    for block in every:
        st.restraints = [block]
        try:
            Restraints(st)
        except ValueError as e:
            if "nothing to restrain" not in str(e):
                raise
            notes.append(f"{e}; left out, as SHELXL does")
        else:
            kept.append(block)
    st.restraints = kept


def _shelx_solvent(ins, given):
    path = Path(ins).with_suffix(".fab")
    if not path.is_file():
        raise ValueError(f"{ins}: ABIN needs the file {path.name} beside it, with the structure "
                         "factors of the disordered solvent")
    return {"file": str(path), **given}


def from_shelx(ins, hkl, notes=None):
    """A project document for a SHELXL job; `notes` is a list that gets what to know about it."""
    from .shelx import read_ins
    st, o = read_ins(ins)
    if o["skipped"]:
        raise ValueError(f"{ins}: unrecognised lines {o['skipped']}")
    _drop_idle(st, o["notes"] if notes is None else notes)
    doc = {"title": Path(ins).stem, "cell": list(st.cell.parameters),
            **({"cell_esd": o["cell_esd"]} if any(o["cell_esd"] or ()) else {}),
            "symmetry": [",".join(str(op).split(",")[:3]).replace("x1", "x").replace("x2", "y")
                         .replace("x3", "z") for op in st.group.operations],
            "radiation": st.radiation, "wavelength": st.wavelength,
            "atoms": [{"label": a.label, "element": a.element, "x": a.x.tolist(),
                       "U": float(a.U[0]) if a.isotropic else a.U.tolist(), "occ": a.occ,
                       **({"dispersion": list(a.dispersion)} if a.dispersion else {}),
                       **({"part": a.part} if a.part else {})}
                      for a in st.atoms],
            **({"bonds": st.bonds} if st.bonds else {}),
            **({"tables": st.tables} if st.tables else {}),
            **({"rigid": st.rigid} if st.rigid else {}),
            **({"riding": st.riding} if st.riding else {}),
            **({"restraints": st.restraints} if st.restraints else {}),
            **({"solvent": _shelx_solvent(ins, o["solvent"])} if o["solvent"] is not None else {}),
            "data": {"file": str(hkl), "format": "shelx5" if o["hklf"] == 5 else
                     "cif" if Path(hkl).suffix.lower() in (".fcf", ".cif") else "shelx",
                     **({} if o["friedel"] else {"friedel": False}),
                     **({"merge": "shelx"} if o["merge"] else
                        {"merge": False, "absences": False}),
                     **({"batches": "scale"} if o["batches"] else {}),
                     **({} if np.allclose(o["transform"], np.eye(3))
                        else {"transform": o["transform"]}), **o["data"]},
            "refine": {"scale": o["scale"], "weights": list(o["weights"]), "observed": 2.0,
                       "fix": o["fix"], **({"esds": "laue"} if not o["merge"] or o["hklf"] == 5 or not (
                           o["friedel"] or st.group.centric()) else {}),
                       **({"twin": {"fractions": o["fractions"]}} if o["fractions"] else {}),
                       **({"twin": o["twin"]} if o["twin"] else {}),
                       **({"extinction": o["extinction"]} if o["extinction"] is not None else {}),
                       **({"batches": dict(enumerate(o["batches"], 2))} if o["batches"] else {}),
                       "links": [vars(ln) for ln in o["links"]]}}
    doc["refine"] = refines_full_sites(doc)
    notes = [] if notes is None else notes
    notes += o["notes"]
    if doc["data"].get("omit") and not o["merge"]:
        doc["data"]["omit_equivalents"] = False
    if doc["data"]["format"] == "shelx" and not o["batches"] and Path(hkl).is_file() and len(
            set(read_shelx(hkl, wavelengths="wavelengths" in o["data"]).batch.tolist())) > 1:
        doc["data"]["batches"] = False                  # without BASF the numbers mean nothing
    if doc["data"].get("omit") and Path(hkl).is_file():
        there = Project({**doc, "data": {k: v for k, v in doc["data"].items() if k != "omit"}},
                        Path("."))
        refl = there.reflections()[0]
        gone, kept = [], []
        for h in doc["data"].pop("omit"):
            try:
                there._chosen(refl, [h])
                kept.append(h)
            except ValueError:
                gone.append(" ".join(map(str, h)))
        if kept:
            doc["data"]["omit"] = kept
        if gone:
            notes.append(f"OMIT {', '.join(gone)}: not among the reflections")
    return doc


def unsolved(doc, folder="."):
    """The project's cell, modulation vectors and data without any model or symmetry."""
    q = doc.get("q")
    dim = 3 + (np.atleast_2d(q).shape[0] if q is not None else 0)
    new = {k: doc[k] for k in ("title", "cell", "cell_esd", "q", "waves", "radiation",
                               "wavelength", "data") if k in doc}
    if doc.get("refine", {}).get("twin"):
        new["refine"] = {"twin": doc["refine"]["twin"]}
    new["symmetry"] = [",".join(f"x{i + 1}" for i in range(dim))]
    new["atoms"] = []
    return Project(new, folder)


def other_hand(doc, structure):
    """The project with its structure inverted through the origin."""
    group = structure.group
    if group.centric():
        raise ValueError("the structure has inversion symmetry, so both hands are the same")
    if group.modulated or structure.subsystems or "rigid" in doc or any(
            set(a) & {"anharmonic", "multipole", "shell", "moment"} for a in doc["atoms"]):
        raise ValueError("only structures without modulation, magnetic moments, rigid bodies, "
                         "anharmonic displacements and multipoles can be inverted")
    turned = [Operation(op.R, -op.v % 1.0, op.time) for op in group.operations]
    new = {**doc, "atoms": [{**a, "x": [0.0 - v for v in a["x"]]} for a in doc["atoms"]]}
    if {op.key() for op in turned} != {op.key() for op in group.operations}:
        new["symmetry"] = [",".join(str(op).split(",")[:3]) for op in turned]
    refine = dict(doc.get("refine") or {})
    if refine.get("equations"):
        raise ValueError("the equations are for the hand as it is: take them out first")
    if refine.get("links"):
        refine["links"] = [{**ln, "offset": -ln["offset"]} if ln.get("offset")
                           and ln["target"].endswith((".x", ".y", ".z")) else ln
                           for ln in refine["links"]]
    if refine:
        new["refine"] = refine
    if doc.get("solvent"):
        own = doc["solvent"]
        new["solvent"] = {**own, "inverted": not own.get("inverted", False)}
        if own.get("voids"):
            new["solvent"]["voids"] = [{**v, "x": [round(-c % 1.0, 4) for c in v["x"]]}
                                       for v in own["voids"]]
    return new


def powder_with(doc, phase, model, more=()):
    """The project of a powder after an extraction, with the block `model` for the phase: first
    its scale and the background are refined, then its atoms with the parameters `more`, then
    what else the extraction had free."""
    new = {**doc, "phases": [model if b["name"] == phase else b for b in doc["phases"]],
           "patterns": []}
    for block in doc["patterns"]:
        own = {name: {k: v for k, v in (terms or {}).items() if name != phase or k != "scale"}
               for name, terms in (block.get("phases") or {}).items()}
        new["patterns"].append({**block, "phases": own} if own else block)
    before = (doc.get("refine") or {}).get("free") or []
    before = [n for s in before for n in ([s] if isinstance(s, str) else s)]
    scale = f"{phase}:scale" if len(doc["patterns"]) == 1 else f"*/{phase}:scale"
    level = [n for n in before if re.fullmatch(r"(.*/)?b(\d+|\*|\[0-9\]\*)", n)]
    new["refine"] = {"free": [[scale, *level], [f"{phase}:*.{x}" for x in "xyz"] + list(more),
                              [n for n in before if n not in level] + [f"{phase}:*.Uiso"]]}
    return new


def solved_document(doc, structure, fractions=None, phase=None, pairs=()):
    """The project with the model that structure solution gave, in the named phase of a powder;
    `fractions` of a twin; `pairs` of labels of atoms that share a site."""
    group = structure.group
    model = {"symmetry": [str(op) if group.modulated else ",".join(str(op).split(",")[:3])
                          for op in group.operations],
             "atoms": _updated_atoms(
                 [{"label": a.label, "element": a.element, "x": None, "U": None, "occ": None}
                  for a in structure.atoms], structure.atoms)}
    if phase:
        block = next(b for b in doc["phases"] if b["name"] == phase)
        block = {"name": phase, "cell": block["cell"],
                 **{k: block[k] for k in ("q", "mmax") if k in block}, **model}
        if group.d > 1:
            block["waves"] = group.waves.tolist()
        new = powder_with(doc, phase, block, [f"{phase}:*.[xyz][sc]*"] if any(
            len(a.disp) for a in structure.atoms) else [])
        links = []
        for first, second in pairs:                  # one site, and it is full
            a = next(a for a in structure.atoms if a.label == first)
            for name in a.names:
                if name[0] in "xyzU" or name.startswith("occ") and name != "occ":
                    links.append({"target": f"{phase}:{second}.{name}",
                                  "source": f"{phase}:{first}.{name}",
                                  "factor": -1.0 if name.startswith("occ") else 1.0})
        if links:
            new["refine"]["links"] = links
            new["refine"]["free"][-1].append(f"{phase}:*.occ[sc]*")
        return new
    new = {k: doc[k] for k in ("title", "cell", "cell_esd", "q") if k in doc}
    if group.d > 1:
        new["waves"] = group.waves.tolist()
    new["symmetry"] = model["symmetry"]
    new |= {k: doc[k] for k in ("radiation", "wavelength") if k in doc}
    new["atoms"] = model["atoms"]
    new["data"] = doc["data"]
    strips = [a for a in structure.atoms if a.crenel is not None]
    # an atom that jumps is there all the time, also when it has two places
    new["refine"] = {"fix": ["*.occ"] + [f"{a.label}.delta" for a in strips
                                         if a.crenel[1] in (0.5, 1)]}
    links = []
    for k, a in enumerate(strips):                   # two that take turns on one site
        for b in strips[k + 1:]:
            off = (a.x - b.x + 0.5) % 1 - 0.5
            if (np.linalg.norm(off @ structure.cell.direct) < 0.3 and a.element != b.element
                    and abs(a.crenel[1] + b.crenel[1] - 1) < 0.05
                    and abs((a.crenel[0] - b.crenel[0]) % 1 - 0.5) < 0.05):
                links += [{"target": f"{b.label}.delta", "source": f"{a.label}.delta",
                           "factor": -1.0, "offset": 1.0},
                          {"target": f"{b.label}.t40", "source": f"{a.label}.t40",
                           "offset": 0.5}]
    if links:
        new["refine"]["links"] = links
    if fractions:
        twin = (doc.get("refine") or {}).get("twin") or {}
        new["refine"]["twin"] = {**twin, "fractions": _rounded(fractions)}
    return new


def subgroup_document(doc, before, after, supercell, phase=None, vectors=(), indices=None):
    """The project with the structure `before` (in the named phase of a powder) replaced by a
    magnetic or distorted one from representation analysis, in a cell with the axes `supercell`
    (rows) of the former; returns it and what was left out. `vectors` are the propagation vectors,
    which the satellite indices of single-crystal data, if there are any, count; or `indices` makes
    the matrix for the data from the one that they have."""
    r, notes = _rounded, []
    group = after.group
    more = len(after.atoms) - len(before.atoms)
    same = not more and group.commensurate == before.group.commensurate
    why = "because there are more independent atoms than before" if more > 0 else \
        "because the independent atoms are others now"
    names = {b.label: a.label for b, a in zip(before.atoms, after.atoms)}
    volume = abs(np.linalg.det(supercell))
    new = {"cell": r(after.cell.parameters)}
    if group.modulated:
        new["q"] = [r(q) for q in after.q] if group.d > 1 else r(after.q)
    if group.d > 1:
        new["waves"] = group.waves.tolist()
    if group.commensurate:
        new["commensurate"] = {"t0": r(group.t0)[0] if group.d == 1 else r(group.t0)}
    new["symmetry"] = [str(op) if group.modulated else ",".join(
        [*str(op).replace("x1", "x").replace("x2", "y").replace("x3", "z").split(",")[:3],
         *([f"{op.time:+d}"] if after.magnetic else [])]) for op in group.operations]
    new["atoms"] = _updated_atoms(
        [{"label": a.label, "element": a.element, "x": None, "U": None, "occ": None,
          **({"ion": a.ion, "g": a.g} if a.magnetic else {}),
          **({} if a.nuclear else {"nuclear": False}),
          **({"moment": None} if a.magnetic and (a.moment.any() or not group.modulated)
             else {}),
          **({"dispersion": list(a.dispersion)} if a.dispersion else {})} for a in after.atoms],
        after.atoms)

    def carry(old, keys):
        for key in keys:
            if old.get(key) and same:
                new[key] = relabelled(old[key], names)
            elif old.get(key):
                notes.append(f"'{key}', {why}")
        if old.get("tables"):
            notes.append("'tables', whose symmetry codes counted the operations of the other group")
    if phase is not None:
        phases, patterns = [], []
        orders = max(int(abs(group.harmonics(max(len(a.moment_mod), len(a.disp)))).max(initial=0))
                     for a in after.atoms) + (not after.magnetic)
        for block in doc["phases"]:
            if block["name"] == phase:
                carry(block, ("riding", "restraints", "rigid", "bonds"))
                block = {"name": phase, **new, **({"mmax": orders} if group.modulated and not group.commensurate else {})}
            phases.append(block)
        for block in doc.get("patterns") or []:
            if block.get("crystal") == phase:
                data = _subgroup_data({**block, "radiation": "neutron"}, after, supercell, vectors, indices)
                if data is None:
                    notes.append(f"the crystal {block.get('name', '')}: its reflections need other indices")
                    continue
                own = dict(block.get("refine") or {})
                _smaller_scale(own, volume)
                if volume > 1.5 and own.pop("twin", None):
                    notes.append(f"'twin' of {block.get('name', '')}, whose laws are for the smaller cell")
                patterns.append({**block, "data": data, "refine": own})
                continue
            own = (block.get("phases") or {}).get(phase)
            if own and not np.array_equal(supercell, np.eye(3)):
                own = dict(own)
                for key in {"scale", "extinction"} & {k for k in own if own[k]}:
                    own[key] = float(own[key] / volume**2)     # both multiply |F|^2
                if own.get("axis"):
                    own["axis"] = [int(v) for v in np.round(supercell @ own["axis"])]
                block = {**block, "phases": {**block["phases"], phase: own}}
            patterns.append(block)
        return {**doc, "phases": phases, "patterns": patterns}, notes
    carry(doc, ("riding", "restraints", "rigid", "bonds"))
    if doc.get("solvent"):
        notes.append("'solvent', which was found for the other cell and symmetry")
    new = {**({"title": doc["title"]} if "title" in doc else {}), **new,
           "radiation": after.radiation}
    for key in ("wavelength", "grid"):
        if key in doc:
            new[key] = doc[key]
    if not doc.get("data"):
        return new, notes
    data = _subgroup_data(doc, after, supercell, vectors, indices)
    if not data:
        notes.append("'data' and 'refine': the reflections need other indices"
                     + " or neutrons" * after.magnetic)
        return new, notes
    new["data"] = data
    settings = {k: v for k, v in (doc.get("refine") or {}).items()
                if same or k not in {"fix", "free", *TIES}}
    for key in {"fix", "free", "links", "equations", "bounds"} & set(settings):
        settings[key] = relabelled(settings[key], names)
    _smaller_scale(settings, volume)
    if volume > 1.5 and settings.pop("twin", None):
        notes.append("'twin', whose laws are for the smaller cell")
    if not same and {"fix", "free", *TIES} & set(doc.get("refine") or {}):
        notes.append(f"'fix', 'free', 'links' and 'equations', {why}")
    if settings:
        new["refine"] = settings
    if "cell_esd" in doc and volume < 1.5:
        new["cell_esd"] = doc["cell_esd"]
    return new, notes


def _smaller_scale(settings, volume):
    """The scale and the extinction of a crystal for a cell that is so many times larger."""
    if 0.9 < volume < 1.1:
        return
    for key, power in ("scale", 1), ("extinction", 2):           # of |F|, of |F|^2
        if settings.get(key) and (key == "scale" or        # the other model has the volume
                                  settings.get("extinction_model", "shelx") == "shelx"):
            settings[key] = float(settings[key] / volume**power)


def _subgroup_data(doc, after, supercell, vectors, indices=None):
    """The data block with the indices of the new cell; None if they are not to be had."""
    data, group = doc["data"], after.group
    kind = str(data.get("format", "shelx"))
    d = len(kind) - 3 if kind in FREE else 0
    if after.magnetic and doc.get("radiation") != "neutron" or kind.endswith("5"):
        return None
    K = np.reshape(vectors, (-1, 3)).astype(float)
    if indices is not None:
        T = np.asarray(data.get("transform", np.eye(3)), float)
        if T.shape != (3 + d, 3) or d > 1:
            return None
        T = indices(T)
        return {**data, "transform": [_rounded(row) for row in T]}
    if group.modulated:
        same = d == 0 or d == len(K) == group.d and np.allclose(group.vectors, K, atol=1e-6)
        return data if same else None
    if d not in (0, len(K)) or d and "transform" in data:
        return None
    M = np.asarray(supercell, float)
    if d == 0 and np.array_equal(M, np.eye(3)):
        return data
    # h a* + m k in the axes of the supercell
    T = np.vstack([np.eye(3), K[:d]]) @ M.T
    if "transform" in data:
        T = np.asarray(data["transform"], float) @ T
    return {**data, "transform": [_rounded(row) for row in T]}


def number(value, esd):
    """CIF notation, 0.1670(2), by the rule of 19."""
    if not esd or not np.isfinite(esd):
        return f"{value:.6g}"
    digits = max(0, -int(np.floor(np.log10(esd))))
    if digits and esd * 10**digits < 1.95:
        digits += 1
    k = round(esd * 10**digits)
    return f"{value:.{digits}f}({k})" if digits else f"{round(value)}({round(esd)})"


def write_cif(path, structure, result, title="refinement", cell_esd=None, geometry=None,
              difference=None):
    """Core CIF with msCIF modulation loops and magCIF moments, for a single crystal.

    `geometry` (a `Geometry`) adds the bonds and angles, `difference` the (lowest, highest, rms)
    of the difference density.
    """
    esds = {**{k: v for k, v in result.esds.items() if k not in structure.ridden},
            **dict(zip(CELL, cell_esd or ()))}
    _write_cif(path, structure, result.values, esds, title, [
        ("_refine_ls_R_factor_gt", f"{result.R1:.4f}"),
        ("_refine_ls_wR_factor_ref", f"{result.wR2:.4f}"),
        ("_refine_ls_goodness_of_fit_ref", f"{result.goof:.3f}"),
        ("_refine_ls_number_reflns", result.n_data),
        ("_refine_ls_number_parameters", result.n_parameters),
        ("_refine_ls_number_restraints", result.n_restraints),
        ("_refine_ls_shift/su_max", f"{result.max_shift:.4f}"),
        *_density_items(difference)], geometry)


def _density_items(difference):
    return [(f"_refine_diff_density_{name}", f"{v:.3f}")
            for name, v in zip(("min", "max", "rms"), difference or ())]


def of_phase(phase, result):
    """The values and esds of the parameters of one phase of a powder, by their short names."""
    start = phase.name + ":"
    values, esds = ({k[len(start):]: v for k, v in d.items() if k.startswith(start)}
                    for d in (result.values, result.esds))
    return values, {k: v for k, v in esds.items() if k not in phase.structure.ridden}


def write_powder_cif(path, phase, result, title="refinement", geometry=None):
    """The same for one phase of a powder refinement, with the esds of the cell."""
    values, esds = of_phase(phase, result)
    _write_cif(path, phase.structure, values, esds, f"{title}_{phase.name}", [
        ("_pd_proc_ls_prof_R_factor", f"{result.Rp:.4f}"),
        ("_pd_proc_ls_prof_wR_factor", f"{result.Rwp:.4f}"),
        ("_pd_proc_ls_prof_wR_expected", f"{result.Rexp:.4f}"),
        ("_refine_ls_goodness_of_fit_all", f"{result.goof:.3f}"),
        ("_refine_ls_number_parameters", result.n_parameters),
        ("_refine_ls_number_restraints", result.n_restraints),
        ("_refine_ls_shift/su_max", f"{result.max_shift:.4f}")], geometry)


def _write_cif(path, structure, v, e, title, items, geometry=None):
    lines = [f"data_{''.join(c if c.isalnum() else '_' for c in title)}",
             *cif_lines(structure, v, e, items, geometry.cif_loops() if geometry else ()),
             *(geometry.cif_text() if geometry else ())]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cif_lines(structure, v, e, items=(), loops=(), beam=True):
    """What a CIF says of a structure, whose parameters have the values v and the esds e, with
    more items [(name, value)] and loops [(names, rows)]; beam=False leaves the radiation out."""
    out = []

    def item(name, value):
        out.append(f"{name:<42s} {value}")

    def loop(names, rows):
        if rows:
            out.extend(["", "loop_", *names, *("  ".join(map(str, r)) for r in rows)])

    def n(label, par):
        return number(v[f"{label}.{par}"], e.get(f"{label}.{par}", 0))
    for name, par, value in zip(("length_a", "length_b", "length_c", "angle_alpha",
                                 "angle_beta", "angle_gamma"), CELL, structure.cell.parameters):
        item(f"_cell_{name}", number(value, e[par]) if e.get(par) else value)
    item("_cell_volume", f"{structure.cell.volume:.3f}")
    if structure.wavelength and beam:
        item("_diffrn_radiation_wavelength", structure.wavelength)
    if beam and (structure.radiation != "xray" or structure.magnetic):
        item("_diffrn_radiation_probe", "neutron" if structure.magnetic else structure.radiation)
    for name, value in items:
        item(name, value)
    mag, mod = structure.magnetic, structure.group.modulated
    if mod:
        group = structure.group
        item("_cell_modulation_dimension", group.d)
        loop(["_cell_wave_vector_seq_id", *(f"_cell_wave_vector_{c}" for c in XYZ)],
             [[j + 1, *(number(t, e.get(name, 0)) for t, name in
                        zip(group.vectors[j], group.q_names[3 * j:]))] for j in range(group.d)])
        if structure.group.commensurate:
            for j, t in enumerate(np.atleast_1d(structure.group.t0), 1):
                item(f"_cell_commen_t_section_{j}", f"{t:.6g}")
            for i, row in enumerate(structure.group.supercell, 1):
                for j, value in enumerate(row, 1):
                    item(f"_cell_commen_supercell_matrix_{i}_{j}", int(value))
    if structure.subsystems:
        item("_cell_subsystems_number", len(structure.subsystems))
        loop(["_cell_subsystem_code", *(f"_cell_subsystem_matrix_W_{i}_{j}"
                                        for i in range(1, 4 + structure.group.d)
                                        for j in range(1, 4 + structure.group.d))],
             [[k, *W.ravel()] for k, W in enumerate(structure.subsystems, 1)])
    ops, quote = [], "" if mag and not mod else "'"      # pyMagCalc's reader stops at the quotes
    for k, op in enumerate(structure.group.operations, 1):
        parts = str(op).split(",")
        if not mod:
            parts = [p.replace("x1", "x").replace("x2", "y").replace("x3", "z")
                     for p in parts[:3]] + parts[4:]
        ops.append([k, quote + ",".join(parts if mag else parts[:-1]) + quote])
    loop({(False, False): ["_space_group_symop_id", "_space_group_symop_operation_xyz"],
          (False, True): ["_space_group_symop_ssg_id",
                          "_space_group_symop_ssg_operation_algebraic"],
          (True, False): ["_space_group_symop_magn_operation.id",
                          "_space_group_symop_magn_operation.xyz"],
          (True, True): ["_space_group_symop_magn_ssg_operation.id",
                         "_space_group_symop_magn_ssg_operation.algebraic"]}[mag, mod], ops)
    atoms = structure.atoms
    letters = wyckoff_letters(structure)
    riding = {atoms[i].label for r in structure.riders if r.shape for i in r.hydrogens}
    loop(["_atom_site_label", "_atom_site_type_symbol", *(f"_atom_site_fract_{c}" for c in XYZ),
          "_atom_site_U_iso_or_equiv", "_atom_site_adp_type", "_atom_site_occupancy",
          *(["_atom_site_disorder_group"] if any(a.part for a in atoms) else []),
          *(["_atom_site_Wyckoff_symbol"] if any(letters) else []),
          *(["_atom_site_subsystem_code"] if structure.subsystems else []),
          *(["_atom_site_calc_flag", "_atom_site_refinement_flags_posn"] if riding else [])],
         [[a.label, a.element, *(n(a.label, c) for c in XYZ),
           n(a.label, "Uiso") if a.isotropic else f"{equivalent_u(a.U, structure.frame(a).cell):.5f}",
           "Uiso" if a.isotropic else "Uani", n(a.label, "occ"),
           *([a.part or "."] if any(b.part for b in atoms) else []),
           *([letter or "?"] if any(letters) else []),
           *([a.subsystem] if structure.subsystems else []),
           *(["calc", "R"] if a.label in riding else ["d", "."] if riding else [])]
          for a, letter in zip(atoms, letters)])
    loop(["_atom_site_aniso_label", *(f"_atom_site_aniso_{u.replace('U', 'U_')}" for u in U_NAMES)],
         [[a.label, *(n(a.label, u) for u in U_NAMES)] for a in atoms if not a.isotropic])
    for k, (letter, order) in enumerate(LETTERS.items()):
        # the dictionary ends at D; the values in it are not multiplied by 10^n
        head = f"_atom_site_anharm_GC_{letter}" if order < 5 else f"_aperiodic_anharm_GC_{letter}"
        names = NAMES[LENGTHS[k]:LENGTHS[k + 1]]
        loop([f"{head}_label", *(f"{head}_{c[1:]}" for c in names)],
             [[a.label, *(number(v[f"{a.label}.{c}"] / 10**order,
                                 e.get(f"{a.label}.{c}", 0) / 10**order) for c in names)]
              for a in atoms if len(a.anharmonic) > LENGTHS[k]])
    loop([f"_aperiodic_shell_{k}" for k in ("label", "atoms", "radius", "lmax")],
         [[a.label, f"{a.shell.atoms:g}", n(a.label, "radius"), a.shell.lmax] for a in atoms
          if a.shell])
    loop([f"_aperiodic_shell_K_{k}" for k in ("label", "name", "value")],
         [[a.label, name[1:], n(a.label, name)] for a in atoms if a.shell
          for name, K in zip(a.shell.names[1:], a.shell.K) if K])
    # its own tags: the dictionary for charge densities has other conventions for the axes
    loop(["_aperiodic_multipole_label", "_aperiodic_multipole_symmetry",
          *(f"_aperiodic_multipole_axes_{k}" for k in (1, 2))],
         [[a.label, a.multipole.symmetry, *(
             f"'{k}: {t if isinstance(t, str) else ' '.join(map(str, t))}'"
             for k, t in (a.multipole.axes or {}).items())] for a in atoms
          if a.multipole and len(a.multipole.P) > 1])
    loop([f"_aperiodic_multipole_parameter_{k}" for k in ("label", "name", "value")],
         [[a.label, name, n(a.label, name)] for a in atoms if a.multipole
          for name in a.multipole.names])
    if mod:
        orders = max((len(h) for a in atoms
                      for h in (a.disp, a.U_mod, a.occ_mod, a.moment_mod)), default=0)
        loop(["_atom_site_Fourier_wave_vector_seq_id",
              *(f"_atom_site_Fourier_wave_vector_q{j + 1}_coeff" for j in range(group.d))],
             [[k, *wave] for k, wave in enumerate(group.harmonics(orders).tolist(), 1)])

        def waves(attribute, axes):
            rows = []
            for a in atoms:
                if a.legendre and attribute in LEGENDRE:
                    continue
                for k in range(len(getattr(a, attribute))):
                    for axis in axes:
                        base = f"{axis}{{}}{k + 1}"
                        rows.append([a.label, *([axis] if axes != ("occ",) else []), k + 1,
                                     n(a.label, base.format("c")), n(a.label, base.format("s"))])
            return rows
        for attribute, axes, cat, axis_tag in (
                ("disp", XYZ, "displace", "axis"), ("occ_mod", ("occ",), "occ", None),
                ("U_mod", U_NAMES, "U", "tens_elem")):
            head = f"_atom_site_{cat}_Fourier"
            loop([f"{head}_atom_site_label", *([f"{head}_{axis_tag}"] if axis_tag else []),
                  f"{head}_wave_vector_seq_id", f"{head}_param_cos", f"{head}_param_sin"],
                 waves(attribute, axes))
        for attribute, axes, head, axis_tag in (
                ("disp", XYZ, "_atom_site_displace_Legendre", "axis"),
                ("U_mod", U_NAMES, "_atom_site_U_Legendre", "tens_elem")):
            loop([f"{head}_atom_site_label", f"{head}_{axis_tag}", f"{head}_param_order",
                  f"{head}_param_coeff"],
                 [[a.label, c, k, n(a.label, f"{c}p{k}")] for a in atoms
                  if a.legendre and len(a.edges) == 1 for k in range(1, 2 * len(getattr(a, attribute)) + 1) for c in axes])
        loop(["_atom_site_occ_special_func_atom_site_label",
              "_atom_site_occ_special_func_crenel_c", "_atom_site_occ_special_func_crenel_w"],
             [[a.label, n(a.label, "x40"), n(a.label, "delta")] for a in atoms
              if a.crenel is not None and group.d == 1])
        # the dictionary has no crenel of several modulation vectors
        strips = [(a, j, row, f"_{j + 1}" if j else "") for a in atoms if group.d > 1
                  and a.crenel is not None for j, row in enumerate(a.strips.tolist())]
        loop([f"_aperiodic_crenel_{k}" for k in
              ("label", "strip", *(f"n{j + 1}" for j in range(group.d)), "c", "w")],
             [[a.label, j + 1, *row, n(a.label, "x40" + end), n(a.label, "delta" + end)]
              for a, j, row, end in strips])
        loop([f"_aperiodic_Legendre_{k}" for k in ("label", "strip", "parameter", "order", "coeff")],
             [[a.label, j + 1, c, k, n(a.label, f"{c}p{k}{end}")] for a, j, _, end in strips
              if a.legendre and len(a.edges) > 1
              for values, axes in ((a.disp, XYZ), (a.U_mod, U_NAMES))
              for k in range(1, 2 * len(values) // len(a.edges) + 1) for c in axes])
    if mag:
        loop(["_atom_site_moment.label", *(f"_atom_site_moment.crystalaxis_{c}" for c in XYZ)],
             [[a.label, *(n(a.label, f"m{c}") for c in XYZ)] for a in atoms if a.magnetic])
        loop([f"_aperiodic_magnetic_{k}" for k in ("label", "ion", "g")],
             [[a.label, a.ion, f"{a.g:.6g}"] for a in atoms if a.magnetic])
        rows = [[a.label, c, k + 1, n(a.label, f"m{c}c{k + 1}"), n(a.label, f"m{c}s{k + 1}")]
                for a in atoms for k in range(len(a.moment_mod)) for c in XYZ]
        head = "_atom_site_moment_Fourier"
        loop([f"{head}.atom_site_label", f"{head}.axis", f"{head}.wave_vector_seq_id",
              f"{head}_param.cos", f"{head}_param.sin"], rows)
    for names, rows in loops:
        loop(names, rows)
    return out

