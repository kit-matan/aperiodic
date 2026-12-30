"""What an archive wants to know of a crystal's refinement beyond the structure: how complete the
data are, every R factor, the weights, extinction, the hand, and the files to do it again."""
from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import numpy as np

from .data import generate
from .friedel import by_quotients
from .refine import EXTINCTION

FULL = 0.6                               # sin(theta)/lambda up to which data should be complete


# How much was measured ---------------------------------------------------------------------
def _sets(group, H):
    """The numbers of different reflections by the Laue class and by that of the crystal."""
    H = np.rint(H).astype(np.int64)
    return [len(np.unique(group.representative(H, laue), axis=0)) if len(H) else 0
            for laue in (True, False)]


def coverage(structure, raw):
    """[(item, value)] of all measured reflections `raw`, absences taken out."""
    st, group = structure, structure.group
    parts = raw.components                               # of a twin what its first domain has
    H = raw.H if parts is None else parts.H[parts.domain == 1]
    if H.dtype.kind == "f" and not np.allclose(H, np.rint(H), atol=1e-3):
        return []
    H = H[~st.absent(H)]
    if not len(H):
        return []
    items = [("_diffrn_reflns_number", len(H) if parts is None else len(raw))]
    for name, column in zip("hkl", np.rint(H[:, :3]).astype(int).T):
        items += [(f"_diffrn_reflns_limit_{name}_{end}", int(getattr(column, end)()))
                  for end in ("min", "max")]
    if group.modulated or group.commensurate or st.subsystems:
        return items
    stol = st.cell.stol(group.scattering(H))
    wave = st.wavelength
    if wave and raw.wavelength is None:
        def theta(s):
            return float(np.degrees(np.arcsin(min(s * wave, 1))))
        items += [("_diffrn_reflns_theta_min", f"{theta(stol.min()):.3f}"),
                  ("_diffrn_reflns_theta_max", f"{theta(stol.max()):.3f}"),
                  ("_diffrn_reflns_theta_full", f"{theta(min(FULL, stol.max())):.3f}")]
    friedel = []
    for end, most in ("max", stol.max()), ("full", min(FULL, stol.max())):
        most *= 1 + 1e-9
        there = _sets(group, H[stol <= most])
        # one of every set by the Laue class, and its opposite: all that the class can tell apart
        every = np.asarray(generate(st, most))
        full = _sets(group, np.vstack([every, -every]))
        shares = [min(n / max(m, 1), 1) for n, m in zip(there, full)]
        items += [(f"_diffrn_measured_fraction_theta_{end}", f"{shares[0]:.3f}"),
                  (f"_diffrn_reflns_Laue_measured_fraction_{end}", f"{shares[0]:.3f}"),
                  (f"_diffrn_reflns_point_group_measured_fraction_{end}", f"{shares[1]:.3f}")]
        if end == "max":
            friedel.append(("_reflns_Friedel_coverage",
                            f"{(there[1] - there[0]) / max(there[0], 1):.3f}"))
        if full[1] > full[0]:
            friedel.append((f"_reflns_Friedel_fraction_{end}",
                            f"{(there[1] - there[0]) / (full[1] - full[0]):.3f}"))
    return items + friedel


def measured(project):
    """Every reflection of the file, without averaging; None where that cannot be told."""
    from .project import Project
    if project.sets or project.experiment:
        return None
    doc = deepcopy(project.doc)
    doc["data"]["merge"] = False
    return Project(doc, project.folder, project.structure).reflections()[0]


def averaging(project, stats):
    """The items on equivalents, and what was done with them in words."""
    how = project.doc["data"].get("merge", True)
    if not stats.get("unique"):
        return [("_reflns_special_details", "Equivalent reflections were not averaged.")]
    laue = project.doc["data"].get("friedel", True)
    text = "Equivalent reflections were averaged, Friedel opposites " + (
        "included" if laue else "apart") + ", with weights " + {
            "shelx": "I/sigma^2, or 3/sigma where I < 3 sigma", "plain": "that are all equal"}.get(
                how, "1/sigma^2") + "."
    return [("_diffrn_reflns_av_R_equivalents", f"{stats['R_int']:.4f}"),
            ("_reflns_special_details", text)]


# How it was refined ------------------------------------------------------------------------
def weighting(r):
    """w as a formula in the markup of a CIF, or None if it is 1/sigma^2."""
    a, b, *more = r.weights
    c, d, e, f = [*more, *(0.0, 0.0, 0.0, 1 / 3)[len(more):]]
    if not any((a, b, c, d, e)):
        return None
    terms = [r"\s^2^(Fo^2^)"] + [f"({a:.4f}P)^2^"] * bool(a) + [f"{b:.4f}P"] * bool(b) \
        + [f"{d:.4f}"] * bool(d) + [rf"{e:.4f}sin\q"] * bool(e)
    top = "1" if not c else rf"exp[{c:.4f}(sin\q/\l)^2^]" if c > 0 else \
        rf"{{1-exp[{c:.4f}(sin\q/\l)^2^]}}"
    P = "Fo^2^" if r.weights_on != "mean" else "(Fo^2^+2Fc^2^)/3" if abs(f - 1 / 3) < 1e-6 else \
        f"{f:.4f}Fo^2^+{1 - f:.4f}Fc^2^"
    return f"w={top}/[{'+'.join(terms)}]" + (f" where P={P}" if a or b else "")


def scale(r):
    """The scale of every intensity over the absolute one, which the formula of the weights and the
    list of reflections go by."""
    out = np.full(len(r.data), r.extra["scale"] ** 2)
    for name, rows in (r.batches or {}).items():
        out[rows] *= r.extra[name]
    return out


def extinction(r, result):
    from .project import number
    if "extinction" not in r.extra:
        return [("_refine_ls_extinction_method", "none")]
    kind = next(k for k, v in EXTINCTION.items() if v is r.weakening)
    value = number(r.extra["extinction"], result.esds.get("extinction", 0))
    if kind == "shelx":
        return [("_refine_ls_extinction_method", "SHELXL's empirical formula"),
                ("_refine_ls_extinction_coef", value),
                ("_refine_ls_extinction_expression",
                 r"Fc^*^=kFc[1+0.001xFc^2^\l^3^/sin(2\q)]^-1/4^")]
    return [("_refine_ls_extinction_method",
             f"Becker & Coppens, Acta Cryst. A30 (1974) 129, {kind}"),
            ("_refine_ls_extinction_coef", value)]


def hand(r, result):
    """Flack's parameter, from the quotients or as the share of the inverted twin."""
    from .project import number
    if r.structure.group.centric() or r.structure.radiation != "xray":
        return []
    q, twin = by_quotients(r), r.twin
    inverted = twin and twin.laws is not None and len(twin.laws) == 1 and np.allclose(
        twin.laws[0], -np.eye(len(twin.laws[0])))
    if inverted and result.esds.get("twin2"):
        return [("_refine_ls_abs_structure_details", "Refined as an inversion twin."),
                ("_refine_ls_abs_structure_Flack", number(r.extra["twin2"], result.esds["twin2"]))]
    if q is None:
        return []
    return [("_refine_ls_abs_structure_details",
             f"Flack x determined using {q.pairs} quotients [(I+)-(I-)]/[(I+)+(I-)] (Parsons, "
             "Flack and Wagner, Acta Cryst. B69 (2013) 249-259)."),
            ("_refine_ls_abs_structure_Flack", number(q.x, q.esd))]


def densities(structure, project):
    """What the form factors are, if they were calculated for this crystal."""
    if not any(a.hirshfeld for a in structure.atoms):
        return []
    text = "The form factors are those of Hirshfeld atoms in the calculated electron density of the molecules"
    if project is not None and project.doc.get("hirshfeld"):
        from .hirshfeld import settings
        s = settings(project.doc["hirshfeld"])
        text += f" (PySCF, {s['method']}/{s['basis']}" + (
            f", in the field of the charges and dipoles of the molecules within {s['surroundings']:g} A)"
            if s["surroundings"] else ", each by itself)")
    return [("_refine_special_details", text + ".")]


def hydrogens(structure, result):
    """constr: all ride or stay where they are, refU: but their U were refined, refall: all were
    refined, or mixed."""
    H = [a.label for a in structure.atoms if a.element in ("H", "D")]
    if not H:
        return []
    held = structure.ridden
    free, own = ([any(f"{a}.{c}" not in held and result.esds.get(f"{a}.{c}") for c in names)
                  for a in H] for names in ("xyz", ("Uiso", "U11")))
    kind = "refall" if all(free) else "mixed" if any(free) else "refU" if any(own) else "constr"
    return [("_refine_ls_hydrogen_treatment", kind)]


def factors(r, result):
    """R factors of all reflections and of the strong ones."""
    d, w = r.data, r._weights(result.Ic)
    strong = d.I > r.observed * d.sigma
    Fo, Fc = (np.sqrt(np.maximum(v, 0)) for v in (d.I, result.Ic))
    wR = np.sqrt((w * (d.I - result.Ic) ** 2)[strong].sum() / (w * d.I**2)[strong].sum())
    return [("_refine_ls_R_factor_all", f"{abs(Fo - Fc).sum() / Fo.sum():.4f}"),
            ("_refine_ls_wR_factor_gt", f"{wR:.4f}"),
            ("_diffrn_reflns_av_unetI/netI", f"{d.sigma.sum() / d.I.sum():.4f}")]


def crystal(structure):
    """F(000) in electrons and the linear absorption, for X-rays."""
    import gemmi

    from .export import contents
    from .scaling import absorption_coefficient
    if structure.radiation != "xray" or structure.group.modulated or structure.subsystems:
        return []
    inside = contents(structure)
    out = [("_exptl_crystal_F_000",
            f"{sum(n * gemmi.Element(k).atomic_number for k, n in inside.items()):.6g}")]
    try:
        mu = absorption_coefficient(inside, structure.cell.volume, structure.wavelength)
    except (ValueError, TypeError):                      # no wavelength, or none in the table
        return out
    return out + [("_exptl_absorpt_coefficient_mu", f"{mu:.3f}")]


def elements(structure):
    """The loop of the elements with f' and f'', or nothing."""
    import gemmi
    if structure.radiation != "xray" or not structure.wavelength:
        return None
    rows, energy = {}, gemmi.hc / structure.wavelength
    for a in structure.atoms:
        own = a.dispersion or gemmi.cromer_liberman(
            z=gemmi.Element(re.match("[A-Za-z]+", a.element).group(0)).atomic_number, energy=energy)
        rows.setdefault(a.element, [a.element, *(f"{v:.4f}" for v in own),
                                    "'given'" if a.dispersion else "'Cromer and Liberman (1981)'"])
    return ["_atom_type_symbol", "_atom_type_scat_dispersion_real",
            "_atom_type_scat_dispersion_imag", "_atom_type_scat_source"], list(rows.values())


def twinning(r, result):
    """The loop of the domains, their shares and their laws."""
    from .project import number
    if not r.twin:
        return None
    shares = [r.extra[f"twin{k + 2}"] for k in range(len(r.twin.fractions))]
    first = result.values.get("twin1", 1 - sum(shares))
    laws = r.twin.laws
    keys = ["_twin_individual_id", "_twin_individual_mass_fraction_refined"]
    rows = [[1, f"{first:.4f}"], *([k + 2, number(v, result.esds.get(f"twin{k + 2}", 0))]
                                   for k, v in enumerate(shares))]
    if laws is not None and all(np.shape(m) == (3, 3) for m in laws):
        keys += [f"_twin_individual_twin_matrix_{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
        rows = [[*row, *(f"{v:g}" for v in np.ravel(m))]
                for row, m in zip(rows, [np.eye(3), *laws])]
    return keys, rows


def solvent(project):
    """(a loop of the voids, a sentence) about a solvent that no atoms describe."""
    block = project.doc.get("solvent")
    if not block:
        return None, None
    text = "The scattering of a disordered solvent was added to that of the atoms, as structure " \
        f"factors from the file {_bare(block['file'])}."
    voids = block.get("voids") or []
    if not voids:
        return None, text
    unit = {"xray": "electrons", "neutron": "fm"}.get(project.structure.radiation, "Angstroms")
    text += " They were found with the method of van der Sluis & Spek (Acta Cryst. A46, 194, " \
        f"1990). The scattering of the voids is given in {unit}."
    keys = [f"_aperiodic_solvent_void_{k}" for k in
            ("id", "fract_x", "fract_y", "fract_z", "number_in_cell", "volume", "scattering")]
    return (keys, [[k, *(f"{c:.4f}" for c in v["x"]), v["alike"], v["volume"], v["scattering"]]
                   for k, v in enumerate(voids, 1)]), text


# The files --------------------------------------------------------------------------------
PROJECT, DATA = "_aperiodic_project_file", "_aperiodic_data_file"
OF_SHELX = {"_shelx_res_file": ".res", "_shelx_hkl_file": ".hkl", "_shelx_fab_file": ".fab",
            "_shelxl_res_file": ".res", "_shelxl_hkl_file": ".hkl",
            "_iucr_refine_instructions_details": ".res",
            "_iucr_refine_reflections_details": ".hkl"}


def _text(path):
    """The text of a file in the form that a CIF can hold, or None."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None
    if "\0" in text or re.search("^;", text, re.M):
        return None
    return text.rstrip("\n")


def files(path, project, notes):
    """The lines of a CIF that hold the project and its measured reflections."""
    out = []
    data = project.doc.get("data") or {}
    sets = project.sets.values() if getattr(project, "sets", None) else [project]
    names = [s.doc["data"]["file"] for s in sets] if data and hasattr(project, "sets") else []
    if project.doc.get("solvent"):
        names.append(project.doc["solvent"]["file"])
    if len({Path(n).name for n in names}) < len(names):
        notes.append("the measured reflections are not in the CIF: two files have the same name")
        names = []
    if project.doc.get("hirshfeld"):
        notes.append("the calculated densities are not in the CIF: after `unpack`, `refine` makes them again")
    text = _text(path)
    if text is None:
        notes.append("the project is not in the CIF: a line of it begins with a semicolon")
        return out
    out += ["", PROJECT, f";{text}", ";"]
    rows = []
    for name in names:
        text = _text(project.folder / name)
        if text is None:
            notes.append(f"{name} is not in the CIF: it is not a plain text")
        else:
            rows += [f"'{Path(name).name}'", f";{text}", ";"]
    return out + (["", "loop_", f"{DATA}_name", f"{DATA}_text", *rows, ""] if rows else [])


def _bare(name):
    """The name of a file without its folder, so that nothing gets outside of the one chosen."""
    return Path(str(name).replace("\\", "/")).name


def unpack(path, folder):
    """Writes the files that a CIF holds into a folder: [their paths]."""
    import yaml
    from gemmi import cif

    from .project import _Dumper
    folder, found = Path(folder), {}

    def keep(name, text):
        name = _bare(name)
        if not re.search(r"\w", name) or name.startswith("."):
            raise ValueError(f"{path}: a file in it has the name '{name}'")
        if name in found:
            stem, end = Path(name).stem, Path(name).suffix
            name = next(n for k in range(2, 10**6) if (n := f"{stem}_{k}{end}") not in found)
        found[name] = text.replace("\r", "").strip("\n") + "\n"

    for block in cif.read(str(path)):
        own = re.sub(r"[^\w.-]", "_", block.name) or "crystal"
        project = block.find_value(PROJECT)
        if project:
            doc = yaml.safe_load(cif.as_string(project))
            if not isinstance(doc, dict):
                raise ValueError(f"{path}: {PROJECT} is not a project")
            data = doc.get("data")
            for one in [*([data] if isinstance(data, dict) else data or []), doc.get("solvent")]:
                if isinstance(one, dict) and "file" in one:
                    one["file"] = _bare(one["file"])
            if isinstance(doc.get("hirshfeld"), dict):
                doc["hirshfeld"].pop("file", None)
            keep(f"{own}.yaml", yaml.dump(doc, Dumper=_Dumper, sort_keys=False,
                                         allow_unicode=True, width=100))
            for name, text in block.find([f"{DATA}_name", f"{DATA}_text"]):
                keep(cif.as_string(name), cif.as_string(text))
        done = set()
        for tag, end in OF_SHELX.items():
            value = block.find_value(tag)
            text = cif.as_string(value) if value and value not in "?." else ""
            if text.strip() and end not in done:
                done.add(end)
                # SHELXL writes a closing bracket for a semicolon that begins a line
                keep(own + end, re.sub(r"^\)", ";", text, flags=re.M))
    if not found:
        raise ValueError(f"{path}: it holds no files of a refinement")
    there = [n for n in found if (folder / n).exists()]
    if there:
        raise ValueError(f"{folder / there[0]} exists already: choose another folder with -o")
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in found.items():
        (folder / name).write_text(text, encoding="utf-8")
    return [folder / name for name in found]
