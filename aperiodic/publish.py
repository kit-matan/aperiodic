"""The whole of a refinement in one CIF: what it found, the measured and calculated points, the
reflections, distances and angles, and what only the user can tell, from files of information.

A powder with several phases or patterns gets a block for the refinement and one for each phase
and each pattern, as the powder dictionary (pdCIF) wants it; they name each other by the
identifiers `_pd_block_id`.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import archive
from .beside import CrystalPattern
from .cell import CELL
from .export import contents, space_group_name
from .geometry import Geometry
from .project import cif_lines, number, of_phase

AMU = 1.66053907          # g/cm^3 for one atomic mass unit per cubic Angstrom

# What to ask for, by the kind of block: (tag, what it means); a tuple of tags is a table
QUESTIONS = {
    "publication": [
        ("_publ_section_title", "title of the paper"),
        (("_publ_author_name", "_publ_author_address"), "one row for each: 'Family, First'"),
        ("_publ_contact_author_name", "whom to ask"),
        ("_publ_contact_author_email", ""),
        ("_publ_section_abstract", ""),
        ("_publ_section_comment", ""),
        ("_publ_section_references", ""),
        ("_journal_name_full", "where it appeared"),
        ("_journal_year", ""),
        ("_journal_volume", ""),
        ("_journal_page_first", ""),
        ("_journal_paper_doi", "")],
    "phase": [
        ("_chemical_name_systematic", ""),
        ("_chemical_name_common", ""),
        ("_chemical_name_mineral", ""),
        ("_chemical_name_structure_type", ""),
        ("_chemical_compound_source", "of a mineral or a commercial powder"),
        ("_chemical_formula_moiety", ""),
        ("_chemical_formula_structural", ""),
        ("_cell_measurement_temperature", "K"),
        (("_geom_bond_atom_site_label_1", "_geom_bond_atom_site_label_2", "_geom_bond_publ_flag"),
         "no: not for the table of a publication; '.' stands for every atom"),
        (("_geom_angle_atom_site_label_1", "_geom_angle_atom_site_label_2",
          "_geom_angle_atom_site_label_3", "_geom_angle_publ_flag"), "the same for angles")],
    "pattern": [
        ("_diffrn_ambient_temperature", "K"),
        ("_diffrn_ambient_pressure", "kPa"),
        ("_diffrn_ambient_environment", "air, He, vacuum.."),
        ("_diffrn_source", "sealed X-ray tube, nuclear reactor, synchrotron.."),
        ("_diffrn_source_type", "beamline, or maker and model"),
        ("_diffrn_source_target", "element of the anode"),
        ("_diffrn_radiation_type", "'Cu K\\a', neutron.."),
        ("_diffrn_radiation_monochromator", ""),
        ("_diffrn_measurement_device_type", "name of the instrument, and where it is"),
        ("_diffrn_detector", ""),
        ("_diffrn_detector_type", ""),
        ("_pd_instr_location", ""),
        ("_pd_instr_geometry", "Bragg-Brentano, Debye-Scherrer.."),
        ("_pd_instr_dist_src/spec", "mm"),
        ("_pd_instr_dist_spec/detc", "mm"),
        ("_pd_meas_scan_method", "step, cont, tof, fixed or disp"),
        ("_pd_meas_step_count_time", "s"),
        ("_pd_meas_datetime_initiated", "2026-12-28"),
        ("_pd_meas_special_details", ""),
        ("_pd_calibration_special_details", ""),
        ("_pd_spec_mounting", "in a vanadium can, a capillary, on a flat plate.."),
        ("_pd_spec_mount_mode", "reflection or transmission"),
        ("_pd_spec_shape", "cylinder, flat_sheet or irregular"),
        ("_pd_spec_size_axial", "mm"),
        ("_pd_spec_size_equat", "mm"),
        ("_pd_spec_size_thick", "mm"),
        ("_pd_spec_preparation", ""),
        ("_pd_char_colour", ""),
        ("_pd_char_particle_morphology", ""),
        ("_pd_prep_conditions", "of the synthesis"),
        ("_pd_prep_temperature", "K"),
        ("_pd_prep_pressure", "kPa"),
        ("_pd_prep_cool_rate", "K/min"),
        ("_pd_proc_info_data_reduction", ""),
        ("_computing_data_collection", ""),
        ("_computing_data_reduction", "")],
    "crystal": [
        ("_diffrn_ambient_temperature", "K"),
        ("_diffrn_ambient_pressure", "kPa"),
        ("_diffrn_source", "sealed X-ray tube, nuclear reactor, synchrotron.."),
        ("_diffrn_radiation_type", "'Mo K\\a', neutron.."),
        ("_diffrn_radiation_monochromator", ""),
        ("_diffrn_measurement_device_type", "name of the instrument, and where it is"),
        ("_diffrn_measurement_method", ""),
        ("_diffrn_detector_type", ""),
        ("_exptl_crystal_colour", ""),
        ("_exptl_crystal_description", "plate, needle, block.."),
        ("_exptl_crystal_size_max", "mm"),
        ("_exptl_crystal_size_mid", "mm"),
        ("_exptl_crystal_size_min", "mm"),
        ("_exptl_absorpt_correction_type", "none, analytical, multi-scan.."),
        ("_exptl_absorpt_correction_T_min", ""),
        ("_exptl_absorpt_correction_T_max", ""),
        ("_exptl_absorpt_process_details", "the program"),
        ("_computing_data_collection", ""),
        ("_computing_cell_refinement", ""),
        ("_computing_data_reduction", ""),
        ("_computing_structure_solution", ""),
        ("_atom_sites_solution_primary", "dual, direct, heavy, difmap, geom.."),
        ("_atom_sites_solution_hydrogens", "geom, difmap or mixed"),
        ("_refine_special_details", "")]}


def questionnaire(phases=(), patterns=(), crystal=False):
    """An empty file of information, to be filled in: a CIF whose values are all '?'."""
    blocks = [("publication", None)] + ([("phase", None), ("crystal", None)] if crystal else [
        *(("phase", n) for n in phases), *(("pattern", n) for n in patterns)])
    out = ["# Information for `aperiodic publish`. Replace the question marks that you can answer;",
           "# text with blanks in quotes, longer text between lines that start with a semicolon.",
           "# data_phase and data_pattern without a name are for all phases and patterns; more",
           "# items of the CIF dictionaries may be added."]
    for kind, name in blocks:
        out += ["", f"data_{kind}" + (f"_{name}" if name else "")]
        for tag, meaning in QUESTIONS[kind]:
            if isinstance(tag, tuple):
                out += ["loop_" + (f"                                     # {meaning}" if meaning
                                   else ""), *tag, " ".join("?" * len(tag))]
            else:
                out.append(f"{tag:<40s} ?" + (f"        # {meaning}" if meaning else ""))
    return "\n".join(out) + "\n"


class Information:
    """What files of information say. A later file overrules an earlier one, and a block with a
    name that for all."""

    def __init__(self, paths=()):
        from gemmi import cif
        self.blocks = []
        for path in paths:
            try:                            # as text: the ends of lines of Windows go
                blocks = list(cif.read_string(Path(path).read_text(encoding="utf-8")))
            except (ValueError, RuntimeError) as e:
                raise ValueError(f"{path}: {e}") from None
            for block in blocks:
                kind, _, name = block.name.partition("_")
                if kind.lower() not in QUESTIONS:
                    raise ValueError(f"{path}: data_{block.name}: the blocks are data_publication, "
                                     "data_phase, data_pattern and data_crystal, the middle two "
                                     "also with a name, data_phase_NaCl")
                self.blocks.append((kind.lower(), name or None, block))

    def names(self, kind):
        return {name for k, name, _ in self.blocks if k == kind and name}

    def about(self, kind, name=None):
        """{tags: rows} of raw values; an item without a table has one row."""
        out = {}
        for wanted in (None, name) if name else (None,):
            for k, n, block in self.blocks:
                if k != kind or n != wanted:
                    continue
                for item in block:
                    if item.pair is not None:
                        tags, rows = (item.pair[0],), [[item.pair[1]]]
                    elif item.loop is not None:
                        tags, w = tuple(item.loop.tags), item.loop.width()
                        rows = [item.loop.values[j:j + w]
                                for j in range(0, len(item.loop.values), w)]
                    else:
                        continue
                    rows = [row for row in rows if any(v != "?" for v in row)]
                    if rows:
                        low = {t.lower() for t in tags}
                        out = {t: v for t, v in out.items() if not low & {x.lower() for x in t}}
                        out[tags] = rows
        return out


def _value(about, *tags):
    from gemmi import cif
    for tag in tags:
        for names, rows in about.items():
            if tag in names:
                value = cif.as_string(rows[0][names.index(tag)])
                if value:
                    return value
    return None


def _flags(about):
    """The function that says yes or no for the labels of a bond or an angle; it takes the rows
    that tell it out of `about`."""
    from gemmi import cif
    rules = []
    for head, n in (("_geom_bond", 2), ("_geom_angle", 3)):
        wanted = [f"{head}_atom_site_label_{k + 1}" for k in range(n)] + [f"{head}_publ_flag"]
        for tags in [t for t in about if set(t) & set(wanted)]:
            if set(tags) != set(wanted):
                raise ValueError(f"information: a table of {head[1:]} has {', '.join(wanted)}")
            for row in about.pop(tags):
                *labels, flag = (cif.as_string(row[tags.index(t)]) if row[tags.index(t)] != "."
                                 else "." for t in wanted)
                if flag.lower() not in ("y", "yes", "n", "no"):
                    raise ValueError(f"information: {head}_publ_flag is yes or no, not {flag}")
                rules.append((tuple(labels), "yes" if flag[0].lower() == "y" else "no"))

    def flag(*labels):
        said, ways = "yes", (labels, labels[::-1])
        for rule, answer in rules:
            if len(rule) == len(labels) and any(
                    all(a in (".", b) for a, b in zip(rule, way)) for way in ways):
                said = answer
        return said
    return flag


class Block:
    def __init__(self, name):
        self.name = re.sub(r"[^A-Za-z0-9_.+-]", "_", name)[:70]
        self.lines, self.overruled = [], []

    def item(self, tag, value):
        from gemmi import cif
        if value is None or value == "":
            return
        value = cif.quote(value) if isinstance(value, str) and value != "?" else str(value)
        self.lines.append(f"{tag}\n{value}" if value.startswith(";") else f"{tag:<42s} {value}")

    def loop(self, tags, rows):
        if len(rows):
            self.lines += ["", "loop_", *tags, *(" ".join(map(str, row)) for row in rows), ""]

    def add(self, about):
        """What the user said, but not where the refinement knows it itself."""
        for tags, rows in about.items():
            known = {t.lower() for t in self.tags()}
            if known & {t.lower() for t in tags}:
                self.overruled += [t for t in tags if t.lower() in known]
                continue
            text = ["\n".join(row) if any(v.startswith(";") for v in row) else " ".join(row)
                    for row in rows]
            if len(tags) > 1 or len(rows) > 1:
                self.lines += ["", "loop_", *tags, *text, ""]
            else:
                self.lines.append(f"{tags[0]}\n{text[0]}" if text[0].startswith(";")
                                  else f"{tags[0]:<42s} {text[0]}")

    def tags(self):
        """The names there are so far; none inside of a text."""
        inside, out = False, []
        for line in "\n".join(self.lines).split("\n"):
            if line.startswith(";"):
                inside = not inside
            elif not inside and line.startswith("_"):
                out.append(line.split()[0])
        return out

    def __str__(self):
        text = "\n".join(self.lines)
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")
        return f"data_{self.name}\n{text.strip()}\n"


# Parts -------------------------------------------------------------------------------------
def _program():
    from . import __version__
    return f"Aperiodic {__version__}"


def _composition(block, structure, mass=None):
    """Formula, Z, density, and the names of the space group."""
    if structure.group.modulated or structure.group.commensurate or structure.subsystems:
        return
    inside = {k: v for k, v in contents(structure).items() if v > 1e-6}
    if inside:
        # Z is the largest number that leaves whole ones, if the sites are full; else that of
        # the operations over the smallest multiplicity
        whole = np.array(list(inside.values()))
        Z = 1
        if abs(whole - whole.round()).max() < 1e-3:
            Z = int(np.gcd.reduce(whole.round().astype(int)))
        else:
            Z = int(np.gcd.reduce([structure.multiplicity(i) for i in range(len(structure.atoms))]))
        block.item("_chemical_formula_sum", " ".join(
            k + ("" if abs(v / Z - 1) < 1e-3 else f"{v / Z:.4g}") for k, v in inside.items()))
        block.item("_cell_formula_units_Z", Z)
        if mass:
            block.item("_chemical_formula_weight", f"{mass / Z:.2f}")
            block.item("_exptl_crystal_density_diffrn",
                       f"{mass * AMU / structure.cell.volume:.4f}")
    if structure.magnetic:
        return
    import gemmi
    name, choice = space_group_name(structure.group.operations)
    if name:
        found = gemmi.find_spacegroup_by_name(name + (f":{choice}" if choice else ""))
        block.item("_space_group_name_H-M_alt", name + (f" :{choice}" if choice else ""))
        if found is not None:
            block.item("_space_group_name_Hall", found.hall)
            block.item("_space_group_IT_number", found.number)
            block.item("_space_group_crystal_system", found.crystal_system_str())


def _phase(block, r, ph, result, about, tolerance):
    values, esds = of_phase(ph, result)
    flag = _flags(about)
    block.item("_pd_phase_name", ph.name)
    if ph.stacked:
        block.item("_pd_proc_ls_special_details", "a stack of layers with faults, of which this "
                   "is the cell; the reflections listed are the maxima along its rods")
        c = ph.structure.cell.parameters
        for name, par, value in zip(("length_a", "length_b", "length_c", "angle_alpha",
                                     "angle_beta", "angle_gamma"), CELL, c):
            block.item(f"_cell_{name}", number(value, esds.get(par, 0)))
        return
    _composition(block, ph.structure, None if ph.lebail else ph.mass())
    if ph.lebail:                                    # its atoms, if it has any, were not used
        import copy
        structure = copy.copy(ph.structure)
        structure.atoms, structure.riders = [], []
        block.item("_pd_proc_ls_special_details", "Le Bail extraction: no atoms were refined")
        block.lines += cif_lines(structure, values, esds, beam=False)
        return
    geometry = Geometry.of(r, ph)
    block.lines += cif_lines(ph.structure, values, esds, (), geometry.cif_loops(tolerance, flag),
                             beam=False) + geometry.cif_text()


def _position(pat):
    """(tag of the abscissa, digits)"""
    if pat.signed:
        return "_aperiodic_pairs_distance", 5
    return ("_pd_meas_time_of_flight", 3) if hasattr(pat, "difC") or pat.unit == "us" else (
        "_pd_meas_2theta_scan", 5)


def _pattern(block, r, i, yc, result, codes):
    pat = r.patterns[i]
    s = result.patterns[pat.name or "pattern"]
    if isinstance(pat, CrystalPattern):
        return _reflections(block, r, i, yc, result, codes)
    where, digits = _position(pat)
    block.item("_diffrn_radiation_probe", {"xray": "x-ray"}.get(pat.radiation, pat.radiation))
    wavelength = getattr(pat, "wavelength", None)
    if pat.unit == "us":
        block.item("_pd_meas_2theta_fixed", f"{pat.two_theta:g}")
    elif wavelength is not None:
        waves = np.atleast_1d(wavelength)
        name = f"{r._prefix(i)}wavelength"
        first = number(waves[0], result.esds.get(name, 0)) if result.esds.get(name) else waves[0]
        if len(waves) == 1:
            block.item("_diffrn_radiation_wavelength", first)
        else:
            block.loop([f"_diffrn_radiation_wavelength{t}" for t in ("_id", "", "_wt")],
                       [[k + 1, first if k == 0 else w, share] for k, (w, share) in enumerate(
                           zip(waves, [1.0, *np.atleast_1d(pat.ratio)]))])
    block.item("_pd_proc_number_of_points", len(pat.x))
    if where == "_pd_meas_2theta_scan":
        block.item("_pd_meas_2theta_range_min", f"{pat.x[0]:.5f}")
        block.item("_pd_meas_2theta_range_max", f"{pat.x[-1]:.5f}")
        step = np.median(np.diff(pat.x))
        if abs(np.diff(pat.x) - step).max() < 0.02 * step:
            block.item("_pd_meas_2theta_range_inc", f"{step:.5f}")
    if len(pat.exclude):
        block.item("_pd_proc_info_excluded_regions", "; ".join(
            f"from {a:g} to {b:g}" for a, b in pat.exclude))
    if pat.signed:
        block.item("_pd_proc_ls_special_details", "pair distribution function G(r) in A^-2")
    else:
        kind = "interpolated between fixed points" if pat.points else \
            f"{pat.background_function} polynomial"
        block.item("_pd_proc_ls_background_function", kind + (
            ", see the parameters b0, b1.. below"))
        block.item("_pd_proc_ls_profile_function", (
            "back-to-back exponentials convoluted with a pseudo-Voigt function"
            if pat.unit == "us" else "fundamental parameters" if pat.emission is not None else
            "pseudo-Voigt function (Thompson, Cox & Hastings, 1987) with asymmetry by axial "
            "divergence (Finger, Cox & Jephcoat, 1994)") + ", see the parameters below")
        oriented = [ph.name for ph in r.phases_in(pat) if pat.phases[ph.name].axis is not None
                    or pat.phases[ph.name].harmonics is not None]
        for name in oriented:
            own = pat.phases[name]
            text = "spherical harmonics" if own.harmonics is not None else (
                {"march": "March-Dollase function", "exponential": "exponential function"}[
                    own.texture] + " around " + " ".join(f"{v:g}" for v in own.axis)
                + f", r = {number(own.r, result.esds.get(f'{r._prefix(i)}{name}:r', 0))}")
            oriented[oriented.index(name)] = f"{name}: {text}"
        block.item("_pd_proc_ls_pref_orient_corr", "; ".join(oriented) or "none")
        if getattr(pat, "muR", 0):
            block.item("_exptl_absorpt_correction_type", "cylinder")
    block.item("_pd_proc_ls_prof_R_factor", f"{s['Rp']:.4f}")
    block.item("_pd_proc_ls_prof_wR_factor", f"{s['Rwp']:.4f}")
    block.item("_pd_proc_ls_prof_wR_expected", f"{_expected(pat, len(r.y), result):.4f}")
    phases = [ph for ph in r.phases_in(pat) if ph.name in s["phases"]]
    lone = phases[0] if len(phases) == 1 else None
    if lone and "R_Bragg" in s["phases"][lone.name]:
        block.item("_refine_ls_R_I_factor", f"{s['phases'][lone.name]['R_Bragg']:.4f}")
    if codes:
        shares = [s["phases"][ph.name].get("weight_fraction") for ph in phases]
        block.loop(["_pd_phase_id", "_pd_phase_block_id", "_pd_phase_mass_%"], [
            [ph.name, codes[ph.name], "?" if v is None else f"{100 * v:.2f}"]
            for ph, v in zip(phases, shares)])
    if len(phases) > 1:
        block.loop(["_aperiodic_phase_id", "_aperiodic_phase_R_I_factor"], [
            [ph.name, f"{s['phases'][ph.name]['R_Bragg']:.4f}"] for ph in phases
            if "R_Bragg" in s["phases"][ph.name]])
    prefix, inner = r._prefix(i), {n for ph in r.phases for n in _of_phase(r, ph)}
    names = [n for n in result.values if n.startswith(prefix) and n not in inner]
    block.loop(["_aperiodic_parameter_name", "_aperiodic_parameter_value"], [
        [n[len(prefix):], number(result.values[n], result.esds[n]) if result.esds[n] > 0
         else f"{result.values[n]:.8g}"] for n in names])

    if not pat.signed:
        rows, tags = [], None
        for ph in phases:
            t = r.reflection_table(i, ph, yc, esd=not ph.stacked)
            H, sigma = t["H"], t.get("sigma")
            more = H.shape[1] - 3 if H.shape[1] > 3 and (ph.structure.group.modulated) else 0
            H = H[:, :3 + more]
            if tags is None or more + 3 > len(tags):
                tags = ["h", "k", "l", *(f"m_{k + 1}" for k in range(more))]
            exact = "{:.4f}" if H.dtype.kind == "f" else "{:d}"
            for k in range(len(H)):
                rows.append(([exact.format(v) for v in H[k]], [
                    f"{t['Io'][k]:.5g}", "?" if sigma is None else f"{sigma[k]:.3g}",
                    f"{t['Ic'][k]:.5g}",
                    f"{t['d'][k]:.5f}", "?" if ph.stacked else int(t["m"][k]), ph.name]))
        if rows:
            block.loop([f"_refln_index_{t}" for t in tags]
                       + ["_refln_F_squared_meas", "_refln_F_squared_sigma",
                          "_refln_F_squared_calc", "_refln_d_spacing",
                          "_refln_symmetry_multiplicity", "_pd_refln_phase_id"],
                       [h + ["0"] * (len(tags) - len(h)) + rest for h, rest in rows])
        columns = [("_pd_proc_intensity_total", pat.y, "{:.6g}"),
                   ("_pd_calc_intensity_total", yc, "{:.6g}"),
                   ("_pd_proc_intensity_bkg_calc", pat.background_curve(), "{:.6g}"),
                   ("_pd_proc_ls_weight", 1 / pat.sigma**2, "{:.6g}")]
    else:
        columns = [("_aperiodic_pairs_observed", pat.y, "{:.6g}"),
                   ("_aperiodic_pairs_calculated", yc, "{:.6g}"),
                   ("_aperiodic_pairs_weight", 1 / pat.sigma**2, "{:.6g}")]
    block.loop([where, *(tag for tag, _, _ in columns)], [
        [f"{x:.{digits}f}", *(f.format(c[k]) for _, c, f in columns)]
        for k, x in enumerate(pat.x)])


def _reflections(block, r, i, Ic, result, codes):
    """The reflections of a crystal that was refined beside powder patterns."""
    pat = r.patterns[i]
    s, H = result.patterns[pat.name or "pattern"], pat.data.H
    block.item("_diffrn_radiation_probe", {"xray": "x-ray"}.get(pat.radiation, pat.radiation))
    if pat.nominal is not None:
        block.item("_diffrn_radiation_wavelength", pat.nominal)
    block.item("_reflns_number_total", len(H))
    block.item("_reflns_number_gt", s["n_observed"])
    block.item("_reflns_threshold_expression", f"I>{pat.refinement.observed:g}\\s(I)")
    block.item("_refine_ls_R_factor_gt", f"{s['R1']:.4f}")
    block.item("_refine_ls_wR_factor_ref", f"{s['wR2']:.4f}")
    if codes:
        block.loop(["_pd_phase_id", "_pd_phase_block_id"], [[pat.phase, codes[pat.phase]]])
    prefix = r._prefix(i)
    block.loop(["_aperiodic_parameter_name", "_aperiodic_parameter_value"], [
        [n[len(prefix):], number(v, result.esds[n]) if result.esds[n] > 0 else f"{v:.8g}"]
        for n, v in result.values.items() if n.startswith(prefix)])
    tags = ["h", "k", "l", *(f"m_{k + 1}" for k in range(H.shape[1] - 3))]
    block.loop([f"_refln_index_{t}" for t in tags] + [
        "_refln_F_squared_meas", "_refln_F_squared_sigma", "_refln_F_squared_calc"],
        [[*map(int, h), f"{o:.5g}", f"{e:.3g}", f"{c:.5g}"]
         for h, o, e, c in zip(H, pat.y, pat.sigma, Ic)])


def _expected(pat, points, result):
    """Rexp of one pattern; the parameters count in proportion to its points."""
    n = len(pat.x)
    return float(np.sqrt(max(n - result.n_parameters * n / points, 1)
                         / (pat.y**2 / pat.sigma**2).sum()))


def _of_phase(r, ph):
    """The names of its own parameters, not those that it has in a pattern."""
    st = ph.structure
    own = [*CELL, *(st.names if ph.stacked else [*st.group.q_names, *st.names]),
           *(ph.texture.names if ph.texture is not None else [])]
    return [f"{ph.name}:{n}" for n in own]


def _fit(block, result, weights="sigma"):
    block.item("_computing_structure_refinement", _program())
    block.item("_refine_ls_matrix_type", "full")
    block.item("_refine_ls_weighting_scheme", weights)
    block.item("_refine_ls_number_parameters", result.n_parameters)
    block.item("_refine_ls_number_restraints", result.n_restraints)
    block.item("_refine_ls_shift/su_max", f"{result.max_shift:.4f}")


def _audit(block, now):
    block.item("_audit_creation_method", _program())
    block.item("_audit_creation_date", now.strftime("%Y-%m-%d"))


def _code(now, name, about, instrument=""):
    """date|name|author|instrument, of the letters that the dictionary allows in it."""
    author = _value(about, "_publ_contact_author_name", "_publ_author_name") or ""
    return "|".join([now.strftime("%Y-%m-%dT%H:%M")] + [
        re.sub(r"[^A-Za-z0-9#&*.:,_+/()\\\[\]-]", "_", part.strip())
        for part in (name, author, instrument)])


# Whole files -------------------------------------------------------------------------------
def powder(r, result, title, information=None, tolerance=0.4, now=None):
    """(text, notes) for a refinement of powder patterns with its result."""
    info, now, notes = information or Information(), now or datetime.now(timezone.utc), []
    for kind, there in (("phase", {ph.name for ph in r.phases}),
                        ("pattern", {pat.name for pat in r.patterns})):
        for name in sorted(info.names(kind) - there):
            notes.append(f"the information about {kind} {name} is not used: there is none "
                         "of this name")
    about = info.about("publication")
    pats, phases = r.patterns, r.phases
    starts = np.cumsum([0] + [len(p.x) for p in pats])

    def measured(i):
        told = info.about("pattern", pats[i].name or None)
        if not _value(told, "_diffrn_ambient_temperature"):
            notes.append(f"the temperature of {'the pattern' if len(pats) == 1 else pats[i].name}"
                         " is not given (_diffrn_ambient_temperature)")
        return told
    if len(pats) == len(phases) == 1:
        block = Block(title)
        _audit(block, now)
        told = measured(0)
        block.item("_pd_block_id", _code(now, block.name, about, _value(
            told, "_diffrn_measurement_device_type") or ""))
        block.add(about)
        _fit(block, result)
        block.item("_refine_ls_goodness_of_fit_all", f"{result.goof:.3f}")
        more = info.about("phase", phases[0].name)
        _phase(block, r, phases[0], result, more, tolerance)
        block.add(more)
        _pattern(block, r, 0, r.yc, result, None)
        block.add(told)
        blocks = [block]
    else:
        whole = Block(f"{title}_publ")
        first = [Block(f"{title}_phase_{ph.name}") for ph in phases]
        second = [Block(f"{title}_pattern_{p.name or k + 1}") for k, p in enumerate(pats)]
        blocks = [whole, *first, *second]
        told = [measured(i) for i in range(len(pats))]
        codes = {ph.name: _code(now, b.name, about) for ph, b in zip(phases, first)}
        those = [_code(now, b.name, about, _value(t, "_diffrn_measurement_device_type") or "")
                 for b, t in zip(second, told)]
        _audit(whole, now)
        whole.item("_pd_block_id", _code(now, whole.name, about))
        whole.add(about)
        _fit(whole, result)
        whole.item("_refine_ls_goodness_of_fit_all", f"{result.goof:.3f}")
        for tag, v in (("R_factor", result.Rp), ("wR_factor", result.Rwp),
                       ("wR_expected", result.Rexp)):
            whole.item(f"_pd_proc_ls_prof_{tag}", f"{v:.4f}")
        whole.loop(["_pd_phase_block_id"], [[c] for c in codes.values()])
        whole.loop(["_pd_block_diffractogram_id"], [[c] for c in those])
        for ph, b in zip(phases, first):
            b.item("_pd_block_id", codes[ph.name])
            more = info.about("phase", ph.name)
            _phase(b, r, ph, result, more, tolerance)
            b.add(more)
            b.loop(["_pd_block_diffractogram_id"], [
                [c] for c, pat in zip(those, pats) if ph in r.phases_in(pat)])
        for i, b in enumerate(second):
            b.item("_pd_block_id", those[i])
            _pattern(b, r, i, r.yc[starts[i]:starts[i + 1]], result, codes)
            b.add(told[i])
    return _joined(blocks, notes)


def crystal(r, result, title, information=None, tolerance=0.4, now=None, cell_esd=None,
            difference=None, project=None, stats=None):
    """(text, notes) for a refinement of a single crystal with its result; with the `project` and
    the statistics of its data also how complete they are."""
    info, now, notes = information or Information(), now or datetime.now(timezone.utc), []
    st, data = r.structure, r.data
    sets = getattr(r, "sets", None)          # of a refinement of several together
    each = list(sets.values()) if sets else [r]
    block = Block(title)
    _audit(block, now)
    block.add(info.about("publication"))
    _fit(block, result, "calc" if any(np.any(one.weights) for one in each) else "sigma")
    more, told = info.about("phase"), info.about("crystal")
    if not _value(told, "_diffrn_ambient_temperature"):
        notes.append("the temperature is not given (_diffrn_ambient_temperature)")
    esds = {**{k: v for k, v in result.esds.items() if k not in st.ridden},
            **dict(zip(CELL, cell_esd or ()))}
    items = [("_refine_ls_R_factor_gt", f"{result.R1:.4f}"),
             ("_refine_ls_wR_factor_ref", f"{result.wR2:.4f}"),
             ("_refine_ls_goodness_of_fit_ref", f"{result.goof:.3f}"),
             ("_refine_ls_structure_factor_coef", "Fsqd"),
             ("_refine_ls_number_reflns", result.n_data),
             ("_reflns_number_total", result.n_data),
             ("_reflns_number_gt", result.n_observed),
             ("_reflns_threshold_expression", f"I>{each[0].observed:g}\\s(I)"),
             *((f"_refine_diff_density_{name}", f"{v:.3f}")
               for name, v in zip(("min", "max", "rms"), difference or ()))]
    _composition(block, st)
    geometry, loops = Geometry.of(r, cell_esd=cell_esd), []
    if not sets:
        for tag, value in _archived(r, result, project, stats):
            block.item(tag, value)
        voids, text = archive.solvent(project) if project is not None else (None, None)
        if text:
            block.item("_refine_special_details", text)
        loops = [v for v in (archive.elements(st), archive.twinning(r, result), voids) if v]
    block.lines += cif_lines(st, result.values, esds, items, [
        *loops, *geometry.cif_loops(tolerance, _flags(more))], beam=not sets)
    block.lines += geometry.cif_text()
    if sets:
        block.loop(["_diffrn_radiation_wavelength_id", "_diffrn_radiation_wavelength",
                    "_aperiodic_radiation_probe"], [
            [name, wave or "?", {"xray": "x-ray"}.get(probe, probe)]
            for name, (probe, wave) in r.beams.items()])
    block.add(more)
    block.add(told)
    names = [n for n in result.values if n not in {*CELL, *st.group.q_names, *st.names}]
    block.loop(["_aperiodic_parameter_name", "_aperiodic_parameter_value"], [
        [n, number(result.values[n], result.esds.get(n, 0)) if result.esds.get(n, 0) > 0
         else f"{result.values[n]:.8g}"] for n in names])
    more = data.H.shape[1] - 3 if st.group.modulated else 0
    whole = data.H.dtype.kind != "f"
    names = np.repeat(list(r.rows), [len(one.data) for one in each]) if sets else None
    least = np.concatenate([np.full(len(one.data), one.observed) for one in each])
    k2 = np.ones(len(data)) if sets else archive.scale(r)
    block.loop([f"_refln_index_{t}" for t in ("h", "k", "l", *(f"m_{k + 1}" for k in range(more)))]
               + ["_refln_F_squared_meas", "_refln_F_squared_sigma", "_refln_F_squared_calc",
                  "_refln_observed_status"] + ["_refln_wavelength_id"] * bool(sets), [
        [*(str(v) if whole else f"{v:.4f}" for v in data.H[k, :3 + more]), f"{data.I[k] / k2[k]:.6g}",
         f"{data.sigma[k] / k2[k]:.4g}", f"{result.Ic[k] / k2[k]:.6g}",
         "o" if data.I[k] > least[k] * data.sigma[k] else "<", *([names[k]] if sets else [])]
        for k in range(len(data.I))])
    return _joined([block], notes)


def _archived(r, result, project, stats):
    st, w = r.structure, archive.weighting(r)
    items = [*archive.crystal(st), *archive.factors(r, result),
             *([("_refine_ls_weighting_details", w)] if w else []),
             *archive.hydrogens(st, result), *archive.extinction(r, result),
             *archive.hand(r, result), *archive.densities(st, project)]
    raw = archive.measured(project) if project is not None else None
    if raw is not None:
        items += archive.coverage(st, raw) + archive.averaging(project, stats or {})
    return items


def _joined(blocks, notes):
    for tag in dict.fromkeys(tag for b in blocks for tag in b.overruled):
        notes.append(f"{tag} of the information is not used: the refinement tells it")
    return "\n".join(map(str, blocks)), notes


def write(path, text):
    Path(path).write_text(text, encoding="utf-8")
