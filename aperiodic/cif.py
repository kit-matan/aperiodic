"""Read a CIF, msCIF or magCIF into a project document."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .anharmonic import LENGTHS, LETTERS, NAMES, SIZE
from .scattering import scattering_factor
from .structure import U_NAMES, XYZ

_CELL = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
# operations, and the centring translations that some magnetic files list apart from them
_OPERATIONS = (
    (("_space_group_symop_magn_ssg_operation_algebraic",),
     ("_space_group_symop_magn_ssg_centering_algebraic",)),
    (("_space_group_symop_magn_operation_xyz",), ("_space_group_symop_magn_centering_xyz",)),
    (("_space_group_symop_ssg_operation_algebraic",), ()),
    (("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"), ()))
_SYMBOLS = ("_space_group_name_h-m_alt", "_symmetry_space_group_name_h-m",
            "_space_group_name_hall", "_symmetry_space_group_name_hall")
# modulations that Aperiodic has no equal of, or no reader for
_REFUSED = ("_atom_site_displace_special_func", "_atom_site_moment_special_func",
            "_atom_site_displace_ortho", "_atom_site_occ_ortho", "_atom_site_u_ortho",
            "_atom_site_displace_xharm", "_atom_site_occ_xharm", "_atom_site_u_xharm",
            "_atom_site_rot_fourier", "_atom_site_phason")


class _Block:
    """The columns of a data block by tag, in lower case and with '_' for the '.' of newer
    dictionaries; a single item is a column of one."""

    def __init__(self, block, path):
        from gemmi import cif
        self.path, self.columns, self.name = path, {}, block.name
        for item in block:
            if item.pair is not None:
                pairs = [(item.pair[0], [item.pair[1]])]
            elif item.loop is not None:
                n = item.loop.width()
                pairs = [(tag, item.loop.values[k::n]) for k, tag in enumerate(item.loop.tags)]
            else:
                continue
            for tag, values in pairs:
                self.columns[tag.lower().replace(".", "_")] = [
                    None if cif.is_null(v) else cif.as_string(v) for v in values]

    def column(self, *tags):
        for tag in tags:
            if any(v is not None for v in self.columns.get(tag, ())):
                return self.columns[tag]
        return None

    def item(self, *tags):
        column = self.column(*tags)
        return column[0] if column else None

    def numbers(self, *tags):
        column = self.column(*tags)
        return None if column is None else [self.number(v, tags[0])[0] for v in column]

    def number(self, text, where):
        """0.1670(2) -> 0.167 and 0.0002; nothing is nan."""
        if text is None:
            return np.nan, 0.0
        m = re.fullmatch(r"([-+]?(?:\d+\.?(\d*)|\.(\d+))(?:[eE][-+]?\d+)?)(?:\((\d+)\))?",
                         text.strip())
        if not m:
            raise ValueError(f"{self.path}: {where}: '{text}' is not a number")
        decimals = len(m.group(2) or m.group(3) or "")
        return float(m.group(1)), int(m.group(4) or 0) * 10.0**-decimals


def _read(path, notes):
    """The blocks. Two faults that programs do write are mended: a value of several words without
    quotes, and a name without its first '_'."""
    from gemmi import cif
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = text.splitlines()
    for _ in range(100):
        try:
            return [_Block(b, path) for b in cif.read_string("\n".join(lines) + "\n")]
        except (RuntimeError, ValueError) as e:
            where = re.search(r":(\d+):\d+", str(e))
            k = int(where.group(1)) - 1 if where else -1
            line = lines[k] if 0 <= k < len(lines) else ""
            if "expected block header" in str(e) and re.match(r"\s*(_|loop_)", line):
                name = re.sub(r"\W", "_", Path(path).stem)
                lines[k] = f"data_{name} {line}"
            elif m := re.fullmatch(r"\s*(_\S+)\s+([^'\"\s;][^'\"]*\s[^'\"]*?)\s*", line):
                lines[k] = f"{m.group(1)} '{m.group(2)}'"
            elif re.match(r"(?!(?i:data|save|loop)_)[A-Za-z]+_[A-Za-z_]+\s+\S", line):
                lines[k] = "_" + line
            else:
                place = f" in line {k + 1}: {line.strip()!r}" if where else ""
                raise ValueError(f"{path}: not a CIF: {str(e).split(': ')[-1]}{place}") from None
            notes.append(f"line {k + 1} is not CIF, read as: {lines[k].strip()}")
    raise ValueError(f"{path}: not a CIF, too many faults")


def _pick(path, wanted, notes):
    blocks = _read(path, notes)
    found = [b for b in blocks if b.column("_atom_site_fract_x")]
    if wanted is not None:
        found = [b for b in found if b.name.lower() == wanted.lower()]
    if len(found) == 1:
        return found[0]
    names = ", ".join(b.name for b in found or blocks)
    raise ValueError(f"{path}: " + (f"choose a structure with --block: {names}" if found
                                    else f"no atoms in the blocks {names}" if wanted is None
                                    else f"no block '{wanted}' with atoms"))


def _symmetry(b, notes):
    """The operations as text, or a symbol; and whether they act on x4."""
    for tags, centring in _OPERATIONS:
        ops = b.column(*tags)
        if ops:
            ops = [op.replace(" ", "") for op in ops if op]
            return ops + [op.replace(" ", "") for op in (b.column(*centring) or ()) if op]
    symbol = b.item(*_SYMBOLS)
    if not symbol:
        raise ValueError(f"{b.path}: neither symmetry operations nor a space-group symbol")
    import gemmi
    cell = [b.number(b.item(f"_cell_{c}"), c)[0] for c in _CELL]
    group = gemmi.find_spacegroup_by_name(symbol, cell[3], cell[5])
    if group is None:
        group = next((g for g in gemmi.spacegroup_table() if g.hall == symbol), None)
    if group is None:
        raise ValueError(f"{b.path}: unknown space group '{symbol}'")
    notes.append(f"no list of operations: taken as {group.xhm()}, check the origin")
    return [op.triplet() for op in group.operations()]


def _lattice(b, doc):
    values, esds = zip(*(b.number(b.item(f"_cell_{c}"), f"_cell_{c}") for c in _CELL))
    if np.isnan(values).any():
        raise ValueError(f"{b.path}: the cell is incomplete")
    doc["cell"] = list(values)
    if any(esds):
        doc["cell_esd"] = [round(e, 9) for e in esds]
    waves = [b.numbers(f"_cell_wave_vector_{c}") for c in XYZ]
    if not any(waves) and not int(b.item("_cell_modulation_dimension") or 0):
        return
    n = len(next(w for w in (*waves, []) if w is not None))
    if not 1 <= n <= 3:
        raise ValueError(f"{b.path}: {n} modulation vectors; it can be one, two or three")
    q = np.nan_to_num(np.array([w or [0.0] * n for w in waves]).T).tolist()
    doc["q"] = q[0] if n == 1 else q
    codes = b.column("_cell_subsystem_code")
    if codes and len(codes) > 1:
        # an element that is not listed is 0 by the dictionary
        W = np.nan_to_num([b.numbers(f"_cell_subsystem_matrix_w_{i}_{j}") or [0.0] * len(codes)
                           for i in range(1, 4 + n) for j in range(1, 4 + n)])
        doc["subsystems"] = [[[int(v) for v in row] for row in m.reshape(3 + n, 3 + n)] for m in W.T]
    t0 = b.item("_cell_commen_t_section_1")
    if t0 is not None:
        t0 = [b.number(b.item(f"_cell_commen_t_section_{j}") or "0", "t0")[0]
              for j in range(1, n + 1)]
        doc["commensurate"] = {"t0": t0[0] if n == 1 else t0}
        M = [[b.item(f"_cell_commen_supercell_matrix_{i}_{j}") for j in (1, 2, 3)]
             for i in (1, 2, 3)]
        if all(v is not None for row in M for v in row):
            doc["commensurate"]["supercell"] = [[int(float(v)) for v in row] for row in M]


def _tensor(b, row, kind, index):
    values = b.columns.get(f"_atom_site_aniso_{kind}_{index}")
    return np.nan if values is None else b.number(values[row], f"{kind}{index}")[0]


def _atoms(b, notes):
    tag = "_atom_site_{}".format
    labels = b.column(tag("label"))
    if not labels or len(set(labels)) < len(labels):
        raise ValueError(f"{b.path}: the atoms need labels, each its own")
    n = len(labels)
    x = np.array([b.numbers(tag(f"fract_{c}")) or [np.nan] * n for c in XYZ]).T
    symbols = b.columns.get(tag("type_symbol")) or [None] * n
    occ = b.numbers(tag("occupancy")) or [np.nan] * n
    Uiso = b.numbers(tag("u_iso_or_equiv"))
    if Uiso is None:
        Biso = b.numbers(tag("b_iso_or_equiv")) or [np.nan] * n
        Uiso = [v / (8 * np.pi**2) for v in Biso]
    tensors = {}
    for row, label in enumerate(b.columns.get(tag("aniso_label")) or ()):
        U = [_tensor(b, row, "u", name[1:]) for name in U_NAMES]
        if np.isnan(U).any():
            U = [_tensor(b, row, "b", name[1:]) / (8 * np.pi**2) for name in U_NAMES]
        if not np.isnan(U).any():
            tensors[label] = [round(v, 7) for v in U]
    atoms, lost, nowhere = [], [], []
    codes = b.column("_cell_subsystem_code")
    parts = b.columns.get(tag("subsystem_code")) or [None] * n
    groups = b.columns.get(tag("disorder_group")) or [None] * n
    for k, label in enumerate(labels):
        if np.isnan(x[k]).any():
            nowhere.append(label)
            continue
        symbol = symbols[k] or re.match(r"[A-Za-z]{0,2}", label).group(0)
        mass = re.match(r"(\d+)(?=[A-Za-z])", symbol)                 # 7Li
        symbol = symbol[mass.end():] if mass else symbol
        m = re.match(r"([A-Za-z]{1,2})(?:(\d*)([+-])|([+-])(\d*))?", symbol)
        if not m:
            raise ValueError(f"{b.path}: {label} has no element")
        element, charge = m.group(1).capitalize(), m.group(2) or m.group(5) or "1"
        if (m.group(3) or m.group(4)) and int(charge):
            element += f"{int(charge)}{m.group(3) or m.group(4)}"
        if mass:
            element = f"{m.group(1).capitalize()}{mass.group(1)}"
        if np.isnan(Uiso[k]) and label not in tensors:
            lost.append(label)
        atoms.append({"label": label, "element": element, "x": x[k].tolist(),
                      "U": tensors.get(label, 0.01 if np.isnan(Uiso[k]) else round(Uiso[k], 7)),
                      "occ": 1.0 if np.isnan(occ[k]) else occ[k]})
        group = (groups[k] or "").strip("\"'")
        if re.fullmatch(r"-?\d+", group) and int(group):         # else a letter: not of SHELXL
            atoms[-1]["part"] = int(group)
        if codes and len(codes) > 1:
            if parts[k] not in codes:
                raise ValueError(f"{b.path}: {label}: which subsystem it belongs to is not given")
            atoms[-1]["subsystem"] = codes.index(parts[k]) + 1
    if nowhere:
        notes.append(f"atoms without coordinates: {', '.join(nowhere)}")
    if lost:
        notes.append(f"no displacement parameters, U = 0.01 instead: {', '.join(lost)}")
    if "calc" in (b.column(tag("calc_flag")) or ()):
        notes.append("hydrogens placed by geometry: they are free atoms until 'riding' names them")
    by_label = {a["label"]: a for a in atoms}
    for start, (letter, order) in zip(LENGTHS, LETTERS.items()):
        for head in ("_atom_site_anharm_gc_", "_aperiodic_anharm_gc_"):
            head += letter.lower()
            for row, label in enumerate(b.columns.get(f"{head}_label") or ()):
                values = [b.number(b.columns.get(f"{head}_{name[1:]}", {row: None})[row], head)[0]
                          for name in NAMES[start:start + SIZE[letter]]]
                by_label[label].setdefault("anharmonic", {})[letter] = [
                    round(v * 10**order, 9) for v in np.nan_to_num(values)]
    return by_label


def _charges(atoms, radiation, notes):
    """Formal charges such as P5+ have no form factor: those atoms become neutral."""
    neutral = []
    for a in atoms:
        try:
            scattering_factor(a["element"], 0.0, radiation)
        except ValueError:
            bare = re.match("[A-Za-z]+", a["element"]).group(0)
            if bare == a["element"]:
                raise
            neutral.append(a["element"])
            a["element"] = bare
    if neutral:
        notes.append(f"no scattering factor for {', '.join(sorted(set(neutral)))}: neutral instead")


def _orders(b, q):
    """Which harmonic of q each numbered wave vector is; with several modulation vectors, its place
    in the list of whole-number combinations of them, which comes second."""
    ids = b.column("_atom_site_fourier_wave_vector_seq_id")
    q = np.atleast_2d(q)
    d = len(q)
    if ids is None:
        return {}, None
    times = [b.numbers(f"_atom_site_fourier_wave_vector_q{j}_coeff",
                       f"_atom_site_fourier_wave_vector_q_{j}_coeff") for j in range(1, d + 1)]
    if any(times):
        times = np.nan_to_num(np.array([t or [0.0] * len(ids) for t in times]).T)
    else:
        k = [b.numbers(f"_atom_site_fourier_wave_vector_{c}") for c in XYZ]
        if not any(k):
            return {}, None
        k = np.nan_to_num(np.array([w or [0.0] * len(ids) for w in k]).T)
        times = k @ np.linalg.pinv(q)
        if abs(k - np.round(times) @ q).max() > 2e-3:
            raise ValueError(f"{b.path}: a wave vector is not a multiple of q")
    waves = np.round(times).astype(int)
    if abs(times - waves).max() > 1e-2 or not waves.any(axis=1).all() or d == 1 and waves.min() < 1:
        raise ValueError(f"{b.path}: a wave vector is not a positive multiple of q")
    if d == 1:
        return dict(zip(ids, waves[:, 0].tolist())), None
    return {name: k for k, name in enumerate(ids, 1)}, waves.tolist()


def _waves(b, atoms, orders, head, axis_tag, axes, key):
    """Fourier series of one kind, into atoms[label][key]."""
    labels = b.columns.get(f"{head}_atom_site_label")
    if labels is None:
        return
    n = len(labels)
    seq = b.columns.get(f"{head}_wave_vector_seq_id") or [None] * n
    names = b.columns[f"{head}_{axis_tag}"] if axis_tag else [axes[0]] * n
    ids = b.columns.get(f"{head}_param_id")
    if ids is not None and ids != b.columns.get(f"{head}_id"):     # values in a loop of their own
        at = {v: k for k, v in enumerate(ids)}
        rows = [at.get(v) for v in b.columns.get(f"{head}_id") or ids]
    else:
        rows = range(n)
    values = [b.columns.get(f"{head}_param_{name}") for name in ("sin", "cos")]
    if values == [None, None]:
        raise ValueError(f"{b.path}: {head}: only waves given as cos and sin are supported")
    found = {}
    for k, row in enumerate(rows):
        if row is None:
            continue
        order = orders.get(seq[k]) or (int(seq[k]) if not orders and seq[k] else None)
        axis = names[k].lower().replace("_", "")
        if order is None or axis not in axes or labels[k] not in atoms:
            raise ValueError(f"{b.path}: {head}: cannot place the wave of {labels[k]}")
        block = found.setdefault(labels[k], np.zeros((0, 2, len(axes))))
        if len(block) < order:
            block = np.concatenate([block, np.zeros((order - len(block), 2, len(axes)))])
        block[order - 1, :, axes.index(axis)] = [
            0.0 if v is None else np.nan_to_num(b.number(v[row], head)[0]) for v in values]
        found[labels[k]] = block
    for label, block in found.items():
        atoms[label][key] = [{"sin": s.tolist(), "cos": c.tolist()} for s, c in block]


def _legendre(b, atoms, head, axis_tag, axes, key):
    labels = b.columns.get(f"{head}_atom_site_label") or ()
    found = {}
    for k, label in enumerate(labels):
        order = int(b.columns[f"{head}_param_order"][k])
        axis = axes.index(b.columns[f"{head}_{axis_tag}"][k].lower())
        found.setdefault(label, {})[order, axis] = b.number(
            b.columns[f"{head}_param_coeff"][k], head)[0]
    for label, values in found.items():
        block = np.zeros((max(order for order, _ in values), len(axes)))
        for (order, axis), v in values.items():
            block[order - 1, axis] = v
        block = np.concatenate([block, np.zeros((len(block) % 2, len(axes)))])
        atoms[label][key] = [{"odd": p.tolist(), "even": s.tolist()}
                             for p, s in block.reshape(-1, 2, len(axes))]


def _moments(b, atoms, notes, ions):
    labels = b.columns.get("_atom_site_moment_label") or ()
    parts = [b.numbers(f"_atom_site_moment_crystalaxis_{c}") for c in XYZ]
    if labels and not any(parts):
        raise ValueError(f"{b.path}: moments are read along the crystal axes only")
    for k, label in enumerate(labels):
        moment = [0.0 if p is None or np.isnan(p[k]) else p[k] for p in parts]
        if label not in atoms:
            raise ValueError(f"{b.path}: there is no atom for the moment of {label}")
        atoms[label]["moment"] = moment
    own = {label: (ion, g) for label, ion, g in zip(
        *(b.columns.get(f"_aperiodic_magnetic_{k}") or () for k in ("label", "ion", "g")))}
    unknown = set(ions) - set(atoms)
    if unknown:
        raise ValueError(f"{b.path}: no atom '{min(unknown)}' for its ion")
    for label, a in atoms.items():
        if "moment" not in a and "moment_mod" not in a:
            continue
        ion, g = own.get(label, (a["element"], None))
        a["ion"] = ions.get(label, ion)
        if g is not None:
            a["g"] = float(g)
        if not re.search(r"\d", a["ion"]):
            notes.append(f"{label}: the file gives no charge, so its form factor is that of the "
                         f"neutral atom; name the ion with --ions {label}=...")


def _reflections(b, output, modulated, notes):
    """The data in the file, written beside `output`: its 'data' block, or nothing."""
    name = Path(output).stem + ".hkl"
    text = b.item("_shelx_hkl_file", "_iucr_refine_reflections_details")
    if text and re.match(r"\s*-?\d+\s+-?\d+\s+-?\d+\s", text) and not modulated:
        lines = [ln for ln in text.split("\n") if ln.strip()]
        Path(output).with_name(name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"file": name, "format": "shelx"}
    columns = [b.numbers(f"_refln_index_{c}") for c in "hkl"]
    if modulated == 1:
        columns.append(b.numbers("_refln_index_m", "_refln_index_m_1"))
    elif modulated:
        columns += [b.numbers(f"_refln_index_m_{j}") for j in range(1, modulated + 1)]
    columns.append(b.numbers("_refln_f_squared_meas", "_refln_intensity_meas"))
    columns.append(b.numbers("_refln_f_squared_sigma", "_refln_f_squared_meas_su",
                             "_refln_intensity_sigma"))
    if any(c is None for c in columns):
        return None
    rows = np.array(columns).T
    good = np.isfinite(rows).all(axis=1) & (rows[:, -1] > 0)
    if not good.all():
        notes.append(f"{(~good).sum()} reflections without an intensity or its uncertainty")
    k = 3 + modulated
    np.savetxt(Path(output).with_name(name), rows[good], fmt=["%4d"] * k + ["%14.5f", "%12.5f"])
    return {"file": name, "format": "hklmnp"[:k]}


def _strips(b, atoms, d):
    """Crenels of several modulation vectors, in loops of this program's own."""
    head = "_aperiodic_crenel_"
    keys = [head + k for k in (*(f"n{j + 1}" for j in range(d)), "c", "w")]
    for label, *strip, c, w in zip(b.columns[head + "label"], *map(b.numbers, keys)) if \
            head + "label" in b.columns else ():
        atoms[label].setdefault("strips", []).append([int(n) for n in strip])
        atoms[label].setdefault("crenel", []).append([c, w])
    head = "_aperiodic_legendre_"
    values = {}
    for label, strip, name, order, text in zip(*(
            b.columns.get(head + k) or () for k in ("label", "strip", "parameter", "order",
                                                    "coeff"))):
        key, axes = ("disp", XYZ) if name in XYZ else ("U_mod", U_NAMES)
        values.setdefault((label, key), {})[int(strip) - 1, int(order) - 1, axes.index(name)] = \
            b.number(text, head)[0]
    for (label, key), found in values.items():
        block = np.zeros([n + 1 for n in np.max(list(found), axis=0)])
        block[tuple(np.transpose(list(found)))] = list(found.values())
        atoms[label][key] = [{"odd": p.tolist(), "even": s.tolist()}
                             for p, s in block.reshape(-1, 2, block.shape[-1])]


def convert(path, output=None, block=None, ions=None, radiation=None):
    """A project document and notes on what is missing. With `output`, the name of the project
    file, reflections in the CIF are written beside it."""
    from .project import structure_from
    notes = []
    b = _pick(path, block, notes)
    doc = {"title": b.name}
    _lattice(b, doc)
    refused = next((t for t in b.columns if t.startswith(_REFUSED) and b.column(t)), None)
    if refused:
        raise ValueError(f"{path}: {refused} is not supported")
    doc["symmetry"] = _symmetry(b, notes)
    probe = (b.item("_diffrn_radiation_probe", "_diffrn_radiation_type") or "").lower()
    magnetic = any(b.column(f"_atom_site_moment_{k}")
                   for k in ("label", "fourier_atom_site_label"))
    doc["radiation"] = "neutron" if magnetic else radiation or next(
        (k for k in ("neutron", "electron") if k in probe), "xray")
    wavelength = b.item("_diffrn_radiation_wavelength", "_diffrn_radiation_wavelength_wavelength")
    if wavelength and magnetic and "neutron" not in probe:
        notes.append("wavelength: left out, the file does not say that it is of neutrons")
    elif wavelength:
        doc["wavelength"] = b.number(wavelength, "wavelength")[0]
    atoms = _atoms(b, notes)
    _charges(atoms.values(), doc["radiation"], notes)
    if "q" in doc:
        orders, combinations = _orders(b, np.array(doc["q"]))
        if combinations:
            doc["waves"] = combinations
        for head, tag, axes, key in (
                ("_atom_site_displace_fourier", "axis", XYZ, "disp"),
                ("_atom_site_u_fourier", "tens_elem", tuple(u.lower() for u in U_NAMES), "U_mod"),
                ("_atom_site_occ_fourier", None, ("occ",), "occ_mod"),
                ("_atom_site_moment_fourier", "axis", XYZ, "moment_mod")):
            _waves(b, atoms, orders, head, tag, axes, key)
        for head, tag, axes, key in (
                ("_atom_site_displace_legendre", "axis", XYZ, "disp"),
                ("_atom_site_u_legendre", "tens_elem", tuple(u.lower() for u in U_NAMES),
                 "U_mod")):
            _legendre(b, atoms, head, tag, axes, key)
        special = "_atom_site_occ_special_func_"
        for label, c, w in zip(b.columns.get(special + "atom_site_label") or (),
                               b.numbers(special + "crenel_c") or (),
                               b.numbers(special + "crenel_w") or ()):
            if not np.isnan([c, w]).any():
                atoms[label]["crenel"] = [c, w]
                if "occ_mod" in atoms[label]:
                    raise ValueError(f"{path}: {label} has a crenel and waves of its occupancy")
        _strips(b, atoms, len(np.atleast_2d(doc["q"])))
    _moments(b, atoms, notes, ions or {})
    if b.column("_aperiodic_multipole_label"):
        notes.append("multipoles: the atoms are spherical")
    for row, label in enumerate(b.columns.get("_aperiodic_shell_label") or ()):
        atoms[label]["shell"] = {k: b.numbers(f"_aperiodic_shell_{k}")[row]
                                 for k in ("atoms", "radius")}
        atoms[label]["shell"] |= {"lmax": int(b.numbers("_aperiodic_shell_lmax")[row]), "K": {}}
    for label, name, value in zip(*(b.columns.get(f"_aperiodic_shell_k_{k}") or ()
                                    for k in ("label", "name", "value"))):
        atoms[label]["shell"]["K"][name] = b.number(value, "_aperiodic_shell_k_value")[0]
    doc["atoms"] = list(atoms.values())
    structure = structure_from(doc)
    _check_multiplicity(b, structure, path)
    if output is not None:
        data = _reflections(b, output, structure.group.modulated * structure.group.d, notes)
        if data:
            doc["data"] = data
            doc["refine"] = {"fix": ["*.occ"]}
    return doc, notes


def _check_multiplicity(b, structure, path):
    """The file may say how many atoms of each kind the cell holds: a check on the symmetry."""
    column = b.numbers("_atom_site_symmetry_multiplicity",
                       "_atom_site_site_symmetry_multiplicity")
    if not column or structure.group.modulated or structure.magnetic:
        return
    wanted = dict(zip(b.columns["_atom_site_label"], column))
    for i, a in enumerate(structure.atoms):
        m = wanted[a.label]
        if not np.isnan(m) and int(m) != structure.multiplicity(i):
            raise ValueError(f"{path}: {a.label} occurs {structure.multiplicity(i)} times in the "
                             f"cell by its coordinates and the symmetry, the file says {int(m)}")
