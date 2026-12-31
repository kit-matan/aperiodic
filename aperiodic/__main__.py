"""Refinement and solution of periodic, modulated, composite and magnetic crystal structures. Each command
below explains itself with --help."""
from __future__ import annotations

import argparse
from dataclasses import replace
from fnmatch import fnmatchcase
from fractions import Fraction
import logging
from pathlib import Path
import re
import sys

from . import threads  # noqa: F401  before NumPy

import numpy as np
import yaml

from . import __version__, answers, kernels, labels, mistakes, review
from .agent_commands import add as add_agent_commands
from .area_commands import add as add_area_commands
from .background import FUNCTIONS
from .bonding import (DONORS, STANDARD, Valences, hydrogen_bonds, instability, ion_charge,
                      valence_sums)
from .cell import Cell
from .critical import critical_points, morse
from .data import generate, write_free
from .jpdf import BOLTZMANN, FAINT, Probability
from .fourier import KINDS, Map, crystal_amplitudes, powder_amplitudes, write_map
from .friedel import better_weights, by_quotients
from .geometry import Geometry
from .model import with_tensors
from .neutrons import scattering_length
from .arrangements import ALIKE as SAME, Arrangement
from .beside import powders
from .moments import domain_laws, largest_moment, moment_sizes, of_crystal, of_powder
from .plots import (plot_backgrounds, plot_calibration, plot_distances, plot_folded, plot_layer,
                    plot_crystal, plot_lines, plot_path, plot_pattern, plot_plane, plot_profile,
                    plot_series, plot_simulation, plot_stack, plot_superspace, plot_valences)
from .project import (TIES, PowderProject, Project, dump, from_shelx, listing, number,
                      other_hand, solved_document, subgroup_document, unsolved, with_paths, write_cif,
                      write_powder_cif)
from .representation import Analysis, generators, magnetic_group, off_zero, visible
from .several import Several, choices, star
from .cell import CELL
from .series import Series, described, expansion, read_table
from .solve import (Shared, formula, lattice_rotations, numbers, powder_groups, solve,
                    twin_symmetry)
from .layers import Layer, calculated, measured
from .simulate import Simulation
from .subgroups import ALIKE, MOST_ARMS, Trials, candidates
from .symmetry import Operation
from .twinned import unnoticed
from .cluster_commands import add as add_clusters_command
from .compare_commands import add as add_compare_command
from .crosssection_commands import add as add_cross_section_command
from .figure_commands import add as add_plot_command
from .publish_commands import add as add_publish_command
from .tables_commands import add as add_tables_command
from .script_commands import add as add_steps_command
from .ranking_commands import add as add_rank_command
from .group_commands import add as add_group_command
from .phonon_commands import add as add_phonon_command
from .section_commands import add as add_section_command
from .spin_commands import add as add_spin_command
from .spinmodel_commands import add as add_spin_models_command
from .tree_commands import add as add_tree_command
from .lookup import TIME
from .modes_commands import add as add_modes_command
from .tensors import orders as ordered
from .rmc_commands import add as add_rmc_command
from .diffuse_commands import add as add_diffuse_commands
from .reflectometry_commands import add as add_reflectometry_commands
from .smallangle_commands import add as add_small_angle_commands
from .total_commands import add as add_total_commands
from .combine_commands import add as add_combine_commands
from .diagnose_commands import add as add_fit_check
from .stacking_commands import add as add_stacking_command
from .supergroup_commands import add as add_symmetry_command
from .texture_commands import add as add_texture_command
from .magnetic_groups import identify
from .transform import symbol
from .energy import add as add_absorption
from .solvent import unlisted
from .solvent_commands import add as add_solvent_command
from .voids import add as add_voids_command
from .views import parameters, structures
from .wyckoff import wyckoff_letters

AXES = ("x1", "x2", "x3", "x4", "x5", "x6")


def phases(text):
    """0.25, or one number for each modulation vector: 0.25,0.5"""
    t = [float(v) for v in text.split(",")]
    return t[0] if len(t) == 1 else t


def show_model(st, title):
    if hasattr(st, "steps"):             # layers with stacking faults
        print("\n".join(st.report(title)))
        return
    print(f"{title}: {len(st.group)} operations, "
          f"V = {st.cell.volume:.2f} A^3"
          + (f", q = {np.round(st.q, 6).tolist()}" if st.group.modulated else ""))
    if st.magnetic and not st.group.modulated:
        name = magnetic_group(st)
        print(f"  magnetic group {name}" if name else "  (with spglib the magnetic group is named)")
    if st.group.commensurate:
        t0 = ", ".join(f"{v:g}" for v in np.atleast_1d(st.group.t0))
        print(f"  commensurate, t0 = {t0}: supercell {st.group.supercell.tolist()} of "
              f"{st.group.period} basic cells, with {len(st.group.section)} of the operations")
    for k, frame in enumerate(st.frames if st.subsystems else [], 1):
        print(f"  subsystem {k}: cell {np.round(frame.cell.parameters, 4).tolist()}, "
              f"q = {np.round(frame.group.q, 6).tolist()}")
    letters = wyckoff_letters(st)
    for k, a in enumerate(st.atoms):
        kinds = [n for n, on in (("displacive", len(a.disp)), ("ADP", len(a.U_mod)),
                                 ("occupational", len(a.occ_mod)), ("crenel", len(a.edges)),
                                 ("moment", len(a.moment_mod))) if on]
        print(f"  {a.label:6s} {a.element:5s} multiplicity {st.multiplicity(k):3d}  "
              + (f"Wyckoff {letters[k]}  " if letters[k] else "")
              + (f"subsystem {a.subsystem}  " if st.subsystems else "") +
              f"x = {np.round(a.x, 5).tolist()}"
              + (f"  {'mean ' if len(a.moment_mod) else ''}moment "
                 f"{np.round(a.moment, 3).tolist()} muB" if a.magnetic else "")
              + (f"  modulation: {', '.join(kinds)}" if kinds else "")
              + (f"; the moment is {moment_range(st, a)}" if len(a.moment_mod) else "")
              + (f"  anharmonic, {100 * st.negative_share(k):.1f} % of its density is negative"
                 if len(a.anharmonic) else "")
              + (f"  multipoles, charge {a.multipole.charge:+.3f}" if a.multipole else "")
              + (f"  {a.shell.atoms:g} atoms on a shell of {a.shell.radius:.4g} A" if a.shell
                 else ""))
    for b in st.bodies:
        print(f"  rigid body {', '.join(st.atoms[i].label for i in b.bodies[0])}, "
              f"{len(b.bodies) - 1} copies" if len(b.bodies) > 1 else
              f"  rigid body {', '.join(st.atoms[i].label for i in b.bodies[0])}")
        for line in b.report():
            print(f"    {line}")
    for r in st.riders:
        print(f"  {', '.join(st.atoms[i].label for i in r.hydrogens)} ride on "
              f"{st.atoms[r.pivot].label}: "
              + (f"{r.shape}, {r.distance:g} A" if r.shape else "U only")
              + (", free torsion" if r.free else "") + (", free length" if r.stretches else ""))
    if st.restraints:
        print(f"  {len(st.restraints)} blocks of restraints")


def show_data(data, stats):
    line = f"data: {stats['measured']} measured, {len(data)} used"
    if stats.get("omitted"):
        line += f", {stats['omitted']} left out by hand"
    if stats.get("weak"):
        line += f", {stats['weak']} left out as weak"
    if "R_int" in stats:
        line += f", R_int {stats['R_int']:.4f}, {stats['absent']} systematically absent"
        if stats["absent_mean_I_over_sigma"] is not None:
            line += f" with mean I/sigma {stats['absent_mean_I_over_sigma']:.2f}"
    print(line)


def show_sets(p, data, stats):
    """The data of a single crystal, one set or several."""
    for name, project in p.sets.items():
        waves = project.doc.get("wavelength")
        print(f"{name}: {project.doc.get('radiation', 'xray')}" + (f", {waves} A; " if waves else "; "),
              end="")
        show_data(data.sets[name], stats[name])
    if not p.sets:
        show_data(data, stats)
        if missing := unlisted(p.structure, data.H):
            print(f"NOTE: {missing}")
            answers.warn(missing)


def chosen_set(p, r, name):
    """The refinement of one of several sets of data, with the structure in its beam."""
    if not p.sets:
        if name:
            raise ValueError("--data chooses one of several sets of data; the project has one")
        return r
    if name is not None and name not in p.sets:
        raise ValueError(f"no data set '{name}' ({', '.join(p.sets)})")
    return r.illuminate(name)


def _hkl(h):
    if np.asarray(h).dtype.kind == "f":              # on a rod of a stacked phase
        return f"{h[0]:.0f} {h[1]:.0f} {h[2]:.3f}"
    return " ".join(map(str, h if h[-1] or len(h) < 4 else h[:3]))


def show_patterns(r, statistics):
    for pat, (name, s) in zip(r.patterns, statistics.items()):
        if "crystal" in s:
            print(f"{name}: a crystal of {pat.phase}, {pat.radiation}, {len(pat.x)} reflections, "
                  f"{s['n_observed']} of them observed; R1 {s['R1']:.4f}, wR2 {s['wR2']:.4f}, "
                  f"S {s['goof']:.2f}")
            if len(s["by_order"]) > 1:
                print("  " + ", ".join(f"m {m}: {v['n']} reflections, R1 {v['R1']:.4f}"
                                       for m, v in s["by_order"].items()))
            continue
        print(f"{name}: {pat.radiation}, {len(pat.x)} points {pat.x[0]:g}-{pat.x[-1]:g} {pat.unit}; "
              f"Rwp {s['Rwp']:.4f}, Rp {s['Rp']:.4f}, background-corrected Rwp {s['cRwp']:.4f}, "
              f"Durbin-Watson d {s['durbin_watson']:.2f}")
        if "difference" in s:
            show_difference(pat, s["difference"])
        for phase, v in s["phases"].items():
            told = [] if "R_Bragg" not in v else [f"{v['reflections']} reflections",
                                                  f"R_Bragg {v['R_Bragg']:.4f}"]
            if "weight_fraction" in v:
                told.append(f"weight fraction {v['weight_fraction']:.4f}")
            if told:
                print(f"  {phase}: {', '.join(told)}")
            for kind, (size, strain) in getattr(pat, "microstructure", lambda _: {})(phase).items():
                print(f"    {kind} broadening: " + ", ".join(
                    ([f"crystallite size {size:.4g} nm"] if size else [])
                    + ([f"strain {strain:.3g} %"] if strain else [])))
            if "strain" in v:
                (low, a), (high, b) = v["strain"]
                print(f"    anisotropic strain from {low:.3g} % for {_hkl(a)} to {high:.3g} % for "
                      f"{_hkl(b)}")


def show_difference(pat, d):
    print("  a difference: " + "; ".join(pat.difference.told(pat.unit)))
    print(f"  R factors are those of the magnetic part alone; the misfit is {d['rms_misfit']:.2f} "
          f"esds on average, and {d['rms_without_moments']:.2f} without any moment")
    if abs(d["asked"] - d["times"]) > max(.02 * d["times"], 5 * d["asked_esd"]):
        said = (f"{pat.name or 'the difference'}: the nuclear lines vanish best with "
                f"{d['asked']:.3f} times {d['file']}, not {d['times']:g}: were both measured for "
                "the same time? (magnetic intensity on top of nuclear lines does the same)")
        print("  " + said)
        answers.warn(said)


def refine_powder(args, p):
    for ph in p.phases:
        show_model(ph.structure, ph.name + (" (Le Bail)" if ph.lebail else ""))
    r = p.refinement()

    def report(k, released, res):
        print(f"stage {k + 1}, {', '.join(released)}: Rwp {res.Rwp:.4f} after {res.cycles} cycles")
    res = r.refine(cycles=args.cycles or p.settings.get("cycles", 50), report=report)
    print(f"{'converged' if res.converged else 'NOT CONVERGED'}: Rwp {res.Rwp:.4f}, "
          f"Rexp {res.Rexp:.4f}, S {res.goof:.3f}, {res.n_data} points, "
          f"{res.n_parameters} parameters, max shift/esd {res.max_shift:.3f}")
    show_patterns(r, res.patterns)
    show_values(res, r.ridden())
    note_patterns(r, res.patterns)
    for ph in r.phases:
        if not ph.lebail and not ph.stacked:
            show_charges(ph.structure)
        if ph.texture is not None:
            J, esd = r.texture_index(ph)
            print(f"{ph.name}: texture index J {number(J, esd) if esd else f'{J:.3f}'}")
    note_fit(r, res, {ph.name: ph.structure for ph in r.phases if not ph.lebail})
    print("wrote " + ", ".join(write_powder(p, r, res, output_name(args), args.plot)))
    return 0 if res.converged else 1


def write_powder(p, r, res, out, plot=False):
    """The refined project and what belongs to it, with names that start with `out`."""
    dump(with_paths(p.updated(r), p.folder, out.parent), f"{out}.yaml")
    written = [f"{out}.yaml"]
    title = p.doc.get("title", out.name)
    for ph in r.phases:
        if not ph.lebail and not ph.stacked:
            written.append(f"{out}_{ph.name}.cif")
            write_powder_cif(written[-1], ph, res, title, Geometry.of(r, ph))
    start = 0
    for i, pat in enumerate(r.patterns):
        yc = r.yc[start:start + len(pat.x)]
        start += len(pat.x)
        base = f"{out}_{pat.name}" if len(r.patterns) > 1 else str(out)
        if hasattr(pat, "table"):
            written.append(f"{base}.hkl.txt")
            np.savetxt(written[-1], pat.table(yc), fmt="%d " * pat.data.H.shape[1] + "%.6g %.6g %.6g",
                       header="indices, observed and calculated intensity, sigma")
            if plot:
                written.append(f"{base}.png")
                plot_crystal(written[-1], pat.data.H, pat.y, pat.sigma, yc)
            continue
        written.append(f"{base}.profile.txt")
        np.savetxt(written[-1], np.column_stack([pat.x, pat.y, yc, pat.background_curve(),
                                                 pat.sigma]),
                   fmt="%.5f %.4f %.4f %.4f %.4f", header=f"{pat.axis_name} observed calculated "
                   "background sigma")
        for ph in () if pat.signed else r.phases_in(pat):
            t = r.reflection_table(i, ph, yc, esd=False)
            written.append(f"{base}_{ph.name}.hkl.txt")
            np.savetxt(written[-1], np.column_stack([t["H"], t["m"], t["d"], t["position"],
                                                     t["Io"], t["Ic"]]),
                       fmt=_index_format(t) + " %.6f %.5f %.6g %.6g",
                       header=f"{_letters(t['H'])} multiplicity d {pat.axis_name} |F|^2_observed "
                              "|F|^2_calculated")
        if plot:
            written.append(f"{base}.png")
            plot_pattern(written[-1], r, i, yc)
    return written


def show_values(res, ridden=(), silent=()):
    width = max(14, *(len(n) for n, e in res.esds.items() if e > 0))
    for group in res.singular:
        print(f"  the data do not determine a combination of: {', '.join(group)}")
    for name, value in res.at_bounds.items():
        print(f"  {name:{width}s} {value:.6g}, held at its bound")
    for name, value in res.values.items():
        if res.esds[name] > 0 and name not in ridden and name not in silent:
            note = ", it acts only by its square" if name in res.by_square else ""
            print(f"  {name:{width}s} {number(value, res.esds[name])}{note}")
    if ridden:
        print(f"  and {len(ridden)} parameters that ride")
    if res.restraints:
        print("restraints: target, value, esd, deviation over esd")
        width = max(len(what) for what, *_ in res.restraints)
        for what, target, value, esd in res.restraints:
            print(f"  {what:{width}s} {target:9.4f} {value:9.4f} {esd:8.4g} "
                  f"{(value - target) / esd:6.2f}")


def show_charges(st):
    for a in st.atoms:
        if a.shell:
            line = f"{a.label}: {a.shell.atoms:g} atoms on a shell of {a.shell.radius:.4f} A"
            if a.shell.lmax:
                low, high, below = a.shell.extremes(st.cell)
                line += "; density over its mean " + ", ".join(
                    f"{v:.2f} along [{' '.join(map(str, d))}]" for v, d in (low, high)) \
                    + (f"; negative on {100 * below:.1f} % of it" if below > 5e-4 else "")
            print(line)
    atoms = [a for a in st.atoms if a.multipole]
    if atoms:
        print("charges: " + ", ".join(f"{a.label} {a.multipole.charge:+.3f}" for a in atoms))


def show_frames(r, Ic):
    """What dynamical scattering has besides the atoms; returns the names that need no line."""
    table = [t for t in r.frame_table(Ic) if t[2]]
    values = np.array([t[3] for t in table])
    worst = max(table, key=lambda t: t[3])
    print(f"{len(r.frames)} frames, {len(r.data)} of their reflections within the limits; {r.experiment.shape} "
          f"{r.extra['thickness']:.1f} A thick; R1 of a frame: median {np.median(values):.4f}, "
          f"worst {worst[3]:.4f} (frame {worst[0]})")
    turns = np.array([[r.extra[f"turn{k}{c}"] for c in "ab"] for k in r.frames
                      if f"turn{k}a" in r.extra])
    if len(turns):
        size = np.hypot(*turns.T)
        print(f"the frames are turned by up to {size.max():.3f} degrees, {np.median(size):.3f} in "
              "the median")
    return {f"frame{k}" for k in r.frames} | {f"turn{k}{c}" for k in r.frames for c in "ab"}


def dynamical_refinement(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject) or not p.experiment:
        raise ValueError(f"{args.project} has no 'dynamical' block")
    data, stats = p.reflections()
    show_sets(p, data, stats)
    return p, p.refinement(data)


def with_one_set(p, what):
    if getattr(p, "sets", None):
        raise ValueError(f"{what} takes one set of data, and this project has {len(p.sets)}: "
                         "make a project of one of them")


def beside(p, doc, path):
    """Write a project that uses the same data file from another folder."""
    dump(with_paths(doc, p.folder, Path(path).parent), path)
    print(f"wrote {path}")


def thickness(args):
    p, r = dynamical_refinement(args)
    if not 0 < args.low < args.high or not args.step > 0:
        raise ValueError("--from and --to are thicknesses in A, the lower one first")
    steps = max(int(np.ceil((args.high - args.low) / args.step)), 2)
    grid, wR = r.best_thickness(args.low, args.low + steps * args.step, steps + 1)
    print("thickness/A   wR2")
    for t, v in zip(grid, wR):
        print(f"{t:10.1f}  {v:.4f} " + "*" * int(round(60 * v / wR.max())))
    Ic = r.calculate()[0]
    s = r.statistics(Ic)
    print(f"best {r.extra['thickness']:.1f} A: R1 {s['R1']:.4f}, wR2 {s['wR2']:.4f}, before "
          "refinement of the structure")
    show_frames(r, Ic)
    if args.output:
        beside(p, p.updated(r), args.output)
    return 0


def hand_by_dispersion(args, p):
    """Both hands refined against Friedel opposites that are kept apart, and Flack's parameter."""
    with_one_set(p, "`hand`")
    if not p.doc.get("data"):
        raise ValueError("the project has no 'data' block")
    data = {**p.doc["data"], "friedel": False}
    inverse = other_hand(p.doc, p.structure)
    cycles = p.settings.get("cycles", 50)

    def refined(doc):
        q = Project({**doc, "data": data}, p.folder)
        refl, _ = q.reflections()
        r = q.refinement(refl)
        return r, r.refine(cycles=cycles)
    for name, doc in ("this hand", p.doc), ("the other", inverse):
        r, res = refined(doc)
        print(f"{name}: R1 {res.R1:.4f}, wR2 {res.wR2:.4f}, S {res.goof:.3f}, {res.n_data} "
              "reflections" + ("" if res.converged else "  NOT CONVERGED"))
        if name == "this hand" and (f := by_quotients(r)):
            print(f"Flack's parameter from {f.pairs} quotients of Friedel opposites: "
                  f"{number(f.x, f.esd)}: {f.verdict()}")
    settings = p.doc.get("refine") or {}
    if not settings.get("twin") and not str(data.get("format")).endswith("5"):
        d = p.structure.group.dimension
        twin = {"laws": [(-np.eye(d, dtype=int)).tolist()], "fractions": [0.5]}
        res = refined({**p.doc, "refine": {**settings, "twin": twin}})[1]
        x, esd = res.values["twin2"], res.esds["twin2"]
        print(f"share of the other hand (Flack's parameter): {number(x, esd)}: "
              + ("the data do not tell the hands apart" if not 0 < esd < .15 else
                 "this hand" if abs(x) < 4 * esd else "the other hand" if abs(x - 1) < 4 * esd
                 else "a twin of both hands, whose law is the inversion"))
    if args.output:
        beside(p, inverse, args.output)
    return 0


def hand(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        raise ValueError("a powder does not tell the two hands of a structure apart")
    if not p.experiment:
        return hand_by_dispersion(args, p)
    p, r = dynamical_refinement(args)
    inverse = other_hand(p.doc, p.structure)
    both, nearer, z = r.compare_hands()
    for name, (wR2, R1, t), n in zip(("this hand", "the other"), both, nearer):
        print(f"{name}: R1 {R1:.4f}, wR2 {wR2:.4f}, thickness {t:.1f} A, nearer to the data on "
              f"{n} reflections")
    print(f"counting reflections favours {'this' if z > 0 else 'the other'} hand by {abs(z):.1f} "
          "standard deviations; above 3 it is hardly chance. Compare after refining both.")
    if args.output:
        beside(p, inverse, args.output)
    return 0


def output_name(args):
    return Path(args.output or Path(args.project).with_suffix("").as_posix() + "_refined")


def refine(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        if args.anisotropic:
            raise ValueError("--anisotropic is for crystals: a powder project names six U in the "
                             "atom and in 'free'")
        if not p.phases:
            raise ValueError("this project has no phase: `lines` fits it, and `cell` finds one")
        return refine_powder(args, p)
    if args.anisotropic:
        p = Project(with_tensors(p.doc, p.structure.cell, args.anisotropic), p.folder)
    st = p.structure
    show_model(st, p.doc.get("title", "project"))
    data, stats = p.reflections()
    show_sets(p, data, stats)

    def fitted(data):
        r = p.refinement(data)
        r.on_cycle = lambda h: print(
            f"  cycle {h['cycle']:3d}  R1 {h['R1']:.4f}  wR2 {h['wR2']:.4f}  S {h['goof']:.3f}"
            f"  max shift/esd {h['max_shift_over_esd']:.3f} {h['parameter']}", flush=True)
        return r, r.refine(cycles=args.cycles or p.settings.get("cycles", 50))
    rounds = None
    if p.doc.get("hirshfeld"):
        from .hirshfeld import Rounds
        rounds = Rounds(p)
        r, res = rounds.run(data, fitted, lambda text: print(text, flush=True))
        res.converged = bool(res.converged and rounds.converged)
        if not rounds.converged:
            answers.warn(f"the last round of densities moved the structure by {rounds.shift:.2f} esds: go on "
                         "from the refined project, or allow more 'rounds'")
        rounds.note()
    else:
        r, res = fitted(data)
    print(f"{'converged' if res.converged else 'NOT CONVERGED'}: R1 {res.R1:.4f} "
          f"({res.n_observed} observed), wR2 {res.wR2:.4f}, S {res.goof:.3f}, "
          f"{res.n_data} reflections, {res.n_parameters} parameters")
    for m, s in res.by_order.items():
        if len(res.by_order) > 1:
            name = m if st.subsystems else f"|m| = {m}" if st.group.d == 1 else f"m = +-{m}" if any(m) else "main"
            print(f"  {name}: R1 {s['R1']:.4f} ({s['observed']} observed of {s['n']})")
    for name, s in res.sets.items():
        print(f"  {name}: R1 {s['R1']:.4f} ({s['n_observed']} observed of {s['n']}), "
              f"wR2 {s['wR2']:.4f}, S {s['goof']:.3f}")
    if p.experiment or len(r.data) != len(data):
        data = r.data
    if r.weakened:
        print(f"  {r.weakened} reflections left out that extinction weakens to less than "
              f"{r.least:g} of their intensity")
    if r.outlying:
        print(f"  {len(r.outlying)} outliers left out: h k l, batch, Io, Ic, esds apart")
        for h, batch, Io, Ic, apart in sorted(r.outlying, key=lambda o: -abs(o[4]))[:20]:
            print("    " + " ".join(f"{k:3g}" for k in h) +
                  f"  {batch:3d}  {Io:10.4g} {Ic:10.4g} {apart:7.1f}")
    show_values(res, r.ridden(), show_frames(r, res.Ic) if p.experiment else ())
    show_full_sites(p)
    show_charges(r.structure)
    if not (p.experiment or p.sets):
        show_last_words(r, res)
    note_fit(r, res, {"": r.structure})
    answers.note(sets=res.sets, by_order={str(m): v for m, v in res.by_order.items()},
                 outliers_left_out=len(r.outlying))
    extra = []
    if args.plot:
        extra.append(f"{output_name(args)}.png")
        plot_crystal(extra[0], r.data.H, r.data.I, r.data.sigma, res.Ic)
    if rounds:
        from .hirshfeld import save
        extra.append(f"{output_name(args)}_densities.npz")
        save(extra[-1], p.structure)
        path = Path(extra[-1]).resolve()
        p.doc["hirshfeld"] = {**(p.doc["hirshfeld"] if isinstance(p.doc["hirshfeld"], dict) else {}),
                              "file": path.name if path.parent == Path(p.folder).resolve() else str(path)}
    print("wrote " + ", ".join(write_crystal(p, r, res, output_name(args), data) + extra))
    return 0 if res.converged else 1


def show_last_words(r, res):
    """Flack's parameter from the quotients of Friedel opposites, and weights for the next run."""
    if res.converged:
        res.flack, res.suggested_weights = by_quotients(r), better_weights(r, res.Ic)
    if f := res.flack:
        print(f"Flack's parameter from {f.pairs} quotients of Friedel opposites: "
              f"{number(f.x, f.esd)}: {f.verdict()}"
              + (f" ({f.left_out} far off, left out)" if f.left_out else ""))
        answers.note(flack={"x": f.x, "esd": f.esd, "pairs": f.pairs, "verdict": f.verdict()})
    if res.suggested_weights:
        now = " ".join(f"{v:g}" for v in r.weights)
        print("weights that treat weak and strong reflections alike: "
              f"{' '.join(f'{v:g}' for v in res.suggested_weights)} (now {now})")
        answers.note(suggested_weights=list(res.suggested_weights))


def write_crystal(p, r, res, out, data):
    """The refined project, its CIF and the intensities."""
    dump(with_paths(p.updated(r), p.folder, out.parent), f"{out}.yaml")
    write_cif(f"{out}.cif", p.structure, res, p.doc.get("title", out.name), p.cell_esd,
              Geometry.of(r, cell_esd=p.cell_esd), difference_density(chosen_set(p, r, None)))
    lists = [(f"{out}{'-' * bool(p.sets)}{name}.fcf.txt", d, rows) for name, d, rows in (
        [(name, data.sets[name], r.rows[name]) for name in p.sets] or [("", data, slice(None))])]
    for name, d, rows in lists:
        write_free(name, d, res.Ic[rows], "h k l m Io sigma Ic")
    return [f"{out}.yaml", f"{out}.cif", *(name for name, *_ in lists)]


def series(args):
    s = Series.load(args.series, args.output)
    label = s.name + (f" ({s.unit})" if s.unit else "")
    table = s.output / "series.csv"
    if not args.table:
        patterns = []

        def report(p, r):
            print(f"{s.name} {p.value:g} {s.unit}".rstrip() + f": {'Rwp' if s.powder else 'wR2'} "
                  f"{p.figure:.4f}, S {p.goof:.3f}, from {p.source}"
                  + (f", at its bound: {', '.join(r.names[k] for k in r.at_bound)}"
                     if r.at_bound else "")
                  + ("" if p.converged else "  NOT CONVERGED"), flush=True)
            answers.note(points=[{s.name: p.value, "Rwp" if s.powder else "wR2": p.figure,
                                  "S": p.goof, "converged": bool(p.converged),
                                  "at_bounds": [r.names[k] for k in r.at_bound]}])
            if not p.converged:
                answers.warn(f"{s.name} {p.value:g} has not converged")
            if s.powder:
                pat = r.patterns[0]
                patterns.append((p.value, pat.x, pat.y, r.yc[:len(pat.x)], pat))
        points = s.run(report)
        s.table()
        print(f"wrote {len(points)} projects and {table}")
        if patterns:
            patterns.sort(key=lambda p: p[0])
            path = s.output / "patterns.png"
            plot_stack(path, [p[:4] for p in patterns], patterns[0][4], label)
            print(f"wrote {path}")
    values = read_table(table)
    x, curves, done = values[s.name], {}, []
    if s.doc.get("formulas") or s.doc.get("fits"):
        out, done = s.functions(values)
        for n in s.doc.get("formulas") or {}:
            values |= {str(n): out.values[str(n)], f"esd {n}": out.esds[str(n)]}
        curves = {n: c for f in done for n, c in f.curves.items()}
    measured = [n for n in values if f"esd {n}" in values]
    names = [] if args.plot else [*map(str, s.doc.get("formulas") or {}),
                                  *(n for n in curves if n not in (s.doc.get("formulas") or {}))]
    for pattern in args.plot or s.doc.get("plot") or [f"*{c}" for c in (*CELL, "V")] + ["figure"]:
        hits = [n for n in (*measured, "figure", "goof") if fnmatchcase(n, pattern)
                and (args.plot or s.doc.get("plot") or n == "figure" or n.split(":")[-1]
                     in (*CELL, "V"))]
        if not hits and (args.plot or s.doc.get("plot")):
            raise ValueError(f"no column '{pattern}' in {table}")
        names += [n for n in hits if n not in names]
    path = s.output / "series.png"
    plot_series(path, values, names, label, curves)
    print(f"wrote {path}: {', '.join(names)}")
    for f in done:
        print("\n".join(described(f)))
    lines = [(n, expansion(x, values[n], values[f"esd {n}"])) for n in measured
             if n.split(":")[-1] in ("a", "b", "c", "V")]
    lines = [(n, v) for n, v in lines if v]
    if lines:
        print(f"mean relative change per {s.unit or 'unit'} of {s.name}, from a straight line, in "
              "1e-6:")
        for n, (slope, esd) in lines:
            print(f"  {n:14s} {number(slope * 1e6, esd * 1e6)}")
    return 0 if args.table or all(p.converged for p in points) else 1


def simulate(args):
    p = Project.load(args.project)
    options, measured = {}, None
    if isinstance(p, Project):
        if p.sets and args.measured:
            raise ValueError("--measured needs a project with one set of data")
        if args.measured:
            measured, _ = p.reflections()
            if measured.components is not None:
                raise ValueError("--measured: the intensities of a twin are not those of one "
                                 "crystal; separate them first")
        if args.pairs and (args.measured or args.wavelength or args.order is not None):
            raise ValueError("--measured, --wavelength and --order are not for --pairs")
        options = {"radiation": args.radiation, "qmax": args.qmax, "pairs": args.pairs,
                   "magnetic": args.magnetic,
                   "wavelength": args.wavelength, "width": args.width, "order": args.order}
    elif (args.measured or args.wavelength or args.radiation or args.order is not None
          or args.pairs or args.qmax or args.magnetic):
        raise ValueError("--measured, --wavelength, --radiation, --order, --pairs and --qmax are "
                         "for single-crystal projects; a powder project says these things itself")
    weights = {}
    for text in args.weight or ():
        name, _, share = text.rpartition("=")
        try:
            weights[name] = float(share)
        except ValueError:
            raise ValueError(f"--weight {text}: write PHASE=SHARE") from None
    s = Simulation(p, args.range, args.step, args.peak, args.background, args.noise, measured,
                   weights, **options)
    r = s.refinement
    out = Path(args.output) if args.output else Path(args.project).with_name(
        Path(args.project).stem + "_simulated")
    written = []
    for i, (pat, curve) in enumerate(zip(r.patterns, s.curves)):
        base = f"{out}_{pat.name}" if len(r.patterns) > 1 else str(out)
        np.savetxt(f"{base}.xy", np.column_stack([pat.x, pat.y, pat.sigma]),
                   fmt="%.5f %.6g %.6g")
        plot_simulation(f"{base}.png", r, i, curve, args.noise is not None)
        written += [f"{base}.xy", f"{base}.png"]
        print(f"{pat.name or 'pattern'}: {len(pat.x)} points, {pat.x[0]:g} to {pat.x[-1]:g} "
              f"{pat.unit}")
        for ph in () if pat.signed else r.phases_in(pat):
            t = r.reflection_table(i, ph, curve, esd=False)
            path = f"{base}_{ph.name}.hkl.txt" if len(r.phases) > 1 else f"{base}.hkl.txt"
            np.savetxt(path, np.column_stack([t["H"], t["m"], t["d"], t["position"], t["Ic"]]),
                       fmt=_index_format(t) + " %.6f %.5f %.6g",
                       header=f"{_letters(t['H'])} multiplicity d {pat.axis_name} |F|^2")
            written.append(path)
            print(f"  {ph.name}: {len(t['m'])} reflections; the strongest peaks")
            area = np.asarray(r.parts[i, ph.name][0].sum(0)).ravel()
            area = (area * r.parts[i, ph.name][1])[_places(t["H"], r.peaks[i, ph.name].H)]
            for k in np.argsort(-area)[:10]:
                print(f"    {_hkl(t['H'][k]):16s} d {t['d'][k]:8.4f}  {t['position'][k]:10.3f}  "
                      f"{100 * area[k] / area.max():6.1f}")
    if s.missing:
        print(f"{s.missing} reflections were not measured and are missing in the pattern")
    print("wrote " + ", ".join(written))
    return 0


def _index_format(table):
    """How the indices and the multiplicities of a reflection table are written: l and the
    multiplicity of a stacked phase are no whole numbers."""
    H = table["H"]
    if H.dtype.kind == "f":
        return "%4d %4d %9.4f %4d %9.6f"
    return " ".join(["%4d"] * (H.shape[1] + 1))


def _letters(H):
    return " ".join("hklmnp"[:H.shape[1]])


def _places(some, every):
    """Where the rows of `some` are in `every`."""
    at = {tuple(h): k for k, h in enumerate(every.tolist())}
    return [at[tuple(h)] for h in some.tolist()]


def layer(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        raise ValueError("layers are for single crystals")
    st, plane = p.structure, Layer.named(args.plane)
    seen = made = None
    if p.doc.get("data") and not args.only_calculated:
        seen = measured(p, plane, args.thickness, args.raw)
    elif args.raw:
        raise ValueError("--raw needs measured data")
    if args.calculated or seen is None:
        if not st.atoms:
            raise ValueError("the project has no atoms to calculate from")
        smax, order = args.stol, args.order
        if seen is not None and len(seen.H):
            smax = smax or st.cell.stol(st.group.scattering(seen.H)).max() + 1e-6
            order = seen.order.max() if order is None else order
        made = calculated(st, plane, smax or 0.6, (int(st.group.modulated) if order is None else
                                                   int(order)), args.thickness)
        if seen is not None:
            at = {tuple(h): i for h, i in zip(seen.H.tolist(), seen.I)}
            both = np.array([(at[h], i) for h, i in zip(map(tuple, made.H.tolist()), made.I)
                             if h in at]).reshape(-1, 2)
            if both[:, 1].sum() > 0:
                made.I = made.I * max(both[:, 0].sum(), 0) / both[:, 1].sum()
    out = args.output or str(Path(args.project).with_name(
        f"{Path(args.project).stem}_{args.plane.strip().replace('/', '-')}"))
    plot_layer(f"{out}.png", plane, st.cell, seen, made, p.doc.get("title", ""))
    for name, spots in (("measured", seen), ("calculated", made)):
        if spots is None:
            continue
        orders, counts = np.unique(spots.order, return_counts=True)
        print(f"{name}: {len(spots.H)} places in {args.plane}" + "".join(
            f", {n} of order {m}" for m, n in zip(orders, counts) if m))
        rows = [spots.H, spots.I] + ([spots.sigma] if spots.sigma is not None else [])
        np.savetxt(f"{out}_{name}.txt", np.column_stack(rows),
                   fmt=" ".join(["%4d"] * spots.H.shape[1]) + " %.6g" * (len(rows) - 1),
                   header=f"{_letters(spots.H)} intensity" + " sigma" * (len(rows) - 2))
        print(f"wrote {out}_{name}.txt")
    print(f"wrote {out}.png")
    return 0


def difference_density(r):
    """(lowest, highest, rms) of the difference map in which weak reflections count less; None if
    it cannot be made."""
    try:
        A = crystal_amplitudes(r)
        found = []
        for amplitudes in A, A.calmed():
            m = Map(r.structure, amplitudes)
            rho = m.grid(m.shape())
            found.append((rho.min(), rho.max(), m.rms))
    except ValueError as e:
        print(f"no difference map: {e}")
        return None
    all_alike, calm = (f"{low:.3g} to {high:.3g}, rms {rms:.3g} {m.unit}"
                       for low, high, rms in found)
    print(f"difference density {all_alike}; if weak reflections count less, {calm}")
    return found[1]


def place_of(items, one):
    """Where an object stands in a list; `index` would compare the arrays in it."""
    return next(k for k, item in enumerate(items) if item is one)


def moment_range(structure, atom):
    sizes = moment_sizes(structure, atom)
    return (f"{sizes.min():.3f} to {sizes.max():.3f} muB from place to place, "
            f"root mean square {np.sqrt((sizes**2).mean()):.3f}")


def pick(items, name, what):
    """The item called `name`, or the only one."""
    if name is None:
        if len(items) == 1:
            return items[0]
        raise ValueError(f"choose a {what} with --{what}: {', '.join(i.name for i in items)}")
    for item in items:
        if item.name == name:
            return item
    raise ValueError(f"no {what} '{name}' ({', '.join(i.name for i in items)})")


def ordinary_phase(phases, name, lebail=False):
    """The phase called `name`, or the only one, that has atoms in a cell: not one stacked of
    layers, and one whose intensities are extracted only if `lebail`."""
    return pick([ph for ph in phases if ph.structure.atoms and not ph.stacked
                 and (lebail or not ph.lebail)], name, "phase")


def atom_index(st, label):
    for k, a in enumerate(st.atoms):
        if a.label == label:
            return k
    raise ValueError(f"no atom '{label}'")


def place(st, text):
    """Fractional coordinates from an atom label, x,y,z, or an atom moved by an operation as
    `distances` prints it, Ag1:-y,x-y,z+1/3."""
    if ":" in text:
        import gemmi
        label, operation = text.split(":", 1)
        return np.array(gemmi.Op(operation).apply_to_xyz(st.atoms[atom_index(st, label)].x.tolist()))
    if "," not in text:
        return st.atoms[atom_index(st, text)].x
    try:
        x = np.array([float(v) for v in text.split(",")])
    except ValueError:
        x = np.zeros(0)
    if len(x) != 3:
        raise ValueError(f"'{text}' is neither an atom, nor x,y,z, nor an atom and an operation "
                         "such as Ag1:-y,x-y,z+1/3")
    return x


def coefficients(args):
    """The structure and the amplitudes that the options --phase, --pattern and --data name."""
    return _amplitudes(Project.load(args.project), args.phase, args.pattern, args.data)


def _amplitudes(p, phase=None, pattern=None, data=None):
    if isinstance(p, PowderProject):
        r = p.refinement()
        phase = ordinary_phase(r.phases, phase)
        pattern = pick([pat for pat in r.patterns if phase in r.phases_in(pat)
                        and not pat.signed], pattern, "pattern")
        return phase.structure, powder_amplitudes(r, place_of(r.patterns, pattern), phase)
    r = chosen_set(p, p.refinement(p.reflections()[0]), data)
    return p.structure, crystal_amplitudes(r)


def check_map(args):
    if args.span is not None and not args.span > 0 or args.grid is not None and not args.grid > 0:
        raise ValueError("--span and --grid are lengths in Angstrom")
    if args.peaks < 0:
        raise ValueError("--peaks cannot be negative")
    if args.at and not args.section:
        raise ValueError("--at places a --section")


def supercell_note(m, st):
    if m.structure is not st:
        print(f"the map is of the supercell {st.group.supercell.tolist()}")
        for a in m.structure.atoms:
            print(f"  {a.label:8s} {np.round(a.x, 5).tolist()}")


def list_peaks(args, m, shape, rho, signed):
    signs = [("highest maxima", 1)] + ([("deepest minima", -1)] if signed else [])
    for title, sign in signs if args.peaks else ():
        print(f"{title}:")
        axes = "".join(f"{c:>9s}" for c in AXES[:len(shape)])
        print(f"      {axes}   density  /rms  nearest atom")
        for k, peak in enumerate(m.peaks(args.peaks, shape, sign, rho), 1):
            near = (f"{peak['atom']} at {peak['distance']:.3f} A" if peak["atom"] else "")
            print(f"  {k:3d} " + "".join(f"{v:9.4f}" for v in np.round(peak["x"], 4) + 0.0)
                  + f" {peak['height']:9.4g} {peak['sigma']:5.1f}  {near}")


def draw_map(args, m, shape):
    """The files of --map, --plane and --section."""
    st = m.structure
    base = f"{args.output or Path(args.project).with_suffix('').as_posix()}_{m.kind}"
    span = {} if args.span is None else {"span": args.span}
    if args.map:
        write_map(args.map, m, shape, args.t)
        print(f"wrote {args.map}")
    if args.plane:
        first, second, third = (place(st, v) for v in args.plane)
        path = f"{base}_plane.png"
        plot_plane(path, m, (first + second + third) / 3, (second - first) @ st.cell.direct,
                   (third - first) @ st.cell.direct, t=args.t, title=" ".join(args.plane), **span)
        print(f"wrote {path}")
    if args.section:
        path = f"{base}_{args.section.replace(',', '')}.png"
        axes = args.section.split(",")
        if len(axes) != 2 or axes[0] == axes[1] or not set(axes) <= set(AXES[:3 + st.group.d]):
            raise ValueError(f"--section needs two of {', '.join(AXES[:3 + st.group.d])}, such as "
                             "x1,x4")
        a, b = sorted(int(v[1]) - 1 for v in axes)
        at = args.at or st.atoms[0].label
        centre = place(st, at)
        if b > 2:
            if not m.superspace:
                raise ValueError(f"there are no satellites, so nothing depends on {AXES[b]}")
            if a > 2:
                raise ValueError("--section needs one of x1, x2 and x3")
            plot_superspace(path, m, centre, a, title=at, internal=b - 3, t=args.t, **span)
        else:
            plot_plane(path, m, centre, st.cell.direct[a], st.cell.direct[b], t=args.t,
                       title=f"{at}, {args.section}", **span)
        print(f"wrote {path}")


def fourier(args):
    check_map(args)
    st, A = coefficients(args)
    m = Map(st, A, args.type, args.stol)
    supercell_note(m, st)
    shape = m.shape(args.grid)
    rho = m.grid(shape)
    print(f"{m.kind} density, {len(m.H)} coefficients up to sin(theta)/lambda = {m.stol:.3f}, "
          f"{' x '.join(map(str, shape))} points")
    print(f"lowest {rho.min():.4g}, highest {rho.max():.4g}, rms {m.rms:.4g} {m.unit}")
    list_peaks(args, m, shape, rho, m.kind == "difference")
    draw_map(args, m, shape)
    return 0


def entropy(args):
    from .entropy import GRID, Entropy, write_baymem
    check_map(args)
    st, A = coefficients(args)
    step = args.grid or GRID
    if args.baymem:
        shape, n = write_baymem(args.baymem, st, A, Path(args.project).stem, step, args.stol,
                                args.weighting, args.aim)
        print(f"wrote {args.baymem}: {n} reflections, {' x '.join(map(str, shape))} points")
        return 0
    m = Entropy(st, A, step, args.prior, args.aim, args.stol, args.weighting)
    supercell_note(m, st)
    print(f"maximum-entropy density from {len(m.seen.F)} independent reflections up to "
          f"sin(theta)/lambda = {m.stol:.3f}, {' x '.join(map(str, m.shape_))} points")
    if not m.lam:
        print(f"the reference density itself agrees with the data: chi^2/N = {m.chi2:.3f}")
    else:
        print(f"chi^2/N = {m.chi2:.3f}, entropy {m.entropy:.4f}")
    if not m.reached:
        print(f"NOTE: no sensible density comes much closer to the data; {args.aim:g} was wanted. "
              "The uncertainties are too small, or the model's scale or phases are off")
    deviation = abs(m.seen.F - m.F) / m.seen.sigma
    k = int(deviation.argmax())
    print(f"largest deviation {deviation[k]:.1f} sigma, reflection "
          + " ".join(map(str, m.seen.H[k][:len(m.shape_)])))
    print(f"lowest {m.rho.min():.4g}, highest {m.rho.max():.4g} {m.unit}")
    list_peaks(args, m, m.shape_, m.rho, len(m.channels) > 1)
    draw_map(args, m, m.shape_)
    return 0


def probability(args):
    """j.p.d.f. maps and one-particle potentials."""
    p = Project.load(args.project)
    if args.span is not None and not args.span > 0 or args.grid is not None and not args.grid > 0:
        raise ValueError("--span and --grid are lengths in Angstrom")
    if isinstance(p, PowderProject):
        st = ordinary_phase(p.phases, args.phase).structure
    else:
        st = p.structure
    m = Probability(st, args.atoms and args.atoms.split(","), args.t, args.temperature)
    if m.structure is not st:
        st = m.structure
        print(f"in the supercell the atoms are {', '.join(a.label for a in st.atoms)}")
    for i, a in enumerate(st.atoms):
        if a.label in m.labels and len(a.anharmonic):
            print(f"{a.label}: {100 * st.negative_share(i):.1f} % of the density is negative"
                  + ("" if st.negative_share(i) < 0.05 else
                     ": the anharmonic terms describe no real motion"))
    top = m.top or m.highest()
    print(f"the highest probability is {top:.4g} /A^3")
    base = args.output or Path(args.project).with_suffix("").as_posix()
    span = {} if args.span is None else {"span": args.span}

    def where(text):
        """A place, with the displacement of an atom of a modulated structure."""
        x = place(st, text)
        if "," in text or not m.superspace:
            return x
        i = atom_index(st, text)
        state = next(m._state(k, k.x) for k in m.images_of(i))
        if state is None:
            raise ValueError(f"{text} does not exist at this t")
        return state[0]
    if args.map:
        shape = m.shape(args.grid)
        write_map(args.map, m, shape, args.t)
        print(f"wrote {args.map}, {' x '.join(map(str, shape))} points")
    if args.plane:
        first, second, third = (where(v) for v in args.plane)
        centre = where(args.at) if args.at else (first + second + third) / 3
        path = f"{base}_{m.kind}_plane.png"
        plot_plane(path, m, centre, (second - first) @ st.cell.direct,
                   (third - first) @ st.cell.direct, t=args.t, title=" ".join(args.plane), **span)
        print(f"wrote {path}")
    if args.path:
        if len(args.path) < 2:
            raise ValueError("--path needs two or more places")
        path = f"{base}_{m.kind}_path.png"
        s, value = plot_path(path, m, [where(v) for v in args.path], args.path)
        if args.temperature:
            known = np.isfinite(value)
            worst = value.max()
            print(f"the way of {s[-1]:.3f} A goes up to "
                  + (f"{worst:.1f} meV, at {s[np.argmax(value)]:.3f} A" if known.all() else
                     f"more than {-BOLTZMANN * args.temperature * np.log(FAINT):.0f} meV: between "
                     f"{s[~known].min():.3f} and {s[~known].max():.3f} A the atom is never found"))
        else:
            k = np.argmin(value)
            print(f"along the way of {s[-1]:.3f} A the lowest probability is {value[k]:.4g} /A^3, "
                  f"at {s[k]:.3f} A")
        print(f"wrote {path}")
    return 0


def movie(args):
    from .movie import film
    path = Path(args.project)
    found = structures(Project.load(path))
    if not found:
        raise ValueError("there are no atoms to draw")
    if args.phase and args.phase not in found:
        raise ValueError(f"no phase {args.phase}; there are {', '.join(found)}")
    if args.frames < 2:
        raise ValueError("a film needs two pictures or more")
    out = Path(args.output) if args.output else path.with_name(path.stem + "_movie.gif")
    film(out, found[args.phase] if args.phase else next(iter(found.values())), args.frames,
         args.vector, args.cells, args.along, args.complete, args.rate)
    print(f"wrote {out}")
    return 0


def _of_t(three, modulated):
    """The (value, esd) of the smallest, the mean and the largest, or of the only one."""
    def pair(v):
        return {"value": v[0], "esd": v[1]}
    return {"mean": pair(three[1]), "smallest": pair(three[0]), "largest": pair(three[2])} \
        if modulated else pair(three[1])


def geometry_of(args):
    """The `Geometry` of a project, with the uncertainties that its data give."""
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        r = p.refinement()
        phase = ordinary_phase(r.phases, args.phase)
        r.evaluate()
        return Geometry.of(r, phase)
    if p.doc.get("data"):
        r = p.refinement(p.reflections()[0])
        r.evaluate()
        if not p.cell_esd:
            print("no cell_esd in the project: the uncertainties leave out the cell's")
        return Geometry.of(r, cell_esd=p.cell_esd)
    return Geometry(p.structure)


def distances(args):
    if args.max is not None and not args.max > 0:
        raise ValueError("--max is a length in Angstrom")
    g = geometry_of(args)
    st = g.structure
    which = [atom_index(st, args.atom)] if args.atom else range(len(st.atoms))
    if args.valence or args.hydrogen:
        return _bonding(args, g, which)
    if args.plot and not (args.atom and g.modulated):
        raise ValueError("--plot draws the distances of one --atom of a modulated structure")
    order = (1, 0, 2) if g.modulated else (1,)
    if g.modulated:
        print("mean, smallest and largest over t")
    for i in which:
        bonds = g.neighbours(i, args.max)
        print(st.atoms[i].label)
        for b in bonds:
            values = "".join(f"{number(*b.distance[k]):>13s}" for k in order)
            print(f"  {st.atoms[b.image.atom].label:8s}{values}  {g.operation(b)}")
            answers.note(distances=[{
                "atoms": [st.atoms[i].label, st.atoms[b.image.atom].label],
                "operation": g.operation(b), **_of_t(b.distance, g.modulated)}])
        for k, first in enumerate(bonds):
            for second in bonds[k + 1:] if args.angles else ():
                a = g.angle(first, second)
                if a:
                    ends = "-".join((st.atoms[first.image.atom].label, st.atoms[i].label,
                                     st.atoms[second.image.atom].label))
                    print(f"    {ends:20s}" + "".join(f"{number(*a[k]):>12s}" for k in order)
                          + f"  {g.operation(first)}  {g.operation(second)}")
                    answers.note(angles=[{"atoms": ends.split("-"), **_of_t(a, g.modulated),
                                          "operations": [g.operation(first), g.operation(second)]}])
        if args.plot:
            if not bonds:
                raise ValueError(f"{args.atom} has no neighbours to draw; give --max")
            path = f"{args.output or Path(args.project).with_suffix('')}_{args.atom}_distances.png"
            plot_distances(path, g, i, bonds)
            print(f"wrote {path}")
    return 0


def critical(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        st = ordinary_phase(p.refinement().phases, args.phase).structure
    else:
        st = p.structure
    points = critical_points(st, args.all)
    if not any(a.multipole for a in st.atoms):
        print("no atom has a multipole block: this is the density of free atoms side by side")
    lines = ["atoms;distance/A;path/A;d1/A;d2/A;x;y;z;rho/(e/A^3);laplacian/(e/A^5);lambda1;"
             "lambda2;lambda3;ellipticity;G/(h/bohr^3);V/(h/bohr^3);kind;in the cell"]
    bonds = [q for q in points if q.kind == "bond"]
    print("bond critical points: density in e/A^3, Laplacian and curvatures in e/A^5,\n"
          "energy densities in hartree/bohr^3" if bonds else "no bond critical points")
    if bonds:
        print(f"  {'':34s}{'d':>7s}{'d1':>7s}{'d2':>7s}{'rho':>8s}{'Lapl.':>9s}{'lambda1':>9s}"
              f"{'lambda2':>9s}{'lambda3':>9s}{'ellip.':>8s}{'G':>8s}{'V':>8s}")
    for q in bonds:
        print(f"  {' - '.join(q.atoms):34s}{q.separation:7.3f}"
              + "".join(f"{d:7.3f}" for d in q.distances) + f"{q.rho:8.3f}{q.laplacian:9.2f}"
              + "".join(f"{v:9.2f}" for v in q.curvatures)
              + f"{q.ellipticity:8.2f}" + "".join(f"{e:8.3f}" for e in q.energies))
    if args.all:
        print(f"other critical points\n  {'':10s}{'x':>9s}{'y':>9s}{'z':>9s}{'rho':>8s}"
              f"{'Lapl.':>9s}")
        for q in points:
            if q.kind != "bond":
                print(f"  {q.kind:10s}" + "".join(f"{v:9.4f}" for v in q.x)
                      + f"{q.rho:8.3f}{q.laplacian:9.2f}")
        rest = morse(st, points)
        count = {k: sum(q.multiplicity for q in points if q.kind == k)
                 for k in ("bond", "ring", "cage", "maximum")}
        print("in the cell: " + ", ".join(f"{k} {n}" for k, n in count.items())
              + f"; nuclei - bonds + rings - cages = {rest}"
              + ("" if not rest else ", not 0: some points were not found"))
    for q in points:
        lines.append(";".join(
            [" - ".join(q.atoms)] + ["" if v is None else f"{v:.6g}" for v in (
                q.separation, q.path, *(q.distances or (None, None)), *q.x, q.rho, q.laplacian,
                *q.curvatures, *((q.ellipticity, *q.energies) if q.kind == "bond"
                                 else (None, *q.energies)))] + [q.kind, str(q.multiplicity)]))
    path = args.output or f"{Path(args.project).with_suffix('')}_critical.txt"
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def _bonding(args, g, which):
    """The tables of `distances --valence` and `--hydrogen`."""
    st, order = g.structure, (1, 0, 2) if g.modulated else (1,)
    label = [a.label for a in st.atoms]

    def values(v, width=13):
        return "".join(f"{number(*v[k]):>{width}s}" for k in order)
    if g.modulated:
        print("mean, smallest and largest over t")
    if args.hydrogen:
        found = hydrogen_bonds(g, (*DONORS, *args.donors.split(",")) if args.donors else DONORS)
        found = [b for b in found if {b.donor.image.atom, b.donor.home.atom} & set(which)]
        print("hydrogen bonds D-H...A: D-H, H...A, D...A, angle, operation of A" if found
              else "no hydrogen bonds")
        for b in found:
            name = (f"{label[b.donor.image.atom]}-{label[b.donor.home.atom]}"
                    f"...{label[b.acceptor.image.atom]}")
            print(f"  {name:20s}" + "".join(values(v) for v in (
                b.donor.distance, b.acceptor.distance, b.donor_acceptor, b.angle))
                + f"  {g.operation(b.acceptor)}")
    if not args.valence:
        return 0
    charges = {}
    for text in args.ions or ():
        name, _, ion = text.partition("=")
        charges[name] = ion_charge(ion)
    sums = valence_sums(g, Valences(args.parameters or STANDARD), charges)
    if not sums:
        raise ValueError("no bonds between cations and anions for which there are parameters")
    print("bond valence sums (* charge not given: the usual one, or that which fits best)")
    for s in sums:
        if s.atom not in which:
            continue
        print(f"  {label[s.atom]:8s}{s.charge:+d}{'*' if s.assumed else ' '}{values(s.total)}")
        if args.atom:
            for b, v in s.bonds:
                print(f"    {label[b.image.atom]:8s}{values(b.distance)}  valence {v:.3f}  "
                      f"{g.operation(b)}")
        for cation, q, anion in s.other:
            print(f"    the parameters are those of {cation}{q}+ with {anion}")
        for cation, q, anion in s.unchecked:
            print(f"    unreliable: the table calls its parameters of {cation}{q}+ with {anion} "
                  "unchecked")
    missing = [label[i] for i in which if i not in {s.atom for s in sums}]
    if missing:
        print("  without parameters, or bonded to others of the same sign: " + ", ".join(missing))
    print(f"global instability index {instability(g, sums):.3f}")
    if args.plot:
        if not g.modulated:
            raise ValueError("--plot draws the sums of a modulated structure against t")
        shown = [s for s in sums if s.atom in which]
        end = f"_{args.atom}" if args.atom else ""
        path = f"{args.output or Path(args.project).with_suffix('')}{end}_valence.png"
        plot_valences(path, g, shown)
        print(f"wrote {path}")
    return 0


def fcalc(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        raise ValueError("fcalc is for single-crystal projects; `refine` lists the reflections of "
                         "a powder project")
    st = p.structure
    H = generate(st, args.stol, args.mmax)
    FN, FM, _, _ = st.structure_factors(H)
    d = 0.5 / st.cell.stol(st.group.scattering(H))
    letters = "hklmnp"[:H.shape[1]]
    print("#  " + "   ".join(letters) + "        d        |FN|^2     |FM_perp|^2")
    for k in np.argsort(-d):
        magnetic = 0.0 if FM is None else (abs(FM[k]) ** 2).sum()
        print("%4d" * len(letters) % tuple(H[k])
              + " %10.5f %14.5f %14.5f" % (d[k], abs(FN[k]) ** 2, magnetic))
    return 0


def show_lengths(st, wavelength):
    """The scattering lengths that go with the wavelength."""
    for element in st.resonant():
        if wavelength:
            b = scattering_length(element, wavelength)
            print(f"  {element}: scattering length {b.real:.2f} + {b.imag:.2f}i fm at "
                  f"{wavelength:g} A")
        else:
            print(f"  {element}: the scattering length goes with the wavelength of each reflection")


def check(args):
    try:
        return show_check(args)
    except mistakes.WRONG:
        found = mistakes.find(args.project)
        if not found:
            raise
        raise answers.Mistakes(found) from None


def show_contents(st):
    """What to compare with the crystal that was meant."""
    held, density = review.formula(st)
    if held:
        print(f"  the cell holds {held}: {density:.3f} g/cm^3")
    near = review.shortest(st, 3)
    if near:
        print("  shortest distances: " + ", ".join(f"{a}-{b} {d:.3f}" for d, _, a, b, _ in near)
              + " A")


def show_doubts(doubts):
    answers.warn(*doubts)
    if doubts:
        print("please look at:\n" + "\n".join(f"  {text}" for text in doubts))


def show_check(args):
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        doubts = []
        for ph in p.phases:
            answers.note(structures=[review.structure(ph.structure, ph.name)])
            doubts += review.doubts_of(ph.structure, ph.name)
            show_model(ph.structure, ph.name + (" (Le Bail)" if ph.lebail else ""))
            if not ph.stacked:
                show_contents(ph.structure)
        r = p.refinement()
        statistics = r.pattern_statistics(r.calculate()[0])
        show_patterns(r, statistics)
        note_patterns(r, statistics)
        for pat in r.patterns:
            for ph in () if pat.radiation != "neutron" else r.placed(pat):
                if not ph.stacked and not ph.lebail:
                    r._illuminate(pat, ph)
                    show_lengths(ph.structure, pat.nominal)
        _, free = r.constraints()
        print(f"{len(free)} free parameters: {' '.join(free)}")
        print("all parameters: " + " ".join(r.names))
        note_parameters(p, r)
        show_doubts(doubts)
        return 0
    show_model(p.structure, p.doc.get("title", "project"))
    show_contents(p.structure)
    answers.note(structures=[review.structure(p.structure, p.doc.get("title", "project"))])
    doubts = review.doubts_of(p.structure)
    if not p.structure.wavelength and p.structure.resonant() and not (
            isinstance(p.doc.get("data"), dict) and p.doc["data"].get("wavelengths")):
        print("  no 'wavelength' is given, so 1.798 A is taken:")
        show_lengths(p.structure, 1.798)
    else:
        show_lengths(p.structure, p.structure.wavelength)
    if p.doc.get("hirshfeld"):
        from .hirshfeld import show
        show(p)
    if p.doc.get("data"):
        data, stats = p.reflections()
        show_sets(p, data, stats)
        r = p.refinement(data)
        _, free = r.constraints()
        s = r.statistics(r.calculate()[0], len(free))
        print(f"R1 {s['R1']:.4f}, wR2 {s['wR2']:.4f} before refinement; {len(free)} free parameters:")
        if p.experiment:
            silent = show_frames(r, r.calculate()[0])
            free = [n for n in free if n not in silent] + ["and the scale of each frame"]
        print("  " + " ".join(free))
        show_full_sites(p)
        answers.note(data=stats, R_before_refinement={k: s[k] for k in ("R1", "wR2", "goof")})
        note_parameters(p, r)
        if len(data) < 5 * len(free):
            doubts.append(f"{len(data)} reflections for {len(free)} parameters: fewer than 5 for "
                          "each, 10 are usual")
    show_doubts(doubts)
    return 0


def show_full_sites(p):
    """The occupancies that are held without the project saying so."""
    names = [n for n in p.full_sites() if not any(
        fnmatchcase(n, q) for q in listing(p.settings.get("fix"))) and p.is_held(n)]
    if names:
        print(f"  held at 1, a full site: {' '.join(names)} ('free' of 'refine' lets them go)")


def note_parameters(p, r):
    """All parameters and what happens to each: free, follows (symmetry or a link ties it to a free
    one), held, or symmetry (fixed by it)."""
    if answers.wanted():
        table = parameters(p, r)
        answers.note(free=[v["name"] for v in table if v["state"] == "free"], parameters={
            v["name"]: [v["value"], v["state"]] for v in table})


def note_patterns(r, statistics):
    answers.note(patterns=[
        {"name": name, "radiation": pat.radiation, "points": len(pat.x), "from": pat.x[0],
         "to": pat.x[-1], "unit": pat.unit, **s} for pat, (name, s) in
        zip(r.patterns, statistics.items())])


def note_fit(r, res, structures):
    """What to look at first in a refinement, and its result for a program."""
    if not answers.wanted():
        said = "the data do not determine", "the refinement has not converged"  # and `ended at its bound`
        doubts = [d for d in review.doubts_after(res, structures, r=r)
                  if not d.startswith(said) and "ended at its bound" not in d]
        if doubts:
            print("look at this first:")
        for d in doubts:
            print(f"  - {d}")
        return
    answers.note(converged=res.converged, cycles=res.cycles, **{
        k: getattr(res, k) for k in ("R1", "wR2", "Rwp", "Rp", "Rexp", "n_observed")
        if hasattr(res, k)}, S=res.goof, n_data=res.n_data, n_parameters=res.n_parameters,
        largest_shift_over_esd=res.max_shift, parameters=review.parameters(r, res),
        at_bounds=res.at_bounds, undetermined=res.singular)
    answers.warn(*review.doubts_after(res, structures, review.hang_together(r), r))


def simple(z):
    """A complex number in a few characters."""
    a, b = round(z.real, 3) + 0.0, round(z.imag, 3) + 0.0
    if not b:
        return f"{a:g}"
    imaginary = {1.0: "i", -1.0: "-i"}.get(b, f"{b:g}i")
    return imaginary if not a else f"{a:g}{'' if imaginary.startswith('-') else '+'}{imaginary}"


def _plain(v):
    return "(" + " ".join(f"{x:.5g}" for x in np.asarray(v) + 0.0) + ")"


def _representations(a, title, basis, named, why):
    m, what = ("m", "atom's moments contain") if a.moments else ("", "atom's shifts contain")
    print(f"{title}: {len(a.keep)} of the {a.order} rotations keep it"
          + ("" if a.real else f", {len(a.flip)} reverse it" if a.flip
             else ", none reverses it") + (" (2k is a reciprocal-lattice vector)"
                                           if a.real and not a.zero else ""))
    for n, op in enumerate(a.keep, 1):
        print(f"  {n:3d}  {','.join(str(op).split(',')[:3])}")
    print(f"standard names: {why}" if named else
          f"no standard names of the representations: {why}")
    print(f"representation, dimension, how often each {what} it, characters")
    for irrep in a.irreps:
        if not any(irrep.count.values()):
            continue
        name = f"  {m}{named[irrep.number]:5s}" if named else ""
        print(f"  {irrep.number:3d}{name}  {irrep.dimension}  "
              + "  ".join(f"{name}: {n}" for name, n in irrep.count.items())
              + "   " + " ".join(simple(c) for c in irrep.characters))
        for label in a.labels if basis else ():
            for j, v in enumerate(a.basis(label, irrep)):
                print(f"         {label}, vector {j // irrep.dimension + 1}"
                      + (f", partner {j % irrep.dimension + 1}" if irrep.dimension > 1 else ""))
                for x, s in zip(a.sites[label], v):
                    print(f"           at {' '.join(f'{t:8.5f}' for t in x)}   ("
                          + ", ".join(simple(c) for c in s) + ")")


def _named(a, solution):
    """The standard names of the representations of a group."""
    m = "m" * a.moments
    sets = list(zip(solution.irreps, a.named)) if isinstance(a, Several) else \
        [(solution.irreps, a.named)]
    if not all(named for _, (named, _) in sets):
        return ""
    return "  " + " and ".join(" + ".join(m + named[n] for n in numbers)
                               for numbers, (named, _) in sets)


def _analyses(st, atoms, vectors, args):
    """[(the start of the names of its groups, analysis, vectors)], one unless --star N finds
    several choices of arms; prints the representations."""
    many = None
    if args.star is not None:
        arms = star(st, *vectors)
        print("arms of the star: " + ", ".join(f"{i} {_plain(k)}" for i, k in enumerate(arms, 1)))
        if args.star:
            if len(vectors) > 1:
                raise ValueError("--star N is for one k; give the arms with -k instead")
            if not 0 < args.star <= len(arms):
                raise ValueError(f"--star N: this star has {len(arms)} arms")
            many = choices(st, arms, args.star)
        vectors = arms
    elif len(vectors) == 1 and len(star(st, *vectors)) > 1:
        print(f"k is one of {len(star(st, *vectors))} arms of its star; with --star they order "
              "together")
    if many and len(many) > 1 and args.irreps:
        raise ValueError(f"--irreps: there are {len(many)} choices of {args.star} arms, with "
                         "their own representations; give one of them with -k: " + "; ".join(
                             " and ".join(_plain(vectors[i]) for i in c) for c in many))
    out, lost = [], []
    for which in many or [range(len(vectors))]:
        ks = [vectors[i] for i in which]
        prefix = "k" + "k".join(str(i + 1) for i in which) + "-" if many and len(many) > 1 else ""
        try:
            out.append((prefix, _analysis(st, atoms, ks, args, prefix), ks))
        except ValueError as e:
            if not prefix:
                raise
            lost.append(f"not possible, {prefix[:-1]}: {e}")
    print("\n".join(lost), end="\n" * bool(lost))
    return out


def _analysis(st, atoms, vectors, args, prefix):
    entries = [e.split(",") for e in args.irreps or ()]
    if len(vectors) == 1:
        if len(entries) > 1:
            raise ValueError("--irreps takes one entry for one vector, such as 2,5")
        a = Analysis(st, vectors[0], atoms)
        a.named = labels.names(a)
        wanted = [labels.chosen(e, a.named[0]) for e in entries[0]] if entries else []
        if not args.mix and all(any(w <= set(s.irreps) for s in a.solutions) for w in wanted):
            _representations(a, "k = " + _plain(vectors[0]), args.basis, *a.named)
            if wanted:
                a.solutions = [s for s in a.solutions if any(w <= set(s.irreps) for w in wanted)]
            return a
    a = Several(st, vectors, atoms, entries or None, args.mix)
    if len(vectors) > 1:
        print((f"{prefix[:-1]}: " if prefix else "") +
              f"{len(a.operations)} of the {a.order} rotations keep the vectors as a whole"
              + (f"; q of superspace: {', '.join(_plain(q) for q in a.q)}" if a.d else ""))
        for label in atoms:
            parts = [n for n in a.labels if a.roots[n] == label]
            if len(parts) > 1:
                print(f"in these, {label} becomes {', '.join(parts)}")
    for n, (one, which, (named, why)) in enumerate(zip(a.singles, a.orbits, a.named), 1):
        title = "k = " + _plain(vectors[0]) if len(vectors) == 1 else (
            f"set {n} of vectors, " + " and ".join(_plain(a.waves[w].k) for w in which)
            + (": the first" if len(which) > 1 else ""))
        _representations(one, title, args.basis, named, why)
    return a


def magnetic(args):
    p = Project.load(args.project)
    powder = isinstance(p, PowderProject)
    with_one_set(p, "`magnetic`")
    if powder:
        phase = ordinary_phase(p.phases, args.phase, True)
    st = phase.structure if powder else p.structure
    ions = dict(v.split("=", 1) if "=" in v else (v, None) for v in args.atoms)
    ions = {k: ion or next((a.ion for a in st.atoms if a.label == k), None)
            for k, ion in ions.items()}
    if not args.moment > 0:
        raise ValueError("--moment is a length in Bohr magnetons")
    vectors = _vectors(args.k)
    lost = [name for name, ion in ions.items() if not ion]
    if args.output and lost:
        raise ValueError(f"name the ion for the form factor: --atoms {lost[0]}=Fe3+")
    analyses = _analyses(st, list(ions), vectors, args)
    chosen = [(prefix, a, ks, s) for prefix, a, ks in analyses for s in a.solutions
              if args.all or s.maximal]
    if not chosen:
        raise ValueError("no magnetic group with these representations")
    print(f"magnetic groups of each representation ({'all' if args.all else 'the highest only'}): "
          "free moment components (of them, in the representation itself)")
    folder = Path(args.output) if args.output else None
    fits = []
    if args.solve is not None:
        if args.solve < 1:
            raise ValueError("--solve is the number of starts of each group")
        if lost:
            raise ValueError(f"name the ion for the form factor: --atoms {lost[0]}=Fe3+")
    kinds = args.waves or ["free"]
    if args.waves and args.solve is None:
        raise ValueError("--waves needs --solve")
    if args.within is None:
        args.within = 5.0
    elif args.solve is None:
        raise ValueError("--within needs --solve")
    elif args.within < 0:
        raise ValueError("--within is a percentage of chi^2")
    written = 0
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        taken = [n for n in (folder / f"magnetic_{prefix}{s.name}.yaml"
                             for prefix, _, _, s in chosen) if n.exists()]
        if taken:
            raise ValueError(f"{taken[0]} exists; choose another folder")
    where = _indices(args.seen, "--seen"), _indices(args.absent, "--absent")
    rotations = [np.eye(3)] if args.single_domain else [op.R3 for op in st.group.operations]
    unlike, ordinary = 0, ordered(st.group.operations + [TIME], st.cell.direct.T)
    for prefix, a, vectors, s in chosen:
        s.name = prefix + s.name
        model = a.model(s, args.moment, ions)
        told = ""
        if any(where):
            there = visible(model, s.supercell, sum(where, []), rotations)
            seen, absent = there[:len(where[0])], there[len(where[0]):]
            if not seen.all():
                unlike += 1
                print(f"  {s.name:5s}" + _named(a, s) + "  not possible: nothing at "
                      + _those(where[0], ~seen))
                continue
            if len(absent):
                told = ("  explains " + ("all absences" if len(absent) > 1 else "the absence")
                        if not absent.any() else "  does not explain the absence of "
                        + _those(where[1], absent))
        known = None if model.group.modulated else magnetic_group(model)
        orders = [o for o in ordered(model.group.operations, model.cell.direct.T)
                  if o not in ordinary]
        print(f"  {s.name:5s}" + _named(a, s) + (f"  BNS {known.number} {known.symbol}" if known else "")
              + ("" if s.maximal else "  (contained in a higher one)")
              + "  " + "  ".join(f"{label}: {n} ({own})" for label, (n, own) in s.moments.items())
              + ("  allows " + ", ".join(orders) if orders else "") + told)
        if model.group.modulated:
            print("         " + "  ".join(str(op).rsplit(",", 1)[0] + ("'" * (op.time < 0))
                                          for op in generators(model.group))
                  + ("  and 1' + 1/2" if len(vectors) == 1 else ""))
        if folder or args.solve:
            off_zero(model, args.moment / 50)
            doc, notes = subgroup_document(p.doc, st, model, s.supercell,
                                           phase.name if powder else None, vectors)
        docs = {}
        if args.solve:
            for kind in kinds if model.group.modulated else ("free",):
                name = s.name if kind == "free" else f"{s.name}_{kind}"
                print(f"fitting {name}", file=sys.stderr, flush=True)
                docs |= _fitted(args, doc, p.folder, s, a, st, phase.name if powder else None,
                                fits, notes, name, kind)
        for name, one in (docs or {s.name: doc} if folder else {}).items():
            dump(with_paths(one, p.folder, folder), folder / f"magnetic_{name}.yaml")
            written += 1
    if unlike == len(chosen):
        print("none of these groups fits: " + ("try --all, --mix or another k" if not args.all
                                               else "try --mix or another k"))
        return 1
    if args.solve:
        _ranking([f[:6] for f in fits])
        _different(fits, args.within / 100)
        if folder:
            print(f"wrote {written} projects magnetic_*.yaml to {folder}, with these moments; "
                  "refine the best ones with the rest of the structure")
    elif folder:
        print(f"wrote {len(chosen) - unlike} projects magnetic_*.yaml to {folder}, with starting moments "
              f"up to {args.moment:g} muB\nand a fiftieth of that in the components outside the "
              "representation, which otherwise stay at zero")
        if notes:
            print("not carried over:\n" + "\n".join(f"  {n}" for n in notes))
    return 0


def _indices(entries, option):
    try:
        out = [[float(Fraction(v)) for v in e.split(",")] for e in entries or ()]
        if any(len(row) != 3 for row in out):
            raise ValueError
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{option}: reflections such as 1,0,1/2, in the indices of the "
                         "nuclear cell") from None
    return out


def _those(places, which):
    return "; ".join(" ".join(f"{v:g}" for v in p) for p, w in zip(places, which) if w)


def _vectors(k):
    try:
        return [[float(Fraction(v)) for v in row] for row in k]
    except (ValueError, ZeroDivisionError):
        raise ValueError("-k needs three numbers or fractions, such as 1/3 1/3 0") from None


def distort(args):
    """The isotropy subgroups of a structure for wave vectors, and which of them fits a powder."""
    p = Project.load(args.project)
    powder = isinstance(p, PowderProject)
    with_one_set(p, "`distort`")
    if powder:
        phase = ordinary_phase(p.phases, args.phase, True)
    st, vectors = phase.structure if powder else p.structure, _vectors(args.k)
    if not args.shift > 0:
        raise ValueError("--shift is a length in Angstrom")
    if args.solve is not None and not (powder and p.doc.get("patterns")):
        raise ValueError("--solve refines the subgroups against a powder pattern")
    if args.solve is not None and args.solve < 1:
        raise ValueError("--solve is the number of starts of each group")
    found, lost = candidates(st, vectors, args.atoms, args.star, [args.irreps]
                             if args.irreps and len(vectors) == 1 else args.irreps and
                             [e.split(",") for e in args.irreps])
    chosen = [c for c in found if args.all or c.solution.maximal]
    if not chosen:
        raise ValueError("no subgroup with these representations")
    arms = star(st, *vectors)
    print(f"parent {symbol(st.group.operations)[0]}; "
          + ("arms of the star of k: " if len(vectors) == 1 else "arms of the stars: ")
          + ", ".join(f"{i} {_plain(k)}" for i, k in enumerate(arms, 1)))
    if len(vectors) == 1 and len(arms) > MOST_ARMS and not args.star:
        print("one arm at a time; --star N takes N of them together")
    print("\n".join(f"not possible, {line}" for line in lost), end="\n" * bool(lost))
    which = "all" if args.all else "the highest only"
    print(f"subgroups that one representation leads to ({which}): index, free shifts with these "
          "vectors (of them, in the representation itself)")
    wide = max(len(c.name) for c in chosen)
    folder = Path(args.output) if args.output else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        taken = next((n for n in (folder / f"distorted_{c.name}.yaml" for c in chosen)
                      if n.exists()), None)
        if taken:
            raise ValueError(f"{taken} exists; choose another folder")
    trials = Trials(p.doc, p.folder, phase.name if powder else None, args.shift, args.seed)
    fits, notes = [], []
    for c in chosen:
        s, model = c.solution, c.analysis.model(c.solution, args.shift)
        volume = round(abs(np.linalg.det(s.supercell)))
        same = sum((op.R3 == np.eye(3)).all() for op in model.group.operations)
        name, number_ = symbol(model.group.operations) if not model.group.modulated else (
            f"superspace, {len(model.group)} operations", 0)
        index = Fraction(len(st.group) * volume, len(model.group))
        moves = [sum(n[i] for n in s.moments.values()) for i in (0, 1)]
        print(f"  {c.name:{wide}s}{_named(c.analysis, s)}  {name}"
              + (f" ({number_})" if number_ else "") + f"  index {index}, cell x {volume}"
              + (f"/{same}" if same > 1 else "")
              + f", {len(model.atoms)} atoms: {moves[0]} ({moves[1]})"
              + ("" if s.maximal else "  (contained in a higher one)"))
        if args.solve:
            print(f"fitting {c.name}", file=sys.stderr, flush=True)
            fit = trials.fit(c, st, args.solve)
            fits.append((fit, c.name, name))
            doc = fit.doc
        elif folder:
            doc, notes, _ = trials.document(c, st, args.shift)
        if folder:
            dump(with_paths(doc, p.folder, folder), folder / f"distorted_{c.name}.yaml")
    if args.solve:
        _best_subgroups(fits, trials.parent())
    if folder:
        print(f"wrote {len(chosen)} projects distorted_*.yaml to {folder}" + (
            "" if args.solve else f", with starting shifts up to {args.shift:g} A"))
        print("not carried over:\n" * bool(notes) + "\n".join(f"  {n}" for n in notes),
              end="\n" * bool(notes))
    return 0


def _best_subgroups(fits, parent):
    fits = sorted(fits, key=lambda f: (round(f[0].figure, 4), f[0].parameters))
    print("refinements of all that the groups leave free, the best first; "
          f"Rwp of the parent {parent:.4f}")
    wide = max(len(f[1]) for f in fits)
    for fit, name, group in fits:
        print(f"  {name:{wide}s} {group:10s} Rwp {fit.figure:.4f}  {fit.parameters} coordinates, "
              f"largest shift {fit.largest:.3f} A; {fit.hits} of {fit.starts} starts"
              + ("" if fit.converged else "; not converged"))
    close = [f for f in fits if f[0].figure < ALIKE * fits[0][0].figure]
    if len(close) > 1:
        fit, name, group = min(close, key=lambda f: (f[0].parameters, f[0].figure))
        print(f"the data hardly tell {', '.join(f[1] for f in close)} apart; of these {name}, "
              f"{group}, needs the fewest coordinates ({fit.parameters}): the highest symmetry "
              "that fits is the one to take")


def _fitted(args, doc, folder, solution, analysis, parent, phase, fits, notes, name, kind):
    """{name: project} of a magnetic group with the moments that fit the data best, and with
    those of the other minima that fit nearly as well."""
    kept, laws = getattr(analysis, "keep", None), []
    if kind != "free":
        held = {"waves": kind.split("+")}
        doc = {**doc, "phases": [{**b, "restraints": [*(b.get("restraints") or []), held]}
                                 if b.get("name") == phase else b for b in doc["phases"]]} \
            if phase else {**doc, "restraints": [*(doc.get("restraints") or []), held]}
    crystals = []
    if phase:
        crystals = [b for b in doc.get("patterns") or [] if b.get("crystal") == phase
                    and b.get("radiation") == "neutron"]
        if crystals and not args.single_domain:
            laws = _domains(analysis, kept, solution, PowderProject(
                {"phases": doc["phases"]}, folder).phases, phase)
            doc = {**doc, "patterns": [_with_domains(b, laws) if b in crystals else b
                                       for b in doc["patterns"]]}
        p = PowderProject(doc, folder)
        search, held = of_powder(p, phase, args.seed), False
        st = next(ph.structure for ph in p.phases if ph.name == phase)
    else:
        if not doc.get("data"):
            raise ValueError("--solve: " + (next((n for n in notes if "'data'" in n), "") or
                                            "the project has no data"))
        p = Project(doc, folder)
        st = p.structure
        if not args.single_domain:
            laws = _domains(analysis, kept, solution, st)
            if laws:
                doc = _with_domains(doc, laws)
                p = Project(doc, folder)
                st = p.structure
        data, _ = p.reflections()
        search, held = of_crystal(p, data, laws, args.seed)
    # what makes another domain of a powder or of a crystal that has them all; else only -1 does
    turns = [np.eye(3), -np.eye(3)] if args.single_domain and (crystals or not phase) else None

    def arrangement():
        return Arrangement(st, parent.group.operations, solution.supercell, turns)

    fit = search.fit(args.solve, args.moment if args.moment != 1 else 2.0,
                     within=args.within / 100, arrangement=arrangement)
    out = {}
    for n, one in enumerate([fit, *fit.others], 1):
        search.r.set(one.values)
        label, one.scale_held = name if n == 1 else f"{name}_{n}", held
        out[label] = _moments_kept(p, search, st, phase, held)
        if n == 1:
            fits.append((fit, name, largest_moment(st), len(laws) + 1, search.without(),
                         phase is not None, []))
            search.r.set(one.values)
        fits[-1][-1].append((label, one, arrangement()))
    return out


def _domains(analysis, kept, solution, structure, phase=None):
    """The laws of the domains that a crystal gets when it orders."""
    if phase:
        structure = next(ph.structure for ph in structure if ph.name == phase)
    kept = [op.R3 for op in (kept + analysis.flip if kept is not None else analysis.operations)]
    return domain_laws(kept, structure.group, solution.supercell)


def _with_domains(block, laws):
    """The project of a crystal, or its block beside a powder, with equal amounts of them."""
    own = block.get("refine") or {}
    if own.get("twin"):
        raise ValueError("--solve: a twin needs --single-domain and is then taken as a single crystal")
    return block if not laws else {**block, "refine": {**own, "twin": {
        "laws": [m.tolist() for m in laws],
        "fractions": [round(1 / (len(laws) + 1), 6)] * len(laws)}}}


def _moments_kept(p, search, st, phase, held):
    """The project with the parameters as they are, ready for the refinement of all the rest."""
    if phase:
        doc = p.updated(search.r)
        names = [f"{phase}:{a.label}.m*" for a in st.atoms if a.magnetic]
        free = list((doc.get("refine") or {}).get("free") or [])
        free = free if any(not isinstance(f, str) for f in free) else [free] if free else []
        doc["refine"] = {**(doc.get("refine") or {}), "free": [*free, names]}
        return doc
    doc = p.updated(search.r)
    if held:                         # the rest of the structure needs nuclear reflections
        doc["refine"] = {**(doc.get("refine") or {}), "fix": [
            n for n in search.r.names if n not in search.names]}
        for key in "free", *TIES:
            doc["refine"].pop(key, None)
    return doc


def _ranking(fits):
    """The groups in the order of their fit."""
    fits = sorted(fits, key=lambda f: (round(f[0].figure, 3), f[0].n_moments))
    powder = fits[0][-1]
    what = "Rwp" if powder else "wR2"
    nothing = [f[4] for f in fits if f[4] is not None]
    print("fits of the moments, the best first" +
          (f"; {what} is {min(nothing):.4f} without moments" if nothing else ""))
    for fit, name, size, domains, _, _ in fits:
        print(f"  {name:8s} {what} {fit.figure:.4f}  {fit.n_moments} moment parameters, largest "
              f"moment {size:.2f}" + (" (relative)" if fit.scale_held else " muB")
              + (f", {domains} equal domains" if domains > 1 else "")
              + f"; {fit.hits} of {fit.starts} starts" + ("" if fit.settled else
                                                          "; not converged")
              + (f"; still {fit.off:.1f} muB from this kind of wave" if fit.off > .1 else ""))
    if any(f[0].scale_held for f in fits):
        print("no nuclear reflection was measured, so the scale is that of the project and the "
              "size of the moments follows from it")
    best = fits[0]
    alike = [name for fit, name, *_ in fits[1:] if fit.figure < 1.03 * best[0].figure]
    if alike:
        print(f"the data hardly tell {', '.join([best[1], *alike])} apart")
        close = [f for f in fits if f[0].figure < 1.03 * best[0].figure]
        simplest = min(close, key=lambda f: (f[0].n_moments, f[0].figure))
        if simplest[0].n_moments < min(f[0].n_moments for f in close if f is not simplest):
            print(f"of these, {simplest[1]} fits with the fewest moment parameters "
                  f"({simplest[0].n_moments}): the highest symmetry that fits is the one to take")


MANY = 10                    # arrangements that are described one by one


def _different(fits, within):
    """The arrangements that the data allow, each once, and what they have in common."""
    every = sorted((s for f in fits for s in f[-1] if s[1].off < .1), key=lambda s: s[1].chi2)
    if not every:
        return
    best, limit, kept = every[0][1].chi2, every[0][1].limit(within), []
    for name, fit, arr in every:
        if fit.chi2 > limit:
            break
        same = next((k for k in kept if arr.likeness(k[2]) > SAME), None)
        if same:
            same[3].append(name)
        else:
            kept.append((name, fit, arr, []))
    print(f"different arrangements of the moments with chi^2 within "
          f"{100 * (limit / best - 1):.2g} % of the best: {len(kept)}")
    answers.note(arrangements=[{
        "name": name, "chi2": fit.chi2, "parameters": fit.n_moments, "order": arr.kind(),
        "same_in": others, "moments": {label: {"rms": rms, "shape": words}
                                       for label, rms, words in arr.shapes()}}
        for name, fit, arr, others in kept])
    for name, fit, arr, others in kept[:MANY]:
        print(f"  {name}  chi^2 {fit.chi2:.1f} ({100 * (fit.chi2 / best - 1):+.1f} %), "
              f"{fit.n_moments} parameters; {arr.kind()}"
              + (f"; the same in {', '.join(others)}" if others else ""))
        for label, rms, words in arr.shapes():
            print(f"      {label:6s} {rms:.2f} muB rms; {words}")
    if len(kept) > MANY:
        print(f"  and {len(kept) - MANY} more, up to {100 * (kept[-1][1].chi2 / best - 1):+.1f} %: "
              + ", ".join(k[0] for k in kept[MANY:]))
    if len(kept) < 2:
        print("  the search found no other; more starts or --within a larger part may")
        return
    print("what they have in common:")
    kinds = sorted({k[2].kind().split(" along")[0].split(",")[0] for k in kept})
    print("  the order is " + (kinds[0] if len(kinds) == 1 else "not of one kind: "
                                + ", ".join(kinds)))
    sizes = {}
    for _, _, arr, _ in kept:
        for label, rms, _ in arr.shapes():
            sizes.setdefault(label, []).append(rms)
    print("  rms moments: " + ", ".join(
        f"{label} {min(v):.2f}" + (f" to {max(v):.2f}" if max(v) - min(v) > .005 else "")
        for label, v in sizes.items() if len(v) == len(kept)))


def _separated(data, laws, fractions, structure, q):
    """The spots of a twin as sums of the intensities of its domains."""
    d = 3 if q is None else 3 + len(np.atleast_2d(q))
    rotations = [R[:d, :d] for R in lattice_rotations(structure.cell, q)]
    laue, fractions = twin_symmetry(data, laws, fractions, structure.group, rotations)
    print(f"twin of {len(fractions) + 1} domains, fractions "
          + ", ".join(f"{f:.2f}" for f in (1 - sum(fractions), *fractions))
          + (" (the second as large as the data allow)" if len(fractions) == 1 else "")
          + f"; the intensities of one domain have {' or '.join(str(len(g)) for g in laue)} "
          "rotations")
    return Shared.twin(data, laws, fractions, structure.group), laue, fractions


def _extracted(doc, folder, args):
    """The intensities of a phase of a powder: (project after Le Bail's refinement, structure,
    sums, Laue groups)."""
    names = [b.get("name") for b in doc["phases"] or []]
    if not names or not doc.get("patterns"):
        raise ValueError("a powder needs a phase, for its cell, and a pattern")
    if not args.phase and len(names) > 1:
        raise ValueError(f"--phase says which phase to solve: {', '.join(names)}")
    args.phase = args.phase or names[0]
    if args.phase not in names:
        raise ValueError(f"no phase '{args.phase}'")
    block = doc["phases"][names.index(args.phase)]
    cell, q = Cell(*block["cell"]), block.get("q")
    d = 3 if q is None else 3 + len(np.atleast_2d(q))
    rotations = [R[:d, :d] for R in lattice_rotations(cell, q)]
    whole = []
    for R in rotations:
        full = np.eye(max(d, 4), dtype=int)
        full[:d, :d] = R
        whole.append(str(Operation(full, np.zeros(max(d, 4)))))
    block = {"name": args.phase, "cell": block["cell"], "lebail": True, "symmetry":
             block.get("symmetry") or [",".join(op.split(",")[:d]) for op in whole],
             **({} if q is None else {"q": q, "mmax": block.get("mmax", 1)})}
    doc = {**doc, "phases": [block if b.get("name") == args.phase else b for b in doc["phases"]]}
    if not (doc.get("refine") or {}).get("free"):
        doc["refine"] = {**(doc.get("refine") or {}), "free": [["b*"]]}
    p = PowderProject(doc, folder)
    ref = p.refinement()
    chosen = [i for i, pat in enumerate(ref.patterns) if args.pattern in (None, pat.name)
              and args.phase in pat.phases and not pat.signed]
    if not chosen:
        raise ValueError(f"no pattern '{args.pattern}' with this phase")
    # shifts far below their esds change no intensity that matters here
    result = ref.refine(cycles=p.settings.get("cycles", 50), tolerance=.3)
    print(f"extraction of the intensities: Rwp {result.Rwp:.4f}, goof {result.goof:.2f}")
    phase = next(ph for ph in ref.phases if ph.name == args.phase)
    shared, peaks = Shared.powder(ref, chosen[0], phase)
    ref._illuminate(ref.patterns[chosen[0]], phase)
    print(f"  {peaks} peaks, of which {np.count_nonzero(shared.I)} stand apart; what lies together "
          "is divided while the phases are found")
    return p.updated(ref), phase.structure, shared, powder_groups(rotations)


def named_elements(words):
    """The elements of --elements, written with spaces or commas."""
    names = [w for word in words for w in re.split("[ ,;]+", word) if w]
    if any(not re.fullmatch("[A-Z][a-z]?", w) for w in names):
        raise ValueError("--elements: only names of elements, such as C N O S; a formula goes to "
                         "--contents")
    return list(dict.fromkeys(names))


def solve_structure(args):
    path = Path(args.project)
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict) or "cell" not in doc and "phases" not in doc:
        raise ValueError(f"{path}: not a project file with a cell")
    shared = laue = fractions = phase = sigma = None
    if "phases" in doc:
        doc, structure, shared, laue = _extracted(doc, path.parent, args)
        phase, wavelength = args.phase, structure.wavelength
        q = structure.q if structure.group.modulated else None
        H = I = None
    else:
        p = unsolved(doc, path.parent)
        structure, q, wavelength = p.structure, doc.get("q"), doc.get("wavelength")
        data, stats = p.reflections()
        print(f"data: {stats['measured']} measured, {len(data)} used without symmetry")
        H, I, sigma, twin = data.H, data.I, data.sigma, p.settings.get("twin")
        if not twin and data.components is not None and data.components.domain.max() > 1:
            # which domains scatter into a spot is in the data; the fractions come out
            n = int(data.components.domain.max())
            twin = {"fractions": [round(1 / n, 4)] * (n - 1)}
        if twin:
            laws, fractions = [np.array(m, float) for m in twin.get("laws") or []], \
                [float(v) for v in twin["fractions"]]
            shared, laue, fractions = _separated(data, laws, fractions, structure, q)
    radiation = structure.radiation
    contents = formula(args.contents) if args.contents else named_elements(args.elements)
    log, single = lambda line: print("  " + line), H is not None and shared is None and q is None
    try:
        s = solve(structure.cell, H, I, contents, q, radiation, wavelength, args.Z, args.group,
                  args.tries, args.cycles, seed=args.seed, harmonics=args.harmonics,
                  waves=doc.get("waves"), log=log, shared=shared, laue=laue, sigma=sigma)
        lost = None
    except ValueError as error:
        if not single:
            raise
        s, lost = None, error
    law = None
    if single:
        better = unnoticed(structure.cell, data, contents, s, radiation=radiation, log=log,
                           wavelength=wavelength, Z=args.Z, name=args.group, tries=args.tries,
                           cycles=args.cycles, seed=args.seed)
        if better:
            s, law, now, before = better
            text = ("this crystal is probably a twin, whose second domain has the indices h' = h M, "
                    f"M = {law.tolist()}" + (f"; without it the atoms disagree by {before:.2f}, "
                                             f"with it by {now:.2f}" if np.isfinite(before) else ""))
            print(text)
            answers.warn(text)
        elif s is None:
            raise lost
    if s.fractions:
        fractions = s.fractions
        print("fractions with these atoms: "
              + ", ".join(f"{f:.3f}" for f in (1 - sum(fractions), *fractions)))
        answers.note(twin_fractions=[float(f) for f in fractions])
    group = s.structure.group
    print(f"space group {s.group.name}" + (" (of the average structure)" if group.modulated
                                           else "")
          + f", {len(group)} operations, agreement of the phases {s.group.score:.2f} to "
          f"{max(s.group.scores, default=1):.2f}")
    for op in generators(group):
        print(f"  {op}")
    if s.doubt:
        print(f"  {s.doubt}, so do not trust this structure without other evidence"
              + (": the overlaps leave too much open" if shared is not None else "")
              + ". Other starts (--seed, more --tries) or a known --group may help")
        answers.warn(s.doubt)
    if s.undecided:
        print(f"  {', '.join(s.undecided)} fits as well: try it with --group")
    others = [c for c in s.candidates[1:] if c.name not in s.undecided][:4]
    if others:
        print("  next: " + ", ".join(f"{c.name} ({c.order} operations, {c.mean:.2f})"
                                     for c in others) + f"; this one {s.group.mean:.2f}")
    if args.elements:
        inside = numbers(s.structure.atoms, group)
        print("in the cell: " + " ".join(f"{k}{inside[k]:g}" for k in sorted(inside, key=lambda k: (
            k != "C", k))) + ", as the density tells; elements next to each other in the table are "
            "easily mistaken, so compare with the chemistry")
    else:
        print(f"{s.formula_units} formula units in the cell" + ("" if args.Z else
              " (the number that fits the data best; -Z sets it)"))
    for i, a in enumerate(s.structure.atoms):
        line = f"  {a.label:6s} multiplicity {s.structure.multiplicity(i):3d}  " \
               f"x = {np.round(a.x, 4).tolist()}"
        if a.label in s.steps:
            line += f"  {s.steps[a.label]}"
            if a.crenel is not None and a.crenel[1] < 1:
                line += f" around x4 = {a.crenel[0] % 1:.3f}, {a.crenel[1]:.3f} wide"
            elif a.crenel is not None:
                line += f" that jumps half a period from x4 = {a.crenel[0] % 1:.3f}"
        elif a.label in s.changes and s.changes[a.label] < 0.3:
            line += "  its density almost vanishes at some t: perhaps an occupational wave " \
                    "or a crenel"
        print(line)
    for a, b in s.pairs:
        print(f"{a} and {b} share a site, with occupancies that change along t: perhaps they are "
              "crenels")
    if s.missing:
        print("not found: " + ", ".join(f"{n:g} {k}" for k, n in s.missing.items())
              + " in the cell")
    if (args.elements or {"H", "D"} & set(formula(args.contents))) and radiation != "neutron":
        print("hydrogen is not looked for here: `complete` does that, and tells C, N and O apart")
    out = Path(args.output or path.with_suffix("").as_posix() + "_solved.yaml")
    new = solved_document(doc, s.structure, fractions, phase, s.pairs)
    if law is not None:
        new["refine"]["twin"] = {"laws": [law.tolist()], **new["refine"]["twin"]}
    dump(with_paths(new, path.parent, out.parent), out)
    print(f"wrote {out}; refine it, then look at a difference map")
    return 0


def _molecules(args):
    """The pieces to place: molecules of files, and single atoms."""
    from .molecules import read_molecule
    from .place import Molecule, turning
    out, wanted = [], args.torsions or []
    for k, name in enumerate(args.molecules):
        if not Path(name).suffix:
            if not re.fullmatch("[A-Z][a-z]?", name):
                raise ValueError(f"{name}: neither a file (.xyz, .mol, .sdf, .pdb) nor an element")
            out.append(Molecule.make([name], np.zeros((1, 3)), name=name))
            continue
        elements, X = read_molecule(name, not args.no_hydrogens)
        bonds = []
        if wanted == ["all"]:
            bonds = turning(elements, X)
        elif wanted and k == 0:
            bonds = [t.split(",") for t in wanted]
            if any(len(t) != 2 or not all(v.isdigit() and 0 < int(v) <= len(X) for v in t)
                   for t in bonds):
                raise ValueError("--torsions: all, or pairs of atoms of the first file, counted "
                                 "from 1, such as 5,7")
            bonds = [[int(v) - 1 for v in t] for t in bonds]
        out.append(Molecule.make(elements, X, bonds, Path(name).name))
        print(f"{Path(name).name}: {len(elements)} atoms" + (", bonds that can turn: " if bonds
              else "") + ", ".join(f"{elements[a]}{a + 1}-{elements[b]}{b + 1}" for a, b in bonds))
    return out


def place_molecules(args):
    """Molecules of known shape in the cell of a powder."""
    from .place import Search, contacts, placed
    from .project import powder_with
    path = Path(args.project)
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if not isinstance(doc, dict) or "phases" not in doc:
        raise ValueError(f"{path}: not the project of a powder; `solve` finds the atoms of a "
                         "single crystal")
    names = [b.get("name") for b in doc["phases"] or []]
    block = next((b for b in doc["phases"] if b.get("name") == (args.phase or names[0])), {})
    if not block.get("symmetry"):
        raise ValueError("the phase needs its space group, `symmetry`")
    molecules = _molecules(args)
    doc, structure, shared, _ = _extracted(doc, path.parent, args)
    cell, group = structure.cell, structure.group
    found = Search(structure, shared, molecules, args.U).run(
        args.tries, args.seed, log=lambda line: print("  " + line, flush=True))
    elements = [m.elements for m in molecules]
    if not 0 < args.take <= len(found):
        raise ValueError(f"--take: {len(found)} places were found")
    print("    R      found  shortest distances to other molecules")
    for k, (R, n, x, _) in enumerate(found[:max(5, args.take)], 1):
        near = contacts(cell, group, elements, x)
        print(f"{k:2d}  {R:.4f}  {n:4d}   " + ", ".join(
            f"{elements[a[0]][a[1]]}...{elements[b[0]][b[1]]} {d:.2f}" for d, a, b in near))
    if found[0][1] < 2:
        print("  the best was found only once: with more --tries there may be a better one")
    if len(found) > 1 and found[1][0] < 1.1 * found[0][0]:
        print("  the second is nearly as good: refine both (--take 2)")
    _, _, X, U = found[args.take - 1]
    block = next(b for b in doc["phases"] if b["name"] == args.phase)
    model = placed(block, molecules, X, U)
    out = Path(args.output or path.with_suffix("").as_posix() + "_placed.yaml")
    dump(with_paths(powder_with(doc, args.phase, model), path.parent, out.parent), out)
    print(f"wrote {out}; refine it")
    return 0


def complete_structure(args):
    """Tell light atoms apart and place hydrogens."""
    from .complete import Completion
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        raise ValueError("a powder pattern does not show hydrogens or tell C, N and O apart")
    with_one_set(p, "`complete`")
    c = Completion(p, formula(args.contents) if args.contents else None,
                   log=lambda line: print("  " + line, flush=True))
    doc = c.run(anisotropic=not args.isotropic)
    if c.renamed:
        print("another element: " + ", ".join(f"{a} is now {b}" for a, b in c.renamed.items()))
    print(f"{c.found:g} hydrogens in the cell" + (f", {c.wanted:g} in the formula"
                                                  if c.wanted is not None else ""))
    for site, choice in zip(c.labels, c.chosen):
        if choice.count:
            print(f"  {site:6s} {choice.element}H{choice.count if choice.count > 1 else ''}")
    if c.wanted is not None and abs(c.found - c.wanted) > 0.5:
        print(f"  {abs(c.wanted - c.found):g} too {'few' if c.found < c.wanted else 'many'}: "
              "look at a difference map")
    if c.doubt:
        print("these could as well be the other way round: "
              + ", ".join(f"{c.labels[a]} and {c.labels[b]}" for a, b, _ in c.doubt))
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_complete.yaml")
    dump(with_paths(doc, p.folder, out.parent), out)
    print(f"R1 {c.R:.4f}; wrote {out}; refine it, and check that the hydrogen bonds make sense")
    return 0


def add_hydrogens(args):
    """Hydrogens from the geometry of a molecule."""
    from .complete import without_hydrogens
    from .hydrogens import Hydrogens
    path = Path(args.project)
    p = Project.load(path)
    powder, doc = isinstance(p, PowderProject), p.doc
    if powder:
        name = ordinary_phase(p.phases, args.phase).name
        block = next(b for b in doc["phases"] if b["name"] == name)
    else:
        name, block = None, doc

    def whole(block):
        return {**doc, "phases": [block if b["name"] == name else b for b in doc["phases"]]} \
            if powder else block
    if args.replace:
        block = without_hydrogens(block)
        p = type(p)(whole(block), p.folder)
    density = None
    if (powder or doc.get("data")) and not args.no_map:
        structure, amplitudes = _amplitudes(p, name, args.pattern)
        density = Map(structure, amplitudes, stol=0.6)
    else:
        structure = next(ph for ph in p.phases if ph.name == name).structure if powder \
            else p.structure
    h = Hydrogens(structure, formula(args.contents) if args.contents else None, args.atoms,
                  "D" if args.deuterium else "H", density)
    if not h.placed:
        raise ValueError("no atom lacks a hydrogen")
    block, told = h.added(block)
    print(" ".join(told))
    print(f"{h.found:g} hydrogens in the cell" + (
        f", {h.wanted:g} in the formula" if h.wanted is not None else ""))
    out = Path(args.output or path.with_suffix("").as_posix() + "_h.yaml")
    dump(with_paths(whole(block), p.folder, out.parent), out)
    print(f"wrote {out}; `distances --hydrogen` lists the hydrogen bonds")
    return 0


def _fractions(text, what, counts):
    try:
        out = [float(Fraction(v)) for v in str(text).split(",")]
    except (ValueError, ZeroDivisionError):
        out = []
    if len(out) not in counts:
        raise ValueError(f"{what} needs {' or '.join(map(str, counts))} numbers or fractions with "
                         "commas between them, such as 1/4,0,0")
    return out


def import_shelx(args):
    notes = []
    dump(from_shelx(args.ins, args.hkl, notes), args.output)
    for line in notes:
        answers.warn(line)
    return 0


def index_peaks(args):
    """The cell and the modulation vectors of a list of peaks."""
    from . import peaks
    p = peaks.read(args.peaks, peaks.wavelength(args.wavelength))
    print(f"{len(p)} peaks, to d = {1 / np.linalg.norm(p.x, axis=1).max():.3f} A")
    if p.notes:
        print("in the file: " + "; ".join(p.notes))
    if args.keep_cell:
        if p.UB is None:
            raise ValueError("--keep-cell: the file holds no orientation matrix")
        UB, lattice = p.UB, ""
    else:
        UB, lattice, _ = peaks.conventional(peaks.find_cell(p.x, p.I, args.longest))
        lattice = f"lattice {lattice}: "
    UB, vectors, n, ok = peaks.find_q(p.x, UB, p.I, args.vectors, args.order, args.within,
                                      args.least / 100)
    main = ok & (n[:, 3:] == 0).all(axis=1)
    letter = peaks.centring(n[main, :3])
    print(f"{lattice}cell " + " ".join(f"{v:.4f}" for v in peaks.cell_of(UB))
          + f", centring {letter}")
    print(f"main reflections: {100 * main.mean():.1f} % of the peaks")
    rotations = peaks.lattice_rotations(UB)
    exact = []
    for k, v in enumerate(vectors, 1):
        q, fixed = peaks.settle(v.q, v.s, rotations)
        exact.append(q)
        shares = ", ".join(f"order {m}: {100 * s:.1f} %" for m, s in v.found if m)
        print(f"q{k} = " + " ".join("0" if i in fixed and c == 0 else f"{c:.5f}"
                                      for i, c in enumerate(q))
              + f"   ({shares})")
        images = {tuple(np.round(peaks._short(R @ q), 4)) for R in rotations}
        others = [i for i in images if min(abs(np.array(i) - w).max() for u in vectors
                                           for w in (peaks._short(u.q),)) > .01]
        if len(images) > 1:
            print(f"    the lattice's symmetry turns it into {len(images)} vectors"
                  + (f", {len(others)} of them without peaks here" if others else ""))
    print(f"{100 * ok.mean():.1f} % of the peaks are indexed, each index within {args.within:g}"
          + ("" if vectors else "; no modulation vector stands out"))
    out = Path(args.output) if args.output else Path(args.peaks).with_suffix(".index.txt")
    names = "h k l".split() + [f"m{k + 1}" for k in range(len(vectors))]
    np.savetxt(out, np.column_stack([n, p.I, p.x])[ok],
               fmt=["%4d"] * n.shape[1] + ["%.6g"] + ["%.6f"] * 3,
               header="cell " + " ".join(f"{v:.5f}" for v in peaks.cell_of(UB)) + "\n"
               + "".join("q " + " ".join(f"{c:.6f}" for c in q) + "\n" for q in exact)
               + "UB (1/A) " + " ".join(f"{v:.7f}" for v in UB.ravel()) + "\n"
               + " ".join(names) + " peak_height x y z")
    written = [str(out)]
    if args.plot:
        written.append(f"{out.with_suffix('')}.png")
        plot_folded(written[-1], p.x @ np.linalg.inv(UB).T, n, ok, exact)
    print("wrote " + ", ".join(written))
    return 0


def _extra_lines(args):
    """Spacings of the extra lines, the cell and the centring of a find-k command."""
    from . import peaks
    if Path(args.source).suffix.lower() not in (".yaml", ".yml"):
        d = np.atleast_1d(np.loadtxt(args.source, usecols=0))
        if args.wavelength:
            d = peaks.wavelength(args.wavelength) / (2 * np.sin(np.radians(d / 2)))
        if not args.cell:
            raise ValueError("--cell: the six cell parameters are needed with a list of lines")
        return d, args.cell, args.centring or "P"
    p = Project.load(args.source)
    if not isinstance(p, PowderProject):
        raise ValueError("find-k needs a powder project or a list of lines")
    r = p.refinement()
    pat = pick(powders(r.patterns), args.pattern, "pattern")
    if pat.signed:
        raise ValueError("a pair distribution function has no reflections")
    i = place_of(r.patterns, pat)
    yc = r.calculate()[0]
    start = sum(len(q.x) for q in r.patterns[:i])
    lines, n = peaks.leftover(pat, yc[start:start + len(pat.x)], args.least)
    phase = pick(r.phases_in(pat), args.phase, "phase")
    if args.range:
        lines = [v for v in lines if args.range[0] <= v[0] <= args.range[1]]
    if not lines:
        raise ValueError("no line is left over; --least lowers the height one needs")
    length = np.geomspace(1e-3, 4, 40000)
    with np.errstate(all="ignore"):
        inside = pat.nominal_position(length)
        inside = (inside > pat.x[0]) & (inside < pat.x[-1])
    length = np.linspace(length[inside].min(), length[inside].max(), 400)
    x = np.array([v[0] for v in lines])
    d = peaks.spacings(pat.x, x, r.curves(i, phase, length), length, n)
    st = phase.structure
    shifts = np.array([op.v[:3] for op in st.group.operations
                       if np.array_equal(op.R3, np.eye(3)) and op.time > 0], float)
    H = np.array(list(np.ndindex(7, 7, 7))) - 3
    here = H @ shifts.T
    letter = args.centring or peaks.centring(H[(abs(here - np.rint(here)) < 1e-6).all(axis=1)])
    own = peaks.on_cell(d, st.cell.parameters, letter)
    known = np.concatenate([r._length(ph, r.peaks[i, ph.name].H) for ph in r.phases_in(pat)])
    new = np.array([abs(known - 1 / v).min() > 1.5e-3 for v in d])
    print(f"{len(d)} lines are left over in {pat.name or 'the pattern'}:")
    for k, (p, height) in enumerate(lines):
        note = "" if not own[k] else "   on a line of the cell itself" \
            + (", absent in the group" if new[k] else "")
        print(f"  {pat.axis_name} {p:9.3f}  d {d[k]:8.4f} A  {height:6.1f} sigma{note}")
    print(f"k = (0 0 0) explains {own.sum()} of the {len(d)}"
          + (f", {(own & new).sum()} of them absent in the group" if (own & new).any() else ""))
    if own.sum() > len(d) / 2 and (own & new).any():
        print("lines of the cell that the group forbids are no misfit of the model: k = 0, or a "
              "lower symmetry")
    elif own.any():
        print("those can be a misfit of the model as well as k = 0")
    if (~own).sum() < 2:
        return None, st.cell.parameters, letter
    return d[~own], st.cell.parameters, letter


def find_k(args):
    """The propagation vectors that put a satellite on every extra line of a powder."""
    from . import peaks
    if args.profile:
        from .satellite_commands import profile
        return profile(args)
    d, cell, letter = _extra_lines(args)
    if d is None:
        return 0
    print(f"{len(d)} lines, cell " + " ".join(f"{v:.5g}" for v in cell) + f", centring {letter}")
    found = peaks.find_k(d, cell, None, letter, args.step, args.best)
    print("merit   k                          mean misfit in 1/A")
    for merit, k, miss in found:
        print(f"{merit:6.1f}  " + " ".join(f"{c:8.4f}" for c in k) + f"   {miss:.5f}")
    if found[0][0] < 3:
        print("none of them stands out: a merit near 1 is what chance gives")
    elif len(found) > 1 and found[1][0] > .7 * found[0][0]:
        print("several fit about as well: more lines, or their intensities (aperiodic magnetic), "
              "have to decide")
    return 0


def start_background(args):
    """A background that runs below the peaks, and functions fitted to it."""
    from .background import beneath, fitted, line_width
    p = _patterns(args.project)
    doc = dict(p.doc)
    doc["patterns"] = [dict(b) for b in doc["patterns"]]
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_background")
    if args.at and args.width:
        raise ValueError("--at takes the background at places, --width finds it: use one")
    peaks, width, curves = args.peaks, args.width, []
    for block in doc["patterns"]:
        name = block.get("name")
        if args.pattern not in (None, name):
            continue
        fit = p.lines(name)
        pat, title = fit.pat, name or "pattern"
        unit = "us" if fit.tof else "deg"
        rest = pat.y - pat.beside() if pat.background_measured is not None else pat.y
        if args.at:
            half = 2 * line_width(pat.x, pat.y)
            at = np.array(sorted(args.at))
            near = [rest[abs(pat.x - v) <= half] for v in at]
            if any(len(v) == 0 for v in near):
                raise ValueError("--at: there are no points at " + ", ".join(
                    f"{v:g}" for v, r in zip(at, near) if not len(r)))
            level = np.array([np.quantile(v, .25) for v in near])
        else:
            width = width or 8 * line_width(pat.x, pat.y)
            curve = beneath(pat.x, rest, pat.sigma, width)
            at = np.linspace(pat.x[0], pat.x[-1], args.points)
            level = np.interp(at, pat.x, curve)
            print(f"{title}: what is narrower than {width:.3g} {unit} counts as a peak")
        for key in ("background_points", "background_peaks", "background_function"):
            block.pop(key, None)
        if args.fix:
            block["background"] = 1
            block["background_points"] = [[float(f"{a:.7g}"), float(f"{b:.6g}")]
                                          for a, b in zip(at, level)]
            shown = np.interp(pat.x, at, level)
        else:
            small, res = fitted(pat, at, level, args.terms, args.function, peaks,
                                args.peak_width)
            off = np.sqrt(np.mean((small.y / small.background_curve() - 1) ** 2))
            print(f"{title}: {res.n_parameters} terms follow it to {100 * off:.2f} % "
                  f"({'converged' if res.converged else 'NOT CONVERGED'})")
            for i, row in enumerate(small.extras.peaks):
                print(f"  broad peak at {row[0]:.4g}, area {row[1]:.5g}, FWHM {row[2]:.4g} {unit}")
            peaks = small.extras.peaks.tolist() if args.peaks else None
            block["background"] = [float(f"{v:.8g}") for v in small.background]
            if args.function != "chebyshev":
                block["background_function"] = args.function
            if small.background_inverse is not None:
                block["background_inverse"] = float(f"{small.background_inverse:.8g}")
            if peaks:
                block["background_peaks"] = [[float(f"{v:.8g}") for v in r] for r in peaks]
            whole = replace(pat, background=small.background, background_function=args.function,
                            background_inverse=small.background_inverse, points=None,
                            background_peaks=peaks)
            shown = whole.background_curve()
        curves.append((title, pat, at, level, shown))
    if not curves:
        raise ValueError(f"no pattern is called {args.pattern}")
    dump(with_paths(doc, p.folder, out.parent), f"{out}.yaml")
    plot_backgrounds(f"{out}.png", curves)
    print(f"wrote {out}.yaml, {out}.png")
    return 0


def fit_lines(args):
    """Single lines of a powder pattern, without a cell."""
    from .lines import search
    p = _patterns(args.project)
    fit = p.lines(args.pattern)
    if args.limits:
        doc = {**p.doc, "patterns": [
            {**b, "limits": list(args.limits)} if args.pattern in (None, b.get("name")) else b
            for b in p.doc["patterns"]]}
        p = PowderProject(doc, p.folder)
        fit = p.lines(args.pattern)
    kept = [v for v in fit.lines if fit.pat.x[0] <= v.x <= fit.pat.x[-1]]
    if len(kept) < len(fit.lines):
        print(f"{len(fit.lines) - len(kept)} lines beyond the limits are left out")
        fit.lines = kept
        fit.sort()
    if args.cell:
        from .calibration import expected
        fit.place(expected(fit.pat, _cell_of(args, p), args.group)[2])
        print(f"{len(fit.lines)} lines where the cell has them")
    for x in args.drop or ():
        fit.drop(x)
    for x in args.add or ():
        fit.add(x)
    if args.free:
        fit.free = [*fit.FREE, *args.free]
    if args.find or not fit.lines:
        print("searching the lines")
        search(fit, args.least, args.faintest / 100, args.shoulder / 100, say=lambda n, new, k, res:
               print(f"  {new} more, {k} in all: Rwp {res.Rwp:.4f}", flush=True))
        if not fit.lines:
            raise ValueError("no line stands out; --least lowers what one needs")
        if not args.free:
            fit.free = [*fit.FREE, *(k for k in (("sig1", "gam1") if fit.tof else ("W", "X"))
                                     if k in fit.pat.profile)]
    if args.own:
        fit.own(args.own)
    fit.approach()
    res = fit.refine(args.cycles)
    pat, unit = fit.pat, "us" if fit.tof else "deg"
    print(f"{'converged' if res.converged else 'NOT CONVERGED'}: Rwp {res.Rwp:.4f}, Rexp "
          f"{res.Rexp:.4f}, S {res.goof:.3f}, {res.n_data} points, {res.n_parameters} parameters")
    show_values(res, silent={n for n in res.values if n.startswith("line")})
    x = np.array([v.x for v in fit.lines])
    d, width = fit.spacing(x), fit.widths()
    print(f"line  {pat.axis_name:>10s} {'d (A)':>14s} {'area':>12s}   FWHM ({unit})")
    for i, line in enumerate(fit.lines, 1):
        print(f"{i:4d} {number(line.x, res.esds[f'line{i}.x']):>14s} {d[i - 1]:11.5f} "
              f"{number(line.area, res.esds[f'line{i}.area']):>14s} {width[i - 1]:10.5g}"
              + ("  its own" if line.own else ""))
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_lines")
    dump(with_paths(p.with_lines(fit, args.pattern), p.folder, out.parent), f"{out}.yaml")
    np.savetxt(f"{out}.txt", np.column_stack([
        x, [res.esds[f"line{i + 1}.x"] for i in range(len(x))], d, [v.area for v in fit.lines],
        [res.esds[f"line{i + 1}.area"] for i in range(len(x))], width]),
        fmt="%.6f %.2g %.6f %.6g %.2g %.5g",
        header=f"{pat.axis_name} esd d area esd FWHM")
    plot_lines(f"{out}.png", fit)
    print(f"wrote {out}.yaml, {out}.txt, {out}.png")
    return 0 if res.converged else 1


def _patterns(path):
    p = Project.load(path)
    if not isinstance(p, PowderProject):
        raise ValueError("this needs a powder project")
    return p


def _cell_of(args, p):
    """The cell and the group of --cell and --group, or of the only phase of the project."""
    if args.cell is None:
        if len(p.phases) != 1:
            raise ValueError("--cell and --group: the known cell and its space group")
        phase = p.phases[0]
        args.group = args.group or next(b["symmetry"] for b in p.doc["phases"])
        return phase.structure.cell.parameters
    if not args.group:
        raise ValueError("--group: the space group of the cell")
    return _whole_cell(args)


def _whole_cell(args):
    """All six numbers of --cell."""
    given = list(args.cell)
    if len(given) == 1:
        given *= 3
    if len(given) == 2:              # a and c
        import gemmi
        found = gemmi.find_spacegroup_by_name(args.group)
        six = found is not None and found.crystal_system_str() in ("trigonal", "hexagonal")
        return [given[0], given[0], given[1], 90, 90, 120 if six else 90]
    if len(given) == 3:
        return [*given, 90, 90, 90]
    if len(given) != 6:
        raise ValueError("--cell: a, a c, a b c, or all six numbers")
    return given


def calibrate(args):
    """The terms of an instrument from the lines of a known cell."""
    from .calibration import FREE, apply
    from .calibration import calibrate as solve
    p = _patterns(args.project)
    fit = p.lines(args.pattern)
    if len(fit.lines) < 3:
        raise ValueError("fit the lines of the pattern first, by `aperiodic lines`")
    pat = fit.pat
    free = args.free or (FREE["us"] if fit.tof else FREE["deg"][:1])
    res = fit.refine(0)
    esds = [res.esds[f"line{k}.x"] for k in range(1, len(fit.lines) + 1)]
    found = solve(fit, esds, _cell_of(args, p), args.group, free)
    unit = "us" if fit.tof else "deg"
    print(f"{found.used.sum()} of {len(fit.lines)} lines used; S {found.goof:.2f}, usual miss "
          f"{np.median(abs(found.missed[found.used])):.3g} {unit}")
    for name, v in found.values.items():
        print(f"  {name:14s} {number(v, found.esds[name])}")
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_calibrated")
    x = np.array([v.x for v in fit.lines])
    table = np.column_stack([found.hkl, x, esds, found.d, found.missed, found.used])
    np.savetxt(f"{out}.txt", table, fmt="%4d %4d %4d %.6f %.2g %.6f %.3g %d",
               header=f"h k l {pat.axis_name} esd d observed-calculated used")
    apply(pat, found.values)
    dump(with_paths(p.with_lines(fit, args.pattern), p.folder, out.parent), f"{out}.yaml")
    plot_calibration(f"{out}.png", pat, x, esds, found)
    print(f"wrote {out}.yaml, {out}.txt, {out}.png")
    return 0


def fit_profile(args):
    """An empirical profile in place of fundamental parameters."""
    from .lines import conventional
    p = _patterns(args.project)
    k, blocks = 0, p.doc["patterns"]
    if len(blocks) > 1:
        names = [b.get("name") for b in blocks]
        if args.pattern not in names:
            raise ValueError("choose a pattern with --pattern: " + ", ".join(map(str, names)))
        k = names.index(args.pattern)
    given = PowderProject({"patterns": [blocks[k]]}, p.folder).patterns(
        lambda block, path, read: np.linspace(10.0, 100.0, 50))[0]
    if "two_theta" in blocks[k] or blocks[k].get("pairs"):
        raise ValueError("fundamental parameters are for angles")
    fit, res = conventional(given, *args.range, args.count, args.wide, args.step, args.free)
    print(f"{'converged' if res.converged else 'NOT CONVERGED'}: Rwp {res.Rwp:.4f} over "
          f"{len(fit.lines)} lines of {fit.y.max():.0f} counts, step "
          f"{fit.pat.x[1] - fit.pat.x[0]:g} deg")
    show_values(res, silent={n for n in res.values if n.startswith("line")})
    x = np.array([v.x for v in fit.lines])
    print("   2theta     found at   FWHM (deg)")
    for x0, x1, w in zip(np.linspace(*args.range, args.count), x, fit.widths()):
        print(f"{x0:9.2f} {x1:12.5f} {w:12.5f}")
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_profile")
    np.savetxt(f"{out}.txt", np.column_stack([fit.pat.x, fit.y, fit.yc]), fmt="%.5f %.6g %.6g",
               header="2theta fundamental empirical")
    block = {key: v for key, v in blocks[k].items() if key not in ("emission", "instrument")}
    waves = [float(v) for v in fit.pat.wavelength]
    block |= {"wavelength": waves if len(waves) > 1 else waves[0],
              "profile": {key: float(f"{v:.6g}") for key, v in fit.pat.profile.items()}}
    if len(waves) > 1:
        block["ratio"] = [float(f"{v:.6g}") for v in fit.pat.ratio]
    if given.radius:
        block["radius"] = float(given.radius)
    doc = {**p.doc, "patterns": [*blocks[:k], block, *blocks[k + 1:]]}
    dump(with_paths(doc, p.folder, out.parent), f"{out}.yaml")
    plot_profile(f"{out}.png", fit)
    print(f"wrote {out}.yaml, {out}.txt, {out}.png")
    return 0 if res.converged else 1


def powder_cell(args):
    """The unit cell that explains the fitted lines of a powder pattern."""
    from . import indexing
    p = _patterns(args.project)
    fit = p.lines(args.pattern)
    if len(fit.lines) < 4:
        raise ValueError("fit the lines of the pattern first, by `aperiodic lines`")
    res = fit.refine(0)
    lines = [(k, v) for k, v in enumerate(fit.lines, 1)
             if not any(abs(v.x - x) < fit.width_at(v.x)[0] for x in args.without or ())]
    esd = np.array([res.esds[f"line{k}.x"] for k, _ in lines])
    x = np.array([v.x for _, v in lines])
    if fit.tof:                      # as angles of a wavelength at which they lie apart
        if args.zero:
            raise ValueError("--zero is for angles; `calibrate` finds that of a flight time")
        d = fit.spacing(x)
        wave = 1.2 * d.min()
        esd = esd * abs(np.gradient(d, x)) * 2 * np.degrees(np.tan(np.arcsin(wave / 2 / d))) / d
        x = indexing.positions(d, wave)
    else:
        x, wave = fit.angle(x), fit.pat.wavelength[0]
    lattices = args.lattice or indexing.LATTICES
    unknown = set(lattices) - set(indexing.LATTICES)
    if unknown:
        raise ValueError(f"--lattice {' '.join(sorted(unknown))}: use "
                         + ", ".join(indexing.LATTICES))

    def say(lattice, limits, found):
        best = max((f.M for f in found), default=0)
        print(f"  {lattice}: {limits[0]:.0f} to {limits[1]:.0f} A^3"
              + (f", best merit {best:.1f}" if found else ""), flush=True)
    print(f"{len(x)} lines; the merit is of the first {min(args.first, len(x))}")
    found = indexing.index(x, wave, esd, args.zero, lattices, args.first, args.spare, args.longest,
                           args.volume, args.trials, args.seed, args.least, args.enough, say=say)
    if not found:
        raise ValueError("no cell found: more --trials, a --spare line for a second phase, or "
                         "--zero may help")
    print(" n  merit  lattice   volume  lines possible, explained   cell")
    for k, f in enumerate(found, 1):
        print(f"{k:2d} {f.M:7.1f}  {f.lattice:3s} {f.cell.volume:12.3f}  {f.possible:6d}  "
              f"{f.indexed.sum():3d} of {len(x)}   "
              + " ".join(number(v, e) for v, e in zip(f.cell.parameters, f.esd))
              + (f"   zero {f.zero:.4f}" if args.zero else ""))
    if args.take > len(found):
        raise ValueError(f"--take {args.take}: there are {len(found)}")
    best = found[args.take - 1]
    if best.M < 10:
        print("a merit below 10 is what chance can give")
    for k in np.flatnonzero(~best.indexed):
        print(f"cell {args.take} does not explain the line at {lines[k][1].x:.5g}")
    groups = indexing.absences(best, x, wave, args.first, args.spare)
    print(f"absences for cell {args.take}: merit, lines possible, lines seen though forbidden")
    for M, possible, seen, names in groups[:8]:
        print(f"  {M:7.1f} {possible:4d} {seen:4d}   {', '.join(names[:6])}"
              + (f" and {len(names) - 6} more" if len(names) > 6 else ""))
    group = args.group or groups[0][3][-1]
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_cell.yaml")
    dump(with_paths(_le_bail(p.doc, best, group, args.pattern), p.folder, out.parent), out)
    print(f"wrote {out}, with cell {args.take} and {group} for a Le Bail fit by `refine`")
    return 0


def _le_bail(doc, found, group, pattern=None):
    """The project with an empty phase of this cell, ready for a Le Bail fit."""
    phase = {"name": "phase", "cell": [round(v, 6) for v in found.cell.parameters],
             "symmetry": group, "lebail": True}
    blocks = [dict(b) for b in doc["patterns"] if pattern in (None, b.get("name"))
              and not b.get("pairs")]
    if len(blocks) == 1:
        blocks[0].pop("name", None)
    for block in blocks:
        block["phases"] = {"phase": {}}
        if found.zero:
            block["zero"] = round(block.get("zero", 0.0) + found.zero, 6)
    return {"title": doc.get("title", "powder"), "phases": [phase], "patterns": blocks,
            "refine": {"free": [["b[0-9]*"], ["phase:[abc]", "phase:alpha", "phase:beta",
                                              "phase:gamma"]]}}


def integrate(args):
    """Intensities of the reflections on detector images."""
    from concurrent.futures import ProcessPoolExecutor
    from . import integrate as images
    from .images import open_scans
    from .peaks import wavelength
    from .plots import plot_integrated
    scans = [images.adapted(s, args.wavelength and wavelength(args.wavelength), args.distance,
                            args.centre, args.axis, args.polarization, args.mask or ())
             for s in open_scans(args.images)]
    for s in scans:
        for note in s.notes:
            print(f"{s.name}: {note}")
    out = Path(args.output)
    if out.suffix in (".yaml", ".yml", ".hkl"):
        out = out.with_suffix("")
    count = min(images.workers(), args.processes or 99)
    with ProcessPoolExecutor(count) as pool:
        scans, spots, found, result, dmin, shares = images.process(
            scans, args.cell, args.q, args.vectors, args.order, args.dmin,
            pool if count > 1 else None, lambda line: print(line, flush=True), args.domains)
    wave = scans[0].wavelength
    doc = {"title": out.name, "cell": [round(float(v), 4) for v in found.setting.cell],
           "cell_esd": [round(float(v), 5) for v in found.cell_esd]}
    if len(found.setting.q):
        q = [[round(float(c), 5) for c in v] for v in found.setting.q]
        doc["q"] = q[0] if len(q) == 1 else q
    doc["symmetry"], told = images.symmetry_of(found, result, shares)
    doc["atoms"] = []
    data = out.with_suffix(".raw.hkl")
    if wave < .06:                                      # `scale` is for X-rays and neutrons
        doc |= {"radiation": "electron", "wavelength": round(float(wave), 6)}
        from .data import Reflections
        measured = Reflections.make(result.H, result.I, result.sigma)
        measured.components = result.components
        write_free(data, measured)
        kind = "hklmnp"[:measured.H.shape[1]] if len(shares) == 1 else \
            "hklmnp"[:result.H.shape[1]] + "5"
        doc["data"] = {"file": data.name, "format": kind}
    elif len(shares) > 1:
        doc |= {"wavelength": round(float(wave), 6), "scaling": {
            "file": data.name, "format": "columns", "columns": images.write_twin(data, result)}}
    else:
        doc |= {"wavelength": round(float(wave), 6), "scaling": {"file": data.name}}
        images.write_cosines(data, result)
    if len(shares) > 1:
        doc["refine"] = {"twin": {"fractions": [round(float(v), 4) for v in shares[1:]]}}
    dump(doc, out.with_suffix(".yaml"))
    plot_integrated(scans, spots, found, result, out.with_suffix(".png"))
    print("\n".join(told))
    print(f"wrote {data}, {out.with_suffix('.yaml')}, {out.with_suffix('.png')}"
          + ("" if wave < .06 else f"; next: aperiodic scale {out.with_suffix('.yaml')}"))
    return 0


def scale(args):
    """Intensities as measured to a file for the refinement."""
    from .plots import plot_scales
    from .scaling import run
    path = Path(args.project)
    p = Project.load(path)
    if isinstance(p, PowderProject):
        raise ValueError("'scale' is for single crystals")
    out, raw, lines, kind = run(p)
    print("\n".join(lines))
    stem = Path(args.output) if args.output else path.with_name(path.stem + "_scaled")
    if stem.suffix in (".yaml", ".yml"):
        stem = stem.with_suffix("")
    data = stem.with_suffix(".hkl")
    if (p.folder / p.doc["scaling"]["file"]).resolve() == data.resolve():
        raise ValueError(f"{data} is the file as measured; give another name with -o")
    refl, several = out.refl, kind.endswith("5")
    n = len(kind) - several
    refl.H = refl.H[:, :n]
    if several:
        refl.components.H = refl.components.H[:, :n]
    write_free(data, refl, header="  ".join(kind[:n]) + "  I  sigma" + "  domain" * several
               + ", corrected by aperiodic scale")
    doc = with_paths(p.doc, p.folder, stem.parent)
    old = doc.get("data") if isinstance(doc.get("data"), dict) else {}
    doc["data"] = {**{k: v for k, v in old.items() if k in ("merge", "friedel", "transform")},
                   "file": data.name, "format": kind}
    dump(doc, stem.with_suffix(".yaml"))
    plot_scales(out, raw, stem.with_suffix(".png"))
    print(f"wrote {data}, {stem.with_suffix('.yaml')}, {stem.with_suffix('.png')}")


def export(args):
    """Files for SHELXL, SHELXT, SIR, FullProf, a CIF or PDB of the model, or the data of a
    powder."""
    from . import export as to
    path = Path(args.project)
    model = args.to in ("cif", "pdb", "pcr", "magcalc") and path.suffix.lower() not in (".yaml", ".yml")
    p = None if model else Project.load(path)
    stem = Path(args.output) if args.output else path.with_name(path.stem + "_" + args.to)
    if stem.suffix in (".ins", ".sir", ".cif", ".hkl", ".pdb", ".pcr", ".xye", ".fxye"):
        stem = stem.with_suffix("")
    title = path.stem if model else p.doc.get("title", stem.name)
    if args.to == "pcr":
        return export_fullprof(args, path, p, stem, title)
    if args.to == "magcalc":
        return export_magcalc(args, path, p, stem, title)
    if args.to in ("cif", "pdb"):
        from .modes_commands import structure_of
        st = structure_of(path) if model else ordinary_phase(p.phases, args.phase, True).structure \
            if isinstance(p, PowderProject) else p.structure
        write = to.write_model if args.to == "cif" else to.write_pdb
        notes = write(st, f"{stem}.{args.to}", title)
        print("\n".join([f"wrote {stem}.{args.to}", *(["not in this file:"] if notes else []),
                         *(f"  {n}" for n in notes)]))
        return
    if args.to in ("xye", "fxye"):
        if not isinstance(p, PowderProject):
            raise ValueError(f"{args.to}: for powder patterns")
        patterns = powders(p.patterns())
        for pat in patterns:
            name = f"{stem}_{pat.name}" if len(patterns) > 1 else str(stem)
            to.write_pattern(pat, f"{name}.{args.to}", title, args.to == "fxye")
            print(f"wrote {name}.{args.to}: {len(pat.x)} points of {pat.name}")
        return
    if isinstance(p, PowderProject):
        raise ValueError(f"{args.to}: for single crystals; a phase of a powder can go to a CIF")
    data = p.doc.get("data") or {}
    if isinstance(data, dict) and data.get("file") and \
            (p.folder / data["file"]).resolve() == Path(f"{stem}.hkl").resolve():
        raise ValueError(f"{stem}.hkl is the project's own data; give another name with -o")
    own = p.doc.get("solvent")
    if own and (p.folder / own["file"]).resolve() == Path(f"{stem}.fab").resolve():
        raise ValueError(f"{stem}.fab is the project's own solvent; give another name with -o")
    if args.to == "sir":
        notes, end = to.write_sir(p, stem), "sir"
    else:
        notes, end = to.write_shelx(p, stem, solve=args.to == "shelxt"), "ins"
    print(f"wrote {stem}.{end}" + (f" and {stem}.hkl" if data else "")
          + (f" and {stem}.fab" if own and args.to == "shelxl" else ""))
    if notes:
        print("not in these files:\n" + "\n".join(f"  {n}" for n in notes))


def export_magcalc(args, path, project, stem, title):
    """A project of pyMagCalc for the spin waves of a magnetic structure."""
    from .magcalc import write_magcalc
    from .modes_commands import structure_of
    if isinstance(project, PowderProject):
        phases = [ph for ph in project.phases if any(a.magnetic for a in ph.structure.atoms)]
        if args.phase or len(phases) != 1:
            phases = [ordinary_phase(project.phases, args.phase, True)]
        structure = phases[0].structure
    else:
        structure = structure_of(path) if project is None else project.structure
    file = stem if stem.suffix.lower() in (".yaml", ".yml") else Path(f"{stem}.yaml")
    if file.resolve() == path.resolve():
        raise ValueError(f"{file} is the project itself; give another name with -o")
    said, notes = write_magcalc(structure, file, title, args.spin, args.within, args.path)
    print("\n".join([f"wrote {file}", *(f"  {n}" for n in said), "not in this file:",
                     *(f"  {n}" for n in notes),
                     f"next: put in your exchange constants, then `magcalc check {file.name}` and "
                     f"`magcalc run {file.name}`"]))


def export_fullprof(args, path, project, stem, title):
    """A .pcr file, of all the phases with atoms unless one is named."""
    from .fullprof import write_pcr
    from .modes_commands import structure_of
    from .powder import Phase
    pattern = None
    if isinstance(project, PowderProject):
        phases = [ordinary_phase(project.phases, args.phase, True)] if args.phase else \
            [ph for ph in project.phases if ph.structure.atoms and not ph.stacked]
        patterns = project.patterns()
        named = [pat for pat in patterns if pat.name == args.pattern]
        if args.pattern and not named:
            raise ValueError("--pattern: " + ", ".join(pat.name for pat in patterns))
        pattern = (named or patterns or [None])[0]
        if not args.pattern and len(patterns) > 1:
            print(f"the pattern is {pattern.name}; --pattern takes another")
        if pattern is not None:
            phases = [ph for ph in phases if ph.name in pattern.phases] or phases
        if not phases:
            raise ValueError("no phase with atoms")
    else:
        structure = structure_of(path) if project is None else project.structure
        phases = [Phase(args.phase or path.stem, structure)]
    files, notes = write_pcr(phases, stem, title, pattern)
    print("\n".join([f"wrote {' and '.join(files)}", *(["not in this file:"] if notes else []),
                     *(f"  {n}" for n in notes)]))


def adopt(args):
    """A distorted or magnetic structure in a CIF, of ISODISTORT for instance, put into a project
    of its parent."""
    from .distortion import adopt as put
    path = Path(args.project)
    p = Project.load(path)
    phase = ordinary_phase(p.phases, args.phase, True).name \
        if isinstance(p, PowderProject) else None
    ions = dict(v.split("=", 1) if "=" in v else (v, "") for v in args.ions)
    doc, told, notes = put(p.doc, args.cif, phase, args.axes, args.origin and _fractions(
        args.origin, "--origin", (3,)), ions)
    dump(with_paths(doc, p.folder, Path(args.output).parent), args.output)
    print("\n".join([*told, f"wrote {args.output}"]))
    if notes:
        print("please check:\n" + "\n".join(f"  {n}" for n in notes))


def body(args):
    """A molecule of a file, as a rigid body, in place of the atoms a structure has for it."""
    from .molecules import put, read_molecule
    p = Project.load(args.project)
    phase = None
    if isinstance(p, PowderProject):
        phase = ordinary_phase(p.phases, args.phase, True)
    else:
        with_one_set(p, "`body`")
    doc, told = put(p.doc, phase.structure if phase else p.structure,
                    read_molecule(args.molecule, args.hydrogens), phase and phase.name,
                    args.atoms, args.torsions, args.U, args.anisotropic, args.within)
    dump(with_paths(doc, p.folder, Path(args.output).parent), args.output)
    print("\n".join([*told, f"wrote {args.output}"]))
    return 0


def restrain(args):
    """Restraints on bonds and angles from a table of Mogul."""
    from .restraints import from_mogul
    p = Project.load(args.project)
    if isinstance(p, PowderProject):
        phase = ordinary_phase(p.phases, args.phase, True)
        structure = phase.structure
        block = next(b for b in p.doc["phases"] if b["name"] == phase.name)
    else:
        structure, block = p.structure, p.doc
    found, out = from_mogul(Path(args.table).read_text(encoding="utf-8-sig", errors="replace"),
                            structure)
    print("\n".join(["left out:", *(f"  {line}" for line in out)] if out else []) or
          "every line of the table was taken")
    if not found:
        raise ValueError(f"{args.table}: nothing in it fits the structure")
    block["restraints"] = [*(block.get("restraints") or []), *found]
    dump(with_paths(p.doc, p.folder, Path(args.output).parent), args.output)
    n = {kind: sum(len(b["atoms"]) for b in found if kind in b) for kind in ("distance", "angle")}
    print(f"{n['distance']} distances and {n['angle']} angles are restrained\nwrote {args.output}")
    return 0


def _explained(args, structure):
    """A function of a group: how many of the fitted lines of a pattern it explains, how many it
    allows in their range, and the places of the lines left over."""
    from itertools import product

    from .calibration import position
    fit = _patterns(args.lines).lines(args.pattern)
    if not fit.lines:
        raise ValueError(f"{args.lines}: fit the lines of the pattern first, by `aperiodic lines`")
    x = np.array([v.x for v in fit.lines])
    half = np.array([fit.width_at(v)[0] for v in x]) / 2
    top = 1.02 / fit.spacing(x).min()
    reach = [range(-int(top * v) - 1, int(top * v) + 2) for v in structure.cell.lengths]
    H = np.array([h for h in product(*reach) if h > (0, 0, 0)])
    size = np.linalg.norm(H @ structure.cell.reciprocal, axis=1)
    order = np.argsort(size, kind="stable")
    H, size = H[order][size[order] < top], size[order][size[order] < top]
    at = position(fit.pat, 1 / size)
    H = np.pad(H, ((0, 0), (0, structure.group.d)))

    def look(group=None):
        places = at if group is None else at[~group.absent(H)]
        near = (abs(x[:, None] - places) < half[:, None]).any(axis=1)
        inside = np.sort(places[(places > x.min() - half[0]) & (places < x.max() + half[-1])])
        apart = len(inside[:1]) + int((np.diff(inside) > 1e-5 * x.max()).sum())
        return int(near.sum()), apart, x[~near]
    return look


def _folded(args, p, doc, phase, axes):
    """`transform --modulated` and `transform --supercell`."""
    from . import unfold
    from .transform import axes_name, symbol
    if any((args.origin, args.q, args.group, args.standard, args.equivalent is not None,
            args.subgroups, args.twin)) or args.supercell and (args.axes or args.modulated is not None):
        raise ValueError("--modulated goes with --axes, --harmonics and --tolerance, and --supercell with "
                         "none of them; run `transform` again for the rest")
    before = next(ph for ph in p.phases if ph.name == phase).structure if phase else p.structure
    notes, group = [], before.group
    if args.supercell:
        new, after, left = unfold.folded(doc, before, phase)
        away = unfold.difference(after, before, np.linalg.inv(group.supercell).T)
        print("the supercell " + "; ".join(" ".join(str(v) for v in row) for row in group.supercell)
              + " (rows, by the basic cell)")
    else:
        q = _fractions(args.modulated, "--modulated", (3,)) if args.modulated else None
        found = unfold.modulated(before, axes, q, args.harmonics, args.tolerance)
        new, left = unfold.document(doc, before, found, phase)
        after, notes = found.structure, found.notes
        away = unfold.difference(before, after, found.axes)
        print(f"the basic cell {axes_name(found.axes)}, of which the present one holds "
              f"{after.group.period}")
        print("q " + " ".join(f"{v:.5g}" for v in after.group.q) + f", t0 {after.group.t0:.5g}; "
              f"displacements up to {found.away:.3g} A")
    print("cell " + " ".join(f"{v:.5g}" for v in after.cell.parameters))
    name, number_ = symbol(after.group.operations)
    print(f"{name} (No. {number_}), {len(after.group)} operations"
          + (", of superspace" if after.group.modulated else "")
          + f"; {len(after.atoms)} independent atoms, before {len(before.atoms)}")
    if after.group.modulated:
        for op in after.group.operations[1:]:
            print(f"  {op}")
    print(f"|F| {'is the same, within' if away < 1e-4 else 'differs by up to'} {max(away, 1e-15):.0e} of "
          "the strongest")
    answers.note(q=after.group.q.tolist() if after.group.modulated else None, difference=away,
                 atoms=len(after.atoms))
    for note in notes + [f"left out: {what}" for what in left]:
        print(f"  {note}")
    out = Path(args.output or Path(args.project).with_suffix("").as_posix()
               + ("_supercell.yaml" if args.supercell else "_modulated.yaml"))
    beside(p, new, out)
    return 0


def transform(args):
    """The same crystal in other axes, or a subgroup of its symmetry."""
    from .transform import (Subgroups, axes_name, difference, lost_domains, parse_axes, plain,
                            symbol, transformed)
    p = Project.load(args.project)
    phase = None
    if isinstance(p, PowderProject):
        phase = ordinary_phase(p.phases, args.phase, True).name
        doc = p.doc
        block = next(b for b in doc["phases"] if b["name"] == phase)
    else:
        doc = block = p.doc
    d = len(np.atleast_2d(block["q"])) if block.get("q") is not None else 0
    axes = parse_axes(args.axes) if args.axes else None
    if args.modulated is not None or args.supercell:
        return _folded(args, p, doc, phase, axes)
    origin = _fractions(args.origin, "--origin", (3, 3 + d) if d else (3,)) if args.origin \
        else None
    q = np.reshape(_fractions(args.q, "--q", (3 * d,)), (d, 3)) if args.q and d else args.q
    if args.q and not d:
        raise ValueError("--q: the structure has no modulation vector")
    group = args.group
    if args.subgroups or group and group.isdigit():
        _, before, full, change, notes = transformed(doc, axes, origin, q, phase=phase)
        try:
            found = Subgroups(full.group.operations)
        except ValueError as e:
            raise ValueError(f"cannot list the subgroups: {e}") from None
        if args.subgroups:
            name, number_ = symbol(full.group.operations)
            print(f"{name} (No. {number_}), {len(full.group)} operations in the cell "
                  f"{axes_name(change.P)}" + (", and its superspace operations" if d else ""))
            seen = _explained(args, full) if args.lines else None
            if seen:
                near, possible, others = seen()
                print(f"{near} of {near + len(others)} lines lie where this lattice allows them"
                      + (", all but those at " + ", ".join(f"{v:.5g}" for v in others)
                         if len(others) else "")
                      + "\nafter the index: lines explained, and lines possible in their range "
                      f"({seen(full.group)[0]} and {seen(full.group)[1]} for {name}, {possible} "
                      "without absences)")
            for k in range(1, len(found)):
                if found.index(k) > args.index:
                    continue
                ops = found[k]
                laws = len(lost_domains([op.R3 for op in full.group.operations],
                                        [op.R3 for op in ops]))
                name, number_ = symbol(ops)
                make = generators(type(full.group)(ops, full.group.q if d else None))
                print(f"{k:4d}  index {found.index(k):<3d} {name:12s} No. {number_:<4d}"
                      + ("{:3d} of {:<4d}".format(
                          *seen(type(full.group)(ops, full.group.q if d else None))[:2]) if seen else "")
                      + (f"{laws + 1} twin domains  " if laws else " " * 16)
                      + "  ".join((str(op).rsplit(",", 1)[0] if d else plain(op))
                                  + "'" * (op.time < 0) for op in make))
            print("take one with --group NUMBER, and the same --axes and --origin")
            return 0
        if not 0 < int(group) < len(found):
            raise ValueError(f"--group {group}: --subgroups lists 1 to {len(found) - 1}")
        group = found[int(group)]
    new, before, after, change, notes = transformed(doc, axes, origin, q, group, args.twin, phase)
    away = difference(before, after, change)
    if args.standard or args.equivalent is not None:
        from .compare_commands import described_anew
        found = described_anew(args, new, after, change, phase)
        if found is None:
            return 0
        middle = after
        new, after, change, second, more = found
        away, notes = max(away, difference(middle, after, second)), notes + more
    if away > 1e-4:
        raise ValueError(f"the new description gives other intensities, by {away:.1e} of the "
                         "strongest; please report this")
    name, number_ = symbol(after.group.operations)
    print(f"axes {axes_name(change.P)}, origin {', '.join(f'{v:g}' for v in change.origin[:3 + d])}: "
          f"volume times {change.volume:g}")
    print("cell " + " ".join(f"{v:.5g}" for v in after.cell.parameters)
          + "".join("  q " + " ".join(f"{v:.5g}" for v in k) for k in change.vectors[:d]))
    if after.magnetic and not d:
        name = str(identify(after.group.operations, after.cell.direct))
    else:
        name += f" (No. {number_})"
    print(f"{name}, {len(after.group)} operations; {len(after.atoms)} independent "
          f"atoms, before {len(before.atoms)}")
    print(f"the intensities are the same, within {max(away, 1e-15):.0e} of the strongest")
    for note in notes:
        print(f"  {note}")
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_transformed.yaml")
    beside(p, new, out)
    return 0


def import_cif(args):
    from .cif import convert
    ions = dict(v.split("=", 1) if "=" in v else (v, "") for v in args.ions)
    if not all(ions.values()):
        raise ValueError("--ions needs an ion for each atom, such as Fe1=Fe3+")
    doc, notes = convert(args.cif, args.output, args.block, ions, args.radiation)
    dump(doc, args.output)
    print(f"wrote {args.output}" + (f" and {doc['data']['file']}" if "data" in doc else
                                    ", without data: the file has none"))
    if notes:
        print("please check:\n" + "\n".join(f"  {n}" for n in notes))
    return 0


def import_structure(args):
    from .coordinates import convert
    if args.cell and not args.group:
        args.group = "P 1"
    cell = _whole_cell(args) if args.cell else None
    doc, notes = convert(args.file, cell, args.group, args.radiation, args.whole)
    dump(doc, args.output)
    print(f"wrote {args.output}: {len(doc['atoms'])} atoms, without data")
    if notes:
        print("please check:\n" + "\n".join(f"  {n}" for n in notes))
    return 0


def import_jana(args):
    from .jana import convert
    doc, notes = convert(args.structure, args.output, args.block)
    print(f"wrote {args.output}" + (" and its data file" if doc.get("data") or
                                    doc.get("patterns") else ""))
    if notes:
        print("not carried over:\n" + "\n".join(f"  {n}" for n in notes))
    return 0


def import_gsas(args):
    from .gsas import convert
    doc, notes = convert(args.files, args.output, args.pattern, args.bank)
    n = sum("file" in p for p in doc["patterns"])
    print(f"wrote {args.output}, with " + (f"{n} pattern{'s' * (n > 1)}" if n else
                                           "instruments but no data: for simulate"))
    if notes:
        print("not carried over, or changed:\n" + "\n".join(f"  {n}" for n in notes))
    return 0


def import_pets(args):
    from .pets import convert
    model = None
    if args.model:
        with open(args.model, encoding="utf-8") as fh:
            model = yaml.safe_load(fh)
    doc, n = convert(args.cif_pets, args.output, model)
    print(f"wrote {args.output} and its data file: {n} reflections"
          + (f" in {len(doc['dynamical']['frames'])} frames" if model else
             "; solve the structure, then import again with --model"))
    return 0


def open_window(args):
    from .gui import main as run
    return run(args.target, parser(), args.port, args.browser)


def parser():
    ap = argparse.ArgumentParser(prog="aperiodic", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--version", action="version", version=f"aperiodic {__version__}, with"
                    + (" the" if kernels.loops else "out the") + " compiled loops")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="the model as built, the data, and the free parameters")
    c.add_argument("project")
    c.set_defaults(run=check)
    c = sub.add_parser("refine", help="least squares; writes _refined.yaml and .cif")
    c.add_argument("project")
    c.add_argument("--cycles", type=int, help="the most cycles")
    c.add_argument("-o", "--output", help="output name without extension")
    c.add_argument("--plot", action="store_true", help="also draw the fit (.png); of a crystal observed against "
                                                        "calculated intensities")
    c.add_argument("--anisotropic", nargs="+", metavar="ATOM", help="crystals: give these atoms "
                   "six U first; '*' is every atom but hydrogen")
    c.set_defaults(run=refine)
    c = sub.add_parser("series", help="refine a series of measurements, such as temperatures, one "
                       "after the other")
    c.add_argument("series", help="a file with 'files' and 'starts'")
    c.add_argument("--plot", nargs="+", metavar="NAME", help="parameters to draw, such as '*:V'")
    c.add_argument("--table", action="store_true", help="only draw and fit again, from series.csv")
    c.add_argument("-o", "--output", help="folder for the results")
    c.set_defaults(run=series)
    c = sub.add_parser("complete", help="molecular crystals: tell C, N and O apart and place the "
                       "hydrogens")
    c.add_argument("project")
    c.add_argument("--contents", help="the formula, such as 'C9 H11 N O3'; without it nothing "
                   "says how many hydrogens there are")
    c.add_argument("--isotropic", action="store_true",
                   help="leave the atoms isotropic, for few or weak data")
    c.add_argument("-o", "--output", help="the project to write")
    c.set_defaults(run=complete_structure)
    c = sub.add_parser("fcalc", help="list calculated intensities")
    c.add_argument("project")
    c.add_argument("--stol", type=float, default=0.4, help="largest sin(theta)/lambda")
    c.add_argument("--mmax", type=int, default=0, help="highest satellite order")
    c.set_defaults(run=fcalc)
    def map_options(c):
        c.add_argument("--peaks", type=int, default=10, help="how many maxima to list")
        c.add_argument("--stol", type=float, help="largest sin(theta)/lambda to use")
        c.add_argument("--grid", type=float, help="largest distance between grid points, Angstrom")
        c.add_argument("--phase", help="powder: which phase")
        c.add_argument("--pattern", help="powder: which pattern")
        c.add_argument("--data", metavar="NAME", help="several sets of single-crystal data: which one")
        c.add_argument("--map", help="write one cell of physical space to this .xsf or .ccp4 file")
        c.add_argument("--t", type=phases, default=0.0, metavar="T[,T..]",
                       help="phase of the modulation, one for each modulation vector, for --map, "
                       "--plane and sections without x4")
        c.add_argument("--plane", nargs=3, metavar=("A", "B", "C"),
                       help="draw the plane through three atoms, points x,y,z, or atoms moved by "
                       "an operation, Ag1:-y,x-y,z+1/3")
        c.add_argument("--section", help="draw a section along two axes, such as x1,x4 or x1,x2")
        c.add_argument("--at", help="centre of the section: an atom or x,y,z")
        c.add_argument("--span", type=float, help="width of the drawing in Angstrom")
        c.add_argument("-o", "--output", help="start of the names of the drawings")
    c = sub.add_parser("fourier", help="density maps: peaks, drawings, and files for VESTA")
    c.add_argument("project")
    c.add_argument("--type", choices=KINDS, default="difference", help="the coefficients (difference)")
    map_options(c)
    c.set_defaults(run=fourier)
    c = sub.add_parser("entropy", help="the maximum-entropy density: the smoothest one that agrees "
                       "with the data")
    c.add_argument("project")
    c.add_argument("--prior", choices=("flat", "atoms"), default="flat", help="what the density is "
                   "where the data say nothing: flat, or that of the model's free atoms (flat)")
    c.add_argument("--aim", type=float, default=1.0, help="chi^2 per reflection to reach (1)")
    c.add_argument("--weighting", type=float, default=0.0, metavar="N", help="let deviations count "
                   "as 1/|H|^N, 3 to 5 for accurate X-ray data (0)")
    c.add_argument("--baymem", metavar="FILE", help="only write the input file for BayMEM")
    map_options(c)
    c.set_defaults(run=entropy)
    c = sub.add_parser("probability", help="where the atoms spend their time (j.p.d.f.), and the "
                       "one-particle potential")
    c.add_argument("project")
    c.add_argument("--atoms", metavar="A,B", help="only these atoms, for example those that share "
                   "a place; without it all")
    c.add_argument("--temperature", type=float, metavar="K",
                   help="give the potential -kT ln(p/p_max) in meV instead")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("--t", type=phases, default=0.0, metavar="T[,T..]", help="phase of the modulation")
    c.add_argument("--plane", nargs=3, metavar=("A", "B", "C"),
                   help="draw the plane through three atoms, points x,y,z, or atoms moved by "
                   "an operation, Ag1:-y,x-y,z+1/3")
    c.add_argument("--at", help="centre of the drawing: an atom or x,y,z")
    c.add_argument("--span", type=float, help="width of the drawing in Angstrom")
    c.add_argument("--path", nargs="+", metavar="A",
                   help="draw the values along straight lines from atom (or point) to atom")
    c.add_argument("--map", help="write one cell to this .xsf or .ccp4 file")
    c.add_argument("--grid", type=float, help="distance between the points of --map, Angstrom (0.1)")
    c.add_argument("-o", "--output", help="start of the names of the drawings")
    c.set_defaults(run=probability)
    c = sub.add_parser("simulate", help="the powder pattern of a structure, without measured data")
    c.add_argument("project", help="of a single crystal or a powder; the patterns of a powder "
                   "project need no 'file' here")
    c.add_argument("--range", nargs=2, type=float, metavar=("FROM", "TO"),
                   help="degrees 2theta (5 120), microseconds, or Angstrom (1 30) of a pair "
                   "distribution function")
    c.add_argument("--step", type=float, help="degrees (0.02); time of flight: relative (0.0005); "
                   "pair distribution function: Angstrom (0.01)")
    c.add_argument("--pairs", action="store_true", help="single crystal: the pair distribution "
                   "function G(r) in place of a powder pattern")
    c.add_argument("--qmax", type=float, help="with --pairs: where its Fourier transform ended, "
                   "1/Angstrom; without it, nowhere")
    c.add_argument("--magnetic", choices=("only", "normalised"), help="with --pairs: only the part of the "
                   "moments, d(r), or f(r), which is without their form factors")
    c.add_argument("--wavelength", type=float, help="single crystal: another than the project's")
    c.add_argument("--radiation", choices=("xray", "neutron", "electron"),
                   help="single crystal: another than the project's")
    c.add_argument("--width", type=float, default=0.1,
                   help="single crystal: FWHM of the peaks in degrees (0.1)")
    c.add_argument("--order", type=int, help="single crystal: satellites up to this order")
    c.add_argument("--measured", action="store_true", help="single crystal: from its measured "
                   "intensities, which needs no atoms")
    c.add_argument("--peak", type=float, help="height of the strongest peak (1000; a powder "
                   "project with scales keeps them)")
    c.add_argument("--weight", nargs="+", metavar="PHASE=SHARE", help="shares of the phases by "
                   "weight, in place of the project's scales")
    c.add_argument("--background", type=float, help="a constant background")
    c.add_argument("--noise", type=int, metavar="SEED", help="with counting statistics")
    c.add_argument("-o", "--output", help="start of the names of the files")
    c.set_defaults(run=simulate)
    c = sub.add_parser("layer", help="draw a layer of reciprocal space")
    c.add_argument("project")
    c.add_argument("plane", help="two of h, k, l and a number: hk0, h1l, 1/2kl")
    c.add_argument("--calculated", action="store_true", help="with rings for the calculated "
                   "intensities; without measured data they are drawn anyway")
    c.add_argument("--only-calculated", action="store_true", help="without the measured ones")
    c.add_argument("--raw", action="store_true", help="only the places that were measured, each "
                   "measurement by itself, instead of means at all equivalent places")
    c.add_argument("--thickness", type=float, default=0.01, help="of the layer, 1/A (0.01)")
    c.add_argument("--stol", type=float, help="calculated up to this sin(theta)/lambda (that of "
                   "the data, or 0.6)")
    c.add_argument("--order", type=int, help="calculated satellites up to this order")
    c.add_argument("-o", "--output", help="start of the names of the files")
    c.set_defaults(run=layer)
    c = sub.add_parser("distances", help="bond lengths and angles with uncertainties")
    c.add_argument("project")
    c.add_argument("--atom", help="only this atom")
    c.add_argument("--max", type=float, help="list everything closer than this, in Angstrom; "
                   "without it, bonds by covalent radii")
    c.add_argument("--no-angles", dest="angles", action="store_false", help="distances only")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("--plot", action="store_true", help="modulated: draw distances against t, or "
                   "with --valence the sums")
    c.add_argument("--valence", action="store_true", help="bond valence sums instead; with --atom "
                   "each of its bonds")
    c.add_argument("--ions", nargs="+", metavar="ATOM=CHARGE", help="valences: charges of atoms or "
                   "elements, Fe1=Fe3+ or O=-2; without it those that fit best")
    c.add_argument("--parameters", metavar="CIF", help="valences: another table of R0 and B than "
                   "that of I. D. Brown (2020), laid out like it")
    c.add_argument("--hydrogen", action="store_true", help="hydrogen bonds instead")
    c.add_argument("--donors", help="hydrogen bonds: further elements as donors, such as C or C,P")
    c.add_argument("-o", "--output", help="start of the name of the drawing")
    c.set_defaults(run=distances)
    c = sub.add_parser("critical", help="bond critical points of the model's charge density")
    c.add_argument("project")
    c.add_argument("--all", action="store_true", help="also ring and cage points, in the whole "
                   "cell; this takes up to a few minutes")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("-o", "--output", help="the table (PROJECT_critical.txt)")
    c.set_defaults(run=critical)
    c = sub.add_parser("movie", help="a film of a modulated structure as its phase t runs through "
                       "a period")
    c.add_argument("project")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("--along", choices="abc", default="b", help="the line of sight (b)")
    c.add_argument("--cells", nargs=3, type=int, default=[1, 1, 1], metavar=("NA", "NB", "NC"),
                   help="how many cells are drawn (1 1 1)")
    c.add_argument("--vector", type=int, default=1, metavar="N",
                   help="which modulation vector, if there are several")
    c.add_argument("--frames", type=int, default=50, help="pictures in one period (50)")
    c.add_argument("--rate", type=float, default=15, help="pictures in a second")
    c.add_argument("--complete", action="store_true", help="whole molecules and coordinations")
    c.add_argument("-o", "--output", help=".gif, or .mp4 and others if ffmpeg is there")
    c.set_defaults(run=movie)
    c = sub.add_parser("magnetic", help="representation analysis: the magnetic groups possible "
                       "with one or several propagation vectors, and a project to start from for each")
    c.add_argument("project", help="with the nuclear structure in an ordinary space group")
    c.add_argument("-k", nargs=3, required=True, action="append", metavar=("KX", "KY", "KZ"),
                   help="numbers or fractions, such as 1/2 0 0.27; again for each further vector")
    c.add_argument("--irreps", nargs="+", metavar="N",
                   help="only these representations, for several vectors one entry for each set "
                   "of them: 2 5,6. By number or by standard name: mGM5+. "
                   "Moments that mix two of them: 2+5")
    c.add_argument("--mix", action="store_true", help="also the moments that mix two "
                   "representations, for every pair of them (or of those of --irreps)")
    c.add_argument("--star", type=int, nargs="?", const=0, metavar="N",
                   help="the arms of the star of k order together: all of them, or every "
                   "inequivalent choice of N")
    c.add_argument("--atoms", nargs="+", required=True, metavar="ATOM",
                   help="the magnetic atoms, with their ions if the project has none: Fe1=Fe3+")
    c.add_argument("--basis", action="store_true", help="list the basis vectors")
    c.add_argument("--all", action="store_true", help="also the lower groups")
    c.add_argument("--moment", type=float, default=1.0, help="largest starting moment, muB")
    c.add_argument("--seen", nargs="+", metavar="H,K,L", help="magnetic reflections that were "
                   "seen, in the indices of the nuclear cell: 1/2,0,1. Groups in which one of them "
                   "is impossible for these atoms are left out")
    c.add_argument("--absent", nargs="+", metavar="H,K,L", help="magnetic reflections that are "
                   "missing: does the group explain it? A missing one rules no group out")
    c.add_argument("--solve", type=int, nargs="?", const=8, metavar="STARTS",
                   help="fit the moments of every group to the data of the project from this many "
                   "starts (8), and rank the groups")
    c.add_argument("--waves", nargs="+", choices=["free", "line", "collinear", "circle",
                                                  "coplanar", "circle+coplanar"],
                   help="--solve with moments of these kinds, each in turn: every atom on a line of "
                   "its own, all on one direction, every atom round a circle, all in one plane")
    c.add_argument("--within", type=float, metavar="PERCENT", help="--solve: list the different "
                   "arrangements of the moments whose chi^2 is within this of the best (5)")
    c.add_argument("--single-domain", action="store_true", help="single crystal: without it, "
                   "--seen and --absent look at all domains, and --solve takes equal "
                   "amounts of the domains that the order can form")
    c.add_argument("--seed", type=int, default=0, help="another number gives other starts")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("-o", "--output", help="folder for the projects")
    c.set_defaults(run=magnetic)
    c = sub.add_parser("distort", help="the subgroups that a structural transition with a "
                       "propagation vector can lead to, and which of them fits a powder")
    c.add_argument("project", help="with the parent structure in an ordinary space group")
    c.add_argument("-k", nargs=3, required=True, action="append", metavar=("KX", "KY", "KZ"),
                   help="numbers or fractions, such as 0 1/2 0; again for each further vector")
    c.add_argument("--star", type=int, metavar="N", help="only this many arms of the star of k "
                   "together; without it every number, or one if the star has more than 4")
    c.add_argument("--irreps", nargs="+", metavar="N", help="only these representations, by number "
                   "or by standard name: X3-; for several vectors one entry for each: 2 5,6")
    c.add_argument("--atoms", nargs="+", metavar="ATOM", help="only these atoms move")
    c.add_argument("--all", action="store_true", help="also the lower subgroups")
    c.add_argument("--shift", type=float, default=0.05, help="largest starting shift, Angstrom")
    c.add_argument("--solve", type=int, nargs="?", const=3, metavar="STARTS", help="powder: refine "
                   "every subgroup from this many starts (3), and rank them")
    c.add_argument("--seed", type=int, default=0, help="another number gives other starts")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("-o", "--output", help="folder for the projects")
    c.set_defaults(run=distort)
    c = sub.add_parser("solve", help="charge flipping: the space or superspace group and a "
                       "first model from the data and the formula")
    c.add_argument("project", help="with cell, q if modulated, and data, of a twin with its laws; "
                   "symmetry and atoms, if there are any, are ignored. Of a powder a project that "
                   "extracts the intensities (lebail), whose symmetry only says what is absent")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("--pattern", help="powder: which pattern; without it, the first")
    what = c.add_mutually_exclusive_group(required=True)
    what.add_argument("--contents", help="the formula, such as 'Na2 C O3'")
    what.add_argument("--elements", nargs="+", help="a single crystal: only the elements, such as "
                      "C N O S; how many atoms of each there are is then read from the density")
    c.add_argument("-Z", type=float, help="formula units in the cell")
    c.add_argument("--group", help="the space group (of the average structure), such as 'P 21/c'")
    c.add_argument("--tries", type=int, default=12, help="largest number of random starts")
    c.add_argument("--cycles", type=int, default=300, help="cycles of each start")
    c.add_argument("--seed", type=int, default=0, help="another number gives other starts")
    c.add_argument("--harmonics", type=int, help="displacement waves of each atom; up to 2 "
                   "if the satellites reach that order")
    c.add_argument("-o", "--output", help="the new project; without it _solved.yaml")
    c.set_defaults(run=solve_structure)
    c = sub.add_parser("hydrogens", help="add the hydrogens of a molecule from its bonds and angles, "
                       "for data that don't show them")
    c.add_argument("project")
    c.add_argument("--contents", help="the formula, such as 'C12 H22 O11'; without it the bond lengths "
                   "alone tell how many hydrogens an atom has")
    c.add_argument("--atoms", nargs="+", help="only on these atoms")
    c.add_argument("--replace", action="store_true", help="take out the hydrogens that are there and "
                   "place them anew, such as after a refinement")
    c.add_argument("--no-map", action="store_true", help="turn O-H and methyl groups by their "
                   "surroundings alone, without the difference density")
    c.add_argument("--deuterium", action="store_true", help="D instead of H")
    c.add_argument("--phase", help="which phase of a powder")
    c.add_argument("--pattern", help="whose difference density; without it, the first")
    c.add_argument("-o", "--output", help="the new project; without it _h.yaml")
    c.set_defaults(run=add_hydrogens)

    c = sub.add_parser("place", help="a powder of molecules: where they lie in the cell, by a "
                       "search in direct space")
    c.add_argument("project", help="with the cell, the space group and a profile that fits, such as "
                   "after a Le Bail refinement")
    c.add_argument("molecules", nargs="+", help="for each in the asymmetric unit an .xyz, .mol, .sdf or "
                   ".pdb file, or an element for a single atom, such as O for water")
    c.add_argument("--torsions", nargs="+", help="the bonds that can turn: all, or pairs of atoms of "
                   "the first file, counted from 1, such as 5,7 7,9")
    c.add_argument("--no-hydrogens", action="store_true", help="leave out the hydrogens of the files")
    c.add_argument("--tries", type=int, default=20000, help="largest number of random starts (20000)")
    c.add_argument("--seed", type=int, default=0, help="another number gives other starts")
    c.add_argument("--U", type=float, default=0.04, help="displacement of all atoms at the start, A^2 "
                   "(0.04)")
    c.add_argument("--take", type=int, default=1, help="write this one of the places found (1)")
    c.add_argument("--phase", help="which phase")
    c.add_argument("--pattern", help="which pattern; without it, the first")
    c.add_argument("-o", "--output", help="the new project; without it _placed.yaml")
    c.set_defaults(run=place_molecules)

    c = sub.add_parser("thickness", help="dynamical electron diffraction: wR2 for a range of "
                       "thicknesses of the crystal")
    c.add_argument("project")
    c.add_argument("--from", dest="low", type=float, default=20.0, help="Angstrom")
    c.add_argument("--to", dest="high", type=float, default=2000.0, help="Angstrom")
    c.add_argument("--step", type=float, default=20.0, help="Angstrom")
    c.add_argument("-o", "--output", help="write the project with the best thickness and scales")
    c.set_defaults(run=thickness)
    c = sub.add_parser("hand", help="which of the two hands (enantiomorphs) of the structure the "
                       "data favour, from dispersion or dynamical electron diffraction")
    c.add_argument("project")
    c.add_argument("-o", "--output", help="write the project with the structure inverted")
    c.set_defaults(run=hand)
    c = sub.add_parser("index", help="the cell and the modulation vectors of the peaks of a "
                       "single crystal")
    c.add_argument("peaks", help="CrysAlis .tabbin, Bruker .p4p, or lines of x y z and perhaps an intensity")
    c.add_argument("--wavelength", help="A, or Cu, Mo, Ag...: the positions are in units of "
                   "1/wavelength; without it a text file is read in 1/A")
    c.add_argument("--keep-cell", action="store_true", help="keep the cell the file names")
    c.add_argument("--longest", type=float, default=60, help="longest axis to look for, A (60)")
    c.add_argument("--vectors", type=int, default=3, help="look for so many vectors at most (3)")
    c.add_argument("--order", type=int, default=4, help="highest satellite order to try (4)")
    c.add_argument("--within", type=float, default=.05, help="a peak is indexed when each index "
                   "is so close to a whole number (0.05)")
    c.add_argument("--least", type=float, default=2, help="per cent of all peaks a vector has to "
                   "explain (2)")
    c.add_argument("--plot", action="store_true", help="draw all peaks folded into one cell")
    c.add_argument("-o", "--output", help="file for the indexed peaks (.index.txt)")
    c.set_defaults(run=index_peaks)
    c = sub.add_parser("background", help="find the background below the peaks of a powder "
                       "pattern and fit its functions to that")
    c.add_argument("project", help="a powder project; it needs no phase")
    c.add_argument("--pattern", help="which pattern of the project; without it all, one after the "
                   "other")
    c.add_argument("--width", type=float, help="features narrower than this are peaks, in the "
                   "units of the pattern (8 times the width of the lines of the first)")
    c.add_argument("--at", type=float, nargs="+", metavar="X", help="take the background at these "
                   "places instead")
    c.add_argument("--points", type=int, default=100, help="places at which the curve is taken "
                   "(100)")
    c.add_argument("--terms", type=int, default=6, help="terms of the function (6)")
    c.add_argument("--function", default="chebyshev", choices=FUNCTIONS,
                   help="its kind (chebyshev)")
    c.add_argument("--peaks", type=float, nargs="+", metavar="X", help="broad peaks of the "
                   "background, near these places")
    c.add_argument("--peak-width", type=float, help="their width to start from (a tenth of the "
                   "pattern)")
    c.add_argument("--fix", action="store_true", help="keep the curve itself as fixed points, "
                   "with a constant to refine, in place of functions")
    c.add_argument("-o", "--output", help="name of the new project, without ending "
                   "(_background)")
    c.set_defaults(run=start_background)
    c = sub.add_parser("lines", help="find and fit the single lines of a powder pattern, without "
                       "a cell")
    c.add_argument("project", help="a powder project; it needs no phase")
    c.add_argument("--pattern", help="which pattern of the project")
    c.add_argument("--limits", type=float, nargs=2, metavar=("FROM", "TO"),
                   help="fit only this range; it is kept in the project")
    c.add_argument("--find", action="store_true", help="search for more lines beside those that "
                   "the project has; without any this is done anyway")
    c.add_argument("--least", type=float, default=6, help="standard deviations a line has to "
                   "stand out by (6)")
    c.add_argument("--faintest", type=float, default=.2, help="height a line needs, in per cent "
                   "of the highest (0.2)")
    c.add_argument("--shoulder", type=float, default=10, help="height a line needs next to "
                   "another, in per cent of that (10)")
    c.add_argument("--cell", type=float, nargs="+", metavar="LENGTH", help="put a line at each "
                   "reflection of this cell, in place of a search: a, a c, a b c or all six")
    c.add_argument("--group", help="its space group")
    c.add_argument("--own", nargs="+", choices=("G", "L", "alpha", "beta"), help="each line gets "
                   "this width of its own, in place of the one that the profile gives")
    c.add_argument("--add", type=float, nargs="+", metavar="X", help="put lines here")
    c.add_argument("--drop", type=float, nargs="+", metavar="X", help="take away the lines "
                   "nearest to these places")
    c.add_argument("--free", nargs="+", metavar="NAME", help="terms of the profile to refine with "
                   "the lines (W X, or sig1 gam1 for time of flight)")
    c.add_argument("--cycles", type=int, default=30, help="of the last fit, at most (30)")
    c.add_argument("-o", "--output", help="name of the new project and list, without ending")
    c.set_defaults(run=fit_lines)
    c = sub.add_parser("profile", help="U, V, W, Y and SHL that come nearest to fundamental "
                       "parameters, from isolated lines calculated with them")
    c.add_argument("project", help="a powder project with 'emission' or 'instrument'; its data "
                   "are not needed")
    c.add_argument("--pattern", help="which pattern of the project")
    c.add_argument("--range", type=float, nargs=2, default=(3.0, 123.0),
                   metavar=("FROM", "TO"), help="2theta of the first and the last line (3 123)")
    c.add_argument("--count", type=int, default=13, help="how many lines (13)")
    c.add_argument("--wide", type=float, default=2.0, help="degrees calculated for each (2)")
    c.add_argument("--step", type=float, help="in degrees (a tenth of the narrowest line)")
    c.add_argument("--free", nargs="+", default=["U", "V", "W", "Y", "SHL"], metavar="NAME",
                   help="the terms to use (U V W Y SHL; X and Z are the others)")
    c.add_argument("-o", "--output", help="name of the new project, without ending (_profile)")
    c.set_defaults(run=fit_profile)
    c = sub.add_parser("calibrate", help="zero, wavelength, displacement or the flight-time "
                       "constants from the fitted lines of a known cell")
    c.add_argument("project", help="a powder project after `lines`")
    c.add_argument("--pattern", help="which pattern of the project")
    c.add_argument("--cell", type=float, nargs="+", metavar="LENGTH", help="the known cell: a, "
                   "a c, a b c or all six; without it that of the phase in the project")
    c.add_argument("--group", help="its space group")
    c.add_argument("--free", nargs="+", metavar="NAME", help="zero, wavelength, displacement, "
                   "transparency, offset_x, offset_y (zero); for time of flight difC, difA, difB, zero (all)")
    c.add_argument("-o", "--output", help="name of the new project, without ending "
                   "(_calibrated)")
    c.set_defaults(run=calibrate)
    c = sub.add_parser("cell", help="the unit cell of a powder pattern from its fitted lines")
    c.add_argument("project", help="a powder project after `lines`")
    c.add_argument("--pattern", help="which pattern of the project")
    c.add_argument("--zero", action="store_true", help="refine the zero of the angles too, up to "
                   "0.1 degree")
    c.add_argument("--without", type=float, nargs="+", metavar="X", help="leave out the lines at "
                   "these places")
    c.add_argument("--spare", type=int, default=0, help="so many of the first lines may belong to "
                   "something else (0)")
    c.add_argument("--first", type=int, default=20, help="lines that the merit counts (20)")
    c.add_argument("--lattice", nargs="+", metavar="LATTICE", help="try only these, such as cP, "
                   "tI, hR, oC, mP or aP")
    c.add_argument("--longest", type=float, default=30, help="longest axis, A (30)")
    c.add_argument("--volume", type=float, nargs=2, metavar=("FROM", "TO"),
                   help="of the primitive cell, A^3; without it the number of lines tells")
    c.add_argument("--trials", type=float, default=1, help="so many times the usual number of "
                   "random cells (1)")
    c.add_argument("--seed", type=int, default=0, help="another number gives other random cells")
    c.add_argument("--least", type=float, default=5, help="merit that is worth listing (5)")
    c.add_argument("--enough", type=float, default=50, help="with a merit like this, lower crystal "
                   "systems are not tried (50)")
    c.add_argument("--take", type=int, default=1, help="the cell of the list to go on with (1)")
    c.add_argument("--group", help="space group for the new project; without it that of the best "
                   "merit")
    c.add_argument("-o", "--output", help="the new project (_cell.yaml)")
    c.set_defaults(run=powder_cell)
    c = sub.add_parser("find-k", help="search the propagation vector that explains extra lines "
                       "of a powder pattern")
    c.add_argument("source", help="a powder project without the satellites, or a list of "
                   "spacings (A)")
    c.add_argument("--cell", type=float, nargs=6, metavar=("A", "B", "C", "AL", "BE", "GA"),
                   help="of the main reflections, for a list of spacings")
    c.add_argument("--centring", choices=list("PABCIFR"), help="of that cell")
    c.add_argument("--wavelength", help="the list holds 2theta at this wavelength")
    c.add_argument("--pattern", help="which pattern of the project")
    c.add_argument("--phase", help="which phase of the project")
    c.add_argument("--range", type=float, nargs=2, metavar=("FROM", "TO"),
                   help="use the lines in this range only")
    c.add_argument("--least", type=float, default=5, help="standard deviations a line has to "
                   "stand out by (5)")
    c.add_argument("--step", type=float, default=.02, help="mesh of the search in single lines "
                   "(0.02)")
    c.add_argument("--best", type=int, default=10, help="how many to list (10)")
    from .satellite_commands import add_options
    add_options(c)
    c.set_defaults(run=find_k)
    c = sub.add_parser("integrate", help="cell, modulation vectors, orientation and intensities from "
                       "detector images; writes a project for scale")
    c.add_argument("images", nargs="+", help="files or folders: Bruker .sfrm, CBF, SMV .img, CrysAlis, "
                   "HDF5 (NXmx, the master file)")
    c.add_argument("-o", "--output", default="crystal", help="name of the new files (crystal)")
    c.add_argument("--cell", nargs=6, type=float, metavar=tuple("abc") + ("alpha", "beta", "gamma"),
                   help="if it is known; otherwise it is found")
    c.add_argument("--q", nargs=3, type=float, action="append", metavar=("Q1", "Q2", "Q3"),
                   help="a known modulation vector; once for each")
    c.add_argument("--vectors", type=int, default=3, help="modulation vectors to look for, at most (3)")
    c.add_argument("--order", type=int, help="satellites to integrate, up to this order; otherwise "
                   "those that the peaks showed")
    c.add_argument("--dmin", type=float, help="smallest d in A; otherwise as far as there are spots")
    c.add_argument("--domains", type=int, default=4, help="parts of a twin to look for, at most (4); "
                   "1: take the crystal for single")
    c.add_argument("--mask", nargs=4, type=int, action="append", metavar=("I1", "I2", "J1", "J2"),
                   help="pixels to leave out, such as the shadow of the beam stop: columns I1 to I2, rows "
                   "J1 to J2; once for each")
    for name, text in (("--wavelength", "in A, or Mo, Cu, .."), ("--distance", "of the detector, mm"),
                       ("--polarization", "share of the horizontal over the vertical: 0 for a tube, "
                        "about 0.99 at a synchrotron")):
        c.add_argument(name, type=str if name == "--wavelength" else float,
                       help=text + ", if the header is wrong")
    c.add_argument("--centre", nargs=2, type=float, metavar=("I", "J"), help="pixel that the beam would "
                   "hit, if the header is wrong")
    c.add_argument("--axis", nargs=3, type=float, metavar=("X", "Y", "Z"), help="the axis of rotation "
                   "in the axes of the header, if it is wrong or missing")
    c.add_argument("--processes", type=int, help="at a time; otherwise as many as there are processors")
    c.set_defaults(run=integrate)
    add_area_commands(sub)
    add_clusters_command(sub)
    add_modes_command(sub)
    add_compare_command(sub)
    add_group_command(sub)
    add_phonon_command(sub)
    add_spin_command(sub)
    add_spin_models_command(sub)
    add_section_command(sub)
    add_tree_command(sub)
    add_plot_command(sub)
    add_publish_command(sub)
    add_tables_command(sub)
    add_steps_command(sub)
    add_rank_command(sub)
    add_rmc_command(sub)
    add_diffuse_commands(sub)
    add_small_angle_commands(sub)
    add_reflectometry_commands(sub)
    add_total_commands(sub)
    add_cross_section_command(sub)
    add_fit_check(sub)
    add_combine_commands(sub)
    add_voids_command(sub)
    add_solvent_command(sub)
    add_absorption(sub)
    add_stacking_command(sub)
    add_symmetry_command(sub)
    add_texture_command(sub)
    c = sub.add_parser("scale", help="scale the frames of a measurement and correct absorption, by "
                       "the faces of the crystal or by equivalent reflections; writes "
                       "_scaled.hkl and _scaled.yaml")
    c.add_argument("project", help="with a block 'scaling'")
    c.add_argument("-o", "--output", help="name of the new files")
    c.set_defaults(run=scale)
    c = sub.add_parser("export", help="files for other programs: SHELXL, SHELXT, SIR, FullProf "
                       "(pcr, magnetic structures too), pyMagCalc (spin waves of a magnetic structure), "
                       "a CIF or PDB "
                       "of the model as it stands, for ISODISTORT for instance, or the measured "
                       "patterns of a powder as columns (xye) or for GSAS (fxye)")
    c.add_argument("project", help="or a CIF or magnetic CIF, for cif, pdb, pcr and magcalc")
    c.add_argument("to", choices=("shelxl", "shelxt", "sir", "pcr", "magcalc", "cif", "pdb", "xye",
                                  "fxye"))
    c.add_argument("-o", "--output", help="name of the files, without ending")
    c.add_argument("--phase", help="of a powder")
    c.add_argument("--pattern", help="of a powder, for pcr: the first one otherwise")
    c.add_argument("--spin", nargs="*", metavar="ION=S", help="for magcalc, such as Cu=1/2: that of the "
                   "free ion otherwise, high spin, for ions of the first transition row")
    c.add_argument("--within", type=float, metavar="A", help="for magcalc: exchange constants for all bonds "
                   "up to this length; otherwise until the bonds hold all spins together")
    c.add_argument("--path", nargs="*", metavar="Q", help="for magcalc: the points of the path, such as "
                   "0,0,0 X=1/2,0,0")
    c.set_defaults(run=export)
    c = sub.add_parser("adopt", help="put a distorted or magnetic structure of a CIF, such as "
                       "ISODISTORT writes, into the project of its parent")
    c.add_argument("project", help="of the parent, with the data")
    c.add_argument("cif", help="with the distorted or magnetic structure")
    c.add_argument("output", help="the new project")
    c.add_argument("--phase", help="of a powder")
    c.add_argument("--axes", help="of the CIF's cell in those of the parent, such as a-b,a+b,2c, if the "
                   "file does not say")
    c.add_argument("--origin", help="of that cell in the parent, such as 0,1/2,0")
    c.add_argument("--ions", nargs="*", default=[], help="such as Fe1=Fe3+, by the labels of the "
                   "project")
    c.set_defaults(run=adopt)
    c = sub.add_parser("body", help="put a molecule of a file, such as an idealised one, in place "
                       "of the atoms of a structure, as a rigid body")
    c.add_argument("project")
    c.add_argument("molecule", help="an .xyz, .mol, .sdf or .pdb file")
    c.add_argument("output", help="the new project")
    c.add_argument("--atoms", nargs="+", action="append", help="the atoms of the structure in the "
                   "order of the file; once for each molecule. Without it, wherever the elements "
                   "follow each other as in the file")
    c.add_argument("--torsions", nargs="+", help="the bonds that can turn: all, or pairs of atoms "
                   "of the file, counted from 1, such as 3,5 5,7")
    c.add_argument("--U", choices=["free", "one", "libration", "tls", "same"], help="how the "
                   "displacements of the atoms belong together")
    c.add_argument("--anisotropic", action="store_true", help="give the atoms six U, with --U "
                   "libration or tls")
    c.add_argument("--within", type=float, default=1.5, help="how far the atoms may be from the "
                   "molecule, rms in Angstrom (1.5)")
    c.add_argument("--hydrogens", action="store_true", help="the hydrogens of the file too")
    c.add_argument("--phase", help="of a powder")
    c.set_defaults(run=body)
    c = sub.add_parser("restrain", help="restraints on bonds and angles from the table (.csv) of "
                       "the CSD's program Mogul: means and standard deviations in known structures")
    c.add_argument("project")
    c.add_argument("table", help="the .csv file that Mogul exported")
    c.add_argument("output", help="the new project")
    c.add_argument("--phase", help="of a powder")
    c.set_defaults(run=restrain)
    c = sub.add_parser("transform", help="the same crystal in another cell, origin or modulation "
                       "vector, and the subgroups of its symmetry")
    c.add_argument("project")
    c.add_argument("--axes", help="the new axes by the old ones: a-b,a+b,2c")
    c.add_argument("--origin", help="where the new origin lies in the old cell: 0,1/2,1/4 (and x4 "
                   "...); with a minus sign first, --origin=-1/4,0,0")
    c.add_argument("--q", help="the modulation vector in the new axes, if another than the same "
                   "one: 0,1.27,0; it may differ by whole numbers")
    c.add_argument("--group", help="keep only this subgroup: a symbol, operations in the new axes "
                   "with ; between them, or a number from --subgroups")
    c.add_argument("--standard", action="store_true", help="the setting of the International "
                   "Tables, or for a magnetic group that of the BNS tables; with --group the one "
                   "of the subgroup")
    c.add_argument("--equivalent", type=int, nargs="?", const=0, metavar="N",
                   help="list the other origins and axes for which the operations are the same; "
                   "with N take one of them")
    c.add_argument("--subgroups", action="store_true", help="list the subgroups, for the cell "
                   "given by --axes and --origin")
    c.add_argument("--index", type=int, default=4, help="the largest index to list (4)")
    c.add_argument("--lines", metavar="PROJECT", help="with --subgroups: how many lines of a "
                   "powder pattern each explains; the project is one after `lines`")
    c.add_argument("--pattern", help="which pattern of that project")
    c.add_argument("--twin", action="store_true", help="single crystal: with the lost point "
                   "operations as twin laws, all domains equal")
    c.add_argument("--modulated", nargs="?", const="", metavar="Q", help="write a superstructure as a "
                   "modulated one, with this q in the basic cell that --axes gives, 0,1/3,0; "
                   "without them the strongest q and the shortest axes that fit")
    c.add_argument("--harmonics", type=int, metavar="N", help="with --modulated: no waves above "
                   "this order; the structure is then only nearly the same")
    c.add_argument("--tolerance", type=float, default=0.01, metavar="A", help="with --modulated: "
                   "operations of superspace that hold within this distance are symmetry (0.01 A)")
    c.add_argument("--supercell", action="store_true", help="the other way: write a commensurate "
                   "modulated structure as an ordinary one in its supercell")
    c.add_argument("--phase", help="powder: which phase")
    c.add_argument("-o", "--output", help="the new project; its data are written beside it")
    c.set_defaults(run=transform)
    c = sub.add_parser("import-cif", help="make a project from a CIF, msCIF or magCIF")
    c.add_argument("cif", help="the CIF")
    c.add_argument("output", help="the new project")
    c.add_argument("--block", help="which data block, if several hold a structure")
    c.add_argument("--ions", nargs="+", default=[], metavar="ATOM=ION",
                   help="the ions of magnetic atoms, for their form factors: Fe1=Fe3+")
    c.add_argument("--radiation", choices=("xray", "neutron", "electron"),
                   help="if the file does not say, or for another experiment")
    c.set_defaults(run=import_cif)
    c = sub.add_parser("import-structure", help="make a project from the atoms in a PDB, XYZ or "
                       "RMCProfile (.rmc6f) file, or in a DIF text of RRUFF")
    c.add_argument("file", help="the structure")
    c.add_argument("output", help="the new project")
    c.add_argument("--cell", type=float, nargs="+", help="for a file without one: a, a c, a b c, or "
                   "all six numbers")
    c.add_argument("--group", help="the space group, if the file has none (P 1)")
    c.add_argument("--radiation", choices=("xray", "neutron", "electron"), default="xray",
                   help="of the experiment (xray)")
    c.add_argument("--whole", action="store_true",
                   help="a box of RMCProfile as it is, not laid into one cell")
    c.set_defaults(run=import_structure)
    c = sub.add_parser("import-shelx", help="make a project from a SHELXL .ins/.res and .hkl")
    c.add_argument("ins", help="the .ins or .res")
    c.add_argument("hkl", help="the intensities")
    c.add_argument("output", help="the new project")
    c.set_defaults(run=import_shelx)
    c = sub.add_parser("import-jana", help="make a project from a Jana2020 or Jana2006 structure")
    c.add_argument("structure", help="its name, or any of its files")
    c.add_argument("output", help="the new project")
    c.add_argument("--block", help="the name of the data block to take, such as Block2; without it "
                   "all, if they can be refined together")
    c.set_defaults(run=import_jana)
    c = sub.add_parser("import-gsas", help="make a project from one of GSAS-II, a .gpx file, or "
                       "from its instrument files with data and phases")
    c.add_argument("files", nargs="+", metavar="file", help="a .gpx; or patterns, the .instprm "
                   "or .prm of each (or one for all), and phases as CIFs or an .EXP; without "
                   "patterns it is for `simulate`")
    c.add_argument("output", help="the new project")
    c.add_argument("--pattern", help="take only the patterns whose names contain this text")
    c.add_argument("--bank", type=int, help="the bank to take of the data and instrument files")
    c.add_argument("--names", nargs="+", metavar="NAME", help="names for the patterns, in place "
                   "of those of their files")
    c.set_defaults(run=import_gsas)
    c = sub.add_parser("import-pets", help="make a project from a .cif_pets file of PETS2: "
                       "electron diffraction, frame by frame")
    c.add_argument("cif_pets", help="the file of PETS2")
    c.add_argument("output", help="the new project")
    c.add_argument("--model", help="a project with the structure, for dynamical refinement; "
                   "without it, the new project is for `solve`")
    c.set_defaults(run=import_pets)
    c = sub.add_parser("gui", help="open the graphical interface, a page in the browser")
    c.add_argument("target", nargs="?", default=".", help="a project, or a folder with projects")
    c.add_argument("--port", type=int, default=0, help="without it, any free one")
    c.add_argument("--no-browser", dest="browser", action="store_false",
                   help="only print the address")
    c.set_defaults(run=open_window)
    add_agent_commands(sub)
    for c in sub.choices.values():
        c.add_argument("--json", action="store_true", help="print the answer as one JSON object, "
                       "for other programs")
    return ap


def run(argv):
    """The exit code of a command line; what is wrong is raised."""
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return args.run(args)
    except yaml.YAMLError as e:
        where, message = mistakes.not_yaml(e)
        name = getattr(getattr(e, "problem_mark", None), "name", "") or ""
        raise ValueError(f"{name + ', ' if not name.startswith('<') else ''}{where}: {message}")
    except ModuleNotFoundError as e:
        package = (e.name or "").split(".")[0]
        if package not in EXTRA:
            raise
        raise ValueError(f"this needs the package {package}, which is not installed here: "
                         f"python -m pip install {EXTRA[package]}") from e


# packages that only some commands need, and what to install for them
EXTRA = {"spglib": "spglib irreptables", "irreptables": "spglib irreptables",
         "matplotlib": "matplotlib", "pyscf": "pyscf", "h5py": "h5py hdf5plugin",
         "hdf5plugin": "h5py hdf5plugin"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):          # a Windows console may lack Greek letters
        if hasattr(stream, "reconfigure") and stream.encoding.lower().replace("-", "") != "utf8":
            stream.reconfigure(errors="replace")
    if "--json" in argv:
        rest = [a for a in argv if a != "--json"]
        return answers.run(run, rest, {"-v", "--verbose"} & set(rest))
    try:
        return run(argv)
    except answers.Mistakes as e:
        for told in str(e).split("\n"):
            print(f"error: {told}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
