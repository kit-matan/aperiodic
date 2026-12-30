"""Spin groups: against published ones and their tensors, a model of electrons that hop between
moments, structure factors, and counts by hand."""
from collections import Counter
from itertools import combinations_with_replacement

import numpy as np
import pytest

from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.project import structure_from
from aperiodic.spin_commands import kind
from aperiodic.spin_groups import WAVES, SpinGroup, polynomial, spin_part, spin_rotations, turn
from aperiodic.symmetry import SuperspaceGroup

pytest.importorskip("spglib")

LISTED = {}


def listed(symbol, cell, atoms):
    """A structure with every atom of the cell written down, without symmetry. `atoms`:
    (element, place, function of the place for the moment in cartesian axes)."""
    group = SuperspaceGroup.from_symbol(symbol)
    from aperiodic.cell import Cell
    c = Cell(*cell)
    unit = c.direct / c.lengths[:, None]
    rows = []
    for element, place, moment in atoms:
        seen = []
        for op in group.operations:
            x = (op.R3 @ place + op.v[:3] + 1e-9) % 1.0 - 1e-9
            if any(abs((x - y + .5) % 1 - .5).max() < 1e-6 for y in seen):
                continue
            seen.append(x)
            count = 1 + sum(r["element"] == element for r in rows)
            row = {"label": f"{element}{count}", "element": element, "x": x.tolist(), "U": .005}
            if moment:
                m = np.linalg.solve(unit.T, np.asarray(moment(x), float))
                row |= {"moment": m.tolist(), "ion": f"{element}3+"}
            rows.append(row)
    return structure_from({"cell": list(cell), "symmetry": ["x,y,z"], "radiation": "neutron",
                           "wavelength": 1.5, "atoms": rows})


def round_(angle, size=3.0):
    a = np.radians(angle)
    return size * np.array([np.cos(a), np.sin(a), 0])


def triangle(x):
    """The antichiral 120 degree order of Mn3Sn, with inversion."""
    y = x if x[2] < .5 else (-x) % 1
    places = [(.8388, .6776), (.3224, .1612), (.8388, .1612)]
    n = int(np.argmin([np.linalg.norm((y[:2] - p + .5) % 1 - .5) for p in places]))
    return round_(90 - 120 * n)


def structure(name):
    if name not in LISTED:
        LISTED[name] = {
            "MnF2": lambda: listed("P 42/m n m", (4.87, 4.87, 3.31, 90, 90, 90), [
                ("Mn", np.zeros(3), lambda x: [0, 0, 5 if x[2] < .25 else -5]),
                ("F", np.array([.305, .305, 0]), None)]),
            "MnTe": lambda: listed("P 63/m m c", (4.15, 4.15, 6.7, 90, 90, 120), [
                ("Mn", np.zeros(3), lambda x: [4 if x[2] < .25 else -4, 0, 0]),
                ("Te", np.array([1 / 3, 2 / 3, .25]), None)]),
            "NiO": lambda: listed("P 1", (5.1, 5.1, 5.1, 33.5573, 33.5573, 33.5573), [
                ("Ni", np.zeros(3), lambda x: [0, 0, 2]), ("O", np.full(3, .25), None),
                ("Ni", np.full(3, .5), lambda x: [0, 0, -2]), ("O", np.full(3, .75), None)]),
            "Mn3Sn": lambda: listed("P 63/m m c", (5.67, 5.67, 4.53, 90, 90, 120), [
                ("Mn", np.array([.8388, .6776, .25]), triangle),
                ("Sn", np.array([1 / 3, 2 / 3, .25]), None)]),
            "NiCr2O4": lambda: listed("I 41/a m d", (5.8, 5.8, 8.6, 90, 90, 90), [
                ("Ni", np.array([0, .75, .125]), lambda x: [2, 2, 0]),
                ("Cr", np.array([0, 0, .5]), lambda x: [-1, -1, 0]),
                ("O", np.array([0, .52, .24]), None)]),
            "helix": lambda: listed("P 1", (4, 4, 30, 90, 90, 90), [
                ("Eu", np.array([0, 0, k / 5]), lambda x, k=k: round_(144 * k)) for k in range(5)]),
        }[name]()
    return LISTED[name]


def group(name, **more):
    return SpinGroup.of(structure(name), **more)


# Published groups ----------------------------------------------------------------------------
@pytest.mark.parametrize("name, whole, quiet, index, magnetic, order", [
    ("MnF2", 136, 65, (2, 1), "136.499", 16), ("MnTe", 194, 164, (2, 1), "63.457", 24),
    ("NiO", 166, 166, (1, 2), "15.90", 24), ("Mn3Sn", 194, 11, (6, 1), "63.464", 24),
    ("NiCr2O4", 141, 141, (1, 1), "70.530", 32), ("helix", 123, 99, (2, 5), "16.3", 80)])
def test_known_spin_groups(name, whole, quiet, index, magnetic, order):
    from aperiodic.magnetic_groups import identify
    from aperiodic.spin_commands import _named
    g = group(name)
    assert _named(g.operations, g.cell)[0] == whole and _named(g.quiet, g.cell)[0] == quiet
    assert g.indices == index and len(g.operations) == order
    assert identify([op for op, _ in g.with_coupling], g.cell.direct, 1e-3).number == magnetic


def test_what_sort_of_magnet():
    assert "altermagnet, d wave" == kind(group("MnF2"))
    assert "altermagnet, g wave" == kind(group("MnTe"))
    assert "antiferromagnet with twofold degenerate bands" == kind(group("NiO"))
    assert "split bands, d wave" in kind(group("Mn3Sn"))
    assert "split bands, p wave" in kind(group("helix"))
    assert "ferrimagnet" in kind(group("NiCr2O4"))


@pytest.mark.parametrize("name, tensor, without, coupled", [
    # Table and examples of arXiv 2601.01140
    ("MnF2", "[V2]M", 1, 2), ("MnF2", "a{V2}M", 0, 2), ("MnF2", "M", 0, 0),
    ("Mn3Sn", "M[V2]", 1, 5), ("Mn3Sn", "M", 0, 1), ("Mn3Sn", "a{V2}", 0, 1),
    ("NiCr2O4", "[V2]M", 2, 5)])
def test_published_tensors(name, tensor, without, coupled):
    g = group(name)
    assert len(g.tensor(tensor)) == without
    assert len(g.tensor(tensor, True)) == coupled


def test_form_of_a_published_tensor():
    """In MnF2 a field along a drives a current of spins c along b, and nothing else."""
    form = group("MnF2").tensor("[V2]M")
    assert form.named == [5] and np.nonzero(form.free[0])[0].tolist() == [5, 11]     # xyz, yxz
    with pytest.raises(ValueError, match="M for an index of spins"):
        group("MnF2").tensor("Q")


# Exact properties ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["MnF2", "Mn3Sn", "helix", "NiO"])
def test_the_operations_keep_the_moments(name):
    g, st = group(name), structure(name)
    unit = st.cell.direct / st.cell.lengths[:, None]
    x = np.array([a.x for a in st.atoms])
    m = np.array([a.moment @ unit if a.magnetic else np.zeros(3) for a in st.atoms])
    for op in g.operations:
        assert abs(op.spin @ op.spin.T - np.eye(3)).max() < 1e-9
        assert np.sign(np.linalg.det(op.spin)) == op.time
        d = (x @ op.R3.T + op.v[:3])[:, None] - x
        d -= np.round(d)
        to = abs(d).max(axis=2).argmin(axis=1)
        assert abs(d).max(axis=2).min(axis=1).max() < 1e-3
        assert abs(m @ op.spin.T - m[to]).max() < 1e-3


@pytest.mark.parametrize("name", ["MnF2", "MnTe", "Mn3Sn", "NiCr2O4", "helix"])
@pytest.mark.parametrize("coupling", [False, True])
def test_reflections_of_free_moments(name, coupling):
    """Any moments that the group allows: what must vanish vanishes, and nothing else does."""
    g = group(name)
    rng = np.random.default_rng(3)
    C = g.cell.direct.T
    if coupling:
        pairs = [(op.time * op.det * (C @ op.R3 @ np.linalg.inv(C)), g.k[k])
                 for op, k in g.with_coupling]
    else:
        pairs = list(zip(g.spin, g.k))
    m = np.zeros_like(g.m)
    for members, rows in g.free_moments(coupling):
        first = rng.normal(size=len(rows)) @ rows
        for S, k in pairs:
            m[k[members[0]]] = S @ first
    # general places that the group connects, as many as it has operations
    look = g.lookup(coupling)
    for name_, text in look.conditions(magnetic=True):
        zone = next(z for z in look.zones if z.label == name_)
        for n in np.ndindex(*(5,) * len(zone.rows)):
            h = np.array(n) @ zone.rows
            if not h.any():
                continue
            q = h @ g.cell.reciprocal
            F = np.exp(2j * np.pi * (g.centring @ h)).sum() * (
                np.exp(2j * np.pi * (g.x @ g.axes @ h)) @ m)
            F = F - q * (F @ q) / (q @ q)
            r = tuple(np.array(n) % zone.modulus)
            if not zone.magnetic[r]:
                assert abs(F).max() < 1e-6, (name_, text, h)


def bands(g, k, reach=9.0):
    """Energies and spins of electrons that hop between all atoms with an amplitude that depends
    on the kinds and the distance, and feel the moments: no spin-orbit coupling."""
    n, direct = len(g.x), g.points.direct
    kinds = g.points.kinds
    level = np.array([0.0, 1.3, -.7, 2.1])[kinds]
    H = np.zeros((2 * n, 2 * n), complex)
    many = (np.ceil(reach / np.linalg.norm(direct, axis=1)) + 2).astype(int)
    cells = np.array(list(np.ndindex(*(2 * many + 1)))) - many
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    for i in range(n):
        H[2 * i:2 * i + 2, 2 * i:2 * i + 2] += level[i] * np.eye(2) + .4 * np.einsum(
            "a,aij->ij", g.m[i], pauli)
        for j in range(n):
            d = (g.x[j] + cells - g.x[i]) @ direct
            r = np.linalg.norm(d, axis=1)
            near = (r > .1) & (r < reach)
            width = 1.7 + .2 * (kinds[i] + kinds[j])
            t = (np.exp(-r[near] / width) * np.exp(1j * d[near] @ k)).sum()
            H[2 * i:2 * i + 2, 2 * j:2 * j + 2] += t * np.eye(2)
    value, vector = np.linalg.eigh(H)
    psi = vector.reshape(n, 2, -1)
    spin = np.einsum("isn,ast,itn->na", psi.conj(), pauli, psi).real
    return value, spin


def test_no_splitting_in_an_ordinary_antiferromagnet():
    g = group("NiO")
    assert not g.waves
    for k in np.random.default_rng(1).normal(size=(4, 3)):
        e, _ = bands(g, k)
        assert abs(e[::2] - e[1::2]).max() < 1e-9


@pytest.mark.parametrize("name, planes, general", [
    ("MnF2", [(1, 0, 0), (0, 1, 0)], (1, 1, 0)),
    ("MnTe", [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, -1, 0)], (1, 0, 1))])
def test_where_an_altermagnet_splits(name, planes, general, capsys):
    from aperiodic.spin_commands import _splitting
    g = group(name)
    _splitting(g)
    out = capsys.readouterr().out
    for hkl in planes:
        assert f"({' '.join(map(str, hkl))})" in out
        q = hkl @ g.cell.reciprocal
        k = np.random.default_rng(2).normal(size=3)
        k -= q * (k @ q) / (q @ q)
        e, _ = bands(g, k)
        assert abs(e[::2] - e[1::2]).max() < 1e-9
    assert f"({' '.join(map(str, general))})" in out
    q = general @ g.cell.reciprocal
    e, _ = bands(g, 1.1 * q / np.linalg.norm(q) + .01)
    assert abs(e[::2] - e[1::2]).max() > 1e-4


@pytest.mark.parametrize("name", ["MnF2", "Mn3Sn", "helix"])
def test_the_spins_near_the_centre(name):
    """The lowest two states at small k have their spins along the polynomial that is allowed, and
    differ in energy, or gain a spin, in proportion to its size."""
    g = group(name)
    (order, rows, places), = g.waves
    assert len(rows) == 1
    size = []
    for k in np.random.default_rng(4).normal(size=(6, 3)):
        k *= .1 / np.linalg.norm(k) / g.cell.lengths.max()
        want = rows[0].reshape(3, -1) @ k[places].prod(axis=1)
        e, s = bands(g, k)
        assert abs(np.cross(s[0], want)).max() < 2e-2 * np.linalg.norm(s[0]) * np.linalg.norm(want)
        # a doublet at k = 0 splits; a single state, as in Mn3Sn, gains a spin
        grows = e[1] - e[0] if e[1] - e[0] < .01 else np.linalg.norm(s[0])
        size.append(grows / np.linalg.norm(want))
    assert max(size) < 1.15 * min(size)


def test_free_moments_and_relations():
    g = group("Mn3Sn")
    (members, rows), = g.free_moments()
    assert len(members) == 6 and len(rows) == 1
    assert sum(len(r) for _, r in g.free_moments(True)) == 3
    st = structure("Mn3Sn")
    moments = {a.label: a.moment for a in st.atoms if a.magnetic}
    for name, first, M in g.relations():
        assert abs(M @ moments[first] - moments[name]).max() < 1e-3
    assert not len(g.net())
    assert len(group("NiCr2O4").net()) == 1


def test_a_canted_magnet_as_a_collinear_one():
    """Moments 0.1 uB off the line, as by spin-orbit coupling: the symmetry without it is found
    with a tolerance that is larger."""
    st = structure("MnF2")
    from copy import deepcopy
    canted = deepcopy(st)
    for a in canted.atoms:
        if a.magnetic:
            a.moment = a.moment + np.array([.1, 0, 0])
    assert SpinGroup.of(canted).dimension == 2
    g = SpinGroup.of(canted, spread=.15)
    assert g.dimension == 1 and len(g.operations) == 16 and .09 < g.moved < .11


def test_another_cell_of_the_same_structure():
    """In a cell that the symmetry does not keep, the primitive one is taken."""
    one = structure("MnF2")
    x, kinds, m = [], [], []
    for a in one.atoms:
        for shift in (0, 1):
            x.append((np.array(a.x) + [shift, 0, 0]) / [2, 1, 1])
            kinds.append(a.element)
            m.append(a.moment if a.magnetic else np.zeros(3))
    from aperiodic.cell import Cell
    g = SpinGroup(Cell(9.74, 4.87, 3.31), x, kinds, m, kinds)
    assert g.own_axes and len(g.operations) == 16 and kind(g) == "altermagnet, d wave"


def test_a_commensurate_helix():
    """The helix again, as a modulation that turns the moment by 144 degrees from cell to cell."""
    st = structure_from({
        "cell": [4, 4, 6, 90, 90, 90], "q": [0, 0, .4], "commensurate": {"t0": 0},
        "symmetry": ["x1,x2,x3,x4,+1"], "radiation": "neutron", "wavelength": 1.5,
        "atoms": [{"label": "Eu1", "element": "Eu", "ion": "Eu3+", "x": [0, 0, 0], "U": .005,
                   "moment": [0, 0, 0], "moment_mod": [{"cos": [3, 0, 0], "sin": [0, 3, 0]}]}]})
    g = SpinGroup.of(st)
    assert g.dimension == 2 and g.indices == (2, 5) and len(g.operations) == 80


def test_refusals():
    from aperiodic.cell import Cell
    st = structure_from({
        "cell": [4, 4, 6, 90, 90, 90], "q": [0, 0, .4123], "symmetry": ["x1,x2,x3,x4,+1"],
        "radiation": "neutron", "wavelength": 1.5,
        "atoms": [{"label": "Eu1", "element": "Eu", "ion": "Eu3+", "x": [0, 0, 0], "U": .005,
                   "moment": [0, 0, 1]}]})
    with pytest.raises(ValueError, match="incommensurate"):
        SpinGroup.of(st)
    with pytest.raises(ValueError, match="no atom has a magnetic moment"):
        SpinGroup(Cell(4, 4, 4), [[0, 0, 0]], ["Fe"], [[0, 0, 0]], ["Fe1"])


# Names ---------------------------------------------------------------------------------------
def test_names():
    st = structure("Mn3Sn")
    assert spin_part(np.eye(3), st.cell) == "1" and spin_part(-np.eye(3), st.cell) == "1'"
    assert spin_part(turn([0, 0, 1], 2 * np.pi / 3), st.cell) == "120 about [0 0 1]"
    assert spin_part(-turn([0, 0, 1], -2 * np.pi / 3), st.cell) == "240 about [0 0 1]'"
    three = [turn([0, 0, 1], 2 * np.pi * n / 3) for n in range(3)]
    two = np.diag([1.0, -1, -1])
    assert spin_rotations(three) == "3"
    assert spin_rotations([*three, *[S @ two for S in three]]) == "32"
    assert spin_rotations([np.eye(3), two, np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1])]) == "222"
    assert spin_rotations([np.eye(3), -np.eye(3)]) == "1"
    places = np.array([[0, 0], [0, 1], [1, 1]])
    assert polynomial(np.array([1, 2, -.5]), places) == "kx^2+2*kx*ky-1/2*ky^2"


def test_the_command(tmp_path, capsys):
    import yaml
    st = structure("MnF2")
    rows = [{"label": a.label, "element": a.element, "x": np.array(a.x).tolist(), "U": .005}
            | ({"moment": a.moment.tolist(), "ion": "Mn2+"} if a.magnetic else {})
            for a in st.atoms]
    path = tmp_path / "mnf2.yaml"
    path.write_text(yaml.safe_dump({"cell": [4.87, 4.87, 3.31, 90, 90, 90], "symmetry": ["x,y,z"],
                                    "radiation": "neutron", "wavelength": 1.5, "atoms": rows}))
    assert main(["spin", str(path), "--operations", "--tensor", "spin-current"]) == 0
    out = capsys.readouterr().out
    for text in ("altermagnet, d wave", "136  P4_2/mnm", "65  Cmmm", "P4_2'/mnm' (BNS 136.499",
                 "A*(kx*ky)", "Mn2.mx, .my, .mz = -Mn1.mx, -Mn1.my, -Mn1.mz", "reversed",
                 "without coupling, 1 free"):
        assert text in out
    kept = [line for line in out.splitlines() if line.endswith((" kept", " reversed"))]
    assert len(kept) == 16 and sum(line.startswith("  *") for line in kept) == 16


# Waves of high order ---------------------------------------------------------------------
def rosette(symbol, cell):
    """Atoms on a general position; an improper operation mirrors their moments in the plane xy,
    so that the spin along z is even under rotations and odd under all others: A1u of the crystal
    class, whose first polynomial is of the order 5 in 4/mmm, 7 in 6/mmm and 9 in m-3m."""
    ops = SuperspaceGroup.from_symbol(symbol).operations
    x, m = [], []
    for op in ops:
        W = np.array(op.R)[:3, :3]
        proper = np.linalg.det(W) > 0
        turned = 1 if abs(W).trace() == 3 or not symbol.startswith("P 4") else -1
        x.append(W @ [.07, .16, .29] % 1)
        m.append(turned * 2 * np.array([np.cos(.4), np.sin(.4) * (1 if proper else -1), 0]))
    return SpinGroup(Cell(*cell), np.array(x), [0] * len(x), np.array(m),
                     [f"M{k}" for k in range(len(x))])


@pytest.mark.parametrize("symbol, cell, order, wave", [
    ("P 4/m m m", (6, 6, 9, 90, 90, 90), 5, "h"),
    ("P 6/m m m", (6, 6, 9, 90, 90, 120), 7, "j"),
    ("P m -3 m", (6, 6, 6, 90, 90, 90), 9, "l")])
def test_waves_of_high_order(symbol, cell, order, wave):
    """The highest that Elcoro et al. (2027) list for coplanar magnets of these systems."""
    g = rosette(symbol, cell)
    assert g.dimension == 2
    odd, rows, places = next(w for w in g.waves if w[0] % 2)
    assert (odd, WAVES[odd], len(rows)) == (order, wave, 1)
    along = rows.reshape(3, -1)
    assert abs(along[:2]).max() < 1e-6 < abs(along[2]).max()
    # It changes sign across every mirror of the class, so it is zero there.
    k = np.random.default_rng(3).normal(size=(20, 3))
    for S, Q in g.reciprocal_action:
        if np.linalg.det(Q) < 0 and abs(Q.trace() - 1) < 1e-6 and S[2, 2] < 0:
            flat = (k + k @ Q.T) / 2
            assert abs(flat[:, places].prod(axis=2) @ along[2]).max() < 1e-6 * abs(along[2]).max()


def spin_point_groups(gens, dimension, reversal):
    """The spin point groups of a crystal class, counted from nothing: every homomorphism from
    the class into the rotations of the spin, up to those that differ by a turn of the spin, by an
    operation that takes the class into itself, or with time reversal by signs. Yields what the
    generators and the spin-only group do to (spin, k)."""
    one = np.eye(3)

    def closed(gens):
        out = [one]
        for a in out:
            for g in gens:
                if not any(abs(a @ g - o).max() < 1e-6 for o in out):
                    out.append(a @ g)
        return np.array(out)

    def find(group, them):
        return np.array([np.argmin(abs(group - m).max(axis=(1, 2))) for m in them], int)
    G = closed(gens)
    n = len(G)
    regular = np.zeros((n, n, n))
    for g in range(n):
        regular[g, find(G, G[g] @ G), np.arange(n)] = 1
    A = np.random.default_rng(0).normal(size=(n, n))
    value, V = np.linalg.eigh(sum(r @ (A + A.T) @ r.T for r in regular))
    irreps = {}
    for part in np.split(np.arange(n), np.where(np.diff(value) > 1e-6)[0] + 1):
        D = np.einsum("ji,gjk,kl->gil", V[:, part], regular, V[:, part])
        irreps.setdefault(tuple(np.round(np.trace(D, axis1=1, axis2=2) * 1000)), D)
    irreps = list(irreps.values())
    twelve = closed([turn([0, 0, 1], np.pi / 12), turn([1, 0, 0], np.pi)])
    cube = closed([turn([0, 0, 1], np.pi / 2), turn([1, 1, 1], 2 * np.pi / 3)])
    same = {tuple(find(G, M)) for t in (*twelve, *cube) for M in [t @ G @ t.T]
            if abs(G[find(G, M)] - M).max() < 1e-6}
    signs = [D[:, 0, 0] for D in irreps if D.shape[1] == 1] if reversal else [np.ones(n)]
    seen = set()
    for count in range(1, dimension + 1):
        for parts in combinations_with_replacement(irreps, count):
            if sum(D.shape[1] for D in parts) != dimension:
                continue
            character = sum(np.trace(D, axis1=1, axis2=2) for D in parts)
            names = {tuple(np.round((character * s)[list(p)] * 1000).astype(int))
                     for p in same for s in signs}
            if names & seen:
                continue
            seen |= names
            S, at = np.tile(one, (n, 1, 1)), 0 if dimension > 1 else 2
            for D in parts:
                d = D.shape[1]
                S[:, at:at + d, at:at + d], at = D, at + d
            yield [(S[g], round(np.linalg.det(S[g])) * G[g]) for g in find(G, gens)] + {
                1: [(turn([0, 0, 1], 1.), one), (np.diag([-1., 1, 1]), -one)],
                2: [(np.diag([1., 1, -1]), -one)], 3: [(one, one)]}[dimension] + [
                    (-one, -one)] * reversal


def classes():
    z = {n: turn([0, 0, 1], 2 * np.pi / n) for n in (2, 3, 4, 6)}
    x, t, i = turn([1, 0, 0], np.pi), turn([1, 1, 1], 2 * np.pi / 3), -np.eye(3)
    out = [[], [i], [z[2]], [-z[2]], [z[2], i], [z[2], x], [z[2], -x], [z[2], x, i],
           [z[3]], [z[3], i], [z[3], x], [z[3], -x], [z[3], x, i]]
    for n in (4, 6):
        out += [[z[n]], [-z[n]], [z[n], i], [z[n], x], [z[n], -x], [-z[n], x], [z[n], x, i]]
    return out + [[z[2], t], [z[2], t, i], [z[4], t], [-z[4], t], [z[4], t, i]]


@pytest.mark.parametrize("dimension, reversal, counts", [
    (1, False, {None: 21, 0: 32, 2: 15, 4: 15, 6: 7}), (1, True, {None: 32}),
    (2, False, {None: 46, 0: 90, 1: 36, 2: 46, 3: 17, 4: 12, 6: 6}),
    (2, True, {None: 29, 1: 37, 3: 34, 5: 5, 7: 5, 9: 4}),
    (3, False, {None: 80, 0: 253, 1: 128, 2: 69, 3: 44, 4: 15, 5: 1, 6: 8}),
    (3, True, {None: 36, 1: 78, 3: 39, 5: 5, 7: 2, 9: 2})])
def test_the_wave_of_every_spin_point_group(dimension, reversal, counts):
    """Tables I, II, III and V of Elcoro et al. (2027), all 1249 groups, and the polynomials of
    table IV for the coplanar ones with waves of the order 5, 7 and 9."""
    assert len(classes()) == 32
    found = Counter()
    k = np.random.default_rng(5).normal(size=(30, 3))
    x, y, z = k.T
    highest = {5: x * y * z * (x**2 - y**2),
               7: x * y * z * (3 * x**2 - y**2) * (x**2 - 3 * y**2),
               9: x * y * z * (x**2 - y**2) * (y**2 - z**2) * (z**2 - x**2)}
    for gens in classes():
        for action in spin_point_groups(gens, dimension, reversal):
            g = SpinGroup.__new__(SpinGroup)
            g.reciprocal_action = action
            for order in range(10):
                rows, places = g.splitting(order)
                if len(rows):
                    break
            found[order if len(rows) else None] += 1
            if dimension == 2 and order in highest and len(rows):
                field = k[:, places].prod(axis=2) @ rows.reshape(3, -1).T
                ratio = field[:, 2] / highest[order]
                assert len(rows) == 1 and abs(field[:, :2]).max() < 1e-6
                assert np.ptp(ratio) < 1e-6 * abs(ratio).max()
    assert found == counts


@pytest.mark.parametrize("order", range(10))
def test_number_of_free_terms_of_each_order(order):
    """Against Molien's formula: the mean over the group of tr(S) times the trace of Q on the
    polynomials, the complete symmetric function of its eigenvalues."""
    for g in (rosette("P 4/m m m", (6, 6, 9, 90, 90, 90)), group("helix"), group("Mn3Sn")):
        count = 0
        for S, Q in g.reciprocal_action:
            e = np.linalg.eigvals(Q)
            series = np.array([1.0 + 0j] + [0] * order)
            for value in e:
                for n in range(1, order + 1):
                    series[n] += value * series[n - 1]
            count += np.trace(S) * series[order]
        assert len(g.splitting(order)[0]) == pytest.approx((count / len(g.reciprocal_action)).real,
                                                           abs=1e-6)
