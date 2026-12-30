"""What a beam with some of half or a third of the wavelength adds."""
import numpy as np
import pytest
import yaml

from aperiodic.cell import Cell
from aperiodic.data import Components, Reflections, generate
from aperiodic.project import Project
from aperiodic.refine import Refinement, Twin
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup


def model(symbol="P 21/c", modulated=False):
    group = SuperspaceGroup(["-x1,-x2,-x3,-x4"], q=[0, .29, 0]) if modulated \
        else SuperspaceGroup.from_symbol(symbol)
    wave = [[[.03, .01, -.02], [.01, 0, .02]]] if modulated else None
    atoms = [Atom("Fe1", "Fe", [.13, .29, .1], .01, disp=wave),
             Atom("O1", "O", [.41, .12, .33], .015)]
    return Structure(Cell(5.1, 6.2, 7.3, 90, 97, 90), group, atoms, "neutron", 1.4)


def test_the_intensities_against_cctbx():
    pytest.importorskip("cctbx")
    from cctbx import crystal, miller, xray
    from cctbx.array_family import flex
    st = model()
    H = generate(st, 0.4)
    r = Refinement(st, Reflections.make(H, np.ones(len(H)), np.ones(len(H))), scale=1.5,
                   half_wave=0.03, third_wave=0.004)
    other = xray.structure(crystal_symmetry=crystal.symmetry((5.1, 6.2, 7.3, 90, 97, 90),
                                                             "P 1 21/c 1"))
    for a in st.atoms:
        other.add_scatterer(xray.scatterer(a.label, scattering_type=a.element, site=tuple(a.x),
                                           u=float(a.U[0])))
    other.switch_to_neutron_scattering_dictionary()

    def F2(times):
        indices = flex.miller_index([tuple(int(times * v) for v in h[:3]) for h in H])
        f = miller.set(other.crystal_symmetry(), indices, False).structure_factors_from_scatterers(
            other, algorithm="direct").f_calc()
        return abs(f.data().as_numpy_array()) ** 2
    expected = 1.5**2 * (F2(1) + .03 * F2(2) + .004 * F2(3))
    assert np.allclose(r.calculate()[0], expected, rtol=2e-3, atol=1e-3 * expected.max())


@pytest.mark.parametrize("modulated, twinned", [(False, "laws"), (False, "components"),
                                                (True, None)])
def test_derivatives(modulated, twinned):
    st = model(modulated=modulated)
    H = generate(st, 0.3, int(modulated))
    parts, twin = None, None
    if twinned == "laws":
        twin = Twin([[[-1, 0, 0], [0, -1, 0], [.5, 0, 1]]], [.3])
    elif twinned:
        n = len(H)
        parts = Components(np.repeat(np.arange(n), 2), np.tile([1, 2], n),
                           np.stack([H, H[::-1]], axis=1).reshape(2 * n, -1))
        twin = Twin(None, [.3])
    data = Reflections(H, np.ones(len(H)), np.ones(len(H)), np.ones(len(H), int), parts)
    r = Refinement(st, data, scale=1.3, twin=twin, extinction=.5, half_wave=.05, third_wave=.02)
    I, J = r.calculate(True)
    p = r.get()
    for k, name in enumerate(r.names):
        out = []
        for s in (1e-6, -1e-6):
            t = p.copy()
            t[k] += s
            r._assign(t)
            out.append(r.calculate()[0])
        r._assign(p)
        numeric = (out[0] - out[1]) / 2e-6
        assert np.allclose(J[:, k], numeric, atol=2e-5 * max(abs(numeric).max(), 1)), name


def test_a_half_index_of_a_twin_domain_appears_by_the_half_wave_alone():
    """With h -> h + l/2 for the second domain, l odd is not on its lattice, but 2H is."""
    st = model()
    twin = Twin([[[1, 0, 0], [0, 1, 0], [.5, 0, 1]]], [.4])
    data = Reflections.make([[2, 1, 1]], [1.], [1.])
    r = Refinement(st, data, scale=1., twin=twin, half_wave=.1)
    alone = Structure.intensity
    a, b, c = (alone(st, np.array([h]))[0][0] for h in ([2, 1, 1, 0], [4, 2, 2, 0], [5, 2, 2, 0]))
    assert r.calculate()[0][0] == pytest.approx(.6 * a + .1 * (.6 * b + .4 * c))


def test_it_is_refined_back_and_kept(tmp_path):
    st = model()
    H = generate(st, 0.6)
    ones = np.ones(len(H))
    true = Refinement(st, Reflections.make(H, ones, ones), scale=2., half_wave=.012).calculate()[0]
    sigma = .02 * true + .002 * true.mean()
    rng = np.random.default_rng(4)
    np.savetxt(tmp_path / "x.hkl", np.column_stack([H[:, :3], true + sigma * rng.normal(size=len(H)),
                                                   sigma]), fmt="%d %d %d %.5f %.5f")
    doc = {"cell": [5.1, 6.2, 7.3, 90, 97, 90], "symmetry": "P 21/c", "radiation": "neutron",
           "wavelength": 1.4, "atoms": [
               {"label": "Fe1", "element": "Fe", "x": [.135, .286, .103], "U": .012},
               {"label": "O1", "element": "O", "x": [.407, .124, .327], "U": .012}],
           "data": {"file": "x.hkl", "format": "hkl"}, "refine": {"half_wave": 0, "fix": ["*.occ"]}}
    p = Project(doc, tmp_path)
    r = p.refinement(p.reflections()[0])
    res = r.refine()
    assert res.converged and res.goof == pytest.approx(1, abs=.15)
    assert abs(res.values["half_wave"] - .012) < 4 * res.esds["half_wave"] < .004
    new = yaml.safe_load(yaml.safe_dump(p.updated(r)))
    assert new["refine"]["half_wave"] == pytest.approx(res.values["half_wave"])
    again = Project(new, tmp_path)
    assert np.allclose(again.refinement(again.reflections()[0]).calculate()[0], res.Ic,
                       rtol=1e-4, atol=1e-5 * res.Ic.max())
    del doc["refine"]["half_wave"]
    without = Project(doc, tmp_path)
    assert without.refinement(without.reflections()[0]).refine().goof > 1.5 * res.goof
