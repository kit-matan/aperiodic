"""Writes aperiodic/neutron.dat from the tables that come with periodictable (public domain):

    python tools/neutron_table.py folder/that/holds/periodictable
"""
import sys
from pathlib import Path

HEAD = """\
# Bound coherent scattering lengths of nuclei for neutrons.
# From the tables of the Python package periodictable 2.1.0 (public domain, P. A. Kienzle et al.):
# isotopes after H. Rauch and W. Waschkowski (2003), Neutron Data Booklet, with corrections of
# 2008-2023; energy-dependent ones after J. E. Lynn and P. A. Seeger (1990), At. Data Nucl. Data
# Tables 44, 191. Written by tools/neutron_table.py.
#
# isotope  b' (fm)  absorption cross-section at 1.798 A (barn)  mass (g/mol)
#          incoherent cross-section (barn)
"""


def main(folder):
    sys.path.insert(0, folder)
    import periodictable
    from periodictable.nsf_tables import ENERGY_DEPENDENT_TABLES as tables
    lines = [HEAD.rstrip()]
    for element in periodictable.elements:
        if element.symbol == "n":
            continue
        for isotope in element:
            n = isotope.neutron
            if n is not None and n.b_c is not None:
                lines.append(f"{element.symbol}{isotope.isotope} {n.b_c:g} {n.absorption or 0:g} "
                             f"{isotope.mass:.5g} {n.incoherent or 0:g}")
    lines += ["#", "# natural elements: absorption at 1.798 A and incoherent scattering (barn)"]
    for element in periodictable.elements:
        if element.neutron.b_c is not None and element.symbol != "n":
            lines.append(f"{element.symbol} - {element.neutron.absorption or 0:g} "
                         f"{element.neutron.incoherent or 0:g}")
    lines += ["#", "# resonances: > isotope or element, then energy (eV)  b'  b'' (fm)"]
    for (symbol, number), rows in tables.items():
        lines.append(f"> {symbol}{number or ''}")
        lines += [f"{e:g} {re:g} {-im:g}" for e, re, im, _ in rows]
    target = Path(__file__).parents[1] / "aperiodic" / "neutron.dat"
    target.write_text("\n".join(lines) + "\n")
    print(target, len(lines), "lines")


if __name__ == "__main__":
    main(*sys.argv[1:])
