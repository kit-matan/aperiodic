"""Makes aperiodic/wyckoff.npz: the Wyckoff positions of the 230 space groups in their standard
settings (unique axis b, hexagonal axes, origin at the centre), from the tables of cctbx
(BSD licence, https://github.com/cctbx/cctbx_project).

Each group is one string, `a 4 x,x,1/4;b ...`: letter, multiplicity, and the representative.
"""
from pathlib import Path

from cctbx import sgtbx
import numpy as np


def main():
    rows = [""]
    for number in range(1, 231):
        table = sgtbx.space_group_type(sgtbx.space_group_info(number).group()).group()
        table = table.info().wyckoff_table()
        rows.append(";".join(
            f"{p.letter()} {p.multiplicity()} {p.special_op()}"
            for p in map(table.position, range(table.size()))))
    out = Path(__file__).parents[1] / "aperiodic" / "wyckoff.npz"
    np.savez_compressed(out, positions=np.array(rows))
    print(f"{out}: {out.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
