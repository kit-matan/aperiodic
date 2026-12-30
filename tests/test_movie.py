"""Films of modulated structures."""
import numpy as np
import pytest

from aperiodic import movie, views
from aperiodic.__main__ import main
from aperiodic.cell import Cell
from aperiodic.structure import Atom, Structure
from aperiodic.symmetry import SuperspaceGroup


def crystal():
    return Structure(Cell(5, 6, 7, 90, 100, 90), SuperspaceGroup(["x1,x2,x3,x4"], [0.3, 0, 0]),
                     [Atom("Si1", "Si", [.02, .01, .4], .01, disp=[[[0, .1, 0], [0, 0, 0]]]),
                      Atom("O1", "O", [.3, .2, .5], .01)])


def test_a_film_covers_one_period_evenly():
    st = crystal()
    seen = list(movie.frames(st, 8))
    assert [t for t, _ in seen] == [k / 8 for k in range(8)]
    # Si crosses the wall of the cell, but it is the same atom in every picture
    y = np.array([s["places"][s["atoms"].index(0)][1] for _, s in seen]) / 6
    assert {len(s["atoms"]) for _, s in seen} == {2}
    assert y == pytest.approx(.01 + .1 * np.sin(2 * np.pi * (.3 * .02 + np.arange(8) / 8)),
                              abs=2e-4)


def test_each_of_two_vectors_has_a_film_of_its_own():
    group = SuperspaceGroup(["x1,x2,x3,x4,x5"], [[0.3, 0, 0], [0, 0.4, 0]])
    st = Structure(Cell(5, 6, 7, 90, 90, 90), group, [Atom("Si1", "Si", [0, .3, .4], .01)])
    first, second = ([s for _, s in movie.frames(st, 3, k)] for k in (1, 2))
    assert first[1]["t"] == pytest.approx([1 / 3, 0], abs=1e-5)
    assert second[1]["t"] == pytest.approx([0, 1 / 3], abs=1e-5)
    with pytest.raises(ValueError, match="2 modulation vectors, not 3"):
        next(movie.frames(st, 3, 3))


def test_a_structure_that_does_not_move_has_no_film():
    st = Structure(Cell(5, 6, 7, 90, 90, 90), SuperspaceGroup(["x,y,z"]),
                   [Atom("Si1", "Si", [0, .3, .4], .01)])
    with pytest.raises(ValueError, match="only a modulated structure"):
        next(movie.frames(st))


@pytest.mark.parametrize("along", "abc")
def test_the_view_looks_down_an_axis(along):
    cell = Cell(5, 6, 7, 80, 100, 95).direct
    turn = movie.view(cell, along)
    k = "abc".index(along)
    assert turn @ turn.T == pytest.approx(np.eye(3)) and np.linalg.det(turn) == pytest.approx(1)
    assert turn @ cell[k] == pytest.approx([0, 0, np.linalg.norm(cell[k])])
    x = turn @ cell[(k + 1) % 3]
    assert x[0] > 0 and x[1] == pytest.approx(0)


def test_the_film_that_is_written(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    out = tmp_path / "film.gif"
    assert main(["movie", "examples/modulated_magnet/job.yaml", "--frames", "4", "--along", "c",
                 "-o", str(out)]) == 0
    film = Image.open(out)
    pictures = []
    for k in range(film.n_frames):
        film.seek(k)
        pictures.append(np.array(film.convert("L"), int))
    assert len(pictures) == 4 and abs(pictures[0] - pictures[1]).max() > 100
    assert main(["movie", "examples/pbso4/joint.yaml", "-o", str(out)]) == 2


def test_colours_of_elements():
    assert views.colour("O") == "#e03131" and views.colour("Dy") != views.colour("Tb")
    assert all(len(views.colour(e)) == 7 for e in ("U", "La", "Zr"))
