"""Groups and outliers among many patterns."""
import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from aperiodic import clusters
from aperiodic.__main__ import main


def cloud(seed=1):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(size=(12, 5)), rng.normal(size=(9, 5)) + 6,
                      rng.normal(size=(7, 5)) - 5, np.full((1, 5), 20.0)])


def patterns(kinds, seed=0, step=0.05):
    """[(x, y)] with the peaks of each kind and the noise of counting."""
    rng = np.random.default_rng(seed)
    x = np.arange(10, 60, step)
    peaks = {"a": (20, 31, 47), "b": (23, 35, 52), "c": (14, 41, 55)}
    out = []
    for kind in kinds:
        y = np.full(len(x), 50.0)
        for letter in kind:
            for p in peaks[letter]:
                y += 1000 / len(kind) * np.exp(-((x - p) / 0.3)**2)
        out.append((x, rng.poisson(y).astype(float)))
    return out


def test_the_points_have_the_distances_and_the_axes_of_the_principal_components():
    rows = cloud()
    D = clusters.distances(rows)
    x, shares = clusters.places(D)
    np.testing.assert_allclose(squareform(pdist(x)), D, atol=1e-9)
    s = np.linalg.eigvalsh(np.cov(rows.T))[::-1]
    np.testing.assert_allclose(shares, s / s.sum(), atol=1e-12)


def test_silhouettes_by_their_definition():
    rows = cloud()
    labels = np.r_[[1] * 12, [2] * 9, [3] * 7, 4]
    D = clusters.distances(rows)
    found = clusters.silhouettes(D, labels)
    for i in range(len(rows)):
        others = np.arange(len(rows)) != i
        if labels[i] == 4:
            assert found[i] == 0
            continue
        a = D[i, others & (labels == labels[i])].mean()
        b = min(D[i, labels == k].mean() for k in range(1, 5) if k != labels[i])
        assert found[i] == pytest.approx((b - a) / max(a, b))


def test_outliers_by_the_definition():
    D = clusters.distances(cloud())
    n, k = len(D), 6
    near = [sorted((D[i, j], j) for j in range(n) if j != i)[:k] for i in range(n)]
    density = [k / sum(max(d, near[j][-1][0]) for d, j in near[i]) for i in range(n)]
    want = [sum(density[j] for _, j in near[i]) / k / density[i] for i in range(n)]
    found = clusters.outlying(D, k)
    np.testing.assert_allclose(found, want, rtol=1e-9)
    assert found.argmax() == n - 1 and found[-1] > 3 and np.sort(found)[-2] < 2


def test_copies_of_one_pattern_are_no_outliers():
    rows = np.vstack([np.ones((6, 4)), [[9.0, 1, 1, 1]]])
    found = clusters.outlying(clusters.distances(rows), 3)
    np.testing.assert_allclose(found[:6], 1)
    assert found[6] > 1e6


@pytest.mark.parametrize("method", ["tree", "means"])
def test_the_number_of_clusters_is_found(method):
    kinds = ["a"] * 9 + ["ab"] * 6 + ["c"] * 4
    order = np.random.default_rng(3).permutation(len(kinds))
    _, rows = clusters.together(patterns([kinds[i] for i in order]))
    g = clusters.groups(rows, method=method)
    assert g.number == 3 and g.silhouette > 0.6
    for c, kind in enumerate(("a", "ab", "c"), 1):
        assert {kinds[order[i]] for i in g.members(c)} == {kind}
        assert g.typical(c) in g.members(c)


def test_scales_and_other_points():
    a = patterns("ab")
    x = np.arange(12, 58, 0.031)[::-1]                    # finer, downwards, and a shorter range
    more = [(x, 7 * np.interp(x, *p)) for p in a]
    grid, rows = clusters.together([*a, *more], (0, 50), "sum")
    assert grid[0] >= 12 - 1e-9 and grid[-1] <= 50 and set(np.round(grid, 6)) <= set(
        np.round(a[0][0], 6))
    g = clusters.groups(rows, number=2)
    assert g.labels.tolist() == [1, 2, 1, 2]
    _, raw = clusters.together([*a, *more])
    assert clusters.groups(raw, number=2).labels.tolist() != [1, 2, 1, 2]
    assert clusters.groups(raw, "correlation", number=2).labels.tolist() == [1, 2, 1, 2]


def test_what_can_not_be_compared():
    x = np.arange(10.0)
    with pytest.raises(ValueError, match="share fewer than two points"):
        clusters.together([(x, x), (x + 20, x)])
    with pytest.raises(ValueError, match="pattern 2 is flat"):
        clusters.distances(np.array([x, 0 * x + 1, x**2]), "correlation")
    with pytest.raises(ValueError, match="needs euclidean"):
        clusters.groups(cloud(), "cityblock", "ward")
    with pytest.raises(ValueError, match="all alike"):
        clusters.groups(np.ones((5, 4)))
    with pytest.raises(ValueError, match="three patterns"):
        clusters.groups(np.eye(2))


def test_the_command(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    kinds = ["a"] * 12 + ["b", "c"]
    files = []
    for k, (x, y) in enumerate(patterns(kinds)):
        files.append(str(tmp_path / f"p{k:02d}.xy"))
        np.savetxt(files[-1], np.c_[x, y])
    assert main(["clusters", *files, "--limits", "12", "58", "--neighbours", "5",
                 "--number", "3", "-o", str(tmp_path / "g")]) in (0, None)
    out = capsys.readouterr().out
    assert "3 clusters" in out and "1: 12 of 14" in out and ": 1-12" in out
    said = next(line for line in out.splitlines() if line.startswith("outliers"))
    assert "p12.xy (13)" in said and "p13.xy (14)" in said and said.count("(") == 2
    table = [line.split() for line in (tmp_path / "g.txt").read_text().splitlines()[1:]]
    assert [int(row[1]) for row in table] == [1] * 12 + [2, 3] and table[4][-1] == "p04.xy"
    assert np.loadtxt(tmp_path / "g.distances.txt").shape == (14, 14)
    assert (tmp_path / "g.png").stat().st_size > 10000


@pytest.mark.parametrize("method, words", [("affinity", {}), ("shift", {}), ("spectral", {}),
                                           ("shift", {"width": 700})])
def test_other_ways_find_the_same_clusters(method, words):
    kinds = ["a"] * 9 + ["ab"] * 8 + ["c"] * 7
    order = np.random.default_rng(3).permutation(len(kinds))
    _, rows = clusters.together(patterns([kinds[i] for i in order]))
    g = clusters.groups(rows, method=method, **words)
    assert g.number == 3
    for c, kind in enumerate(("a", "ab", "c"), 1):
        assert {kinds[order[i]] for i in g.members(c)} == {kind}


def test_a_series_that_drifts_hangs_together():
    """Two phases, each with peaks that move on from pattern to pattern. The ends of one are as
    far from each other as from the other phase, so that a tree or means cut it into pieces."""
    x = np.arange(10, 40, .05)
    rows = [np.exp(-((x - at - .06 * k) / .2)**2) for at in (15, 28) for k in range(30)]
    g = clusters.groups(np.array(rows), method="spectral")
    assert g.number == 2 and g.labels.tolist() == [1] * 30 + [2] * 30
    for method in ("tree", "means"):
        assert clusters.groups(np.array(rows), method=method).number > 4


def test_the_border_leaves_its_share_outside():
    """Of support vectors at most the share lies outside, and at least so many lie on or outside of
    the border."""
    D = clusters.distances(cloud())
    n = len(D)
    for share in (.1, .2, .5):
        factor = clusters.outside(D, share)
        assert (factor > 1 + 1e-4).sum() <= share * n <= (factor > 1 - 1e-3).sum() + 1e-9
    assert clusters.outside(D, .2)[-1] > 1.1


def test_the_forest_finds_the_lonely_one():
    s = clusters.lonely(cloud())
    assert s.argmax() == len(s) - 1 and s[-1] > .65 and np.sort(s)[-2] < .6
    np.testing.assert_allclose(clusters.lonely(np.ones((8, 3))), .5, atol=1e-9)


def test_scikit_learn_agrees():
    pytest.importorskip("sklearn")
    from sklearn.cluster import AffinityPropagation, MeanShift
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    rows = cloud(4)
    D = clusters.distances(rows)
    assert np.array_equal(clusters.affinity(D), clusters._ordered(
        AffinityPropagation(random_state=0).fit_predict(rows)))
    assert np.array_equal(clusters.shifted(clusters.places(D)[0]),
                          clusters._ordered(MeanShift().fit_predict(rows)))
    forest = IsolationForest(n_estimators=500, random_state=0).fit(rows)
    np.testing.assert_allclose(clusters.lonely(rows), -forest.score_samples(rows), atol=.08)
    svm = OneClassSVM(nu=.2, tol=1e-9).fit(rows)
    border = -svm.intercept_[0]
    np.testing.assert_allclose(clusters.outside(D, .2), border / (svm.decision_function(rows) + border),
                               rtol=2e-3)


def test_methods_refuse_what_they_do_not_know():
    rows = cloud()
    for words, text in (({"method": "affinity", "number": 3}, "by itself"),
                        ({"width": 2.0}, "for the method 'shift'"), ({"method": "x"}, "unknown")):
        with pytest.raises(ValueError, match=text):
            clusters.groups(rows, **words)
    with pytest.raises(ValueError, match="all alike"):
        clusters.groups(np.ones((9, 4)), method="spectral")


def test_the_command_with_other_methods(tmp_path, capsys):
    files = []
    for k, (x, y) in enumerate(patterns(["a"] * 10 + ["b"] * 8 + ["c"])):
        files.append(str(tmp_path / f"p{k:02d}.xy"))
        np.savetxt(files[-1], np.c_[x, y])
    for method, outliers in (("spectral", "forest"), ("affinity", "border"), ("shift", "density")):
        assert main(["clusters", *files, "--method", method, "--outliers", outliers]) == 0
        out = capsys.readouterr().out
        assert "p18.xy (19)" in out.split("outliers")[1] or method == "affinity"
        assert ("what one more would cut" in out) == (method == "spectral")
