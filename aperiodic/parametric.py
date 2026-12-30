"""Formulas of the results of a series, and functions fitted to them.

What one refinement gives is correlated; the covariance matrix of each is kept, so that the esd of
b/c, say, and the weights of a fit are right.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .equations import Equation

FIT_KEYS = {"y", "function", "start", "range"}


class Results:
    """The columns of a series with their covariances: {name: values}, {name: esds} and, for each
    value of what varies, the names and the covariance matrix of what was refined."""

    def __init__(self, x_name, x, values, esds, covariances):
        self.x_name, self.x = x_name, np.asarray(x, float)
        self.values, self.esds = dict(values), dict(esds)
        self.where = [{n: k for k, n in enumerate(names)} for names, _ in covariances]
        self.covariances = [np.asarray(c, float) for _, c in covariances]
        self.slopes = {}                         # {formula: its slopes by them, for each value}

    def _slope(self, name, k):
        if name in self.slopes:
            return self.slopes[name][k]
        out = np.zeros(len(self.where[k]))
        if name in self.where[k]:
            out[self.where[k][name]] = 1
        return out

    def covariance(self, names, k):
        """Of several columns at the k-th value."""
        G = np.array([self._slope(n, k) for n in names])
        out = G @ self.covariances[k] @ G.T
        for i, n in enumerate(names):            # a distance is known by its esd alone
            if n not in self.slopes and n not in self.where[k]:
                out[i, i] = np.nan_to_num(self.esds[n][k]) ** 2 if n in self.esds else 0
        return out

    def _known(self, name):
        if name == self.x_name:
            return self.x
        return self.values.get(name)

    def add(self, name, text):
        """A new column by a formula of others."""
        formula = Equation(f"{{{name}}} = {text}")
        if name == self.x_name or name in self.values:
            raise ValueError(f"formulas: there is a column '{name}' already")
        lost = [n for n in formula.sources if self._known(n) is None]
        if lost:
            raise ValueError(f"formulas: '{name}' needs {lost[0]}, which the series does not have")
        columns = [self._known(n) for n in formula.sources]
        values, esds, slopes = [], [], []
        for k in range(len(self.x)):
            given = [c[k] for c in columns]
            if not np.all(np.isfinite(given)):
                value, by = np.nan, np.zeros(len(given))
            else:
                value, by = formula.evaluate(given)
            values.append(value)
            esds.append(np.sqrt(max(by @ self.covariance(formula.sources, k) @ by, 0)))
            slopes.append(sum((b * self._slope(n, k) for b, n in zip(by, formula.sources)),
                              np.zeros(len(self.where[k]))))
        self.values[name], self.esds[name] = np.array(values), np.array(esds)
        self.slopes[name] = slopes


@dataclass
class Fit:
    """Functions that share parameters, fitted together."""
    rows: list                                   # [(column, function, which of the values)]
    names: list
    values: np.ndarray
    esds: np.ndarray
    chi2: float
    free: int                                    # observations less parameters
    converged: bool
    curves: dict                                 # {column: (x, y)}
    columns: list                                # what the functions take from the series


class _Problem:
    def __init__(self, results, rows, names):
        self.results, self.rows, self.names = results, rows, names
        self.blocks = []                         # [(k, [row], what makes them of unit weight)]
        for k in range(len(results.x)):
            here = [i for i, (_, _, ok) in enumerate(rows) if ok[k]]
            if here:
                S = results.covariance([rows[i][0] for i in here], k)
                norm = np.sqrt(np.diag(S))
                value, vector = np.linalg.eigh(S / np.outer(norm, norm))
                good = value > 1e-8              # two columns can be the same one
                self.blocks.append((k, here, (vector[:, good] / np.sqrt(value[good])).T / norm))
        self.observed = sum(len(W) for _, _, W in self.blocks)

    def _function(self, equation, k, p):
        known = [self.results._known(n) for n in equation.sources]
        value, slope = equation.evaluate([p[self.names.index(n)] if c is None else c[k]
                                          for n, c in zip(equation.sources, known)])
        out = np.zeros(len(p))
        for n, c, s in zip(equation.sources, known, slope):
            if c is None:
                out[self.names.index(n)] = s
        return value, out

    def misfit(self, p, slopes=False):
        r, J = [], []
        for k, here, W in self.blocks:
            both = [self._function(self.rows[i][1], k, p) for i in here]
            r.append(W @ [self.results.values[self.rows[i][0]][k] - v
                          for i, (v, _) in zip(here, both)])
            J.append(-W @ np.array([s for _, s in both]))
        return (np.concatenate(r), np.vstack(J)) if slopes else np.concatenate(r)

    def straight(self, rng, start):
        """Which parameters the functions are straight lines of, with the others as they are."""
        for _ in range(50):
            p = start * np.exp(rng.normal(0, 0.1, len(start)))
            try:
                J = self.misfit(p, True)[1]
                break
            except ValueError:
                pass
        else:
            return np.zeros(len(self.names), bool)
        size = 1e-9 * np.maximum(1e-300, abs(J).max(axis=0))
        line = np.zeros(len(self.names), bool)
        for k in range(len(line)):               # each that moves no slope of those before it
            line[k] = True
            q = np.where(line, p * np.exp(rng.normal(0, 0.1, len(p))), p)
            try:
                line[k] = (abs(self.misfit(q, True)[1] - J) <= size)[:, line].all()
            except ValueError:
                line[k] = False
        return line


def _solved(problem, p, line):
    """p, with the straight parameters at their best for the others."""
    if not line.any():
        return p
    r, J = problem.misfit(p, True)
    p = p.copy()
    norm = np.maximum(np.sqrt((J[:, line] ** 2).sum(axis=0)), 1e-300)
    p[line] -= np.linalg.lstsq(J[:, line] / norm, r, rcond=1e-10)[0] / norm
    return p


def fit(results, rows, start, tries=60, seed=1):
    """Fit [(column, Equation, which values)], from `start` and from others near it."""
    names = list(dict.fromkeys(n for _, e, _ in rows for n in e.sources
                               if results._known(n) is None))
    problem = _Problem(results, rows, names)
    if problem.observed < len(names):
        raise ValueError(f"fits: {len(names)} parameters of {rows[0][0]}, but only "
                         f"{problem.observed} values")
    rng = np.random.default_rng(seed)
    first = np.array([float(start.get(n, 1.0)) for n in names])
    given = np.array([n in start for n in names], bool)
    line = problem.straight(rng, first) & ~given if len(names) else np.zeros(0, bool)
    best = None
    for k in range(tries if (~line).any() else 1):
        p = first.copy()
        if k:
            wide = np.where(given, 0.1, 2.5)        # of the others not even the size is known
            p = np.where(line, p, np.where(p == 0, 0.1, p) * np.exp(rng.normal(0, 1, len(p))
                                                                     * wide))

        def safe(q, slopes=False):
            try:
                return problem.misfit(q, slopes)
            except (ValueError, OverflowError):  # a power of something below zero
                far = np.full(problem.observed, 1e6)
                return (far, np.zeros((len(far), len(q)))) if slopes else far
        try:
            p = _solved(problem, p, line)
            out = least_squares(safe, p, lambda q: safe(q, True)[1], x_scale="jac", method="lm",
                                xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=300)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or out.cost < best.cost:
            best = out
    if best is None or best.cost > 0.4e12:
        raise ValueError(f"fits: the function of {rows[0][0]} has no value at its start; give a "
                         "better one")
    J = problem.misfit(best.x, True)[1]
    norm = np.maximum(np.sqrt((J ** 2).sum(axis=0)), 1e-300)
    value, vector = np.linalg.eigh((J / norm).T @ (J / norm))
    good = value > 1e-12 * max(value[-1:], default=1)
    chi2, free = 2 * best.cost, problem.observed - len(names)
    cov = (vector[:, good] / value[good]) @ vector[:, good].T / np.outer(norm, norm)
    esds = np.sqrt(np.diag(cov) * max(1.0, chi2 / max(free, 1)))
    esds[(abs(vector[:, ~good]) > 1e-3).any(axis=1)] = np.inf
    known = dict.fromkeys(n for _, e, _ in rows for n in e.sources if n not in names)
    return Fit(rows, names, best.x, esds, chi2, free, best.status > 0,
               _curves(problem, best.x), [n for n in known if n != results.x_name])


def _curves(problem, p):
    results, out = problem.results, {}
    for column, equation, ok in problem.rows:
        x = results.x[ok]
        others = [n for n in equation.sources if results._known(n) is not None]
        if set(others) <= {results.x_name}:      # a smooth curve
            full = results.x
            results.x = np.linspace(x.min(), x.max(), 400)
            try:
                y = [problem._function(equation, k, p)[0] for k in range(400)]
                out[column] = results.x, np.array(y)
                continue
            except ValueError:                   # it may have no value between two of them
                pass
            finally:
                results.x = full
        out[column] = x, np.array([problem._function(equation, k, p)[0]
                                   for k in np.flatnonzero(ok)])
    return out


def fits(results, wanted):
    """The fits of a list of {y, function, start, range}. A parameter named in two of them is one
    and the same."""
    rows, starts = [], {}
    for item in wanted:
        if not isinstance(item, dict) or not {"y", "function"} <= set(item) <= FIT_KEYS:
            raise ValueError("fits: each needs y and function, and may have start and range")
        column = item["y"]
        if column not in results.values:
            raise ValueError(f"fits: there is no column '{column}'")
        low, high = (np.inf * (2 * k - 1) if v is None else float(v)
                     for k, v in enumerate(item.get("range") or [None, None]))
        equation = Equation(f"{{{column}}} = {item['function']}")
        esds = results.esds.get(column, np.zeros(len(results.x)))
        ok = np.isfinite(results.values[column]) & (np.nan_to_num(esds) > 0)
        ok &= (results.x >= low) & (results.x <= high)
        for n in equation.sources:
            known = results._known(n)
            if known is not None:
                ok &= np.isfinite(known)
        if not ok.any():
            raise ValueError(f"fits: {column} was refined nowhere in the range")
        lost = set(item.get("start") or {}) - set(equation.sources)
        if lost:
            raise ValueError(f"fits: the function of {column} has no {', '.join(sorted(lost))}")
        starts |= item.get("start") or {}
        rows.append((column, equation, ok))
    groups = []                                  # those with a parameter in common go together
    for row in rows:
        mine = {n for n in row[1].sources if results._known(n) is None}
        near = [g for g in groups if g[0] & mine]
        merged = (mine.union(*(g[0] for g in near)), [r for g in near for r in g[1]] + [row])
        groups = [g for g in groups if not g[0] & mine] + [merged]
    return [fit(results, group, starts) for _, group in groups]
