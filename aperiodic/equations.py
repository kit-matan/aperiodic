"""Equations between parameters, linear or not: `O2.z = 0.5 - O1.z`, `U1.U22 = {U1.U11}*cos(tilt)^2`.

A name is written as it is, or in braces when it has characters of arithmetic in it. Angles are in
degrees. `A if x < x0 else B` takes one of two expressions. Every equation gives its parameter from
the others; its slopes come from the chain rule.
"""
from __future__ import annotations

import ast
import re

import numpy as np

NAME = re.compile(r"\{([^{}]+)\}|(?<![\w.])(?!(?:if|else|and|or|not)\b)([A-Za-z_][\w.:']*)"
                  r"(?![\w.:']|\s*\()")
DEG = np.pi / 180
COMPARE = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
           ast.GtE: np.greater_equal}
# value and slope
FUNCTIONS = {
    "sin": lambda v: (np.sin(v * DEG), np.cos(v * DEG) * DEG),
    "cos": lambda v: (np.cos(v * DEG), -np.sin(v * DEG) * DEG),
    "tan": lambda v: (np.tan(v * DEG), DEG / np.cos(v * DEG) ** 2),
    "asin": lambda v: (np.arcsin(v) / DEG, 1 / np.sqrt(1 - v * v) / DEG),
    "acos": lambda v: (np.arccos(v) / DEG, -1 / np.sqrt(1 - v * v) / DEG),
    "atan": lambda v: (np.arctan(v) / DEG, 1 / (1 + v * v) / DEG),
    "sqrt": lambda v: (np.sqrt(v), 0.5 / np.sqrt(v)),
    "exp": lambda v: (np.exp(v), np.exp(v)),
    "log": lambda v: (np.log(v), 1 / v),
    "abs": lambda v: (abs(v), np.sign(v))}


def written(name):
    """The name of a parameter as an equation has it."""
    return name if NAME.fullmatch(name) else f"{{{name}}}"


class Equation:
    """`target = expression`; `sources` are the names in the expression."""

    def __init__(self, text):
        self.text = str(text).strip()
        left, equal, right = self.text.partition("=")
        name = NAME.fullmatch(left.strip())
        if not equal or not name or "=" in right:
            raise ValueError(f"'{self.text}' is not an equation: write 'name = expression'")
        self.target = name[1] or name[2]
        self.sources = []

        def take(m):
            name = m[1] or m[2]
            if name == "pi":
                return repr(np.pi)
            if name not in self.sources:
                self.sources.append(name)
            return f"_{self.sources.index(name)}"
        try:
            self.tree = ast.parse(NAME.sub(take, right).replace("^", "**").strip(),
                                  mode="eval").body
            self.evaluate(np.ones(len(self.sources)), check=True)
        except (SyntaxError, TypeError, KeyError, AttributeError) as e:
            raise ValueError(f"cannot read the equation '{self.text}'") from e
        if self.target in self.sources:
            raise ValueError(f"'{self.text}' gives {self.target} from itself")

    def evaluate(self, values, check=False):
        """The value of the expression and its slopes by the sources."""
        unit = np.eye(len(self.sources))
        calm = "ignore" if check else "raise"

        def power(a, da, b, db):
            slope = b * a ** (b - 1) * da if da.any() else 0 * da
            return a**b, slope + (a**b * np.log(a) * db if db.any() else 0)

        def walk(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return float(node.value), np.zeros(len(unit))
            if isinstance(node, ast.Name):
                k = int(node.id[1:])
                return float(values[k]), unit[k]
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                v, d = walk(node.operand)
                return (-v, -d) if isinstance(node.op, ast.USub) else (v, d)
            if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
                v, d = walk(node.args[0])
                f, slope = FUNCTIONS[node.func.id](np.float64(v))
                return f, slope * d
            if isinstance(node, ast.BinOp):
                (a, da), (b, db) = walk(node.left), walk(node.right)
                a, b = np.float64(a), np.float64(b)
                return {ast.Add: lambda: (a + b, da + db), ast.Sub: lambda: (a - b, da - db),
                        ast.Mult: lambda: (a * b, a * db + b * da),
                        ast.Div: lambda: (a / b, da / b - a * db / b**2),
                        ast.Pow: lambda: power(a, da, b, db)}[type(node.op)]()
            if isinstance(node, ast.IfExp):
                yes = true(node.test)
                if check:                        # both must be readable
                    walk(node.body), walk(node.orelse)
                return walk(node.body if yes else node.orelse)
            raise TypeError(type(node).__name__)

        def true(node):
            if isinstance(node, ast.BoolOp):
                every = [true(n) for n in node.values]
                return all(every) if isinstance(node.op, ast.And) else any(every)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                return not true(node.operand)
            if not isinstance(node, ast.Compare):
                raise TypeError(type(node).__name__)
            ends = [walk(n)[0] for n in (node.left, *node.comparators)]
            return all([bool(COMPARE[type(op)](a, b))
                        for op, a, b in zip(node.ops, ends, ends[1:])])
        with np.errstate(all=calm, under="ignore"):
            try:
                value, slopes = walk(self.tree)
            except FloatingPointError as e:
                raise ValueError(f"'{self.text}' has no value at the present parameters") from e
        return float(value), np.asarray(slopes)

    def renamed(self, rename):
        """The text with every name replaced by `rename(name)`."""
        def put(m):
            old = m[1] or m[2]
            new = rename(old)
            return m[0] if new == old else written(new)
        return NAME.sub(put, self.text)
