"""What holds for the source of every module."""
import ast
from collections import Counter
from pathlib import Path

import pytest

import aperiodic

FILES = sorted(Path(aperiodic.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_name_is_defined_once(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for body in [tree.body] + [n.body for n in tree.body if isinstance(n, ast.ClassDef)]:
        names = [n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and not n.decorator_list]
        names += {a.asname or a.name for n in body if isinstance(n, (ast.Import, ast.ImportFrom))
                  for a in n.names}
        assert not [name for name, count in Counter(names).items() if count > 1]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_files_are_text_in_a_named_encoding(path):
    """Without it Windows takes another one than the rest, and accented letters come out wrong."""
    for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
        if name in ("read_text", "write_text"):
            given = name == "read_text" and call.args
        elif name == "open" and isinstance(call.func, ast.Name):
            mode = [a.value for a in call.args[1:2] if isinstance(a, ast.Constant)]
            given = mode and "b" in mode[0]
        else:
            continue
        assert given or any(k.arg == "encoding" for k in call.keywords), f"line {call.lineno}"
