"""The answers of the program for other programs: `aperiodic <command> .. --json`.

With --json a command prints one JSON object and nothing else, whatever happens. It has always

    status      completed; not converged; no result; or error
    exit_code   0, 1, 1 and 2
    errors      [{where, message}]
    warnings    what to look at before the numbers are believed
    files       what was written: path, bytes, and of tables the columns and the number of rows
    report      the text that the command prints without --json

and `data`, the numbers themselves, for the commands that call `note`.
"""
from __future__ import annotations

import contextlib
from fractions import Fraction
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import warnings

import numpy as np

from . import __version__

LONGEST = 24000                      # characters of the report
_facts = None                        # what the command that runs has noted; None without --json
_written = None                      # the files opened for writing meanwhile
_listening = False


class Mistakes(ValueError):
    """Several at once: [{where, message}]."""

    def __init__(self, found):
        self.found = found
        super().__init__("\n".join(f"{m['where']}: {m['message']}" if m["where"] else m["message"]
                                   for m in found))


def wanted():
    """Whether the answer goes to a program; what takes long to find is noted only then."""
    return _facts is not None


def note(**facts):
    """Facts for `data`. One that is called again with a dictionary or a list adds to it."""
    if _facts is None:
        return
    for name, value in facts.items():
        have = _facts.get(name)
        if isinstance(have, dict) and isinstance(value, dict):
            have.update(value)
        elif isinstance(have, list) and isinstance(value, list):
            have.extend(value)
        else:
            _facts[name] = value


def warn(*sentences):
    note(warnings=list(sentences))


def plain(v):
    """Something for JSON: numbers with at most ten figures, and null for what is no number."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple, set, frozenset)):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return float(f"{v:.10g}") if math.isfinite(v) else None
    if isinstance(v, complex):
        return {"re": plain(v.real), "im": plain(v.imag)}
    if v is None or isinstance(v, (bool, int, str)):
        return v
    return str(v) if isinstance(v, (Path, Fraction)) else getattr(v, "__dict__", None) or str(v)


def text(answer):
    """The answer as JSON: each part on a line of its own, and so are the entries of `data`."""
    def line(v):
        return json.dumps(plain(v), ensure_ascii=False, allow_nan=False)
    out = []
    for k, v in answer.items():
        if k == "data" and v:
            inner = ",\n  ".join(f"{json.dumps(str(n))}: {line(x)}" for n, x in v.items())
            out.append(f'"data": {{\n  {inner}\n }}')
        else:
            out.append(f"{json.dumps(k)}: {line(v)}")
    return "{\n " + ",\n ".join(out) + "\n}"


# Files ------------------------------------------------------------------------------------
def _listen(event, arguments):
    """Python reports every file that it opens; such a listener cannot be taken away again."""
    if _written is None or event not in ("open", "os.rename"):
        return
    if event == "os.rename":
        name = arguments[1]
    else:
        name, mode, flags = arguments
        writes = set(mode) & set("wax+") if mode else flags & (os.O_WRONLY | os.O_RDWR)
        if not writes:
            return
    if isinstance(name, (str, bytes, os.PathLike)):
        with contextlib.suppress(ValueError, UnicodeError):
            _written.append(os.path.abspath(os.fsdecode(name)))


def _hidden(path):
    """Whether it is of no interest: caches, and what other programs keep for themselves."""
    try:
        parts = path.relative_to(Path.cwd()).parts
    except ValueError:
        parts = path.parts[1:]
    return path.name[:1] == "." or "__pycache__" in parts or ".cache" in parts \
        or ".config" in parts or path.parts[1:2] == ("dev",)


def described(path):
    """What a file is: its size, and of a table of numbers what its columns are."""
    path = Path(path)
    out = {"path": str(path), "bytes": path.stat().st_size}
    if path.suffix in (".txt", ".xy", ".xye", ".csv", ".hkl"):
        with open(path, encoding="utf-8", errors="replace") as fh:
            first = fh.readline()
            rows = 1 + sum(1 for _ in fh) if first else 0
        if first.startswith("#"):
            out |= {"columns": first[1:].split(), "rows": rows - 1}
        elif path.suffix == ".csv":
            out |= {"columns": first.strip().split(";" if ";" in first else ","), "rows": rows - 1}
        else:
            out["rows"] = rows
    return out


def _files(printed):
    """The files that the command left: those it opened, and those whose names it printed after
    `wrote`, for libraries that open theirs without Python."""
    names = list(_written or [])
    for line in printed.splitlines():
        if line.lstrip().startswith("wrote "):
            names += [os.path.abspath(w.strip(" ,;:")) for w in line.split()[1:]]
    out = []
    for path in dict.fromkeys(map(Path, names)):
        with contextlib.suppress(OSError):
            if path.is_file() and not _hidden(path):
                out.append(described(path))
    return out


# Running ----------------------------------------------------------------------------------
class _Copy(io.StringIO):
    """What is printed, kept, and shown on stderr too if that is wanted."""

    def __init__(self, shown):
        super().__init__()
        self.shown = shown

    def write(self, text):
        if self.shown:
            sys.__stderr__.write(text)
        return super().write(text)


class _Log(logging.Handler):
    def emit(self, record):
        warn(record.getMessage())


def _shortened(report):
    if len(report) <= LONGEST:
        return report
    ends = report[:LONGEST * 2 // 3], report[-LONGEST // 3:]
    lost = report.count("\n") - ends[0].count("\n") - ends[1].count("\n")
    return f"{ends[0]}\n.. {lost} lines left out; they are printed without --json ..\n{ends[1]}"


def _reason(e):
    """An exception in words."""
    if isinstance(e, Mistakes):
        return e.found
    if isinstance(e, KeyError):
        return [{"where": "", "message": f"{e.args[0]!r} is missing"}]
    where = ""
    if isinstance(e, OSError) and e.filename:
        return [{"where": str(e.filename), "message": e.strerror or str(e)}]
    if not isinstance(e, (ValueError, OSError)):             # not foreseen
        last = traceback.extract_tb(e.__traceback__)[-1]
        where = f"{Path(last.filename).name}, line {last.lineno}"
    return [{"where": where, "message": f"{type(e).__name__}: {e}" if where else str(e)}]


def run(command, argv, shown=False):
    """Run `command(argv)`, which returns an exit code, and print the answer; returns the code."""
    global _facts, _written, _listening
    if not _listening:
        sys.addaudithook(_listen)
        _listening = True
    _facts, _written, errors, code = {"warnings": []}, [], [], 2
    out, err, start = _Copy(shown), _Copy(shown), time.time()
    log = _Log(logging.WARNING)
    logging.getLogger().addHandler(log)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("default")
            try:
                code = command(argv)
            except SystemExit as e:                          # of argparse
                code = e.code if isinstance(e.code, int) else 2
                if code:
                    said = err.getvalue().strip().splitlines()
                    errors = [{"where": "command line", "message": re.sub(
                        r"^aperiodic( \S+)?: error: ", "", said[-1]) if said else str(e)}]
            except KeyboardInterrupt:
                errors = [{"where": "", "message": "interrupted"}]
            except Exception as e:                           # every failure is an answer
                errors = _reason(e)
        facts = _facts
        warned = facts.pop("warnings") + [
            str(w.message) for w in seen if not issubclass(w.category, (
                DeprecationWarning, PendingDeprecationWarning, ResourceWarning, ImportWarning))]
        files = _files(out.getvalue())
    finally:
        logging.getLogger().removeHandler(log)
        _facts = _written = None
    code = code or 0
    unconverged = facts.get("converged") is False or "NOT CONVERGED" in out.getvalue()
    status = ("completed" if not code else "error" if code != 1 or errors else
              "not converged" if unconverged else "no result")
    print(text({
        "program": f"aperiodic {__version__}",
        "command": " ".join(argv), "status": status, "exit_code": code,
        "seconds": round(time.time() - start, 2), "errors": errors,
        "warnings": list(dict.fromkeys(warned)), "data": facts, "files": files,
        "report": _shortened(out.getvalue())}))
    return code
