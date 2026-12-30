"""The graphical interface: a page in the browser, served by this computer to itself alone.

The page shows and edits one project file, and runs the same commands as the command line, each in
a process of its own. The server listens only on this computer, and answers only requests that
carry the key it was started with; so other pages open in the browser cannot use it.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import secrets
import shlex
import socketserver
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yaml

from . import area, cake, compare, detectorview, model, views
from .project import PowderProject, Project, dump

PAGE = Path(__file__).with_name("gui.html")
MANUAL = Path(__file__).with_name("manual.html")
SHOWN = {".png", ".cif", ".txt", ".yaml", ".xsf", ".ccp4", ".mcif"}
IMAGES = (".tif", ".tiff", ".edf", ".cbf", ".h5", ".hdf5", ".nxs", ".img", ".sfrm", ".gz", ".zip",
          ".poni", ".imctrl")
IMAGE = re.compile(r"\.(tiff?|cbf(\.(gz|bz2))?|h5|nxs|img|sfrm|rodhypix|rod_img|mar\d+|ge\d*)$")
EVERYTHING = frozenset()             # with `among` false: files of every kind
OTHERS = {".yml", ".py", ".md", ".hkl", ".fcf", ".ins", ".res", ".pdf", ".svg", ".html", ".json",
          ".npz", ".npy"}              # that hold no patterns
MOST_CURVES = 500                    # beside each other
LONGEST = 64 * 1024 * 1024           # bytes in a request
LIMIT = 2_000_000                    # characters of output that are kept
NOT_HERE = ("gui", "init", "keys", "commands", "manual", "guide", "mcp")   # for the command line


def commands(parser, without=NOT_HERE):
    """What a form needs to know of every command of an argument parser."""
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    text = {a.dest: a.help for a in sub._choices_actions}
    out = {}
    for name, p in sub.choices.items():
        if name in without:
            continue
        fields = []
        for a in p._actions:
            if isinstance(a, argparse._HelpAction) or a.dest == "json":
                continue
            fields.append({
                "name": a.dest, "option": a.option_strings[-1] if a.option_strings else None,
                "flag": a.nargs == 0, "many": a.nargs in ("+", "*") or isinstance(a.nargs, int)
                and a.nargs > 0, "repeat": isinstance(a, argparse._AppendAction),
                "required": a.required, "help": a.help or "",
                "choices": list(a.choices) if a.choices else None,
                "default": a.default if isinstance(a.default, (int, float, str)) else None,
                "hint": " ".join(a.metavar) if isinstance(a.metavar, tuple) else a.metavar or ""})
        out[name] = {"help": text.get(name) or "", "fields": fields}
    return out


def arguments(known, command, values):
    """The command line of a filled-in form."""
    if command not in known:
        raise ValueError(f"no command '{command}'")
    fields = known[command]["fields"]
    unknown = set(values) - {f["name"] for f in fields}
    if unknown:
        raise ValueError(f"{command}: no field '{min(unknown)}'")
    out, last = [command], []
    for f in fields:
        value = values.get(f["name"])
        if f["flag"]:
            out += [f["option"]] if value else []
            continue
        value = str(value if value is not None else "").strip()
        if not value:
            if f["required"]:
                raise ValueError(f"{command}: '{f['option'] or f['name']}' is needed")
        elif f["option"] is None:
            if value.startswith("-"):
                raise ValueError(f"'{value}': a name cannot start with '-'")
            last.append(value)
        elif f["many"]:
            for line in value.splitlines() if f["repeat"] else [value]:
                if line.strip():
                    out += [f["option"], *shlex.split(line)]
        else:
            out.append(f"{f['option']}={value}")
    # the names go first, or an option that takes several values would swallow them
    return out[:1] + last + out[1:]


class Job:
    """A command, running in a process of its own."""

    def __init__(self, argv, folder):
        self.argv, self.folder = argv, folder
        self.output, self.started, self.stopped = "", time.time(), False
        self.before = files(folder)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
               "PYTHONPATH": os.pathsep.join(filter(None, (
                   str(Path(__file__).parent.parent), os.environ.get("PYTHONPATH"))))}
        self.process = subprocess.Popen(
            [*PROGRAM, *argv], cwd=folder, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace")
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            if len(self.output) < LIMIT:
                self.output += line
        self.process.stdout.close()
        self.process.wait()

    @property
    def running(self):
        return self.reader.is_alive()

    def stop(self):
        if self.running:
            self.stopped = True
            self.process.terminate()

    def state(self, start=0):
        running = self.running               # before the output, so that none is missed
        out = {"command": shlex.join(["aperiodic", *self.argv]), "running": running,
               "text": self.output[start:], "end": len(self.output),
               "seconds": round(time.time() - self.started, 1), "stopped": self.stopped}
        if not running:
            now = files(self.folder)
            out["code"] = self.process.returncode
            out["files"] = sorted(n for n, when in now.items() if self.before.get(n) != when)
        return out


def files(folder, kinds=SHOWN, among=True):
    """{name relative to the folder: time of the last change} of the files of these kinds, by
    default those that the page can show, or of all but these."""
    out = {}
    for base, folders, names in os.walk(folder):
        here = Path(base).relative_to(folder)
        folders[:] = sorted(f for f in folders if not f.startswith((".", "__")))
        if len(here.parts) >= 2:
            folders.clear()
        for name in sorted(names):
            if (Path(name).suffix.lower() in kinds) == among and not name.startswith("."):
                try:
                    out[(here / name).as_posix()] = (Path(base) / name).stat().st_mtime_ns
                except OSError:
                    continue
        if len(out) > 5000:
            break
    return out


def is_project(path, signs=("cell:", "phases:", "patterns:")):
    """Whether a YAML file looks like a project, from its first lines."""
    try:
        with open(path, encoding="utf-8") as fh:
            head = fh.read(20000)
    except (OSError, UnicodeDecodeError):
        return False
    return any(line.startswith(signs) for line in head.splitlines())


class Desk:
    """What the page can ask for. Every public method answers one request."""

    def __init__(self, folder, project=None, parser=None):
        self.folder = Path(folder).resolve()
        self.start = project
        self.commands = commands(parser) if parser else {}
        self.job = None
        self.end = None                      # what ends the program, if the window may
        self.curves = {}                     # what `together` has read
        self.pictures = {}                   # the last images that `image` has read
        self.used = None, None               # and which pixels its masks leave
        self.undone = {}                     # the earlier texts of every file changed here
        self.lock = threading.Lock()

    def path(self, name, kind=None):
        """A file inside the folder; nothing outside it can be reached."""
        path = (self.folder / str(name)).resolve()
        if not path.is_relative_to(self.folder):
            raise ValueError(f"{name} is outside {self.folder}")
        if kind and path.suffix.lower() not in kind:
            raise ValueError(f"{name}: not a file of the kind {', '.join(sorted(kind))}")
        return path

    def _project(self, name):
        return self.path(name, {".yaml", ".yml"})

    def _write(self, path, text):
        """Keep what was there, for `undo`; write beside it and then replace it."""
        if path.exists():
            self.undone.setdefault(path, []).append(path.read_text(encoding="utf-8"))
        else:
            self.undone.setdefault(path, []).append(None)
        self._replace(path, text)

    @staticmethod
    def _replace(path, text):
        beside = path.with_name(f".{path.name}.new")
        beside.write_text(text, encoding="utf-8")
        os.replace(beside, path)

    # Requests -------------------------------------------------------------------------
    def begin(self):
        return {"folder": str(self.folder), "project": self.start, "commands": self.commands,
                "may_quit": self.end is not None,
                **self.list()}

    def quit(self):
        """End the program, if it was not started from a terminal."""
        if self.end is None:
            raise ValueError("end it with Ctrl-C where it was started")
        threading.Timer(0.3, self.end).start()       # once this is answered
        return {}

    def list(self):
        return {"projects": [n for n in files(self.folder)
                             if n.endswith(".yaml") and is_project(self.folder / n)]}

    def open(self, project):
        path = self._project(project)
        text = path.read_text(encoding="utf-8")
        out = {"name": project, "text": text, "undo": len(self.undone.get(path, ()))}
        try:
            return {**out, **views.overview(path)}
        except (ValueError, OSError, KeyError, TypeError, AttributeError, yaml.YAMLError) as e:
            return {**out, "problem": _reason(e), "title": "", "structures": [], "parameters": [],
                    "fit": None, "powder": False, "dynamical": False}

    def fit(self, project):
        p = Project.load(self._project(project))
        if isinstance(p, PowderProject) and not p.phases:
            return views.single_lines(p)
        return views.fit(p, views.refinement_of(p))

    def scene(self, project, structure=None, t=0.0, cells=(1, 1, 1), complete=True):
        found = views.structures(Project.load(self._project(project)))
        if not found:
            raise ValueError("there are no atoms to draw")
        st = found.get(structure) or next(iter(found.values()))
        return views.Scene(st, t, cells, complete).drawing()

    def frames(self, project, structure=None, number=50, cells=(1, 1, 1), complete=True):
        """The drawings of one period of t."""
        return [self.scene(project, structure, k / number, cells, complete)
                for k in range(min(int(number), 200))]

    def save(self, project, text, before=None):
        """Write the text of a project. `before` is what the page thinks is in the file."""
        path = self._project(project)
        if before is not None and path.exists() and path.read_text(encoding="utf-8") != before:
            raise ValueError(f"{project} was changed by something else since it was opened here: "
                             "open it again")
        if before is None and path.exists():
            raise ValueError(f"{project} exists already")
        if not isinstance(yaml.safe_load(text), dict):
            raise ValueError("this is not a project: it needs lines such as 'cell: [...]'")
        self._write(path, text)
        return self.open(project)

    def edit(self, project, values=None, hold=(), release=(), before=None):
        """Change values, or hold and release parameters. The notes at the top of the file stay;
        comments further down are lost."""
        path = self._project(project)
        text = path.read_text(encoding="utf-8")
        if before is not None and text != before:
            raise ValueError(f"{project} was changed by something else since it was opened here: "
                             "open it again")
        p = Project.load(path)
        r = views.refinement_of(p)
        if r is None:
            raise ValueError("the project has no data; change its text instead")
        doc = views.edited(p, r, values, hold, release)
        (PowderProject if "phases" in doc else Project)(doc, p.folder)      # is it still sound?
        self._write_doc(path, doc, text)
        return self.open(project)

    def omit(self, project, hkl, back=False, name=None, before=None):
        """Leave a reflection out of the refinement, or take it back."""
        path = self._project(project)
        text = path.read_text(encoding="utf-8")
        if before is not None and text != before:
            raise ValueError(f"{project} was changed by something else since it was opened here: "
                             "open it again")
        doc = views.omitting(Project.load(path), hkl, back, name)
        Project(doc, path.parent).reflections()          # is it still sound?
        self._write_doc(path, doc, text)
        return self.open(project)

    def mark(self, project, number, before=None, **changes):
        """Set with the mouse what of a pattern is used, its background points or its lines."""
        path = self._project(project)
        text = path.read_text(encoding="utf-8")
        if before is not None and text != before:
            raise ValueError(f"{project} was changed by something else since it was opened here: "
                             "open it again")
        p = Project.load(path)
        if not isinstance(p, PowderProject):
            raise ValueError("this needs a powder project")
        self._write_doc(path, views.marked(p, number, **changes), text)
        return self.open(project)

    def measured(self):
        """The powder projects and the files that may hold patterns."""
        found = []
        for name in files(self.folder, SHOWN - {".txt"} | OTHERS, False):
            if not name.endswith(tuple(IMAGES)):
                found.append(name)
        projects = [n for n in files(self.folder) if n.endswith(".yaml")
                    and is_project(self.folder / n, ("patterns:",))]
        return {"projects": sorted(projects, key=compare.natural),
                "files": sorted(found, key=compare.natural)[:2000]}

    def together(self, names, what="observed", axis="own", wavelength=None, limits=None):
        """Many patterns on the same points, for a drawing of all of them."""
        if not names:
            raise ValueError("choose what to show")
        found = []
        for name in names[:MOST_CURVES]:
            path = self.path(name)
            key = path, path.stat().st_mtime_ns, what, axis, wavelength
            if key not in self.curves:
                self.curves[key] = compare.curves(path, what, axis, wavelength)
            found += self.curves[key]
        while len(self.curves) > MOST_CURVES:
            del self.curves[next(iter(self.curves))]
        labels = sorted({label for *_, label in found} - {"as measured"}) or ["as measured"]
        if len(labels) > 1:
            raise ValueError(f"these have different axes ({', '.join(labels)}): show them over "
                             "d or Q")
        grid, rows = compare.beside([(x, y) for _, x, y, _ in found], limits)
        return {"names": [name for name, *_ in found], "x": views._numbers(grid, 7),
                "rows": [views._numbers(row, 5) for row in rows],
                "across": labels[0],
                "left_out": max(0, len(names) - MOST_CURVES)}

    def correlations(self, project):
        p = Project.load(self._project(project))
        r = views.refinement_of(p) if not isinstance(p, PowderProject) or p.phases else None
        if r is None:
            raise ValueError("there is nothing to refine")
        names, matrix, undetermined = compare.correlations(r)
        return {"names": names, "matrix": [views._numbers(row, 3) for row in matrix],
                "undetermined": undetermined,
                "strongest": compare.strongest(names, matrix)}

    def images(self):
        """The images of area detectors in the folder, and the files that describe one."""
        names = files(self.folder, EVERYTHING, False)
        described = [n for n in names if n.endswith((".poni", ".imctrl"))
                     or n.endswith(".yaml") and is_project(self.folder / n, ("detector:",))]
        return {"images": sorted((n for n in names if IMAGE.search(n.lower())),
                                 key=compare.natural)[:2000],
                "detectors": sorted(described, key=compare.natural),
                "samples": list(area.STANDARDS)}

    def _image(self, name, pixel, turned, detector=None):
        path = self.path(name)
        if not pixel and detector:
            pixel = list(cake.read_detector(self.path(detector))[0].pixel)
        key = path, path.stat().st_mtime_ns, str(pixel), turned
        if key not in self.pictures:
            while len(self.pictures) > 1:                # they are large
                del self.pictures[next(iter(self.pictures))]
            try:
                self.pictures[key] = area.read(path, pixel, turned)
            except ValueError as e:
                raise ValueError(str(e).replace("give --pixel (mm)", "write it beside 'pixel'")
                                 .replace(str(path), path.name)) from None
        return key, self.pictures[key]

    def _detector(self, image, detector, wavelength, distance, centre):
        """The detector of a file, or as far as it is known, and the masks of the file."""
        if detector:
            return cake.read_detector(self.path(detector), image)
        x, y = centre or (None, None)
        return area.start_of(image, wavelength, distance, x, y)[0], []

    def image(self, name, detector=None, box=None, pixel=None, turned=None, wavelength=None,
              distance=None, centre=None, masks=()):
        """An image or a part of it, with what the masks leave out."""
        key, image = self._image(name, pixel, turned, detector)
        d, given = self._detector(image, detector, wavelength, distance, centre)
        base = self.path(detector).parent if detector else self.folder
        more = detectorview.checked(masks)
        angular = {"ring", "arc", "sector", "outliers"}
        if not d.distance and any(angular & set(m) for m in more):
            raise ValueError("this mask needs a detector, or the distance")
        about = key, repr(d), repr(given), repr(more)
        if self.used[0] != about:
            use = cake.pixels_in_use(image, d, given, base)
            if more:
                use &= cake.pixels_in_use(image, d, more, self.folder)
            self.used = about, use
        use = self.used[1]
        return {"picture": detectorview.picture(image, use, d.pixel, box),
                "whole": [n * p for n, p in zip(d.size, d.pixel)], "pixel": list(d.pixel),
                "known": {k: float(v) for k, v in image.known.items() if v},
                "detector": detectorview.geometry(d), "masks": given,
                "writable": bool(detector) and detector.endswith(".yaml"),
                "part": float(use.mean())}

    def rings(self, name, sample, shortest=0.7, detector=None, cell=None, group=None, pixel=None,
              turned=None, wavelength=None, distance=None, centre=None):
        """The rings of a standard, or of a cell, on an image."""
        if not float(shortest) > 0:
            raise ValueError("the shortest d is above zero")
        if not sample:
            from .area_commands import _cell
            sample = _cell([float(v) for v in cell or ()]), group or "P 1"
        elif sample not in area.STANDARDS:
            raise ValueError(f"no standard '{sample}'")
        _, image = self._image(name, pixel, turned, detector)
        d, _ = self._detector(image, detector, wavelength, distance, centre)
        return {"rings": detectorview.rings(d, sample, float(shortest))}

    def mask(self, detector, masks, before):
        """Write the masks of a detector's file. `before` are those that the page knew."""
        path = self._project(detector)
        text = path.read_text(encoding="utf-8")
        if (yaml.safe_load(text).get("masks") or []) != before:
            raise ValueError(f"{detector} was changed by something else: choose it again")
        self._write(path, detectorview.with_masks(text, detectorview.checked(masks)))
        return {}

    def _write_doc(self, path, doc, text=""):
        """Write a project; the notes at the top of `text`, what the file was, stay."""
        notes = []
        for line in text.splitlines(keepends=True):
            if not line.startswith("#"):
                break
            notes.append(line)
        beside = path.with_name(f".{path.name}.edit")
        try:
            dump(doc, beside)
            self._write(path, "".join(notes) + beside.read_text(encoding="utf-8"))
        finally:
            beside.unlink(missing_ok=True)

    def model(self, project=None, powder=False):
        """The forms of a project, or empty ones."""
        found = model.form(Project.load(self._project(project))) if project else \
            model.blank(powder)
        return {**found, "files": self._data_files(project)}

    def _data_files(self, project):
        """What may be measured data, named as a project in the same folder would name it."""
        base = self._project(project).parent if project else self.folder
        found = []
        for path in sorted(base.iterdir()):
            if path.is_file() and not path.name.startswith(".") and \
                    path.suffix.lower() not in SHOWN - {".txt"} | {".yml", ".py", ".md"}:
                found.append(path.name)
        return found[:500]

    def build(self, project, form, before=None):
        """Make what the forms say of a project, or a new one if `before` is not given."""
        path = self._project(project)
        if before is None:
            if path.exists():
                raise ValueError(f"{project} exists already")
            if not path.parent.is_dir():
                raise ValueError(f"there is no folder {path.parent.relative_to(self.folder)}")
            self._write_doc(path, model.read(form, None, path.parent))
            return self.open(project)
        text = path.read_text(encoding="utf-8")
        if text != before:
            raise ValueError(f"{project} was changed by something else since it was opened here: "
                             "open it again")
        p = Project.load(path)
        self._write_doc(path, model.read(form, p.doc, p.folder), text)
        return self.open(project)

    def grow(self, symmetry, q):
        return model.grow(symmetry, q)

    def undo(self, project):
        path = self._project(project)
        if not self.undone.get(path):
            raise ValueError("nothing to undo")
        text = self.undone[path].pop()
        if text is None:
            raise ValueError(f"{project} was made here; delete it yourself if it is not wanted")
        self._replace(path, text)
        return self.open(project)

    def run(self, command, values):
        with self.lock:
            if self.job and self.job.running:
                raise ValueError("another command is still running")
            self.job = Job(arguments(self.commands, command, values), self.folder)
        return self.job.state()

    def follow(self, start=0):
        return self.job.state(int(start)) if self.job else {"running": False, "text": "",
                                                            "command": "", "end": 0, "files": []}

    def stop(self):
        if self.job:
            self.job.stop()
        return {}

    def close(self):
        self.stop()


REQUESTS = ("begin", "list", "open", "fit", "scene", "frames", "save", "edit", "omit", "mark", "undo",
            "run", "follow", "stop", "model", "build", "grow", "measured", "together",
            "correlations", "images", "image", "rings", "mask", "quit")


# in a stand-alone program there is no Python to ask for a module
PROGRAM = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "aperiodic"]


def _reason(e):
    if isinstance(e, KeyError):
        return f"{e.args[0]!r} is missing"
    return str(e) or type(e).__name__


class Local(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # without the name of the computer that http.server asks for: that takes a Mac many seconds
        # where no name server knows it
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def server(desk, port=0, key=None):
    key = key or secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _answer(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; img-src 'self' data:; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _refused(self, given):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host in ("127.0.0.1", "localhost") and secrets.compare_digest(
                    given.encode(), key.encode()):
                return False
            self.close_connection = True
            self._answer({"error": "open the address that `aperiodic gui` printed"}, code=403)
            return True

        def do_GET(self):
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if self._refused(query.get("key", "")):
                return
            if url.path == "/":
                self._answer(PAGE.read_bytes(), "text/html; charset=utf-8")
                return
            if url.path == "/manual":
                self._answer(MANUAL.read_bytes(), "text/html; charset=utf-8")
                return
            try:
                if url.path != "/file":
                    raise ValueError("no such page")
                path = desk.path(query.get("name", ""), SHOWN)
                kind = mimetypes.guess_type(path.name)[0] if path.suffix == ".png" \
                    else "text/plain; charset=utf-8"
                self._answer(path.read_bytes(), kind)
            except (ValueError, OSError) as e:
                self._answer({"error": _reason(e)}, code=404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if self._refused(self.headers.get("X-Key") or ""):
                return
            name = self.path.removeprefix("/api/")
            if size > LONGEST or name not in REQUESTS:
                self.close_connection = True
                self._answer({"error": "no such request"}, code=404)
                return
            try:
                given = json.loads(self.rfile.read(size) or b"{}")
                self._answer(getattr(desk, name)(**given))
            except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as e:
                self._answer({"error": _reason(e)}, code=400)
            except Exception as e:                # a fault of the program: say so, keep serving
                self._answer({"error": f"{type(e).__name__}: {e}"}, code=500)

    s = Local(("127.0.0.1", port), Handler)
    s.address = f"http://127.0.0.1:{s.server_address[1]}/?key={key}"
    return s


def main(target, parser, port=0, browser=True, may_quit=False):
    path = Path(target).resolve()
    if not path.exists():
        raise ValueError(f"{target} does not exist")
    folder, project = (path, None) if path.is_dir() else (path.parent, path.name)
    desk = Desk(folder, project, parser)
    s = server(desk, port)
    if may_quit:
        desk.end = s.shutdown
    print(f"Aperiodic is open at {s.address}\nin the folder {folder}. Ctrl-C ends it.", flush=True)
    if browser:
        webbrowser.open(s.address)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        desk.close()
        s.server_close()
    return 0
