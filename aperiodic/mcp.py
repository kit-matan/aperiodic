"""The program as a server of the Model Context Protocol, for AI apps on the same computer.

It speaks JSON-RPC 2.0 over standard input and output, one message a line, and needs nothing but
Python. An app starts it with `aperiodic mcp FOLDER`. It cannot name files outside the folder, and
the only files that it writes itself are projects; the commands write their results beside them.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import yaml

from . import __version__
from .gui import PROGRAM, files

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
WAIT = 45.0                              # seconds that a call waits for a command; apps give up at 60
MOST_JOBS = 4
LONGEST = 100_000                        # characters of a file in one answer
NOT_HERE = ("gui", "mcp")
TEXTS = {".yaml", ".yml", ".txt", ".cif", ".mcif", ".xy", ".xye", ".hkl", ".csv", ".json", ".md",
         ".ins", ".res", ".pcr", ".dat", ".gsa", ".fcf", ".instprm", ".prm", ".log"}
PICTURES = {".png": "image/png", ".jpg": "image/jpeg"}
INSTRUCTIONS = """Aperiodic refines crystal structures: ordinary, magnetic and modulated ones, \
from single crystals, powders, PDFs and detector images. Read `guide` first: it is short, and has the workflow \
and the rules that keep a refinement honest. Then: `run` with init, `check`, `run` with refine. \
Trust a fit only if its status is `completed`, and read its warnings even then."""


def _tool(name, about, reads=True, **fields):
    needed = [k for k, v in fields.items() if v.pop("needed", False)]
    return {"name": name, "description": about, "annotations": {
        "readOnlyHint": reads, "destructiveHint": False, "openWorldHint": False},
        "inputSchema": {"type": "object", "properties": fields, "required": needed,
                        "additionalProperties": False}}


def _text(about, **more):
    return {"type": "string", "description": about, **more}


TOOLS = [
    _tool("guide", "How to work with Aperiodic, in short: the workflow, the project file, how to "
          "judge a refinement. Read it before anything else."),
    _tool("manual", "Look something up in the manual. Without words: its table of contents.",
          words=_text("the title of a section, or words to look for")),
    _tool("keys", "What can be written into a project file, with the meanings. Never guess a key.",
          words=_text("words to look for, or a block: crystal, atom, data, refine, parameters, "
                      "phase, pattern, 'phase in a pattern'")),
    _tool("commands", "The commands of the program, or the arguments of one.",
          words=_text("the name of a command, or words that its description has")),
    _tool("check", "Load a project and report every mistake in it at once, or the model as "
          "built: contents of the cell, density, multiplicities, shortest distances, parameters. "
          "Compare it with the crystal that was meant.",
          project=_text("the project file, .yaml", needed=True)),
    _tool("run", "Run a command of Aperiodic, such as [\"refine\", \"job.yaml\", \"--plot\"]. "
          "The answer has its status, warnings, numbers with esds, and the files it wrote. One that takes "
          "longer than `wait` goes on, and the answer has the number of its job.", False,
          arguments={"type": "array", "items": {"type": "string"}, "minItems": 1,
                     "description": "the command and its arguments, each by itself", "needed": True},
          wait={"type": "number", "description": f"seconds to wait at most, {WAIT:g} if left out"}),
    _tool("job", "Wait for a command that is still running, or stop it.", False,
          number={"type": "integer", "description": "of the job", "needed": True},
          stop={"type": "boolean", "description": "end it now"},
          wait={"type": "number", "description": "seconds to wait at most"}),
    _tool("files", "The files in the folder, with their sizes."),
    _tool("read", "Read a text file of the folder, or look at a picture (.png) such as the one "
          "that `refine --plot` draws.",
          path=_text("the file", needed=True),
          first={"type": "integer", "description": "the first line, counted from 1"},
          lines={"type": "integer", "description": "how many lines"}),
    _tool("write", "Write a project file (.yaml) and check it. To change one that exists, give "
          "as `before` the text that is to be replaced, which must occur once in it, or replace "
          "all of it with `overwrite`.", False,
          path=_text("the project, .yaml", needed=True),
          text=_text("the new text", needed=True),
          before=_text("the piece of the present text that `text` replaces"),
          overwrite={"type": "boolean", "description": "replace the whole file"}),
]


class Refused(ValueError):
    """What the caller did wrong, in words for it."""


class Job:
    """A command in a process of its own; its answer is JSON."""

    def __init__(self, number, argv, folder):
        self.number, self.argv, self.started = number, argv, time.time()
        here = str(Path(__file__).parent.parent)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join(
            filter(None, (here, os.environ.get("PYTHONPATH"))))}
        self.process = subprocess.Popen(
            [*PROGRAM, *argv, "--json"], cwd=folder, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
        self.said = None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        self.said = self.process.communicate()

    def stop(self):
        if self.reader.is_alive():
            self.process.terminate()
            self.reader.join(5)
            if self.reader.is_alive():
                self.process.kill()

    def answer(self, wait):
        """(text, whether it failed)."""
        self.reader.join(max(0.0, wait))
        command = " ".join(self.argv)
        if self.reader.is_alive():
            return json.dumps({
                "status": "running", "job": self.number, "command": command,
                "seconds": round(time.time() - self.started, 1),
                "next": f"call `job` with number {self.number} to wait for it or to stop it"}), False
        out, err = self.said
        if out.lstrip().startswith("{"):
            return out.strip(), self.process.returncode not in (0, 1)
        return json.dumps({"status": "stopped" if self.process.returncode < 0 else "error",
                           "command": command, "exit_code": self.process.returncode,
                           "report": err.strip()[-2000:]}), True


class Server:
    def __init__(self, folder, out):
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            raise ValueError(f"there is no folder {self.folder}")
        self.out, self.lock = out, threading.Lock()
        self.jobs = {}

    # Files ----------------------------------------------------------------------------
    def path(self, name):
        path = (self.folder / str(name)).resolve()
        if not path.is_relative_to(self.folder):
            raise Refused(f"{name} is outside the folder of this server, {self.folder}")
        return path

    def _inside(self, argument):
        """Refuse an argument that names something outside the folder."""
        value = argument.split("=", 1)[1] if re.match("--?[a-z][a-z-]*=", argument) else argument
        if value.startswith(("/", "\\", "~")) or Path(value).is_absolute() \
                or ".." in re.split(r"[/\\]", value):
            self.path(value)

    # Tools ----------------------------------------------------------------------------
    def tool_files(self):
        from .gui import EVERYTHING
        found = files(self.folder, EVERYTHING, False)
        return "\n".join(f"{n}  {(self.folder / n).stat().st_size}" for n in sorted(found)) \
            or "the folder is empty"

    def tool_read(self, path, first=1, lines=None):
        name, path = path, self.path(path)
        if not path.is_file():
            raise Refused(f"there is no file {name}; `files` lists those that are there")
        kind = path.suffix.lower()
        if kind in PICTURES:
            return [{"type": "image", "mimeType": PICTURES[kind],
                     "data": base64.b64encode(path.read_bytes()).decode()}]
        if kind not in TEXTS:
            raise Refused(f"{name}: only text and pictures can be read here")
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
        part = text[max(first, 1) - 1:][:lines]
        shown = "\n".join(part)
        if len(shown) > LONGEST:
            shown = shown[:LONGEST].rsplit("\n", 1)[0]
        last = max(first, 1) + shown.count("\n")
        more = f"\n.. lines {max(first, 1)} to {last} of {len(text)}"
        return shown + (more if last < len(text) or first > 1 else "")

    def tool_write(self, path, text, before=None, overwrite=False):
        name, path = path, self.path(path)
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise Refused(f"{name}: only projects, .yaml, are written here")
        if path.exists():
            if before is not None:
                now = path.read_text(encoding="utf-8")
                if not before or now.count(before) != 1:
                    raise Refused(f"`before` occurs {now.count(before) if before else 0} times in "
                                  f"{name}, not once; read the file again")
                text = now.replace(before, text)
            elif not overwrite:
                raise Refused(f"{name} exists already: give `before`, or overwrite: true, or "
                              "another name")
        elif before is not None:
            raise Refused(f"there is no file {name}")
        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise Refused(f"not written, this is not YAML: {e}") from None
        if not isinstance(doc, dict):
            raise Refused("not written: a project has lines such as 'cell: [...]'")
        beside = path.with_name(f".{path.name}.new")
        beside.write_text(text, encoding="utf-8")
        os.replace(beside, path)
        return self.start(["check", str(path.relative_to(self.folder))], WAIT)

    def tool_check(self, project):
        self.path(project)
        return self.start(["check", project], WAIT)

    def _of_words(self, command, words):
        # a title may have any sign in it, so the words follow a --
        return self.start([command, "--", *words.split()] if words else [command], WAIT, True)

    def tool_guide(self):
        return self._of_words("guide", "")

    def tool_manual(self, words=""):
        return self._of_words("manual", words)

    def tool_keys(self, words=""):
        return self._of_words("keys", words)

    def tool_commands(self, words=""):
        return self._of_words("commands", words)

    def tool_run(self, arguments, wait=WAIT):
        if arguments[0] in NOT_HERE or arguments[0].startswith("-"):
            raise Refused(f"'{arguments[0]}' cannot be run here; `commands` lists what can")
        for a in arguments[1:]:
            self._inside(a)
        return self.start([a for a in arguments if a != "--json"], wait)

    def tool_job(self, number, stop=False, wait=WAIT):
        if number not in self.jobs:
            raise Refused(f"there is no job {number}")
        if stop:
            self.jobs[number].stop()
        return self.jobs[number].answer(wait)

    def start(self, argv, wait, plain=False):
        with self.lock:
            if sum(j.reader.is_alive() for j in self.jobs.values()) >= MOST_JOBS:
                raise Refused(f"{MOST_JOBS} commands are running; wait for one, or stop it")
            number = len(self.jobs) + 1
            job = self.jobs[number] = Job(number, argv, self.folder)
        text, failed = job.answer(wait)
        if plain and not failed:                     # a text to read, not numbers
            text = json.loads(text).get("report") or text
        return text, failed

    # Protocol -------------------------------------------------------------------------
    def call(self, name, given):
        tool = next((t for t in TOOLS if t["name"] == name), None)
        if tool is None:
            raise Refused(f"no tool '{name}'; there are {', '.join(t['name'] for t in TOOLS)}")
        _checked(tool["inputSchema"], given)
        return getattr(self, f"tool_{name}")(**given)

    def answer(self, message):
        """The result of a request."""
        method, params = message["method"], message.get("params") or {}
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
                    "capabilities": {"tools": {}}, "instructions": INSTRUCTIONS,
                    "serverInfo": {"name": "aperiodic", "version": __version__}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method != "tools/call":
            raise LookupError(method)
        try:
            found, failed = self.call(params.get("name"), params.get("arguments") or {}), False
            if isinstance(found, tuple):
                found, failed = found
        except (ValueError, OSError) as e:
            found, failed = str(e), True
        return {"content": found if isinstance(found, list) else [{"type": "text", "text": found}],
                "isError": failed}

    def handle(self, message):
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            if isinstance(message, dict) and ("result" in message or "error" in message):
                return                               # an answer to nothing that was asked
            self.send({"id": None, "error": {"code": -32600, "message": "not a request"}})
            return
        if "id" not in message:                      # a notification
            return
        try:
            self.send({"id": message["id"], "result": self.answer(message)})
        except LookupError as e:
            self.send({"id": message["id"], "error": {"code": -32601,
                                                      "message": f"no method {e}"}})
        except Exception as e:                       # the caller must hear of it
            self.send({"id": message["id"], "error": {
                "code": -32603, "message": f"{type(e).__name__}: {e}"}})

    def send(self, message):
        line = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False)
        with self.lock:
            self.out.write(line + "\n")
            self.out.flush()

    def close(self):
        for job in self.jobs.values():
            job.stop()


KINDS = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list}


def _checked(schema, given):
    """Refuse arguments that a tool does not have, that are missing, or of the wrong kind."""
    known = schema["properties"]
    for name in schema["required"]:
        if name not in given:
            raise Refused(f"'{name}' is needed")
    for name, value in given.items():
        if name not in known:
            raise Refused(f"no argument '{name}'; there are {', '.join(known) or 'none'}")
        kind = known[name]["type"]
        if not isinstance(value, KINDS[kind]) or isinstance(value, bool) != (kind == "boolean"):
            raise Refused(f"'{name}' has to be of the type {kind}")
        if kind == "array" and not (value and all(isinstance(v, str) for v in value)):
            raise Refused(f"'{name}' is a list of texts, and not empty")


def serve(folder, lines=None, out=None):
    """Answer until the input ends. Long commands do not keep others waiting."""
    lines = lines or sys.stdin.buffer
    out = out or open(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    server, threads = Server(folder, out), []
    print(f"aperiodic {__version__}: serving {server.folder}", file=sys.stderr)
    try:
        for line in lines:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except ValueError:
                server.send({"id": None, "error": {"code": -32700, "message": "this is not JSON"}})
                continue
            t = threading.Thread(target=server.handle, args=(message,), daemon=True)
            t.start()
            threads = [x for x in threads if x.is_alive()] + [t]
        for t in threads:                            # what was asked before the end
            t.join(WAIT + 5)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0
