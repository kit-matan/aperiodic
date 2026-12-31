"""The manual as text, for the terminal and for programs that read instead of looking.

It is read from the page that the window shows, the one form of the manual that is shipped. The
tables of keys in it are the list of what a project file may hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
import re

PAGE = Path(__file__).with_name("manual.html")
LONGEST = 60000                          # characters of sections that are printed together


@dataclass
class Section:
    level: int
    title: str
    parents: tuple = ()
    text: str = ""
    tables: list = field(default_factory=list)       # [[cells of a row]], the head first

    @property
    def path(self):
        return " > ".join((*self.parents, self.title))


class _Reader(HTMLParser):
    """Into sections of Markdown; it knows what tools/manual.py writes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections, self.out, self.inside = [], [], False
        self.lists, self.cells, self.table, self.pre, self.href = [], None, None, False, []

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.inside = True
        if not self.inside:
            return
        if re.fullmatch("h[1-6]", tag):
            self._close()
            self.heading = []
        elif tag in ("p", "li", "pre", "table") and self.table is None:
            self._mark("" if tag == "li" or self.lists and tag == "p" else "\n")
        if tag in ("ul", "ol"):
            self.lists.append(0 if tag == "ol" else None)
        elif tag == "li":
            if self.lists[-1] is not None:
                self.lists[-1] += 1
            sign = "-" if self.lists[-1] is None else f"{self.lists[-1]}."
            self._mark("\n" + "  " * (len(self.lists) - 1) + sign + " ")
        elif tag == "pre":
            self.pre = True
            self._mark("\n```\n")
        elif tag == "code" and not self.pre:
            self._mark("`")
        elif tag in ("em", "strong"):
            self._mark("*" if tag == "em" else "**")
        elif tag == "table":
            self.table = []
        elif tag == "tr":
            self.table.append([])
        elif tag in ("td", "th"):
            self.cells = []

    def handle_endtag(self, tag):
        if tag == "main":
            self._close()
            self.inside = False
        if not self.inside:
            return
        if re.fullmatch("h[1-6]", tag):
            level, title = int(tag[1]), " ".join("".join(self.heading).split())
            above = [s for s in self.sections if s.level < level]
            up = []
            for s in reversed(above):
                if s.level > 1 and (not up or s.level < up[-1].level):
                    up.append(s)
            self.sections.append(Section(level, title, tuple(s.title for s in reversed(up))))
            self.heading = None
        elif tag in ("ul", "ol"):
            self.lists.pop()
            self._mark("\n")
        elif tag == "p" and self.table is None:
            self._mark("\n")
        elif tag == "pre":
            self.pre = False
            self._mark("```\n")
        elif tag == "code" and not self.pre:
            self._mark("`")
        elif tag in ("em", "strong"):
            self._mark("*" if tag == "em" else "**")
        elif tag in ("td", "th"):
            self.table[-1].append(" ".join("".join(self.cells).split()))
            self.cells = None
        elif tag == "table":
            rows, self.table = self.table, None
            self.sections[-1].tables.append(rows)
            lines = ["| " + " | ".join(r) + " |" for r in rows]
            lines.insert(1, "|" + "---|" * len(rows[0]))
            self._mark("\n".join(lines) + "\n")

    heading = None

    def _mark(self, text):
        if self.heading is not None:
            return
        (self.out if self.cells is None else self.cells).append(text)

    def handle_data(self, data):
        if not self.inside:
            return
        if self.heading is not None:
            self.heading.append(data)
        elif self.cells is not None:
            self.cells.append(data)
        elif self.table is None and (self.pre or data.strip() or self.out[-1:] != ["\n"]):
            self.out.append(data if self.pre else re.sub(r"\s+", " ", data))

    def _close(self):
        text = "".join(self.out)
        self.out = []
        if self.sections:
            text = re.sub(r"\n +(?=\n)|(?<=\S) +(?=\n)", lambda m: m[0].strip(" "), text)
            self.sections[-1].text = re.sub(r"\n{3,}", "\n\n", text).strip()


@cache
def sections():
    reader = _Reader()
    reader.feed(PAGE.read_text(encoding="utf-8"))
    return reader.sections


def contents():
    """The titles as a list."""
    return "\n".join("  " * (s.level - 2) + s.title for s in sections() if s.level > 1)


def _words(text):
    return re.findall(r"[\w'^*./-]+", text.lower())


def look_up(words):
    """The sections with this title, then the others that have all of the words, the best first."""
    asked = " ".join(words).lower().strip()
    exact = [s for s in sections() if s.level > 1 and s.title.lower() == asked]
    out = []
    if exact:                            # with what stands below it, unless that is a chapter
        for s in exact:
            k = sections().index(s)
            out.append(s)
            for below in sections()[k + 1:]:
                if below.level <= s.level:
                    break
                out.append(below)
    wanted, scored = _words(asked), []
    for s in sections():
        title, text = s.path.lower(), s.text.lower()
        if s.level > 1 and all(w in title or w in text for w in wanted):
            scored.append((sum(20 * (w in s.title.lower()) + 5 * (w in title)
                               + min(text.count(w), 5) for w in wanted), s))
    return out + [s for _, s in sorted(scored, key=lambda v: -v[0])
                  if not any(s is one for one in out)]


def printed(found, longest=LONGEST):
    """Sections as text, as many as fit; the titles of the others."""
    out, rest, size = [], [], 0
    for s in found:
        piece = f"## {s.path}\n\n{s.text}\n"
        if out and size + len(piece) > longest:
            rest.append(s.path)
            continue
        out.append(piece)
        size += len(piece)
    if rest:
        out.append("There is more in: " + "; ".join(rest))
    return "\n".join(out)


# Keys -------------------------------------------------------------------------------------
# {what a block is called: the section of the manual, the head of its table}
BLOCKS = {
    "crystal": ("A single crystal", "key"),
    "atom": ("Atoms", "key"),
    "data": ("Data of a single crystal", "key"),
    "refine": ("Settings of the refinement", "key"),
    "parameters": ("The names of parameters", "name"),
    "phase": ("The keys of a powder project", "key of a phase"),
    "pattern": ("The keys of a powder project", "key of a pattern"),
    "phase in a pattern": ("The keys of a powder project", "key of a phase in a pattern"),
}


def keys():
    """{block: [(key or keys, meaning)]} of a project file."""
    out = {}
    for block, (title, head) in BLOCKS.items():
        s = next(s for s in sections() if s.title == title)
        rows = next(t for t in s.tables if t[0][0] == head)
        out[block] = [tuple(r) for r in rows[1:]]
    return out


def names_in(cell):
    """The keys that the first column of a row names."""
    return [n for text in re.findall(r"`([^`]*)`", cell) for n in text.split()]
