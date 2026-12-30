"""Bring the manual up to date: python tools/manual.py [--check]

The list of commands in docs/manual.md is written from the program itself, and the whole is made
into aperiodic/manual.html, which the window shows. With --check nothing is written; the exit
code says whether anything would change. Needs the package markdown.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import markdown

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aperiodic.__main__ import parser  # noqa: E402

SOURCE, PAGE = ROOT / "docs" / "manual.md", ROOT / "aperiodic" / "manual.html"
START, END = "<!-- commands -->\n", "<!-- end of commands -->"
STYLE = """
:root { color-scheme: light dark; --ink: #1d2126; --quiet: #5b646e; --line: #d9dde2;
  --back: #fff; --inset: #f4f5f7; --link: #1f5fbf }
@media (prefers-color-scheme: dark) { :root { --ink: #e4e7eb; --quiet: #9aa4af; --line: #3a4048;
  --back: #17191c; --inset: #22262b; --link: #7fb0ff } }
body { margin: 0; color: var(--ink); background: var(--back);
  font: 16px/1.55 system-ui, sans-serif }
nav { position: fixed; inset: 0 auto 0 0; width: 17rem; overflow: auto; padding: 1rem;
  box-sizing: border-box; border-right: 1px solid var(--line); font-size: .875rem }
nav ul { list-style: none; margin: 0; padding: 0 } nav ul ul { padding-left: .8rem }
nav a { display: block; padding: .15rem 0; color: inherit; text-decoration: none }
nav ul ul a { color: var(--quiet) } nav a:hover { color: var(--link) }
main { margin-left: 17rem; padding: 1.5rem 2rem 4rem; max-width: 52rem }
a { color: var(--link) } h1, h2, h3, h4 { line-height: 1.25; scroll-margin-top: 1rem }
h2 { margin-top: 3rem; border-top: 1px solid var(--line); padding-top: 1.5rem }
h3 { margin-top: 2rem }
code { font: .875em ui-monospace, Menlo, Consolas, monospace; background: var(--inset);
  padding: .1em .25em; border-radius: 3px; overflow-wrap: anywhere }
pre { background: var(--inset); padding: .8rem 1rem; overflow: auto; border-radius: 6px }
pre code { padding: 0; background: none; overflow-wrap: normal }
table { border-collapse: collapse; display: block; overflow: auto; margin: 1rem 0 }
th, td { border-bottom: 1px solid var(--line); padding: .35rem .8rem .35rem 0; text-align: left;
  vertical-align: top }
@media (max-width: 60rem) { nav { position: static; width: auto; border: 0;
  border-bottom: 1px solid var(--line) } main { margin: 0; padding: 1rem } }
"""


def cell(text):
    """Text for a table: one line, and no bar that would end the cell."""
    return " ".join(text.split()).replace("|", "\\|").replace("*", "\\*").replace("_", "\\_")


def commands():
    """Every command with its arguments, as Markdown."""
    sub = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    out = []
    for told in sub._choices_actions:
        out += [f"### {told.dest}", "", cell(told.help[0].upper() + told.help[1:]) + ".", "",
                "| argument | meaning |", "|---|---|"]
        p = sub.choices[told.dest]
        for a in p._actions:
            if isinstance(a, argparse._HelpAction) or a.dest == "json":
                continue
            value = "" if a.nargs == 0 or not a.option_strings else \
                " " + p._get_formatter()._format_args(a, a.dest.upper())
            names = [s + value for s in a.option_strings[-1:]] or [a.metavar or a.dest]
            names = a.option_strings[:-1] + names
            text = a.help or {"project": "the project file"}.get(a.dest, "")
            if a.choices and not a.option_strings:
                text += (": " if text else "") + ", ".join(map(str, a.choices))
            shown = ", ".join("`" + n.replace("|", "\\|") + "`" for n in names)
            out.append(f"| {shown} | {cell(text)} |")
        out.append("")
    return "\n".join(out)


def page(text):
    """The manual as one page of HTML that needs nothing else."""
    text = re.sub(r"!\[.*?\]\(.*?\)\n+", "", text)             # the page is in the window itself
    text = re.sub(r"\[([^]]+)\]\((?!http|#)[^)]+\)", r"\1", text)  # files that are not beside it
    made = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"],
                             extension_configs={"toc": {"toc_depth": "2-3"}})
    body = made.convert(text.replace("\n[TOC]\n", "\n"))
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>Aperiodic: the manual</title>\n<style>{STYLE}</style></head>\n"
            f"<body><nav>{made.toc}</nav>\n<main>{body}</main></body></html>\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args(argv).check
    old = SOURCE.read_text(encoding="utf-8")
    before, rest = old.split(START)
    new = before + START + "\n" + commands() + "\n" + END + rest.split(END)[1]
    html = page(new)
    same = new == old and PAGE.exists() and PAGE.read_text(encoding="utf-8") == html
    if not check:
        SOURCE.write_text(new, encoding="utf-8")
        PAGE.write_text(html, encoding="utf-8")
        print(f"wrote {SOURCE}, {PAGE}")
    elif not same:
        print("the manual is out of date: python tools/manual.py")
    return int(check and not same)


if __name__ == "__main__":
    sys.exit(main())
