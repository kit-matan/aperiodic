# Aperiodic: rules for AI agents

Aperiodic refines crystal structures. **To use it, read [`aperiodic/guide.md`](aperiodic/guide.md)** (also `aperiodic guide`): the
workflow, the project file, how to judge a refinement. The rest of this page is for changing the program.

| you need | read |
|---|---|
| to refine something | `aperiodic/guide.md`, then `aperiodic keys` and `aperiodic manual <words>` |
| what works; how it was checked, and the limits | `docs/features.md`; `docs/checks.md` |
| which file does what | `docs/layout.md` |
| every setting and command | `docs/manual.md` |

## Changing the program

```bash
pip install -e ".[gui,test]"
export OMP_NUM_THREADS=1            # threads of BLAS make small matrices many times slower
pytest tests/test_powder.py         # the tests of what you changed; `pytest` runs all, about half an hour on one core
python tools/manual.py              # after every change of a command, an option or docs/manual.md
```

- **Every result needs a check that is independent of this program**: a published value, an identity, a brute-force
  sum, or another program. Never a number that this program gave before.
- **Physics from the literature only.** Do not read or copy the source of Jana, FullProf, GSAS-II or DIFFaX, or the tables of the
  Bilbao server. The program sends nothing over the internet.
- **Keep other people's data out of the repository**: measured data, tutorials and files of other programs, unless the licence allows it and
  the source is named. Tables of others that come with the program are listed in `THIRD_PARTY.md` with their terms.
- An error is a `ValueError` whose message says what to do about it. A mistake in a project must never end in a traceback, nor be passed over in
  silence: an unknown key is an error.
- A new key of a project goes into the sets at the top of `aperiodic/project.py` **and** into the tables of `docs/manual.md`; a
  new option needs a help text. `tests/test_agents.py` and `tests/test_manual.py` fail otherwise.
- A new check goes into the table of `docs/checks.md`, and what a user will notice into `CHANGELOG.md`.
- New commands go into one of the `*_commands.py`. They print for people; what a program needs besides goes through
  `answers.note(...)` and `answers.warn(...)`.
- The loops in Rust (`rust/`) are optional: the same result must come out with `APERIODIC_KERNELS=off`.
- Keep lines of code to about 100 characters. Comments say why, in plain words.
- The version is in `aperiodic/__init__.py`, `pyproject.toml`, `rust/Cargo.toml` and `CITATION.cff`.

## Where things are

| file | |
|---|---|
| `project.py` | the YAML file: keys, structures, data. `mistakes.py` finds all that is wrong in one |
| `structure.py`, `symmetry.py`, `cell.py` | the model; superspace symmetry |
| `refine.py`, `powder.py`, `pattern.py` | least squares: crystals; powders and their patterns |
| `__main__.py`, `*_commands.py` | the command line |
| `answers.py`, `review.py`, `handbook.py`, `starter.py`, `mcp.py` | JSON, warnings, the manual as text, `init`, the server for AI apps |
| `gui.py`, `gui.html` | the window |
