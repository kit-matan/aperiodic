# Taking part

**Something is wrong, or missing?** Open an [issue](https://github.com/kit-matan/aperiodic/issues). Say what you did, what came out and what you expected, with the
line of `aperiodic --version`, and add the project file and the data if you may share them. Everything in an issue is public: do not post unpublished data that is not
yours to show. If you know the right number from another program or a paper, say which: such reports are the most useful ones.

**You want to change the program?** Tell first in an issue what you have in mind. Then:

```bash
git clone https://github.com/kit-matan/aperiodic
cd aperiodic
pip install -e ".[gui,test]"      # with a Rust compiler (rustup.rs) the inner loops are compiled too
export OMP_NUM_THREADS=1          # many threads make small matrices slower
pytest -n auto                    # all tests, about ten minutes; `pytest tests/test_powder.py` for one part
```

To compile the loops by hand: `cd rust && cargo build --release`, and copy the library from `rust/target/release` to `aperiodic/_kernels.abi3.so`
(`.pyd` on Windows). On a Mac this needs the settings that `pip` makes by itself, or Python crashes when it loads them:

```bash
export PYO3_PYTHON="$(which python)" PYO3_BUILD_EXTENSION_MODULE=1
cargo rustc --release --lib -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/lib_kernels.dylib ../aperiodic/_kernels.abi3.so
```

`pip install -e ".[cctbx]"` adds the cctbx, with which many tests compare; without it they are left out.
[AGENTS.md](AGENTS.md) has the rules for people and AI agents alike. The three that matter most:

1. Every result needs a check that does not come from this program: a published value, an identity, a sum written out, another program.
2. Work from the literature. Do not read or copy the source of Jana, FullProf, GSAS-II or DIFFaX.
3. Do not add data or tables of others unless their licence allows it; they are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

What you contribute comes under the [licence](LICENSE) of the program. [docs/layout.md](docs/layout.md) tells which file does what.
