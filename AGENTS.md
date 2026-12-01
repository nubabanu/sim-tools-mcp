# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt && pip install -e . --no-deps
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q
coverage run -m pytest -q && coverage report         # with coverage, as in CI
mypy                                                 # strict static type checks
vulture                                              # dead-code check
lint-imports                                         # module boundary contracts
python -m bench.readme --check                       # the README results match results/
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `src/sim_tools_mcp/`: the MCP server and its tools; `model_v1/` is version 1 of cooling-surrogate's model.
- `src/cooling_surrogate/`: an unchanged copy of eight files of cooling-surrogate (the README names the commit). Never edit it here.
- `bench/`: the measurements (correctness, safety, latency, an agent session), `run_all.py`, which writes `results/`, and `readme.py`, which writes the README results from it.
- `results/`: the files of the full run.
- `tests/`: the tests.

## Rules for every change

- Every number in the README comes from a file in `results/`. `python -m bench.readme` writes the results section, and CI checks that it matches; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- `src/cooling_surrogate/` is a byte-for-byte copy of the commit named in its `UPSTREAM.json`, and CI compares it. Never edit it here; change cooling-surrogate and copy again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why, not what: no section banners, no emoji, no docstrings that repeat the signature, no marketing words.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
