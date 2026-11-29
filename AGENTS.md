# AGENTS.md

How to work on this repository, for people and coding agents alike. Why each tool
and setting is there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt && pip install -e . --no-deps
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python -m bench.readme --check                       # the README results match results/
pre-commit run --all-files                           # every hook, as CI runs them
```

## Rules for every change

- Every number in the README comes from a file in `results/`. `python -m bench.readme` writes the results section, and CI checks that it matches; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- `src/cooling_surrogate/` is a byte-for-byte copy of the commit named in its `UPSTREAM.json`, and CI compares it. Never edit it here; change cooling-surrogate and copy again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Write like a person: comments say why, not what. No section banners, no emoji, no docstrings that repeat the signature, no "robust", "seamless" or "leverage".
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
- Commits are authored as `Zuhal Karadavut <94466074+zuhalsicim@users.noreply.github.com>`, with no co-author and no "generated with" lines.
