# Decisions

Each entry: what was chosen, why, and what was rejected.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `results/`, the copied `src/cooling_surrogate/` and the model files in `src/sim_tools_mcp/model_v1/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### mypy --strict, vulture and import-linter

`mypy --strict` checks `src/sim_tools_mcp/`, `bench/` and `tests/` in CI (`ci.yml` job `test`), while leaving the byte-for-byte vendored `src/cooling_surrogate/` untouched via `follow_imports = "silent"`. `vulture` enforces the zero-dead-code rule automatically, and `import-linter` enforces two contracts: top-down layering (`sim_tools_mcp.__main__` -> `sim_tools_mcp.server` -> `sim_tools_mcp.tools`) and a forbidden-import boundary proving `sim_tools_mcp.tools` never imports `mcp` directly. Rejected: running `mypy` inside an isolated pre-commit hook environment without the installed runtime dependencies.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. `pyproject.toml` lets through content hashes such as `ds-b17ba686b995`. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `sim_tools_mcp`; the measurement in `bench/` runs in the measure job. The floor `fail_under = 95` in `pyproject.toml` fails the run when coverage drops: 96.4 % on 29 Nov 2026, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Packages it cannot check are listed as skipped: the CPU build of PyTorch, whose version ends in `+cpu`. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the published results were measured with, as `results/environment.json` records them (MCP, PyTorch, NumPy, SciPy, pydantic). Its pull requests are never merged automatically: a bump to one of these pins needs a new run of `bench/` first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.

## MCP server and physics-guarded routing

### Low-level MCP `Server` instead of `FastMCP` decorators

`sim_tools_mcp/server.py` wires `list_tools` and `call_tool` directly on `mcp.server.Server` rather than using decorator magic. That keeps the exact unit-annotated JSON schemas from `tools.py` (with Pydantic `title` noise stripped to save context tokens) and ensures invalid arguments (`"230"`, `true`, out-of-range values, extra keys) return a structured `CallToolResult(is_error=True)` envelope with `code`, `reason` and `hint` that an agent can recover from, rather than an opaque JSON-RPC protocol error.

### Executing `ToolBox.call` on the stdio event-loop thread

In a stdio MCP server there is a single connected host client and requests arrive sequentially. Dispatching short NumPy and single-thread PyTorch surrogate calls to a worker thread (`anyio.to_thread.run_sync`) caused repeated GIL handoffs that made a 41-point sweep several times slower than a direct script call. Running `toolbox.call` inline on the loop thread keeps median `predict_cooling` stdio round-trip latency at `2.30 ms` (`0.40 ms` in-process).

### Two-gate solver fallback and batched out-of-box sweeps

`predict_cooling` and `sweep_parameter` share `_route` in the exact guard order of `cooling-surrogate/service.py`: any point outside `TRAIN_BOX` (`out_of_box`) or any surrogate prediction violating one of the five conservation/monotonicity checks (`within_bounds`, `cools_monotonically`, `coolest_at_face`, `energy_balance`, `ejects_at_cooling_time`) is recomputed by the Crank-Nicolson finite-volume solver (`physics.solve`) and tagged in `source` and `fallback_reason`. In `sweep_parameter`, all fallback points are gathered into a single `params[rows]` batch for one vectorised solver call, cutting the 97-point out-of-box design query to `1.37 s` vs `3.01 s` for solver-only bisection.

### Content-addressed `result_id` and a bounded store on disk

Every stored tool call receives a deterministic `r-<16 hex>` digest over `{tool, canonical args, weights_sha256, model_version, library_commit}` in a 4,096-entry LRU `OrderedDict`. Repeated identical calls return in `0.02 ms` without recomputing, and `check_physics` inspects the full `(B, 12, 33)` temperature field and `(B, 12)` heat curve by `result_id` so agents never pay the token cost of echoing large arrays back over MCP. The server copies that LRU to `~/.sim-tools-mcp/results.sqlite` (`SIM_TOOLS_STORE` overrides the path) so a new process can still `check_physics` an id written by the previous one. Rejected: leaving the file out, which made a restart forget every id, and pickle, which would load code from the file. Arrays are stored as `.npy` bytes with `allow_pickle=False`.

## Measurement

### One MKL thread in the measurement and test processes

`bench/__init__.py` sets `MKL_NUM_THREADS=1` before torch loads, and `tests/conftest.py` imports `bench` first. cooling-surrogate's HTTP service calls `torch.set_num_threads(1)` in `create_app`, but torch passes that count to MKL only for the calling thread. The service answers in request threads, and there MKL used all four vCPUs of a GitHub runner (`MKL_VERBOSE` showed four threads for the same GEMM that runs on one in the thread that set it). On AMD EPYC 7763, 9V74 and 9V45 runners the split GEMM gives the same bits; on Intel Xeon Platinum 8370C runners it rounds a few outputs of the last layer differently: heat removed differed from the tools in 5 of the 22 fixed cases, by less than 1e-7 relative, with the same values as in CI run 46644135541 (1 Dec 2026, the first run of this test since the repository became public and its runners got four vCPUs). Both sides already made the same call on the same one-row batch; with one MKL thread in every thread they also compute it the same way, so the comparison stays exact on any CPU. No result file changes: in the published run every other torch call already ran on one thread, and its CPU gives the same bits with one MKL thread or sixteen.

Rejected: a relative tolerance of 1e-6 on this one comparison, which would accept a difference in how the service computes instead of removing it, and would no longer show that the tools return the service's numbers bit for bit; `OMP_NUM_THREADS=1`, which fixes it as well but also limits the OpenBLAS threads of NumPy and SciPy, which the solver calls, while the cause is MKL alone; the variable in the CI workflow only, which leaves a local run on such a CPU failing; a torch call on the service's worker thread before the first request, which relies on anyio handing the next request to that same idle thread.
