---
description: Tests and coverage when changing src/, tools/, scripts/, or tests/
globs: "{src,tools,scripts,tests}/**/*"
trigger: glob
---

# Tests and coverage

When you add or modify code under `src/`, `tools/`, `scripts/`, or `tests/`:

1. **Update tests** in `tests/` (one test file per module: `stepcovnet/foo.py` -> `tests/foo_test.py`; `tools/bar.py` -> `tests/tools/bar_test.py`). Whenever you split a file — into a subpackage (`stepcovnet/<pkg>/<subpkg>/<mod>.py`) **or** sibling modules (`stepcovnet/<pkg>/<mod>_core.py`, `<mod>_helpers.py`, facade `<mod>.py`) — immediately mirror `tests/<pkg>/.../<mod>_test.py` for **every** new module in the same change with direct public-API unit tests for promoted functions and newly isolated branches. Never leave sibling-module tests lumped inside the facade's `*_test.py` (`__all__`/re-export loops are insufficient) or defer per-module tests.
2. **Delta coverage** — aim for **100%** of changed/new code via **public API** tests; high 90s only as last resort. Do not test private helpers solely for coverage.
3. **Lint & type checks:** Run Ruff, pydoclint, and pyright per [python-style.md](python-style.md) (`pyproject.toml` — import order, Google docstrings, pathlib, types).
4. **Verify** from repo root via the project venv ([python-env.md](python-env.md)): fast targeted runs (`--no-cov -q`) while iterating; full `pre_submit.py --skip-install --skip-nbmake --no-cov` (or `--cov`) for final parity. Keep single-file runs serial; solo multi-file runs use `-n auto --dist=worksteal` (or `pre_submit.py --tests`), while concurrent multi-agent / `/swarm` WSL2 runs MUST use single-process targeted pytest and `STEPCOVNET_PYTEST_WORKERS=2` for full `pre_submit.py` ([python-env.md](python-env.md)):

```text
python pre_submit.py --tests tests/<module>_test.py --no-cov
python pre_submit.py --tests tests/stage1/ tests/stage2/ --no-cov
```

Import conventions beyond Ruff: [python-style.md](python-style.md).

## CLIs (`src/`, `tools/`, `scripts/`)

**Rule:** Never import `scripts/` from `tests/` (`tests/import_hygiene_test.py` enforces this, and never create `tests/<pkg>/__init__.py` because it shadows top-level packages under `--import-mode=importlib`).

| Logic home | Where tests live | Pattern |
| --- | --- | --- |
| Product/ML CLIs (`src/stepcovnet/` + `[project.scripts]`, thin launcher in `scripts/`) | `tests/<pkg>/<mod>_test.py` | Hoist parsing/logic into `src/stepcovnet/`; test package API + CLI |
| Repo-only dev/ops tooling (`tools/`, thin launcher in `scripts/`) | `tests/tools/<tool>_test.py` | Pass `argv` / `repo_root` directly instead of patching globals |
| Standalone shell/subprocess scripts (`scripts/*.sh`) | `tests/scripts/<name>_test.py` | Subprocess/fixture tests only |

Examples: `tools/agent/audit_agent_brain.py` -> `tests/tools/agent/audit_agent_brain_test.py` (imported via `from tools.agent import audit_agent_brain`). `STEPCOVNET_NO_WSL=1` is set in `tests/conftest.py`.

## Test patterns

- **Mocks:** `from unittest import mock`.
- **Stand-ins:** prefer a real minimal instance for simple field bags; else `mock.create_autospec(SpecClass, instance=True)` (pass a live instance when attrs keep real values like `stop_training`). Avoid bare `mock.MagicMock()`.
- **`patch.object` / `@patch`:** pass `autospec=True` for callables; patch where imported, not dotted strings. Skip `autospec` only for plain-value attrs (`sys.argv`, env, `Path` flags) or `create=True` on missing attrs (`sys.frozen`). `patch.dict`: no autospec.
- **Opaque handles** (torch models, Tk events): `create_autospec` when typed, else `mock.Mock(spec=[...])` or `SimpleNamespace`.

**Schedules and knobs:** test that the knob **changes behavior**, not just its arithmetic — a ramp test can pass while its value is ignored at runtime.

**Values mutated mid-training:** when schedules/callbacks mutate state (scheduled sampling `p`, loss weights, EMA), run one step first, change state, and assert the next step's output changes.

**Temp files:** `tempfile.TemporaryDirectory()` or `NamedTemporaryFile` inside `with` (`delete=True`); never `delete=False` + manual unlink.

**Duplication:** shared helpers, `@pytest.mark.parametrize`, fixtures — avoid copy-pasted bodies.

**Flat tests:** `with mock.patch("a"), mock.patch("b"):` or stacked `@mock.patch` — avoid deep nesting.

**Test module docstrings:** omit unless documenting non-obvious setup (enforced mechanically by `tests/import_hygiene_test.py`).

**Test speed & CPU CI budget:** keep each test under a few seconds on CPU (if `--no-cov` runtime jumps >60s, audit slowest tests first); use tiny toy dims (e.g. `d_model <= 32`, `seq_len <= 32`, `chunk_size <= 64`) and parametrize slow multi-case loops instead of serial `subTest` loops so `pytest-xdist` can distribute them; never loop `torch.compile` across multiple architectures in one test.
