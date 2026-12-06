---
description: Tests and coverage when changing src/, tools/, scripts/, or tests/
globs: "{src,tools,scripts,tests}/**/*"
trigger: glob
---

# Tests and coverage

When you add or modify code under `src/`, `tools/`, `scripts/`, or `tests/`:

1. **Update tests** in `tests/` (one test file per module: `stepcovnet/foo.py` -> `tests/foo_test.py`; `tools/bar.py` -> `tests/tools/bar_test.py`). When splitting a monolith into a package (`stepcovnet/<pkg>/<subpkg>/<mod>.py`), immediately mirror its layout (`tests/<pkg>/<subpkg>/<mod>_test.py`) in the same change with direct per-submodule tests for newly isolated branches — never lump submodules into 1–2 flat files or defer per-submodule tests to later.
2. **Delta coverage** — aim for **100%** of changed/new code via **public API** tests; high 90s only as last resort. Do not test private helpers solely for coverage.
3. **Lint & type checks:** Run Ruff, pydoclint, and pyright per [python-style.md](python-style.md) (`pyproject.toml` — import order, Google docstrings, pathlib, types).
4. **Verify** from repo root using the project venv (see [python-env.md](python-env.md)) with fast targeted runs (`--no-cov -q`) during iteration, reserving full `pre_submit.py --skip-install --skip-nbmake --no-cov` (or `--cov`) for final parity checks. Keep single-file runs serial to avoid worker startup overhead, and ALWAYS run directory or multi-file targeted runs in parallel (`-n auto --dist=worksteal`, or via `pre_submit.py --tests`, which auto-enables RAM-capped `xdist` for directories/multi-file targets):

```text
python pre_submit.py --tests tests/<module>_test.py --no-cov
python pre_submit.py --tests tests/itgpt/ tests/selection/ --no-cov
```

Import conventions beyond Ruff: [python-style.md](python-style.md).

## CLIs (`src/`, `tools/`, `scripts/`)

**Rule:** Never import `scripts/` from `tests/` (`tests/import_hygiene_test.py` enforces this, and never create `tests/<pkg>/__init__.py` because it shadows top-level packages under `--import-mode=importlib`).

| Logic home | Where tests live | Pattern |
| --- | --- | --- |
| Product/ML CLIs (`src/stepcovnet/` + `[project.scripts]`, thin launcher in `scripts/`) | `tests/<pkg>/<mod>_test.py` | Hoist parsing/logic into `src/stepcovnet/`; test package API + CLI |
| Repo-only dev/ops tooling (`tools/`, thin launcher in `scripts/`) | `tests/tools/<tool>_test.py` | Pass `argv` / `repo_root` directly instead of patching globals |
| Standalone shell/subprocess scripts (`scripts/*.sh`) | `tests/scripts/<name>_test.py` | Subprocess/fixture tests only |

Examples: `tools/audit_agent_brain.py` -> `tests/tools/audit_agent_brain_test.py` (imported via `from tools import audit_agent_brain`). `STEPCOVNET_NO_WSL=1` is set in `tests/conftest.py`.

## Test patterns

- **Mocks:** `from unittest import mock`.
- **Stand-ins:** prefer a real minimal instance for simple field bags; else `mock.create_autospec(SpecClass, instance=True)` (pass a live instance when attrs keep real values like `stop_training`). Avoid bare `mock.MagicMock()`.
- **`patch.object` / `@patch`:** pass `autospec=True` for callables; patch where imported, not dotted strings. Skip `autospec` only for plain-value attrs (`sys.argv`, env, `Path` flags) or `create=True` on missing attrs (`sys.frozen`). `patch.dict`: no autospec.
- **Opaque handles** (torch models, Tk events): `create_autospec` when typed, else `mock.Mock(spec=[...])` or `SimpleNamespace`.

**Schedules and knobs:** test that the knob **changes behavior**, not just that its schedule computes the right number. A ramp helper covered only by arithmetic assertions can be green while the value it produces is ignored at run time.

**Values mutated mid-training:** when schedules or callbacks mutate training state (e.g., scheduled sampling `p`, loss weights, EMA shadow parameters), assert that the compiled or eager training step actually observes the updated value by running one step first, changing the state, and verifying the next step's output changes.

**Temp files:** `tempfile.TemporaryDirectory()` or `NamedTemporaryFile` inside `with` (`delete=True`); never `delete=False` + manual unlink.

**Duplication:** shared helpers, `@pytest.mark.parametrize`, fixtures — avoid copy-pasted bodies.

**Flat tests:** `with mock.patch("a"), mock.patch("b"):` or stacked `@mock.patch` — avoid deep nesting.

**Test module docstrings:** omit unless documenting non-obvious setup (enforced mechanically by `tests/import_hygiene_test.py`).

**Test speed & CPU CI budget:** keep each test under a few seconds on CPU; use tiny toy dims (e.g. `d_model <= 32`, `seq_len <= 32`, `chunk_size <= 64`) and parametrize slow multi-case loops instead of serial `subTest` loops so `pytest-xdist` can distribute them; never loop `torch.compile` across multiple architectures in one test.
