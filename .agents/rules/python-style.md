---
description: Python code style — imports, third-party submodules, docstrings, and right-sized modular files
globs: "**/*.py"
trigger: glob
---

# Python style

Applies to `src/`, `tools/`, `scripts/`, `tests/` per [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) unless `pyproject.toml` overrides it.

**Checks:** `ruff check .`, `ruff format src tools scripts tests`, `pydoclint` + `pyright` on changed `src/stepcovnet/<pkg>/`, `python pre_submit.py --fast`.

## Google mapping

| Topic | Enforced by | Notes |
| --- | --- | --- |
| Line length | Ruff format (`line-length = 88`) | **88 cols** — do not wrap to 80 in new code. |
| Imports | Ruff `I` + `PLC0414` + `PLC0415` + rules below | **Module-level only** in `src/`. |
| Naming / Pathlib / Simplify | Ruff `N`, `PTH`, `SIM` | `N806` ignored for ML locals (`X`, `y`); prefer combined `with`. |
| Docstrings (§3.8) | pydoclint + rules below | Google **Args / Returns / Raises** on public & `_private` functions. |
| Type hints (§2.22) | pyright (`basic`) | Fix missing imports and type errors in touched packages/scripts. |

## Imports

Place **all imports at top of file** (no imports inside functions/methods in `src/`).

- **Late imports:** Only (1) after `sys.path`/env (`# noqa: E402`), (2) optional extras (`transformers` in `_require_*()` with `ImportError` hint), (3) `scripts/*.py` & `tests/**/*.py` (`E402`/`PLC0415` ignored). Break circular imports cleanly.
- **Module-level style:** Use `import mod` (`mod.Func`) and `from parent import submodule` (`submodule.thing`; including `from simfile import notes, timing`). **Avoid** `from mod import ClassOrFunc`, `import parent.submodule`, or shadowing imported submodule names (`import pathlib as pl` allowed).
- **No useless `X as X` aliases or stdlib/3p re-exports (`PLC0414`):** Never re-export stdlib/third-party modules (`os`, `torch`, `time`, `librosa` via `import X as X`) on facades/wrappers for legacy `facade.<stdlib>` mocks — update tests to import and patch the real module or owning submodule directly. For intentional re-exports, list public names in `__all__` (no `as X`) and bind legacy private compat shims via submodule attribute (`mod.sym`).

```python
# ✅ GOOD: import numpy as np; from simfile import notes; from stepcovnet import models
# ❌ BAD:  import simfile.notes; from numpy import array; from stepcovnet.models import build_model
```

## Docstrings

Google style (`"""Summary."""`, blank line pre-sections, trailing colons, hanging indent, double backticks `` `name_map.json` ``).

- **Classes (outside `tests/`):** Summary + **Attributes** for public/dataclass attrs (excl. `unittest.TestCase`).
- **Functions/methods (incl. `_private`, excl. `main()`):** 1-line **Summary**; **Args** (all non-obvious); **Returns** unless summary starts `Return(s)`/`Yield(s)` (omit `-> None`); **Yields**/`Raises`; **`@property`**: summary only.

## File size & modularity

- **Soft hints (non-blocking):** Aim **200–450 lines**/module; **600L** (`src/`, `tools/`, `scripts/`, root `*.py`) & **800L** (`tests/`) are non-blocking soft hints (`python scripts/audit_file_sizes.py --changed` in `pre_submit.py --fast`; `--report` for backlog) — never hard-block CI or split cohesive units artificially.
- **Reducing monoliths:** (1) prune dead code/duplication first; (2) split by cohesion (leaf `config`/`types`/`constants` for circular imports, core, I/O, eval, CLI); (3) **flat by default** — sibling modules for 2–4 file splits; package (`foo/__init__.py` re-exporting public API + submodules, max depth 3 under `stepcovnet/`) for 5+ files in a busy package; (4) hoist fat `scripts/*.py` logic into `src/stepcovnet/` (thin CLI); (5) refactor `src/` first so `tests/` mirror `src/` (`tests/<pkg>/<topic>_test.py` + shared fixtures) — never split mega-tests ahead of `src/` into ad-hoc PR buckets (pick a clean `src/` monolith if another has active WIP).
- **Public module APIs:** Extracted modules must own clean public names — promote cross-module contracts (drop leading `_`) instead of exporting `_private` helpers, restrict `__all__` strictly to public symbols (non-`__all__` compat aliases only for legacy callers), and test submodules via their public API.

## Engineering & perf parity checks

1. Run `ruff check .`, `ruff format src tools scripts tests`, `pydoclint`, `pyright`, and `python pre_submit.py --fast`.
2. **Hoist & sweep speedups:** Hoist verified speedups from `scripts/` into `src/` & sweep sibling call sites + families (`gla_model.py`, `k4_itgpt_model.py`, `k4_ddcl_model.py`, `models.py`, `trainers.py`, `eval.py`, `scripts/{eval,soup,cache}_*.py`).
3. **Cross-stage runtime parity:** Changing compile/clip/optimizer/EMA paths in `src/stepcovnet/runtime/` requires sweeping & testing both Stage-1 (`itgpt/trainers/`) and Stage-2 (`selection/trainers.py`), running an isolated target-accelerator micro-benchmark, and gating `[PERF WARNING]` via `scripts/audit_train_log_perf.py`.
