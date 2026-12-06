---
description: Python code style — imports, third-party submodules, and docstrings
globs: "**/*.py"
trigger: glob
---

# Python style

Applies to `src/`, `scripts/`, and `tests/`. Follow the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) for formatting and docstrings unless `pyproject.toml` overrides it.

**Checks:** Run `ruff check .` (repo-wide CI scope), `ruff format src scripts tests`, `pydoclint` + `pyright` on changed `src/stepcovnet/<pkg>/`, and `python pre_submit.py --fast` before commit.

## Google mapping

| Topic | Enforced by | Notes |
| --- | --- | --- |
| Line length | Ruff format (`line-length = 88`) | **88 cols** — do not wrap to 80 in new code. |
| Imports | Ruff `I` + `PLC0415` + rules below | **Module-level only** in `src/`. |
| Naming / Pathlib / Simplify | Ruff `N`, `PTH`, `SIM` | `N806` ignored for ML locals (`X`, `y`); prefer combined `with`. |
| Docstrings (§3.8) | pydoclint + rules below | Google **Args / Returns / Raises** on public & `_private` functions. |
| Type hints (§2.22) | pyright (`basic`) | Fix missing imports and type errors in touched packages/scripts. |

## Imports

Place **all imports at top of file** (no imports inside functions/methods in `src/`).

- **Allowed late-import exceptions:** (1) `sys.path`/env setup before a script import (`# noqa: E402` on that line), (2) optional extras like `transformers` inside `_require_*()` with `ImportError` hint, (3) `scripts/*.py` and `tests/**/*.py` (`E402`/`PLC0415` ignored). Break circular imports cleanly rather than using function-level imports.
- **Module-level style:** Use `import mod` (`mod.Func`) and `from parent import submodule` (`submodule.thing`; including `from simfile import notes, timing`). **Avoid** `from mod import ClassOrFunc`, `import parent.submodule`, or shadowing imported submodule names (exception: `import pathlib as pl` allowed if short).

```python
# ✅ GOOD: import numpy as np; from simfile import notes; from stepcovnet import models
# ❌ BAD:  import simfile.notes; from numpy import array; from stepcovnet.models import build_model
```

## Docstrings

Google style (`"""Summary."""`, blank line before sections, trailing colons, consistent hanging indent, double backticks for identifiers `` `name_map.json` ``, consistent imperative or descriptive mood per file).

- **Classes (outside `tests/`):** Summary line + **Attributes** for public attrs (and every field on dataclasses/configs). Excludes `unittest.TestCase`.
- **Functions & methods (including `_private`, except `main()`):**
  - **Summary:** Always required (1 line).
  - **Args:** When not obvious from name + type hints; if present, list **every** parameter.
  - **Returns:** Only when return semantics are not covered by a summary starting with `Return(s)`/`Yield(s)`. Never add `Returns` on `-> None` functions, and never duplicate a sufficient `Returns…` summary.
  - **Yields:** Generators/async generators — document `yield`ed item.
  - **Raises:** Caller/maintainer-relevant exceptions when function can raise.
  - **`@property`:** Summary only (attribute-style, not `Returns the …`).

## Engineering & perf parity checks

1. Run `ruff check .`, format, `pydoclint`, `pyright`, and `python pre_submit.py --fast`.
2. **Hoist & sweep shared speedups:** When landing a verified inference, eval, caching, data-loading, or model-layer speedup in `scripts/` or `src/`, hoist the helper into `src/` and grep+sweep ALL sibling call sites AND sibling model families (`gla_model.py`, `k4_itgpt_model.py`, `k4_ddcl_model.py`, `models.py`, `trainers.py`, `eval.py`, `scripts/eval_*.py`, `scripts/soup_*.py`, `scripts/cache_*.py`) so evals and every sibling architecture share the win.
3. **Cross-stage accelerator hot-path parity & perf gating:** When changing compile, clip, optimizer step, or EMA paths in `src/stepcovnet/runtime.py`, sweep & test sibling trainers across Stage 1 (`itgpt/trainers.py`) and Stage 2 (`selection/trainers.py`), benchmark on the target accelerator, and ensure `scripts/audit_train_log_perf.py` gates `[PERF WARNING]`.
