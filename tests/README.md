# Test Suite (`tests/`)

Pytest unit, integration, and repository-invariant test suite mirroring [`src/stepcovnet/`](../src/stepcovnet/), [`tools/`](../tools/), [`deploy/`](../deploy/), and [`scripts/`](../scripts/).

## Layout

| Path | Coverage Scope |
| --- | --- |
| `tests/core/`, `tests/nn/`, `tests/slot48/`, `tests/runtime/`, `tests/ssl/`, `tests/dataset_prep/`, `tests/onset_events/` | Layer 0–1 foundations, 48-slot feature extraction, timing conversion, and onset matching |
| `tests/beat_tracking/`, `tests/baselines/` | BeatGrid, Beat This! / librosa backends, lattice fitting, and frozen DDC/DDCL baselines |
| `tests/stage1/`, `tests/stage2/`, `tests/stacking/` | Stage-1 placement, Stage-2 arrow selection, kind planner, RLOO, playability, and meta-stacker |
| `tests/musicality/`, `tests/generator/`, `tests/e2e_eval/`, `tests/desktop/` | Reference-free musicality, chart export & presets, E2E audits/forensics, and Desktop Studio API |
| `tests/tools/`, `tests/deploy/`, `tests/scripts/` | Repo utilities, paper figure/hygiene tests, Modal backend validation, and CLI smoke tests |
| `tests/fixtures/`, `tests/testdata/` | Shared synthetic charts, audio stubs, and test data |

## Repository-Wide Invariant Guards

| Test File | What It Enforces |
| --- | --- |
| [`import_hygiene_test.py`](import_hygiene_test.py) | 16-package downward DAG boundaries (`src/stepcovnet/`) and no `tests -> scripts` imports |
| [`security_hygiene_test.py`](security_hygiene_test.py) | CodeQL parity AST guards (safe regex character ranges and TLSv1.2+ `SSLContext` enforcement) |
| [`docs_integrity_test.py`](docs_integrity_test.py) | Valid relative links/anchors, existing backticked repo paths, argparse-verified CLI flags, sharded doc layout, and zero retired references |
| [`perf_invariants_test.py`](perf_invariants_test.py) | Fast-path training/inference shape, device, and runtime performance invariants |
| [`no_tensorflow_guard_test.py`](no_tensorflow_guard_test.py) | Pure-PyTorch codebase guarantee (no TensorFlow/Keras imports) |
| [`pre_submit_test.py`](pre_submit_test.py) | Local CI runner (`pre_submit.py`) behavior and coverage ratchet checks |
| [`tests/tools/research/paper_hygiene_test.py`](tools/research/paper_hygiene_test.py) | BibTeX parity, LaTeX ref/cite resolution, clean main-body prose (no internal lab slugs, `bps` shorthand, or markdown backticks), and `paper/` ↔ `web/` figure/title sync |

## Running Tests

```bash
# Fast static & hygiene gate (ruff, pyright, mock/pragma/file-size/magic-math/workflow audits)
python pre_submit.py --fast

# Full local CI mirror with coverage ratchet (matches .github/workflows/pre-submit.yml)
python pre_submit.py --skip-install

# Faster full test run without coverage collection
python pre_submit.py --skip-install --no-cov

# Targeted pytest run (disable default --cov addopts for instant feedback)
pytest --no-cov tests/docs_integrity_test.py tests/import_hygiene_test.py

# Exclude slow or memory-heavy tests
pytest --no-cov -m "not slow and not memory"
```

- **Coverage ratchet:** CI enforces the global 100.0% combined line+branch floor and 100.00% combined line+branch coverage across `src/stepcovnet` and `tools` in [`configs/ci/coverage_ratchet.json`](../configs/ci/coverage_ratchet.json) via `scripts/audit_coverage_ratchet.py`.
- **Web tests:** Frontend, chart player, and Cloudflare Worker tests run separately via `npm --prefix web test` (see [web/README.md](../web/README.md)).
