# Contributing to StepCOVNet

Thank you for your interest in contributing to StepCOVNet! This guide covers local setup, package boundaries, style and testing standards, and how to submit pull requests that pass CI on the first try.

## 1. Development Setup

StepCOVNet targets **Python 3.13+** (CI tests Python 3.13 and 3.14 on Linux CPU).

```bash
git clone https://github.com/cpuguy96/StepCOVNet.git
cd StepCOVNet
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -e ".[dev]"             # Add SSL extractors: pip install -e ".[ssl-dev]"
python scripts/install_git_hooks.py # Activates tracked scripts/git_hooks/pre-push
```

- **Windows + NVIDIA GPU (WSL):** Use the Linux WSL environment setup via `scripts/wsl_ensure_env.sh` for CUDA PyTorch training and extraction.
- **Generation preset weights (maintainers / private remote):** Checkpoints referenced in `configs/generation/` are gitignored; pull and SHA-256 verify them with `python scripts/sync_generation_models.py --pull` (requires `rclone` configured for your remote).

## 2. Architecture & Import Boundaries

Keep package dependencies strictly downward across `src/stepcovnet/` (enforced mechanically by [tests/import_hygiene_test.py](tests/import_hygiene_test.py)):

1. **Leaf foundations:** `core/`, `nn/`, `slot48/`, `runtime/`, `ssl/`, `dataset_prep/`, `onset_events/`
   - `core/` must not import any other `stepcovnet.*` package.
   - `dataset_prep/` must not import `slot48/`.
   - Leaf packages must not import pipeline stages (`beat_tracking/`, `baselines/`, `stage1/`, `stage2/`, `stacking/`, `e2e_eval/`, `generator/`).
2. **Beat tracking & frozen paper baselines:** `beat_tracking/`, `baselines/` (`baselines/ddc/`, `baselines/ddcl/`)
   - `beat_tracking/` must not import `stage1/`, `stage2/`, `stacking/`, `e2e_eval/`, `generator/`, or `baselines/`.
   - Treat `baselines/` as frozen paper-comparison implementations — do not introduce active-pipeline imports from `baselines/`.
3. **Active pipeline:** `stage1/`, `stage2/`, `stacking/`, `e2e_eval/`, `generator/`
   - Active packages must not import `baselines/`.
   - `stage1/` and `stage2/` must not cross-import each other (shared neural blocks live in `nn/`) and must not import `e2e_eval/`.
4. **Thin CLI entry points:** Keep files under `scripts/` thin wrappers that delegate to `src/stepcovnet/` or `tools/` so business logic stays directly importable and testable.

See [docs/agents/project-layout.md](docs/agents/project-layout.md) and [configs/README.md](configs/README.md) for the full directory map.

## 3. Code Style & Modularity

- **Linting & formatting:** Managed by `ruff` (`ruff check .` and `ruff format --check .`).
- **Static typing:** Zero errors or warnings under `pyright` (`pyright`).
- **Docstrings:** Google-style docstrings on public functions, classes, and methods (`pydoclint` enabled via `ruff`).
- **Imports:** Prefer module-level stdlib imports (e.g., `import pathlib`, `import json`) over `from pathlib import Path` inside `src/`, `tools/`, and `scripts/` (enforced in [tests/import_hygiene_test.py](tests/import_hygiene_test.py)).
- **File size:** Keep modules focused and modular; `scripts/audit_file_sizes.py` flags oversized files during pre-submit checks.
- **Portability:** Never hardcode machine-specific absolute paths in tracked code, configs, or tests.

## 4. Testing Guidelines

- **Mirror source layout:** Place tests in `tests/` mirroring `src/stepcovnet/` and `tools/` using `*_test.py` filenames.
- **Test every code change:** Any change to Python files under `src/`, `scripts/`, or `tools/` must include accompanying unit tests in `tests/` covering new or modified behavior. `pre_submit.py` enforces this check automatically.
- **Import directly from packages:** Never import `scripts` or hack `sys.path` to point at `scripts/` inside `tests/` — import from `stepcovnet.*` or `tools.*`.
- **No module docstrings in test files:** Keep `tests/**/*_test.py` free of top-of-file module docstrings (enforced by [tests/import_hygiene_test.py](tests/import_hygiene_test.py)).
- **Notebooks:** `notebooks/*.ipynb` are verified both statically by `tests/import_hygiene_test.py` and end-to-end via `pytest --nbmake notebooks --no-cov`.

## 5. Pre-Submit Checks & Git Hooks

Run the local mirror of [.github/workflows/pre-submit.yml](.github/workflows/pre-submit.yml) before pushing or opening a PR:

```bash
python pre_submit.py --fast                     # Ruff, format check, file-size hints, Pyright, test-diff check
python pre_submit.py --skip-install --no-cov    # Full local CPU-parity check (static + pytest + notebooks)
python pre_submit.py --tests tests/path_test.py # Targeted test run during iteration
```

- Install the tracked pre-push hook once per clone with `python scripts/install_git_hooks.py` (check with `python scripts/install_git_hooks.py --check`). It automatically runs `pre_submit.py` (including notebook tests whenever `src/`, `tools/`, `notebooks/`, `pyproject.toml`, or `.github/workflows/` change).
- Do not bypass hooks with `--no-verify`.
- If GitHub Actions `Pre-Submit Checks` catches an issue that local checks missed, fix both the failing code and the local-vs-CI parity gap (in `pre_submit.py`, `scripts/git_hooks/pre-push`, or `tests/`) in the same PR.

## 6. Configs, Models & Pull Requests

- **Configs:** Place shared experiment JSONs under `configs/baselines/`, `configs/stage1/`, `configs/stage2/`, or `configs/generation/` (see [configs/README.md](configs/README.md)).
- **Large binaries:** Never commit `.pt` checkpoints, audio files, extracted `.npy` features, or local logs (`data/`, `models/`, `models_wsl/`, `experiments/`, `logs/` are gitignored).
- **Atomic PRs:** Fork the repo, branch from `master`, keep commits focused and self-contained, and describe what changed and how you verified it in your pull request.

## License

By contributing to StepCOVNet, you agree that your contributions will be licensed under the [Apache 2.0 License](LICENSE).
