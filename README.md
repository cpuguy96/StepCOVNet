<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resources/logo.svg" />
  <source media="(prefers-color-scheme: light)" srcset="resources/logo_light.svg" />
  <img alt="StepCOVNet" src="resources/logo.svg" width="76" height="76" />
</picture>

# StepCOVNet

**Turn any song into playable, multi-difficulty StepMania / ITGmania pad charts directly from raw audio.**

![StepCOVNet Header](resources/header_example.gif)

[![Pre-submit](https://github.com/cpuguy96/StepCOVNet/actions/workflows/pre-submit.yml/badge.svg)](https://github.com/cpuguy96/StepCOVNet/actions/workflows/pre-submit.yml)
[![Codacy Coverage](https://app.codacy.com/project/badge/Coverage/f9f66f23071c45f194cd6b429f2bb508)](https://app.codacy.com/gh/cpuguy96/StepCOVNet/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_coverage)
[![Codacy Grade](https://app.codacy.com/project/badge/Grade/f9f66f23071c45f194cd6b429f2bb508)](https://app.codacy.com/gh/cpuguy96/StepCOVNet/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[Live Studio](https://stepcov.net) · [Quick Start](#quick-start) · [Paper](paper/main.pdf) · [Architecture](#architecture) · [Training & Evaluation](#training--evaluation) · [Project Layout](#project-layout) · [Contributing](#contributing)

</div>

---

| | |
| :--- | :--- |
| **Ready-to-play export** | Complete StepMania / ITGmania song folders (`.sm`, audio, `#JACKET` art, preview, `Beginner`–`Challenge`). |
| **Built for pad play** | Musically timed holds, rolls & jumps, ergonomic footwork guardrails, and verified conflict-free, playable patterns. |
| **Zero-setup inference** | Built-in **Beat This!** beat tracking (`librosa` fallback), versioned `champion` & `fast` presets (`configs/generation/`), CLI, GUI, or portable desktop app. |
| **Two-tier PyTorch stack** | Shared per-song perception (`48/beat`) → Stage 1 timing, Stage 2A note-kind planning, Stage 2B arrow selection & Best-of-8 verification ([paper](paper/main.pdf) · [log](docs/research/EXPERIMENT_LOG.md)). |

## Quick Start

### 1. Install

```bash
git clone https://github.com/cpuguy96/StepCOVNet.git
cd StepCOVNet
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install .                   # Core Apache-2.0 library + permissive SSL backbones
pip install ".[omar-rq]"        # Required for current champion/fast presets (optional AGPL-3.0 / CC BY-NC-SA 4.0)
# Development extras: pip install ".[dev]"
```

### 2. Generate Charts

**CLI (exports a ready-to-play song folder — auto-downloads SHA-256 verified weights on first run):**

```bash
python scripts/generate.py \
  --audio_path "path/to/song.mp3" \
  --preset champion \
  --all_difficulties \
  --output_dir "output/StepMania_Songs"
```

Missing checkpoints for `--preset champion` or `--preset fast` auto-download with SHA-256 verification from the public GitHub `weights` release (non-commercial research/personal use — see [LICENSE-WEIGHTS](LICENSE-WEIGHTS); disable via `--no-auto_download_preset` or `HF_HUB_OFFLINE=1`; private `rclone` mirror: `python scripts/sync_generation_models.py --pull`). Use `--preset fast` for single-take low-VRAM inference (`--list_presets` to inspect `configs/generation/`), or `--output_file song.sm` (or `.txt` for [`SMDataTools`](https://github.com/jhaco/SMDataTools)) for a single file. After `pip install .`, `stepcovnet-generate` and `stepcovnet-desktop` are also on `PATH`.

**Desktop App (Native Installer or From Source):**

Download the native desktop app (`Windows Microsoft Store .msix / .exe`, `macOS Apple Silicon .dmg`, self-contained `Linux .AppImage`, or portable `.zip`) from [stepcov.net/download](https://stepcov.net/download) or [GitHub Releases](https://github.com/cpuguy96/StepCOVNet/releases) — the Linux AppImage runs offline out-of-the-box (CPU bundled, optional `--gpu` NVIDIA CUDA overlay), while Windows/macOS set up an isolated local Python + PyTorch environment on first launch and run 100% offline afterwards. See [docs/MICROSOFT_STORE.md](docs/MICROSOFT_STORE.md) for Microsoft Store MSIX publishing and web installer setup.

To run the Desktop Studio from source:

```bash
pip install ".[desktop]"          # Apache-2.0 desktop shell + offline runtime (add .[omar-rq] for current presets)
npm --prefix web ci && npm --prefix web run build:desktop
python scripts/generate_ui.py
```

> **Note on `omar-rq` (AGPL-3.0):** Bundled Apache-2.0 desktop installers intentionally exclude `omar-rq`. Use Online mode in Desktop Studio (or install optional `omar-rq` separately into your local environment if your use complies with AGPL-3.0 / CC BY-NC-SA 4.0) when running the current OMAR-RQ-backed `champion`/`fast` presets offline.

<details>
<summary>Full CLI reference (<code>scripts/generate.py</code>)</summary>

| Argument | Description |
| :--- | :--- |
| `--audio_path` | Input audio file (`.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`) *(required)* |
| `--output_dir` | Export playable song folder (`<output_dir>/<song_title>/`) with `.sm`, audio, and cover art |
| `--output_file` | Write a single chart file (`.sm` or `.txt`); required unless `--output_dir` is set |
| `--song_title` | Override song title (defaults to embedded audio title tag or filename) |
| `--bpm` | Override song BPM (estimated automatically when omitted) |
| `--preset` | Generation model bundle preset (`default`, `champion`, `fast`, or path to a preset JSON under `configs/generation/`); explicit CLI flags override preset defaults |
| `--list_presets` | Print available generation presets and active default, then exit |
| `--verify_preset_hashes` | Verify SHA-256 checksums of all checkpoints referenced by `--preset` |
| `--onset_model_path` | Path to a Stage-1 placement checkpoint (`.pt`); auto-downloads if omitted |
| `--arrow_model_path` | Path to a Stage-2 selection/arrow checkpoint (`.pt`); auto-downloads if omitted |
| `--all_difficulties` | Generate a 5-difficulty pack (`Beginner`–`Challenge`) in a single pass |
| `--target_density` | Target steps per beat for density-conditioned models (default `2.0`) |
| `--meter` | Difficulty meter for chart headers and meter-conditioned models (default `10`) |
| `--threshold` | Onset probability threshold (default `0.5`) |
| `--beat_tracker` | Beat tracker backend: `auto` (`beat_this` + `librosa` fallback), `beat_this`, `librosa` |
| `--snap_beats` / `--no-snap_beats` | Align beats to audio attack transients (enabled by default) |
| `--mert_cache` / `--no-mert_cache` | Cache extracted SSL audio features by SHA-256 hash (enabled by default) |
| `--use_post_processing` | Peak-picking post-processing for legacy dense onset models (default `False`) |
| `--selection_greedy` | Use greedy argmax decoding instead of nucleus sampling |
| `--selection_temperature` | Sampling temperature for arrow selection (default `1.0`) |
| `--selection_top_p` | Nucleus sampling `top_p` threshold (default `0.95`) |
| `--selection_rep_penalty` | Repetition penalty factor during arrow decoding (default `1.07`) |
| `--intro_notes` | Opt-in acoustic onset detection inside empty audible song intros (`>= 6` leading beats) stepped through Stage-2 alongside the main chart (default `False`) |
| `--intro_holds` | Opt-in soft acoustic holds inside long empty audible song intros (`>= 8` leading beats; default `False`) |
| `--seed` | Random seed for reproducible generation (default `42`) |
| `--device` | Compute device (`auto`, `cuda`, `tpu`, `xla`, `mps`, `cpu`) |

</details>

<details>
<summary>Building the portable desktop bundle (~15–25 MB zip with auto CUDA/MPS/CPU)</summary>

Builds a self-contained portable `uv` launcher bundle (`dist/StepCOVNet-Portable-<version>-<platform>.zip`). On first launch it automatically installs an isolated Python 3.13 + PyTorch runtime inside the portable folder (picking NVIDIA CUDA when detected, Apple Silicon MPS on macOS, or CPU otherwise) and runs 100% offline thereafter:

```bash
# Build the offline Desktop Studio bundle first
npm --prefix web ci && npm --prefix web run build:desktop

# Build for your current OS (auto-embeds local uv or downloads pinned uv release)
python scripts/build_portable_bundle.py

# Cross-build Windows / macOS Apple Silicon / Linux portable zips
python scripts/build_portable_bundle.py --platform windows-x64 --download-uv
python scripts/build_portable_bundle.py --platform macos-arm64 --download-uv
python scripts/build_portable_bundle.py --platform linux-x64 --download-uv
```

</details>

## Architecture

<p align="center">
  <img src="resources/architecture.svg" alt="StepCOVNet End-to-End Architecture" width="100%" />
</p>

| Preset | Models | Mode | Stack |
| :--- | :--- | :--- | :--- |
| **`champion`** ([config](configs/generation/champion.json)) | 18 choreography models | `Best-of-8` | Stage 1 & 2B ensembles · Stage 2A planner · GRU MetaStacker |
| **`fast`** ([config](configs/generation/fast.json)) | 3 choreography models | `Single take` | Ensemble-distilled Stage 1 & 2B (shared Stage 1 `kdv10`, 5-corpus `mv2` KD `ITGPT`) · Solo Stage 2A |

## Training & Evaluation

### 1. Prepare a Dataset

Convert raw StepMania packs under `data/raw_data/` into JSON manifests (see [DATASET_PREP_PIPELINE.md](docs/research/DATASET_PREP_PIPELINE.md)):

```bash
pip install -e .

python scripts/preprocess_dataset.py \
  --input-dir data/raw_data \
  --output-dir data/final_data \
  --workers 8

python scripts/build_training_index.py \
  --output-dir data/final_data \
  --overwrite
```

### 2. Extract Audio Features

```bash
python scripts/extract_mert_features.py \
  --training_index_path data/final_data/training_index.json \
  --beside_audio --device cuda --skip_existing

python scripts/extract_beat_this_features.py \
  --training_index_path data/final_data/training_index.json \
  --device cuda --skip_existing

python scripts/extract_stems48_features.py \
  --training_index_paths data/final_data/training_index.json \
  --device cuda --skip_existing
```

### 3. Train & Evaluate Models

```bash
# Stage 1: Step timing
python scripts/train_itgpt_placement.py \
  --config configs/baselines/itgpt_mert_placement_fraxtil_orig_128ep.json

python scripts/eval_itgpt_placement.py \
  --config configs/baselines/itgpt_mert_placement_fraxtil_orig_128ep.json \
  --diagnose_grounding

# Stage 2: Arrow selection
python scripts/train_selection.py \
  --config configs/baselines/ddc_selection_256u_allpad_plateau80.json

python scripts/eval_selection.py \
  --checkpoint models/selection/.../best.pt \
  --diagnose_grounding --diagnose_freerun

# End-to-end audio-to-chart benchmark
python scripts/eval_e2e_charts.py \
  --training_index_paths data/final_data/training_index.json \
  --split val \
  --output experiments/e2e/eval_check/eval_e2e.json
```

Browse `configs/` for curated presets and `docs/research/` for experiment notes and benchmarks.

### 4. Remote Training on Google Colab (GPU / TPU)

```bash
bash scripts/colab_run_remote.sh \
  --session exp1 --gpu L4 --run-name selection_l4 \
  --script scripts/train_selection.py \
  --config configs/baselines/itgpt_mert_pad_ft_fraxtil_orig.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16
```

Pass `--tpu V5E1` with `--extra-args "--device tpu"` to target Colab TPUs.

## Project Layout

```text
StepCOVNet/
├── AGENTS.md                   # Agent & docs entry point
├── LICENSE                     # Apache 2.0 license (source code)
├── LICENSE-WEIGHTS             # Non-commercial weights & pretrained backbone terms
├── NOTICE                      # Copyright & attribution notice
├── THIRD_PARTY_LICENSES.md     # Third-party & LGPL/optional AGPL notices
├── README.md
├── pre_submit.py       # Local CI checks (ruff, pyright, pytest, notebooks)
├── configs/            # Experiment, eval, CI & generation presets
├── deploy/modal/       # Serverless Modal GPU backend for web studio
├── docs/               # Architecture, distribution & research docs
├── notebooks/          # Google Colab generator & pipeline demo notebooks
├── paper/              # LaTeX manuscript, figures & compiled `main.pdf`
├── resources/          # Brand marks, icons, demo GIF & architecture SVG
├── scripts/            # Thin CLI launchers (generate, train, eval, colab)
├── tools/              # Dev/release utilities (`ci/`, `research/`, etc.)
├── web/                # Astro site, chart player, Worker & Desktop UI
├── src/stepcovnet/
│   ├── baselines/      # Frozen DDC & DDCL placement baselines
│   ├── beat_tracking/  # BeatGrid, Beat This! & librosa tracking/snapping
│   ├── core/           # Core primitives, metrics, OOD firewall & cache
│   ├── dataset_prep/   # Raw pack preprocessing, timing & manifests
│   ├── desktop/        # Desktop Studio pywebview backend & `ui_dist/`
│   ├── e2e_eval/       # End-to-end evaluation, audits, forensics & sweeps
│   ├── generator/      # .sm / folder / .txt export, `pack_art/` & CLI
│   ├── musicality/     # Reference-free choreography & musicality metrics
│   ├── nn/             # Shared PyTorch blocks (Transformer, GLA, DeltaNet)
│   ├── onset_events/   # Onset timing matching & F1 metrics
│   ├── runtime/        # Shared CUDA / TPU / MPS / CPU & compile helpers
│   ├── slot48/         # 48-slot beat-grid caching, extractors & eval
│   ├── ssl/            # Self-supervised audio feature extraction & cache
│   ├── stacking/       # Stage-2 ensembling & causal GRU meta-stacker
│   ├── stage1/         # Stage-1 step placement models & trainers
│   └── stage2/         # Stage-2 arrow selection, `kind_planner/` & `rloo/`
└── tests/              # Unit & integration tests mirroring the repo
```

**Area READMEs:** [Package Architecture](src/stepcovnet/README.md) · [Web & Desktop UI](web/README.md) · [Paper](paper/README.md) · [Scripts](scripts/README.md) · [Configs](configs/README.md) · [Tools](tools/README.md) · [Tests](tests/README.md) · [Docs](docs/README.md) · [Research Log](docs/research/README.md) · [Notebooks](notebooks/README.md) · [Modal Backend](deploy/modal/README.md) · [Resources](resources/README.md)

*Gitignored local workspace directories created during training/data prep: `data/`, `models/`, `callbacks/`, `experiments/`.*

## Contributing

Contributions are welcome! See **[CONTRIBUTING.md](CONTRIBUTING.md)** for development setup, architecture DAG boundaries, code style, and testing guidelines. Fork the repo, branch from `master`, and run the local CI gate before opening a PR:

```bash
python pre_submit.py --fast                   # Static checks (ruff, pyright)
python pre_submit.py --skip-install --no-cov  # Full CI mirror before push
python scripts/install_git_hooks.py           # Tracked pre-push CI parity hook
```

## Credits

- **Research & Architectures:** [Dance Dance Convolution](https://arxiv.org/pdf/1703.06891.pdf), [DDCL](https://arxiv.org/abs/2507.01644), and [ITGPT](https://arxiv.org/abs/2607.14148)
- **Neural Beat Tracking:** Adapted from [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter, & Widmer, ISMIR 2024; MIT License — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md))
- **Early 2019 Prototype Inspiration:** Original 2019 prototype was inspired by [musical-onset-efficient](https://github.com/ronggong/musical-onset-efficient) (no code retained in the current PyTorch codebase)
- **Collaboration:** Special thanks to [Jhaco](https://github.com/jhaco) for support and collaboration

## License

- **Source code:** Licensed under the [Apache 2.0 License](LICENSE) (see [NOTICE](NOTICE)).
- **Model weights & pretrained audio backbones:** Released StepCOVNet checkpoints and upstream `MERT` / `MuQ` (`CC BY-NC 4.0`) and `OMAR-RQ` (`CC BY-NC-SA 4.0`) weights are for **non-commercial research and personal use only**; `HDemucs` carries dataset-derived TorchAudio terms and `Beat This!` is MIT with an upstream training-audio caveat — see [LICENSE-WEIGHTS](LICENSE-WEIGHTS).
- **Third-party & optional components:** See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (including bundled desktop LGPL relinking notices and the optional unbundled AGPL-3.0 `omar-rq` extra).
