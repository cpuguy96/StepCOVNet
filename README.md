<div align="center">

# StepCOVNet

![StepCOVNet Header](resources/header_example.gif)

**Deep-learning StepMania / ITGmania chart generation from raw audio.**

[![Pre-submit](https://github.com/cpuguy96/StepCOVNet/actions/workflows/pre-submit.yml/badge.svg)](https://github.com/cpuguy96/StepCOVNet/actions/workflows/pre-submit.yml)
[![Codacy Coverage](https://app.codacy.com/project/badge/Coverage/f9f66f23071c45f194cd6b429f2bb508)](https://app.codacy.com/gh/cpuguy96/StepCOVNet/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_coverage)
[![Codacy Grade](https://app.codacy.com/project/badge/Grade/f9f66f23071c45f194cd6b429f2bb508)](https://app.codacy.com/gh/cpuguy96/StepCOVNet/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[Quick Start](#quick-start) · [Architecture](#architecture) · [Training & Evaluation](#training--evaluation) · [Project Layout](#project-layout) · [Contributing](#contributing)

</div>

---

## Highlights

- **Ready-to-play StepMania / ITGmania export** — generates complete song folders containing `.sm` charts, copied audio, embedded `#JACKET` art, song previews, and optional 5-difficulty packs (`Beginner`–`Challenge`).
- **Zero-setup inference** — built-in neural beat tracking (**Beat This!** with automatic offline `librosa` fallback), versioned generation presets (`champion`, `fast`, `default`), automatic pretrained model downloads, and audio feature caching for fast re-runs.
- **CLI, Desktop GUI & standalone Windows app** — run from the terminal, use the desktop interface, or download the pre-built `.exe`.
- **Modular PyTorch training stack** — clean two-stage pipeline (step timing → arrow selection) with multi-model ensembling and playability guardrails, driven by JSON configs and supporting CUDA, Apple MPS, CPU, and Google Colab GPU/TPU.

## Architecture

<p align="center">
  <img src="resources/architecture.svg" alt="StepCOVNet End-to-End Architecture" width="100%" />
</p>

## Quick Start

### 1. Install

```bash
git clone https://github.com/cpuguy96/StepCOVNet.git
cd StepCOVNet
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install .             # Development extras: pip install .[dev]
```

### 2. Generate Charts

**CLI (exports a ready-to-play song folder):**

```bash
python scripts/generate.py \
  --preset champion \
  --audio_path "path/to/song.mp3" \
  --all_difficulties \
  --output_dir "output/StepMania_Songs"
```

Pass `--preset fast` for the lightweight `1m + 1m` solo bundle, `--list_presets` to inspect local bundles under `configs/generation/`, or omit `--preset` to auto-download default single models. Pass `--output_file song.sm` (or `.txt` for [`SMDataTools`](https://github.com/jhaco/SMDataTools)) for a single file instead of a folder. Promote a verified E2E run into a preset with `python scripts/promote_champion.py --from_e2e_json <eval_e2e.json> --name champion --set_default`.

**Desktop GUI / Windows Executable:**

```bash
python scripts/generate_ui.py
```

Or download the pre-built Windows app: [generate_ui.zip (Google Drive)](https://drive.google.com/file/d/1BmvUCW4fvW8ERkW7_AseaDYq5AhKEF6e/view?usp=drive_link). Leave the model paths blank to auto-download default weights.

<details>
<summary>Full CLI reference (<code>scripts/generate.py</code>)</summary>

| Argument | Description |
| :--- | :--- |
| `--audio_path` | Input audio file (`.mp3`, `.wav`, `.ogg`, `.flac`) *(required)* |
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
| `--selection_temperature` | Sampling temperature for arrow selection (default `0.9`) |
| `--selection_top_p` | Nucleus sampling `top_p` threshold (default `0.9`) |
| `--selection_rep_penalty` | Repetition penalty factor during arrow decoding (default `1.07`) |
| `--seed` | Random seed for reproducible generation (default `42`) |
| `--device` | Compute device (`auto`, `cuda`, `tpu`, `xla`, `mps`, `cpu`) |

</details>

<details>
<summary>Building the standalone Windows executable</summary>

```bash
pip install -e .
pip install ".[build,ssl]"
python scripts/build_generate_ui_binary.py  # or: pyinstaller scripts/generate_ui.spec
```

Outputs a self-contained binary under `dist/` (e.g., `dist/generate_ui.exe`).

</details>

## Training & Evaluation

### 1. Prepare a Dataset

Convert raw StepMania packs under `data/raw_data/` into JSON manifests (see [DATASET_PREP_PIPELINE.md](docs/research/DATASET_PREP_PIPELINE.md)):

```bash
pip install -e .
python scripts/preprocess_dataset.py --input-dir data/raw_data --output-dir data/final_data --workers 8
python scripts/build_training_index.py --output-dir data/final_data --overwrite
```

### 2. Extract Audio Features

```bash
python scripts/extract_mert_features.py --training_index_path data/final_data/training_index.json --beside_audio --device cuda --skip_existing
python scripts/extract_beat_this_features.py --training_index_path data/final_data/training_index.json --device cuda --skip_existing
python scripts/extract_stems48_features.py --training_index_paths data/final_data/training_index.json --device cuda --skip_existing
```

### 3. Train & Evaluate Models

```bash
# Stage 1: Step timing
python scripts/train_itgpt_placement.py --config configs/baselines/itgpt_mert_placement_fraxtil_orig_128ep.json
python scripts/eval_itgpt_placement.py --config configs/baselines/itgpt_mert_placement_fraxtil_orig_128ep.json --diagnose_grounding

# Stage 2: Arrow selection
python scripts/train_selection.py --config configs/baselines/ddc_selection_256u_allpad_plateau80.json
python scripts/eval_selection.py --checkpoint models/selection/.../best.pt --diagnose_grounding --diagnose_freerun

# End-to-end audio-to-chart benchmark
python scripts/eval_e2e_charts.py --training_index_paths data/final_data/training_index.json --split val --output experiments/e2e/eval_check/eval_e2e.json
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

Pass `--tpu V5E1` with `--extra-args "--device tpu"` to target Colab TPUs. On Windows, scripts with GPU dispatch automatically forward CUDA jobs to WSL (`bash scripts/wsl_ensure_env.sh`).

## Project Layout

```text
StepCOVNet/
├── AGENTS.md                   # Agent & docs entry point
├── LICENSE                     # Apache 2.0 license
├── README.md
├── pre_submit.py               # Local CI checks (ruff, pyright, pytest, notebooks)
├── configs/                    # JSON experiment & generation presets
├── docs/                       # Architecture docs & research notes
├── resources/                  # Demo assets
├── scripts/                    # Thin CLI launchers (generate, preprocess, train, eval, colab)
├── tools/                      # Dev, CI, sync & scoreboard utilities
├── src/stepcovnet/
│   ├── baselines/              # Frozen DDC & DDCL placement baselines
│   ├── beat_tracking/          # BeatGrid, Beat This! & librosa backends, lattice & snapping
│   ├── core/                   # Shared primitives, metrics & audio cache
│   ├── dataset_prep/           # Raw pack preprocessing, timing segments & manifests
│   ├── e2e_eval/               # End-to-end audio-to-chart evaluation & attribution
│   ├── generator/              # End-to-end .sm / folder / .txt export, CLI, UI & presets
│   ├── onset_events/           # Onset timing matching & F1 metrics
│   ├── runtime/                # Shared CUDA / TPU / MPS / CPU & compile helpers
│   ├── slot48/                 # Shared 48-slot beat-grid dataset caching & evaluation
│   ├── ssl/                    # Self-supervised audio feature extraction & caching
│   ├── stacking/               # Stage-2 ensembling & causal GRU meta-stacker
│   ├── stage1/                 # Stage-1 step placement models & trainers
│   └── stage2/                 # Stage-2 arrow selection models, decoding & playability
└── tests/                      # Unit & integration tests
```

*Gitignored local workspace directories created during training/data prep: `data/`, `models/`, `models_wsl/`, `callbacks/`, `experiments/`.*

## Contributing

Contributions are welcome! Fork the repo, branch from `master`, and run the local CI gate before opening a PR:

```bash
python pre_submit.py --fast                     # Quick static checks (ruff + pyright)
python pre_submit.py --skip-install --no-cov    # Full CI mirror before push
python scripts/install_git_hooks.py             # Tracked pre-push CI parity hook
```

WSL GPU & fast ext4 workspace (Windows/WSL2): `bash scripts/wsl_setup_ext4_workspace.sh` (or `bash scripts/wsl_ensure_env.sh && source scripts/wsl_gpu_env.sh`).

## Credits

- **Research & Architectures:** [Dance Dance Convolution](https://arxiv.org/pdf/1703.06891.pdf), [DDCL](https://arxiv.org/abs/2507.01644), and [ITGPT](https://arxiv.org/abs/2607.14148)
- **Neural Beat Tracking:** Adapted from [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter, & Widmer, ISMIR 2024; MIT License)
- **Legacy Onset Foundation:** Derived from [musical-onset-efficient](https://github.com/ronggong/musical-onset-efficient)
- **Collaboration:** Special thanks to [Jhaco](https://github.com/jhaco) for support and collaboration

## License

Licensed under the [Apache 2.0 License](LICENSE).
