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

- **Drop-in playable `.sm` song packs** — exports downbeat-aligned StepMania simfiles with copied audio, embedded `#JACKET` art, chorus `#SAMPLESTART` previews, metadata tags, and optional 5-difficulty packs (`Beginner`–`Challenge`) in a single pass.
- **Built-in neural beat tracking** — self-contained pure-PyTorch **Beat This!** (ISMIR 2024) tracker with attack-transient beat snapping, bar-phase alignment, and automatic offline `librosa` fallback.
- **Two-stage MERT-grounded pipeline** — Stage-1 48-slot placement (`0.8204` ±20 ms `evF1`, `101%` of oracle `.sm` beats on Fraxtil) paired with Stage-2 step selection (`DDCL` / `ITGPT` / `DDC`) enforcing causal 4-panel hold validity (`0` hold violations, `0` doublesteps).
- **CLI, Desktop GUI & Cloud Accelerators** — runs locally on CUDA, Apple MPS, CPU, or remotely on Google Colab GPUs and TPUs (`torch_tpu` & `torch_xla`).

## Architecture

```mermaid
flowchart LR
    A["Raw Audio (.mp3 / .ogg / .flac / .wav)"] --> B["Beat This! + Transient Snap"]
    B --> C["MERT-v1-95M Cache (SHA-256)"]
    C --> D["Stage-1 Placement (48-slot ITGPT / DDCL)"]
    D --> E["Stage-2 Selection (DDCL / ITGPT / DDC + Hold Mask)"]
    E --> F["Playable .sm Song Folder"]
```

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

**CLI (recommended — exports a ready-to-play song pack folder):**

```bash
python scripts/generate.py \
  --audio_path "path/to/song.mp3" \
  --all_difficulties \
  --output_dir "output/StepMania_Songs"
```

Pass `--output_file song.sm` (or `.txt` for [`SMDataTools`](https://github.com/jhaco/SMDataTools)) for a standalone file instead of a song folder. Pretrained checkpoints and **Beat This!** weights (`77 MB`) download and cache automatically when omitted, and MERT features are cached by audio SHA-256 hash so re-runs with new difficulty or threshold settings are instant.

**Desktop GUI / Windows Executable:**

```bash
python scripts/generate_ui.py
```

Or download the pre-built standalone Windows bundle: [generate_ui.zip (Google Drive)](https://drive.google.com/file/d/1BmvUCW4fvW8ERkW7_AseaDYq5AhKEF6e/view?usp=drive_link). Leave the model fields blank to auto-download default checkpoints.

<details>
<summary>Full CLI reference (<code>scripts/generate.py</code>)</summary>

| Argument | Description |
| :--- | :--- |
| `--audio_path` | Input audio file (`.mp3`, `.wav`, `.ogg`, `.flac`) *(required)* |
| `--output_dir` | Export playable StepMania folder (`<output_dir>/<song_title>/`) with `.sm`, audio, and `#JACKET` |
| `--output_file` | Write a single chart file (`.sm` or `.txt`); required unless `--output_dir` is set |
| `--song_title` | Override song title (defaults to embedded audio title tag or filename) |
| `--bpm` | Override song BPM (estimated automatically when omitted) |
| `--onset_model_path` | Path to a Stage-1 ITGPT-MERT 48-slot or legacy dense onset `.pt` checkpoint |
| `--arrow_model_path` | Path to a Stage-2 selection (`DDCL`/`ITGPT`/`DDC`) or legacy arrow `.pt` checkpoint |
| `--all_difficulties` | Generate a BPM-adaptive 5-difficulty pack (`Beginner`–`Challenge`) in one pass |
| `--target_density` | Target average steps/beat for density-conditioned Stage-1 checkpoints (default `2.0`) |
| `--meter` | Difficulty meter for meter-conditioned checkpoints and `.sm` headers (default `10`) |
| `--threshold` | Onset probability threshold (default `0.5`) |
| `--beat_tracker` | Beat tracker backend: `auto` (`beat_this` + `librosa` fallback), `beat_this`, `librosa` |
| `--snap_beats` / `--no-snap_beats` | Align tracked beats to attack transients via constant song offset (default on) |
| `--mert_cache` / `--no-mert_cache` | Cache extracted MERT features by audio SHA-256 hash (default on) |
| `--use_post_processing` | Peak-picking post-processing for legacy dense onset models (default `False`) |
| `--selection_greedy` | Use greedy argmax decoding for Stage-2 selection (default nucleus sampling) |
| `--selection_temperature` | Sampling temperature for Stage-2 selection (default `1.0`) |
| `--selection_top_p` | Nucleus sampling `top_p` for Stage-2 selection (default `0.9`) |
| `--selection_rep_penalty` | ITGPT n-gram repetition penalty base for Stage-2 selection (default `1.07`) |
| `--seed` | Random seed for Stage-2 selection decoding (default `42`) |
| `--device` | Compute device (`auto`, `cuda`, `tpu`, `xla`, `mps`, `cpu`) |

</details>

<details>
<summary>Building the standalone Windows executable</summary>

```bash
pip install -e .
pip install .[build]
python scripts/build_generate_ui_binary.py  # or: pyinstaller scripts/generate_ui.spec
```

Outputs a self-contained binary under `dist/` (e.g., `dist/generate_ui.exe`).

</details>

## Training & Evaluation

### 1. Prepare a Dataset

Preprocess raw StepMania packs under `data/raw_data/` into nested `{bundle}/{song}/` directories and build `training_index.json` (see [DATASET_PREP_PIPELINE.md](docs/research/DATASET_PREP_PIPELINE.md)):

```bash
pip install -e .
python scripts/preprocess_dataset.py --input-dir data/raw_data --output-dir data/final_data --workers 8
python scripts/build_training_index.py --output-dir data/final_data --overwrite
```

### 2. Extract MERT Features

```bash
python scripts/extract_mert_features.py --data_root data/final_data --device cuda
```

### 3. Train & Evaluate Stage-1 / Stage-2 Models

```bash
# Stage-1: 48-slot ITGPT-MERT step placement
python scripts/train_itgpt_placement.py \
  --config configs/ddc/itgpt_mert_placement_final_full_cosine32_l2_6_10_16_ema_density_specaug_keep0_beataux015_finedice003_pw115_silneg002.json

# Stage-2: Step selection (DDCL-MERT / ITGPT-MERT / DDC-LSTM)
python scripts/train_selection.py --config configs/selection/ddc_selection_256u_allpad_plateau80.json
python scripts/eval_selection.py --checkpoint models/selection/.../best.pt --diagnose_grounding --diagnose_freerun
```

### 4. Remote Training on Google Colab (GPU / TPU)

```bash
# GPU (L4, T4, A100) or TPU (V5E1, V6E1)
bash scripts/colab_run_remote.sh \
  --session exp1 --tpu V5E1 --run-name itgpt_tpu \
  --script scripts/train_selection.py \
  --config configs/selection/itgpt_mert_pad_ft_fraxtil_orig.json \
  --datasets literature_fraxtil_orig__meta,literature_fraxtil_orig__mert_l2_6_10_16 \
  --extra-args "--device tpu"
```

On Windows, scripts using the GPU dispatch helper automatically forward CUDA workloads to WSL (`bash scripts/wsl_ensure_env.sh` to set up — see [project-layout.md](docs/agents/project-layout.md)).

<details>
<summary>Legacy <code>data/v2</code> layout & dense frame baselines</summary>

Pre-converted legacy audio + `.txt` charts (`train/` / `val/`) are archived on [Google Drive](https://drive.google.com/file/d/1YszVRR82hH3nRpp5zAeLrApjiWSxtxvD/view?usp=drive_link), or can be converted manually with [`SMDataTools`](https://github.com/jhaco/SMDataTools).

```bash
python scripts/train_onset.py --train_data_dir data/v2/train --val_data_dir data/v2/val --model_output_dir models/onset --epochs 20
python scripts/train_arrow.py --train_data_dir data/v2/train --val_data_dir data/v2/val --model_output_dir models/arrow --epochs 20
```

</details>

## Project Layout

```text
StepCOVNet/
├── AGENTS.md                  # Agent documentation map
├── LICENSE                    # Apache 2.0 license
├── README.md
├── pre_submit.py              # Local CI mirror (ruff, pyright, pytest, notebooks)
├── configs/                   # JSON experiment configs (ddc/, selection/, dense/, event/, ...)
├── docs/                      # Research notes, metrics specs & architecture docs
├── resources/                 # Demo assets (README header GIF)
├── scripts/                   # CLI entry points (generate, preprocess, train, eval, colab)
├── src/stepcovnet/
│   ├── beat_this_model.py     # Pure-PyTorch Beat This! tracker
│   ├── beat_tracking.py       # BeatGrid, transient snapping & raw-audio inference
│   ├── generator.py           # End-to-end .sm / folder / .txt chart export
│   ├── runtime.py             # Shared CUDA / TPU (torch_tpu & XLA) / MPS / CPU utilities
│   ├── dataset_prep/          # Raw simfile packs → final_data manifests
│   ├── ddc/, ddcl/, itgpt/    # Stage-1 placement architectures & evaluators
│   ├── selection/             # Stage-2 step selection (DDC, DDCL, ITGPT, playability)
│   └── core/                  # Legacy dense onset, arrow & ONNX export modules
└── tests/                     # Unit & integration test suite
```

*Gitignored local workspace directories created during training/data prep: `data/`, `models/`, `models_wsl/`, `callbacks/`, `experiments/`.*

## Contributing

Contributions are welcome! Fork the repo, branch from `master`, and run the local CI gate before opening a PR:

```bash
python pre_submit.py --fast          # Quick static checks (ruff + pyright)
python pre_submit.py --skip-install  # Full CI mirror before push
```

Optional commit hook: `pre-commit install --install-hooks --hook-type pre-commit`.
WSL GPU setup (Windows): `bash scripts/wsl_ensure_env.sh && source scripts/wsl_gpu_env.sh`.

## Credits

- **Core Research & Architectures:** [Dance Dance Convolution](https://arxiv.org/pdf/1703.06891.pdf), [DDCL](https://arxiv.org/abs/2507.01644), and [ITGPT](https://arxiv.org/abs/2607.14148)
- **Neural Beat Tracking:** Adapted from [Beat This!](https://github.com/CPJKU/beat_this) (Foscarin, Schlüter, & Widmer, ISMIR 2024; MIT License)
- **Legacy Onset Foundation:** Derived from [musical-onset-efficient](https://github.com/ronggong/musical-onset-efficient)
- **Collaboration:** Special thanks to [Jhaco](https://github.com/jhaco) for support and collaboration

## License

Licensed under the [Apache 2.0 License](LICENSE).
