# `src/stepcovnet/` Package Architecture

`stepcovnet` is organized into **13 packages** with a strict downward dependency DAG enforced mechanically in CI by [tests/import_hygiene_test.py](../../tests/import_hygiene_test.py) (`test_package_architecture_dag_import_boundaries`).

## Dependency Layers

```text
Layer 4 (Orchestration & E2E)
  generator/        e2e_eval/
        │               │
        ▼               ▼
Layer 3 (Active Modeling & Stacking)
  stage1/           stage2/           stacking/
        │               │                 │
        └───────┬───────┴─────────────────┘
                ▼
Layer 2 (Beat Tracking & Frozen Paper Baselines)
  beat_tracking/    baselines/{ddc,ddcl}/   (isolated — never imported by Layer 3/4)
        │               │
        └───────┬───────┘
                ▼
Layer 1 (Leaf Foundations)
  slot48/   runtime/   ssl/   dataset_prep/   onset_events/
                │
                ▼
Layer 0 (Zero-internal-dependency Core)
  core/
```

## Package Map

### Layer 0–1: Leaf Foundations

| Package | Responsibility |
| --- | --- |
| `core/` | Shared zero-internal-dependency primitives (`audio_cache`, `convlstm`, `hold_duration`, `multiscale_logmel`, `peak_pick`, `serde`, metrics, chart I/O). Must not import any other `stepcovnet.*` package. |
| `slot48/` | Shared 48-slot beat-grid constants, dataset caching (`DdclDatasetConfig`, `DdclChart`), and common placement/evaluation helpers. |
| `runtime/` | Shared device selection (CUDA / TPU / MPS / CPU), `torch.compile`/Inductor configuration, AMP/EMA/LR-schedule utilities. |
| `ssl/` | Self-supervised audio feature extractors and caches (MERT, MuQ, OMAR-RQ). |
| `dataset_prep/` | Raw StepMania pack parsing, audio/chart pairing, timing segment extraction, and manifest builders. |
| `onset_events/` | Event-level onset timing matching (`M-event-20ms`) and F1 metrics. |

### Layer 2: Beat Tracking & Frozen Paper Baselines

| Package | Responsibility |
| --- | --- |
| `beat_tracking/` | `BeatGrid` data structures, Beat This! (`beat_this/`) and `librosa` backends, beat lattice fitting (`regularize/`), and transient snapping. Must not import `stage1/`, `stage2/`, `stacking/`, `generator/`, `e2e_eval/`, or `baselines/`. |
| `baselines/` | Frozen paper-comparison placement baselines (`baselines/ddc/` and `baselines/ddcl/`). Active pipeline packages must not import from `baselines/`. |

### Layer 3: Active Research & Production Models

| Package | Responsibility |
| --- | --- |
| `stage1/` | Stage-1 step placement: `models/baselines/` (original ITGPT), `models/families/` (`conformer`, `unet_deltanet`, `stage1_axial_2d`, `bigla_conformer`, `deltanet_conformer`, `unet_bigla`, `unet_bigru`, `selective_ssm`, `itgpt_v2`), `datasets/`, `trainers/`, `evaluation/`, and `inference/`. |
| `stage2/` | Stage-2 autoregressive arrow selection: `models/baselines/` (`ddc`, `ddcl`, `itgpt`), `models/families/` (`k4_itgpt`, `k4_ddcl`, `gla/`, `deltanet`), `datasets/`, training, playability metrics, and `evaluation/sampling/`. |
| `stacking/` | Stage-2 multi-model ensembling (`ensemble/`), causal GRU meta-stacker (`meta_stacker/`, `meta_stacker_features/`, `meta_stacker_training/`, `meta_stacker_cudagraph.py`). |

### Layer 4: End-to-End Pipelines

| Package | Responsibility |
| --- | --- |
| `e2e_eval/` | End-to-end audio-to-StepMania evaluation, stage-blame attribution, and scoreboard helpers. |
| `generator/` | Full audio → StepMania `.sm` / song folder / `.txt` export pipeline, CLI (`cli.py`), desktop UI (`ui_app.py`), and versioned model bundle presets (`presets.py`, `preset_loading.py`). |

## Further Reading

- Contributor rules & pre-submit gates: [CONTRIBUTING.md](../../CONTRIBUTING.md)
- Script entry points: [scripts/README.md](../../scripts/README.md)
- Experiment & preset configs: [configs/README.md](../../configs/README.md)
