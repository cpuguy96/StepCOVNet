# `src/stepcovnet/` Package Architecture

`stepcovnet` is organized into **16 packages** with a strict downward dependency DAG enforced mechanically in CI by [tests/import_hygiene_test.py](../../tests/import_hygiene_test.py) (`test_package_architecture_dag_import_boundaries`).

## Dependency Layers

```text
Layer 5 (Desktop Studio Backend)
  desktop/
        │
        ▼
Layer 4 (Orchestration & E2E — generator ↛ e2e_eval)
  generator/        e2e_eval/
        │               │
        ▼               ▼
Layer 3.5 (Reference-free Musicality & Verification)
  musicality/
        │
        ▼
Layer 3 (Active Modeling & Stacking — stage1 ⊥ stage2)
  stage1/           stage2/           stacking/
        │               │                 │
        └───────┬───────┴─────────────────┘
                ▼
Layer 2 (Beat Tracking & Frozen Paper Baselines)
  beat_tracking/    baselines/{ddc,ddcl}/   (isolated — never imported by Layer 3–5)
        │               │
        └───────┬───────┘
                ▼
Layer 1 (Leaf Foundations — slot48 → dataset_prep)
  nn/   slot48/   runtime/   ssl/   dataset_prep/   onset_events/
                │
                ▼
Layer 0 (Zero-internal-dependency Core)
  core/
```

## Package Map

### Layer 0–1: Leaf Foundations

| Package | Responsibility |
| --- | --- |
| `core/` | Shared zero-internal-dependency primitives (`audio_cache`, `convlstm`, `hold_duration`, `multiscale_logmel`, `ood_firewall`, `peak_pick`, `serde`, metrics, chart I/O). Must not import any other `stepcovnet.*` package. |
| `nn/` | Shared PyTorch neural building blocks used across Stage-1 and Stage-2 (`norms`, `transformer`, `gla`, `deltanet`). |
| `slot48/` | Shared 48-slot beat-grid constants, dataset caching (`DdclDatasetConfig`, `DdclChart`), feature extraction CLIs (`spectral48`, `stems48`, `struct_bar`, `transient`), `pack_audit`, and `M-slot48` evaluation helpers. |
| `runtime/` | Shared device selection (CUDA / TPU / MPS / CPU), `torch.compile`/Inductor configuration, AMP/EMA/LR-schedule utilities. |
| `ssl/` | Self-supervised audio feature extractors and caches (MERT, MuQ, OMAR-RQ). |
| `dataset_prep/` | Raw StepMania pack parsing, audio/chart pairing, timing segment extraction/conversion (`timing_engine`, `timing_convert`), and manifest builders. Must not import `slot48/`. |
| `onset_events/` | Event-level onset timing matching (`M-event-20ms`) and F1 metrics. |

### Layer 2: Beat Tracking & Frozen Paper Baselines

| Package | Responsibility |
| --- | --- |
| `beat_tracking/` | `BeatGrid` data structures, Beat This! (`beat_this/`) and `librosa` backends, beat lattice fitting (`regularize/`), and transient snapping. Must not import `stage1/`, `stage2/`, `stacking/`, `musicality/`, `generator/`, `e2e_eval/`, `desktop/`, or `baselines/`. |
| `baselines/` | Frozen paper-comparison placement baselines (`baselines/ddc/` and `baselines/ddcl/`). Active pipeline packages must not import from `baselines/`. |

### Layer 3: Active Research & Production Models

| Package | Responsibility |
| --- | --- |
| `stage1/` | Stage-1 step placement: `models/baselines/` (original ITGPT), `models/families/` (`conformer`, `unet_deltanet`, `stage1_axial_2d`, `bigla_conformer`, `deltanet_conformer`, `unet_bigla`, `unet_bigru`, `selective_ssm`, `itgpt_v2`), `datasets/`, `trainers/`, `evaluation/`, and `inference/`. Must not import `stage2/`, `e2e_eval/`, `generator/`, or `desktop/`. |
| `stage2/` | Stage-2 autoregressive arrow selection: `models/baselines/` (`ddc`, `ddcl`, `itgpt`), `models/families/` (`k4_itgpt`, `k4_ddcl`, `gla/`), `kind_planner/`, `rloo/`, `datasets/`, training, playability metrics, and `evaluation/sampling/`. Must not import `stage1/`, `e2e_eval/`, `generator/`, or `desktop/`. |
| `stacking/` | Stage-2 multi-model ensembling (`ensemble/`), causal GRU meta-stacker (`meta_stacker/`, `meta_stacker_features/`, `meta_stacker_training/`, `meta_stacker_cudagraph.py`). |

### Layer 3.5–5: Musicality, End-to-End Pipelines & Desktop Studio

| Package | Responsibility |
| --- | --- |
| `musicality/` | Reference-free choreography & audio-coupled musicality (`audio`, `flavor`, `metrics`, `s2a`, `verifier`). Must not import `generator/`, `e2e_eval/`, or `desktop/`. |
| `generator/` | Full audio → StepMania `.sm` / song folder / `.txt` export pipeline, `pack_art/`, `best_of_n_rerank`, CLI (`cli.py`), and versioned model bundle presets (`presets.py`, `preset_loading.py`, `preset_downloads.py`, `preset_sync.py`). Must not import `e2e_eval/` or `desktop/`. |
| `e2e_eval/` | End-to-end audio-to-StepMania evaluation, stage-blame attribution, `audits/`, `forensics/`, `sweeps/`, and scoreboard helpers. Must not import `desktop/`. |
| `desktop/` | Desktop Studio pywebview backend (`api`, `api_security`, `api_static`, `api_routes_core`, `api_routes_models`, `window`, `window_win32`, `launch`, `jobs`, `jobs_models`, `jobs_exec`, `jobs_queue`, `models`, `models_storage`, `models_manage`, `models_download`, `models_overview`, `accel`, `accel_probe`, `dialogs`, `logs`, `online_art`, `online_jobs`, `sm`, `sm_parse`, `state`, `state_media`, `state_prefs`, `ui_app`, `ui_runner`, `updates`) and bundled frontend assets (`ui_dist/`). |

## Further Reading

- Contributor rules & pre-submit gates: [CONTRIBUTING.md](../../CONTRIBUTING.md)
- Script entry points: [scripts/README.md](../../scripts/README.md)
- Experiment & preset configs: [configs/README.md](../../configs/README.md)
- Repo-only utilities: [tools/README.md](../../tools/README.md)
- Test suite & invariant guards: [tests/README.md](../../tests/README.md)
- Website & Desktop Studio UI: [web/README.md](../../web/README.md)
