# Scripts

Portable CLI entry points and shell helpers for StepCOVNet.

> **Architecture note:** Python files in `scripts/` are thin launchers that delegate to `src/stepcovnet/` or `tools/`. Tests must import from `stepcovnet.*` or `tools.*`, never `scripts` (enforced by [tests/import_hygiene_test.py](../tests/import_hygiene_test.py)). When adding a new tracked script, allowlist it in [.gitignore](../.gitignore).

## Chart Generation & Model Presets

| Script | Purpose |
| --- | --- |
| `scripts/generate.py` | End-to-end audio → StepMania `.sm` / song folder / `.txt` generator (`stepcovnet.generator.cli`) |
| `scripts/generate_ui.py` | Desktop GUI chart generator (`stepcovnet.generator.ui_app`) |
| `scripts/build_portable_bundle.py` | Build tiny (~15 MB) portable `uv` desktop bundle (auto CUDA / MPS / CPU on first run) |
| `scripts/build_generate_ui_binary.py` | Build legacy standalone GUI executable via PyInstaller (`scripts/generate_ui.spec`) |
| `scripts/promote_champion.py` | Stamp/update a versioned preset under `configs/generation/` and auto-sync weights |
| `scripts/sync_generation_models.py` | Push, pull, or SHA-256 verify preset `.pt` weights via private `rclone` remote |

## Dataset Preparation & Feature Extraction

| Script | Purpose |
| --- | --- |
| `scripts/preprocess_dataset.py` | Convert raw StepMania packs (`data/raw_data/`) into processed chart/audio pairs |
| `scripts/build_training_index.py` | Build `training_index.json` train/val/test manifests |
| `scripts/build_training_index_standard.py` | Build standard Fraxtil literature split manifests |
| `scripts/build_training_index_subset.py` | Build deterministic fixed-size train/val subset manifests |
| `scripts/backfill_rolls.py` | Backfill StepMania roll annotations in existing datasets |
| `scripts/backfill_timing_segments.py` | Backfill `#BPMS` / `#STOPS` timing segments in existing datasets |
| `scripts/check_chart_validity.py` | Validate processed chart syntax, timing, and playability invariants |
| `scripts/visualize_arrow_data.py` | Summarize and plot arrow-type and timing distributions |
| `scripts/extract_mert_features.py` | Extract SSL audio embeddings (`*.mert*.npy`, `*.muq.npy`, `*.omar*.npy`) beside audio |
| `scripts/extract_beat_this_features.py` | Extract 50 Hz Beat This! beat/downbeat activations (`*.beat_this_act.npy`) |
| `scripts/extract_stems48_features.py` | Extract 48-slot stem transient features (`*.stems48.npy`) |
| `scripts/extract_transient_features.py` | Extract 48-slot spectral transient features |
| `scripts/extract_beat_sync_48slot_features.py` | Extract beat-synchronized 48-slot features |

## Stage-1 Placement (Active)

| Script | Purpose |
| --- | --- |
| `scripts/train_itgpt_placement.py` | Train Stage-1 placement models (`conformer`, `unet_deltanet`, `stage1_axial_2d`, `itgpt`, etc.) |
| `scripts/eval_itgpt_placement.py` | Evaluate Stage-1 checkpoints (`M-slot48`, `M-ddc-20ms`, `M-grounding`) |
| `scripts/eval_raw_audio_onset.py` | Evaluate raw-audio onset placement (Beat This! vs. Oracle beat grids) |
| `scripts/cache_stage1_teacher_probs.py` | Mint Stage-1 knowledge-distillation teacher probability caches |
| `scripts/soup_itgpt_checkpoints.py` | Average compatible Stage-1 checkpoints (model soup) |
| `scripts/diagnose_zero_training.py` | Diagnose zero-grounding / silence-invariance issues in Stage-1 models |
| `scripts/itgpt_scoreboard.py` | Rank and compare Stage-1 runs |

## Stage-2 Step Selection & Stacking (Active)

| Script | Purpose |
| --- | --- |
| `scripts/train_selection.py` | Train Stage-2 autoregressive arrow-selection models (`k4_itgpt`, `k4_gla`, `k4_deltanet`, `k4_ddcl`, `ddcl_convlstm`, etc.) |
| `scripts/eval_selection.py` | Evaluate single Stage-2 checkpoints (teacher-forced + free-run playability & grounding) |
| `scripts/eval_selection_ensemble.py` | Evaluate multi-model Stage-2 ensembles and meta-stackers |
| `scripts/train_selection_meta_stacker.py` | Train the causal GRU `CausalEnsembleMetaStacker` on Stage-2 member logits |
| `scripts/cache_selection_teacher_logits.py` | Mint Stage-2 knowledge-distillation teacher logit caches |
| `scripts/harvest_selection_run.py` | Harvest, evaluate, and cache completed Stage-2 runs |
| `scripts/soup_selection_checkpoints.py` | Average compatible Stage-2 checkpoints (model soup) |
| `scripts/selection_scoreboard.py` | Rank and compare Stage-2 runs |

## Frozen Paper Baselines (`DDC` / `DDCL`)

| Script | Purpose |
| --- | --- |
| `scripts/train_ddc_placement.py` / `scripts/eval_ddc_placement.py` | Train & evaluate frozen DDC placement baseline (`stepcovnet.baselines.ddc`) |
| `scripts/train_ddcl_placement.py` / `scripts/eval_ddcl_placement.py` | Train & evaluate frozen DDCL placement baseline (`stepcovnet.baselines.ddcl`) |

## End-to-End Evaluation & Research Tooling

| Script | Purpose |
| --- | --- |
| `scripts/eval_e2e_charts.py` | End-to-end audio-to-chart benchmark with stage-blame attribution |
| `scripts/e2e_scoreboard.py` | Ranked E2E scoreboard, Pareto frontier, and before/after diffs |
| `scripts/campaign_ratchet.py` | Autoresearch campaign tracking and ratchet reporting |
| `scripts/compare_autoresearch_run.py` | Compare candidate vs. baseline autoresearch runs |
| `scripts/audit_train_log_perf.py` | Audit training logs for GPU/TPU throughput, MFU, compile, and data-wait regressions |
| `scripts/project_status.py` | Print current research phase, active configs, and latest logged runs |

## Colab & WSL Helpers

| Script | Purpose |
| --- | --- |
| `scripts/colab_cloud_bootstrap.sh` | One-command setup for `google-colab-cli` + `rclone` on a fresh Linux/cloud VM |
| `scripts/colab_run_remote.sh` | Launch and monitor Stage-1/Stage-2 training runs on Colab GPUs/TPUs |
| `scripts/colab_mint_teacher_sharded.sh` | Sharded Colab teacher-cache minting |
| `scripts/colab_sync.sh` / `scripts/colab_probe.sh` / `scripts/colab_worktree.sh` | Drive sync, Colab session probing, and parallel worktree helpers |
| `scripts/wsl_ensure_env.sh` / `scripts/wsl_setup_python.sh` / `scripts/wsl_gpu_env.sh` | WSL CUDA Python environment bootstrap and GPU env exports |
| `scripts/wsl_setup_ext4_workspace.sh` | Mirror workspace onto native WSL ext4 for fast I/O |
| `scripts/wsl_run_mert_gpu.sh` / `scripts/wsl_benchmark_mert.sh` / `scripts/wsl_e2e_mert.sh` | Local WSL GPU extraction, benchmarking, and E2E helpers |
| `scripts/wsl_research_train_queue.sh` / `scripts/wsl_scoreboard_50t_100v_pipeline.sh` / `scripts/wsl_common.sh` | Local WSL training queue and pipeline utilities |

## CI, Git Hooks & Repo Hygiene

| Script | Purpose |
| --- | --- |
| `scripts/install_git_hooks.py` | Activate `core.hooksPath = scripts/git_hooks` (`scripts/git_hooks/pre-push`) |
| `scripts/check_github_ci.py` | Deterministic GitHub Actions `Pre-Submit Checks` status & `--wait` poller |
| `scripts/ci_annotations.py` | Emit GitHub Actions annotations from Pyright/JUnit outputs |
| `scripts/audit_file_sizes.py` | Check Python file-size soft hints |
| `scripts/sync_doc_indexes.py` | Sync sharded `EXP`/`NOTE`/`JRN` hot indexes and `INDEX_ARCHIVE.md` files |
| `scripts/audit_agent_brain.py` / `scripts/audit_swarm_burn.py` | Audit `.agents/` rules/skills budgets and swarm telemetry |
| `scripts/eval_agent_setup.py` / `scripts/run_agent_eval.py` / `scripts/rsi_hook.py` | Local agent-setup eval validation, execution, and telemetry scoring |
