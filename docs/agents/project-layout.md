# Project layout

**When to read:** Locating code, configs, scripts, web/deploy apps, or model artifacts. Routed from [AGENTS.md](../../AGENTS.md).

---

## Environment conventions

Commands assume **repository root** as the working directory. See [python-env.md](../../.agents/rules/python-env.md) for Windows vs WSL vs cloud-VM Python executables, `_tmp/`/`logs/` scratch paths, and `pre_submit.py`. Checkpoints and TensorBoard roots (`models_wsl/`, `callbacks/`) are repo-relative and gitignored.

---

## Source

| Path | Contents |
| ---- | -------- |
| `src/stepcovnet/core/` | Zero-dependency primitives (`constants`, `serde`, `metrics`, `ood_firewall`, `hold_duration`, `convlstm`, `multiscale_logmel`, `peak_pick`, `audio_cache`, `wsl_gpu`) |
| `src/stepcovnet/nn/` | Shared PyTorch building blocks (`norms`, `transformer`, `gla`, `deltanet`) used across Stage-1 and Stage-2 |
| `src/stepcovnet/slot48/` | Shared 48-slot beat-grid representation, dataset cache/charts, beat features, extraction CLIs (`spectral48`, `stems48`, `struct_bar`, `transient`), `pack_audit`, `placement_common`, and `M-slot48` evaluation |
| `src/stepcovnet/runtime/` | Shared PyTorch device, seeding, AMP/TF32, EMA, LR, and lazy SummaryWriter helpers |
| `src/stepcovnet/ssl/` | Self-supervised audio backbone extraction & caching (`cache`, `backbones`, `mert`, `features`, `extract_cli`) |
| `src/stepcovnet/dataset_prep/` | Raw simfile → `final_data` preprocessing, `timing_engine`, `timing_convert`, `training_index`, `training_loader`, and `pairing` |
| `src/stepcovnet/onset_events/` | Shared onset timing matching and F1 metrics (`charts.py`, `matching.py`, `metrics.py`) |
| `src/stepcovnet/beat_tracking/` | `BeatGrid`, Beat This! (`beat_this/`) & `librosa` backends, `regularize/`, lattice fitting, and transient snapping |
| `src/stepcovnet/baselines/ddc/` | Frozen DDC C-LSTM placement baseline (`donahue2017ddc`, `M-ddc-20ms`) |
| `src/stepcovnet/baselines/ddcl/` | Frozen DDCL ConvLSTM placement baseline (`omalley2025ddcl`, `M-slot48`) |
| `src/stepcovnet/stage1/` | Stage-1 beat-slot onset placement (`models/baselines/`, `models/families/`, `datasets/`, `evaluation/`, `trainers/`, `inference/`) |
| `src/stepcovnet/stage2/` | Stage-2 autoregressive step selection (`models/baselines/`, `models/families/`, `kind_planner/`, `rloo/`, `datasets/`, `evaluation/sampling/`, `trainers.py`) |
| `src/stepcovnet/stacking/` | Stage-2 ensemble OOF routing (`ensemble/`) and causal GRU meta-stacker (`meta_stacker/`, `meta_stacker_features/`, `meta_stacker_training/`) |
| `src/stepcovnet/musicality/` | Reference-free choreography & audio-coupled musicality (`audio`, `flavor`, `metrics`, `s2a`, `verifier`) shared by `generator/` and `e2e_eval/` |
| `src/stepcovnet/e2e_eval/` | End-to-end audio-to-chart evaluation, Stage-1 caching, guardrails, `audits/`, `forensics/`, `sweeps/`, and `scoreboard.py` |
| `src/stepcovnet/generator/` | Chart generation pipeline, `pack_art/`, `best_of_n_rerank`, CLI (`cli.py`), and versioned bundle presets (`presets.py`) |
| `src/stepcovnet/desktop/` | Desktop Studio pywebview shell (`api`, `window`, `launch`, `jobs`, `models`, `accel`, `dialogs`, `sm`, `state`, `ui_app`, `ui_runner`) and bundled `ui_dist/` |

See [PIPELINE_ARCHITECTURE.md](../research/PIPELINE_ARCHITECTURE.md) for the full mapping.

---

## Web, Desktop UI, and Cloud Deploy

| Path | Role |
| ---- | ---- |
| `web/src/` | Public Astro marketing/paper/download website (`pages/`, `layouts/`, `components/`, `components/chart/`) |
| `web/worker/` | Native Cloudflare Worker API router (`index.ts`, `routes/download.ts`, `routes/jobs.ts`, `lib/rateLimit.ts`) |
| `web/desktop/` | Vite + React Desktop Studio frontend bundled into `src/stepcovnet/desktop/ui_dist/` |
| `deploy/modal/` | Serverless Modal two-tier backend (CPU FastAPI ingress + preloaded L4 GPU worker) |

---

## Scripts, tools, and configs

| Path | Role |
| ---- | ---- |
| `scripts/` | Thin CLI launchers delegating to `src/stepcovnet/` or `tools/` (never imported by tests) |
| `tools/` | Repo-only utilities (tested under `tests/tools/`, not packaged in the wheel): `tools/ci/` (audits, GitHub CI, pre-submit helpers), `tools/agent/` (RSI hooks, agent evals, doc sync, status), `tools/campaign/` (campaign ratchet, worktree evolve, live dashboard), `tools/release/` (portable bundles, installers, weights mirror, champion promotion), and `tools/research/` (scoreboards, paper figures, logit sandbox, arrow plots) |
| `scripts/preprocess_dataset.py` | Raw simfile packs → nested prepared corpora |
| `scripts/build_training_index.py` | Train/val split manifest (`training_index.json`) |
| `scripts/build_training_index_standard.py` | Filter manifest to standard difficulties (`training_index_standard.json`) |
| `scripts/build_training_index_subset.py` | Deterministic fixed-size train/val subset manifests |
| `scripts/extract_mert_features.py` | Extract `*.mert*.npy` SSL feature caches beside audio |
| `scripts/extract_beat_this_features.py` | Extract 50 Hz `*.beat_this_act.npy` Beat This! activations beside audio |
| `scripts/eval_e2e_charts.py` | End-to-end audio-to-StepMania benchmark & stage-blame attribution CLI |
| `scripts/e2e_scoreboard.py` | Ranked E2E scoreboard, Pareto frontier, and Before-vs-After diff CLI |
| `scripts/promote_champion.py` | Stamp/update versioned generation presets under `configs/generation/` (`tools/release/promote_champion.py`) |
| `scripts/sync_generation_models.py` | Sync generation preset `.pt` weights (`configs/generation/*.json`) via `rclone` with SHA-256 verification (`tools/release/sync_generation_models.py`) |
| `scripts/sync_doc_indexes.py` | Sync `<=20`-row `EXP`/`NOTE`/`JRN` hot indexes + `INDEX_ARCHIVE.md` from sharded files (`tools/agent/sync_doc_indexes.py`) |
| `configs/` | JSON experiment configs — see [configs/README.md](../../configs/README.md) |
| `configs/baselines/` | Frozen paper baseline configs (`DDC`, `DDCL`, original `ITGPT`) |
| `configs/stage1/` | Active Stage-1 placement champions, family templates, and canonical ladder/full configs |
| `configs/stage2/` | Active Stage-2 step selection champions and K4/GLA/DeltaNet/ITGPT/DDCL family templates |
| `configs/generation/` | Versioned generation model presets (`default.json`, `champion.json`, `fast.json`) |

**Common entry points → skill:**

| Script | Skill |
| ------ | ----- |
| `scripts/train_itgpt_placement.py` | [wsl-gpu-stepcovnet](../../.agents/skills/wsl-gpu-stepcovnet/SKILL.md) · [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) |
| `scripts/train_ddcl_placement.py` | [wsl-gpu-stepcovnet](../../.agents/skills/wsl-gpu-stepcovnet/SKILL.md) |
| `scripts/train_ddc_placement.py` | [wsl-gpu-stepcovnet](../../.agents/skills/wsl-gpu-stepcovnet/SKILL.md) |
| `scripts/train_selection.py` · `scripts/eval_selection.py` | [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [wsl-gpu-stepcovnet](../../.agents/skills/wsl-gpu-stepcovnet/SKILL.md) |

---

## Data and models

| Path | Role |
| ---- | ---- |
| `data/v2/` | Legacy audio + `.txt` charts (train/val/test) |
| `data/raw_data/` | Downloaded StepMania packs (input to `dataset_prep`) |
| `data/literature_fraxtil_orig/` | Prepared Dataset A (original Fraxtil, 90 songs / 463 charts, 450 standard) |
| `data/literature_fraxtil_exp/` | Prepared Dataset B (expanded Fraxtil, 222 songs / 747 charts, 722 standard) |
| `data/final_data/` | Prepared transfer corpus (`{bundle}/{id}/*.chart.json` + audio; **1942** chart rows locally; `training_index.json` for train/val) |
| `models_wsl/` | WSL-trained checkpoints (gitignored patterns may apply) |
| `callbacks/` | TensorBoard / checkpoint roots |
| `logs/` | Local command captures (gitignored) — not repo-root `tmp_*` |
| `_tmp/` | Disposable scratch files (gitignored); delete when task ends |

---

## Docs

| Path | Role |
| ---- | ---- |
| `docs/research/` | Lab notebook (`EXPERIMENT_LOG.md`, `DISCUSSION_NOTES.md`, `PAPER_LEDGER.md`, `PIPELINE_ARCHITECTURE.md`) |
| `docs/research/archive/` | Superseded research plans |
| `docs/agents/project-layout.md` | Repo layout (this file) |
| `docs/agents/self-journal.md` | Agent process receipt journal hot index (`JRN-…`; sharded under `docs/agents/journal/`) |
| `.agents/rules/` | Declarative rules (`model_decision` and file-scoped `glob` / `paths`) |
| `.agents/skills/` | Agent Skills playbooks (`SKILL.md`) + local `evals/suite.json` (gitignored; scored by `scripts/eval_agent_setup.py`) |
| `AGENTS.md` · `CLAUDE.md` (repo root) | Harness-neutral entry router (`CLAUDE.md` delegates via `@AGENTS.md`) |
