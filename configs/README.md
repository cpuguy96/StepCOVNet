# Experiment configs

JSON configs for training, eval, and smoke runs. Paths are repo-relative; pass to `--config` on scripts.

## Layout

| Directory / File | Track | Contents |
| ---------------- | ----- | -------- |
| [`baselines/`](baselines/) | Frozen paper baselines | DDC, DDCL, and original ITGPT Fraxtil/All-PAD baseline & smoke configs |
| [`stage1/`](stage1/) | Active Stage-1 placement | Current Stage-1 champions, family templates (`s1_*`), and canonical ladder/full configs |
| [`stage2/`](stage2/) | Active Stage-2 step selection | Current Stage-2 champions and active K4/GLA/DeltaNet/ITGPT/DDCL family templates |
| [`generation/`](generation/) | Versioned generation presets | `default.json` pointer, `champion.json`, `fast.json`, and `priors/` calibration assets |
| [`release/`](release/) | Public release copy | Curated Microsoft Store listing (`ms_store_listing.json`) synced by `tools/release/ms_store_publish.py` and `release-desktop.yml` |
| [`eval/`](eval/) | End-to-end & OOD benchmarks | Frozen multi-genre, Sweet Arrows, Cute Charts, and All-PAD preset-driven multi-suite specs for `scripts/colab_e2e_eval_job.py` (which invokes `scripts/eval_e2e_charts.py` per suite) |
| [`ci/`](ci/) | CI hygiene baselines | `coverage_ratchet.json`, `mock_hygiene_baseline.json`, and `pragma_hygiene_baseline.json` |
| [`agent_eval.json`](agent_eval.json) · [`rsi_harness.json`](rsi_harness.json) | Agent eval & campaign budgets | Agent eval config (`scripts/eval_agent_setup.py`, `scripts/run_agent_eval.py`) and campaign/swarm budgets (`scripts/campaign_ratchet.py`, `scripts/audit_swarm_burn.py`) |

## Common entry points

| Goal | Config |
| ---- | ------ |
| ITGPT placement on original Fraxtil | `configs/baselines/itgpt_mert_placement_fraxtil_orig_128ep.json` |
| DDCL placement on original Fraxtil | `configs/baselines/ddcl_placement_fraxtil.json` |
| DDC placement on original Fraxtil | `configs/baselines/placement_fraxtil.json` |
| Stage-2 DDC selection (`All-PAD`) | `configs/baselines/ddc_selection_256u_allpad_plateau80.json` |
| Stage-2 ITGPT selection (`Fraxtil`) | `configs/baselines/itgpt_mert_pad_ft_fraxtil_orig.json` |
| Generation champion preset (`CLI` / `UI`, 18 choreography models · Best-of-8) | `configs/generation/champion.json` (`--preset default` / `--preset champion`) |
| Generation fast preset (`CLI` / `UI`, 3 choreography models · shared ensemble-distilled Stage 1 & 2B + solo Stage 2A · Single take) | `configs/generation/fast.json` (`--preset fast`) |
| Sync preset `.pt` weights across machines | `python scripts/sync_generation_models.py --push` / `--pull` / `--verify` |

## Onset timing metrics

See **[docs/research/ONSET_METRICS.md](../docs/research/ONSET_METRICS.md)** for `M-slot48`, `M-ddc-20ms`, `M-event-20ms`, `M-grounding`, and `timing_match`.

## Migration notes

Historical `configs/ddc/*.json` and `configs/selection/*.json` paths were partitioned into `configs/baselines/`, `configs/stage1/`, and `configs/stage2/`; 498 superseded historical sweep JSONs were pruned from `HEAD` and remain recoverable via git history (`git show 9f921d84:...`). Historical `EXPERIMENT_LOG.md` entries keep old paths as written at run time.
