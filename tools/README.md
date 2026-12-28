# Repository Utilities (`tools/`)

Repo-only developer, CI, release, research-plotting, and autoresearch automation packages.

> **Architecture boundary:** `tools/` is **not** packaged into the `stepcovnet` wheel (`pyproject.toml` packages only `src/stepcovnet/`). Keep production library code under `src/stepcovnet/` free of imports from `tools/`. Thin user-facing launchers live in [`scripts/`](../scripts/) and unit tests live under [`tests/tools/`](../tests/tools/).

## Packages

| Package | Role | Key Modules |
| --- | --- | --- |
| [`tools/ci/`](ci/) | Local CI, GitHub Actions & static audits | `audit_coverage_ratchet.py`, `audit_test_mocks.py`, `audit_pragma_hygiene.py`, `audit_file_sizes.py`, `audit_magic_math.py`, `audit_workflows.py`, `audit_train_log_perf.py`, `audit_config_vs_champion.py`, `check_github_ci.py`, `install_git_hooks.py`, `pre_submit_cov.py`, `pre_submit_ext4.py` |
| [`tools/release/`](release/) | Native installers, portable bundles & weights publishing | `build_portable_bundle.py`, `windows_installer.py`, `windows_msix.py`, `windows_signing.py`, `ms_store_publish.py`, `unix_installers.py`, `linux_appimage_runtime.py`, `appimage_zsync.py`, `promote_champion.py`, `preset_staging.py`, `sync_generation_models.py`, `workspace_drive_sync.py`, `workspace_drive_timer.py`, `publish_weights_release.py`, `release_notes.py` |
| [`tools/research/`](research/) | Paper figure builders, scoreboards & data plots | `generate_paper_figures.py`, `paper_figures_*.py`, `e2e_scoreboard.py`, `itgpt_scoreboard.py`, `selection_scoreboard.py`, `logit_sandbox.py`, `check_chart_validity.py`, `visualize_arrow_data.py`, `colab_e2e_eval_job.py`, `colab_extract_job.py` |
| [`tools/campaign/`](campaign/) | Autoresearch campaign ratchet & live monitoring | `campaign_ratchet.py`, `compare_autoresearch_run.py`, `harvest_selection_run.py`, `live_dashboard.py`, `train_early_kill.py`, `watch_run_perf.py`, `worktree_evolve.py` |
| [`tools/agent/`](agent/) | Agent rule/skill evals, doc index sync & status | `audit_agent_brain.py`, `audit_journal_receipts.py`, `audit_swarm_burn.py`, `eval_agent_setup.py`, `run_agent_eval.py`, `project_status.py`, `rsi_hook.py`, `sync_doc_indexes.py` |

Shared repository root and helper utilities live in [`tools/common.py`](common.py).

## Common Commands

Invoke via the matching thin launchers under [`scripts/`](../scripts/) (see [scripts/README.md](../scripts/README.md)):

```bash
python scripts/generate_paper_figures.py   # Rebuild paper/figures/F1..F7
python scripts/build_portable_bundle.py    # Build portable desktop uv bundle
python scripts/check_github_ci.py --wait   # Poll GitHub Actions CI status
python scripts/sync_doc_indexes.py         # Sync sharded EXP/NOTE/JRN indexes
python scripts/project_status.py           # Print current research phase & status
```
