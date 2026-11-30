# Agent self-journal

Iterative improvements to agent behavior, process, and conventions on this project. **Not** a substitute for [EXPERIMENT_LOG.md](../research/EXPERIMENT_LOG.md) or [DISCUSSION_NOTES.md](../research/DISCUSSION_NOTES.md) — those hold research findings; this holds **how we work better**.

**Order:** newest entries first (prepend below; keeps latest ~15 entries hot, older receipts archived in [archive/self-journal-2026.md](archive/self-journal-2026.md)).

**Same-turn promotion:** The journal is a receipt, not the fix. Every entry must cite an **Artifact** path (rule, skill, or code) created or updated **in the same turn** before the JRN is written. See [agent-maintenance skill](../../.agents/skills/agent-maintenance/SKILL.md).

## When to prepend

**Immediately** when the user makes a **steering correction** — how you decide, prioritize, run commands, log output, route docs, commit, etc. Do not wait for a long or “substantive” session to end.

**Also** when you discover:

- A mistake that wasted time or produced wrong conclusions
- A fix or workaround that should become default
- A user-established convention worth preserving
- A repeated workflow missing from `.agents/skills/`

**Periodically** during work: after discrete tasks with process lessons, when the same friction recurs, or before switching task areas — journal in the same session; do not defer everything to session end.

Maintenance rule: **artifact first, journal second** in the same turn; link `EXP-…` / `NOTE-…` when relevant.

## Entry format

Insert **at the top** of [Entries](#entries) (below this section):

```markdown
### JRN-YYYYMMDD-NN: Short title

| Field            | Value                                            |
| ---------------- | ------------------------------------------------ |
| **Timestamp**    | YYYY-MM-DD HH:MM:SS (system clock at write time) |
| **Category**     | mistake \| fix \| convention \| skill-gap        |
| **Summary**      | What happened                                    |
| **Artifact**     | Path(s) created or updated (required)            |
| **Action taken** | One line: what the artifact enforces             |
| **Related**      | EXP-…, NOTE-…, skill name                        |
```

---

## Entries (recent 15)

### JRN-20261130-01: Make GitHub Actions CI status polling deterministic

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-30 16:48:54 |
| **Category**     | fix |
| **Summary**      | Polling GitHub Actions after push previously relied on ad-hoc `gh` / `gh.exe` / `curl` guessing and hung on Windows `gh.exe` stdin inside WSL until the user intervened (`"i want this check to be deterministic for github polling. you shoulnd't e guessing on how to figure this out"`). |
| **Artifact**     | `scripts/check_github_ci.py`, `tests/check_github_ci_test.py` (`Code / tests` layer); `.agents/rules/git-and-ci.md` (`model_decision` rule) |
| **Action taken** | Built pure-stdlib `scripts/check_github_ci.py` (deterministic snapshot + `--wait` bounded poller via GitHub REST API, exit codes `0/1/2/3`, detached git stdin, `9` unit tests), updated `.agents/rules/git-and-ci.md` `- **Keep CI green:**` to mandate `python scripts/check_github_ci.py` / `--wait` over guessing `gh`/`gh.exe` or ad-hoc `curl`, and added local eval `beh-git-deterministic-ci-polling` in `.agents/rules/evals/git-and-ci.json`. |
| **Related**      | `git-and-ci.md`, `JRN-20261129-02` |

### JRN-20261129-04: Permanently hold out zombie_maker from all train and val data

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-29 21:33:19 |
| **Category**     | convention |
| **Summary**      | User requested that `zombie_maker` never appear in training or validation data and always remain a held-out evaluation song (`data/final_data/training_index.json` previously placed it in `train`). |
| **Artifact**     | `src/stepcovnet/dataset_prep/constants.py`, `src/stepcovnet/dataset_prep/training_loader.py`, `src/stepcovnet/dataset_prep/training_index.py`, `src/stepcovnet/ddcl/datasets.py`, `src/stepcovnet/selection/datasets.py`, `tests/dataset_prep/training_index_test.py`, `tests/dataset_prep/training_loader_test.py`, `docs/research/DATASET_PREP_PIPELINE.md` (`Code / tests` enforcement layer) |
| **Action taken** | Defined `PERMANENT_HOLDOUT_NORMALIZED_IDS = frozenset({"zombie_maker"})` and filtered it by default across `discover_training_rows`, `build_training_index`, `load_training_index`, `rows_from_index`, `ddcl.datasets.list_split_entries`, and `selection.datasets._filter_index_entries`; stripped `zombie_maker` in-place from local `data/final_data/training_index.json` without reshuffling other splits. |
| **Related**      | `DATASET_PREP_PIPELINE.md` |

### JRN-20261129-03: Shard monolithic log files into hot indexes + per-entry files with size guardrails

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-29 19:57:09 |
| **Category**     | fix |
| **Summary**      | `EXPERIMENT_LOG.md` (`711 KB`), `DISCUSSION_NOTES.md` (`299 KB`), and `self-journal.md` (`81 KB`) had grown into context-bloating monoliths (`§ Current phase` alone hit the `46 KB` single-read cap). |
| **Artifact**     | `scripts/audit_agent_brain.py`, `scripts/project_status.py`, `.agents/rules/docs-and-research.md`, `.agents/skills/{research-session-workflow,agent-maintenance}/SKILL.md`, `tests/audit_agent_brain_test.py` |
| **Action taken** | Split all `168` `EXP` entries into `docs/research/experiments/`, `136` `NOTE` entries into `docs/research/notes/`, historical bullets into `docs/research/archive/PHASE_HISTORY_2026.md`, and `51` older `JRN` receipts into `docs/agents/archive/self-journal-2026.md`; enforced `MAX_HOT_LOG_BYTES = 45_000` & `MAX_CURRENT_PHASE_LINES = 80` in `audit_agent_brain.py`. |
| **Related**      | `docs-and-research.md`, `research-session-workflow`, `agent-maintenance` |

### JRN-20261129-02: Never leave GitHub repo CI tests failing on origin/master

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-29 18:05:09 |
| **Category**     | convention |
| **Summary**      | After diagnosing and committing the `pyproject.toml` `pythonpath = ["."]` fix (`3ddceb6`) for GitHub Actions `pytest tests/` collection (`tests/generator_test.py` failing on `from scripts import generate`), held the fix locally unpushed until prompted and had not checked GitHub Actions `Pre-Submit Checks` status automatically; user corrected: *"you shouldn't leave github repo tests stayed failing"*. |
| **Artifact**     | `.agents/rules/git-and-ci.md` (`model_decision` rule) |
| **Action taken** | Tightened `- **Keep CI green:**` in `.agents/rules/git-and-ci.md` to forbid leaving GitHub CI failing on `origin/master`, require checking `Pre-Submit Checks` via `gh` / GitHub REST API after pushes, and require pushing verified CI fixes immediately; added local eval `beh-git-keep-ci-green-push` in `.agents/rules/evals/git-and-ci.json`. |
| **Related**      | `git-and-ci.md`, `3ddceb6` |

### JRN-20261129-01: Add generic Swarm mode and Stage-2 step-selection profile to autoresearch skill

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-29 02:37:46 |
| **Category**     | skill-gap |
| **Summary**      | User asked to run a swarm to do autoresearch after Stage-2 step selection (`EXP-20261129-01/02`) landed on `master`, where `autoresearch` previously only documented `/swarm` inside `profiles/itgpt-onset.md` and lacked a Stage-2 `step-selection` profile. |
| **Artifact**     | `.agents/skills/autoresearch/SKILL.md`, `.agents/skills/autoresearch/profiles/step-selection.md`, `.agents/skills/autoresearch/profiles/README.md`, `.agents/skills/autoresearch/profiles/itgpt-onset.md` |
| **Action taken** | Promoted generic Swarm mode (`title`, `add`, `status`, `post_message`, `read_board`, `swarm_wait`, `kill`, 1:1 GPU `workspace:"share"` ownership, coordinator-only `master`/`EXPERIMENT_LOG.md`, adaptive helper scaling, and pre-kill Colab VM cleanup) into `autoresearch/SKILL.md`, added `profiles/step-selection.md` (`DDC`/`DDCL`/`ITGPT` gates, `--diagnose_grounding --diagnose_freerun`, `1e-6` causality checks, `mizuki` pad vs keyboard hygiene), deduplicated `profiles/itgpt-onset.md`, and added local eval cases `trig-autoresearch-swarm`, `beh-autoresearch-swarm`, and `beh-autoresearch-step-selection` |
| **Related**      | `autoresearch`, `EXP-20261129-01`, `EXP-20261129-02` |

### JRN-20261128-11: Make TensorBoard opt-in and stop auto-starting it

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-28 13:26:07 |
| **Category**     | convention |
| **Summary**      | User noted TensorBoard was not helpful and kept breaking (the local daemon pointed at stale runs; live Drive sync added traffic without value over epoch lines and eval JSONs). Stopped the daemon and made TensorBoard opt-in everywhere. |
| **Artifact**     | `scripts/colab_run_remote.sh`, `tests/colab_run_remote_test.py`, `.agents/skills/{colab-gpu-stepcovnet,wsl-gpu-stepcovnet,whats-next,autoresearch}/SKILL.md` |
| **Action taken** | Made Colab live TensorBoard sync opt-in via `--live-tb` (`LIVE_TB="${COLAB_LIVE_TB:-0}"`, final tfevents still pulled once at completion), updated skills so agents report epoch/eval progress and only start TensorBoard on request, and added local eval case `beh-colab-no-default-tensorboard` |
| **Related**      | `JRN-20261128-10`, `colab-gpu-stepcovnet` |

### JRN-20261128-10: Default colab_run_remote.sh and colab-gpu-stepcovnet to --high-mem

| Field            | Value |
| ---------------- | ----- |
| **Timestamp**    | 2026-11-28 12:12:43 |
| **Category**     | convention |
| **Summary**      | User asked why `--high-mem` was not used on the `T4` `300t/50v` screen (which fell back to `lazy_mert_cache_size: 64` at `71–75 s/ep` instead of `21.5–22.0 s/ep` in-RAM) and instructed to always use high RAM. Updated the launcher default, regression tests, skill runbook, and local behavior eval case (`beh-colab-high-mem`). |
| **Artifact**     | `scripts/colab_run_remote.sh`, `tests/colab_run_remote_test.py`, `.agents/skills/colab-gpu-stepcovnet/SKILL.md` |
| **Action taken** | Set `HIGH_MEM="${COLAB_HIGH_MEM:-1}"` with `--standard-mem` opt-out in `colab_run_remote.sh`, added unit tests verifying `--high-mem` default and opt-out, and documented the high-RAM default (~3.3× faster `21.5–22.0 s/ep` vs `71–75 s/ep` on `300t/50v`) in `colab-gpu-stepcovnet` |
| **Related**      | `colab-gpu-stepcovnet`, `EXP-20261128-04`, `JRN-20261128-09` |

### JRN-20261128-09: Make agent entrypoints, eval runner, and cloud bootstrap harness-agnostic

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 10:30:00 |
| **Category** | convention |
| **Summary** | User asked to remove remaining Antigravity-specific coupling (mirroring earlier `.cursor/` cleanup) so any coding-agent harness (Claude Code, Codex, Cursor, etc.) can develop and run evals cleanly. |
| **Artifact** | `CLAUDE.md`, `AGENTS.md`, `docs/agents/project-layout.md`, `scripts/colab_cloud_bootstrap.sh`, `.agents/skills/colab-gpu-stepcovnet/SKILL.md`, `.agents/skills/agent-maintenance/SKILL.md`, `scripts/run_agent_eval.py`, `tests/run_agent_eval_test.py`, `scripts/eval_agent_setup.py`, `scripts/audit_agent_brain.py`, `tests/audit_agent_brain_test.py`, `pyproject.toml` (plus removed `.agents/skills/agent-maintenance/scripts/run_workflow_eval.py`) |
| **Action taken** | Added `@AGENTS.md` pointer in `CLAUDE.md` and rule links in `AGENTS.md`, replaced the Antigravity-only `run_workflow_eval.py` DSL script (and its Ruff `extend-exclude`) with pure-Python CLI `scripts/run_agent_eval.py` (`dump`/`cmd`/`openai`/`anthropic`/`gemini` backends), replaced hardcoded `/home/antigravity/upload` with `${STEPCOVNET_UPLOAD_DIR:-$HOME/upload}`, framed `gdrive` CLI as optional, and extended `audit_agent_brain.py` to support `paths:` alongside `globs:` and flag harness lock-in tokens |
| **Related** | `agent-maintenance`, `colab-gpu-stepcovnet`, `JRN-20261128-08` |

### JRN-20261128-08: Enforce test-diff gate in pre_submit, add c8c5435 worker tests, and fix 27 Codacy ErrorProne issues

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 10:09:42 |
| **Category** | mistake |
| **Summary** | Commit `c8c5435` added an inline `lazy_mert_cache_size <= 0` worker guard in `train_placement()` without adding a regression test, and `.agents/skills/agent-maintenance/scripts/run_workflow_eval.py` + `scripts/colab_cloud_bootstrap.sh` carried 27 Codacy `ErrorProne` findings. Undetected because `pre_submit.py` lacked a code-vs-tests diff check (allowing `--fast` on `src/` edits without `tests/` changes), `pyproject.toml` `[tool.coverage.run]` lacked `branch = true` (leaving CPU-only tests at 100% line coverage over the CUDA ternary), `.agents/rules/python-tests.md` is glob-triggered while `.agents/rules/git-and-ci.md` lacked a test-diff reminder, and Codacy Ruff checks scanned `run_workflow_eval.py` without respecting `pyproject.toml` `extend-exclude`. Validated via local rule eval (`beh-git-code-changes-need-tests`, `base_git_and_ci_v2` `50.0%` -> `cand_git_and_ci_v2` `100.0%`, `+50.00 pp`, `0` regressions). |
| **Artifact** | `pre_submit.py`, `tests/pre_submit_test.py`, `pyproject.toml`, `.agents/rules/git-and-ci.md`, `src/stepcovnet/itgpt/trainers.py`, `tests/itgpt/trainers_test.py`, `.agents/skills/agent-maintenance/scripts/run_workflow_eval.py`, `scripts/colab_cloud_bootstrap.sh` |
| **Action taken** | Added `find_code_changes_without_tests` + `--skip-test-diff-check` gate to `pre_submit.py` (enforced even under `--fast`), enabled `branch = true` coverage in `pyproject.toml`, added the `Tests with code changes` policy in `git-and-ci.md`, extracted `resolve_train_num_workers()` with unit/wiring tests in `tests/itgpt/trainers_test.py`, and resolved all 27 Codacy `ErrorProne` issues (`# ruff: noqa: F704, F821`, `strict=True`, `print(...)` in `run_workflow_eval.py`; removed unused `UPDATED_LOCALLY` in `colab_cloud_bootstrap.sh`) |
| **Related** | `c8c5435`, `git-and-ci`, `agent-maintenance`, `JRN-20261128-07` |

### JRN-20261128-07: Upgrade autoresearch skill and profiles for RSI loop (validated via skill-local TDD eval)

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 07:08:00 |
| **Category** | skill-gap |
| **Summary** | Audited `autoresearch` for RSI quality: added 6 structural upgrades while skipping mutable `state.json` in favor of live disk truth (`EXPERIMENT_LOG.md`, `itgpt_scoreboard.py`, `colab_worktree.sh`). Validated via local TDD hill-climb (`beh-autoresearch-seed-variance-soup`, `beh-autoresearch-headroom-meta`, `trig-autoresearch-raw-audio`): Behavior jumped `33.3% -> 100.0%` (`+66.67 pp`), Triggers `100.0%` (`0` regressions). |
| **Artifact** | skills: `.agents/skills/autoresearch/SKILL.md`, `.agents/skills/autoresearch/profiles/itgpt-onset.md`, `.agents/skills/autoresearch/profiles/raw-audio-onset.md`, `.agents/skills/autoresearch/profiles/README.md` |
| **Action taken** | Added pre-GPU Headroom & Mechanism Proof, L4 Exploit / T4 Explore / CPU portfolio scheduling + fail-fast aborts, 3-5 run outer meta-loop wave reflection, multi-seed + Model Soup + raw-audio promotion gates (with `--init_weights` fine-tuning mode), live rejection ledger instead of hardcoded stale lists, `raw-audio-onset` CPU/WSL profile, and exit Handoff Packet |
| **Related** | `autoresearch`, `agent-maintenance`, `JRN-20261128-06` |

### JRN-20261128-06: Keep local skill and rule eval prompts untracked and gitignored

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 06:22:55 |
| **Category** | convention |
| **Summary** | User steered not to check eval prompts into GitHub. |
| **Artifact** | `.gitignore`; skill: `.agents/skills/agent-maintenance/SKILL.md`; layout: `docs/agents/project-layout.md`; validator/tests: `scripts/eval_agent_setup.py`, `tests/eval_agent_setup_test.py` |
| **Action taken** | Untracked and gitignored `.agents/skills/*/evals/**` and `.agents/rules/evals/**` while keeping local files intact, updated `eval_agent_setup.py validate` and unit tests to pass cleanly on clean clones without tracked prompt suites, and documented in `agent-maintenance` never to commit prompt suites |
| **Related** | `agent-maintenance`, `JRN-20261128-05` |

### JRN-20261128-05: Add skill-local and rule-local TDD evals and hill-climbing runner

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 01:33:17 |
| **Category** | skill-gap |
| **Summary** | User requested measurable evals to hill-climb and improve skills (requiring new/improved evals that fail before edits and pass after), with eval suites stored locally inside each skill directory rather than a single universal repo folder. |
| **Artifact** | skill: `.agents/skills/agent-maintenance/SKILL.md` (`Workflow C`) + `.agents/skills/agent-maintenance/scripts/run_workflow_eval.py`; local suites: `.agents/skills/*/evals/suite.json` + `.agents/rules/evals/*.json`; scorer: `scripts/eval_agent_setup.py`; tests: `tests/eval_agent_setup_test.py` |
| **Action taken** | Co-located `evals/suite.json` inside each skill (plus `.agents/rules/evals/*.json` for rules), added `scripts/eval_agent_setup.py` for local discovery/validation/Layer 2+3 scoring/hill-climb diffing, added `run_workflow_eval.py` for `run_workflow` execution, and documented TDD skill hill-climbing in `agent-maintenance` |
| **Related** | `agent-maintenance`, `JRN-20261128-04` |

### JRN-20261128-04: Add dedicated onset-evaluation skill and router entry

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 01:18:22 |
| **Category** | skill-gap |
| **Summary** | User noticed evaluation lacked a dedicated playbook while six active eval/scoreboard scripts (`eval_itgpt_placement.py`, `eval_raw_audio_onset.py`, `eval_ddcl_placement.py`, `eval_ddc_placement.py`, `eval_dense_onset.py`, `itgpt_scoreboard.py`) had guidance scattered across skills and docs. |
| **Artifact** | skill: `.agents/skills/onset-evaluation/SKILL.md`; router: `AGENTS.md` |
| **Action taken** | Added auto-discoverable `onset-evaluation` skill mapping every track to its script/metrics, single-pass `--diagnose_grounding --error_breakdown` and `eval_raw_audio_onset.py` invocations, scoreboard checks, and eval hygiene rules, and linked it from `AGENTS.md` |
| **Related** | `onset-evaluation`, `whats-next`, `research-session-workflow` |

### JRN-20261128-03: Replace always_on caps and scripts-execution rule with model_decision rules and skill runbooks

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 01:11:54 |
| **Category** | convention |
| **Summary** | User questioned why arbitrary `MAX_ALWAYS_ON_RULES`/`MAX_AGENTS_MD_LINES` caps existed, why non-universal policies sat in `always_on` instead of `model_decision`, and why runbooks sat in `glob` rules instead of skills. |
| **Artifact** | rules: `.agents/rules/git-and-ci.md` (`model_decision`), `.agents/rules/python-env.md` (`model_decision`), slimmed `docs-and-research.md`; skills: `.agents/skills/wsl-gpu-stepcovnet/SKILL.md`, `colab-gpu-stepcovnet/SKILL.md`, `whats-next/SKILL.md`, `agent-maintenance/SKILL.md`; validator: `scripts/audit_agent_brain.py`, `tests/audit_agent_brain_test.py` |
| **Action taken** | Deleted `workspace.md` (`always_on`) and `scripts-execution.md` (`glob`), moved git/CI and Python env/paths policies into `model_decision` rules, absorbed console/TensorBoard/rerun runbooks into `wsl-gpu-stepcovnet` and Cloud-VM/Colab details cleanly into `colab-gpu-stepcovnet`, and removed `MAX_ALWAYS_ON_RULES`/`MAX_AGENTS_MD_LINES` caps from `audit_agent_brain.py` while validating `model_decision` triggers |
| **Related** | `agent-maintenance`, `JRN-20261128-02` |

### JRN-20261128-02: Restructure agent setup for progressive disclosure and single-source-of-truth rules

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 00:47:42 |
| **Category** | convention |
| **Summary** | User directed a full restructure of the agent setup after seeing operational rules (`Agent commits`, `Cloud VM & Colab hard defaults`, duplicated path tables) had bloated `AGENTS.md`, while 3 always-on rules, 5 scoped rules, 3 redundant meta-skills, dead AR/tide skills, and 3 redundant manual index docs created drift and context overhead. |
| **Artifact** | `AGENTS.md` (thin router); rules: `.agents/rules/workspace.md` (`always_on`), `docs-and-research.md`, `python-style.md`, `python-tests.md`, `scripts-execution.md`; skills: `.agents/skills/agent-maintenance/SKILL.md` + cleaned auto-discoverable active skills; layout: `docs/agents/project-layout.md`; validator: `scripts/audit_agent_brain.py` |
| **Action taken** | Consolidated always-on workspace/env/git/cloud-VM rules into `.agents/rules/workspace.md` and docs/research rules into `.agents/rules/docs-and-research.md`, slimmed `AGENTS.md` to a ~20-line router, merged 3 meta-skills into `agent-maintenance`, removed dead tide/onset-event skills and manual indexes (`agent-brain.md`, `.agents/skills/README.md`, `docs/agents/README.md`), enabled native progressive disclosure (`disable-model-invocation` removed), and upgraded `audit_agent_brain.py` to enforce frontmatter, link integrity, and router bounds |
| **Related** | `agent-maintenance`, `JRN-20261128-01` |

### JRN-20261128-01: Commit and push to the remote after each verified phase on multi-phase tasks

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-28 00:35:29 |
| **Category** | convention |
| **Summary** | User steered that during the 5-phase codebase cleanup/optimization, commits should have been pushed after each verified phase rather than held locally until the end of all phases. |
| **Artifact** | `AGENTS.md` (`Before commit / push` -> `Agent commits`); no new always-on rule added |
| **Action taken** | Added explicit rule to `AGENTS.md` under `Agent commits` requiring multi-phase tasks to commit and push after each verified phase rather than batching local commits |
| **Related** | `steering-correction-promotion` |

### JRN-20261127-01: Never declare a stage saturated or nudge to move on without auditing worst error slices first

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-27 21:58:00 |
| **Category** | mistake |
| **Summary** | User caught a recurring mistake: telling the user Stage 1 onset was "effectively saturated / diminishing returns" and repeatedly nudging to move on to Stage 2, even though immediately after the user pushed back, piecewise tempo-section regularization + per-section phase snap yielded `+1.43–1.50 pp` overall (`95.3% → 97.1%` Arm C, `95.8% → 97.7%` zero-shot; `+4.2 pp` on `kokeshi_neko_medley`, `+3.8–4.5 pp` on `west`, `+2.9 pp` on `isis`), and concrete per-song gaps (`kokeshi_neko_medley −9.8 pp`, `goin_under −7.5 pp`, `west −4.3 pp`) still remained unaudited. |
| **Artifact** | skill: `.agents/skills/whats-next/SKILL.md` (`### Stay on the user's task`); log fix: `docs/research/EXPERIMENT_LOG.md` (`EXP-20261127-08` Interpretation). No new `always_on` rule — extended existing decision skill per Step 1 of `steering-correction-promotion`. |
| **Action taken** | Extended `whats-next` `### Stay on the user's task` to forbid declaring a stage saturated/diminishing-returns or nudging to the next stage without first inspecting the worst failing songs/slices for concrete fixes, and replaced the premature saturation line in `EXP-20261127-08` with the actual remaining per-song gaps. |
| **Related** | `whats-next`, `JRN-20260817-01`, `EXP-20261127-07`, `EXP-20261127-08` |

### JRN-20261126-03: Sync live Colab TensorBoard to `MyDrive/StepCOVNet/live_tb/` + enforce cloud-VM defaults in `AGENTS.md`

| Field | Value |
| ----- | ----- |
| **Timestamp** | 2026-11-26 11:32:00 |
| **Category** | convention |
| **Summary** | User caught two recurring cross-session cloud-VM slips: (1) commits defaulted to `/etc/gitconfig`'s `Antigravity <noreply@github.com>` (`web-flow`), and (2) `localhost:6006`/`6008` links from remote cloud VMs hit the user's own PC instead of the VM (and `~/.gemini/memory/` is not shared across cloud VMs). User also rejected `cloudflared` tunnels and running Colab cells, choosing live Google Drive sync (`MyDrive/StepCOVNet/live_tb/`). |
| **Artifact** | `AGENTS.md` (`Cloud VM & Colab hard defaults`); skill: `.cursor/skills/colab-gpu-stepcovnet/SKILL.md`; scripts: `scripts/colab_run_remote.sh`, `scripts/colab_cloud_bootstrap.sh`; code: `src/stepcovnet/pytorch/itgpt/trainers.py`. No new alwaysApply rule |
| **Action taken** | Added durable Cloud VM defaults directly in `AGENTS.md` (auto-loaded on Turn 1 of every session), wired `scripts/colab_run_remote.sh` to mirror live `tfevents` every ~60 s + on completion to `MyDrive/StepCOVNet/live_tb/<run_name>/`, added auto git-author override to `colab_cloud_bootstrap.sh`, and added per-epoch `writer.flush()` in `train_placement` |
| **Related** | `colab-gpu-stepcovnet`, `JRN-20261126-02`, `EXP-20261126-06` |
