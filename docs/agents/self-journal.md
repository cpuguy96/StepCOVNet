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

### JRN-20261203-07: Generalize accelerator routing by workload properties & `audit_train_log_perf` feedback

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 18:24:55                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | User directed generalizing accelerator-selection heuristics (`"make the rule generalized to new model architectures in teh futrure"`) rather than tying `TPU`/`L4`/`T4`/`A100`/local WSL routing rules to current model names. |
| **Artifact**     | [.agents/skills/colab-gpu-stepcovnet/SKILL.md](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) (`Skill section`) · [.agents/skills/colab-gpu-stepcovnet/evals/suite.json](../../.agents/skills/colab-gpu-stepcovnet/evals/suite.json) (`Eval suite`) |
| **Action taken** | Replaced arch-name routing hints with a 4-property workload routing table (`XLA static-shape + chunk>=64`, `<=20 GiB compute-dense/dynamic L4`, `<=12 GiB fp16-safe T4`, `>20 GiB/exploratory A100 --standard-mem`, and `<5m` eval or `<=6.5 GiB` non-IO-stalled local WSL GPU) paired with closed-loop `audit_train_log_perf.py --strict` rerouting (`beh-colab-generalized-accelerator-routing`). |
| **Related**      | `colab-gpu-stepcovnet`, `JRN-20261203-06`, `beh-colab-generalized-accelerator-routing`                                              |

### JRN-20261203-06: Automate swarm token-burn auditing (`scripts/audit_swarm_burn.py`) & context-rotation RSI

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 17:08:15                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | Audited transcript telemetry after user pushback (`"why didn't you detect and do this automatically?"`): `88.5%` of `18.89M eq/hr` burn came from bloated long-lived worker contexts (`200K–474K`), cold-TTL misses (`255K–509K`), `coordinator` `mentions_only: false` (`132 calls/hr`), `analyst` rewriting ~250-line scripts per run (`48 calls/hr`), lane `schedule`/`manage_task` polling, and omitted `--no-cov` on `pytest`. |
| **Artifact**     | [scripts/audit_swarm_burn.py](../../scripts/audit_swarm_burn.py) (`Code`) · [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`) · [.agents/skills/autoresearch/evals/suite.json](../../.agents/skills/autoresearch/evals/suite.json) (`Eval suite`) |
| **Action taken** | Added `scripts/audit_swarm_burn.py` (`[BURN-WARN]` detector) as a mandatory Meta-Loop Q4 RSI gate in `autoresearch/SKILL.md`, required `mentions_only: true` on `@coordinator` + context-bloat rotation (`avg_ctx > 150K` / cold-miss `> 100K` -> fresh `<name>-2`), replaced bloated `perf-watch` loops with in-launcher checks or `<60K` rotation, banned `schedule`/`manage_task` lane polling, mandated a single reusable `@analyst` CLI + `--no-cov -q` pytest (`beh-autoresearch-swarm-token-burn-rsi`). |
| **Related**      | `autoresearch`, `JRN-20261203-05`, `beh-autoresearch-swarm-token-burn-rsi`                                                          |

### JRN-20261203-05: Codify swarm coordination efficiency controls and proactive RSI auto-fixing

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 12:54:15                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Live `#164` `swarm status` exposed phantom worker wakeups, serial `@coordinator` PR relays, un-enforced CPU contention, manual worktree `data/` symlinks, killed reusable lanes locking roster names, wave barriers, and heavy models on mechanical roles; user directed fixing all 7 leaks and having RSI audit/auto-fix coordination issues automatically. |
| **Artifact**     | [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`) · [.agents/skills/autoresearch/evals/suite.json](../../.agents/skills/autoresearch/evals/suite.json) (`Eval suite`) · [scripts/colab_worktree.sh](../../scripts/colab_worktree.sh) (`sync-data` helper) |
| **Action taken** | Added bullet `6. Swarm coordination efficiency` + proactive RSI coordination-leak auditing/auto-fixing in `SKILL.md` (`beh-autoresearch-swarm-coordination-rsi`), added `colab_worktree.sh sync-data` (and auto-sync inside `create`), applied `flock` + `mentions_only: true` + direct peer handoffs + rolling async dispatch, and tiered mechanical swarm roles (`perf-watch`/`monitor` -> `low`, `lane-*` -> `medium`). |
| **Related**      | `autoresearch`, `JRN-20261203-04`, `beh-autoresearch-swarm-coordination-rsi`                                                        |

### JRN-20261203-04: Add selective read-only `verifier` for Tier-C `src/` PRs and champion promotions

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 12:41:30                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | User requested handing validation of coder/researcher work off from `@coordinator` and approved the selective read-only `verifier` design. |
| **Artifact**     | [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`) · [.agents/skills/autoresearch/evals/suite.json](../../.agents/skills/autoresearch/evals/suite.json) (`Eval suite`) |
| **Action taken** | Updated `/swarm` coordination in `autoresearch/SKILL.md` so `@coordinator` delegates Tier-C `src/` PR invariant audits and champion/teacher/E2E verification to a selective read-only `verifier` (`[PASS \| WARN \| BLOCK]`) without blocking routine Tier-A/B JSON launches or duplicating coders' already-green `pyright`/`pre_submit` runs, backed by `beh-autoresearch-selective-verifier`. |
| **Related**      | `autoresearch`, `JRN-20261203-03`, `beh-autoresearch-selective-verifier`                                                            |

### JRN-20261203-03: Require `@researcher` (`search_web` + CPU checks) to own swarm moonshot ideation

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 12:37:18                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Unilaterally designed Wave-3b/4 accuracy & TPU moonshots inside `@coordinator` after `#153` forensics while `@researcher` sat idle.  |
| **Artifact**     | [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`)                               |
| **Action taken** | Required `@researcher` (`search_web` external literature + 30s CPU checks) to own `/swarm` moonshot ideation & design critiques while `@coordinator` filters and routes cited proposals, backed by `beh-autoresearch-researcher-moonshots`. |
| **Related**      | `autoresearch`, `JRN-20261203-02`, `beh-autoresearch-researcher-moonshots`                                                        |

### JRN-20261203-02: Hand off live mid-run watching to dedicated read-only `perf-watch` worker

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 11:48:36                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Ran recurring 8–10 min watchdog timers directly inside `@coordinator` during `/swarm` Wave 2 instead of handing off live log monitoring to a dedicated worker. |
| **Artifact**     | [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`)                               |
| **Action taken** | Required `/swarm` campaigns to delegate Ep 2–3 / 10–15 min live roofline & trajectory watching to a dedicated silent-unless-alerting `perf-watch` worker (`workspace:"inherit"`), backed by tightened `beh-autoresearch-live-midrun-perf-watch`. |
| **Related**      | `autoresearch`, `JRN-20261203-01`, `beh-autoresearch-live-midrun-perf-watch`                                                       |

### JRN-20261203-01: Enforce active live mid-run performance & health watchdog across swarm lanes

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-03 11:18:04                                                                                                                 |
| **Category**     | mistake                                                                                                                             |
| **Summary**      | Parked passively on `swarm_wait` while Wave-1 `exp-tpu` (`248s/ep`, `val_loss` climbing `0.162 -> 0.201` at `0.769`) and `exp-t4` (`169s/ep` w/ `data=109s/ep` missing `fb15298` SSD cache) wasted compute until the user flagged them. |
| **Artifact**     | [.agents/skills/autoresearch/SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (`Skill section`)                               |
| **Action taken** | Added the Live Mid-Run Performance & Health Watchdog (inspect live `train.log` at Ep 2–3 and every 10–15 min across active lanes, abort dominated/overfitting runs, hot-resume slow runs onto perf PRs when saving >10 min, dispatch `coder-perf` mid-run), backed by `beh-autoresearch-live-midrun-perf-watch`. |
| **Related**      | `autoresearch`, `beh-autoresearch-live-midrun-perf-watch`, `fb15298`                                                                |

### JRN-20261202-04: Persist Stage-2 → Stage-1 carryover playbook in `itgpt-onset.md`

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-02 21:38:05                                                                                                                 |
| **Category**     | skill-gap                                                                                                                           |
| **Summary**      | Stage-2 autoresearch learnings (`83` runs) and the *Zombie Maker* GT audit (flattened `16th_off`/`12th` bursts, orthogonal Stage-1 families + Run-1 `.npz` caching, full-song phrasing & audio motif self-similarity, 30s CPU subdivision calibration, Stage-1 KD, and `V5E1` TPU lane) existed only in chat context and were missing from the persistent `itgpt-onset` profile. |
| **Artifact**     | [itgpt-onset.md](../../.agents/skills/autoresearch/profiles/itgpt-onset.md) (`Skill profile`)                                        |
| **Action taken** | Added the `zeros_n_pred == 0` silence guardrail, subdivision/hold-head slice audit, `Stage-2 → Stage-1 Carryover Playbook`, and `V5E1` TPU / `--idle-timeout 25` lane updates to `itgpt-onset.md`, backed by `beh-autoresearch-stage1-carryover`. |
| **Related**      | `autoresearch`, `itgpt-onset`, `beh-autoresearch-stage1-carryover`, `EXP-20261130-07`, `NOTE-20261201-14`                          |

### JRN-20261202-03: Hoist shared speedups into `src/` and sweep all sibling call sites

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-02 16:17:47                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | Left verified `ddcl_target_steps` pure-LSTM auto-scaling (`min(64, max(trained_t, ctx//4))`, `ddcl_attn_layers == 0`) trapped inside `scripts/cache_selection_teacher_logits.py`, missing in-training validation (`trainers.py`), standalone eval (`eval.py`), ensemble eval (`scripts/eval_selection_ensemble.py`), and souping (`scripts/soup_selection_checkpoints.py`) until user asked (*"this wasnt done? yes why didn't you do this already?"*). |
| **Artifact**     | [evaluation.py](../../src/stepcovnet/selection/evaluation.py) · [trainers.py](../../src/stepcovnet/selection/trainers.py) · [eval.py](../../src/stepcovnet/selection/eval.py) · [eval_selection_ensemble.py](../../scripts/eval_selection_ensemble.py) · [soup_selection_checkpoints.py](../../scripts/soup_selection_checkpoints.py) · [cache_selection_teacher_logits.py](../../scripts/cache_selection_teacher_logits.py) (`Code / tests`) · [python-style.md](../../.agents/rules/python-style.md) (`Scoped rule`) |
| **Action taken** | Hoisted `resolve_effective_ddcl_target_steps` into `evaluation.py`, wired it across all 5 training-val/eval/ensemble/soup/cache callers (with `ddcl_gpu_eval_test.py` regression coverage), added rule checklist item 5 to `.agents/rules/python-style.md` (`beh-python-style-hoist-shared-speedup`), and standardized hoisting+sweeping sibling call sites when landing speedups in `scripts/`. |
| **Related**      | `python-style`, `beh-python-style-hoist-shared-speedup`, `NOTE-20261202-01`, `JRN-20261202-02`                                      |

### JRN-20261202-02: Enforce pre-launch CUDA batching/cache check & immediate pushback promotion

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-02 12:23:30                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | Stopped after fixing initial `ddcl_target_steps=1` and low-RAM OOM before launching `KDv7` on Colab `L4` (`kdv7-l4`), missing three exact-parity bottlenecks until L4 ran slower than desktop (`ITGPT/GLA` long charts falling back to single-chart on CUDA, unfolded multi-target `DDCL` not packing anchors across charts, and `ch._aux_cache` cleared even on `53 GiB` RAM); when user pushed back (*"why didn't you do all these imporvmetns to begin with?"* / *"not just tell me fair point"*), promoted both the code/skill fixes and immediate pushback promotion rule. |
| **Artifact**     | [evaluation.py](../../src/stepcovnet/selection/evaluation.py) · [cache_selection_teacher_logits.py](../../scripts/cache_selection_teacher_logits.py) (`Code / tests`) · [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [agent-maintenance](../../.agents/skills/agent-maintenance/SKILL.md) (`Skill section`) |
| **Action taken** | Enabled CUDA cross-chart `_dispatch_itgpt_charts_window_batched` for `n > ctx`, added cross-chart unfolded DDCL anchor packing (`_eval_ddcl_unfolded_packed_charts`), kept `ch._aux_cache` warm on `>=24 GiB` hosts (`_is_low_ram_host()`), added pre-launch CUDA batching/cache check to `colab-gpu-stepcovnet/SKILL.md` (`beh-colab-prelaunch-batching-audit`), and mandated immediate artifact+eval+JRN promotion on retrospective pushback in `agent-maintenance/SKILL.md` (`trig-agent-maint-pushback`, `beh-agent-maintenance-pushback-promote`). |
| **Related**      | `colab-gpu-stepcovnet`, `agent-maintenance`, `beh-colab-prelaunch-batching-audit`, `beh-agent-maintenance-pushback-promote`, `trig-agent-maint-pushback` |

### JRN-20261202-01: Treat perf-audit WARN & Ep 1 >180s stalls as blocking auto-fix triggers

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-02 01:59:23                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | Allowed `[perf-audit] WARN (val>gpu)` across `EXP-75`/`EXP-77`/`EXP-78` (`med_val=26–65s > med_gpu=20–33s`) and silent `Ep 1 val=1823.9s` dynamic GLA recompiles on `exp-l4` to pass without automatic root-causing/fixes until user steered (`"but you should have detected and automatically fixed these"`); also `audit_train_log_perf.py` skipped Ep 1 (`ep1_val`). |
| **Artifact**     | [scripts/audit_train_log_perf.py](../../scripts/audit_train_log_perf.py) (`Code / tests`) · [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (Skill section) · `beh-autoresearch-perf-warn-autofix` (`suite.json`) |
| **Action taken** | Added `ep1_val>180s` & `ep1_gpu>600s` flags in `audit_train_log_perf.py` (+ regression test in `tests/selection/perf_pr35_test.py`), promoted a Blocking Perf-Audit Auto-Fix Gate in `autoresearch/SKILL.md`, landed PR #41 (`463261f`, GPU unfold + `<20 GiB` T4 cap) + dispatched PR #42 (`ddcl_target_steps` in-loop val), and added local eval `beh-autoresearch-perf-warn-autofix`. |
| **Related**      | `autoresearch`, `beh-autoresearch-perf-warn-autofix`, `EXP-20261201-75`, `EXP-20261201-78`                                           |

### JRN-20261201-12: Enforce universal pre-launch Evidence-ROI gate across all tiers (ban habit/filler runs and unverified folklore)

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 16:47:39                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | User asked how we prevent defaulting to low-ROI 2-seed repeats / unverified cross-seed linear soups and generalized non-evidence-driven mistakes. Found two structural loopholes in `autoresearch/SKILL.md`: line 104 hardcoded `2nd-seed confirmation` as a default slot, and the Pre-GPU Headroom Gate only covered Tier B/C (leaving Tier-A defaults, filler runs, and ML folklore un-gated). |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) (Skill section) · `beh-autoresearch-evidence-roi-gate` (`suite.json`) |
| **Action taken** | Upgraded `autoresearch/SKILL.md` to a universal Pre-Launch Evidence-ROI Gate across ALL tiers (A/B/C), removed default `2nd-seed confirmation` from line 104, added retrospective wave-boundary slot-ROI pruning bans to Q3, and added `beh-autoresearch-evidence-roi-gate` to `.agents/skills/autoresearch/evals/suite.json` (gitignored). |
| **Related**      | `autoresearch`, `beh-autoresearch-evidence-roi-gate`, `NOTE-20261201-09`, `JRN-20261201-11`                                         |

### JRN-20261201-11: Audit training speed against hardware rooflines (MFU, H2D GB/ep, compile, supervised-token ratio)

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 15:03:00                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | User asked why `I9` (`132.3s/ep` TPU V5E1) and GPU runs were not found earlier: grading against prior runs + `<1%` `data_wait_s` hid `<4%` TPU MFU, `24.8 GB/ep` redundant `11→2` MERT H2D transfers, `compile_model=False`, K4-RDrop double audio encoding, and `1/256` single-step DDCL supervision |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) · `beh-autoresearch-hardware-roofline` (`suite.json`) · PR #23 (`88b842d`) |
| **Action taken** | Upgraded `autoresearch/SKILL.md` + local eval suite to require hardware-roofline audits (`<15%` MFU, H2D `GB/ep`, `compile_model`, supervised-token fraction) and merged PR #23 (`5.5×` Attack/Sustain `11→2` pre-pool + `compile_model` + `bf16` GLA) alongside PR #24 (`ddcl_target_steps`) & PR #25 |
| **Related**      | `autoresearch`, `beh-autoresearch-hardware-roofline`, `JRN-20261201-10`, `JRN-20261201-09`                                         |

### JRN-20261201-10: Flag >15s single-module unit tests and enforce host CPU mutex during OOF sweeps

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 14:23:00                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | User caught `Ran 90 tests in 146.890s`: `test_pr17_calibrated_fast_hgb_mlp48_cos_causality_and_cli` + `test_top16_cand_v3_causality_and_hgb_blend_hgb` ran ~450 full production-sized HGB fits (`~45s` on idle CPU), doubled (`~2×`) by concurrent 4-module CPU test runs against an active multi-core OOF sweep |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Updated `autoresearch/SKILL.md` to enforce a `>15s` single-module unit-test RSI budget threshold, keep host CPU/RAM mutex coverage over multi-module test suites (`-k` while OOF sweeps run), and dispatched PR #20b lightweight HGB test budgets (`<10s` idle target) |
| **Related**      | `autoresearch`, `JRN-20261201-09`                                                                                                   |

### JRN-20261201-09: Audit inner `data_wait_s` vs `gpu_compute_s`, cross-tier GPU scaling, and speedup-flag propagation on cloned configs

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 13:08:00                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | Wave-4 wall-clock audit checked only outer `train %` (`73.7%`) and missed that inside `train %`, A100 DDCL (`77.3s/ep`) was barely faster than T4 (`80.3s/ep`) and Wave-6 `D12` slowed to `90.5s–91.5s/ep` due to single-thread `sample_ddcl_batch` CPU starvation plus unpropagated `fuse_rdrop_batch=True`; user steered that RSI detection checks were not catching slow runs properly |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) · [beh-autoresearch-inner-perf-telemetry](../../.agents/skills/autoresearch/evals/suite.json) (`suite.json`) · [trainers.py](../../src/stepcovnet/selection/trainers.py) (`PR #18`) |
| **Action taken** | Upgraded `autoresearch/SKILL.md` + local eval `beh-autoresearch-inner-perf-telemetry` to require inner `data_wait_s` vs `gpu_compute_s` (`>30%` P0), `<1.8×` cross-tier GPU scaling checks (`A100` vs `T4`), and cloned config speedup-flag checks, backed mechanically by PR #18 per-epoch `data=..s gpu=..s val=..s` + `[PERF WARNING]` alerts and `ddcl_steps_per_chart` + `fuse_rdrop_batch` DDCL speedups |
| **Related**      | `autoresearch`, `beh-autoresearch-inner-perf-telemetry`, `JRN-20261201-08`, `JRN-20261201-06`, `JRN-20261201-02`                    |

### JRN-20261201-08: Enforce hard wave-boundary adversarial process interrogation even when metrics improve

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 08:23:55                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | First-order validation gains across Waves 1–3 (`0.935 -> 0.914 -> 0.888`) and self-graded coordination masked 4 separate second-order blind spots tonight (GPU speedups, TPU speedups, outer-loop wall-clock/duplicate-eval waste, and missing `@researcher`); user asked *"why didn't rsi catch this?"* and approved making adversarial process critique mandatory |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Upgraded `autoresearch/SKILL.md` `Outer meta-loop` into a hard wave-boundary **Adversarial 4-Question Process Interrogation** (accuracy headroom, all-device GPU/TPU/outer-infra wall-clock waste, hypothesis diversity/literature, missing roles/silent assumptions — even when metrics improve, with optional independent read-only `critic`), backed by `beh-autoresearch-adversarial-meta-audit` |
| **Related**      | `autoresearch`, `beh-autoresearch-adversarial-meta-audit`, `JRN-20261201-07`, `JRN-20261201-06`, `JRN-20261201-04`                |

### JRN-20261201-07: Codify 3-way idea engine (analyst + researcher + coordinator) in swarm autoresearch

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 08:20:58                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Almost all ideation came from `@coordinator` + `@analyst-2` (incremental repo tweaks + internal error buckets) without a dedicated external-literature `researcher`; user asked who comes up with new ideas and approved spawning `@researcher` + codifying it |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Codified the 3-way idea engine in `autoresearch/SKILL.md` (`analyst` internal headroom/forensics + read-only `researcher` via `search_web` & 30s CPU sanity checks + `coordinator` filtering/routing across every wave), spawned `@researcher` in the live swarm, and added `beh-autoresearch-three-way-ideation` |
| **Related**      | `autoresearch`, `beh-autoresearch-three-way-ideation`, `JRN-20261201-06`                                                            |

### JRN-20261201-06: Mandate per-wave end-to-end wall-clock utilization audit across inner loops and outer infra

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 08:09:02                                                                                                                 |
| **Category**     | skill-gap                                                                                                                           |
| **Summary**      | RSI speedup profiling focused only on Python train/eval loops while overlooking outer-loop infra waste (unused `4.73 GiB` Fraxtil transfers, per-run TPU XLA recompiles, and idle-disconnect `503` lockouts); user asked *"why didn't rsi find these fixes?"* and approved adding a mandatory wall-clock audit |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Expanded `autoresearch/SKILL.md` `RSI speedup-first` and `Outer meta-loop` (every 3–5 runs) to audit 100% of elapsed end-to-end `dispatch → next dispatch` wall-clock (`train %`, `eval %`, `compile %`, `boot+data %`, `idle/503 %`) and treat `colab_run_remote.sh`, `--idle-timeout`, `--datasets`, and compile caches as optimizable levers, backed by `beh-autoresearch-e2e-wallclock-audit` |
| **Related**      | `autoresearch`, `beh-autoresearch-e2e-wallclock-audit`, `JRN-20261201-05`, `JRN-20261201-04`                                        |

### JRN-20261201-05: Keep Colab sessions warm via --idle-timeout 25 and persist TPU XLA cache

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 08:06:11                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Stopping Colab sessions after single runs saved trivial compute (~`0.4–1.9 CU` per 20–30 min idle) while risking `~5–7 min` cold reboots and multi-hour `503` re-provisioning droughts (`exp-l4` lost ~2h 15m); user asked whether to keep sessions open with an idle close-out threshold (`X`) and approved `"do it"` |
| **Artifact**     | [colab_run_remote.sh](../../scripts/colab_run_remote.sh) · [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) |
| **Action taken** | Added `--idle-timeout <MIN>` detached reaper (implies `--keep`, auto-cancels on `--reuse-session`) + TPU `XLA_PERSISTENT_CACHE_PATH=/content/xla_cache` to `scripts/colab_run_remote.sh`, set `20–30 min` (`--idle-timeout 25`) warm-keep policy across `colab-gpu-stepcovnet` & `autoresearch` (while enforcing `0 active VMs` at final handoff), and added local eval `beh-colab-idle-keep-reaper` |
| **Related**      | `colab-gpu-stepcovnet`, `autoresearch`, `beh-colab-idle-keep-reaper`                                                               |

### JRN-20261201-04: Apply RSI speedup-first profiling equally to both GPU and TPU lanes

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 07:49:16                                                                                                                 |
| **Category**     | fix                                                                                                                                 |
| **Summary**      | PRs #1–#7 focused on CUDA GPU bottlenecks while leaving Colab TPU `V5E1` unoptimized (`bs=12`, main-thread `bf16` audio casts, un-fused R-Drop, and `batch_size=1` TPU window eval); user corrected: *"you should be rsi for both tpu and gpu"* |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Expanded `autoresearch/SKILL.md` `RSI speedup-first` obligation + `beh-autoresearch-rsi-speedups` eval to mandate parallel bottleneck profiling/optimization across both GPU and TPU lanes (and dispatched TPU PR #8a/#8b) |
| **Related**      | `autoresearch`, `beh-autoresearch-rsi-speedups`, `JRN-20261201-02`                                                                  |

### JRN-20261201-03: Lock each swarm worker to a fixed accelerator matching its roster name (`lane-local` for local GPU)

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 06:55:06                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Kept running local GPU jobs under `lane-a100` and had `lane-l4-2` alternate between `L4` and `A100`; user directed not to change a worker's general accelerator midway and noted local GPUs vary across machines (`lane-local`, not hardcoded to one GPU model) |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md) · [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [itgpt-onset](../../.agents/skills/autoresearch/profiles/itgpt-onset.md) · [step-selection](../../.agents/skills/autoresearch/profiles/step-selection.md) |
| **Action taken** | Enforced immutable 1:1 worker-name-to-accelerator binding in `autoresearch/SKILL.md` (`lane-local` host-agnostic local GPU naming across skills/profiles, organic work handoff to healthy lanes during Colab blocks) + added `beh-autoresearch-fixed-worker-accelerator` eval |
| **Related**      | `autoresearch`, `colab-gpu-stepcovnet`, `beh-autoresearch-fixed-worker-accelerator`                                                 |

### JRN-20261201-02: Enforce RSI speedup-first continuous profiling for >5 min bottlenecks

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 06:42:56                                                                                                                 |
| **Category**     | convention                                                                                                                          |
| **Summary**      | Let recurring ~20–65m ensemble/free-run/caching bottlenecks accumulate instead of proactively profiling and optimizing them mid-campaign |
| **Artifact**     | [autoresearch SKILL.md](../../.agents/skills/autoresearch/SKILL.md)                                                                 |
| **Action taken** | Added RSI speedup-first obligation for any >5 min train/eval/caching bottleneck + added local `beh-autoresearch-rsi-speedups` eval  |
| **Related**      | `autoresearch`, `beh-autoresearch-rsi-speedups`                                                                                     |

### JRN-20261201-01: Never request A100 --high-mem (auto-disable in colab_run_remote.sh + skill policy)

| Field            | Value                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp**    | 2026-12-01 06:08:00                                                                                                                 |
| **Category**     | mistake                                                                                                                             |
| **Summary**      | Kept passing `--high-mem` on `--gpu A100` fallback because `colab_run_remote.sh` defaulted `HIGH_MEM=1` for all GPUs                |
| **Artifact**     | [colab_run_remote.sh](../../scripts/colab_run_remote.sh) · [colab-gpu-stepcovnet](../../.agents/skills/colab-gpu-stepcovnet/SKILL.md) · [itgpt-onset](../../.agents/skills/autoresearch/profiles/itgpt-onset.md) · [step-selection](../../.agents/skills/autoresearch/profiles/step-selection.md) |
| **Action taken** | Auto-disabled `--high-mem` for `--gpu A100` in `scripts/colab_run_remote.sh` (standard-mem `A100` allowed; `A100 --high-mem` forbidden) + tightened `beh-colab-no-a100-high-mem` eval |
| **Related**      | `colab-gpu-stepcovnet`, `autoresearch`, `beh-colab-no-a100-high-mem`                                                                |
