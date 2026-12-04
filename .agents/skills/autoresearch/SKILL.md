---
name: autoresearch
description: >-
  One-prompt and swarm agent autoresearch loop for StepCOVNet: goal + time budget →
  orient, hypothesize, run, log, repeat until success or deadline. Use when the
  user says "run autoresearch", "run a swarm to do autoresearch", gives a research
  goal with a budget, or names a profile (e.g. itgpt-onset, step-selection).
---

# Autoresearch (agent loop)

**You** run the research loop in this agent session. Harness scripts train, eval, and record numbers; **you** choose hypotheses from evidence rather than handing reasoning to unattended knob mutators.

North star: [PIPELINE_ARCHITECTURE.md](../../../docs/research/PIPELINE_ARCHITECTURE.md).  
Logging: [research-session-workflow](../research-session-workflow/SKILL.md) · Eval: [onset-evaluation](../onset-evaluation/SKILL.md) · Colab: [colab-gpu-stepcovnet](../colab-gpu-stepcovnet/SKILL.md) · WSL GPU: [wsl-gpu-stepcovnet](../wsl-gpu-stepcovnet/SKILL.md).

## One-prompt invocation

When the user sends **one message** with a **goal** and **time budget**, run the full loop **without asking between iterations** unless blocked.

**Parse from the user message:**

| Field       | Required                                                    | Default                                                                                                 |
| ----------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **Profile** | No                                                          | Infer from goal (see [Choose a profile](#choose-a-profile)); if ambiguous, ask **once** before the loop |
| **Goal**    | No                                                          | Profile default success criterion                                                                       |
| **Budget**  | No                                                          | **3 hours**                                                                                             |
| **Go**      | Implied if user says autoresearch / do not ask between runs | Loop autonomously                                                                                       |

**Example (ITGPT onset):**

```text
Run autoresearch.
Profile: itgpt-onset
Goal: Beat Stage 1 Dataset A and Stage 2 300t/50v F1@0.5 champions with clean grounding.
Budget: 4 hours.
Go — do not ask me between runs.
```

**Example (generic):**

```text
Run autoresearch.
Goal: reduce pytest time for tests/itgpt/ by 20% without failing tests.
Budget: 2 hours.
Metric: pytest wall time + pass/fail.
Go.
```

### Agent obligations (every profile)

1. **Load this skill** + the active [profile doc](profiles/).
2. **Preflight** — profile-specific cleanup (stray jobs, locks, env); one concurrent heavy job unless profile says otherwise.
3. **Record deadline** — `deadline = now + budget` at session start; treat the budget as a **wall-clock obligation**, not a suggestion.
4. **Loop until** goal met **or** `now >= deadline` (see [Budget discipline](#budget-discipline)):
   - **Orient** — live scoreboard / breakdown JSON / `EXPERIMENT_LOG.md`
   - **Diagnose** — one sentence; cite measured numbers
   - **Hypothesize & prove headroom** — tier A/B/C; quantified bucket ceiling + falsifiable prediction
   - **Plan** — profile experiment artifact (JSON, config path, or code edit plan)
   - **Pre-GPU verify** — Tier B/C: 30s CPU mechanism check (when feasible) + `pytest` + `pre_submit.py --fast`
   - **Run** — portfolio lane command; abort early if clearly dominated mid-run
   - **Log** — prepend `EXP-…` same turn
   - **Outer meta-loop (every 3–5 runs)** — wave causal-belief synthesis, end-to-end wall-clock utilization audit, diagnostic tooling check, and process promotion via [agent-maintenance](../agent-maintenance/SKILL.md)
   - **RSI speedup-first (end-to-end `dispatch → next dispatch` across GPU, TPU, & infra)** — whenever any step in the full wall-clock loop (**outer-loop infra** such as VM lifecycle/`--idle-timeout`, minimal `--datasets` streaming, persistent XLA/Inductor compile caches, and `colab_run_remote.sh` launcher defaults, **plus inner-loop** training epochs, evaluation, free-run decoding, teacher caching, or ensemble sweeps) on **any active accelerator (both GPU and TPU)** takes `>5 min` or wastes utilization, or whenever any single unit-test module exceeds **`15s`** on idle CPU / gets stretched by concurrent multi-core OOF sweeps, proactively profile and optimize it in parallel with training — treat launcher scripts, defaults, dataset selection, and synthetic test budgets as optimizable levers, never fixed constraints. **Live Mid-Run Performance & Health Watchdog:** never park passively on `swarm_wait` until lanes finish; in `/swarm` mode, **never run the recurring live-watching loop inside `@coordinator`** — either hand it off to a rotated low-context (`<60K`) read-only **`perf-watch`** worker (`workspace:"inherit"`) OR enforce deterministic Ep 2–3 / live anomaly checks inside the launcher wrapper itself, auditing steady `data_s`/`gpu_s` against the hardware roofline, compile/sync warnings, accelerator utilization, and `val_loss`/metric trajectory, staying silent when healthy, and alerting `@coordinator` only on actionable anomalies. When alerted (or on single-agent loops), immediately **abort** clearly dominated/overfitting runs mid-flight, **hot-resume (`resume: true` / `init_weights_path`)** slow runs onto newly landed perf PRs whenever wasted remaining wall-clock exceeds `~10 min`, and dispatch `coder-perf` mid-run on any roofline gap. **Never stop at high outer `train %` or `<1% data_wait_s`:** inside `train %`, grade against the **hardware roofline** rather than just prior runs: (1) audit **`data_wait_s` vs `gpu_compute_s`** (`>30%` CPU data-wait = P0), (2) check **silicon MFU (`<15%` against peak device TFLOPS)** and **H2D PCIe `GB/ep`** (pre-pool redundant audio frames / deduplicate R-Drop encoders), (3) check **supervised-token ratio** (`1/ctx` wasted passes like single-step DDCL vs multi-target windows) and **`compile_model=True` / `bf16` tensor-core readiness** on GPU/TPU, (4) check **cross-tier epoch scaling** (`A100` vs `L4` vs `T4` `<1.8×`), (5) check **speedup-flag propagation** (`fuse_rdrop_batch`, `ddcl_steps_per_chart`, `ddcl_target_steps`, `tpu_sync_every_steps`, `early_stopping_patience`), and (6) enforce **host CPU/RAM mutex discipline** (`-k <test>` while OOF sweeps hold the mutex). **Blocking Perf-Audit Auto-Fix Gate:** treat every `audit_train_log_perf.py` `WARN` (`val>gpu`, `data>15%`, `recompile_limit`, `eager_fallback`, `ep1_val>180s`, `ep1_gpu>600s`) or live Ep 1 stall `> 180s` as a **blocking auto-fix trigger** — immediately root-cause it (e.g., compare raw-only vs raw+EMA validation epochs to isolate CPU/H2D vs GPU compute) and land a fix PR via an idle coder *before* launching the next wave on that model family; never treat perf warnings as passive telemetry or wait for user intervention.
   - **Judge** — if goal not met and time remains → **immediately** plan the next iteration; do not end the session
5. **Do not ask** the user mid-loop except: hard block, cheat/policy violation, tests red, unrecoverable GPU.
## Choose a profile

| Profile            | Use when                                                                                 | Detail                                                    |
| ------------------ | ---------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| **itgpt-onset**    | PyTorch ITGPT-MERT onset placement hill-climbing (multi-GPU Colab + WSL, diagnostics)    | [profiles/itgpt-onset.md](profiles/itgpt-onset.md)        |
| **step-selection** | PyTorch Stage-2 step selection hill-climbing (`DDC`, `DDCL`, `ITGPT` in `src/stepcovnet/selection/`) across Colab + WSL GPUs | [profiles/step-selection.md](profiles/step-selection.md) |
| **raw-audio-onset** | Fast CPU/local-GPU end-to-end raw-audio beat tracking & onset decoding (`eval_raw_audio_onset.py`) | [profiles/raw-audio-onset.md](profiles/raw-audio-onset.md) |
| **experiment-log** | General research; log `EXP-…` in EXPERIMENT_LOG                                          | [profiles/experiment-log.md](profiles/experiment-log.md)  |
| **custom**         | User defines metric + run command in the goal                                            | You define orient/run/log for that session; still follow tiers + anti-spam |

If the user names a specific skill or script workflow, treat it as **custom** or execute that workflow inside one autoresearch iteration, then return to the judge step.

## Change tiers (all profiles)

Pick the **lowest tier that tests the hypothesis**.

| Tier                   | What you may change                                                    | Before expensive run                       |
| ---------------------- | ---------------------------------------------------------------------- | ------------------------------------------ |
| **A — Parameters**     | Config / CLI / JSON overrides (coordinated recipe, not one stray knob) | Profile-specific (often none)              |
| **B — Structure**      | Model shape, data schema, pipeline stage parameters                    | Note why in plan                           |
| **C — Implementation** | `src/`, `scripts/` behavior (not gitignored iter logs)                 | Targeted `pytest` + `pre_submit.py --fast` |

Tier A must include **reasoning**: what failed, what you expect, what changed vs parent/baseline.

### Pre-Launch Evidence-ROI & Mechanism Gate (ALL tiers A/B/C)

Require **every** GPU/TPU run and post-hoc experiment (including Tier-A seed repeats, soups, and cloned configs — **zero exemptions for "defaults" or "keep GPUs busy" filler**) to pass three checks before spending compute:

1. **Measured precedent & headroom:** Cite concrete repo logs (`eval_val_breakdown.json`, OOF/SLSQP weights, or prior ablation deltas) quantifying the target error bucket or marginal gain (`ΔNLL` / `ΔTop-1` / `ΔF1`) **vs the highest-EV orthogonal alternative** for that same accelerator slot.
2. **Anti-inertia & folklore check:** Never default to identical-config seed repeats unless `<2` runs exist in a brand-new flagship regime OR measured OOF weights prove same-config seed repeats beat structural/family/objective diversity on the current pool. Never assume unverified ML folklore (e.g., linear weight souping across independent random initializations — require same-trajectory mode connectivity or verify offline first).
3. **Cheap CPU falsification check (30 s, Tier B/C or post-hoc, when feasible):** Test the hypothesis on saved logits, `eval_val_breakdown.json`, or the worst-3 songs on CPU *before* launching GPU training — if the premise fails offline, drop it without burning GPU compute.

## Portfolio scheduling & fail-fast screening

When running multiple lanes concurrently, assign explicit **portfolio roles** instead of correlated tweaks:

| Lane | Portfolio role | What belongs here |
| ---- | -------------- | ----------------- |
| **`L4` (Colab primary)** | **Exploit / Verify** | Highest-EV champion refinement, evidence-gated repeatability check (only when `<2` runs exist in a new flagship regime, never default filler), Stage-2 transfer gate |
| **`T4` (Colab secondary)** | **Orthogonal Explore** | Distinct Tier-B/C hypothesis class targeting the #1 remaining error slice |
| **`TPU` (`V5E1` / `V6E1`, Colab Transformer lane)** | **Transformer Scale** | `itgpt_transformer` explore/scale runs (`--device tpu`, `bf16` + compile); keep LSTMs (`DDC`/`DDCL`) on GPUs |
| **CPU / Zero-GPU (concurrent)** | **Diagnostics & Prep** | `eval_raw_audio_onset.py`, `--diagnose_decoding`, model soups, worst-song error audits, Wave N+1 Tier-C coding/tests |

- **Fail-fast early abort & mid-run intervention:** Inspect live `train.log` at Ep 2–3 and every 10–15 min across all active lanes; abort clearly dominated/overfitting runs early, hot-resume slow runs onto landed perf PRs when remaining savings exceed ~10 min, and dispatch `coder-perf` on live roofline gaps immediately.

## Swarm mode (multi-agent autoresearch)

When the user asks to run a swarm for autoresearch (e.g. *"run a swarm to do autoresearch"*) or invokes `/swarm` with autoresearch, invoke the `swarm` tool (`title`, `add`, `status`, `post_message`, `read_board`, `swarm_wait`, `kill`) to coordinate workers around the active profile (`itgpt-onset`, `step-selection`, `raw-audio-onset`, etc.). If `Goal` or `Budget` is omitted when requesting a swarm autoresearch run, infer the profile when clear and ask **once** for goal + budget (default **3 hours**) before spawning workers.

Do **not** lock into a fixed org chart — enforce **strict 1:1 GPU ownership** and scale non-GPU roles dynamically around the active bottleneck:

1. **Coordinator owns truth (`master` repo) & selective verification handoff:** The coordinator sets the swarm `title` and wall-clock deadline (`now + budget`), owns hypothesis routing, scoreboard/eval synthesis, cherry-picks/merges onto `master`, `docs/research/EXPERIMENT_LOG.md` / `DISCUSSION_NOTES.md`, wave meta-loop reflections (every 3–5 runs), and the final Handoff Packet. Workers never push to `master` or edit `EXPERIMENT_LOG.md`. `@coordinator` delegates Tier-C `src/` PR invariant review and champion-promotion verification to a selective read-only `verifier` before merging to `master` instead of self-validating Tier-C code or claims.
2. **Strict 1:1 accelerator-to-runner ownership (`workspace:"share"`):** Assign one dedicated worker per active accelerator target whose roster name matches its hardware (`lane-l4`, `lane-t4`, `lane-tpu`, `lane-local`, `lane-a100`) with a unique `--session exp-<lane> --state-config /tmp/colab_<lane>.json --run-name <run>`. **Never change or reassign a worker's general accelerator type mid-campaign** (e.g., never run local GPU jobs inside `lane-a100` or fall back to `A100` inside `lane-l4`); if you want another accelerator, spawn a dedicated worker named for that hardware (such as `lane-local` for any host GPU), and **if a Colab lane is stuck on provisioning/quota errors, organically pass its queued work off to another healthy worker/lane until the stuck lane recovers** (move work between workers, not hardware inside a worker). Never run two training jobs on the same accelerator; use `--idle-timeout 25` (`20–30 min` warm-keep window, implies `--keep` and auto-cancels on reuse) on run 1 and `--reuse-session --idle-timeout 25` on runs `2..N` of a sequential Colab lane to preserve the streamed data cache (~5–7 min cold reboot + `503` re-provision risk saved per run; TPU runs also reuse `/content/xla_cache`), and still stop all VMs immediately (`0 active VMs`) at final handoff.
3. **Adaptive bottleneck scaling & 3-way idea engine (spawn on demand, `kill` when cleared):** Spawn non-GPU helpers to break coordinator single-brain incremental bias:
   - **`analyst`** (`workspace:"inherit"`, read-only / CPU) for internal failure forensics — mining validation error buckets, worst songs, and quantified accuracy headroom.
   - **`researcher`** (`workspace:"inherit"`, read-only / `search_web` + CPU sanity checks) owns external-literature accuracy & silicon-performance moonshot ideation — never let `@coordinator` invent Tier-C moonshots unilaterally while `@researcher` sits idle; challenge incremental tweaks and challenge/critique active designs with bold, cited, falsifiable hypotheses paired with 30s CPU checks.
   - **`coder`** (`workspace:"share"`) for Wave `N+1` Tier-C code/tests and speedup PRs, and **`perf-watch`** (`workspace:"inherit"`, read-only) to own Ep 2–3 / 10–15 min live log watching silently when healthy and alert `@coordinator` only on anomalies.
   - **`verifier`** (`workspace:"inherit"`, read-only, selective — NOT a blanket CI duplicate):
     - **Owns:** (a) independent diff & invariant audit of Tier-C `src/` PRs before `@coordinator` cherry-picks to `master` (domain/numerical invariants such as `zeros_n_pred == 0` grounding, padding invariance, TPU/XLA rank-5 / no-einsum / no-`.item()` constraints, backward compatibility, and test-coverage gaps — without redundantly re-running coders' already-green `pre_submit.py --fast` / full `pyright`), and (b) independent champion-promotion, teacher-bundle, and E2E-audit verification against live disk truth (`eval_val_breakdown.json`, `audit_train_log_perf.py --strict`, grounding guardrails, claim-vs-disk parity). Emits concise `@coordinator [PASS | WARN | BLOCK]` verdicts with exact `file:line` or disk-metric evidence.
     - **Does NOT block or duplicate:** routine Tier-A/B JSON config launches, already-green coder CI checks, or `@researcher` literature brainstorms (spot-checking a researcher's CPU script only when it gates a major Tier-C bet).
   - **`@coordinator`** filters `analyst` + `researcher`'s cited proposals against measured headroom & wall-clock budgets and routes the highest-EV bets to `@coder` / training lanes.
4. **Structured board reporting:** Every finished run posts the active profile's primary + guardrail metrics, artifact dir (`experiments/colab/<run_name>/`), and branch/commit hash to the board so other lanes cross-pollinate immediately.
5. **Remote Colab VM cleanup before worker `kill`:** Killing a swarm worker deletes its local workspace, **not** its remote Colab VM — every Colab lane must drop `--keep` on its final run or explicitly run `colab --auth=oauth2 --config /tmp/colab_<lane>.json stop -s exp-<lane>` before finishing, and the coordinator must verify `colab --auth=oauth2 sessions` reports **0 active VMs** before ending the swarm.
6. **Swarm coordination & token-burn efficiency:**
   - **`mentions_only: true` parking (including `@coordinator`):** ALL swarm workers AND `@coordinator` park with `swarm_wait{mentions_only: true}` to eliminate phantom token wakeups; workers always tag `@coordinator` on `[done]`, `[blocked]`, alerts, and peer-handoff `CC`s.
   - **Proactive context-bloat rotation (`avg_ctx > 150K` / cold-miss `> 100K`):** Keep `monitor` on `10–15 min` cadence and retire/rotate bloated `perf-watch` contexts (`avg_ctx > 100K`) in favor of deterministic in-launcher anomaly checks. Park unused reusable lanes (`colab stop` + `swarm_wait`) when merely pausing them, **and proactively rotate (`kill` -> fresh `add <name>-2` after landing all workspace artifacts)** stateless roles (`analyst`, `verifier`, `researcher`) or completed lanes whenever `avg_ctx > 150K` or a wakeup triggers a `>100K` cold-TTL cache miss.
   - **No lane polling loops & compact stdout/CLI discipline:** Never use `schedule` or `manage_task` polling loops on training/coding lanes (rely on reactive command-exit wakeup), consolidate repeated `@analyst` evaluations into one reusable parameterized CLI (`score_stage1_run.py`) instead of rewriting 250-line scripts per run, pass `--no-cov -q` to targeted `pytest`, and pipe noisy logs through `| tail -n 25`.
   - **Direct peer handoffs (CC `@coordinator`):** Coders post `@verifier @coordinator [done] PR #X <commit> <worktree>` on Tier-C `src/` PRs so verification starts without waiting on `@coordinator` relay; on `[BLOCK]` / `[WARN]`, `verifier` tags `@coder-<name> @coordinator` directly so fixes begin immediately.
   - **Crisp single-recipient messages:** Target 1 recipient per message (`<25` lines) citing commit hashes and file paths instead of multi-worker omnibus dumps.
   - **OS-level host CPU mutex (`flock`):** Wrap `pre_submit.py --fast`, `pyright`, heavy OOF sweeps, and multi-module `pytest` in `flock /tmp/stepcovnet_heavy_cpu.lock ...` with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`.
   - **Module write leases & `sync-data`:** Assign non-overlapping module/file leases to concurrent coders; run `bash scripts/colab_worktree.sh sync-data` immediately whenever minting shared `data/` bundles or rotating `share` worktrees.
   - **Rolling async dispatch & automatic model tiering:** Maintain a 2-deep per-tier priority backlog so fast accelerators pull their next run immediately without Wave barriers (minting new KD teachers opportunistically when OOF gains `>= +0.15 pp`). Auto-tier worker models by task complexity (`swarm(action="model")` when `waiting`, user-authorized): `low` (`gemini-4-hydrogen-low`) for `monitor*` and `lane-*` launchers; `medium` (`gemini-4-hydrogen-medium`) for routine parameterized `analyst` sweeps, routine `verifier` CLI scoring/grounding audits, and boilerplate config/test PRs; `high` (`gemini-4-hydrogen-high`) for `coordinator`, `researcher`, core `src/` feature/architecture coders (`coder-*`), and subtle PR/leakage audits (down-tiering back to `medium` once PR audits complete).

## Outer meta-loop (Hard wave-boundary gate every 3–5 runs)

True RSI improves both the model *and* the search process. First-order metric gains often mask second-order process blind spots, and an executor busy routing runs cannot reliably grade its own homework. At the end of every 3–5 run wave — **even when validation metrics are steadily improving** — enforce this mandatory adversarial interrogation (and in multi-wave swarms, optionally have an independent read-only `critic` worker audit these 4 questions instead of letting `@coordinator` rubber-stamp its own loop):

**Adversarial 4-Question Process Interrogation** *(assume something in our process is sub-optimal until proven otherwise)*:
1. **Accuracy headroom (`analyst`):** What is the #1 remaining error bucket or irreducible entropy ceiling? **Never restrict Q1 to teacher-forced/oracle-grid model slices:** whenever model-internal wave gains shrink below `~0.3 pp/wave` (or before closing a campaign), audit **end-to-end production pipeline bottlenecks** on the **full active target corpus** (e.g., timestamp-matched `eval_raw_audio_onset.py` `beat_this_full` vs `oracle` worst per-song gaps across both `fraxtil_orig` `45v` and active `final_data` pure-PAD `49v` = `94v` for Stage-1, or free-run generation for Stage-2) and route cheap CPU/local upstream/downstream fixes before burning more GPU waves on the model alone.
2. **All-device inner + outer wall-clock & roofline waste:** Accounting for **100% of elapsed time (`dispatch → next dispatch`) per active lane** — `train %`, `eval %`, `compile %`, `boot+data %`, `idle/503 %` across every active GPU, TPU, and outer-loop infrastructure (`scripts/colab_run_remote.sh`, `--eval-cmd`, KD caching, `--datasets`, `XLA_PERSISTENT_CACHE_PATH`, `--idle-timeout` / `--reuse-session`), **inside `train %` against hardware rooflines** (`data_wait_s` vs `gpu_compute_s`, `<15%` silicon MFU vs peak device TFLOPS, H2D `GB/ep`, `compile_model`, `1/ctx` supervised-token fraction, `<1.8×` cross-tier scaling, `[PERF WARNING]`s, and cloned config speedup flags), **and CPU/test velocity** (any single unit-test module `>15s` on idle CPU or multi-module test suites overlapping heavy OOF sweeps) — what is the single biggest unfixed time sink?
3. **Hypothesis diversity, retrospective slot-ROI & outside literature (`researcher`):** Run a **Retrospective Slot-ROI Audit** on prior wave OOF/SLSQP weights and experiment logs — if any slot pattern was pruned or returned `<0.001` marginal gain (e.g., redundant same-config seeds, flat soups, dead flags), explicitly **ban that slot pattern** in Wave N+1 and reallocate compute to measured-headroom structural/family/objective diversity (`researcher` external literature + 30s CPU checks) instead of incremental tweaks or inertia repeats. Record mechanism-level causal beliefs in `DISCUSSION_NOTES.md` / `EXPERIMENT_LOG.md`.
4. **Missing roles, silent assumptions, swarm coordination & token-burn efficiency:** Inspect live `swarm status`, recent board traffic (`last_read_seq` phantom wakeups, serial coordinator relay latency, CPU/pyright contention, concurrent coder file collisions, worktree `data/` symlink drift, wave-barrier idle gaps, lane timer-polling loops), **and run `python scripts/audit_swarm_burn.py --window_min 60`** to surface `[BURN-WARN]` bloat (`avg_ctx > 150K`, cold-TTL misses `> 100K`, `coordinator > 80 calls/hr`, watcher share `> 5%`, duplicate scripts).

**Mandatory follow-through:**
- **Dispatch infra/process fixes immediately on idle CPU workers (and auto-fix swarm coordination & token-burn leaks proactively):** Whenever any `>5 min` wall-clock waste, missing specialist role, **Blocking Perf-Audit Auto-Fix Gate** trigger (`WARN` / Ep 1 stall `> 180s`), **`[BURN-WARN]` token-burn alert**, or swarm coordination leak is detected at wave boundaries or mid-run, fix it automatically right away via scripts, context rotation (`kill` after landing -> fresh `<name>-2`), automatic complexity-based model tiering (`swarm(action="model")` while `waiting`), board protocol updates, and `agent-maintenance` skill/eval promotions — never defer or wait for user prompting.
- **Diagnostic tooling check:** If you could not see *why* a slice or song degraded (blind diagnosis), spend ~5 minutes adding/extending a reusable diagnostic (`--error_breakdown`, `eval_raw_audio_onset.py`, slice dump) before launching more GPU runs.
- **Process & skill self-improvement:** Promote repeated workflow friction or search-strategy lessons into the active profile or skill via [agent-maintenance](../agent-maintenance/SKILL.md) (backed by local evals).

## Anti-spam (all profiles)

1. **Plateau:** Primary metric unchanged for **≥5 runs** (profile defines tolerance) → **forbid** single-parameter tweakers; **upgrade tier** or switch hypothesis **class**.
2. **No repeats:** Do not rerun the same recipe/config fingerprint unless infra retry.
3. **Pinned policy:** Do not change eval gates / success metrics mid-session unless the profile allows it.
4. **One job per GPU target:** No duplicate training drivers on the same GPU (profile preflight). Parallel chains across distinct GPUs (e.g. Colab `L4` + `T4` + local WSL) and parallel Tier-C coding are allowed when the profile isolates git worktrees (see [profiles/itgpt-onset.md](profiles/itgpt-onset.md)).
5. **No planner handoff:** Do not delegate reasoning to unattended lattice/sweep planners while this skill is active.

## Budget discipline

When the user gives a **budget** (e.g. “7 hours”, “overnight”, “until morning”):

| Rule | Requirement |
| ---- | ----------- |
| **Use the full budget** | Keep iterating until **goal met** or **`now >= deadline`**. A budget is wasted if you stop early with time left. |
| **Valid stop reasons only** | **Success** (goal met), **budget exhausted**, or **hard block** (GPU dead, tests red, policy). |
| **Invalid stop reasons** | “Queue finished”, “ran N experiments”, “no more pre-written plans”, “good enough progress”, “session summary written”. |
| **No finite queue exit** | Never use a fixed list of experiments as the session boundary. Seed plans are OK as a **buffer**; when the buffer empties, **replan from evidence** and continue until deadline. |
| **Throughput estimate** | Before starting: `expected_runs ≈ budget_minutes / minutes_per_run` (profile-specific; e.g. ~16–20 min per Stage-1 Colab run). |
| **After each run** | If `now < deadline` and goal not met → **next plan + next run** in the same session. |
| **Background drivers** | If you background a run, **you** remain responsible for monitoring completion (`--attach` / logs) and supplying the next plan until deadline or goal. |
| **Resume** | If context or chat ends early but wall-clock budget remains, user may say _continue autoresearch_ — pick up with **remaining** budget, not a fresh short queue. |

**Wrong (stops early on a multi-hour budget):** pre-write 4 configs → run queue → exit when queue empties.

**Right:** `deadline = now + budget` → loop: orient (`itgpt_scoreboard.py` + `eval_val_breakdown.json`) → hypothesize Tier A/B/C → train/eval (`colab_run_remote.sh` or local WSL) → log `EXP-…` → repeat until `now >= deadline` or target metric + guardrails pass.

## Core loop (pseudocode)

```text
deadline = now + budget
while now < deadline and not success(goal):
    orient(profile)
    if plateau(primary_metric): require tier_upgrade or new class
    plan = hypothesize_tier_A_B_or_C()
    write profile experiment artifact
    if tier C: pytest + pre_submit --fast
    run profile command (foreground); wait for completion
    log profile
    if success(goal): break
    # mandatory: do not exit here just because a seed queue is empty — replan
assert stop_reason in (success, budget_exhausted, blocked)
summarize session
```

## Stop conditions

Stop **only** when one of these is true:

- **Success:** profile success criterion met
- **Budget exhausted:** `now >= deadline` → summary in profile log with time used
- **Blocked:** document in profile log + `NOTE-…` if appropriate; tell user what is needed

Do **not** stop because a pre-seeded experiment list finished while `now < deadline`.

### Live-truth resume & Handoff Packet

- **No separate session state file:** On compaction or resume (*continue autoresearch*), orient directly from live disk truth (`docs/research/EXPERIMENT_LOG.md`, `scripts/itgpt_scoreboard.py`, `bash scripts/colab_worktree.sh list`, `colab sessions`).
- **Mandatory Before vs. After Scorecard:** Every mid-run checkpoint summary and final **Termination Handoff Packet** MUST include a **Before vs. After Scorecard** covering **both**:
  1. **Model & Pipeline Quality** (`Baseline` vs. `Best 1x Solo`, `1x Solo + Cal`, `<=8`-Shard OOF Ensemble, and E2E raw-audio `.sm` quality, with exact `Δ`s — where E2E quality MUST include timestamp-matched `eval_raw_audio_onset.py` `beat_this_full` vs `oracle` pooled + worst per-song gaps on the full target corpus such as `45v + 49v`, not only structural `.sm` validity lints), and
  2. **Autoresearch & Swarm Behavior** (weighted token burn `eq/hr`, `calls/hr`, `avgCtx`, watcher share, lane polling count, `EXP`/`NOTE` throughput, `audit_train_log_perf.py` pass rate, and active VM count).
  For `itgpt-onset`, generate both tables in one command via `scripts/compare_autoresearch_run.py --out-md _tmp/s1_forensics/before_after_scorecard.md --out-json _tmp/s1_forensics/before_after_scorecard.json`.
- **Termination Handoff Packet:** At stop, report: (1) current champion commit/config + metrics, (2) full **Before vs. After Scorecard** (Model + Autoresearch Behavior), (3) top-3 causal findings from this session, (4) remaining open hypotheses ranked by measured headroom, and (5) confirmed `0` active Colab VMs (or active local jobs).

## Gotchas (all profiles)

| Gotcha                                  | What goes wrong                                                                             | What to do                                                                                             |
| --------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Unattended sweeper instead of agent** | Automated parameter sweeps tweak JSON knobs without reasoning and plateau fast              | Drive hypotheses directly per iteration in this session                                                |
| **Duplicate drivers**                   | Two drivers on the same GPU → overlapping GPU jobs, OOM, corrupt lock state                 | Preflight every session; max one job per GPU target; isolate parallel lanes in worktrees               |
| **Tier C without tests**                | Long GPU run on broken decode/metrics path                                                  | `pytest` + `pre_submit.py --fast` **before** GPU launch                                                |
| **Single-knob spam after plateau**      | Primary metric flat for many runs; agent keeps nudging one λ or lr                          | Enforce [anti-spam](#anti-spam-all-profiles); upgrade tier or switch hypothesis class                               |
| **Changing success metric mid-session** | Incomparable runs (e.g. swap checkpoint metric or eval gate)                                | Keep profile pinned eval policy; change only with user approval                                        |
| **Finite queue / early exit**           | Pre-written N experiments finish early; agent declares “session done” with budget left      | [Budget discipline](#budget-discipline): replan when buffer empty; only stop at deadline or goal       |
| **Long agent session**                  | Context fills after many iterations; agent may stop early                                   | User says _continue autoresearch_ with **remaining** budget; summarize state first                     |
| **Uncommitted outputs vs disk**         | `experiments/colab/` / `logs/` ahead of git                                                 | Check disk outputs and scoreboard before concluding a run is missing                                   |
| **Background train**                    | Long remote run returns poll timeout                                                      | Re-attach (`--attach`) or inspect live logs                                              |
| **Committing `logs/`**                  | Huge artifacts, machine paths in PR                                                         | Never commit `logs/`; research logs in `docs/research/` only                                           |
| **Bare `python`**                       | Wrong env on Windows/WSL                                                                    | Project venv `python` from repo root; WSL per [wsl-gpu-stepcovnet](../wsl-gpu-stepcovnet/SKILL.md)     |

Profile-specific gotchas: see each file under [profiles/](profiles/).

## Add a profile

See [profiles/README.md](profiles/README.md).
