---
name: autoresearch
description: >-
  One-prompt and swarm agent autoresearch loop for StepCOVNet: goal + time budget →
  orient, hypothesize, run, log, repeat until success or deadline. Use when the
  user says "run autoresearch", "run a swarm to do autoresearch", gives a research
  goal with a budget, or names a profile (e.g. e2e-generation, onset-detection, step-selection).
---

# Autoresearch (agent loop)

**You** drive the research loop directly; harness scripts train, eval, and record numbers.  
North star: [PIPELINE_ARCHITECTURE.md](../../../docs/research/PIPELINE_ARCHITECTURE.md) · Logging: [research-session-workflow](../research-session-workflow/SKILL.md) · Eval: [onset-evaluation](../onset-evaluation/SKILL.md) · Colab: [colab-gpu-stepcovnet](../colab-gpu-stepcovnet/SKILL.md) · WSL GPU: [wsl-gpu-stepcovnet](../wsl-gpu-stepcovnet/SKILL.md).  
RSI v2 CLIs (ID-only firewall): `scripts/mine_e2e_forensics.py`, `tools/campaign/campaign_ratchet_archive.py`, `tools/research/logit_sandbox.py`, `tools/campaign/worktree_evolve.py`, `scripts/eval_adversarial_invariance.py`, `scripts/cache_phase3_distill_targets.py`.

## One-prompt invocation

When given a **goal** and **time budget**, loop **without asking between runs** unless hard-blocked:
- **Profile** (inferred from [Choose a profile](#choose-a-profile); ask **once** only if ambiguous).
- **Goal** (default: profile success criterion) · **Budget** (default: **3 hours**).

### Agent obligations (every profile)

1. **Load this skill** + the active [profile doc](profiles/) (+ [rsi-roofline.md](references/rsi-roofline.md) for GPU/TPU/perf work; non-model profiles `ui-ux`, `perf-runtime`, `code-health` skip GPU/Colab obligations).
2. **Preflight:** Profile cleanup (stray jobs, locks, env); max one heavy job per target accelerator.
3. **Record deadline:** `deadline = now + budget` — treat wall-clock budget as an obligation.
4. **Loop until** goal met **or** `now >= deadline` (see [Budget discipline](#budget-discipline)):
   - **Orient** -> live scoreboard / breakdown JSON / `docs/research/EXPERIMENT_LOG.md`.
   - **Diagnose** -> one sentence citing measured numbers.
   - **Hypothesize & prove headroom** -> Tier A/B/C + bucket ceiling + falsifiable prediction.
   - **Pre-GPU verify** -> Tier B/C: 30s CPU falsification (when feasible) + targeted `pytest` + `python pre_submit.py --fast`.
   - **Run & watch** -> portfolio lane command; inspect Ep 2–3 / live logs, abort dominated runs, and follow [rsi-roofline.md](references/rsi-roofline.md) (`>5m` outer/inner bottleneck RSI + Blocking Perf-Audit Auto-Fix Gate).
   - **Log** -> prepend `EXP-…` same turn.
   - **Outer meta-loop (every 3–5 runs)** -> run 4-question wave audit + `agent-maintenance` process promotion.
   - **Judge** -> if goal not met and time remains, immediately plan the next iteration.
5. **Never ask mid-loop** except hard block, policy violation, red tests, or unrecoverable GPU.

## Choose a profile

| Profile | Use when | Detail |
| --- | --- | --- |
| **e2e-generation** | E2E audio-to-`.sm` chart quality, playability, handoff & latency (`eval_e2e_charts.py`, `e2e_scoreboard.py`) | [profiles/e2e-generation.md](profiles/e2e-generation.md) |
| **onset-detection** | Stage-1 onset detection / beat-slot placement (multi-backbone, multi-GPU Colab + WSL, grounding) | [profiles/onset-detection.md](profiles/onset-detection.md) |
| **step-selection** | PyTorch Stage-2 step selection (`DDC`, `DDCL`, `ITGPT`) | [profiles/step-selection.md](profiles/step-selection.md) |
| **raw-audio-onset** | Raw-audio beat tracking & onset decoding (`eval_raw_audio_onset.py`) | [profiles/raw-audio-onset.md](profiles/raw-audio-onset.md) |
| **experiment-log** | General research; log `EXP-…` in `EXPERIMENT_LOG.md` | [profiles/experiment-log.md](profiles/experiment-log.md) |
| **ui-ux** | Non-model Website, Desktop Studio & Mobile App HIG/a11y/anti-slop loop | [profiles/ui-ux.md](profiles/ui-ux.md) |
| **perf-runtime** | Non-model bundle size, startup, frame pacing & CI/build speed loop | [profiles/perf-runtime.md](profiles/perf-runtime.md) |
| **code-health** | Non-model mock hygiene, modularization, CI/hook parity & test health | [profiles/code-health.md](profiles/code-health.md) |
| **custom** | User supplies metric + run command; still enforce tiers + anti-spam | Self-defined |

## Change tiers & Pre-Launch Evidence-ROI Gate

Pick the **lowest tier** testing the hypothesis:

| Tier | Scope | Before expensive run |
| --- | --- | --- |
| **A — Parameters** | Config / CLI / JSON recipe (never 1 stray knob; state why vs baseline) | Profile-specific |
| **B — Structure** | Model shape, data schema, pipeline stage parameters | Note why in plan |
| **C — Implementation** | `src/`, `scripts/` changes (never commit gitignored iter logs) | Targeted `pytest` + `pre_submit.py --fast` |

Every GPU/TPU/post-hoc experiment (zero exemptions for "defaults" or filler runs) must pass:
1. **Measured headroom:** Cite repo logs (`eval_val_breakdown.json`, OOF weights, prior deltas) vs the best orthogonal alternative for that slot.
2. **Anti-inertia & folklore check:** No identical-config seed repeats unless `<2` runs exist in a new flagship regime or OOF proves seed diversity wins; verify weight-soup mode connectivity offline before running.
3. **30s CPU check (Tier B/C/post-hoc when feasible):** Falsify on saved logits or worst-3 songs on CPU before spending GPU compute.

## Portfolio scheduling

| Lane | Portfolio role | What belongs here |
| --- | --- | --- |
| **`L4` (Colab primary)** | **Exploit / Verify** | Highest-EV champion refinement, gated repeatability, Stage-2 transfer gate |
| **`T4` (Colab secondary)** | **Orthogonal Explore** | Distinct Tier-B/C hypothesis class targeting #1 error slice |
| **`TPU` (`V5E1` only)** | **Transformer Scale** | `itgpt_transformer` (`--device tpu`, `bf16` + compile; never `V6E1`); keep LSTMs on GPU |
| **CPU / Zero-GPU** | **Diagnostics & Prep** | Raw-audio eval, `--diagnose_decoding`, soups, worst-song audits, Wave `N+1` Tier-C patches |

## Swarm mode (multi-agent autoresearch)

Load **only** the guide matching your role — do not load both into worker contexts:
- **Coordinator:** [swarm-coordinator.md](references/swarm-coordinator.md) (owns `master`, `EXPERIMENT_LOG.md`, selective `verifier`, dynamic bottleneck scaling, role-tiered context rotation, `audit_swarm_burn.py`, wave meta-loop, live progress dashboard delegation, and Before/After Scorecard).
- **Workers (`lane-*`, `coder-*`, `analyst`, `researcher`, `verifier`, `perf-watch`):** [worker-protocol.md](references/worker-protocol.md) (`mentions_only: true`, 1:1 hardware ownership, `flock`, write leases, direct `@verifier` handoffs, VM cleanup, never edit shared journals).
- If `Goal` or `Budget` is missing on swarm launch, infer the profile and ask **once** before spawning workers.

## Anti-spam (all profiles)

1. **Plateau Auto-Pivot & Zero-Filler Local Sweep Ban (`0.00 CU` is NOT free):** Primary quality metric (`e2e_score` or `ood_e2e_score`) gains `< +10 bps` (`noise_tol = 0.001`) for **`>=3` consecutive runs** (or `campaign_ratchet.py` emits `[META-WARN: plateau_auto_pivot]`) — OR **`>=2` consecutive `< +10 bps` post-hoc/decode/ensemble-weight sweeps** on an axis, **including `"0.00 CU"` local RTX GPU sweeps** (which still burn millions of swarm tokens and coordinator attention!) -> **immediately and autonomously** (never wait for a 3rd filler sweep or ask the user first!) ban further micro-sweeps / incremental single-knob tweaks / repeat KD generations on that axis. While remote Tier-B/C training runs, either **park silently at `0` tokens** or dedicate local compute **strictly** to Tier-C structural engineering (error forensics, Beat-This-grid dataset prep, loss/architecture prototyping) or gating a newly trained Tier-B/C checkpoint — never queue marginal parameter sweeps just to keep a local GPU busy.
2. **No repeats:** Never rerun an identical config fingerprint except infra retries.
3. **Pinned policy:** Never swap eval gates/metrics mid-session without user approval.
4. **One job per GPU:** No duplicate drivers on the same GPU; isolate concurrent code edits in git worktrees.
5. **No planner handoff:** Never delegate hypothesis reasoning to unattended sweepers.

## Budget discipline

- Keep looping until **Success** (profile criterion met), **Budget exhausted** (`now >= deadline`), or **Hard block** (dead GPU, red tests, policy).
- Invalid stops: "queue finished", "ran N experiments", or "good enough progress" while `now < deadline` — replan from evidence when buffers empty.
- Expected throughput guide: `budget_min / run_min` (e.g., ~16–20 min per Stage-1 Colab run). On resume (*continue autoresearch*), orient from live disk truth (`EXPERIMENT_LOG.md`, scoreboards, `colab_worktree.sh list`, `colab sessions`) and resume remaining budget.
- **Termination Handoff Packet:** Report (1) champion commit/config + metrics, (2) Before vs. After Scorecard (Pipeline Quality + Swarm/Autoresearch Behavior via `compare_autoresearch_run.py` for `onset-detection` or `e2e_scoreboard.py --include-swarm-telemetry` for `e2e-generation`), (3) top-3 causal findings, (4) ranked open hypotheses, and (5) confirmed `0` active Colab VMs.

## Gotchas (all profiles)

| Gotcha | What to do |
| --- | --- |
| **Duplicate drivers / overlapping worktrees** | One job per GPU; isolate concurrent Tier-C code edits in separate `share` worktrees. |
| **Tier C without tests** | Run targeted `pytest` (`--no-cov -q`) + `python pre_submit.py --fast` before GPU launch. |
| **Single-knob spam / finite queue** | Follow [anti-spam](#anti-spam-all-profiles) and replan from disk evidence until deadline. |
| **Background poll timeout / disk ahead of git** | Check `experiments/colab/`, `logs/`, and re-attach (`--attach`); never commit `logs/`. |
| **Bare `python`** | Use active project venv from repo root ([wsl-gpu-stepcovnet](../wsl-gpu-stepcovnet/SKILL.md)). |

Add a profile: see [profiles/README.md](profiles/README.md).
