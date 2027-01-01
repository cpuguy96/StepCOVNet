# Autoresearch profiles

A **profile** binds the generic [autoresearch loop](../SKILL.md) to concrete paths: orient command, plan file, run command, logs, success metric, preflight.

| Profile | File |
| ------- | ---- |
| End-to-end audio-to-`.sm` chart generation | [e2e-generation.md](e2e-generation.md) |
| Stage-1 onset detection / placement hill-climbing | [onset-detection.md](onset-detection.md) |
| PyTorch Stage-2 step selection hill-climbing | [step-selection.md](step-selection.md) |
| End-to-end raw-audio Beat This! & onset decoding | [raw-audio-onset.md](raw-audio-onset.md) |
| General EXPERIMENT_LOG research | [experiment-log.md](experiment-log.md) |
| Non-model UI/UX (Web, Desktop Studio, Mobile App HIG & anti-slop) | [ui-ux.md](ui-ux.md) |
| Non-model startup, bundle size, runtime & CI performance | [perf-runtime.md](perf-runtime.md) |
| Non-model codebase health (mocks, modularization, hook/CI parity) | [code-health.md](code-health.md) |

## Add a profile

1. Copy `experiment-log.md` → `profiles/<name>.md`.
2. Fill: success criteria, preflight, orient, plan artifact, run, log, profile-specific anti-spam.
3. Add a row to the table in [../SKILL.md](../SKILL.md) § Choose a profile.

### Mandatory RSI & Outer-Loop Parity Checklist (new profiles & eval harnesses)

Whenever adding a new autoresearch profile or evaluation harness, build outer-loop RSI parity in on the **first pass** rather than leaving it for follow-up:

1. **Bounded memory & per-song feature sharing:** Stream evaluation song-first (`O(1)` RAM per song) and batch per-song feature/Stage-1 extraction across charts (e.g. `predict_itgpt_pack_from_audio`) alongside fingerprinted disk caching.
2. **Per-stage wall-clock profiling + `[PERF WARNING]`:** Record stage timings (`audio_load_s`, `beat_track_s`, `stage1_s`, `stage2_s`, `scoring_s`, `cache_hit_pct`) and flag `[PERF WARNING]` thresholds automatically so slow evals trigger the same `>5 min` RSI auto-fix gate as training logs.
3. **Full slice & statistical rigor:** Emit `per_song`, `by_difficulty`, and `by_bundle` breakdowns, paired per-song win/loss/regression checks, multi-seed averaging (`--seeds`), and domain export invariants (`.sm` quantization collision checks, silence-FP checks).
4. **Two-part Before vs. After scorecard:** Include both **Part 1 (Model/E2E Quality + Paired Song Check)** and **Part 2 (Swarm Burn & Train Perf Telemetry via `audit_swarm_burn` / `audit_train_log_perf`)** in the profile's scoreboard/handoff command.
5. **Compute & mutex hygiene:** Document Colab warm-VM reuse (`--idle-timeout 25` / `--reuse-session`) and local `flock` CPU mutex discipline alongside fast in-memory POST/config sweep support.

**Custom profile in one prompt:** user sets `Goal:` and `Metric:` in the message; agent runs the generic loop without a new file if the session is short-lived.
