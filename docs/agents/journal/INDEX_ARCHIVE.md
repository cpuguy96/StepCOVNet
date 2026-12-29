# Agent self-journal archive

Historical archive of older `JRN-…` receipts stored under `docs/agents/journal/`.

Back to [self-journal.md](../self-journal.md).

| ID | Timestamp | Category | Title |
| -- | --------- | -------- | ----- |
| [JRN-20261227-02](2026-12-27/JRN-20261227-02.md) | 2026-12-27 12:17:00 | steering | Auto-publish public GitHub weights on preset promotion, auto-pull verified presets/weights in Desktop & CLI, and fix WHATS_NEXT_QUERY_RE stop-hook double response |
| [JRN-20261227-01](2026-12-27/JRN-20261227-01.md) | 2026-12-27 10:20:45 | steering | Enforce automatic same-wave fast.json parity on champion promotions (promote_champion/preset_staging parity guard + research-session-workflow checklist) and upgrade fast.json to 2026.12.27-fast-drumsim |
| [JRN-20261226-04](2026-12-26/JRN-20261226-04.md) | 2026-12-26 16:12:55 | steering | Enforce generalization-first pre-OOD candidate selection gate (tools/research/candidate_gate.py) to prevent user-reported song overfitting and adaptive Blind OOD fallback |
| [JRN-20261226-03](2026-12-26/JRN-20261226-03.md) | 2026-12-26 13:39:54 | steering | Eliminate Stage1Axial2DNet 28.6% conv1D_NCHW_wgrad_general bottleneck (1.50x speedup) and enforce automatic op-level CUDA profiling on saturated-util slow epochs |
| [JRN-20261226-02](2026-12-26/JRN-20261226-02.md) | 2026-12-26 07:13:35 | bugfix | Fix multi-suite Phase-2 -> Phase-1 CUDA OOM via Stage-2A planner release, pre-STFT SSL offload, and cuFFT/cuDNN CUDA->CPU OOM fallback |
| [JRN-20261226-01](2026-12-26/JRN-20261226-01.md) | 2026-12-26 15:37:30 | steering | Fix Windows MSIX WindowsApps uv.exe Access Denied in v2.1.1 and promote branded Microsoft Store download button rule |
| [JRN-20261225-09](2026-12-25/JRN-20261225-09.md) | 2026-12-25 22:33:42 | bugfix | Fix Stage-1 opening-beat downbeat drops, <65ms triplet-vs-8th collisions / 16th-stream holes, Stage-2 legal-mask fast jump-overlap avoidance, and Best-of-N perf budget scaling |
| [JRN-20261225-08](2026-12-25/JRN-20261225-08.md) | 2026-12-25 19:00:00 | bugfix | Fix Stage-2 hold-jack / drum-repeat / 3-panel-hand bugs and Stage-B Best-of-8 jack-spam selection exposed by Cinderella Romance |
| [JRN-20261225-07](2026-12-25/JRN-20261225-07.md) | 2026-12-25 11:39:00 | steering | Close three clean-checkout CI parity gaps (gitignored web/worker/lib, undeclared simfile import, and gitignored ui_dist doc check) |
| [JRN-20261225-06](2026-12-25/JRN-20261225-06.md) | 2026-12-25 10:45:59 | steering | Overhaul StepCOVNet paper, 7-figure suite, web sync, and codify glob-scoped paper-writing rule + mechanical hygiene guard |
| [JRN-20261225-05](2026-12-25/JRN-20261225-05.md) | 2026-12-25 03:02:00 | steering | Prune hand-rolled workflow shell-lexer bloat into strict single-command allowlist and codify structural guardrail policy |
| [JRN-20261225-04](2026-12-25/JRN-20261225-04.md) | 2026-12-25 02:10:00 | steering | Close GitHub Dependabot and CodeQL Actions parity gap with mechanical workflow/npm security gates, pre-push enforcement, and git-and-ci rule ratchet |
| [JRN-20261225-03](2026-12-25/JRN-20261225-03.md) | 2026-12-25 09:15:00 | steering | Hoist generation bucket-aligned chunking, persistent XDG feature caches, batched Stage-2A, and high-util throughput guard |
| [JRN-20261225-02](2026-12-25/JRN-20261225-02.md) | 2026-12-25 01:51:00 | steering | Live GPU duty-cycle guard, E2E GPU-flatline elimination, and bounded realistic-scope blind-audit cap |
| [JRN-20261225-01](2026-12-25/JRN-20261225-01.md) | 2026-12-25 00:45:35 | skill-gap | Enforce full-pack multi-difficulty musical feel audits (pack_feel_audit.py), promote 2026.12.24-s2a-stems48-drumsim, and close blind-pro audit gaps |
| [JRN-20261224-06](2026-12-24/JRN-20261224-06.md) | 2026-12-24 23:23:00 | steering | Distill brand-identity-iconography skill, deepen web-ui-design foundations, and ship StepPulse Arcade mark + zero-clipping guards |
| [JRN-20261224-05](2026-12-24/JRN-20261224-05.md) | 2026-12-24 20:41:00 | steering | Enforce spatial signposting, Watch/Play Along mute symmetry, and quiet canvas restraint in web-ui-design |
| [JRN-20261224-04](2026-12-24/JRN-20261224-04.md) | 2026-12-24 19:53:00 | steering | Enforce customer-facing public Research/UI hygiene, narrow PII consent scoping, and distilled web-ui-design skill |
| [JRN-20261224-03](2026-12-24/JRN-20261224-03.md) | 2026-12-24 14:35:00 | steering | Enforce zero-PII newcomer UX sibling sweeps, question-form steering detection, and sentence-scoped ACT-DONT-ASK hook guards |
| [JRN-20261224-02](2026-12-24/JRN-20261224-02.md) | 2026-12-24 12:12:00 | steering | Promote reference-free 5-dimension musicality & choreography metrics across audit_generated_charts and eval_e2e_charts with playtest-to-metric skill rule |
| [JRN-20261224-01](2026-12-24/JRN-20261224-01.md) | 2026-12-24 06:30:00 | escape-ratchet | Cap Stage-2 _aux_cache RAM via lock-free SimpleQueue weakref LRU, fix resumed steady_epoch & Phase-1 watchdog floor, and promote 2026.12.24-jump-unlock |
| [JRN-20261223-05](2026-12-23/JRN-20261223-05.md) | 2026-12-23 23:14:00 | ci-parity | Isolate per-worker NUMBA_CACHE_DIR in pytest conftest and fix dead librosa mock in regularize_test |
| [JRN-20261223-04](2026-12-23/JRN-20261223-04.md) | 2026-12-23 22:38:00 | steering | Enforce proactive non-GPU overlap and mid-loop mutation guard in wsl-gpu-stepcovnet plus playtest fix stack and cross-suite VRAM eviction |
| [JRN-20261223-03](2026-12-23/JRN-20261223-03.md) | 2026-12-23 16:41:22 | fix | Ship 3-part E2E eval speedup stack (per-row fast-transition sweep fusion, per-member Stage-1 float32 cache, and single-process multi-suite runner) with blind-audit hardening |
| [JRN-20261223-02](2026-12-23/JRN-20261223-02.md) | 2026-12-23 14:38:22 | fix | Close eval_e2e vs generate.py fast-transition parity skew, widen compiled CUDA solo decoding, and harden preset/sweep/scoring guard boundaries |
| [JRN-20261223-01](2026-12-23/JRN-20261223-01.md) | 2026-12-23 09:33:15 | ci-parity | Expand pre_submit --no-cov coverage gate to tools/ and reverse importers, fix intro_holds boundary test, and cap CI concurrency at 18 |
| [JRN-20261222-11](2026-12-22/JRN-20261222-11.md) | 2026-12-22 22:03:00 | steering | Replace sequential GPU E2E loops for Stage-1 decode knobs with 100x+ faster pure-CPU Stage-1 decode sweep CLI |
| [JRN-20261222-10](2026-12-22/JRN-20261222-10.md) | 2026-12-22 17:16:00 | steering | Enforce separate variant=GPU vs variant=TPU V5E1 concurrent Colab pools, GPU 412 diagnostic hint, and k4_itgpt train_ss_prob ratchet |
| [JRN-20261222-09](2026-12-22/JRN-20261222-09.md) | 2026-12-22 13:45:00 | steering | Enforce human-made StepMania pack export hygiene (sibling media/lyrics, clean #TITLE prefix stripping, and zero stray files in output/) |
| [JRN-20261222-08](2026-12-22/JRN-20261222-08.md) | 2026-12-22 13:12:00 | steering | Enforce Turn-1 perf-watch telemetry, early 60-90s log scan, and champion superbatch arm cap on all GPU/eval swarms plus 8.15x vectorized Stage-2A scoring |
| [JRN-20261222-07](2026-12-22/JRN-20261222-07.md) | 2026-12-22 12:08:50 | ci-parity | Close 100% line+branch coverage gaps on Phase-2/media/pack_art modules and add changed-file coverage gate under pre_submit --no-cov |
| [JRN-20261222-06](2026-12-22/JRN-20261222-06.md) | 2026-12-22 11:47:54 | steering | Add StepMania dimension/aspect-ratio Pass 3 sibling artwork discovery so unnamed banners are never recreated |
| [JRN-20261222-05](2026-12-22/JRN-20261222-05.md) | 2026-12-22 11:32:14 | fix | Scrub inherited GIT_DIR and repo-locator env vars across pre-push hook, pre_submit, and temp-repo tests |
| [JRN-20261222-04](2026-12-22/JRN-20261222-04.md) | 2026-12-22 09:58:44 | steering | Enforce local host RAM headroom, single-tenant GPU across all workloads, and offline-only execution |
| [JRN-20261222-03](2026-12-22/JRN-20261222-03.md) | 2026-12-22 01:40:23 | steering | Add catalog-independent magic-float AST gate in pre_submit/CI and deduplicate CPU/GPU MetaStacker constants |
| [JRN-20261222-02](2026-12-22/JRN-20261222-02.md) | 2026-12-22 01:18:00 | steering | Bound StepCOVNet SSD caches, isolate pytest XDG cache, auto-sync ext4 clone, and codify verified WSL2 VHDX reclaim |
| [JRN-20261222-01](2026-12-22/JRN-20261222-01.md) | 2026-12-22 02:05:30 | steering | Auto-authenticate check_github_ci via git credential fill, strip cross-host redirect auth, and skip green-job annotation storms on failed runs |
| [JRN-20261221-03](2026-12-21/JRN-20261221-03.md) | 2026-12-21 23:35:00 | steering | Autonomous WSL2 /mnt/* 9P EIO ext4 recovery and multi-worker pytest RAM cap |
| [JRN-20261221-02](2026-12-21/JRN-20261221-02.md) | 2026-12-21 22:50:00 | steering | Auto-mirror WSL /mnt/* pre_submit runs to isolated native ext4 shadow workspace |
| [JRN-20261221-01](2026-12-21/JRN-20261221-01.md) | 2026-12-21 22:05:00 | steering | Detect slow CI/unit-test budget warnings mechanically in RSI hook and cut CI shard runtimes under budget |
| [JRN-20261220-01](2026-12-20/JRN-20261220-01.md) | 2026-12-20 09:10:24 | steering | Enforce same-turn auto-fix on verified bugs found during diagnostic Do-it turns and harden Stop hook + beat_tracking micro-drift snap |
| [JRN-20261219-07](2026-12-19/JRN-20261219-07.md) | 2026-12-19 23:59:00 | steering | Close multi-warning blind spot, TPU steady-state alarm fatigue, and TPU mmap/page-cache OOM+stall gaps |
| [JRN-20261219-06](2026-12-19/JRN-20261219-06.md) | 2026-12-19 22:10:00 | steering | Add SLOW_AUX_WARMUP and aux_warmup>600s mechanical RSI gates after 79-min TPU V5E1 warmup blind spot |
| [JRN-20261219-05](2026-12-19/JRN-20261219-05.md) | 2026-12-19 16:34:00 | steering | Enforce [RSI-HOOK:STEERING-UNPROMOTED] on Stop and verified-read integrity after unpromoted false-audit critique |
| [JRN-20261219-04](2026-12-19/JRN-20261219-04.md) | 2026-12-19 10:49:00 | steering | Enforce blind pro/Neon PreToolUse push gate, mock-hygiene AST ratchet in CI, and 37.5x Phase 3 blend vectorization |
| [JRN-20261219-03](2026-12-19/JRN-20261219-03.md) | 2026-12-19 09:26:00 | fix | Close blind-audit RSI/CI gate loopholes, mocked-helper anti-pattern, and leaky eval cases |
| [JRN-20261219-02](2026-12-19/JRN-20261219-02.md) | 2026-12-19 09:08:00 | steering | Enforce mandatory Root cause (why missed) in JRN entries via CI gate |
| [JRN-20261219-01](2026-12-19/JRN-20261219-01.md) | 2026-12-19 09:03:00 | fix | Persistent Phase 3 teacher shards + background-thread aux prefetch |
| [JRN-20261218-03](2026-12-18/JRN-20261218-03.md) | 2026-12-18 11:28:00 | steering | Probe concurrent Colab provisioning first for independent post-canary models before serializing onto --reuse-session |
| [JRN-20261218-02](2026-12-18/JRN-20261218-02.md) | 2026-12-18 10:42:00 | steering | Canary-to-scale warm-VM continuity on target slots & Hydrogen→Helium model-tier migration |
| [JRN-20261218-01](2026-12-18/JRN-20261218-01.md) | 2026-12-18T00:18:07-06:00 | steering | Suppress >60s CUDA steady_gpu false positives on compiled AMP GPU-saturated long epochs (<=300 ms/step) |
| [JRN-20261217-01](2026-12-17/JRN-20261217-01.md) | 2026-12-17T14:52:00-06:00 | steering | Keep pure "what now?"/"what's next?" orientation turns read-only until "do it" (exempt in rsi_hook.py + continuous-rsi.md + whats-next) |
| [JRN-20261216-02](2026-12-16/JRN-20261216-02.md) | 2026-12-16T22:20:07-06:00 | steering | Promote autoresearch experiment rigor into non-autoresearch research sessions |
| [JRN-20261216-01](2026-12-16/JRN-20261216-01.md) | 2026-12-16T13:59:00Z | steering | Require zero-context Pro subagent audit for own edits/runs & guard pre_submit against OOM-killing local training |
| [JRN-20261215-04](2026-12-15/JRN-20261215-04.md) | 2026-12-16T05:36:00Z | steering | Independent Neon pipeline audit fixes & mechanical pre-launch Champion config-diff gate |
| [JRN-20261215-03](2026-12-15/JRN-20261215-03.md) | 2026-12-15T15:46:00Z | steering | Lock single-source perf policies and cross-module invariants against recurring regressions |
| [JRN-20261215-02](2026-12-15/JRN-20261215-02.md) | 2026-12-15T15:12:30Z | steering | Remove --ignore-tags from watch_run_perf and forbid anomaly watcher tag suppression |
| [JRN-20261215-01](2026-12-15/JRN-20261215-01.md) | 2026-12-15T14:32:00Z | steering | Enforce Colab exec OS timeouts, watcher log-stall detection, and anomaly re-attachment |
| [JRN-20261214-06](2026-12-14/JRN-20261214-06.md) | 2026-12-14 16:38 CST | steering | Add automated musical and pad-playability audit CLI so chart blind spots are caught before human playtesting |
| [JRN-20261214-05](2026-12-14/JRN-20261214-05.md) | 2026-12-14 14:25 CST | steering | Block indirect menu-permission fishing in Stop hook instead of asking user to pick non-destructive follow-ups |
| [JRN-20261214-04](2026-12-14/JRN-20261214-04.md) | 2026-12-14 02:40 CST | steering | Lock perf thresholds across modules, auto-warn on fp32 non-MERT SSL archives, auto-prompt watch_run_perf, and guard peak RAM allocations in CI |
| [JRN-20261214-03](2026-12-14/JRN-20261214-03.md) | 2026-12-14 02:32 CST | steering | Add mid-run watch_run_perf.py anomaly wakeup, block prose perf deferrals in rsi_hook.py, and chunk fp32->fp16 SSL gather |
| [JRN-20261214-02](2026-12-14/JRN-20261214-02.md) | 2026-12-14 01:32 CST | steering | Align live CPU data stall (>15%) and GPU util (<75%) alarms across perf.py and rsi_hook.py (incl. user-pasted logs) |
| [JRN-20261214-01](2026-12-14/JRN-20261214-01.md) | 2026-12-14 00:47:00 | steering | Block schedule-timer bypass of [RSI-HOOK:UNRESOLVED-ANOMALY] and eliminate 15x-37x fp16->fp32->fp16 Tri-SSL loader bottleneck |
| [JRN-20261213-12](2026-12-13/JRN-20261213-12.md) | 2026-12-13 19:05:00 | steering | Add mechanical CUDA peak-VRAM telemetry and >=88% WDDM spillover warning across all trainers after rationalizing Ep 3 [PERF WARNING] |
| [JRN-20261213-11](2026-12-13/JRN-20261213-11.md) | 2026-12-13 18:46:00 | steering | Fix val Tri-SSL <=20 GiB OOM & sibling split cap, de-compress continuous-rsi.md to plain English, and document Control-leakage eval confound |
| [JRN-20261213-10](2026-12-13/JRN-20261213-10.md) | 2026-12-13 17:58:00 | steering | Generalize late-bug escape-ratchet across continuous-rsi.md and close local-vs-CI notebook/pre-push parity gap mechanically |
| [JRN-20261213-09](2026-12-13/JRN-20261213-09.md) | 2026-12-13 17:27:00 | improvement | Add unprimed blind_pressure eval mode (Layer 3b) with anti-leakage validation and empirical 0/3 -> 3/3 A/B verification |
| [JRN-20261213-08](2026-12-13/JRN-20261213-08.md) | 2026-12-13 17:19:00 | steering | Prevent retry-and-dismiss on worker crashes and tactical-fix-only closure via mechanical pre_submit guard + rule/trigger updates |
| [JRN-20261213-07](2026-12-13/JRN-20261213-07.md) | 2026-12-13 16:31:00 | steering | Enforce upfront fused-kernel library checks (SDPA/fla)+CPU/TPU fallback and fix-not-suggest discipline |
| [JRN-20261213-06](2026-12-13/JRN-20261213-06.md) | 2026-12-13 16:01:00 | steering | Add per-case agent-eval telemetry, Pro-tier grader policy (configs/agent_eval.json), eval-harness RSI, and drive all 15 suites to 100% pass |
| [JRN-20261213-05](2026-12-13/JRN-20261213-05.md) | 2026-12-13 15:35:00 | steering | Generic Pro-medium grader policy in configs/agent_eval.json, mechanical resolved-model verification, and eval-harness RSI |
| [JRN-20261213-04](2026-12-13/JRN-20261213-04.md) | 2026-12-13 15:16:00 | fix | Enforce hardware-floor audit upfront at feature-authoring time + fix GPU/val loops |
| [JRN-20261213-03](2026-12-13/JRN-20261213-03.md) | 2026-12-13 14:43:00 | mistake | Never report Ep 2-3 as clean while [PERF WARNING] banners fire; fix --reuse-session SSD cache bypass, parallel song prefetch, and DeltaNet O(log N) scan |
| [JRN-20261213-02](2026-12-13/JRN-20261213-02.md) | 2026-12-13 14:00:00 | mistake | Require config-diff audit before cloning training waves so proven knobs like `beat_grid_jitter_max_frames` are never silently dropped |
| [JRN-20261213-01](2026-12-13/JRN-20261213-01.md) | 2026-12-13 13:14:00 | mistake | Replace manual hot/archive rolling with Option B single-source-of-truth `scripts/sync_doc_indexes.py` + CI parity check |
| [JRN-20261212-01](2026-12-12/JRN-20261212-01.md) |  | steering | Enforce Epoch 2–3 perf-audit triage, BiDelta conv/ffn compilation, and L4/A100 batch scaling |
| [JRN-20261211-04](2026-12-11/JRN-20261211-04.md) |  | steering | Proactively pipeline independent parallel work instead of waiting passively on one Colab run |
| [JRN-20261211-03](2026-12-11/JRN-20261211-03.md) |  | steering | Pre-flight Drive payload/dtype audit, concurrent archive streaming, and warm session reuse on Colab mint/train runs |
| [JRN-20261211-02](2026-12-11/JRN-20261211-02.md) |  | steering | Trace `site-packages/` deprecation warnings to repo callers and fix corrupt OggS test stubs |
| [JRN-20261211-01](2026-12-11/JRN-20261211-01.md) |  | steering | Enforce real E2E CLI verification and inference corpus-load hygiene |
| [JRN-20261210-03](2026-12-10/JRN-20261210-03.md) |  | steering | Enforce E2E crossover/candle guardrails, scoreboard columns, and mandatory post-shift decode reset |
| [JRN-20261210-02](2026-12-10/JRN-20261210-02.md) |  | steering | Auto-enable CUDA `--compile` on Colab GPU launches and ban cloning stale `jit_compile: false` templates |
| [JRN-20261210-01](2026-12-10/JRN-20261210-01.md) |  | steering | Never permanently retire TPU V5E1 after transient fallback and prune orphaned TPU endpoints |
| [JRN-20261209-02](2026-12-09/JRN-20261209-02.md) |  | steering | Require mirrored per-module test files for sibling-module splits |
| [JRN-20261209-01](2026-12-09/JRN-20261209-01.md) |  | steering | Automatically copy sibling artwork/video and emit synced `#BGCHANGES` in `generator` |
| [JRN-20261208-06](2026-12-08/JRN-20261208-06.md) |  | steering | Zero-ignore per-warning `[META-WARN]` triage, `_tmp/axis_owners.json`, and watcher burn caps |
| [JRN-20261208-05](2026-12-08/JRN-20261208-05.md) |  | steering | Mechanical Plateau Auto-Pivot Alarm (`[META-WARN: plateau_auto_pivot]`) & Full Meta-Harness Telemetry |
| [JRN-20261208-04](2026-12-08/JRN-20261208-04.md) |  | steering | JRN-20261208-04 |
| [JRN-20261208-03](2026-12-08/JRN-20261208-03.md) |  | steering | JRN-20261208-03 |
| [JRN-20261208-02](2026-12-08/JRN-20261208-02.md) |  | steering | Resolve 3-way git push conflict with coordinator periodic push cadence |
| [JRN-20261208-01](2026-12-08/JRN-20261208-01.md) |  | steering | Enforce downward-ratcheting perf gates and concise 4-table mid-swarm status check-in |
| [JRN-20261207-13](2026-12-07/JRN-20261207-13.md) |  | steering | Close `perf-watch` Sub-Ceiling & Local E2E `[PERF WARNING]` Blind Spot + Fix In-Process SSL Reload Thrashing |
| [JRN-20261207-12](2026-12-07/JRN-20261207-12.md) |  | steering | Enforce Read-Only Blind OOD Audit & Ban Val Decode Micro-Tuning in `e2e-generation.md` |
| [JRN-20261207-11](2026-12-07/JRN-20261207-11.md) |  | steering | Consolidate empirical ML findings into `EXPERIMENT_LOG.md` and prefer code/consolidation over parallel docs/prose |
| [JRN-20261207-10](2026-12-07/JRN-20261207-10.md) |  | steering | Bound `perf-watch` `colab exec` probes with OS `timeout --kill-after=5 25` and `-c` |
| [JRN-20261207-09](2026-12-07/JRN-20261207-09.md) |  | steering | Promote loop-audit and pre-ship invariant check into always-on `continuous-rsi.md` |
| [JRN-20261207-08](2026-12-07/JRN-20261207-08.md) |  | steering | Promote living empirical laws sheet out of gitignored `_tmp/` into tracked `docs/research/EMPIRICAL_LAWS.md` |
| [JRN-20261207-07](2026-12-07/JRN-20261207-07.md) |  | steering | Switch burn thresholds to role-tiered policy and add Meta-RSI Loop Audit |
| [JRN-20261207-06](2026-12-07/JRN-20261207-06.md) |  | steering | Enforce proactive Self-Initiated Friction-to-Fix Gate and promote 3 self-discovered fixes |
| [JRN-20261207-05](2026-12-07/JRN-20261207-05.md) |  | steering | Enforce proactive Worst-Song Coverage Gate at every wave boundary |
| [JRN-20261207-04](2026-12-07/JRN-20261207-04.md) |  | steering | Enforce same-turn `[WARN]` board receipts, 2-tick escalation cap, and post-compaction coordinator model audit |
| [JRN-20261207-03](2026-12-07/JRN-20261207-03.md) |  | steering | Capture question-form steering pushbacks and reconcile standing swarm roles post-compaction |
| [JRN-20261207-02](2026-12-07/JRN-20261207-02.md) |  | steering | Always post 15m telemetry tagging `@coordinator` instead of staying silent when healthy |
| [JRN-20261207-01](2026-12-07/JRN-20261207-01.md) |  | steering | JRN-20261207-01 |
| [JRN-20261206-23](2026-12-06/JRN-20261206-23.md) |  | steering | Atomic same-turn replacement for standing Turn-1 swarm roles |
| [JRN-20261206-22](2026-12-06/JRN-20261206-22.md) |  | steering | Immediate `monitor` `[stall]` triage and live mid-swarm hotfix propagation |
| [JRN-20261206-21](2026-12-06/JRN-20261206-21.md) |  | steering | Autonomous execution of low-risk RSI fixes and GPU-vs-CPU lock split |
| [JRN-20261206-20](2026-12-06/JRN-20261206-20.md) |  | steering | JRN-20261206-20 |
| [JRN-20261206-19](2026-12-06/JRN-20261206-19.md) |  | steering | Enforce TPU `V5E1`-only policy and mechanically disable `V6E1` |
| [JRN-20261206-18](2026-12-06/JRN-20261206-18.md) |  | steering | Mandate pre-GREEN cold-start contradiction and adjacent-role audit in `agent-maintenance` |
| [JRN-20261206-17](2026-12-06/JRN-20261206-17.md) |  | steering | Codify Turn-1 vs. On-Demand swarm startup schedule including immediate perf agents |
| [JRN-20261206-16](2026-12-06/JRN-20261206-16.md) |  | steering | Enforce proactive `perf-watch` and `coder-perf` performance agents in swarm setup and tiering |
| [JRN-20261206-15](2026-12-06/JRN-20261206-15.md) |  | steering | Pin Orchestrator coordinator to top model and assign role-based Hydrogen worker effort tiers |
| [JRN-20261206-14](2026-12-06/JRN-20261206-14.md) |  | steering | Parallelize directory and multi-file targeted pytest runs via xdist |
| [JRN-20261206-13](2026-12-06/JRN-20261206-13.md) |  | steering | Enforce pre-launch sibling audit, early 60–90s wake-up, absolute CUDA watchdog ceiling, and B=32 sweep super-batching |
| [JRN-20261206-12](2026-12-06/JRN-20261206-12.md) |  | steering | Enforce corpus-wide data-integrity, skip-audit, and ETL roundtrip invariants |
| [JRN-20261206-11](2026-12-06/JRN-20261206-11.md) |  | steering | Ban useless `X as X` import aliases (`PLC0414`) and stdlib facade re-exports |
| [JRN-20261206-10](2026-12-06/JRN-20261206-10.md) |  | steering | Promote public module APIs and public-only `__all__` on splits |
| [JRN-20261206-09](2026-12-06/JRN-20261206-09.md) |  | steering | Mirror per-submodule tests in same change and default to flat sibling splits |
| [JRN-20261206-08](2026-12-06/JRN-20261206-08.md) |  | steering | Refactor `src/` module boundaries first so `tests/` follow and mirror them |
| [JRN-20261206-07](2026-12-06/JRN-20261206-07.md) |  | steering | Escalate skill/rule eval difficulty and variety on every iteration to prevent regressions |
| [JRN-20261206-06](2026-12-06/JRN-20261206-06.md) |  | steering | Switch file-size guard to soft hints with reduction playbook and enforce 100% RED→GREEN skill/rule evals |
| [JRN-20261206-05](2026-12-06/JRN-20261206-05.md) |  | steering | Enforce right-sized Python modules via downward-only file-size ratchet |
| [JRN-20261206-04](2026-12-06/JRN-20261206-04.md) |  | steering | Proactively drive both training and inference toward hardware ceilings for faster RSI |
| [JRN-20261206-03](2026-12-06/JRN-20261206-03.md) |  | steering | Instrument `src/` with durable telemetry first instead of throwaway probes |
| [JRN-20261206-02](2026-12-06/JRN-20261206-02.md) |  | steering | Audit per-song E2E stage rates and fix WDDM VRAM spillover instead of rationalizing totals |
| [JRN-20261206-01](2026-12-06/JRN-20261206-01.md) |  | steering | Ban perf-denominator gaming on E2E `[PERF WARNING]`s and batch Stage-2 modes/seeds |
| [JRN-20261205-12](2026-12-05/JRN-20261205-12.md) |  | steering | Enforce atomic sliced commits in git-and-ci rule |
| [JRN-20261205-11](2026-12-05/JRN-20261205-11.md) |  | steering | Ban hardcoded EXP/NOTE/JRN IDs in rules & skills |
| [JRN-20261205-10](2026-12-05/JRN-20261205-10.md) |  | steering | Replace static-threshold complacency with dynamic performance ratchet |
| [JRN-20261205-09](2026-12-05/JRN-20261205-09.md) |  | steering | Enforce CI context-budget caps & split coordinator/worker playbooks |
| [JRN-20261205-08](2026-12-05/JRN-20261205-08.md) |  | steering | Enforce Continuous RSI and Proactive Self-Improvement Across All Tasks (`always_on`) |
| [JRN-20261205-07](2026-12-05/JRN-20261205-07.md) |  | steering | Enforce First-Build Outer-Loop RSI Parity on New Autoresearch Profiles & Eval Harnesses |
| [JRN-20261205-06](2026-12-05/JRN-20261205-06.md) |  | steering | Flag slow GPU inference & chart generation (>30s/song or >15 ms/step) instead of passively reporting ETA |
| [JRN-20261205-05](2026-12-05/JRN-20261205-05.md) |  | steering | Flag >60s GPU-bound steady epochs, sweep sibling model families, and cut K4-GLA bottlenecks |
| [JRN-20261205-04](2026-12-05/JRN-20261205-04.md) |  | steering | Fix Missed Automatic Steering Capture on Terse Pushback & Plan-Execute Hand-Offs |
| [JRN-20261205-03](2026-12-05/JRN-20261205-03.md) |  | steering | Persist 0-CU Colab 503 Provisioning Retries & Always Schedule Real Timers |
| [JRN-20261205-02](2026-12-05/JRN-20261205-02.md) |  | steering | Generalize proactive command-log warning and anomaly triage into model_decision rule |
| [JRN-20261205-01](2026-12-05/JRN-20261205-01.md) |  | steering | Act proactively on google-colab-cli version update banners |
| [JRN-20261204-05](2026-12-04/JRN-20261204-05.md) |  | steering | Stage-2 free-run jack-loop & cache-parity triage gate + `.sm` playability handoff check |
| [JRN-20261204-04](2026-12-04/JRN-20261204-04.md) |  | steering | Cross-stage accelerator hot-path parity and `[PERF WARNING]` blocking gate |
| [JRN-20261204-03](2026-12-04/JRN-20261204-03.md) |  | steering | JRN-20261204-03 |
| [JRN-20261204-02](2026-12-04/JRN-20261204-02.md) |  | steering | JRN-20261204-02 |
| [JRN-20261204-01](2026-12-04/JRN-20261204-01.md) |  | steering | Gate live audit_agent_brain in CI, tighten hot-log cap to 25 KB, and block inline/flat log drift |
| [JRN-20261203-07](2026-12-03/JRN-20261203-07.md) |  | steering | Generalize accelerator routing by workload properties & `audit_train_log_perf` feedback |
| [JRN-20261203-06](2026-12-03/JRN-20261203-06.md) |  | steering | Automate swarm token-burn auditing (`scripts/audit_swarm_burn.py`) & context-rotation RSI |
| [JRN-20261203-05](2026-12-03/JRN-20261203-05.md) |  | steering | Codify swarm coordination efficiency controls and proactive RSI auto-fixing |
| [JRN-20261203-04](2026-12-03/JRN-20261203-04.md) |  | steering | Add selective read-only `verifier` for Tier-C `src/` PRs and champion promotions |
| [JRN-20261203-03](2026-12-03/JRN-20261203-03.md) |  | steering | Require `@researcher` (`search_web` + CPU checks) to own swarm moonshot ideation |
| [JRN-20261203-02](2026-12-03/JRN-20261203-02.md) |  | steering | Hand off live mid-run watching to dedicated read-only `perf-watch` worker |
| [JRN-20261203-01](2026-12-03/JRN-20261203-01.md) |  | steering | Enforce active live mid-run performance & health watchdog across swarm lanes |
| [JRN-20261202-04](2026-12-02/JRN-20261202-04.md) |  | steering | Persist Stage-2 → Stage-1 carryover playbook in `itgpt-onset.md` |
| [JRN-20261202-03](2026-12-02/JRN-20261202-03.md) |  | steering | Hoist shared speedups into `src/` and sweep all sibling call sites |
| [JRN-20261202-02](2026-12-02/JRN-20261202-02.md) |  | steering | Enforce pre-launch CUDA batching/cache check & immediate pushback promotion |
| [JRN-20261202-01](2026-12-02/JRN-20261202-01.md) |  | steering | Treat perf-audit WARN & Ep 1 >180s stalls as blocking auto-fix triggers |
| [JRN-20261201-12](2026-12-01/JRN-20261201-12.md) |  | steering | Enforce universal pre-launch Evidence-ROI gate across all tiers (ban habit/filler runs and unverified folklore) |
| [JRN-20261201-11](2026-12-01/JRN-20261201-11.md) |  | steering | Audit training speed against hardware rooflines (MFU, H2D GB/ep, compile, supervised-token ratio) |
| [JRN-20261201-10](2026-12-01/JRN-20261201-10.md) |  | steering | Flag >15s single-module unit tests and enforce host CPU mutex during OOF sweeps |
| [JRN-20261201-09](2026-12-01/JRN-20261201-09.md) |  | steering | Audit inner `data_wait_s` vs `gpu_compute_s`, cross-tier GPU scaling, and speedup-flag propagation on cloned configs |
| [JRN-20261201-08](2026-12-01/JRN-20261201-08.md) |  | steering | Enforce hard wave-boundary adversarial process interrogation even when metrics improve |
| [JRN-20261201-07](2026-12-01/JRN-20261201-07.md) |  | steering | Codify 3-way idea engine (analyst + researcher + coordinator) in swarm autoresearch |
| [JRN-20261201-06](2026-12-01/JRN-20261201-06.md) |  | steering | Mandate per-wave end-to-end wall-clock utilization audit across inner loops and outer infra |
| [JRN-20261201-05](2026-12-01/JRN-20261201-05.md) |  | steering | Keep Colab sessions warm via --idle-timeout 25 and persist TPU XLA cache |
| [JRN-20261201-04](2026-12-01/JRN-20261201-04.md) |  | steering | Apply RSI speedup-first profiling equally to both GPU and TPU lanes |
| [JRN-20261201-03](2026-12-01/JRN-20261201-03.md) |  | steering | Lock each swarm worker to a fixed accelerator matching its roster name (`lane-local` for local GPU) |
| [JRN-20261201-02](2026-12-01/JRN-20261201-02.md) |  | steering | Enforce RSI speedup-first continuous profiling for >5 min bottlenecks |
| [JRN-20261201-01](2026-12-01/JRN-20261201-01.md) |  | steering | Never request A100 --high-mem (auto-disable in colab_run_remote.sh + skill policy) |
| [JRN-20261130-01](2026-11-30/JRN-20261130-01.md) |  | steering | Make GitHub Actions CI status polling deterministic |
| [JRN-20261129-04](2026-11-29/JRN-20261129-04.md) |  | steering | Permanently hold out zombie_maker from all train and val data |
| [JRN-20261129-03](2026-11-29/JRN-20261129-03.md) |  | steering | Shard monolithic log files into hot indexes + per-entry files with size guardrails |
| [JRN-20261129-02](2026-11-29/JRN-20261129-02.md) |  | steering | Never leave GitHub repo CI tests failing on origin/master |
| [JRN-20261129-01](2026-11-29/JRN-20261129-01.md) |  | steering | Add generic Swarm mode and Stage-2 step-selection profile to autoresearch skill |
| [JRN-20261128-11](2026-11-28/JRN-20261128-11.md) |  | steering | Make TensorBoard opt-in and stop auto-starting it |
| [JRN-20261128-10](2026-11-28/JRN-20261128-10.md) |  | steering | Default colab_run_remote.sh and colab-gpu-stepcovnet to --high-mem |
| [JRN-20261128-09](2026-11-28/JRN-20261128-09.md) |  | steering | Make agent entrypoints, eval runner, and cloud bootstrap harness-agnostic |
| [JRN-20261128-08](2026-11-28/JRN-20261128-08.md) |  | steering | Enforce test-diff gate in pre_submit, add c8c5435 worker tests, and fix 27 Codacy ErrorProne issues |
| [JRN-20261128-07](2026-11-28/JRN-20261128-07.md) |  | steering | Upgrade autoresearch skill and profiles for RSI loop (validated via skill-local TDD eval) |
| [JRN-20261128-06](2026-11-28/JRN-20261128-06.md) |  | steering | Keep local skill and rule eval prompts untracked and gitignored |
| [JRN-20261128-05](2026-11-28/JRN-20261128-05.md) |  | steering | Add skill-local and rule-local TDD evals and hill-climbing runner |
| [JRN-20261128-04](2026-11-28/JRN-20261128-04.md) |  | steering | Add dedicated onset-evaluation skill and router entry |
| [JRN-20261128-03](2026-11-28/JRN-20261128-03.md) |  | steering | Replace always_on caps and scripts-execution rule with model_decision rules and skill runbooks |
| [JRN-20261128-02](2026-11-28/JRN-20261128-02.md) |  | steering | Restructure agent setup for progressive disclosure and single-source-of-truth rules |
| [JRN-20261128-01](2026-11-28/JRN-20261128-01.md) |  | steering | Commit and push to the remote after each verified phase on multi-phase tasks |
| [JRN-20261127-01](2026-11-27/JRN-20261127-01.md) |  | steering | Never declare a stage saturated or nudge to move on without auditing worst error slices first |
| [JRN-20261126-03](2026-11-26/JRN-20261126-03.md) |  | steering | Sync live Colab TensorBoard to `MyDrive/StepCOVNet/live_tb/` + enforce cloud-VM defaults in `AGENTS.md` |
| [JRN-20261126-02](2026-11-26/JRN-20261126-02.md) |  | steering | Remember cloud-VM google-colab-cli bootstrap (never claim Colab can't be launched from cloud VMs) |
| [JRN-20261126-01](2026-11-26/JRN-20261126-01.md) |  | steering | GPU priority order is L4 → T4 → local → A100 and agent launches Colab autonomously |
| [JRN-20260817-02](2026-08-17/JRN-20260817-02.md) |  | steering | Whats-next skill is how to choose, not the scoreboard |
| [JRN-20260817-01](2026-08-17/JRN-20260817-01.md) |  | steering | Stay on onset — no selection until asked |
| [JRN-20260816-02](2026-08-16/JRN-20260816-02.md) |  | steering | DDCL full-split must not pre-stack memlen windows |
| [JRN-20260816-01](2026-08-16/JRN-20260816-01.md) |  | steering | Literature chain DDCL then ITGPT, not `final_data` |
| [JRN-20260815-03](2026-08-15/JRN-20260815-03.md) |  | steering | Stop DDC placement eval unless asked |
| [JRN-20260815-02](2026-08-15/JRN-20260815-02.md) |  | steering | Onset/placement only — no DDC step selection unless asked |
| [JRN-20260815-01](2026-08-15/JRN-20260815-01.md) |  | steering | DDC TensorBoard uses one stage logs tree with per-run folders |
| [JRN-20260814-01](2026-08-14/JRN-20260814-01.md) |  | steering | Cite prior art; paper ledger is the citation home |
| [JRN-20260807-03](2026-08-07/JRN-20260807-03.md) |  | steering | Hard locality masks are diagnostic, not the product path |
| [JRN-20260807-02](2026-08-07/JRN-20260807-02.md) |  | steering | Do not recommend ladder scale-up unless asked |
| [JRN-20260807-01](2026-08-07/JRN-20260807-01.md) |  | steering | Evidence before suggesting the next train |
| [JRN-20260802-04](2026-08-02/JRN-20260802-04.md) |  | steering | A green test suite hid a dead feature for months |
| [JRN-20260802-03](2026-08-02/JRN-20260802-03.md) |  | steering | Warm start on a ladder run contradicted a standing scratch-only rule |
| [JRN-20260802-02](2026-08-02/JRN-20260802-02.md) |  | steering | Fix the directory layout, not the launcher |
| [JRN-20260802-01](2026-08-02/JRN-20260802-01.md) |  | steering | PowerShell `1>` + Tee hides console |
| [JRN-20260801-02](2026-08-01/JRN-20260801-02.md) |  | steering | whats-next "do it" contract |
| [JRN-20260801-01](2026-08-01/JRN-20260801-01.md) |  | steering | whats-next orientation stack |
| [JRN-20260725-04](2026-07-25/JRN-20260725-04.md) |  | steering | Check for uncommitted work before renormalizing line endings |
| [JRN-20260725-03](2026-07-25/JRN-20260725-03.md) |  | steering | STEPCOVNET_NO_WSL=1 silently forces Windows CPU |
| [JRN-20260725-02](2026-07-25/JRN-20260725-02.md) |  | steering | WSL shell scripts must be checked out LF |
| [JRN-20260725-01](2026-07-25/JRN-20260725-01.md) |  | steering | Commit messages via repeated -m, never a scratch file |
| [JRN-20260724-01](2026-07-24/JRN-20260724-01.md) |  | steering | Scale-up naming + TB run suffixes |
| [JRN-20260723-02](2026-07-23/JRN-20260723-02.md) |  | steering | Do not fork artifact dirs on hyperparam reruns |
| [JRN-20260723-01](2026-07-23/JRN-20260723-01.md) |  | steering | Start TensorBoard with training |
| [JRN-20260716-01](2026-07-16/JRN-20260716-01.md) |  | steering | Training output must remain live |
| [JRN-20260703-02](2026-07-03/JRN-20260703-02.md) |  | steering | Prefer create_autospec and patch autospec in tests |
| [JRN-20260630-03](2026-06-30/JRN-20260630-03.md) |  | steering | Repo-root `_tmp_*` scratch + same-turn self-improvement |
| [JRN-20260630-02](2026-06-30/JRN-20260630-02.md) |  | steering | Autoresearch must consume full time budget |
| [JRN-20260630-01](2026-06-30/JRN-20260630-01.md) |  | steering | Clean up commit scope before committing |
| [JRN-20260628-08](2026-06-28/JRN-20260628-08.md) |  | steering | WSL GPU — one job at a time |
| [JRN-20260628-07b](2026-06-28/JRN-20260628-07b.md) |  | steering | JRN-20260628-07b |
| [JRN-20260628-07](2026-06-28/JRN-20260628-07.md) |  | steering | Log full run series; check before re-run suggestions |
| [JRN-20260628-06b](2026-06-28/JRN-20260628-06b.md) |  | steering | JRN-20260628-06b |
| [JRN-20260628-06](2026-06-28/JRN-20260628-06.md) |  | steering | Tide overfit free-run bar = 1.0 |
| [JRN-20260628-05b](2026-06-28/JRN-20260628-05b.md) |  | steering | JRN-20260628-05b |
| [JRN-20260628-05](2026-06-28/JRN-20260628-05.md) |  | steering | Auto-log EXP after offline eval — no ask |
| [JRN-20260628-04](2026-06-28/JRN-20260628-04.md) |  | steering | Systematic temp file handling |
| [JRN-20260628-03](2026-06-28/JRN-20260628-03.md) |  | steering | Same-turn promotion — artifact before journal |
| [JRN-20260628-02](2026-06-28/JRN-20260628-02.md) |  | steering | Journal on steering corrections, not only long sessions |
| [JRN-20260628-01](2026-06-28/JRN-20260628-01.md) |  | steering | Training output hidden in log files |
| [JRN-20260606-09](2026-06-06/JRN-20260606-09.md) |  | steering | Dense seed after model init caused train lottery |
| [JRN-20260606-08](2026-06-06/JRN-20260606-08.md) |  | steering | Timestamps from system clock only |
| [JRN-20260606-07](2026-06-06/JRN-20260606-07.md) |  | steering | Newest-first research logs |
| [JRN-20260606-06](2026-06-06/JRN-20260606-06.md) |  | steering | Skills index without SKILL.md files |
| [JRN-20260606-05](2026-06-06/JRN-20260606-05.md) |  | steering | Ablation threshold sweep None min_gap TypeError |
| [JRN-20260606-04](2026-06-06/JRN-20260606-04.md) |  | steering | F1=0 without running diagnostics first |
| [JRN-20260606-03](2026-06-06/JRN-20260606-03.md) |  | steering | WSL GPU env not sourced — silent CPU fallback |
| [JRN-20260606-02](2026-06-06/JRN-20260606-02.md) |  | steering | Ordered training vs Hungarian eval collapsed conv1d F1 |
| [JRN-20260606-01](2026-06-06/JRN-20260606-01.md) |  | steering | Wrong calendar dates in research logs |
