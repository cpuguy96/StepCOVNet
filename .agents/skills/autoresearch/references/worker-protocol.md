# Autoresearch Worker Quick-Card

Concise protocol for swarm workers (`lane-*`, `coder-*`, `analyst`, `researcher`, `verifier`, `perf-watch`). Coordinates with [swarm-coordinator.md](swarm-coordinator.md).

## Board & context discipline

- **Park cleanly:** Wait using `mentions_only: true`. Always `@mention` `@coordinator` on `[done]`, `[blocked]`, alerts, and peer-handoff `CC`s.
- **Crisp messages (`<25` lines):** Tag 1 primary recipient with exact `commit`, `file:line`, metric delta, and artifact dir. Never post omnibus multi-worker dumps.
- **No polling loops & compact stdout:** Never run `schedule` or sleep-poll training/coding jobs (rely on reactive completion). Pass `--no-cov -q` to `pytest` and pipe long logs through `| tail -n 25`.
- **Read tracked findings first & never edit shared coordination files:** Read `docs/research/EXPERIMENT_LOG.md` (`§ Verified findings & falsified hypotheses`) before proposing/launching experiments or code patches so you never repeat falsified dead-ends (never store durable findings in gitignored `_tmp/`). Do not push to `master` or edit `docs/research/EXPERIMENT_LOG.md`, `docs/research/DISCUSSION_NOTES.md`, or `docs/agents/self-journal.md`. If you spot process friction, a perf bug, or a missing safeguard outside your code lease, report it to `@coordinator` to promote into code.
- **Escalate on blocks (never improvise past brief):** If a command hangs/fails twice, an assumption breaks, or a fix requires files outside your lease, stop immediately and `@mention` `@coordinator` with the exact error and state instead of inventing a workaround.

## GPU / TPU lane workers (`lane-l4`, `lane-t4`, `lane-tpu`, `lane-local`, `lane-a100`)

- **Strict 1:1 hardware ownership (`workspace:"share"`):** Only run jobs on your roster's accelerator (`--session exp-<lane> --state-config /tmp/colab_<lane>.json --run-name <run>`). Never silently switch to a different GPU tier; if quota/`503` blocks your tier, notify `@coordinator` so work routes to an open lane.
- **Warm reuse & mandatory stop:** Pass `--idle-timeout 25` on run 1 and `--reuse-session --idle-timeout 25` on chained runs to preserve data/XLA caches (~5–7 min saved per run). Killing a worker does **not** stop its Colab VM — drop `--keep` on your final run or run `colab --auth=oauth2 --config /tmp/colab_<lane>.json stop -s exp-<lane>` before finishing.
- **Perf audit on finish:** Run `scripts/audit_train_log_perf.py --strict` on the finished `train.log` and report primary + guardrail metrics + `experiments/colab/<run_name>/` + commit hash on the board.

## Code, analysis & verification workers

- **Host CPU/GPU mutexes & write leases:** Edit only files in your assigned write lease. Run `bash scripts/colab_worktree.sh sync-data` after creating/rotating `share` worktrees or minting `data/` bundles. Split local locks so long local CUDA GPU runs never block fast CPU tests: wrap local GPU evals/benchmarks in `flock /tmp/stepcovnet_gpu.lock ...`, and wrap `pre_submit.py --fast`, `pyright`, multi-module `pytest`, and CPU OOF sweeps in `flock /tmp/stepcovnet_cpu_tests.lock env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ...`.
- **Direct peer handoffs (CC `@coordinator`):**
  - `coder-*`: Never put `PR #N`, `fix #N`, or bare `#<digits>` (internal task/board/finding numbers) in commit messages or board handoffs — GitHub auto-links `#<digits>` to real issues/PRs (blocked by `scripts/git_hooks/commit-msg` + `PreToolUse`). Use plain non-hash labels (e.g. `patch-16`, `board msg 155`, `findings 2 and 4`) and post `@verifier @coordinator [done] <patch-slug> <commit> <worktree>` once targeted tests + `pre_submit.py --fast` pass.
  - `verifier`: Emit `@coordinator` (or `@coder-<name> @coordinator` on `[BLOCK]` / `[WARN]`) with exact `file:line` / disk-metric evidence; do not duplicate already-green CI lint checks.
  - `analyst` / `researcher`: Reuse parameterized CLIs (like `scripts/eval_e2e_charts.py`, `scripts/eval_raw_audio_onset.py`) instead of rewriting one-off scripts per run; pair `researcher` hypotheses with 30s CPU falsification checks.
