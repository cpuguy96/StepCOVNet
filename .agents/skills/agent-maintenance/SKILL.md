---
name: agent-maintenance
description: Handles user steering corrections ("remember this", "always/don't ...", "stop asking..."), retrospective pushback ("why didn't you...", "you should have..."), and terse mid-task or question-form critiques ("why do you...", "why did you...", "why are you...", "isn't that confusing?", "you missed...", "again you...", "once again..."), including Plan-Execute hand-offs, by promoting the smallest durable artifact with a JRN receipt, runs skill-local TDD hill-climbing evals (.agents/skills/<skill>/evals/suite.json), and audits/refreshes agent rules, skills, and AGENTS.md ("refresh agent brain", "refresh all rules", "audit rules").
---

# Agent maintenance

Three workflows for keeping agent behavior aligned with repo conventions, user steering, and local evals.

## A. Steering correction promotion (same turn)

Run in the **same turn** whenever the user corrects agent *process* (how you decide, route, log, commit, or run tools), pushes back retrospectively or mid-task (`"why do you..."`, `"why did you..."`, `"why are you..."`, `"why didn't you..."`, `"isn't that confusing?"`, `"stop asking..."`, `"you missed..."`, `"you should have..."`, `"again you..."`, `"once again..."`), or says **remember this**. If running in Plan Mode before `exit_plan_mode`, include Workflow A promotion explicitly in the plan alongside the immediate tactical fix so the execution model cannot skip it. Never reply with only a verbal acknowledgment (`"fair point"`) or only the tactical fix; immediately promote the fix into the smallest durable artifact, add a local eval check, and prepend a `JRN-…` receipt.

### Context budget & decision tree

Pick the **smallest durable layer** (stop at the first match):

| Layer | Context cost | Use for |
| ----- | ------------ | ------- |
| **Skill section** (`.agents/skills/<skill>/SKILL.md`) | Loaded on task match | Multi-step procedures, runbooks, tool commands, workflows |
| **Scoped rule** (`.agents/rules/*.md`, `trigger: glob`) | Loaded when matching files are touched | File-scoped constraints (`**/*.py`, `docs/**`) |
| **Model-decision rule** (`.agents/rules/*.md`, `trigger: model_decision`) | Loaded on task match (or via `AGENTS.md` links) | Short declarative policies across non-file tasks (git/CI, Python env) |
| **Universal rule** (`trigger: always_on`) | Loaded every turn (**last resort**) | Only constraints truly unavoidable on every single turn |
| **Live scoreboard** ([EXPERIMENT_LOG.md](../../../docs/research/EXPERIMENT_LOG.md) § Current phase) | On research orient | Live metrics, `EXP-…` IDs, today's next action (never put in rules/skills) |
| **Router** ([AGENTS.md](../../../AGENTS.md), mirrored via [CLAUDE.md](../../../CLAUDE.md)) | Entry only | Task-index rows only — never paste rules or procedure prose here |
| **Code / tests** | Zero prompt cost | Mechanical bugs or checks enforceable in scripts/tests |

Keep **one** enforcement home (do not duplicate the same rule across `AGENTS.md`, rules, and skills). Put runbooks in skills, not rules.

### Same-turn steps

1. **Red/green eval (Workflow C below):** Add or tighten a failing eval case inside the target's local suite (`.agents/skills/<skill>/evals/suite.json` or `.agents/rules/evals/<rule>.json` — **local-only and gitignored; never commit or force-add prompt suites to git**).
2. **Implement, dedupe & cold-start contradiction audit** in the chosen artifact (plus tests/code if applicable). Before running the GREEN eval, re-read the entire target file and trace its calling/entry workflow from a cold start to remove contradicting older clauses (e.g., an earlier "on demand" or "skip" line above your new rule) and check adjacent roles/launch steps for the same blind spot — never patch only the single sentence or table the user named.
3. **Verify (no mocked helpers; bounded blind audit BEFORE journaling):** Never mock the exact internal helper under test (`monkeypatch.setattr(mod, "_helper", ...)`) when verifying that helper's real side effects (disk cache writes, atomic writes, firewalls) — verify unmocked side effects on real temp files. Complete a zero-context blind `pro` audit **before** writing the `JRN-…` receipt or marking the task done, **capped at `<= 2` fix-recheck rounds** and strictly scoped to **realistic failures matching the component's real threat model** (a cooperative local agent reminder/lint hook like `tools/agent/rsi_hook.py` or `tools/agent/rsi_shell_parse.py` is **not** an adversarial security WAF/sandbox—never hand-roll a full POSIX/bash language grammar to appease contrived edge cases; `>= 3` blind-audit spawns in one turn trigger `[RSI-HOOK:AUDIT-THRASH]` via `count_turn_blind_audits`, requiring you to stop patching edge cases, zoom out, simplify/prune or use a standard library/tool, and converge). Run `python scripts/audit_agent_brain.py`, `python scripts/eval_agent_setup.py validate`, and Workflow C step 4 (`run_agent_eval.py` or `eval_agent_setup.py attach-telemetry` + `score --strict --baseline ...`) to confirm **`FIXED (FAIL -> PASS)`**, **`REGRESSED: none`**, **`STILL FAILING: none`**, **100% pass rate**, and **efficiency gate `PASS`** (`turns`, `tool_calls`, `input_tokens`, `output_tokens`, `duration_ms` same or better). Fix any failing case or efficiency regression in the same turn.
4. **Prepend receipt** by creating `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md` (with YAML frontmatter `timestamp`, `category`, `title` + `# JRN-YYYYMMDD-NN: ...` body + mandatory substantive `**Root cause**` `>= 40` chars naming the concrete gate/test/check/mock/hook/code mechanism that missed it, verified repo-relative `**Artifact**` paths that exist on disk, eval case IDs, and one-line `Action taken`) and running `python scripts/sync_doc_indexes.py` to update [self-journal.md](../../../docs/agents/self-journal.md) (`<= 20` hot rows) and roll older rows into `docs/agents/journal/INDEX_ARCHIVE.md`. Shallow boilerplate excuses, missing/broken artifact paths, and journal-only entries fail CI (`tests/docs_integrity_test.py` and `scripts/audit_agent_brain.py`).
5. **Confirm in chat**: artifact updated, eval delta, `JRN-…` ID, and layer chosen.

## B. Brain refresh / audit

Run on **refresh agent brain**, **refresh all rules**, **audit rules**, or after structural changes to `.agents/`:

1. Refresh state (`git status`, `git ls-files`) and read each `.agents/rules/*.md` from disk to inspect scope, trigger fit (`model_decision` vs `glob` vs `always_on`), staleness, and overlap with skills or `AGENTS.md`.
2. Run `python scripts/audit_agent_brain.py` and `python scripts/eval_agent_setup.py validate` from repo root.
3. Fix any drift, broken links, dead-track references, bloated `always_on`/rule/`AGENTS.md`/`SKILL.md` context budgets, inline hot-log bloat, unsharded sibling logs / flat sharded-doc sprawl, missing local eval suites, or runbooks sitting in rules instead of skills.
4. Re-run both checks until exit code `0`.
5. Prepend a `JRN-…` entry in [self-journal.md](../../../docs/agents/self-journal.md) only if material edits were made; otherwise report **clean — no edits**.

## C. Skill-local TDD hill-climbing

Whenever improving or adding a skill or rule (or fixing a trigger miss / behavioral slip):

1. **Add or tighten harder, varied failing evals first (anti-regression ratchet):** Edit only the target skill's `.agents/skills/<skill>/evals/suite.json` (or `.agents/rules/evals/<rule>.json` — kept local and gitignored; never check eval prompts into git) to add/tighten `trigger_cases` and/or `behavior_cases`. **Never delete or weaken passing cases** to hit 100% — retain prior cases as regression guards and escalate difficulty and variety on each iteration (prefer `eval_mode: "blind_pressure"` — unprimed Layer 3b prompts mechanically checked against rule/path leakage, runnable via `run_agent_eval.py --blind-only` — for compliance and tempting-shortcut behavior tests; combine with boundary/trade-off edge cases, compound multi-constraint scenarios, and near-miss negative trigger controls, never keyword-echo softballs). Validate with `python scripts/eval_agent_setup.py validate --skill <skill>`.
2. **Establish baseline (must fail new/tightened checks):** Run `python scripts/run_agent_eval.py --skill <skill> --tag base_<skill> --backend <openai|anthropic|gemini|cmd>` (auto-captures `turns`, `tool_calls`, `input_tokens`, `output_tokens`, `cached_tokens`, `duration_ms` and reads the generic Pro-medium grader policy from `configs/agent_eval.json`), or `--backend dump` with isolated per-case subagents **before editing disk** (never treat a workspace-bound subagent run after applying edits or under live `always_on` rule injection as an uncontaminated Control/RED baseline — it can read live `.agents/` and post-fix `src/` files on disk; rubric grading verified against `configs/agent_eval.json` — Pro family + medium effort, never self-grading on lighter tiers or Helium aliases) + `python scripts/eval_agent_setup.py attach-telemetry --predictions logs/agent_evals/base_<skill>.json --case <id>=<transcript_or_id>` (plus `--grader-transcript-map` for grader model verification). If a new/tightened case passes on baseline, tighten the eval first so baseline fails (`RED`).
3. **Edit the skill / rule** cleanly (sharpen trigger `description` or clarify steps in plain English without telegraphic compression or bloating prompt size; prefer code/tests over prose whenever a failure is mechanically enforceable).
4. **Re-eval & hill-climb diff (100% pass, full telemetry, verified Pro-medium grader, zero regressions):** Re-run `python scripts/run_agent_eval.py --skill <skill> --tag cand_<skill> --baseline logs/agent_evals/base_<skill>.json --backend <...>` (API/CLI backends auto-capture telemetry via `run_agent_eval.py`; for subagent `--backend dump` runs, execute each case in its own isolated subagent, attach all per-case candidate + grader transcripts via `eval_agent_setup.py attach-telemetry`, and score via `eval_agent_setup.py score --strict --skill <skill> --predictions ... --baseline logs/agent_evals/base_<skill>.json`). Require **`FIXED (FAIL -> PASS)`**, **`REGRESSED: none`**, **`STILL FAILING: none`**, **100% pass rate**, **100% per-case telemetry coverage**, **verified Pro-medium grader model** (`configs/agent_eval.json`), and **efficiency gate `PASS`** (`--strict` exit `0`; matched-case `turns`, `tool_calls`, `input_tokens`, `output_tokens`, `duration_ms` stay the same or better / non-dominated).
5. **Eval-suite & harness RSI:** Continuous RSI applies to the eval suite and harness itself — proactively audit and ratchet blind spots (missing operational metrics, partial coverage, self-grading or alias drift like `pro -> helium`, uncalibrated jitter thresholds, and stale/softball cases) into `configs/agent_eval.json` and `tools/agent_eval_*.py` without waiting for the user to spot them.
