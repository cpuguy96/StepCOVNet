---
name: agent-maintenance
description: Handles user steering corrections ("remember this", "always/don't ..."), retrospective pushback ("why didn't you...", "you should have..."), and terse mid-task behavioral critiques ("why do you...", "why did you...", "you missed...", "again you..."), including Plan-Execute hand-offs, by promoting the smallest durable artifact with a JRN receipt, runs skill-local TDD hill-climbing evals (.agents/skills/<skill>/evals/suite.json), and audits/refreshes agent rules, skills, and AGENTS.md ("refresh agent brain", "refresh all rules", "audit rules").
---

# Agent maintenance

Three workflows for keeping agent behavior aligned with repo conventions, user steering, and local evals.

## A. Steering correction promotion (same turn)

Run in the **same turn** whenever the user corrects agent *process* (how you decide, route, log, commit, or run tools), pushes back retrospectively or mid-task (`"why do you..."`, `"why didn't you..."`, `"you missed..."`, `"you should have..."`, `"again you..."`), or says **remember this**. If running in Plan Mode before `exit_plan_mode`, include Workflow A promotion explicitly in the plan alongside the immediate tactical fix so the execution model cannot skip it. Never reply with only a verbal acknowledgment (`"fair point"`) or only the tactical fix; immediately promote the fix into the smallest durable artifact, add a local eval check, and prepend a `JRN-…` receipt.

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
3. **Verify:** Run `python scripts/audit_agent_brain.py`, `python scripts/eval_agent_setup.py validate`, and run `python scripts/run_agent_eval.py` (or `python scripts/eval_agent_setup.py score --strict` with a harness-produced `predictions.json`) against the baseline to confirm **`FIXED (FAIL -> PASS)`**, **`REGRESSED: none`**, **`STILL FAILING: none`**, and a **100% pass rate** across the entire updated skill/rule suite. Never finish below 100% with `STILL FAILING` cases; fix any stale prose or eval drift in the same turn.
4. **Prepend receipt** by creating `docs/agents/journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md` (title `# JRN-YYYYMMDD-NN: ...`) with `Timestamp` (`YYYY-MM-DD HH:MM:SS` from system clock), `Artifact` path + layer, eval case ID(s), and one-line `Action taken`, and prepending 1 summary row linking `[JRN-YYYYMMDD-NN](journal/YYYY-MM-DD/JRN-YYYYMMDD-NN.md)` to [self-journal.md](../../../docs/agents/self-journal.md) (keep newest 20 rows hot; roll older rows into `docs/agents/journal/INDEX_ARCHIVE.md`). Journal-only entries without an artifact are incomplete.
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

1. **Add or tighten harder, varied failing evals first (anti-regression ratchet):** Edit only the target skill's `.agents/skills/<skill>/evals/suite.json` (or `.agents/rules/evals/<rule>.json` — kept local and gitignored; never check eval prompts into git) to add/tighten `trigger_cases` and/or `behavior_cases`. **Never delete or weaken passing cases** to hit 100% — retain prior cases as regression guards and escalate difficulty and variety on each iteration (boundary/trade-off edge cases, implicit/paraphrased or tempting-shortcut prompts without literal rule jargon, compound multi-constraint scenarios, and near-miss negative trigger controls — not keyword-echo softballs). Validate with `python scripts/eval_agent_setup.py validate --skill <skill>`.
2. **Establish baseline (must fail the new/tightened check):** Run `python scripts/run_agent_eval.py --skill <skill> --tag base_<skill> --backend <openai|anthropic|gemini|cmd>` (or `--backend dump` to run prompts via your active harness's native subagents and save `logs/agent_evals/base_<skill>.json`). If a new/tightened case already passes before the skill/rule edit, tighten the eval prompt, deterministic checks, or rubric first until the baseline fails so the change proves `FAIL -> PASS`.
3. **Edit the skill / rule** cleanly (e.g. sharpen frontmatter `description` for trigger F1, or clarify steps/constraints for behavior).
4. **Re-eval & hill-climb diff (100% pass rate, zero regressions):** Re-run `python scripts/run_agent_eval.py --skill <skill> --tag cand_<skill> --baseline logs/agent_evals/base_<skill>.json --backend <...>` (or score via `python scripts/eval_agent_setup.py score --strict --skill <skill> --predictions ... --baseline logs/agent_evals/base_<skill>.json`). Require **`FIXED (FAIL -> PASS)`** on targeted case(s), **`REGRESSED: none`**, **`STILL FAILING: none`**, and **100% pass rate** (`--strict` exit code `0`) on the entire suite before finishing or committing.
