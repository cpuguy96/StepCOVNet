# Profile: code-health

Non-model autoresearch loop for **mock hygiene**, **monolith modularization**, **CI/hook parity**, **test reliability**, and **type/lint/docs integrity** across `src/stepcovnet/desktop/`, `tools/`, `scripts/`, `web/`, `mobile/`, and `tests/`. Skips GPU/Colab training obligations.

## Success criteria

- Measurable reduction in tracked debt counters with **100% test pass rate** and **100% branch coverage** on targeted Python modules:
  - `python scripts/audit_test_mocks.py --report` (`private` mock count ratcheted down in `configs/ci/mock_hygiene_baseline.json` or equivalent baseline).
  - `python scripts/audit_file_sizes.py` (excess lines reduced on oversized non-model modules via clean package/module splits preserving public re-exports).
  - `python scripts/audit_agent_brain.py`, `python scripts/audit_workflows.py`, `python scripts/audit_pragma_hygiene.py` all green (`0` violations).

## Preflight

- No GPU/Colab session required. Never alter ML model math, architecture, or training hyperparams.

## Orient

1. `python scripts/audit_test_mocks.py --report` (top legacy private-mock files).
2. `python scripts/audit_file_sizes.py` (largest non-model Python files; `wc -l web/src/**/*.tsx web/desktop/**/*.tsx mobile/src/**/*.tsx` for frontend hubs).
3. `python scripts/audit_agent_brain.py` and `python scripts/audit_workflows.py`.

## Iteration loop

1. **Select highest-ROI slice:** Pick one concrete non-model file or subsystem (e.g., top private-mock test file, one oversized desktop/web module, or a local-vs-CI hook parity gap).
2. **Refactor cleanly:** Replace private-helper mocks with public-contract / temp-dir / unmocked-boundary tests, or extract cohesive submodules keeping backward-compatible re-exports.
3. **Verify:** Run targeted `pytest --cov` (100% stmt/branch on touched modules), `python pre_submit.py --fast`, frontend checks if touched, and blind diff audit.
4. **Ratchet:** Update baseline counts downward so debt cannot regress; commit, push, and monitor GitHub CI.

## Anti-spam

- Never silence lint/type/mock rules with pragmas or `--allow-increase` escapes; fix the underlying coupling.
- Never split files arbitrarily into tiny fragments; split only along clear domain boundaries.
