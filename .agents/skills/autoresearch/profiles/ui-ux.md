# Profile: ui-ux

Non-model autoresearch loop for **Website (`web/src/`)**, **Desktop Studio (`web/desktop/`)**, **Mobile App (`mobile/src/`)**, chart playback overlays, Store listings, and `resources/architecture.svg`. Skips all GPU/Colab/ML-training obligations.

Design contract: [DESIGN_SYSTEM.md](../../../../docs/DESIGN_SYSTEM.md) · [web-ui-design](../../web-ui-design/SKILL.md) · [hig-and-anti-slop.md](../../web-ui-design/references/hig-and-anti-slop.md).

## Success criteria

- **0 P0 / 0 P1** live browser defects across required viewports (Desktop `1280x800`, `1024x800`, `768x800`; Mobile `360x800`, `390x844`, `844x390` landscape).
- **0 console errors**, **0 failed network requests (`>= 400`)**, **0 horizontal overflow (`scrollWidth > innerWidth`)**, **0 computed `<12px` visible text**, **`>=44px` mobile touch targets** (`h-8` uniform desktop toolbars).
- Every fixed defect is locked permanently by a Vitest hygiene/render test (`copy_hygiene.test.ts`, `desktop_copy_hygiene.test.ts`, `mobile_ui_hygiene.test.ts`, or `design_system_parity.test.ts`).

## Preflight

- No GPU/Colab session required. Never modify ML weights, training math, or live production deployments.
- Ensure local static/dev servers serve freshly built output (`npm --prefix web run build` / `npm --prefix mobile run dev`).

## Orient

1. Run baseline checks:
   - Web/Desktop: `(cd web && npm run check && npx tsc --noEmit && npm test && npm run build && npm run build:desktop)`
   - Mobile: `(cd mobile && npm run check && npm test && npm run build)`
2. Run a live multi-viewport browser audit inspecting DOM bounding boxes, accessibility tree (`inert`/`aria-modal`/`aria-hidden`), focus restoration, text truncation, safe-area landscape clipping, and console/network health.

## Iteration loop

1. **Diagnose:** Rank live browser + static hygiene defects by severity (`P0 > P1 > P2`).
2. **Implement:** Fix root causes cleanly per `DESIGN_SYSTEM.md` and `hig-and-anti-slop.md` (prefer structural/CSS-layer/shared-hook fixes over one-off overrides).
3. **Lock:** Add or tighten a non-vacuous Vitest guard covering the fixed defect class.
4. **Verify:** Re-run typecheck + Vitest + production builds + live browser re-verification across the affected viewports, then run a blind diff audit before pushing and monitoring GitHub CI (`Web Checks`, `Mobile Checks`, `Pre-Submit Checks`).

## Anti-spam

- Never chase subjective color/copy churn once measured defects reach `0 P0, 0 P1` — pivot to `perf-runtime` or `code-health`.
- Never fake fixes with fragile `setTimeout` delays or test-only carve-outs.
