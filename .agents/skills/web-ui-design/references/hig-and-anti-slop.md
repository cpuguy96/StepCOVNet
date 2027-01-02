# Apple HIG & Anti-Slop Craft Reference

Distilled visual, interaction, accessibility, and engineering standards for **Website (`web/src/`)**, **Desktop Studio (`web/desktop/`)**, and **Mobile App (`mobile/src/`)**. Companion to [`docs/DESIGN_SYSTEM.md`](../../../../docs/DESIGN_SYSTEM.md) and [`SKILL.md`](../SKILL.md).

## 1. Apple HIG Ergonomics & Spatial Integrity

- **Touch & pointer geometry:**
  - Touch interactive controls (`<button>`, `<a>`, `[role="button"]`, segmented pills, list options, modal actions): **`>= 44×44 px`** (`min-h-[44px]` / `h-11`); primary stage CTAs **`48 px`** (`h-12`). Never wrap inner buttons inside a fixed `h-11 p-0.5 border` container that squeezes hit areas to `38 px`.
  - Desktop toolbars (`>= 640px`): uniform **`32 px` (`h-8`)** with `0 px` height variance across siblings (including compact `-`/`+` steppers).
- **Readable typography & wrapping:**
  - Hard floor: **`>= 12 px`** (`text-xs` / `text-[12px]`) everywhere — ban `text-[10px]`, `text-[11px]`, `< 0.75rem`, and sub-12px CSS across Web, Desktop, and Mobile.
  - Body copy `>= 14 px`, `tabular-nums` on every live counter/BPM/timestamp, `text-wrap: balance` on display headings.
  - Wrap song titles (`line-clamp-2 break-words`) in cards and sheets; reserve single-line `truncate` strictly for active gameplay HUDs. Keep `flex-wrap` on dense metadata rows so `360px` screens and Dynamic Type never clip.
  - Inside `inline-flex` links/buttons containing responsive spans (e.g. `Live Studio`), wrap the text in one inline `<span>` so flex layout never collapses inter-word whitespace into `LiveStudio`.
- **Safe areas & Tailwind v4 cascade:**
  - Place custom safe-area classes (`.pt-safe-top`, `.pb-safe-nav`, `.sc-safe-top-bar`, `.sc-toast-offset`) inside **`@layer components`** — never unlayered and never after `@import "tailwindcss"` in `@layer utilities`, otherwise Tailwind v4 `@layer utilities` media-query overrides (`[@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)]`) silently lose the cascade.
  - Landscape (`844×390`, `max-height: 500px`): preserve `var(--sc-safe-top)` / `var(--sc-safe-bottom)` while tightening padding so primary sheet/modal CTAs (`Resume`, `Export Chart (.zip)`) sit cleanly above the `390px` fold.
- **Modal isolation, focus management & StrictMode safety:**
  - Every `role="dialog"` / `role="alertdialog"` must declare truthy `aria-modal="true"` (cleared only when an inner modal sits above it) and occlude underlying shells with **`inert` + `aria-hidden="true"`**.
  - When occluding page siblings dynamically (e.g. full-screen stage), skip non-UI tags (`SCRIPT`/`STYLE`/`TEMPLATE`/`LINK`), live toast regions (`aria-live`, `role="status"`, `role="alert"`), and higher-z portaled modals/tooltips (`.sc-tooltip`, `aria-modal="true"`), and restore both `inert` property and attribute on cleanup.
  - Capture the pre-`inert` triggering element eagerly via a passive `focusin` listener (ignoring dialog shells with `role="dialog"|"alertdialog"` and `tabindex="-1"` so React 19 `<StrictMode>` remounts never clobber the trigger), separate trigger capture/restore from child-modal `active` occlusion, and restore focus on the next animation frame after `inert` clears (only cancelling pending restore rAFs when `open === true`).

## 2. Anti-Slop Visual, Copy & Engineering Restraint

- **Visual restraint (zero AI-template chrome):**
  - Ban glowing `blur-2xl` halos, multi-color gradient pill soups, ALL-CAPS eyebrows, nested card-in-card walls, decorative marketing tags (`"Easiest"`, `"Best"`, `"Popular"`), raw emoji icons (`🔊`, `🔇`), raw `<select>` popups, and static browser `title="..."` tooltips in Desktop Studio.
  - Active segmented toggles and bottom nav tabs use neutral elevated slate **`#1E293B`** with subtle hairline border (`#F8FAFC` text), reserving **`#2563EB`** for the sole primary CTA and **`#38BDF8`** strictly for live telemetry/playback signals.
- **Copy austerity (player-first, zero filler):**
  - Ban AI marketing filler (`welcome to`, `seamlessly`, `effortlessly`, `powered by AI`, `click here to`, `get started by`), em-dashes (`—`), backend infra leaks (`cloud GPU`, `cold start`, `ephemerally`, `storage permission`, `system picker`, `encoder delay`), and insider ML jargon (`MERT`, `DDCL`, `ITGPT`, `evF1`, `OOD`, `simfile`).
  - **Delete landing-page promotional strips inside interactive app/tool screens (never polish or preserve stale tests):** Workspaces inside an installed app or tool (`Add Song`, `Upload`, `Studio`, `Batch`, `Settings`) are task-focused—never embed 3-column value-prop grids (`01 Any song · 02 Beat-synced · 03 5 levels`), feature-count slogans, or fake `01/02/03` numbering for non-sequential traits. Always **delete** promotional filler outright and invert any backwards hygiene test asserting those slogans into a negative ban (plus sweep sibling tool screens), rather than restyling `<dl>` → `<ol>` or muting cyan numerals just to keep a flawed test green. Reserve genuine sequential `01/02/03` steps strictly for real multi-step procedures (e.g., public `/download` installation guide or active pipeline progress).
  - Ban fake or permanently disabled controls (`Coming Soon` dead buttons, greyed `Remove`). Hide redundant CTAs (e.g. hide header `+ Add` when empty Library already shows the primary `Add your own song` prompt).
  - Never expose split JSX text nodes (`0 saved song{n===1?"":"s"}`) to screen readers; compose clean single strings.
- **Resilient lazy code-splitting (React 19):**
  - Code-split heavy on-demand players, editors, packagers (`jszip`), and secondary screens via a retryable lazy wrapper (`createRetryableLazy`) whose stable wrapper component reads a swappable `lazy(load)` handle — bare `React.lazy` caches rejections permanently in React 19 and breaks Retry.
  - Wrap every lazy route/modal in a chunk error boundary: `LazyChunkBoundary` on Web/Desktop (`web/src/lib/retryableLazy.tsx`, supporting `variant="overlay"|"fixed"` so errors never push flex layouts off-screen, Escape dismissal, `active`-gating for kept-mounted hidden views, and `componentWillUnmount` reset) or `ChunkErrorBoundary` on Mobile (`mobile/src/components/ChunkErrorBoundary.tsx`, paired with `useBackHandler` hardware Back support and `.catch(() => {})` on preloads).

## 3. Permanent Hygiene Ratchets

Every UI fix must be backed by automated checks plus live multi-viewport verification:
- **Website:** `web/tests/copy_hygiene.test.ts`, `web/tests/design_system_parity.test.ts`, `web/tests/retryable_lazy.test.ts`.
- **Desktop Studio:** `web/tests/desktop_copy_hygiene.test.ts`, `web/tests/desktop_ui.test.ts`.
- **Mobile App:** `mobile/tests/mobile_ui_hygiene.test.ts`, `mobile/tests/backNavigation.test.ts`, `mobile/tests/screensSmoke.test.ts`.
