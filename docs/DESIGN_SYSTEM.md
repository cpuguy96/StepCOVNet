# StepCOVNet Unified Design System

Single source of truth governing **Website (`stepcov.net`)**, **Desktop Studio (`web/desktop/`)**, **Mobile App (`mobile/`)**, and any interactive UI mockups or widgets created for StepCOVNet.

> **Core rule:** *Unified grammar, adapted for the job.* Every surface shares one visual palette, zero-shift control mechanics, calm framing, direct-on-lane touch ergonomics, and plain music-player copy, while adapting layout density and input controls to pointer-workstation vs. thumb-first play.

---

## 1. Visual Tokens & Framing Hierarchy

All palette, surface, and control-rail tokens live in **one** stylesheet: [`web/src/styles/tokens.css`](../web/src/styles/tokens.css).

- **Website** imports it via `web/src/styles/global.css`.
- **Desktop Studio** inherits it via `web/desktop/desktop.css` (`@import "../src/styles/global.css"`).
- **Mobile App** imports it directly via `mobile/src/index.css` (`@import "../../web/src/styles/tokens.css"`), adding only native safe-area inset variables (`--sc-safe-*`).
- **No forked hex tokens:** Never redeclare `--sc-bg`, `--sc-text`, `--sc-muted`, `--sc-primary`, `--sc-blue`, `--sc-cyan`, `--sc-crimson`, `--sc-violet`, `--sc-amber`, or `--sc-emerald` in downstream stylesheets (enforced by `web/tests/design_system_parity.test.ts`).

### Framing Philosophy ("Open Listening Room")

| Context | Surface treatment | Why |
| --- | --- | --- |
| **Full-screen views** (Results, Mobile Library, Settings) | **Open frameless obsidian** (`--sc-bg: #06080c`) separated by whitespace and `1px` hairlines (`--sc-border`). | Eliminates nested "box inside box inside box" visual fatigue. |
| **Floating overlays & modals** (Before-Start Ready Card, Pause, Options, Edit Info) | **Dimmed scrim** (`--sc-scrim`, `backdrop-filter: blur(2px)`) behind **one unified elevated card** (`--sc-overlay-card`, `border: 1px solid var(--sc-border-strong)`, `rounded-2xl`). | Crisp figure-ground separation over the playfield without losing context. |
| **Workstation panels** (Desktop Studio dock, Web Showcase instrument shell) | **Subtle panel container** (`--sc-surface-solid` / `.sc-instrument`) with clean top hairline. | Anchors multi-pane tools (Groove Radar, Queue, Models) on wide desktop viewports. |

### Semantic Color Discipline

- **Primary CTA (`#2563EB` / `--sc-primary`):** Strictly **one** primary action button per view/modal (`Start Song`, `Play Again`, `Resume`, `Generate Chart`).
- **Cyan (`#38BDF8`):** Active playback progress hairline, interactive focus/accent, `Marvelous` judgment, `Beginner` dot.
- **Emerald (`#10B981`):** Verified completions, positive gains, `Great` judgment, `Easy` dot.
- **Amber (`#F59E0B`):** `Medium` dot, `Perfect` accent (`#FACC15`), restart/caution notices.
- **Crimson (`#FF3B5C`):** `Hard` dot, `Miss` / errors, brand mark, 4th-note arrows.
- **Violet (`#A855F7`):** `Challenge` dot, 12th/24th-note arrows.

### Typography

- **Web & Desktop Studio:** `Geist` sans + `JetBrains Mono` monospace.
- **Mobile App:** Native OS sans (`SF Pro` / `Roboto`) + system monospace for zero-bundle instant offline startup and native platform feel.
- **Universal scale & numbers:** Minimum `12px` labels, `>= 14px` body copy (`>= #94A3B8` contrast on obsidian), and **`font-variant-numeric: tabular-nums`** on every score, timer, BPM, speed, level, combo, and count.

---

## 2. Product Voice & Copy Standard

All customer-facing text across Web, Desktop Studio, Mobile App, Store listings, and previews follows **Nielsen #2 (Match Between System and the Real World)**: speak in **music & rhythm-player language**, never internal code, engine, or ML terminology.

| Say this (player-focused) | Never say this (internal / cryptic) |
| --- | --- |
| `Start Song` / `Restart song` / `Restarts song from 0:00` | `Start new run` / `Starts a new run` / `Session reset` |
| `Back to songs` / `Back` | `Exit Stage` / `Close dialog` |
| `15 ms early` / `On beat` / `15 ms late` | Raw `-15 ms` / `+15 ms` without explanation |
| `Timing details` (expandable) | `Avg Timing` in the top score hero |
| `StepMania chart` / `chart` | `simfile` (in casual copy), `onset`, `DDCL`, `ITGPT`, `MERT` |
| `Fast` / `Best` | `champion`, `distilled`, `Studio Best` |

- **Action labels state exact consequences:** If confirming a change inside Options will restart a paused song, the primary button changes from `Resume` to **`Start Hard Lv 8`** or **`Play <Song Title>`**.

---

## 3. Cross-Platform Interaction Invariants

These rules apply **everywhere** — Web, Desktop Studio, Mobile App, and interactive prototypes:

1. **Direct-on-Receptor Touch Lanes (Mobile & Touch Full-Stage):**
   - On touch devices, the 4-lane playfield spans the full available height and players **tap directly on the notes/lanes where they reach the receptors** (bottom thumb sweet-spot ~79% height on Downscroll, matching `MobilePlayCanvas.ts`).
   - Never render a separate, duplicate row of 4 boxed arrow pad buttons below the canvas receptors — duplicating the receptors splits visual attention from touch landing.
2. **Strictly `0px` Control Shift (Fitts's Law):**
   - Tapping a stepper arrow (`‹` / `›`, `−` / `+`) or toggling an option (`↑ Up` / `↓ Down`, `🔊 On` / `🔇 Off`) must **never** shift any button, arrow, or sibling control horizontally or vertically.
   - Lock every row inside `Options` / `Settings` to the exact same fixed-width right control rail (`--sc-control-rail-w: 180px` on mobile overlays).
   - Inside every stepper, pin outer buttons (`w-10` / `w-11` / `w-12`, `shrink-0`) and place the value in a `flex-1 min-w-0 text-center tabular-nums` slot.
   - Use **fixed 2-column segmented toggles** (`grid-cols-2`) for binary choices (`↑ Up | ↓ Down`, `🔊 On | 🔇 Off`) instead of variable-width single toggle pills.
3. **Single `‹ Difficulty Lv N ›` Stepper (+ 5 Scale Pips) Everywhere:**
   - Never render walls of 4–5 difficulty pills simultaneously on Play/Results/Prep screens.
   - Use one color-coded, fixed-width `‹ Difficulty Lv N ›` stepper with 5 scale pips across:
     - **Before-Start Ready Card** (Full-Stage Play)
     - **Mobile `SongPrepSheet`** (with live Personal Best & note-count readout updating cleanly underneath the stepper)
     - **Unified `Options` panel**
     - **End / Results Screen** (1-tap split launcher pre-loaded to the smart recommendation: `‹ [● Try Hard Lv 8] ›`; tap center to launch immediately, tap `‹`/`›` to adjust)
     - **Desktop Inline Workstation Toolbar** (1-click stepping while watching Groove Radar & chart preview update live)
4. **Honest Task-Phase Flow: Before Start vs. Clean Pause vs. Unified Options:**
   - **Before Start (Full-Stage Play):** Render an **empty `0:00` starting track** (waiting receptors only — never frozen mid-song arrows that mimic a paused song!) behind a gentle dimmed scrim (`--sc-scrim`, `2px` blur) and one elevated Ready Card (`--sc-overlay-card`) with: song title/BPM, single `‹ Difficulty Lv N ›` stepper + 5 pips, full-width primary **`Start Song`** CTA (`>= 48px`), and a prominent full-width **`⚙ Options`** button (`>= 44px`, never a tiny corner link) summarizing current settings (`1.0x · ↓ Down`).
   - **While Playing (Full-Stage Play — Mobile App, Mobile Web, Desktop Full-Height):** Pure Zen 1-row top HUD (`[❚❚ Pause]` · `Difficulty badge + Song Title` · `Accuracy / Combo`) + `2px` progress hairline.
   - **Mid-Song Pause (`❚❚`):** Keep Pause ultra-clean with **4 clear actions** — **no Difficulty or Song clutter on Pause itself**:
     1. **`▶ Resume`** (full-width primary CTA, `h-12`)
     2. **`↻ Restart`** | **`⚙ Options`** (side-by-side `grid-cols-2`, `h-11` each — `Options` opens the single unified Options panel)
     3. **`← Back to songs`** (quiet bottom button, `h-10`)
   - **Unified `Options` Panel** (reachable from both Before Start and Pause):
     - **Top group — `Playback`** (applies live; keeps your place when paused): `Scroll Speed`, `Direction` (`↑ Up | ↓ Down`), `Sound` (`🔊 On | 🔇 Off`), plus `Audio Sync` on Mobile.
     - **Bottom group — `Song & Difficulty`** (when opened from Pause, clearly labeled **`Song & Difficulty (restarts song)`**): changing Difficulty or Song while paused **stages** the pick without destroying your paused progress, shows `Restarts song from 0:00` + `Cancel`, and morphs the primary button from `Resume` → **`Start <Difficulty Lv N>`** or **`Play <Song>`**.
   - **Inline Auditioning (Website & Desktop Studio `>= 640px`):** Keep **one unbroken `h-8` (`32px`) toolbar row** above the inline canvas (Watch/Play mode switch, zero-shift `‹ Difficulty ›` stepper, speed stepper, Up/Down toggle, Restart, Full, Help) so rapid auditioning requires zero extra clicks.
5. **Calm Frameless Results & Plain-English Timing:**
   - **Hero row:** Strictly **Grade + Accuracy + Max Combo** (never crowd raw millisecond offsets into the hero).
   - **Judgment breakdown:** Clean flat 2-column grid with proportional summary bar — no boxed sub-cards per row.
   - **Plain-English timing:** Translate offsets into human language (**`15 ms early`**, **`On beat`** within ±5 ms, **`15 ms late`**) and tuck the `Early` / `Late` hit split inside a quiet, expandable **`Timing details`** disclosure row.
   - **Read-only ending screens:** Never place global-setting mutation buttons (such as audio-offset calibration) on Results; keep calibration inside Settings / Options and `#OFFSET` inside Edit Info.
6. **Calm Prep Countdown & Honest States:**
   - `Get ready · 3-2-1` pauses calmly at the `0:00` runway before arrows roll in.
   - Reserve `disabled` strictly for in-flight work or real stepper bounds (min/max difficulty or speed) — never render fake disabled placeholders.

---

## 4. Platform Ergonomics Matrix

| Dimension | Website (`stepcov.net`) | Desktop Studio (`web/desktop/`) | Mobile App (`mobile/`) |
| --- | --- | --- | --- |
| **Primary job** | Instant discovery, interactive chart demo, paper, downloads | Offline generation workstation, batch queue, chart inspection & polish | Portrait thumb-first rhythm player, offline library & cloud generation |
| **Primary input** | Mouse + keyboard (`D F J K`, `Space`) on desktop; direct-tap lanes on phones | Mouse + keyboard + USB/Bluetooth dance pad (`GamepadListener`) | Direct-tap 4-lane playfield/receptors + thumb reach zones |
| **Touch / hit targets** | `h-8` (`32px`) desktop bar; `>= 44px` on `<640px` / coarse pointers | Uniform `h-8` (`32px`) toolbars, zero staircase heights | `>= 44px` (`h-11` / `h-12`) primary controls + safe-area insets |
| **Before-Start flow** | Inline Watch auto-preview; Full-Stage empty `0:00` track + Ready Card | Inline Watch/Play + Groove Radar; Full-Height empty `0:00` track + Ready Card | Dedicated `SongPrepSheet` with cover art, single `‹ Difficulty ›` stepper + live Personal Best readout |
| **Playing / Pause / Options** | Inline `h-8` bar; Full-Stage Zen HUD → clean Pause → unified Options | Inline `h-8` bar; Full-Height Zen HUD → clean Pause → unified Options | Zen HUD → clean Pause → unified Options (with Audio Sync) |
| **Results screen** | Open frameless `ChartResultsOverlay` (shared primitives) | Open frameless `ChartResultsOverlay` (shared primitives) | Open frameless `PlayResultsView` (matching layout & shared primitives) |

---

## 5. Shared Primitives & Mechanical Parity

- **CSS tokens:** `web/src/styles/tokens.css` (imported by Web, Desktop, Mobile).
- **Shared Play/Chart primitives (`web/src/components/chart/`, aliased as `@chart/*` in Mobile):**
  - `chartConstants.ts`, `GameEngine.ts`, `PlaybackClock.ts`, `SmParser.ts`, `SmPackager.ts`
  - Shared UI & formatting helpers (`DifficultyStepper.tsx`, plain-English timing formatters, shared results layout grammar).
- **Automated parity gates:**
  - `web/tests/design_system_parity.test.ts` — verifies single-source `tokens.css` imports and bans forked palette hex overrides.
  - `web/tests/copy_hygiene.test.ts` & `web/tests/desktop_copy_hygiene.test.ts` — enforces player-focused copy, zero opposing-absolute overlaps, and read-only ending screens.
  - `mobile/tests/screensSmoke.test.ts` — verifies Mobile screen contracts & zero regressions.
  - Agent enforcement: [`.agents/skills/web-ui-design/SKILL.md`](../.agents/skills/web-ui-design/SKILL.md) points directly to this document so all future UI work and interactive HTML previews follow the same spec.
