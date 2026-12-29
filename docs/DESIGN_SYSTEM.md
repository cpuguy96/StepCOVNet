# StepCOVNet Unified Design System

Single source of truth governing **Website (`stepcov.net`)**, **Desktop Studio (`web/desktop/`)**, **Mobile App (`mobile/`)**, and every **interactive UI preview/prototype** created for StepCOVNet.

> **Core rule:** *Unified grammar, adapted for the job, audited holistically across all 4 edges, all screens, and both scroll directions.* Grounded in **Apple Human Interface Guidelines (HIG)**, **Google Material Design 3 (M3)**, **Nielsen Norman Group (NN/G)**, **Don Norman**, **Steven Hoober's Thumb Zone**, **Bergstrom-Lehtovirta & Oulasvirta (CHI 2014)**, and **Holz & Baudisch (CHI 2010)**.

---

## 1. Visual Tokens, Spacing & Framing Hierarchy

All shared tokens live in **one** stylesheet: [`web/src/styles/tokens.css`](../web/src/styles/tokens.css).

- **Website** imports it via `web/src/styles/global.css`.
- **Desktop Studio** inherits it via `web/desktop/desktop.css` (`@import "../src/styles/global.css"`).
- **Mobile App** imports it directly via `mobile/src/index.css` (`@import "../../web/src/styles/tokens.css"`), adding only native safe-area inset variables (`--sc-safe-*`).
- **No forked tokens:** Never redeclare any canonical `--sc-*` token from `web/src/styles/tokens.css` in downstream CSS (enforced mechanically by `web/tests/design_system_parity.test.ts`).

### Framing Philosophy ("Open Listening Room")

| Context | Surface treatment | Why |
| --- | --- | --- |
| **Full-screen views** (Results, Mobile Library, Settings) | **Open frameless obsidian** (`--sc-bg: #06080c`) separated by whitespace and `1px` hairlines (`--sc-border`). | Eliminates nested "box inside box" visual fatigue. |
| **Floating overlays & modals** (Before-Start Ready Card, Pause, Options, Edit Info) | **Full-viewport dimmed scrim** (`--sc-scrim`, `backdrop-filter: blur(2px)`) covering **both playfield and top HUD** below the OS status bar, behind **one elevated card** (`--sc-overlay-card`, `1px solid var(--sc-border-strong)`, `rounded-2xl`). | Clear figure-ground separation without dangling live HUD chrome above a modal. |
| **Workstation panels** (Desktop Studio dock, Web Showcase instrument shell) | **Subtle panel container** (`--sc-surface-solid` / `.sc-instrument`) with crisp top hairline. | Anchors multi-pane tools (Groove Radar, Queue, Models) on wide monitors. |

### Semantic Color, Typography & Spacing Ladder

- **Primary CTA (`--sc-primary: #2563EB`):** Strictly **one** primary action button per screen/modal (`Play`, `Resume`, `Play again`, `Apply & restart`, `Generate chart`).
- **Semantic roles:** Cyan (`#38BDF8`) active progress / `Marvelous` / `Beginner`; Emerald (`#10B981`) verified completions / `Great` / `Easy`; Amber (`#F59E0B`) `Medium` / caution notices (`#FACC15` `Perfect`); Crimson (`#FF3B5C`) `Hard` / `Miss` / errors / brand mark / 4th-note arrows; Violet (`#A855F7`) `Challenge` / 12th-note arrows.
- **Typography:** `Geist` + `JetBrains Mono` on Web/Desktop; native `SF Pro` / `Roboto` + system mono on Mobile. Minimum `12px` labels (`>= #94A3B8`), `>= 14px` body (`>= #CBD5E1`, `line-height >= 1.4`), **`tabular-nums`** on every score, timer, BPM, speed, level, combo, and count.
- **8dp Spacing Rhythm & Safe Gutters (M3 + Gestalt Proximity):** Use `--sc-space-1` (`4px` micro), `--sc-space-2` (`8px` between sibling controls), `--sc-space-3` / `--sc-space-4` (`12–16px` inside cards), `--sc-gutter` (`16px` horizontal screen margin), and `--sc-space-6` (`24px` between major sections). Outer spacing must always be `>=` inner spacing.

---

## 2. Product Voice & Copy Standard (Apple HIG / M3 / NN/G)

All customer-facing text follows **Apple HIG Buttons**, **Material Design 3 UX Writing**, and **NN/G Command Copy**:

1. **Concise Action-Verb CTAs Everywhere (1–2 words, sentence case, no trailing period):**
   - Buttons state the **verb** (`Play`, `Play again`, `Resume`, `Restart`, `Options`, `Apply & restart`, `Done`, `Cancel`, `Back`, `Back to songs`, `Next song`) — **never echo dynamic form values** already visible right above the button (ban wordy buttons like `"Start Challenge Lv 9"`, `"Play Fight for Better Future"`, or dual-purpose `"Try Hard Lv 8"`).
2. **Always Separate Difficulty Name from Level Rating Across Every Screen:**
   - Never smash bare numbers onto difficulty names (`"Challenge 9"` reads like a quest name). Always visually separate **`Difficulty`** from **`Lv N`** consistently on **Before**, **Play**, **Pause**, **Options**, and **Results** (stacked `Challenge` / `Lv 9` inside narrow steppers; distinct `Challenge` + quiet mono `Lv 9` tag in headers/heroes).
3. **Zero Truncation on Song Titles (M3 Text Resilience):**
   - Short bounded values (`1.0x`, `↑ Up | ↓ Down`, `Challenge / Lv 9`) belong in fixed-width right rails; **variable-length text like Song Titles must have full-width room and wrap cleanly (`line-clamp-2` / `text-wrap: balance`)** on **Before**, **Options**, **Pause**, and **Results** so full titles never clip to `"Fight for..."`. Only the single-row **Play** HUD stays single-line (`truncate` on ultra-long titles) so live HUD height never grows into the playfield.
4. **Music-Player Vocabulary (Zero Engine / Dev Jargon):**

| Say this (player-focused) | Never say this (internal / wordy / cryptic) |
| --- | --- |
| `Play` / `Play again` / `Resume` / `Restart` / `Apply & restart` | `Start new run`, `Start Challenge Lv 9`, `Try Hard Lv 8`, `Play <Song Title>` |
| `Restarts from 0:00` / `Song & Difficulty (restarts song)` | `Starts a new run`, `Session reset` |
| `Back to songs` / `Back` | `Exit Stage`, `Close dialog` |
| `15 ms early` / `On beat` / `15 ms late` | Raw `-15 ms` / `+15 ms` in the hero row |
| `Timing details` (expandable disclosure) | `Avg Timing` in the top score hero |
| `StepMania chart` / `chart` | `simfile` (in casual copy), `onset`, `DDCL`, `ITGPT`, `MERT` |
| `Fast` / `Best` | `champion`, `distilled`, `Studio Best` |

---

## 3. Holistic 4-Edge Biomechanics, Both Scroll Directions & Silent Signifiers

Every screen must be balanced across **all 4 edges** (Top, Bottom, Left, Right) and **both scroll directions**:

### All 4 Safe Edges & Vertical Zones (Mobile & Touch)
- **Top Edge — OS Status Bar & Cutout Guard (`--sc-status-bar: 44px` / `env(safe-area-inset-top)`):** Every mobile screen, header, and interactive preview must clear Apple HIG's `44–59pt` status bar / Dynamic Island and Android's `28–48dp` status bar / camera cutout. Scrolling content must **never** bleed under OS status icons.
- **Top Chrome — Hoober's Hard-to-Reach Top Zone:** Reserve top corners strictly for deliberate, low-frequency actions (`Pause` `❚❚` while playing, quiet `‹ Back` on Before Start & Results) so rapid play taps never pause or exit accidentally. Never repeat identical info in both the top bar and the main card/playfield.
- **Bottom Edge — OS Gesture-Bar Guard (`--sc-gesture-guard: 34px` / `env(safe-area-inset-bottom)`):** Always clear Apple HIG's `34pt` home indicator and Android's `24–32dp` gesture nav pill on **every** screen (Playfield, Before Start, Pause, Options, Results, Library, Add Song, Settings).
- **Left & Right Edges (`--sc-gutter: 16px` / `env(safe-area-inset-left/right)`):** Respect horizontal safe insets on landscape/curved displays and maintain clean `16px` side breathing room on cards, lists, and Results.
- **Symmetric Downscroll & Upscroll Playfield Ergonomics:**
  - **Downscroll:** Center visual receptors at **~79–80% playfield height** (`max(safe-area-bottom + 76px, min(144px, 0.19 * H))`, grounded in **Hoober's Thumb Zone** & **Bergstrom-Lehtovirta & Oulasvirta, CHI 2014**). Keep the entire 4-lane column below receptors actively touchable down to the `34px` gesture guard for downward thumb contact offset (**Holz & Baudisch, CHI 2010**; zero duplicate bottom pad bar). Place `MARVELOUS` / combo at the **~36% upper-middle Eye-Line**.
  - **Upscroll (Vertical Mirror):** Center visual receptors at **~18–20% playfield height** cleanly below the Zen top HUD (never clipping under top HUD or status bar). Flip `MARVELOUS` / combo symmetrically to the **~58–62% lower-middle Eye-Line** (safely below receptors and above thumbs). Anchor subtle faint directional thumb guide chevrons at the **~80% ergonomic thumb arc** (well above the `34px` gesture guard — never crowded at `H - 56`), keeping full-column tapping active in the natural bottom thumb zone.
- **Touch Target Floors:** Primary CTAs `>= 48px` (`--sc-cta-min`, M3 `48dp` / MIT Touch Lab `~9mm`); secondary touch targets `>= 44px` (`--sc-touch-min`, Apple HIG `44pt`); `>= 8px` spacing between sibling targets.
- **Desktop Posture & Gaze:** Bilateral home-row mapping (`D F J K` + Arrows); centered 4-lane corridor (`~12.2%` height/lane full-screen); uniform `h-8` single-row workstation toolbar (`0px` variance).

### Silent Visual Signifiers ("Hint Without Explaining" — Don Norman / NN/G)
- Never add instructional banners (`"Tap any lane directly..."`, `"Tap to play"`, `"Select difficulty"`) when visual signifiers communicate directly:
  - **Receptor hit-line rail + lane hairlines + glowing outlines** signify *where notes land and where to tap*.
  - **`‹` / `›` chevrons + 5 scale pips + difficulty color** signify *step to select 1 of 5 levels* (always a pure selector — never a mystery dual-purpose launch button).
  - **One `#2563EB` primary button vs. quiet obsidian secondaries** guides action hierarchy silently.
  - **Instant lane press beams + receptor bounce** confirm touch input immediately.

---

## 4. Cross-Platform Interaction Invariants

1. **Strictly `0px` Control Shift (Fitts's Law):**
   - Lock short bounded Options rows (`Scroll Speed`, `Direction`, `Sound`, `Difficulty`) to one fixed-width right rail (`--sc-control-rail-w: 180px`, `shrink-0` `w-11` arrows, `flex-1 min-w-0 text-center tabular-nums`).
   - Use **fixed `grid-cols-2` segmented toggles** for binary choices (`↑ Up | ↓ Down`, `🔊 On | 🔇 Off`) with symmetric active contrast.
   - Give variable-length `Song` titles a **full-width** `‹ [Song Title] ›` row (`w-full`, `w-11` outer arrows) so full titles display with zero truncation and `0px` shift.
2. **One Unified `‹ Difficulty / Lv N ›` Selection Stepper (+ 5 Pips) Everywhere:**
   - Never render walls of 4–5 difficulty pills simultaneously, and never build confusing dual-purpose steppers whose middle text secretly launches gameplay (`‹ Try Hard Lv 8 ›`). Use one consistent, color-coded selection stepper on **Before Start**, **Mobile `SongPrepSheet`** (with live Personal Best & note-count readout underneath), **Unified `Options`**, **Results**, and **Desktop inline toolbar**.
3. **Honest Task-Phase Flow (Zero Redundant Chrome):**
   - **Before Start (Full-Stage):** Empty `0:00` parked track (waiting receptors only — never frozen mid-song arrows) behind `--sc-scrim`. Top edge holds **only** a quiet floating `‹ Back` button (`44px`, below `--sc-status-bar`) — **zero redundant Play HUD bar, zero duplicate song title/difficulty, zero `0%` progress bar**. Centered elevated Ready Card (`--sc-overlay-card`) holds full non-truncated Song Title + BPM, single `‹ Difficulty / Lv N ›` stepper + 5 pips, `48px` primary **`Play`**, and `44px` full-width **`⚙ Options`** (`1.0x · ↓ Down`).
   - **While Playing (Full-Stage — Mobile App, Mobile Web, Desktop Full-Height):** Pure Zen 1-row top HUD below `--sc-status-bar`: `[❚❚]` (left) · Song Title + separated `Difficulty` `Lv N` (center) · **Accuracy % only** (right — never duplicate Combo in top-right since Combo sits centered at Eye-Line!) + `2px` cyan progress hairline.
   - **Mid-Song Pause (`❚❚`):** **Full-viewport** dimmed scrim covering the top HUD as well as the playfield, with one elevated 3-row card — **zero Difficulty/Song clutter on Pause**:
     - Row 1 (`h-12`): **`▶ Resume`** (primary CTA)
     - Row 2 (`grid-cols-2`, `h-11` each): **`↻ Restart`** | **`⚙ Options`**
     - Row 3 (`h-11`): **`← Back to songs`**
   - **Unified `Options` Panel** (full-viewport scrim; shared from Before Start and Pause):
     - Top group — **`Playback`** (`keeps your place` when paused): `Scroll Speed`, `Direction` (`↑ Up | ↓ Down`), `Sound` (`🔊 On | 🔇 Off`), plus `Audio Sync` on Mobile.
     - Bottom group — **`Song & Difficulty`** (`restarts song` when paused): stacked `Difficulty` (`Name` / `Lv N`) + full-width `Song` row. Mid-song edits **stage** cleanly (`Restarts from 0:00` + `Cancel`) and switch the primary button from **`Resume`** → **`Apply & restart`**.
   - **Inline Auditioning (Website & Desktop Studio `>= 640px`):** One unbroken `h-8` (`32px`) workstation toolbar above the canvas.
4. **Calm Frameless Results (Holistic Top-to-Bottom Parity):**
   - **Top bar:** Clean `44px` targets (`‹ Back` left, quiet `Export` right) properly spaced below `--sc-status-bar`.
   - **Hero:** Full non-truncated Song Title (wraps cleanly up to 2 lines if long), cleanly separated `Difficulty` + `Lv N` tag, circular Grade dial, and strictly **Accuracy + Max Combo** (never raw `-15 ms`).
   - **Judgments & Timing:** Flat 2-column grid + proportional bar (no boxed sub-cards) + quiet expandable **`Timing details`** row (`15 ms early` / `On beat` / `15 ms late`, expanding to plain sentence + Early/Late counts). Strictly **read-only** (calibration stays in `Settings`/`Options`, `#OFFSET` in `Edit Info`).
   - **Bottom Thumb-Zone Action Dock (cleared above `--sc-gesture-guard`):** One consistent **`‹ Difficulty / Lv N ›` selection stepper** + 5 pips directly above the `48px` primary CTA. While on the played difficulty, the primary CTA reads **`Play again`**; stepping `‹` / `›` to any other difficulty updates the primary CTA cleanly to concise **`Play`** — eliminating dual-purpose mystery buttons and wordy `"Try Hard Lv 8"` text! Quiet `Next song` / secondary navigation sits below with `44px` target height.
5. **Calm Prep Countdown & Honest States:** `Get ready · 3-2-1` pauses calmly at `0:00` before arrows roll in. Reserve `disabled` strictly for in-flight work or true stepper bounds.

---

## 5. Platform Ergonomics Matrix

| Dimension | Website (`stepcov.net`) | Desktop Studio (`web/desktop/`) | Mobile App (`mobile/`) |
| --- | --- | --- | --- |
| **Primary job** | Instant discovery, playable chart demo, paper, downloads | Offline generation workstation, batch queue, Groove Radar & polish | Portrait thumb-first rhythm player, offline library & cloud generation |
| **Primary input** | Mouse + keyboard (`D F J K`, `Space`) on desktop; direct-tap lanes on phones | Mouse + keyboard + USB/Bluetooth dance pad (`GamepadListener`) | Direct-tap 4-lane playfield (~80% Down / ~19% Up) + thumb reach zones |
| **Hit & edge guards** | `h-8` (`32px`) desktop bar; `>= 44/48px` + safe insets on `<640px` | Uniform `h-8` (`32px`) toolbars, `0px` height variance | `>= 44/48px` targets + `--sc-status-bar` top & `--sc-gesture-guard` bottom |
| **Before Start** | Inline Watch auto-preview; Full-Stage empty `0:00` track + quiet `‹ Back` + Ready Card | Inline Watch/Play + Groove Radar; Full-Height empty `0:00` track + Ready Card | Dedicated `SongPrepSheet` with cover art, single stepper + live Personal Best |
| **Play / Pause / Options** | Inline `h-8` bar; Full-Stage Zen HUD (Accuracy only) → full-scrim 3-row Pause → Options | Inline `h-8` bar; Full-Height Zen HUD → full-scrim 3-row Pause → Options | Zen HUD (Accuracy only) → full-scrim 3-row Pause → Options (with Audio Sync) |
| **Results** | Open frameless `ChartResultsOverlay` (selection stepper + `Play again`/`Play`) | Open frameless `ChartResultsOverlay` (matching primitives) | Open frameless `PlayResultsView` (matching primitives & top/bottom safe guards) |

---

## 6. Interactive Prototype Craft & Mandatory Holistic Sweep Gate

Every standalone HTML UX preview and UI PR is a live design spec and **must pass this 4-axis holistic sweep before presentation** (never ship single-edge or single-screen whack-a-mole patches):

1. **All 4 Edges:** Realistic top OS status bar / camera cutout (`--sc-status-bar: 44px`) **and** bottom OS gesture bar (`--sc-gesture-guard: 34px`) + `16px` horizontal gutters verified on **every** screen (`Before`, `Play`, `Pause`, `Options`, `Results`, plus non-gameplay screens).
2. **Both Scroll Directions:** Verify both `Downscroll` (~80% receptors, 36% Eye-Line, active parallax column) and `Upscroll` (~19% top receptors clearing HUD, ~60% flipped Eye-Line, ~80% thumb guide chevrons clearing gesture guard), with an interactive `Ergonomic Zones` overlay toggle covering all screens and both directions.
3. **All Screens & Modal Depth:** Zero redundant top HUD on `Before`; zero duplicate Combo on `Play`; full-viewport modal scrim covering the top HUD on `Pause` and `Options`; unified selection stepper + concise `Play again`/`Play` on `Results`.
4. **Cross-Screen Copy & Layout Parity Sweep:** Verify across **every** screen and **every** caption/summary panel that zero stale verbs (`Start Song`, `Start Challenge Lv 9`, `Try Hard Lv 8`), zero bare difficulty numbers (`Challenge 9`), zero truncated song titles, and zero `> 0px` control shifts remain.

---

## 7. Shared Primitives & Mechanical Parity

- **CSS tokens:** `web/src/styles/tokens.css` (imported by Web, Desktop, Mobile).
- **Shared Play/Chart primitives (`web/src/components/chart/`, aliased as `@chart/*` in Mobile):** `chartConstants.ts`, `GameEngine.ts`, `PlaybackClock.ts`, `SmParser.ts`, `SmPackager.ts`, plus shared stepper & plain-English timing helpers.
- **Automated parity gates:** `web/tests/design_system_parity.test.ts` (all 28 canonical `--sc-*` tokens, zero forks across Web/Desktop/Mobile), `web/tests/copy_hygiene.test.ts`, `web/tests/desktop_copy_hygiene.test.ts`, `mobile/tests/screensSmoke.test.ts`, and `.agents/skills/web-ui-design/SKILL.md`.
