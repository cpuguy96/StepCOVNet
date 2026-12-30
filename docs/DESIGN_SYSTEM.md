# StepCOVNet Unified Design System

Single source of truth governing **Website (`stepcov.net`)**, **Desktop Studio (`web/desktop/`)**, **Mobile App (`mobile/`)**, and every **interactive UI preview/prototype** created for StepCOVNet.

> **Core rule:** *Unified visual language & copy, strictly device-native input ergonomics.* Never force mobile thumb patterns (44–48px sequential `‹/›` steppers, 2-step Pause→Options drill-downs, binary On/Off audio, or narrow portrait Results strips) onto wide Desktop mouse+keyboard screens, and never cram desktop toolbars onto phones. Grounded in **Apple HIG**, **Google Material Design 3 (M3)**, **NN/G**, **Don Norman**, **Jakob's Law**, **Steven Hoober's Thumb Zone**, **Bergstrom-Lehtovirta & Oulasvirta (CHI 2014)**, and **Holz & Baudisch (CHI 2010)**.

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
| **Floating overlays & modals** (Mobile Ready Card, Pause, Options, Edit Info) | **Full-viewport dimmed scrim** (`--sc-scrim`, `backdrop-filter: blur(2px)`) covering **both playfield and top HUD** below the OS status bar, behind **one elevated card** (`--sc-overlay-card`, `1px solid var(--sc-border-strong)`, `rounded-2xl`). | Clear figure-ground separation without dangling live HUD chrome above a modal. |
| **Workstation panels** (Desktop Studio dock, Web Showcase instrument shell) | **Subtle panel container** (`--sc-surface-solid` / `.sc-instrument`) with crisp top hairline. | Anchors multi-pane tools (Groove Radar, Queue, Models) on wide monitors. |

### Semantic Color, Contrast Math (WCAG AA/AAA), Iconography, Typography & Spacing Ladder

- **60-30-10 Dark Listening Room Principle (Apple HIG / Material Design 3 / Linear):**
  - **Neutral obsidian & slate chrome (`~90%` of UI):** Deep blue-tinted obsidian (`--sc-bg: #06080C`, avoiding harsh pure `#000000` OLED smearing/halation) steps cleanly to `--sc-surface-solid: #0C1019` and `--sc-surface-elev: #131927` with `1px` `--sc-border` hairlines. Active segmented toggles (`Up | Down`, `On | Off`, `Watch | Play`, `Fast | Best`, `Details | Progress`) use **elevated neutral slate (`#1E293B`, `1px solid rgba(255,255,255,0.18)`, `#F8FAFC` text — `14.0:1` AAA)**, and neutral numeric readouts (`1.0x`, `0 ms`, BPM, `%`) use crisp **`#F8FAFC`** (`18.2–19.2:1` AAA) — never random blue/cyan decoration that competes with the primary CTA or arrows.
  - **Primary CTA (`--sc-primary: #2563EB`, `#FFFFFF` text = `5.17:1` AA):** Strictly **one** primary action button per screen/modal (`Play`, `Resume`, `Play again`, `Apply & restart`, `Generate`, `Choose file`). Never use `#3B82F6` with white text (`3.68:1` fails WCAG AA).
  - **Live signal & text-link accent (`--sc-cyan: #38BDF8` / `#7DD3FC`):** Reserved for live playback/telemetry signals (`2px` song progress hairline, audio scrubber, Groove Radar bars, active tap beams, `MARVELOUS`, `Early` timing) and quiet interactive text links (`Undo`, `Cancel`, `Reset`, `Timing details`).
  - **Semantic Difficulty & Judgment Ramp (Universal ITG/DDR Jakob's Law + M3 Tonal Text):** Keep canonical saturated `tokens.css` base hues for **dots, borders, and bars**, and pair them with **lighter tonal text steps** on tinted dark containers and Results counts so every difficulty and judgment exceeds **`>= 6.0:1` WCAG AA/AAA** (preventing raw `#A855F7` `4.07:1` AA failure and dark-mode halation):
    - `Beginner` / `Marvelous`: dot/border `#38BDF8`, container text `#7DD3FC` (`9.1:1` AAA)
    - `Easy` / `Great` / `On beat` / verified: dot/border `#10B981`, container text `#34D399` (`8.1:1` AAA; `#34D399` Holds)
    - `Medium` / `Late` / caution: dot/border `#F59E0B`, container text `#FBBF24` (`9.1:1` AAA; `#FACC15` `Perfect`; `#60A5FA` `Good`)
    - `Hard` / `Miss` / errors / brand mark / 4th arrows: dot/border `#FF3B5C`, container/Results text `#FF6B84` (`6.1:1` AA on tint, `7.3:1` AAA on `#06080C`)
    - `Challenge` / 12th arrows: dot/border `#A855F7`, container text `#C084FC` (`6.1:1` AA)
    - *(Indigo `#818CF8` is reserved exclusively for Tier-2 choreography cards in `resources/architecture.svg`.)*
- **Monochrome SVG iconography:** Use uniform stroke SVG icons (`Export` download-to-tray, `Pause`, `Restart`, `Options` sliders, `Volume`, directional arrows, chevrons) — never cartoon OS emoji (`🔊`/`🔇`) or bare `↓` arrows for `Export` (which collide with Downscroll and dance arrows).
- **Typography:** `Geist` + `JetBrains Mono` on Web/Desktop; native `SF Pro` / `Roboto` + system mono on Mobile. Primary text `#F8FAFC` (`19.2:1` AAA), body `#CBD5E1` (`13.5:1` AAA, `>= 14px`, `line-height >= 1.4`), muted labels `#94A3B8` (`7.8:1` AAA on `#06080C`, `>= 12px`), **`tabular-nums`** on every score, timer, BPM, speed, level, combo, and count.
- **8dp Spacing Rhythm & Safe Gutters (M3 + Gestalt Proximity):** Use `--sc-space-1` (`4px` micro), `--sc-space-2` (`8px` between sibling controls), `--sc-space-3` / `--sc-space-4` (`12–16px` inside cards), `--sc-gutter` (`16px` horizontal screen margin), and `--sc-space-6` (`24px` between major sections). Outer spacing must always be `>=` inner spacing.

---

## 2. Product Voice & Copy Standard (Apple HIG / M3 / NN/G)

All customer-facing text follows **Apple HIG Buttons**, **Material Design 3 UX Writing**, and **NN/G Command Copy**:

1. **Concise Action-Verb CTAs Everywhere (1–2 words, sentence case, no trailing period):**
   - Buttons state the **verb** (`Play`, `Play again`, `Resume`, `Restart`, `Options`, `Apply & restart`, `Done`, `Cancel`, `Back`, `Back to songs`, `Next song`, `Generate`) — **never echo dynamic form values** already visible right above the button (ban wordy buttons like `"Start Challenge Lv 9"`, `"Play Fight for Better Future"`, or dual-purpose `"Try Hard Lv 8"`).
2. **Always Separate Difficulty Name from Level Rating Across Every Screen:**
   - Never smash bare numbers onto difficulty names (`"Challenge 9"` reads like a quest name). Always visually separate **`Difficulty`** from **`Lv N`** consistently on **Before**, **Play**, **Pause**, **Options**, and **Results** (stacked `Challenge` / `Lv 9` in tight steppers; distinct `Challenge` + mono `Lv 9` pill in headers/bars/heroes).
3. **Zero Truncation on Song Titles (M3 Text Resilience):**
   - Variable-length Song Titles must have full-width room and wrap cleanly (`line-clamp-2` / `text-wrap: balance`) on **Before**, **Options**, **Pause**, and **Results** so full titles never clip to `"Fight for..."`. Only the single-row **Play** HUD stays single-line (`truncate` on ultra-long titles) so live HUD height never grows into the playfield.
4. **No Echoed or Orphan Modal Sub-Headers & Zero Cross-Modal Control Duplication:**
   - Never echo a child row's label in a section header (`Difficulty` above `Difficulty`, `Song & Difficulty (restarts song)` above `Difficulty` + `Song`, `Track` above `Song`), never repeat a parent screen's primary control inside a child `Options` sheet (`Before → Options` omits `Difficulty` on both Mobile App and Mobile Web because `SongPrepSheet` and the Mobile Web Ready Card already show it), and **never float orphan `12px` sub-headers** (`Playback` or a `44px`-tall floating `Restarts song` band above `Difficulty`) inside compact `Options` / `Pause` modals.
   - Instead, follow **Apple HIG / Material Design 3 grouped lists**: separate live controls (`14px` `#E2E8F0` labels) from restart-causing controls with a crisp `1px` hairline alone; tuck `Restarts song` (`12px` `#94A3B8` → amber `Restarts from 0:00`, `0px` shift) directly as a sub-label under `Difficulty` on single-row Mobile App `Pause → Options`, or as a calm single-line grouped footer directly *below* `Difficulty` + `Song` on Mobile Web `Pause → Options` and Desktop `Pause` (`Restarts song when changed` → amber `Restarts from 0:00`, with mobile header `‹ Back` morphing to `Cancel` and Desktop footer revealing inline `Undo`). On full-screen Mobile App `Settings`, use unmistakable brighter/larger (`14px` semibold `#F8FAFC`) section titles.
5. **Music-Player Vocabulary (Zero Engine / Dev Jargon):**

| Say this (player-focused) | Never say this (internal / wordy / cryptic) |
| --- | --- |
| `Play` / `Play again` / `Resume` / `Restart` / `Apply & restart` | `Start new run`, `Start Challenge Lv 9`, `Try Hard Lv 8`, `Play <Song Title>` |
| Inline `Restarts song` / footer `Restarts song when changed` → `Restarts from 0:00` | Floating `Playback` / `Restarts song` sub-headers, `Difficulty` above `Difficulty`, `Song & Difficulty (restarts song)`, `Switch chart`, `Starts a new run` |
| `Back to songs` / `Back` | `Exit Stage`, `Close dialog` |
| `15 ms early` / `On beat` / `15 ms late` | Raw `-15 ms` / `+15 ms` in the hero row |
| `Timing details` (plain-English breakdown) | `Avg Timing` in the top score hero |
| `StepMania chart` / `chart` | `simfile` (in casual copy), `onset`, `DDCL`, `ITGPT`, `MERT` |
| `Fast` / `Best` | `champion`, `distilled`, `Studio Best` |

---

## 3. Device-Native Ergonomics: Mobile Thumb vs. Desktop Mouse+Keyboard

Every screen must be balanced across **all 4 edges**, **both scroll directions**, and the **device's true input mechanics**:

### Mobile & Touch Ergonomics (`< 640px` / coarse pointer)
- **Top Edge — OS Status Bar & Cutout Guard (`--sc-status-bar: 44px` / `env(safe-area-inset-top)`):** Clear Apple HIG's `44–59pt` status bar / Dynamic Island and Android's `28–48dp` status bar / camera cutout on every screen; scrolling content must never bleed under OS icons.
- **Top-Right Pause & Spatial Consistency (Jakob's Law + Apple HIG):** Reserve **Top-Left** strictly for backward navigation (`‹ Back`) on non-playing screens and passive live **Accuracy %** during Play (matching left-to-right scan). Place **Pause (`❚❚`)** in the **Top-Right** corner — matching universal mobile rhythm-game convention (*Project Sekai*, *Arcaea*, *Beatstar*, *Cytus*), keeping it safely outside the 80% thumb-tapping arc while staying comfortably reachable with the dominant right hand when pausing intentionally.
- **Bottom Edge — OS Gesture-Bar Guard (`--sc-gesture-guard: 34px` / `env(safe-area-inset-bottom)`):** Always clear Apple HIG's `34pt` home indicator and Android's `24–32dp` gesture nav pill on **every** screen.
- **Left & Right Edges (`--sc-gutter: 16px` / `env(safe-area-inset-left/right)`):** Respect horizontal safe insets and maintain `16px` side margins.
- **Symmetric Downscroll & Upscroll Playfield Ergonomics:**
  - **Downscroll:** Center visual receptors at **~79–80% playfield height** (`max(safe-area-bottom + 76px, min(144px, 0.19 * H))`, **Hoober's Thumb Zone** & **Bergstrom-Lehtovirta & Oulasvirta, CHI 2014**). Keep the full 4-lane column below receptors actively touchable down to the `34px` gesture guard for downward thumb contact offset (**Holz & Baudisch, CHI 2010**; zero duplicate bottom pad bar). Place `MARVELOUS` / combo at the **~36% upper-middle Eye-Line**.
  - **Upscroll (Vertical Mirror):** Center visual receptors at **~18–20% playfield height** cleanly below the Zen HUD. Flip `MARVELOUS` / combo symmetrically to **~58–62% lower-middle Eye-Line**. Anchor subtle faint directional thumb guide chevrons at the **~80% thumb arc** (well clear of the `34px` gesture guard — never `H - 56`), keeping full-column tapping active in the bottom thumb zone.
- **Touch Target Floors & Zero-Shift Rails:** Primary CTAs `>= 48px` (`--sc-cta-min`, M3 `48dp`); secondary touch targets `>= 44px` (`--sc-touch-min`, HIG `44pt`); `>= 8px` spacing. Lock short mobile Options rows to one `--sc-control-rail-w: 180px` rail (`shrink-0` `w-11` arrows, `tabular-nums`, `grid-cols-2` segmented toggles) and give `Song` a full-width row.

### Desktop Mouse + Keyboard Ergonomics (`>= 640px` / fine pointer)
Never blindly copy mobile thumb patterns onto Desktop:
- **Precision Density (`h-8` / `32px` controls + `<kbd>` hints):** Use uniform `h-8` single-row workstation chrome (`0px` variance), continuous **mouse Volume sliders** (instead of binary phone On/Off toggles), hover states, and one crisp `<kbd>` badge per primary desktop action with a symmetric mental model: **`Space`** = Start / Play again (`Play [Space]`, `Play again [Space]`; ignored during active play so thumb brushes near `D F J K` never pause a combo), **`Esc`** = Pause ↔ Resume / Safe Cancel (`Pause [Esc]`, `Resume [Esc]`, cancels staged changes without restarting, returns `Back` from Results), **`Enter`** = confirm staged change (`Apply & restart [Enter]`), **`Shift+R`** = `Restart`, **`Shift+M`** = mute, and in-place `← D ↓ F ↑ J → K` lane keycaps.
- **1-Click Direct Difficulty Selection (never 4-click mobile stepping):** Desktop has horizontal space and a mouse pointer — use a fast `h-8` dropdown (`DifficultySwitcherMenu`) inside the compact inline toolbar, and a clean **1-click single-row 5-difficulty horizontal bar** (`Beg / Lv 1 | Easy / Lv 3 | Med / Lv 6 | Hard / Lv 8 | Chal / Lv 9` with `0px` shift) inside spacious Desktop Pause and Desktop Results (zero multi-row card walls AND zero tedious sequential clicking).
- **Unobstructed Inline Before Start:** When the desktop stage header / studio dock and `h-8` toolbar already display Song, Difficulty, Speed, Direction, and Volume above the canvas, do **not** drop a redundant 300px mobile Ready Card over the runway — show a clean compact centered **`Play [Space]`** button over the empty `0:00` track with in-place `D F J K` receptor keycaps.
- **Single Spacious 2-Column Landscape Pause Overlay (`Esc` — zero 2-step mobile drill-down):** On Desktop Full-Height Pause, put actions (`Resume [Esc]`, `Restart [Shift+R]`, `Exit full height`) on the **left** and live desktop controls (continuous **Volume slider**, Speed, `Up | Down`, direct 1-click Difficulty strip & Song selector with staged `Apply & restart`) on the **right** inside one `~580–600px` landscape modal — no mobile `Pause → Options → Back` drill-down!
- **Balanced 2-Column Landscape Results:** On Desktop (`>= 640px`), render open frameless Results in a **2-column balanced layout** (Hero + 1-click Difficulty strip + `Play again [Space]` / `Next song` on left; Judgment breakdown + `Timing details` side-by-side on right) instead of floating a narrow 380px phone strip in empty space.
- **Desktop Playfield Runway:** Without thumbs occluding the glass or OS gesture bars, place Desktop receptors tighter to the edge (**~86% Downscroll** / **~14% Upscroll**) inside a centered 4-lane arcade corridor (`~12.2%` height/lane) with in-place `D F J K` keycaps.

### Silent Visual Signifiers ("Hint Without Explaining" — Don Norman / NN/G)
- Never add instructional filler (`"Tap any lane directly..."`, `"Tap to play"`, `"Try another level"`, `"Select difficulty"`, `"Acc"` under `94.2%`, or `"(keeps your place)"`) when visual signifiers communicate directly (hit-line rail, lane hairlines, press beams, `‹/›` + 5 pips on mobile, 1-click segmented bar on desktop, single `#2563EB` primary CTA).

---

## 4. Task-Phase Flow Summary

- **Before Start:** Empty `0:00` parked track (never frozen mid-song arrows).
  - *Mobile Web:* Quiet top-left `‹ Back` only (zero redundant HUD/progress bar) + dimmed Ready Card (`Play` + `Options`).
  - *Mobile App:* Dedicated `SongPrepSheet` with cover art, silent `‹ Difficulty / Lv N ›` stepper + live Personal Best & note count underneath, `Options`, and `48px` `Play`.
  - *Desktop Web & Studio (inline):* Unbroken `h-8` toolbar above the canvas + compact unobstructed `Play [Space]` button.
- **While Playing (Full-Stage):** Zen 1-row HUD below top safe inset: **Accuracy % only** (Top-Left) · Title + separated `Difficulty` `Lv N` (Center) · **`❚❚` Pause** (Top-Right, `+ Esc` badge on Desktop) + `2px` cyan progress hairline. Zero duplicate Combo in HUD.
- **Pause, Options & Mobile App Settings:**
  - *Mobile App `Settings` tab (bottom nav `Library | Add song | Settings`):* **Open frameless full-screen tab** (`SettingsScreen.tsx`) with persistent bottom nav highlighted on `Settings`, bright `14px` semibold `#F8FAFC` section titles (`Gameplay`, `Audio Sync`, `Offline Storage`), and zero popup/modal/scrim/`Back`/`Done` chrome.
  - *Mobile `Before → Options` (modal over full-viewport `--sc-scrim`):* Zero floating `Playback` header; Mobile App shows live playback rows only (`Scroll Speed`, `Direction`, `Sound`, `Audio Sync` — zero hairline, zero `Difficulty`); Mobile Web shows live playback rows + crisp `1px` hairline + full-width `Song` row directly (zero `Difficulty`, zero echoed header).
  - *Mobile `Pause → Options` (modal over full-viewport `--sc-scrim` covering the top HUD):* Clean 3-row Pause (`Resume` / `Restart | Options` / `Back to songs`) → `Options` with zero floating `Playback` or `Restarts song` sub-headers: live controls (`14px` `#E2E8F0` labels) + crisp `1px` hairline + restart controls (`Difficulty` with inline `12px` sub-label `Restarts song` → amber `Restarts from 0:00` inside the same `44px` row on Mobile App; `Difficulty` + `Song` followed by calm single-line footer `Restarts song when changed` → amber `Restarts from 0:00` on Mobile Web; top-left `‹ Back` morphs to `Cancel` and CTA morphs `Resume` → `Apply & restart` with `0px` shift).
  - *Desktop Full-Height `Pause` (`Esc`, modal over full-viewport `--sc-scrim`):* Single 2-column landscape overlay with actions left and right-column live controls (`Scroll Speed`, `Direction`, continuous `Volume` slider — zero `Playback` header) + `1px` hairline + 1-click 5-difficulty strip & `Song` dropdown + single-line bottom footer (`Restarts song when changed` → amber `Restarts from 0:00` + inline `Undo`, `0px` shift).
- **Results (`PlayResultsView.tsx`, `ChartResultsOverlay.tsx`):** Open frameless obsidian, read-only (calibration in `Settings`/`Options`, `#OFFSET` in `Edit Info`), safe top bar (`‹ Back`, monochrome tray `Export`), full non-truncated title + separated `Difficulty` `Lv N`, Hero = **Grade + Accuracy + Max Combo** (never raw `-15 ms`), flat 2-col judgments, plain-English `Timing details` (`15 ms early` / `On beat` / `15 ms late`), and silent Difficulty selector directly above **`Play again`** → **`Play`** (thumb stepper on Mobile; 1-click horizontal strip + 2-col landscape layout on Desktop).
- **Upload / Add Song:**
  - *Website (`stepcov.net` — Desktop Web & Mobile Web, `LiveGenerator.tsx` + `StudioWidget.tsx`):* **Live cloud-GPU song upload** (`Drop your song here` / `Choose file`, MP3/WAV/OGG/FLAC/M4A up to 6 min, audio deleted immediately) with honest cloud-GPU progress + `Cancel`, loading finished charts directly into the track switcher as **`Your song: <Title>`** with immediate `Play` and `Export` (reserve the `Coming soon` fallback strictly for `PUBLIC_UPLOAD_ENABLED !== "true"`).
  - *Mobile App (`Add song` tab):* Frameless full-screen tab (`Details` audio preview + metadata + cover + `Generate` → honest single indeterminate `Progress` bar → opens ready to play & saves offline to `Library`).
  - *Desktop Studio:* Offline local drag-and-drop + `Batch` folder queue opening straight into the Chart Stage.
- **Calm Prep Countdown & Honest States:** `Get ready · 3-2-1` pauses calmly at `0:00` before arrows roll in. Reserve `disabled` strictly for in-flight work or true stepper bounds.

---

## 5. Platform Ergonomics Matrix

| Dimension | Mobile Web (`stepcov.net <640px`) | Mobile App (`mobile/`) | Desktop Web (`stepcov.net >=640px`) | Desktop Studio (`web/desktop/`) |
| --- | --- | --- | --- | --- |
| **Input & density** | Touch thumbs; `>= 44/48px`; `44px` top + `34px` bottom guards | Touch thumbs; `>= 44/48px`; `44px` top + `34px` bottom guards | Mouse + `D F J K`; `h-8` (`32px`) precision chrome + `<kbd>` | Mouse + `D F J K` + dance pad; `h-8` chrome + Studio Dock |
| **Difficulty control** | Silent `‹ Difficulty / Lv N ›` stepper + 5 pips | Silent stepper + live Personal Best & notes | Inline `h-8` dropdown; 1-click 5-slot bar in Pause & Results | Inline `h-8` dropdown; 1-click 5-slot bar in Pause & Results |
| **Before start** | Empty `0:00` + quiet `‹ Back` + Ready Card | Dedicated `SongPrepSheet` with cover art & PB | Inline `h-8` bar + compact unobstructed `Play [Space]` | Left Studio Dock + inline `h-8` bar + `Play [Space]` |
| **Play HUD & Pause** | Zen HUD (Acc left, `❚❚` right) → 3-row Pause → `Options` | Same Zen HUD → 3-row Pause → `Options` (+ `Audio Sync`) | Inline `h-8` bar; Full-Height Zen HUD → 2-col `Pause (Esc)` | Same Chart Stage + Full-Height 2-col `Pause (Esc)` |
| **Results** | Frameless vertical stack + bottom thumb stepper | Identical vertical stack (`PlayResultsView`) → Library | Frameless 2-column landscape + 1-click difficulty strip | Shares `ChartResultsOverlay` 1:1 with Desktop Web |

---

## 6. Interactive Prototype Craft & Mandatory Holistic Sweep Gate

Every standalone HTML UX preview and UI PR is a live design spec and **must pass this 5-axis holistic sweep before presentation**:

1. **All 4 Edges:** Realistic `44px` top OS status-bar/cutout + `34px` bottom gesture guard + `16px` gutters verified on every mobile screen (`Add song`, `Before`, `Play`, `Pause`, `Options`, `Results`).
2. **Both Scroll Directions:** Verify both `Downscroll` (`~80%` mobile / `~86%` desktop, `36%` Eye-Line) and `Upscroll` (`~19%` mobile / `~14%` desktop, `60%` mirrored Eye-Line, `80%` mobile thumb guides).
3. **True Device-Native Ergonomics (Zero Mobile-on-Desktop Leakage):** Verify Desktop uses `h-8` density, continuous Volume sliders, 1-click difficulty access, compact unobstructed `Play [Space]`, single 2-column landscape Pause+Controls, and 2-column landscape Results — never copied mobile thumb steppers or 2-step phone drill-downs.
4. **All Screens, Modal Depth & Top-Right Pause:** Zero redundant top HUD on `Before`; Top-Left Accuracy + Top-Right `❚❚` Pause on `Play` (zero duplicate Combo); full-viewport scrim covering top HUD on modals; monochrome SVG icons (`Export` download tray, never bare `↓`).
5. **Cross-Screen Copy & Layout Parity Sweep:** Verify across every screen and summary panel that zero stale verbs, zero instructional filler (`Try another level`, `Tap to choose`), zero bare difficulty numbers (`Challenge 9`), zero `< 12px` labels / `< 14px` body prose, and zero `> 0px` control shifts remain.

---

## 7. Shared Primitives & Mechanical Parity

- **CSS tokens:** `web/src/styles/tokens.css` (imported by Web, Desktop, Mobile).
- **Shared Play/Chart primitives (`web/src/components/chart/`, aliased as `@chart/*` in Mobile):** `chartConstants.ts`, `GameEngine.ts`, `PlaybackClock.ts`, `SmParser.ts`, `SmPackager.ts`, plus shared difficulty & plain-English timing helpers.
- **Automated parity gates:** `web/tests/design_system_parity.test.ts` (all 28 canonical `--sc-*` tokens, zero forks across Web/Desktop/Mobile), `web/tests/copy_hygiene.test.ts`, `web/tests/desktop_copy_hygiene.test.ts`, `mobile/tests/screensSmoke.test.ts`, and `.agents/skills/web-ui-design/SKILL.md`.
