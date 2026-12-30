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
| **Workstation panels** (Desktop Studio contextual sidebar, Web Showcase instrument shell) | **2-pane figure/ground contrast** (`--sc-surface-solid: #0C1019` `~304px` left sidebar vs. `--sc-bg: #06080C` full-height right stage) and `.sc-instrument` inline shell on `stepcov.net`. | Clear 2-pane ownership without 3 lookalike columns competing for attention. |

### Semantic Color, Contrast Math (WCAG AA/AAA), Iconography, Typography & Spacing Ladder

- **60-30-10 Dark Listening Room Principle (Apple HIG / Material Design 3 / Linear):**
  - **Neutral obsidian & slate chrome (`~90%` of UI):** Deep blue-tinted obsidian (`--sc-bg: #06080C`, avoiding harsh pure `#000000` OLED smearing/halation) steps cleanly to `--sc-surface-solid: #0C1019` and `--sc-surface-elev: #131927` with `1px` `--sc-border` hairlines. Active segmented toggles (`Up | Down`, `On | Off`, `Watch | Play`, `Fast | Best`, `Details | Progress`) use **elevated neutral slate (`#1E293B`, `1px solid rgba(255,255,255,0.18)`, `#F8FAFC` text — `14.0:1` AAA)**, and neutral numeric readouts (`1.0x`, `0 ms`, BPM, `%`) use crisp **`#F8FAFC`** (`18.2–19.2:1` AAA) — never random blue/cyan decoration that competes with the primary CTA or arrows.
  - **Primary CTA (`--sc-primary: #2563EB`, `#FFFFFF` text = `5.17:1` AA):** Strictly **one** primary action button per screen/modal (`Play`, `Resume`, `Play again`, `Apply & restart`, `Generate`, `Choose file`). Never use `#3B82F6` with white text (`3.68:1` fails WCAG AA).
  - **Live signal & text-link accent (`--sc-cyan: #38BDF8` / `#7DD3FC`):** Reserved for live playback/telemetry signals (`2px` song progress hairline, audio scrubber, Groove Radar bars, active tap beams, `MARVELOUS`, `Early` timing) and quiet interactive text links (`Undo`, `Cancel`, `Reset`, `Timing details`).
  - **Semantic Difficulty & Monotonic Judgment Ramp (`tokens.css`-native, zero rainbow numbers):** Keep canonical saturated `tokens.css` base hues for **dots, borders, and bars**, pair difficulty containers with **lighter tonal text steps** (`>= 6.0:1` WCAG AA/AAA, preventing raw `#A855F7` `4.07:1` AA failure), and use a **monotonic perceptual judgment ramp** (Cyan → Emerald → Amber → Muted Slate → Crimson — never color-wheel ping-pong with foreign `#FACC15`/`#60A5FA` or rainbow-colored counts!). On Results, keep **all judgment counts crisp neutral `#F8FAFC` (`19.2:1` AAA)** so only the `6px` dot and stacked bar carry hue, and render `Holds` with a neutral outline ring instead of reusing `Great`'s green dot:
    - `Beginner` / `Marvelous`: dot/border `#38BDF8`, difficulty text `#7DD3FC` (`9.1:1` AAA)
    - `Easy` / `Perfect` / `On beat` / verified: dot/border `#10B981`, difficulty text `#34D399` (`8.1:1` AAA)
    - `Medium` / `Great` / `Late` / caution: dot/border `#F59E0B`, difficulty text `#FBBF24` (`9.1:1` AAA)
    - `Good`: dot/bar muted slate `#64748B` (quiet step-down toward Miss; no foreign blue jump)
    - `Hard` / `Miss` / errors / brand mark / 4th arrows: dot/border `#FF3B5C`, difficulty text `#FF6B84` (`6.1:1` AA on tint, `7.3:1` AAA on `#06080C`)
    - `Challenge` / 12th arrows: dot/border `#A855F7`, difficulty text `#C084FC` (`6.1:1` AA)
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
   - Instead, follow **Apple HIG / Material Design 3 grouped lists & Gestalt Common Region**: separate live controls (`14px` `#E2E8F0` labels) from restart-causing controls with a crisp `1px` hairline alone. On single-row Mobile App `Pause → Options` (only `Difficulty`, no `Song`), tuck `Restarts from 0:00` (`12px` `#94A3B8` → amber `Will restart from 0:00`, `0px` shift) directly as an inline sub-label under `Difficulty`. On multi-control Mobile Web `Pause → Options` and Desktop Full-Screen `Pause` (`Difficulty` + `Song`), **wrap BOTH `Difficulty` and `Song` inside one subtle inset grouped box** (`rounded-xl`, `#06080C`, hairline shifting to amber when *either* changes) with one unambiguous caption directly beneath that box: **`Changes here restart from 0:00`** → amber **`Will restart from 0:00`** (never `"Restarts song when changed"` right below `Song`, which visually binds to Song only!; mobile header `‹ Back` morphs to `Cancel`, Desktop footer reveals inline `Undo`). On full-screen Mobile App `Settings`, use unmistakable brighter/larger (`14px` semibold `#F8FAFC`) section titles.
5. **Music-Player Vocabulary (Zero Engine / Dev Jargon):**

| Say this (player-focused) | Never say this (internal / wordy / cryptic) |
| --- | --- |
| `Play` / `Play again` / `Resume` / `Restart` / `Apply & restart` | `Start new run`, `Start Challenge Lv 9`, `Try Hard Lv 8`, `Play <Song Title>` |
| Inline `Restarts from 0:00` / Common-Region footer `Changes here restart from 0:00` → `Will restart from 0:00` | Floating `Playback` / `Restarts song` sub-headers, ambiguous `Restarts song when changed` below `Song`, `Difficulty` above `Difficulty`, `Song & Difficulty (restarts song)`, `Switch chart`, `Starts a new run` |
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
- **Borderless-First Workstation Chrome (`h-8` / `32px` density + `<kbd>` hints):** Avoid "walls of tiny bordered boxes" stacked across the top of a desktop window. Strip outer dark borders from utility/secondary toolbar controls across **both** Desktop Studio and sibling Desktop Web (`Studio | Batch | Models` borderless text tabs with a single active `#1E293B` pill, borderless `GPU` & `?`, ghost `Recent` / `Change` links, borderless `Watch | Play` active pill, borderless `− 1.0x +` speed stepper, borderless `Down/Up` toggle, and an icon-only `⤢` expand button instead of a boxed `Full` pill), keeping the continuous **mouse Volume slider** in the bottom **Transport Rail** (`ChartTransportRail.tsx` alongside the song timeline — never crammed into the top bar so even narrow inline `StudioWidget` widths have `0` overlap and generous open whitespace!). Keep `Challenge Lv 9 ▾` owned strictly by the stage toolbar — never duplicate it in a neighboring pane header. Use one crisp `<kbd>` badge per primary desktop action with a symmetric mental model: **`Space`** = Start / Play again (`Play [Space]`, `Play again [Space]`; ignored during active play so thumb brushes near `D F J K` never pause a combo), **`Esc`** = Pause ↔ Resume / Safe Cancel (`Pause [Esc]`, `Resume [Esc]`, cancels staged changes without restarting, returns `Back` from Results), **`Enter`** = confirm staged change (`Apply & restart [Enter]`), **`Shift+R`** = `Restart`, **`Shift+M`** = mute, and in-place `← D ↓ F ↑ J → K` lane keycaps.
- **Clean 2-Pane Desktop Studio (`Chart | Generate` Left `~304px` + Full-Height Stage Right `flex-1`):** Never split Desktop Studio into 3 lookalike side-by-side panes where generation `Difficulties` checkboxes, center `Challenge Lv 9 ▾` playback selector, and right `Challenge Lv 9` Groove Radar collide on screen simultaneously, and never stack a `200px` Groove Radar footer underneath the track that crushes laptop runway height. Instead use **2 unmistakable panes** with clear surface contrast from `1024px` to `4K`:
  - **Left (`~304px`, `#0C1019`):** Before a chart exists (`Drop audio` / `Loaded`), shows pure `Generate` setup with **`Generate`** as the sole `#2563EB` primary CTA (allowing difficulty selection in **both** Online and Offline modes!). Once a chart is `ready`, switches to a clean 2-tab panel **`Chart` | `Generate`**, defaulting to **`Chart`** (Track identity, `Groove Radar` + `✓ 0 errors`, `2×2` stats synced to stage difficulty, and output actions: cyan-outlined elevated `Save…` / `Open Folder`, `.ZIP`, `Edit Info` — zero duplicate `Regenerate`), while **`Generate`** cleanly tucks `Run Mode`, `Difficulties to build` (Online & Offline), `Quality`, `Advanced`, and neutral `Regenerate` (promoting to `#2563EB` **`Apply & regenerate`** only when settings change).
  - **Right (`flex-1`, `#06080C`):** Full-height Chart Stage (`+200px` vertical runway with zero scrolling and `~300px+` toolbar breathing room) with **`Play [Space]`** as the sole `#2563EB` primary CTA on `ready`.
- **1-Click Direct Difficulty Selection (never 4-click mobile stepping):** Desktop has horizontal space and a mouse pointer — use a fast `h-8` dropdown (`DifficultySwitcherMenu`) inside the compact inline toolbar, and a clean **1-click single-row 5-difficulty horizontal bar** (`Beg / Lv 1 | Easy / Lv 3 | Med / Lv 6 | Hard / Lv 8 | Chal / Lv 9` with `0px` shift) inside spacious Desktop Full-Screen Pause and Desktop Results (zero multi-row card walls AND zero tedious sequential clicking).
- **Unobstructed Inline Before Start & Spatial Continuity ("Stay Where You Played"):** On Desktop Web (`stepcov.net`, `>= 1024px`), `Before` is **inline** inside the homepage 12-column layout (`Hero Left | StudioWidget Right`), expanding to full screen only when clicking `⤢` (`Full`). When the stage header / toolbar already displays Song, Difficulty, Speed, and Direction above the canvas, do **not** drop a redundant 300px mobile Ready Card over the runway — show a clean compact centered **`Play [Space]`** button over the empty `0:00` track with in-place `D F J K` receptor keycaps. **Pause and Results both stay in the exact frame where you played:** inline inside `StudioWidget` when played inline on Desktop Web (never hijacking the homepage!), inside the Right Chart Stage pane when played inline in Desktop Studio (keeping the Left `Chart | Generate` sidebar steady), and full-screen ONLY when played in Full-Screen mode (`⤢` Full-Height Play, Mobile Web Play Along, and Mobile App Play Along).
- **Inline Pause vs. Full-Screen 2-Column Landscape Pause (`Esc` — Spatial Continuity & Zero Duplication):**
  - **Inline Desktop Pause** (when playing inline inside `StudioWidget` or Desktop Studio's Right Stage): stay strictly inside the inline frame (Hero and Studio Left `Chart | Generate` sidebar remain steady and un-dimmed; NEVER force Full-Screen Zen mode!) using a **canvas-scoped** `--sc-scrim` with a clean compact `Paused` card (`Paused` + `mm:ss / dur`, sole `#2563EB` `Resume [Esc]`, `Restart [Shift+R]`, quiet `Full screen` — zero duplicated settings, zero filler copy) while the live inline chrome stays un-dimmed and directly interactive: top `h-8` stage toolbar (`Difficulty ▾`, `− 1.0x +`, `Down/Up`), Desktop Web's song strip above it (or Desktop Studio's Left `Chart | Generate` sidebar with `Recent` / `Change`), and bottom `ChartTransportRail` (continuous `Volume` slider). Changing `Speed`, `Direction`, or `Volume` applies live while keeping the paused timestamp; opening the inline `Difficulty` dropdown (or Web song switcher popover) mid-run (`playing`/`pause`) shows a subtle `12px` `#94A3B8` footer caption **`Restarts from 0:00`** inside the popover, and switching `Difficulty` or `Song` resets cleanly to parked `0:00` `Before` (`Play [Space]`, never auto-starting `Play Along`).
  - **Full-Screen Desktop Pause (`Esc` inside `⤢` Full Screen):** Because the inline toolbar & transport rail are hidden in Full-Screen Zen mode, open a full-viewport `--sc-scrim` (covering the Zen HUD) with one spacious `~580–616px` 2-column landscape `Pause & settings` overlay (actions `Resume [Esc]` / `Apply & restart [Enter]`, `Restart [Shift+R]`, `Exit full height` on the left; live `Scroll Speed`, `Direction`, continuous `Volume` slider + `1px` hairline + Gestalt Common Region inset box `Difficulty` 5-slot strip + `Song` with `Changes here restart from 0:00` → amber `Will restart from 0:00` + `Undo` on the right — never a 2-step mobile `Pause → Options` drill-down!).
  - **Seamless `⤢` ↔ `Exit full height` While Paused:** Promoting Inline Pause → Full-Screen (`⤢`) or returning Full-Screen Pause → Inline (`Exit full height`) preserves the exact paused timestamp/score/combo (never dropping to `0:00` or unexpectedly auto-resuming), and `Exit full height` safely discards any unapplied staged `Difficulty`/`Song` edits.
- **Balanced 2-Column Landscape Results (or Compact Inline Results):** Respect **Spatial Continuity** — when played inline on Desktop Web (`StudioWidget`), Results stays inline inside `StudioWidget` without hijacking the homepage; when played inline in Desktop Studio, Results stays inside the Right Stage pane (2-column) while keeping the Left `Chart | Generate` sidebar steady; when played in Full-Screen (`⤢`), Results fills the full-screen stage in a balanced 2-column layout (`Hero + 1-click Difficulty strip + Play again [Space] / Next song` left; `Judgments + Timing details` right).
- **Desktop Playfield Runway:** Without thumbs occluding the glass or OS gesture bars, place Desktop receptors tighter to the edge (**~86% Downscroll** / **~14% Upscroll**) inside a centered 4-lane arcade corridor (`~12.2%` height/lane) with in-place `D F J K` keycaps.

### Silent Visual Signifiers ("Hint Without Explaining" — Don Norman / NN/G)
- Never add instructional filler (`"Tap any lane directly..."`, `"Tap to play"`, `"Try another level"`, `"Select difficulty"`, `"Acc"` under `94.2%`, or `"(keeps your place)"`) when visual signifiers communicate directly (hit-line rail, lane hairlines, press beams, `‹/›` + 5 pips on mobile, 1-click segmented bar on desktop, single `#2563EB` primary CTA).

---

## 4. Task-Phase Flow Summary

- **Before Start:** Empty `0:00` parked track (never frozen mid-song arrows).
  - *Mobile Web:* Starts inline in `Watch` mode below the Hero on `stepcov.net`; entering Play Along opens the full-screen (`fixed inset-0`) stage with quiet top-left `‹ Back` only (zero redundant HUD/progress bar) + dimmed Ready Card (`Play` + `Options`).
  - *Mobile App:* Dedicated `SongPrepSheet` with cover art, silent `‹ Difficulty / Lv N ›` stepper + live Personal Best & note count underneath, `Options`, and `48px` `Play`.
  - *Desktop Web (`>= 1024px`, inline on homepage):* Sits inline in the right column (`Hero Left | StudioWidget Right`) with borderless-first `h-8` toolbar + compact unobstructed `Play [Space]` (expands to full screen via icon-only `⤢` button).
  - *Desktop Studio (2-pane):* Left `#0C1019` contextual `304px` sidebar (`Chart` | `Generate` once `ready`) + Right `#06080C` full-height stage with borderless-first `h-8` bar + unobstructed `Play [Space]`.
- **While Playing (Full-Stage):** Zen 1-row HUD below top safe inset: **Accuracy % only** (Top-Left) · Title + separated `Difficulty` `Lv N` (Center) · **`❚❚` Pause** (Top-Right, `+ Esc` badge on Desktop) + `2px` cyan progress hairline. Zero duplicate Combo in HUD.
- **Pause, Options & Mobile App Settings:**
  - *Mobile App `Settings` tab (bottom nav `Library | Add song | Settings`):* **Open frameless full-screen tab** (`SettingsScreen.tsx`) with persistent bottom nav highlighted on `Settings`, bright `14px` semibold `#F8FAFC` section titles (`Gameplay`, `Audio Sync`, `Offline Storage`), and zero popup/modal/scrim/`Back`/`Done` chrome.
  - *Mobile `Before → Options` (modal over full-viewport `--sc-scrim`):* Zero floating `Playback` header; Mobile App shows live playback rows only (`Scroll Speed`, `Direction`, `Sound`, `Audio Sync` — zero hairline, zero `Difficulty`); Mobile Web shows live playback rows + crisp `1px` hairline + full-width `Song` row directly (zero `Difficulty`, zero echoed header).
  - *Mobile `Pause → Options` (modal over full-viewport `--sc-scrim` covering the top HUD):* Clean 3-row Pause (`Resume` / `Restart | Options` / `Back to songs`) → `Options` with zero floating `Playback` or `Restarts song` sub-headers: live controls (`14px` `#E2E8F0` labels) + crisp `1px` hairline + restart controls (Mobile App: inline `12px` sub-label `Restarts from 0:00` → amber `Will restart from 0:00` inside `Difficulty`'s `44px` row; Mobile Web: **one subtle Gestalt Common Region inset box** wrapping BOTH `Difficulty` + `Song` with caption **`Changes here restart from 0:00`** → amber border + **`Will restart from 0:00`** directly below; top-left `‹ Back` morphs to `Cancel` and CTA morphs `Resume` → `Apply & restart` with `0px` shift).
  - *Desktop Inline `Pause` (`Esc` inside `StudioWidget` / Studio Right Stage):* Canvas-scoped `--sc-scrim` with compact `Paused` card (`Resume [Esc]`, `Restart [Shift+R]`, `Full screen`) while the un-dimmed live top `h-8` stage toolbar (`Difficulty ▾` with mid-run `Restarts from 0:00` popover caption, `− 1.0x +`, `Down/Up`), Desktop Web's song strip / Studio's Left sidebar, and bottom `ChartTransportRail` (`Volume`) stay directly interactive; switching `Difficulty`/`Song` resets to `0:00` `Before` (never auto-starting).
  - *Desktop Full-Height `Pause` (`Esc` inside `⤢`, modal over full-viewport `--sc-scrim`):* Single 2-column landscape overlay with actions left (`Exit full height` returns cleanly to Inline Pause, discarding unapplied staged edits) and right-column live controls (`Scroll Speed`, `Direction`, continuous `Volume` slider — zero `Playback` header) + `1px` hairline + **one subtle Gestalt Common Region inset box** wrapping BOTH the 1-click 5-difficulty strip AND `Song` dropdown + bottom footer (`Changes here restart from 0:00` → amber border + `Will restart from 0:00` + inline `Undo`, `0px` shift).
- **Results (`PlayResultsView.tsx`, `ChartResultsOverlay.tsx`):** Spatial Continuity — stays inline inside `StudioWidget` (Desktop Web) or Right Stage pane (Desktop Studio) when played inline, and full-screen only when played full-screen (Desktop `⤢`, Mobile Web Play Along, Mobile App). Open frameless obsidian, read-only (calibration in `Settings`/`Options`, `#OFFSET` in `Edit Info`), safe top bar (`‹ Back`, monochrome tray `Export`), full non-truncated title + separated `Difficulty` `Lv N`, Hero = **Grade + Accuracy + Max Combo** (never raw `-15 ms`), flat 2-col judgments, plain-English `Timing details` (`15 ms early` / `On beat` / `15 ms late`), and silent Difficulty selector directly above **`Play again`** → **`Play`**.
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
| **Difficulty control** | Silent `‹ Difficulty / Lv N ›` stepper + 5 pips | Silent stepper + live Personal Best & notes | Inline `h-8` dropdown; 1-click 5-slot bar in Full-Screen Pause & Results | Inline `h-8` dropdown; 1-click 5-slot bar in Full-Screen Pause & Results |
| **Before start** | Inline `Watch` -> full-screen `0:00` + `‹ Back` + Ready Card | Dedicated `SongPrepSheet` with cover art & PB | Inline right-col widget (`Hero \| StudioWidget`) + `Play [Space]` (`⤢` full screen) | 2-pane (`Chart \| Generate` left + full-height stage & `Play [Space]` right) |
| **Play HUD & Pause** | Zen HUD (Acc left, `❚❚` right) → 3-row Pause → `Options` | Same Zen HUD → 3-row Pause → `Options` (+ `Audio Sync`) | Inline `h-8` bar + canvas-scoped compact `Paused` card; Full-Screen (`⤢`) Zen HUD → 2-col `Pause (Esc)` | Same inline `h-8` bar + compact `Paused` card (Left sidebar steady); Full-Screen (`⤢`) → 2-col `Pause (Esc)` |
| **Results** | Frameless vertical stack + bottom thumb stepper | Identical vertical stack (`PlayResultsView`) → Library | Spatial Continuity: compact inline inside `StudioWidget`; 2-col landscape in Full-Screen (`⤢`) | Spatial Continuity: 2-col inside Right Stage pane (Left sidebar steady); full-screen 2-col in `⤢` |

---

## 6. Interactive Prototype Craft & Mandatory Holistic Sweep Gate

Every standalone HTML UX preview and UI PR is a live design spec and **must pass this 5-axis holistic sweep before presentation**:

1. **All 4 Edges:** Realistic `44px` top OS status-bar/cutout + `34px` bottom gesture guard + `16px` gutters verified on every mobile screen (`Add song`, `Before`, `Play`, `Pause`, `Options`, `Results`).
2. **Both Scroll Directions:** Verify both `Downscroll` (`~80%` mobile / `~86%` desktop, `36%` Eye-Line) and `Upscroll` (`~19%` mobile / `~14%` desktop, `60%` mirrored Eye-Line, `80%` mobile thumb guides).
3. **True Device-Native Ergonomics (Zero Mobile-on-Desktop Leakage):** Verify Desktop uses `h-8` density, continuous Volume sliders in `ChartTransportRail`, 1-click difficulty access, compact unobstructed `Play [Space]`, Spatial Continuity across Inline Pause (compact `Paused` card with live un-dimmed chrome) vs Full-Screen 2-column `Pause & settings` (preserving paused state across `⤢` ↔ `Exit full height`), and inline vs full-screen Results — never copied mobile thumb steppers or 2-step phone drill-downs.
4. **All Screens, Modal Depth & Top-Right Pause:** Zero redundant top HUD on `Before`; Top-Left Accuracy + Top-Right `❚❚` Pause on `Play` (zero duplicate Combo); full-viewport scrim covering top HUD on modals; monochrome SVG icons (`Export` download tray, never bare `↓`).
5. **Cross-Screen Copy & Layout Parity Sweep:** Verify across every screen and summary panel that zero stale verbs, zero instructional filler (`Try another level`, `Tap to choose`), zero bare difficulty numbers (`Challenge 9`), zero `< 12px` labels / `< 14px` body prose, and zero `> 0px` control shifts remain.

---

## 7. Shared Primitives & Mechanical Parity

- **CSS tokens:** `web/src/styles/tokens.css` (imported by Web, Desktop, Mobile).
- **Shared Play/Chart primitives (`web/src/components/chart/`, aliased as `@chart/*` in Mobile):** `chartConstants.ts`, `GameEngine.ts`, `PlaybackClock.ts`, `SmParser.ts`, `SmPackager.ts`, plus shared difficulty & plain-English timing helpers.
- **Automated parity gates:** `web/tests/design_system_parity.test.ts` (all 28 canonical `--sc-*` tokens, zero forks across Web/Desktop/Mobile), `web/tests/copy_hygiene.test.ts`, `web/tests/desktop_copy_hygiene.test.ts`, `mobile/tests/screensSmoke.test.ts`, and `.agents/skills/web-ui-design/SKILL.md`.
