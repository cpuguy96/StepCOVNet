---
name: brand-identity-iconography
description: Designs, audits, and refines brand marks, logos, favicons (16px-32px), desktop/mobile app icons, and repository emblems. Distills Paul Rand, Sagi Haviv (Chermayeff & Geismar), Michael Bierut (Pentagram), Aaron Draplin, Dieter Rams, and Apple HIG iconography craft with a mandatory Stage-0 Zero-Brief Reverse-Recognition blind judge gate. Use when creating, replacing, auditing, or troubleshooting any logo, favicon, app icon, OG card emblem, or visual brand identity.
---

# Brand Identity & Iconography Craft

World-class trademark, favicon, and app-icon design distilled from Paul Rand, Sagi Haviv (Chermayeff & Geismar & Haviv), Michael Bierut (Pentagram), Aaron Draplin, Dieter Rams, and Apple Human Interface Guidelines (HIG).

## 1. Concept Specificity Over Generic SaaS Tropes

- **Identification, not literal poster art:** A logo is the period at the end of the sentence, not the sentence itself (Rand / Haviv). It must satisfy Sagi Haviv's three non-negotiable criteria: **Appropriate** (fits the domain's true spirit and visual culture), **Distinctive** (passes the **3-second Doodle Test** from memory), and **Simple** (reduces cleanly to pure geometry).
- **Ban the "Sea of Sameness":** Reject generic SaaS/AI clichés upfront—abstract overlapping chevrons, generic hexagons, thin 3-bar equalizers, and stock 4-point "AI sparkles" pasted next to an icon. If a cold viewer mistakes the mark for a generic VPN, crypto bridge, cloud-sync, or B2B DevTool, it fails.
- **Extract domain visual atoms first:** Anchor every concept in the product's unmistakable physical or cultural geometry (e.g., for StepCOVNet: the iconic 4-panel DDR/StepMania cardinal directional arrows fused cleanly with a single-cycle acoustic waveform—zero sparkle crutch).
- **Functional Gestalt, never forced puns:** Use structural figure-ground tension and negative-space gutters so every element reads cleanly on its own in 1-color monochrome silhouette.

## 2. 16px-First Geometry & Optical Craft (Draplin + Apple HIG)

- **Design 16px-first, then scale up:** Test legibility on an explicit `16×16` pixel grid *before* admiring a `512px` render.
- **Strict primitive & thickness budget (`64×64` master viewBox):** Keep to **3–5 bold, unified shapes**. Never cram 7+ micro-elements or `<3.5`-unit strokes/gaps into a `64×64` canvas (sub-pixel details collapse into mud at `16px`). Enforce uniform negative-space gutters (`>= 4` units in `64×64`, yielding `>= 1` crisp pixel separation at `16×16`) so elements never pinch, bleed, or fuse into an accidental barbell in monochrome.
- **Equalize optical weight & alignment:** Do not trust raw mathematical bounds alone (Apple HIG). Lock symmetric emblems to a true 1:1 envelope, equalize visual mass across directional counterparts, and optically nudge asymmetric arrows/triangles so they feel centered.
- **Solid Monochrome Silhouette Gate:** Convert every candidate to flat `#0F172A` on `#FFFFFF` with zero gradients or color cues. If the concept loses its structure, merges parts, or turns generic in 1-bit monochrome, fix the geometry before judging color.
- **Cohesive Multi-Surface Asset System:**
  - `favicon.svg` & `favicon.ico` (include a dedicated pixel-snapped `16×16` + `32×32` + `48×48` ICO): tight crop (~84–90% fill) so the silhouette commands both dark and light browser tabs.
  - `icon.png` (`512×512`) & `icon.ico` (`16`–`256px` desktop launcher): dark obsidian squircle with a subtle `1px` specular inner rim (`rgba(255,255,255,0.10)`) so it lifts off pitch-black docks.
  - `apple-touch-icon.png` (`180×180`): solid full-bleed square (no transparent corners; OS applies its own squircle mask per Apple HIG).
  - `logo.svg` (bare mark for dark navbars/headers) & `logo_light.svg` (bare mark tuned for light backgrounds—swap white elements to deep slate `#0F172A` so contrast stays `> 12:1` on light GitHub READMEs via `<picture>`).

## 3. Anti-Bias 2-Stage Blind Judge Protocol (Mandatory)

Never run a single-stage brief-leaked logo vote or a "DevTools/SaaS credibility" rubric—both trigger confirmation bias and punish domain-authentic marks.

1. **Candidate Diversity Floor:** Round 1 must explore **`>= 4` structurally orthogonal concept families** (never 4 minor tweaks of the same chevron or 1 illegible strawman).
2. **Stage 0 — Zero-Brief Reverse-Recognition Gate:** Render an unlabeled contact sheet showing ONLY numbered marks (`1..N`) across: `128px` dark, `128px` light, `1-bit` monochrome silhouette, `32px`, **real `16px` dark & light Chrome tab mockups**, and a **`4×` nearest-neighbor `16px` bitmap zoom**. Send to `>= 2` cold `Gemini Neon (High)` judges with **ZERO product name or brief**, asking: *(a) top 2 cold domain guesses, (b) generic SaaS/crypto/AI-sparkle cliché check, (c) 16px bitmap legibility, (d) monochrome doodle distinctiveness*. Automatically disqualify any mark read as generic SaaS, OS cursor, or AI-wrapper cliché.
3. **Stage 1 — Full-Brief Semiotic & Optical Craft Panel:** Refine the top Stage-0 survivors using their geometric critiques (fixing gutters, weight balance, and 16px pixel alignment) and run blind judging on **domain-calibrated lenses** (*Domain Truth & Distinctiveness*, *16px Pixel Survival & Negative Space*, *28px Navbar + 128px Presence*, *Rand/Haviv Monochrome Silhouette*). Never include a generic "DevTools/Enterprise SaaS Credibility" judge for creative or rhythm-game products.
4. **Ship & Verify Live:** Export all system assets (`resources/` + `web/public/` via sync), verify `16px` dark/light tabs, `28px` sticky navbar, light/dark README, desktop window icon test, and `web/` build/tests.
