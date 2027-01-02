# UX Writing, Microcopy & User-Facing Documentation

Distilled user-facing writing principles from **Apple HIG (Writing & Voice)**, **Torrey Podmajersky (*Strategic Writing for UX*)**, **Kinneret Yifrah (*Microcopy*)**, **GOV.UK Content Design (GDS)**, **Nielsen Norman Group (NN/g)**, **Diátaxis**, and **Shopify Polaris / Material 3**. Companion to [`SKILL.md`](../SKILL.md), [`hig-and-anti-slop.md`](hig-and-anti-slop.md), and [`docs/DESIGN_SYSTEM.md`](../../../../docs/DESIGN_SYSTEM.md).

## 1. The 7-Rule Human Litmus Test (In-App Microcopy)

1. **Name the actor (kill ambiguous passive voice):**
   - Passive voice hides *who* acts and *where* (`"Audio is removed"`, `"Your audio is deleted"` right below `Select Audio File` makes phone users fear their local MP3 will be deleted).
   - Use active voice naming the service (`"We"`) vs. the user's device (`"your"`): **`"We never save your audio."`** — 5 everyday words, zero deletion fear, zero jargon.
2. **Everyday words over technical or architecture metaphors:**
   - Use `save`, `open`, `make`, `try again`, `song`, `chart`, `folder` instead of `store online`, `persist`, `ephemerally`, `cloud GPU`, `cold start`, `runtime`, `checkpoint`, `simfile`, `artifact`, `request`.
   - Target `<= 8th-grade` reading clarity for all primary UI chrome; one idea per sentence; front-load the meaning in the first 2–3 words (`Chart ready`, `Song too long`, `We never save your audio.`).
3. **Zero marketing copy inside interactive workspaces:**
   - Persuasion belongs on public landing pages (`/`). Once a user opens an installed tool screen (`Add Song`, `Upload`, `Studio`, `Batch`, `Settings`), strip every slogan, promotional badge, and `01 / 02 / 03` feature-pitch grid (`Any song · Beat-synced · 5 levels`).
   - Delete decorative filler outright and invert stale tests asserting it—never polish or mute filler to preserve a flawed test.
4. **Consequence-first button & confirmation labels:**
   - Every action button names its concrete outcome (`Select Audio File` / `Choose Audio File`, `Generate Chart`, `Export (.zip)`, `Reset Best Scores`, `Delete Song`, `Starts over on Hard`) — never vague `OK`, `Confirm`, `Submit`, or `Yes`.
5. **Silent signifiers over micro-explanations:**
   - Cut any label or caption the surrounding control already communicates (no `"Difficulty"` prefix beside `• Hard Lv 8 ▾`, no `"0.25x steps"` essay under `− 1.0x +`, no `"Positive values delay arrows..."` next to `Calibrate`). If a control needs a paragraph to explain it, simplify the control.
6. **Calm, 3-part error recovery (NN/g):**
   - Every error states: (a) what happened in plain English, (b) that the user's file/library is safe when relevant, and (c) one concrete next action (`Pick a shorter song`, `Switch to Offline`, `Try Again`).
   - Ban raw HTTP status codes (`503`, `429`), exception class names, stack fragments, `"Oops"`, `"Something went wrong"`, and blaming phrasing (`"Invalid input"` → `"Choose an MP3, WAV, OGG, FLAC, or M4A file."`).
7. **One concept = one word across all 4 surfaces (Terminology Dictionary):**

| Canonical player term | Never drift to |
| --------------------- | -------------- |
| `Song` (audio + chart in library) | random mix of `track` / `file` / `asset` |
| `StepMania chart` / `chart` | `simfile`, `.sm payload` |
| `Difficulty` + separate `Lv N` | fused `Hard Lv 8`, `tier`, `rating` |
| `Scroll Speed` (`1.0x`) | `X-Mod`, `playback speed`, `scroll rate` |
| `Audio Sync` (`±N ms`) | `offset`, `latency compensation`, `encoder delay` |
| `Autoplay` | `Watch (Autoplay)`, `bot`, `demo mode` |
| `Export (.zip)` / `Export` | bare `↓`, `Dump`, `Download pack` |
| `We never save your audio.` | `Audio is removed`, `Audio is deleted`, `online` / `stored online`, `processed ephemerally`, `Audio is not kept` |

## 2. User-Facing Documentation (Diátaxis Split)

Apply across `README.md`, `/download`, `/paper`, Microsoft Store listing (`configs/release/ms_store_listing.json`), release notes (`tools/release/`), and in-app `?` walkthroughs:

- **Tutorials / Quickstart (Getting Started):** 3 short sequential steps to the user's first playable song (`01 Generate → 02 Drop into Songs/ → 03 Play`). Never mix architecture theory, training hyperparameters, or license minutiae into the quickstart flow.
- **How-To Guides:** Goal-oriented recipes (`Play exported charts on a dance pad`, `Sync Bluetooth audio`), assuming the user wants to finish one task right now.
- **Reference:** Scannable tables for supported formats, file limits (`25 MB` / `6 min`), and keyboard shortcuts (`Space`, `Esc`, `← D ↓ F ↑ J → K`).
- **Explanation (`/paper`, architecture diagram):** Lead with player-visible outcomes in plain English (`92.5%` beat sync, `0` unplayable glitches); keep formal math, ablations, and dataset tables tucked inside the PDF or secondary sections without internal eval acronyms (`MERT`, `DDCL`, `ITGPT`, `evF1`, `OOD`).
- **Release Notes & Store Copy:** Player-visible highlights first (`### Highlights`), zero commit SHAs, zero internal wave/PR IDs, and honest platform scope (never advertise unavailable platforms or unsigned installers).
