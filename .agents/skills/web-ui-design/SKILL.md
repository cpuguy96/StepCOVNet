---
name: web-ui-design
description: Designs, refines, and audits public web UI/UX for StepCOVNet (`web/`), distilling Don Norman (Design of Everyday Things), Jakob Nielsen's 10 Heuristics, Laws of UX, Refactoring UI, Anthropic's `frontend-design`, Vercel's `web-design-guidelines`, and Teenage Engineering/Ableton/Linear/Stripe/Suno product craft. Use when creating, redesigning, styling, or auditing website pages, layouts, footers, copy, interactive widgets, downloads, or mobile/responsive views. For logos, favicons, and app icons, use `brand-identity-iconography`.
---

# Web UI & UX Design

World-class dark-mode product engineering for `web/`, synthesizing **Don Norman** (*The Design of Everyday Things*), **Jakob Nielsen's 10 Usability Heuristics**, **Laws of UX** (Fitts, Hick, Jakob, Proximity, Prägnanz), ***Refactoring UI*** (Wathan & Schoger), **Vercel `web-design-guidelines`**, and **Teenage Engineering / Ableton / Linear / Stripe / Suno** craft. (For brand marks, favicons, and app icons, open [brand-identity-iconography](../brand-identity-iconography/SKILL.md).)

## 1. Visual Hierarchy, Restraint & Hardware Craft

- **Dark "listening room" palette & strict token hierarchy:** Build on obsidian surfaces (`#06080C`–`#090C12`) with crisp `1px solid` hairline borders, monochrome slate/zinc chrome, electric blue/cyan (`#2563EB` / `#38BDF8`) as the singular primary brand accent, and emerald (`#10B981` / `#34D399`) strictly for positive metric gains (`+9.1 pts`, `0 errors`). Reserve crimson (`#FF3B5C`) exclusively for errors/misses and 4th-note dance arrows—never `blur-2xl` neon blobs or rainbow status icons.
- **No AI-slop chrome:** Skip forced ALL-CAPS eyebrows, repetitive rounded card grids, decorative pills (`"Easiest"`, `"Best"`), gratuitous `→` arrows, middle-dot chains (`A · B · C`), em-dashes (`—`), insider canvas legends (`4th/8th/12th/16th`), and extra on-stage HUD widgets that crowd incoming notes.
- **Typography & spacing before boxes (*Refactoring UI*):** Establish a clear mathematical scale (`>= 12px` micro-labels, `>= 14px` body at `#94A3B8`+ on obsidian, `text-wrap: balance` on display headings, `tabular-nums` on every counter, timer, and chart score). De-emphasize secondary chrome rather than boxing every section.
- **Sticky header vs. slim footer:** Never duplicate sticky-header links in the footer. Keep footers minimal with distinct secondary destinations (`Issues`, `Apache 2.0 License`)—never unconfigured emails, `"Contributors"`, or `"Cookie-less Analytics"`.

## 2. Norman, Nielsen & Laws of UX (Interaction & Honest States)

- **Visibility of system status & symmetric active states (Norman + Nielsen #1/#4):** Active segmented controls must highlight **symmetrically** with unmistakable contrast—never bright electric blue on one active tab (`Play Along`) and near-invisible dark navy (`#161D2E` on `#090C12`) on its active sibling (`Watch`).
- **Zero false affordances (Norman + Nielsen #5):** Never render disabled look-alike controls that invite failed clicks (e.g., a fake dashed upload dropzone with an inert `Choose Audio File` button on a Coming Soon tab). Replace unavailable features with an unmistakable, calm status card pointing directly to working paths (Desktop App, Google Colab, live sample tracks).
- **Recognition over recall & natural mapping (Norman + Nielsen #6):** Pair keyboard/control cues **in-place** (`[← D] [↓ F] [↑ J] [→ K]` directly inside desktop Play Along lanes, `R` inside Restart, `M` inside Mute, `Space` once inside the clickable viewport pill)—never duplicate them in a redundant bar above the widget or across adjacent buttons. Keep mobile touch pads touch-only (`sm:hidden`, `touch-action: none`) so desktop mode switches cause `0px` height jump.
- **Fitts's Law & Gestalt Alignment (Hick + Proximity):** Give every primary and secondary action a clean tactile hit target (`>= 40–44px` on touch). Align secondary platform downloads (`macOS`, `Linux`) edge-to-edge directly beneath the primary OS CTA (`grid-cols-2` matching exact primary button width)—never tiny dangling right-aligned underlined text. Auto-promote the visitor's OS cleanly.
- **Symmetric mode-default vs. explicit user state:** Track explicit user intent separately (`userMutePreference: boolean | null`, written only on Mute/Unmute, `M`, or `Tap for sound`) so `effectiveMuted = userMutePreference ?? (mode === "watch")`—switching `Watch → Play Along → Watch` cleanly re-mutes `Watch` while honoring explicit choices across modes and tracks. Never auto-start `Play Along` on entry or track switches; reset to `0:00` lead-in cleanly on Play Along difficulty switches.
- **Non-blocking in-viewport paused/ready cue:** Never hide paused state solely on a corner button or darken the whole canvas with a modal; anchor one crisp clickable pill inside the viewport (`▶ Start Play Along [Space]` / `▶ Paused [Space]` on desktop, `Tap to play` on mobile) clear of receptors and lane keycaps.
- **Error prevention on dynamic downloads (Nielsen #5/#9):** Never attach an HTML `download="..."` attribute to dynamic API links (`/api/download/[platform]`). Let `200 OK` responses drive downloads via `Content-Disposition: attachment; filename="..."` and negotiate `Accept: text/html` on `503`/`502`/`404` to return a styled dark HTML status page with a link back to `/download` (avoiding opaque browser `"Interrupted"` failures and corrupt `.zip` files).

## 3. Customer-Facing Copy & Research Pages

- **Zero-context newcomer lens:** Lead with tangible user outcomes and explain *how it works* first on `/paper`, anchored by ONE clear flagship performance comparison chart and a sticky scroll-spy sidebar. Ban internal ML/community jargon (`MERT`, `DDCL`, `ITGPT`, `evF1`, `OOD`, `guardrails`, `ablation`, `simfile` → `"StepMania chart"`, `champion`/`fast` presets).
- **Verified numeric metrics only:** Headline stat slots use real paper outcomes (`92.5%` beat sync, `86.3%` timing match, `0` playability errors, `8,184` charts)—never non-numeric words (`"Auto"`) or split bookkeeping (`"424 held-out charts"`).
- **Narrow PII consent & honest states:** Single-field consent (e.g., BibTeX `author`) never permits displaying personal names on headers, footers, or sibling pages. Ban synthetic dates (`December 2026`) and repetitive filler (`5 difficulties`). Verify every external URL resolves.

## 4. Responsive Zero-Clipping & Verification Loop

- **Never silently clip flex children:** Never put `overflow-x-auto` + hidden scrollbars on a `[role="tablist"]` or button group inside a horizontal flex row without `shrink-0` (and `min-w-0` on text siblings, or wrapping/stacking at narrow widths). Page-level `scrollWidth <= innerWidth` alone **misses** internal clipping!
- **Accessibility & zero CLS:** Fixed widths on stateful toggle/copy buttons, WAI-ARIA roving tabindex + arrow-key nav on tablists, `scroll-margin-top`, skip link, `aria-current`/`aria-pressed`/`aria-label`/`aria-live`, `:focus-visible`, safe keyboard handlers (`Space` ignores focused buttons), `color-scheme: dark`, `prefers-reduced-motion`.
- **Mandatory 4-viewport verification before shipping:**
  1. Run `cd web && npm run check && ./node_modules/.bin/tsc --noEmit && npm test && npm run build` (including `web/tests/copy_hygiene.test.ts`).
  2. Inspect `/`, `/paper`, `/download`, `/404` live across **4 viewports (`1280×800`, `1024×800`, `768×800`, `390×844`)** verifying: `0` console/network errors, `0px` CLS, `0px` page overflow, AND **zero internal element clipping** (`child.right <= parent.right` and `el.scrollWidth <= el.clientWidth` on every tablist, tab, button, and nav bar).
