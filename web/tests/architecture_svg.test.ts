import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const REPO_ROOT = path.resolve(process.cwd(), "..");
const ARCH_SVG_PATH = path.join(REPO_ROOT, "resources", "architecture.svg");
const PUBLIC_ARCH_SVG_PATH = path.join(
  process.cwd(),
  "public",
  "paper",
  "architecture.svg",
);
const CHAMPION_PRESET_PATH = path.join(
  REPO_ROOT,
  "configs",
  "generation",
  "champion.json",
);
const FAST_PRESET_PATH = path.join(
  REPO_ROOT,
  "configs",
  "generation",
  "fast.json",
);

function readArchSvg(): string {
  return fs.readFileSync(ARCH_SVG_PATH, "utf-8");
}

function parseViewBox(svg: string): [number, number, number, number] {
  const m = svg.match(/\bviewBox=["']([^"']+)["']/);
  expect(m, "architecture.svg must declare an explicit viewBox").not.toBeNull();
  const nums = m![1]
    .trim()
    .split(/[\s,]+/)
    .map((n) => Number.parseFloat(n));
  expect(nums).toHaveLength(4);
  for (const n of nums) {
    expect(Number.isFinite(n)).toBe(true);
  }
  return nums as [number, number, number, number];
}

/** Depth-aware extractor for `<g id="...">...</g>` so nested `<g>` never truncates early. */
function extractGroupById(svg: string, groupId: string): string | null {
  const openRe = new RegExp(`<g\\b[^>]*\\bid=["']${groupId}["'][^>]*>`);
  const startMatch = openRe.exec(svg);
  if (!startMatch) return null;

  const startIdx = startMatch.index;
  const tagRe = /<\/?g\b[^>]*>/g;
  tagRe.lastIndex = startIdx;
  let depth = 0;
  let m: RegExpExecArray | null;
  while ((m = tagRe.exec(svg)) !== null) {
    const token = m[0];
    if (token.startsWith("</g")) {
      depth -= 1;
      if (depth === 0) {
        return svg.slice(startIdx, m.index + token.length);
      }
    } else if (!token.endsWith("/>")) {
      depth += 1;
    }
  }
  return null;
}

/** Verify full XML tag balancing (not just `<g>`) and no unescaped raw `&` in element text. */
function assertBalancedXmlTags(svg: string): void {
  const cleaned = svg
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<\?[\s\S]*?\?>/g, "")
    .replace(/<style\b[^>]*>[\s\S]*?<\/style>/g, "<style></style>");

  // No unescaped bare ampersands outside valid XML entities
  expect(cleaned).not.toMatch(/&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)/);

  const stack: string[] = [];
  const tagRe = /<(\/?)([A-Za-z_][\w:.-]*)\b([^>]*)>/g;
  let m: RegExpExecArray | null;
  while ((m = tagRe.exec(cleaned)) !== null) {
    const isClose = m[1] === "/";
    const tag = m[2];
    const rest = m[3];
    const isSelfClose = rest.trimEnd().endsWith("/");
    if (isClose) {
      const top = stack.pop();
      expect(top, `Unexpected closing </${tag}> (stack top: ${top})`).toBe(tag);
    } else if (!isSelfClose) {
      stack.push(tag);
    }
  }
  expect(stack, `Unclosed XML tags: ${stack.join(", ")}`).toHaveLength(0);
}

function extractTextElements(
  svg: string,
): Array<{ attrs: string; content: string; fontSize: number }> {
  const results: Array<{ attrs: string; content: string; fontSize: number }> =
    [];
  const re = /<text\b([^>]*)>([\s\S]*?)<\/text>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(svg)) !== null) {
    const attrs = m[1];
    const inner = m[2];
    const content = inner.replace(/<[^>]+>/g, "").trim();
    const fsMatch = attrs.match(/\bfont-size=["']([0-9.]+)["']/);
    expect(
      fsMatch,
      `Every <text> element must declare explicit numeric font-size: ${m[0]}`,
    ).not.toBeNull();
    results.push({
      attrs,
      content,
      fontSize: Number.parseFloat(fsMatch![1]),
    });

    const tspanRe = /<tspan\b([^>]*)>([\s\S]*?)<\/tspan>/g;
    let tm: RegExpExecArray | null;
    while ((tm = tspanRe.exec(inner)) !== null) {
      const tFs = tm[1].match(/\bfont-size=["']([0-9.]+)["']/);
      if (tFs) {
        results.push({
          attrs: tm[1],
          content: tm[2].replace(/<[^>]+>/g, "").trim(),
          fontSize: Number.parseFloat(tFs[1]),
        });
      }
    }
  }
  return results;
}

type HueRole = "neutral" | "cool" | "emerald" | "crimson" | "off-palette";

function normalizeHex6(raw: string): string | null {
  const upper = raw.toUpperCase();
  if (upper.length === 6) return `#${upper}`;
  if (upper.length === 8) return `#${upper.slice(0, 6)}`;
  if (upper.length === 3 || upper.length === 4) {
    return `#${upper[0]}${upper[0]}${upper[1]}${upper[1]}${upper[2]}${upper[2]}`;
  }
  return null;
}

/** Classify a 6-digit hex color into StepCOVNet's strict functional diagram roles. */
function classifyDiagramHex(hex6: string): HueRole {
  const r = Number.parseInt(hex6.slice(1, 3), 16) / 255;
  const g = Number.parseInt(hex6.slice(3, 5), 16) / 255;
  const b = Number.parseInt(hex6.slice(5, 7), 16) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const delta = max - min;

  // True neutral obsidian / slate / silver / white chrome (strict low-chroma gate)
  const sat = max === 0 ? 0 : delta / max;
  if (delta < 0.04 || (sat < 0.16 && delta < 0.08)) return "neutral";

  let hue = 0;
  if (delta > 0) {
    if (max === r) hue = 60 * (((g - b) / delta) % 6);
    else if (max === g) hue = 60 * ((b - r) / delta + 2);
    else hue = 60 * ((r - g) / delta + 4);
  }
  if (hue < 0) hue += 360;

  // Role 1 & 2: Sky Cyan (Perception/Bus) & Soft Indigo (Choreography Flow) + cool slate tints (190°–252°)
  if (hue >= 190 && hue <= 252) return "cool";

  // Role 3: Verified-output emerald family (145°–188° covers dark teal-emerald card tint #102124 & #34D399/#10B981)
  if (hue >= 145 && hue <= 188) return "emerald";

  // Brand crimson family (335°–360° or 0°–10°), strictly scoped to #brand-mark & #stage-07-4th-arrows
  if (hue >= 335 || hue <= 10) return "crimson";

  return "off-palette";
}

function collectHexes(fragment: string): string[] {
  const found: string[] = [];
  for (const match of fragment.matchAll(/#([0-9a-fA-F]{3,8})\b/g)) {
    const hex6 = normalizeHex6(match[1]);
    if (hex6) found.push(hex6);
  }
  return found;
}

function collectUrlRefs(fragment: string): string[] {
  const refs: string[] = [];
  const urlRe = /url\(\s*['"]?#([^)'"\s]+)['"]?\s*\)/g;
  let m: RegExpExecArray | null;
  while ((m = urlRe.exec(fragment)) !== null) {
    refs.push(m[1]);
  }
  return refs;
}

function parseDefsRoles(svg: string): Map<string, Set<HueRole>> {
  const rolesById = new Map<string, Set<HueRole>>();
  const defsMatch = svg.match(/<defs\b[^>]*>([\s\S]*?)<\/defs>/);
  if (!defsMatch) return rolesById;
  const defBlockRe = /<([A-Za-z_][\w:.-]*)\b([^>]*\bid=["']([^"']+)["'][^>]*)>([\s\S]*?)<\/\1>/g;
  let m: RegExpExecArray | null;
  while ((m = defBlockRe.exec(defsMatch[1])) !== null) {
    const id = m[3];
    const body = m[2] + m[4];
    const roles = new Set<HueRole>();
    for (const hex6 of collectHexes(body)) {
      roles.add(classifyDiagramHex(hex6));
    }
    rolesById.set(id, roles);
  }
  return rolesById;
}

function hasRoleToken(
  fragment: string,
  role: HueRole,
  defsRoles: Map<string, Set<HueRole>>,
): string | null {
  for (const hex6 of collectHexes(fragment)) {
    if (classifyDiagramHex(hex6) === role) return hex6;
  }
  for (const refId of collectUrlRefs(fragment)) {
    if (defsRoles.get(refId)?.has(role)) return `url(#${refId})`;
  }
  return null;
}

function findDistillationOverclaim(text: string): string | null {
  const directRe =
    /\b(?:single-pass\s+champion|single\s+take\s*\([^)]*distill(?:ed|s|ing)?|all\s+(?:3|three)\b[^\n|.;·]*distill(?:ed|s|ing)?|(?:3|three)\s+(?:choreography\s+)?models[^\n|.;·]*\ball\s+distill(?:ed|s|ing)?|(?:3|three)\s+distilled\s+(?:choreography\s+)?models|distill(?:ed|s|ing)?\s+(?:all|every|full|entire|best-of-\d+|verifier|planner)|(?:best-of-\d+|verifier)(?:\s+\w+){0,2}\s+(?:is\s+|are\s+)?distilled)\b/i;
  const directMatch = text.match(directRe);
  if (directMatch) return directMatch[0];
  for (const clause of text.split(/[.;|\n·]+/)) {
    if (!/\bdistill(?:ed|s|ing)?\b/i.test(clause)) continue;
    if (
      /\b(?:stage\s*)?2a\b/i.test(clause) &&
      !/\b(?:solo|unshared|not\s+distill(?:ed|s|ing)?|alongside\s+a\s+solo)\b/i.test(clause)
    ) {
      return clause.trim();
    }
  }
  return null;
}

describe("Architecture diagram SVG craft & hygiene (resources/architecture.svg)", () => {
  it("is structurally well-formed XML with unique IDs and resolved defs/ARIA references", () => {
    const svg = readArchSvg();
    expect(svg.trimStart().startsWith("<svg")).toBe(true);
    expect(svg.trimEnd().endsWith("</svg>")).toBe(true);
    assertBalancedXmlTags(svg);
    expect(svg).toMatch(/<title\b[^>]*>[^<]+<\/title>/);
    expect(svg).toMatch(/<desc\b[^>]*>[^<]+<\/desc>/);

    const ids = new Set<string>();
    const idRe = /\bid=["']([^"']+)["']/g;
    let m: RegExpExecArray | null;
    while ((m = idRe.exec(svg)) !== null) {
      expect(ids.has(m[1]), `Duplicate SVG id="${m[1]}"`).toBe(false);
      ids.add(m[1]);
    }
    expect(ids.size).toBeGreaterThanOrEqual(12);

    // Every url(#...) reference (including quoted/spaced variants) must resolve to an id inside <defs>
    const defsMatch = svg.match(/<defs\b[^>]*>([\s\S]*?)<\/defs>/);
    expect(defsMatch, "architecture.svg must declare <defs>").not.toBeNull();
    const defIds = new Set(
      Array.from(defsMatch![1].matchAll(/\bid=["']([^"']+)["']/g)).map(
        (match) => match[1],
      ),
    );
    for (const refId of collectUrlRefs(svg)) {
      expect(
        defIds.has(refId),
        `Unresolved or non-<defs> SVG reference url(#${refId})`,
      ).toBe(true);
    }

    // Root <svg> tag (allowing optional leading whitespace/prolog) must declare valid aria-labelledby
    const rootTagMatch = svg.match(/<svg\b[^>]*>/);
    expect(rootTagMatch).not.toBeNull();
    const ariaMatch = rootTagMatch![0].match(
      /\baria-labelledby=["']([^"']+)["']/,
    );
    expect(ariaMatch, "Root <svg> must declare aria-labelledby").not.toBeNull();
    for (const refId of ariaMatch![1].trim().split(/\s+/)) {
      expect(ids.has(refId), `Unresolved aria-labelledby id="${refId}"`).toBe(
        true,
      );
    }
  });

  it("keeps a compact viewBox and legible effective font sizes at 880px README width", () => {
    const svg = readArchSvg();
    const [, , vbW, vbH] = parseViewBox(svg);
    expect(vbW).toBeLessThanOrEqual(1200);
    expect(vbW).toBeGreaterThanOrEqual(900);
    expect(vbH).toBeGreaterThan(0);

    // Ensure no scaled <g> wraps any <text> element (preventing silent font shrinkage below 9px)
    const scaledGroups = svg.matchAll(/<g\b[^>]*transform=["'][^"']*scale\([^)]*\)[^"']*["'][^>]*>([\s\S]*?)<\/g>/g);
    for (const match of scaledGroups) {
      expect(
        match[1],
        "Scaled <g> transform must not wrap <text> elements",
      ).not.toMatch(/<text\b/i);
    }

    // Ban NBSP (\u00a0) inside SVG (librsvg crushes NBSP inside <tspan> middots to ~1px at 880px)
    expect(
      svg,
      "Avoid NBSP (\\u00a0) in architecture.svg; use explicit dx offsets on <tspan> or separate positioned <text> elements",
    ).not.toMatch(/\u00a0|&#160;|&#x0*a0;/i);
    for (const m of svg.matchAll(
      /<tspan\b([^>]*)>\s*·\s*<\/tspan>(?:<tspan\b([^>]*)>)?/g,
    )) {
      const dxMatch = m[1].match(/\bdx=["']([0-9.]+)["']/);
      expect(
        dxMatch && Number.parseFloat(dxMatch[1]) >= 5,
        `Middot <tspan> must declare explicit dx >= 5 to prevent librsvg spacing collapse: ${m[0]}`,
      ).toBe(true);
      if (m[2] !== undefined) {
        const nextDx = m[2].match(/\bdx=["']([0-9.]+)["']/);
        expect(
          nextDx && Number.parseFloat(nextDx[1]) >= 5,
          `Following <tspan> after middot must declare explicit dx >= 5: ${m[0]}`,
        ).toBe(true);
      }
    }

    const texts = extractTextElements(svg);
    expect(texts.length).toBeGreaterThanOrEqual(20);

    for (const { fontSize, content } of texts) {
      expect(
        fontSize,
        `SVG text "${content}" uses font-size=${fontSize} (< 12px floor)`,
      ).toBeGreaterThanOrEqual(12);
      const effectiveAt880 = fontSize * (880 / vbW);
      expect(
        effectiveAt880,
        `SVG text "${content}" renders at ${effectiveAt880.toFixed(2)}px at 880px width (< 9px floor)`,
      ).toBeGreaterThanOrEqual(9.0);
    }

    // Every stage-* group must have a bold sans card title >= 17px
    const stageIds = Array.from(
      svg.matchAll(/\bid=["'](stage-\d+-(?!4th-arrows)[^"']+)["']/g),
    ).map((match) => match[1]);
    expect(stageIds).toHaveLength(7);
    for (const stageId of stageIds) {
      const block = extractGroupById(svg, stageId);
      expect(block, `Could not extract balanced group ${stageId}`).not.toBeNull();
      const stageTexts = extractTextElements(block!);
      const titleCandidates = stageTexts.filter(
        (item) =>
          /\bfont-weight=["'](?:700|800|bold)["']/.test(item.attrs) &&
          /\bclass=["'][^"']*\bsans\b[^"']*["']/.test(item.attrs),
      );
      expect(
        titleCandidates.length,
        `Stage group ${stageId} must contain a bold sans card title`,
      ).toBeGreaterThanOrEqual(1);
      expect(
        titleCandidates[0].fontSize,
        `Stage title "${titleCandidates[0].content}" in ${stageId} must be >= 17px`,
      ).toBeGreaterThanOrEqual(17);
    }
  });

  it("enforces strict 3-role functional palette (Cyan / Indigo / Emerald) with crimson scoped solely to #brand-mark & #stage-07-4th-arrows", () => {
    const svg = readArchSvg();
    const defsRoles = parseDefsRoles(svg);

    for (const hex6 of collectHexes(svg)) {
      expect(
        classifyDiagramHex(hex6),
        `Off-palette accent ${hex6} found in resources/architecture.svg; restrict to neutral obsidian/slate, Cyan/Indigo, scoped Emerald, and scoped Crimson.`,
      ).not.toBe("off-palette");
    }

    // Ban rgb()/hsl() and named rainbow colors across fill, stroke, stop-color, flood-color, and inline style
    expect(svg).not.toMatch(/\b(?:rgba?|hsla?)\s*\(/i);
    expect(svg).not.toMatch(
      /\b(?:fill|stroke|stop-color|flood-color)\s*(?:=\s*["']|:\s*)(?:red|crimson|coral|tomato|maroon|orange|amber|gold|yellow|olive|brown|green|lime|emerald|purple|violet|magenta|fuchsia|pink)\b/i,
    );

    const bodyWithoutDefs = svg.replace(/<defs\b[^>]*>[\s\S]*?<\/defs>/, "");

    // Crimson (any crimson hex OR url(#...) resolving to crimson in <defs>) is allowed ONLY inside #brand-mark and #stage-07-4th-arrows
    let outsideCrimsonZones = bodyWithoutDefs;
    for (const allowedId of ["brand-mark", "stage-07-4th-arrows"]) {
      const block = extractGroupById(outsideCrimsonZones, allowedId);
      expect(block, `Expected #${allowedId} group`).not.toBeNull();
      outsideCrimsonZones = outsideCrimsonZones.replace(block!, "");
    }
    const leakedCrimson = hasRoleToken(outsideCrimsonZones, "crimson", defsRoles);
    expect(
      leakedCrimson,
      `Crimson token ${leakedCrimson} leaked outside #brand-mark and #stage-07-4th-arrows`,
    ).toBeNull();

    // Inside #stage-07-4th-arrows, only <g> and <path> dance-arrow glyphs may appear (never text/rect/line/circle/polygon)
    const stage7Arrows = extractGroupById(svg, "stage-07-4th-arrows");
    expect(stage7Arrows).not.toBeNull();
    expect(stage7Arrows!).not.toMatch(
      /<(?:text|tspan|line|rect|circle|polygon|polyline|ellipse)\b/i,
    );

    // Emerald (any emerald/teal hex OR url(#...) resolving to emerald in <defs>) is allowed ONLY inside #stage-07-verify-export and #footer-presets
    let outsideEmeraldZones = bodyWithoutDefs;
    for (const allowedId of ["stage-07-verify-export", "footer-presets"]) {
      const block = extractGroupById(outsideEmeraldZones, allowedId);
      expect(block, `Expected #${allowedId} group`).not.toBeNull();
      outsideEmeraldZones = outsideEmeraldZones.replace(block!, "");
    }
    const leakedEmerald = hasRoleToken(outsideEmeraldZones, "emerald", defsRoles);
    expect(
      leakedEmerald,
      `Emerald token ${leakedEmerald} leaked outside #stage-07-verify-export and #footer-presets`,
    ).toBeNull();

    // Ban misleading colored difficulty legend dots in lane headers
    expect(svg).not.toMatch(/Difficulties:/i);
    const laneFrames = extractGroupById(svg, "lane-frames");
    expect(laneFrames, "Expected #lane-frames group").not.toBeNull();
    expect(
      laneFrames!,
      "Lane headers must not render colored status/difficulty dots that read as a false legend",
    ).not.toMatch(/<circle\b/i);
  });

  it("omits volatile benchmark scores, eval checklists, tuning hyperparameters, and offline-only Viterbi overclaims", () => {
    const svg = readArchSvg();
    const visibleText = extractTextElements(svg)
      .map((t) => t.content)
      .join(" | ");

    const forbiddenMetrics: Array<[string, RegExp]> = [
      ["benchmark percentage", /\b\d+(?:\.\d+)?%/],
      ["threshold/sampling hyperparameter", /\b(?:tau|τ|thr|top_p|temp)\s*=|\b0\.505\b/i],
      ["empirical ms offset", /-?\d+\s*ms\b/i],
      ["parameter count", /\b\d+(?:\.\d+)?M\b/],
      ["eval guardrail count", /\b\d+\/\d+\s*(?:Pass|Checks|guardrails?)/i],
      [
        "violation/collision/error counter",
        /\b(?:\d+\s+(?:Violations?|Collisions?|Playability\s+Errors?|errors?)|Viol=\d+|SMCol=\d+)\b/i,
      ],
      ["hardware latency", /\bs\/(?:song|chart|ch)\b/i],
      ["internal eval jargon", /\b(?:AllPAD|Blind\s+OOD|evF1|s1jit|Arm\s+K|HoldAct)\b/i],
      ["offline-only Viterbi claim in live pipeline", /\bViterbi\b/i],
    ];

    for (const [label, re] of forbiddenMetrics) {
      expect(
        visibleText,
        `Architecture diagram should stay structural/accurate and omit ${label} (matched ${re})`,
      ).not.toMatch(re);
    }

    // Factual placement: Motif retrieval belongs in Stage 2B, not Tier 1 Feature Stack
    const stage3 = extractGroupById(svg, "stage-03-feature-stack");
    expect(stage3).not.toBeNull();
    expect(stage3!).not.toMatch(/\bMotif\b/i);
  });

  it("is self-contained with explicit edge-group data-contract labels and matches preset configs", () => {
    const svg = readArchSvg();

    // Every major stage-to-stage handoff must be explicitly labeled inside #flow-edges / #shared-feature-bus (never masked by card copy)
    const flowEdges = extractGroupById(svg, "flow-edges");
    const sharedBus = extractGroupById(svg, "shared-feature-bus");
    expect(flowEdges, "Expected #flow-edges group").not.toBeNull();
    expect(sharedBus, "Expected #shared-feature-bus group").not.toBeNull();

    const edgeText = extractTextElements(flowEdges!)
      .map((t) => t.content)
      .join(" | ");
    const busText = extractTextElements(sharedBus!)
      .map((t) => t.content)
      .join(" | ");

    for (const contract of [
      "Audio",
      "+ Beats",
      "Step Times",
      "+ Sustain",
      "Note-Kind Priors (Tap · Jump · Hold)",
      "N Candidate",
      "Charts",
    ]) {
      expect(
        edgeText,
        `Missing explicit edge label "${contract}" inside #flow-edges`,
      ).toContain(contract);
    }
    for (const contract of [
      "Shared 48-Frame/Beat Audio Features",
      "Audio · Beats · Art",
    ]) {
      expect(
        busText,
        `Missing explicit bus/bypass label "${contract}" inside #shared-feature-bus`,
      ).toContain(contract);
    }

    // Stage 2A explains full-song lookahead + explicit Free/Hold states + bidirectional soft priors
    const stage5 = extractGroupById(svg, "stage-05-planner");
    expect(stage5).not.toBeNull();
    const stage5Text = extractTextElements(stage5!)
      .map((t) => t.content)
      .join(" | ");
    expect(stage5Text).toMatch(/Looks ahead/i);
    expect(stage5Text).toContain("Free");
    expect(stage5Text).toContain("Hold");
    expect(stage5Text).toMatch(/soft priors/i);

    // Stage 07 uses plain Verifier badge (not unexplained "Stage B") and clean playable pack copy
    const stage7 = extractGroupById(svg, "stage-07-verify-export");
    expect(stage7).not.toBeNull();
    const stage7Text = extractTextElements(stage7!)
      .map((t) => t.content)
      .join(" | ");
    expect(stage7Text).toContain("Verifier");
    expect(stage7Text).toContain("Playable .sm song folder");
    expect(stage7Text).not.toMatch(/\bStage\s+B\b/i);

    // Stage 03 matches 48 ticks/beat grid
    const stage3 = extractGroupById(svg, "stage-03-feature-stack");
    expect(stage3).not.toBeNull();
    expect(
      extractTextElements(stage3!)
        .map((t) => t.content)
        .join(" | "),
    ).toContain("48 / beat");

    // Full config parity on footer presets (zero-math total choreography model counts from champion.json and fast.json)
    const champion = JSON.parse(fs.readFileSync(CHAMPION_PRESET_PATH, "utf-8"));
    const fast = JSON.parse(fs.readFileSync(FAST_PRESET_PATH, "utf-8"));
    const champTotal =
      champion.stage1.models.length +
      (champion.stage2.decoding.selection_kind_planner_path ? 1 : 0) +
      champion.stage2.models.length +
      (champion.stage2.meta_stacker_path ? 1 : 0);
    const fastTotal =
      fast.stage1.models.length +
      (fast.stage2.decoding.selection_kind_planner_path ? 1 : 0) +
      fast.stage2.models.length +
      (fast.stage2.meta_stacker_path ? 1 : 0);

    expect(champion.stage1.models.length).toBeGreaterThan(1);
    expect(champion.stage2.models.length).toBeGreaterThan(1);
    expect(Boolean(champion.stage2.decoding.selection_kind_planner_path)).toBe(true);
    expect(Boolean(champion.stage2.meta_stacker_path)).toBe(true);
    expect(fast.stage1.models.length).toBe(1);
    expect(fast.stage2.models.length).toBe(1);
    expect(Boolean(fast.stage2.decoding.selection_kind_planner_path)).toBe(true);
    expect(fast.stage2.meta_stacker_path ?? null).toBeNull();
    expect(fast.stage2.decoding.selection_best_of_n).toBe(1);

    // Config-backed Champion -> Fast KD-student lineage (Stage 1 shared & KD-trained; Stage 2B KD-trained; Stage 2A solo/unshared)
    const sha64Re = /^[0-9a-f]{64}$/i;
    const fastS1 = fast.stage1.models[0];
    const fastS2 = fast.stage2.models[0];
    expect(fastS1.sha256).toMatch(sha64Re);
    expect(fastS2.sha256).toMatch(sha64Re);
    expect(fast.stage2.kind_planner_sha256).toMatch(sha64Re);
    expect(champion.stage2.kind_planner_sha256).toMatch(sha64Re);

    expect(
      champion.stage1.models.some(
        (m: { path: string; sha256: string }) =>
          m.path === fastS1.path && m.sha256 === fastS1.sha256,
      ),
      "fast.json Stage 1 model must match a Champion Stage 1 checkpoint by path & sha256",
    ).toBe(true);
    const fastS2SharedWithChamp = champion.stage2.models.some(
      (m: { path: string; sha256: string }) =>
        m.path === fastS2.path && m.sha256 === fastS2.sha256,
    );

    const fastS1TrainCfg = JSON.parse(
      fs.readFileSync(
        path.join(
          REPO_ROOT,
          "configs",
          "stage1",
          `${path.basename(path.dirname(fastS1.path))}.json`,
        ),
        "utf-8",
      ),
    );
    expect(fastS1TrainCfg.run?.kd_teacher_probs_path).toBeTruthy();
    expect(fastS1TrainCfg.run?.kd_loss_weight).toBeGreaterThan(0);

    const fastS2TrainCfg = JSON.parse(
      fs.readFileSync(
        path.join(
          REPO_ROOT,
          "configs",
          "stage2",
          `${path.basename(path.dirname(fastS2.path))}.json`,
        ),
        "utf-8",
      ),
    );
    expect(fastS2TrainCfg.run?.kd_teacher_logits_path).toBeTruthy();
    expect(fastS2TrainCfg.run?.kd_kl_weight).toBeGreaterThan(0);

    expect(fast.stage2.decoding.selection_kind_planner_path).not.toBe(
      champion.stage2.decoding.selection_kind_planner_path,
    );
    expect(fast.stage2.kind_planner_sha256).not.toBe(
      champion.stage2.kind_planner_sha256,
    );

    // Directed Champion --(Distilled: Stage 1 & 2B)--> Fast footer structure & anti-overclaim guards
    const footer = extractGroupById(svg, "footer-presets");
    const presetChamp = extractGroupById(svg, "preset-champion");
    const presetBridge = extractGroupById(svg, "preset-distill-bridge");
    const presetFast = extractGroupById(svg, "preset-fast");
    expect(footer).not.toBeNull();
    expect(presetChamp, "Expected #preset-champion group").not.toBeNull();
    expect(presetBridge, "Expected #preset-distill-bridge group").not.toBeNull();
    expect(presetFast, "Expected #preset-fast group").not.toBeNull();

    // Order-independent horizontal gutter-bounded emerald arrow check inside #preset-distill-bridge
    const bridgeLineMatch = presetBridge!.match(/<line\b([^>]*)\/>/);
    expect(
      bridgeLineMatch,
      "#preset-distill-bridge must contain a horizontal arrow <line>",
    ).not.toBeNull();
    const lineAttrs = bridgeLineMatch![1];
    const getAttrNum = (attrs: string, name: string): number => {
      const m = attrs.match(new RegExp(`\\b${name}=["']([0-9.]+)["']`));
      expect(m, `Missing numeric attribute ${name} on bridge line`).not.toBeNull();
      return Number.parseFloat(m![1]);
    };
    const bx1 = getAttrNum(lineAttrs, "x1");
    const bx2 = getAttrNum(lineAttrs, "x2");
    const by1 = getAttrNum(lineAttrs, "y1");
    const by2 = getAttrNum(lineAttrs, "y2");
    expect(by1).toBe(by2);
    expect(bx1).toBeGreaterThanOrEqual(544);
    expect(bx2).toBeLessThanOrEqual(656);
    expect(bx1).toBeLessThan(bx2);
    expect(lineAttrs).toMatch(
      /\bmarker-end=["']url\(\s*['"]?#arr-emerald(?:-sm)?['"]?\s*\)["']/,
    );
    for (const item of extractTextElements(presetBridge!)) {
      const tx = getAttrNum(item.attrs, "x");
      expect(tx).toBeGreaterThanOrEqual(544);
      expect(tx).toBeLessThanOrEqual(656);
    }

    const champText = extractTextElements(presetChamp!)
      .map((t) => t.content)
      .join(" | ");
    const bridgeText = extractTextElements(presetBridge!)
      .map((t) => t.content)
      .join(" | ");
    const fastText = extractTextElements(presetFast!)
      .map((t) => t.content)
      .join(" | ");

    expect(champText).toContain(`${champTotal} choreography models`);
    expect(champText).toContain(
      `Best-of-${champion.stage2.decoding.selection_best_of_n}`,
    );
    expect(champText).toContain("Stage 1 &amp; 2B ensembles");
    expect(champText).toContain("MetaStacker");
    expect(bridgeText).toContain("Distilled");
    expect(bridgeText).toContain("Stage 1 &amp; 2B");
    expect(fastText).toContain(`${fastTotal} choreography models`);
    expect(fastText).toContain("Single take");
    expect(fastText).toMatch(/Ensemble-distilled Stage 1 &amp; 2B/i);
    if (!fastS2SharedWithChamp) {
      expect(fastText).not.toMatch(
        /Shared ensemble-distilled Stage 1 &amp; 2B/i,
      );
    }
    expect(fastText).toContain("Solo Stage 2A");

    // Anti-overclaim guards across the entire SVG + <desc>: never claim all 3 models, Stage 2A, or Best-of-8 are distilled
    const allText = extractTextElements(svg)
      .map((t) => t.content)
      .join(" | ");
    const descMatch = svg.match(/<desc\b[^>]*>([\s\S]*?)<\/desc>/);
    const fullTextAndDesc = `${allText} | ${descMatch ? descMatch[1] : ""}`;
    expect(findDistillationOverclaim(fullTextAndDesc)).toBeNull();
  });

  it("stays byte-identical with web/public/paper/architecture.svg after asset sync", () => {
    expect(fs.existsSync(PUBLIC_ARCH_SVG_PATH)).toBe(true);
    expect(fs.readFileSync(PUBLIC_ARCH_SVG_PATH, "utf-8")).toBe(readArchSvg());
  });

  it("syncs all F1-F7 paper figure PNGs and paper.pdf byte-identically into web/public", () => {
    const srcFiguresDir = path.join(REPO_ROOT, "paper", "figures");
    const publicPaperDir = path.join(process.cwd(), "public", "paper");
    const expectedPngs = fs
      .readdirSync(srcFiguresDir)
      .filter((name) => /^F\d+_.*\.png$/.test(name))
      .sort();
    expect(expectedPngs.length).toBeGreaterThanOrEqual(7);

    const actualPngs = fs
      .readdirSync(publicPaperDir)
      .filter((name) => /^F\d+_.*\.png$/.test(name))
      .sort();
    expect(
      actualPngs,
      "web/public/paper/ PNG list must match paper/figures/ with no missing or stale figures",
    ).toEqual(expectedPngs);

    for (const name of expectedPngs) {
      const srcBytes = fs.readFileSync(path.join(srcFiguresDir, name));
      const dstBytes = fs.readFileSync(path.join(publicPaperDir, name));
      expect(
        Buffer.compare(dstBytes, srcBytes),
        `web/public/paper/${name} drifted from paper/figures/${name}`,
      ).toBe(0);
    }

    const paperAstro = fs.readFileSync(
      path.join(process.cwd(), "src", "pages", "paper.astro"),
      "utf-8",
    );
    const astroPngs = Array.from(
      paperAstro.matchAll(/src:\s*"\/paper\/(F\d+_[^"]+\.png)"/g),
      (m) => m[1],
    ).sort();
    expect(astroPngs).toEqual(expectedPngs);

    const publicPdfPath = path.join(process.cwd(), "public", "paper.pdf");
    const mainPublicPdf = path.join(REPO_ROOT, "paper", "main_public.pdf");
    const mainPdf = path.join(REPO_ROOT, "paper", "main.pdf");
    const expectedPdfSrc = fs.existsSync(mainPublicPdf) ? mainPublicPdf : mainPdf;
    expect(fs.existsSync(expectedPdfSrc)).toBe(true);
    expect(fs.existsSync(publicPdfPath)).toBe(true);
    expect(
      Buffer.compare(
        fs.readFileSync(publicPdfPath),
        fs.readFileSync(expectedPdfSrc),
      ),
      "web/public/paper.pdf drifted from paper/main*.pdf",
    ).toBe(0);
  });

  it("keeps README.md architecture prose and preset summaries in sync with resources/architecture.svg and configs", () => {
    const readme = fs.readFileSync(path.join(REPO_ROOT, "README.md"), "utf-8");
    const champion = JSON.parse(fs.readFileSync(CHAMPION_PRESET_PATH, "utf-8"));
    const fast = JSON.parse(fs.readFileSync(FAST_PRESET_PATH, "utf-8"));
    const champTotal =
      champion.stage1.models.length +
      (champion.stage2.decoding.selection_kind_planner_path ? 1 : 0) +
      champion.stage2.models.length +
      (champion.stage2.meta_stacker_path ? 1 : 0);
    const fastTotal =
      fast.stage1.models.length +
      (fast.stage2.decoding.selection_kind_planner_path ? 1 : 0) +
      fast.stage2.models.length +
      (fast.stage2.meta_stacker_path ? 1 : 0);
    const champBon = champion.stage2.decoding.selection_best_of_n;

    expect(readme).toContain("resources/architecture.svg");
    expect(readme).not.toMatch(/Two-stage PyTorch stack/i);
    expect(readme).toContain("Two-tier PyTorch stack");
    expect(readme).toContain("Stage 2A");
    expect(readme).toContain(`Best-of-${champBon}`);
    expect(readme).toContain(`${champTotal} choreography models`);
    expect(readme).toContain(`${fastTotal} choreography models`);
    expect(readme).toMatch(/ensemble-distilled Stage 1 & 2B/i);
    expect(readme).toMatch(/solo Stage 2A/i);
    expect(readme).toMatch(/Single take/i);
    const fastS2 = fast.stage2.models[0];
    const fastS2Shared = champion.stage2.models.some(
      (m: { path: string; sha256: string }) =>
        m.path === fastS2.path && m.sha256 === fastS2.sha256,
    );
    if (!fastS2Shared) {
      expect(readme).not.toMatch(/shared ensemble-distilled Stage 1 & 2B/i);
    }
    expect(findDistillationOverclaim(readme)).toBeNull();
  });
});
