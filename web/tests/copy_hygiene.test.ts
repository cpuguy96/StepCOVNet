import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const WEB_SRC = path.resolve(process.cwd(), "src");

function collectSourceFiles(
  dir: string,
  relBase: string,
): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    const rel = path.join(relBase, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(full, rel));
    } else if (/\.(astro|tsx|ts)$/.test(entry.name)) {
      results.push({
        relPath: rel,
        content: fs.readFileSync(full, "utf-8"),
      });
    }
  }
  return results;
}

function readUserFacingFiles(): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  for (const sub of ["pages", "components", "layouts", "data"]) {
    results.push(
      ...collectSourceFiles(path.join(WEB_SRC, sub), path.join("src", sub)),
    );
  }
  return results;
}

function stripCodeComments(source: string): string {
  return source
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

describe("Customer-facing website copy hygiene", () => {
  it("contains no internal ML evaluation jargon in user-facing UI files", () => {
    const forbiddenPatterns: Array<[string, RegExp]> = [
      ["AllPAD", /\bAllPAD\b/i],
      ["Blind OOD", /\bBlind\s+OOD\b/i],
      ["evF1", /\bevF1\b/i],
      ["Δshuf", /Δ\s*shuf/i],
      ["Arm K", /\bArm\s+K\b/],
      ["s1jit", /\bs1jit\d*/i],
      ["Klein-4", /\bKlein-4\b/i],
      ["MERT lift", /\bMERT\b/],
      ["DDCL", /\bDDCL\b/],
      ["ITGPT", /\bITGPT\b/],
      ["guardrails", /\bguardrails?\b/i],
      ["ablation", /\bablation\b/i],
    ];

    const files = readUserFacingFiles();
    for (const { relPath, content } of files) {
      // Allow verbatim paper title inside the formal BibTeX citation block on /paper
      const withoutBibtex =
        relPath === path.join("src", "pages", "paper.astro")
          ? content.replace(/const bibtex = `[\s\S]*?`;/, "")
          : content;
      const cleaned = stripCodeComments(withoutBibtex);
      for (const [label, re] of forbiddenPatterns) {
        expect(
          cleaned,
          `Internal ML eval jargon "${label}" leaked into ${relPath}`,
        ).not.toMatch(re);
      }
    }
  });

  it("contains no boilerplate footer clutter or non-numeric stat placeholders", () => {
    const files = readUserFacingFiles();
    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      expect(cleaned, `Footer boilerplate leaked into ${relPath}`).not.toMatch(
        /StepCOVNet Contributors/i,
      );
      expect(
        cleaned,
        `Analytics boilerplate leaked into ${relPath}`,
      ).not.toMatch(/Cookie-less Analytics/i);
    }

    const benchmarkSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "BenchmarkCharts.tsx"),
      "utf-8",
    );
    expect(
      benchmarkSrc,
      "BenchmarkCharts stat column should contain real numbers, not non-numeric labels like 'Auto'",
    ).not.toMatch(/value:\s*"Auto"/);
    expect(
      benchmarkSrc,
      "BenchmarkCharts should highlight research outcomes, not dataset-split bookkeeping like 'Held-out charts evaluated'",
    ).not.toMatch(/Held-out charts evaluated/i);
  });

  it("contains no em-dashes, synthetic container dates, or repetitive 5-difficulties marketing copy", () => {
    const files = readUserFacingFiles();
    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      expect(cleaned, `Em-dash found in ${relPath}`).not.toContain("—");
      expect(cleaned, `Synthetic future date found in ${relPath}`).not.toMatch(
        /\bDecember\s+2026\b/i,
      );
      expect(
        cleaned,
        `Repetitive '5 difficulties' headline/jacket copy found in ${relPath}`,
      ).not.toMatch(/\b5\s+(?:beat-synced,\s*playable\s*StepMania\s*)?difficulties\b/i);
    }
  });

  it("keeps author name strictly scoped to the BibTeX citation block on /paper", () => {
    const paperSource = fs.readFileSync(
      path.join(WEB_SRC, "pages", "paper.astro"),
      "utf-8",
    );
    expect(paperSource).toMatch(/author\s*=\s*\{Chimezie Iwuanyanwu\}/);
    const withoutBibtexAuthor = paperSource.replace(
      /author\s*=\s*\{Chimezie Iwuanyanwu\}/,
      "",
    );
    expect(
      withoutBibtexAuthor,
      "Personal name leaked outside BibTeX author line in paper.astro",
    ).not.toMatch(/Chimezie|Iwuanyanwu/i);

    for (const { relPath, content } of readUserFacingFiles()) {
      if (relPath === path.join("src", "pages", "paper.astro")) continue;
      expect(content, `Personal name leaked into ${relPath}`).not.toMatch(
        /Chimezie|Iwuanyanwu/i,
      );
    }
  });

  it("bans insider 'simfile' copy, quantization legends, and decorative 'Easiest' pills in user-facing UI files", () => {
    // Match user-facing prose while ignoring internal TS identifiers like `const simfile:` or `simfile.charts`
    const userFacingSimfileRe =
      /(?<!\b(?:const|let|var)\s+)\bsimfiles?\b(?!\.[a-zA-Z_$]|\s*[:=])/i;
    const easiestPillRe = />\s*Easiest\s*</;
    const quantLegendRe = />\s*(?:4th|8th|12th|16th)\s*</;

    const files = readUserFacingFiles();
    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      expect(
        cleaned,
        `Insider word "simfile" leaked into user-facing copy in ${relPath}`,
      ).not.toMatch(userFacingSimfileRe);
      expect(
        cleaned,
        `Decorative "Easiest" marketing pill leaked into ${relPath}`,
      ).not.toMatch(easiestPillRe);
      expect(
        cleaned,
        `Insider note-quantization legend (4th/8th/12th/16th) leaked into ${relPath}`,
      ).not.toMatch(quantLegendRe);
    }
  });

  it("defines canonical and Open Graph metadata in BaseLayout and unique descriptions on subpages", () => {
    const layoutSrc = fs.readFileSync(
      path.join(WEB_SRC, "layouts", "BaseLayout.astro"),
      "utf-8",
    );
    expect(layoutSrc, "BaseLayout.astro must define a canonical link").toMatch(
      /<link\b[^>]*\brel=["']canonical["']/,
    );
    expect(layoutSrc, "BaseLayout.astro must define og:title").toMatch(
      /\bproperty=["']og:title["']/,
    );
    expect(layoutSrc, "BaseLayout.astro must define og:description").toMatch(
      /\bproperty=["']og:description["']/,
    );

    const extractDescription = (pageFile: string): string => {
      const src = fs.readFileSync(path.join(WEB_SRC, "pages", pageFile), "utf-8");
      const match = src.match(
        /<BaseLayout\b[\s\S]*?\bdescription=["']([^"']+)["']/,
      );
      expect(
        match,
        `${pageFile} must pass a non-empty description prop to <BaseLayout>`,
      ).not.toBeNull();
      return match![1].trim();
    };

    const paperDesc = extractDescription("paper.astro");
    const downloadDesc = extractDescription("download.astro");
    expect(paperDesc.length).toBeGreaterThan(20);
    expect(downloadDesc.length).toBeGreaterThan(20);
    expect(
      paperDesc,
      "paper.astro and download.astro must pass distinct description props",
    ).not.toBe(downloadDesc);
  });

  it('ensures every target="_blank" anchor includes rel="noopener noreferrer"', () => {
    const dirs = ["pages", "components", "layouts"];
    const blankAnchorRe = /<a\b[^>]*\btarget=["']_blank["'][^>]*>/g;
    const relAttrRe = /\brel=["']([^"']+)["']/;

    for (const sub of dirs) {
      for (const { relPath, content } of collectSourceFiles(
        path.join(WEB_SRC, sub),
        path.join("src", sub),
      )) {
        const cleaned = stripCodeComments(content);
        const matches = cleaned.match(blankAnchorRe) ?? [];
        for (const tag of matches) {
          const relMatch = tag.match(relAttrRe);
          expect(
            relMatch,
            `Anchor with target="_blank" is missing rel attribute in ${relPath}: ${tag}`,
          ).not.toBeNull();
          const tokens = new Set(relMatch![1].trim().split(/\s+/));
          expect(
            tokens.has("noopener") && tokens.has("noreferrer"),
            `Anchor with target="_blank" must include both noopener and noreferrer in ${relPath}: ${tag}`,
          ).toBe(true);
        }
      }
    }
  });

  it("prevents silent flex-container clipping on tablists and bans download attribute on /api/download links", () => {
    const files = readUserFacingFiles();
    const tablistRe = /<[a-zA-Z]+\b[^>]*\brole=["']tablist["'][^>]*>/g;
    const anchorRe = /<a\b[^>]*>/g;

    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      const tablists = cleaned.match(tablistRe) ?? [];
      for (const tag of tablists) {
        if (/\boverflow-x-auto\b/.test(tag)) {
          expect(
            tag,
            `Tablist in ${relPath} uses overflow-x-auto without shrink-0, which silently clips tabs in flex rows: ${tag}`,
          ).toMatch(/\bshrink-0\b/);
        }
      }
      const anchors = cleaned.match(anchorRe) ?? [];
      for (const tag of anchors) {
        if (!tag.includes("/api/download/")) continue;
        // Strip quoted/expression attribute values so words like aria-label="Download" never trigger false positives
        const attrNamesOnly = tag
          .replace(/=\s*(?:"[^"]*"|'[^']*'|\{[^}]*\})/g, "=")
          .replace(/\s+/g, " ");
        expect(
          attrNamesOnly,
          `Dynamic /api/download link in ${relPath} must not set HTML download attribute (causes Chrome 'Interrupted' on 503): ${tag}`,
        ).not.toMatch(/\sdownload(?:\s*=|\s|>|\/)/i);
      }
    }
  });

  it("prevents narrow-viewport clipping on range sliders by requiring min-w-0 and w-full without fixed pixel floors", () => {
    // Brace-aware JSX <input .../> extractor so arrow functions (=>) inside props don't truncate the tag
    const extractInputTags = (src: string): string[] => {
      const tags: string[] = [];
      let idx = 0;
      while ((idx = src.indexOf("<input", idx)) !== -1) {
        const nextChar = src[idx + 6] ?? "";
        if (!/\s/.test(nextChar)) {
          idx += 6;
          continue;
        }
        let depth = 0;
        let quote: string | null = null;
        let end = idx + 6;
        while (end < src.length) {
          const ch = src[end];
          if (quote) {
            if (ch === "\\" && end + 1 < src.length) {
              end += 2;
              continue;
            }
            if (ch === quote) quote = null;
          } else if (ch === '"' || ch === "'" || ch === "`") {
            quote = ch;
          } else if (ch === "{") {
            depth += 1;
          } else if (ch === "}") {
            depth = Math.max(0, depth - 1);
          } else if (ch === ">" && depth === 0) {
            tags.push(src.slice(idx, end + 1));
            end += 1;
            break;
          }
          end += 1;
        }
        idx = end;
      }
      return tags;
    };

    const files = readUserFacingFiles();
    let rangeCount = 0;
    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      for (const tag of extractInputTags(cleaned)) {
        if (!/(?:^|\s)type=(?:["']range["']|\{\s*["'`]range["'`]\s*\})/.test(tag)) {
          continue;
        }
        rangeCount += 1;
        const classMatch = tag.match(/\bclass(?:Name)?=["']([^"']+)["']/);
        expect(
          classMatch,
          `Range input in ${relPath} must specify explicit class/className tokens: ${tag}`,
        ).not.toBeNull();
        const tokens = new Set(classMatch![1].trim().split(/\s+/));
        expect(
          tokens.has("min-w-0"),
          `Range input in ${relPath} must include bare min-w-0 so Chromium's intrinsic 129px width never clips sibling controls: ${tag}`,
        ).toBe(true);
        expect(
          tokens.has("w-full"),
          `Range input in ${relPath} must include bare w-full alongside flex-1 so it shrinks cleanly inside narrow cards: ${tag}`,
        ).toBe(true);
        for (const token of tokens) {
          expect(
            token,
            `Range input in ${relPath} must not hardcode a fixed min-w floor (${token}) that overflows narrow mobile cards: ${tag}`,
          ).not.toMatch(/^min-w-(?:\[[1-9]\d*(?:\.\d+)?(?:px|rem|em)\]|[1-9]\d*)$/);
        }
      }
    }
    expect(rangeCount).toBeGreaterThanOrEqual(2);
  });

  it("renders Microsoft Store as a Windows-only tactile button on /download without exposing unsigned standalone .exe links", () => {
    const downloadSrc = fs.readFileSync(
      path.join(WEB_SRC, "pages", "download.astro"),
      "utf-8",
    );
    expect(downloadSrc).toContain('id="desktop-ms-store-btn"');
    expect(downloadSrc).toContain("Get it from Microsoft Store");
    expect(downloadSrc).toContain('if (msStoreBtn && detected.order[0] !== "windows")');
    expect(downloadSrc).not.toContain("Standalone .exe");
    expect(downloadSrc).not.toContain("/api/download/windows?format=exe");
  });

  it("bans opposing independent absolute left/right corner overlays that collide at narrow widths", () => {
    const classLiteralRe =
      /\bclass(?:Name)?\s*=\s*(?:"([^"]+)"|'([^']+)'|\{`([^`]+)`\})/g;

    for (const { relPath, content } of readUserFacingFiles()) {
      const cleaned = stripCodeComments(content);
      const topLeft: string[] = [];
      const topRight: string[] = [];
      const bottomLeft: string[] = [];
      const bottomRight: string[] = [];

      let match: RegExpExecArray | null;
      while ((match = classLiteralRe.exec(cleaned)) !== null) {
        const raw = (match[1] ?? match[2] ?? match[3] ?? "").replace(
          /\$\{[^}]*\}/g,
          " ",
        );
        const tokens = raw.trim().split(/\s+/).filter(Boolean);
        if (!tokens.includes("absolute")) continue;
        if (
          tokens.some(
            (t) =>
              t === "inset-0" ||
              t.startsWith("inset-x-") ||
              t === "left-1/2" ||
              t === "right-1/2",
          )
        ) {
          continue;
        }
        const stripPrefix = (t: string) => t.split(":").pop() ?? t;
        const hasTop = tokens.some((t) => /^top-(?!full\b|auto\b)/.test(stripPrefix(t)));
        const hasBottom = tokens.some((t) =>
          /^bottom-(?!full\b|auto\b)/.test(stripPrefix(t)),
        );
        const hasLeft = tokens.some((t) => /^left-(?!1\/2\b|auto\b)/.test(stripPrefix(t)));
        const hasRight = tokens.some((t) =>
          /^right-(?!1\/2\b|auto\b)/.test(stripPrefix(t)),
        );

        if (hasTop && hasLeft && !hasRight) topLeft.push(raw);
        if (hasTop && hasRight && !hasLeft) topRight.push(raw);
        if (hasBottom && hasLeft && !hasRight) bottomLeft.push(raw);
        if (hasBottom && hasRight && !hasLeft) bottomRight.push(raw);
      }

      expect(
        topLeft.length > 0 && topRight.length > 0,
        `Opposing independent absolute top-left / top-right overlays in ${relPath} collide at narrow widths; combine into one shared absolute inset-x-* flex justify-between gap-2 container`,
      ).toBe(false);
      expect(
        bottomLeft.length > 0 && bottomRight.length > 0,
        `Opposing independent absolute bottom-left / bottom-right overlays in ${relPath} collide at narrow widths; combine into one shared absolute inset-x-* flex justify-between gap-2 container`,
      ).toBe(false);
    }
  });

  it("links StepMania on the home page with noopener noreferrer and exposes live play CTA", () => {
    const indexSrc = fs.readFileSync(
      path.join(WEB_SRC, "pages", "index.astro"),
      "utf-8",
    );
    for (const url of [
      "https://www.stepmania.com/",
      "https://www.itgmania.com/",
      "https://projectoutfox.com/",
    ]) {
      const linkRe = new RegExp(
        `<a\\b[^>]*href="${url.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*>`,
        "g",
      );
      const matches = indexSrc.match(linkRe) ?? [];
      expect(matches.length, `Missing homepage link for ${url}`).toBeGreaterThanOrEqual(1);
      for (const tag of matches) {
        expect(tag).toContain('target="_blank"');
        expect(tag).toContain('rel="noopener noreferrer"');
      }
    }
    expect(indexSrc).toMatch(/Play a live chart right here/i);
  });

  it("enforces single-row uniform desktop toolbars, high-salience Start CTA, and >=40px mobile touch targets", () => {
    const controlsSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartControlsBar.tsx"),
      "utf-8",
    );
    const diffMenuSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "DifficultySwitcherMenu.tsx"),
      "utf-8",
    );
    const topBarSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "MobilePlayTopBar.tsx"),
      "utf-8",
    );
    const transportSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartTransportRail.tsx"),
      "utf-8",
    );
    const previewerSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartPreviewer.tsx"),
      "utf-8",
    );
    const helpBtnSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ControlsHelpButton.tsx"),
      "utf-8",
    );
    const trackMenuSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "TrackSwitcherMenu.tsx"),
      "utf-8",
    );
    const studioSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "StudioWidget.tsx"),
      "utf-8",
    );
    const globalCss = fs.readFileSync(
      path.join(WEB_SRC, "styles", "global.css"),
      "utf-8",
    );

    // Embedded ChartControlsBar stays single-row on desktop (sm:flex-nowrap) with uniform h-8 controls
    expect(controlsSrc).toContain("sm:flex-nowrap");
    expect(controlsSrc).toContain("sm:h-full");
    expect(controlsSrc).toContain("min-w-[136px]");
    expect(controlsSrc).toContain("min-h-[40px]");
    expect(controlsSrc).toContain("w-10 text-center sc-mono");
    expect(controlsSrc).toContain("grid grid-cols-2 w-full sm:inline-flex sm:w-auto");
    expect(controlsSrc).not.toContain("h-9");
    expect(helpBtnSrc).toContain("w-8 h-8 rounded-lg");
    expect(helpBtnSrc).not.toContain("w-7 h-7");

    // DifficultySwitcherMenu keeps readable floor + overflow-hidden + h-10 mobile touch height
    // + clean >=6px gap (no cramped sm:gap-0.5) and aligned difficulty/level baselines
    expect(diffMenuSrc).toContain("min-w-[124px]");
    expect(diffMenuSrc).toContain("overflow-hidden");
    expect(diffMenuSrc).toContain("h-10 sm:h-8");
    expect(diffMenuSrc).not.toContain("sm:gap-0.5");
    expect(diffMenuSrc).not.toContain("sm:px-1.5");
    expect(diffMenuSrc).toContain("items-baseline");

    // TrackSwitcherMenu & StudioWidget keep 40px mobile touch height and avoid crushing 640-768px titles
    expect(trackMenuSrc).toContain("h-10 sm:h-8");
    expect(trackMenuSrc).toContain("hidden lg:inline-flex");
    expect(studioSrc).toContain("h-10 sm:h-8");

    // Full-Stage desktop MobilePlayTopBar collapses onto one unified h-8 bar without Row 2 grid-cols-5,
    // keeps Speed and Up/Down adjacent (ControlsHelpButton after Up/Down), and bans h-9 height mismatch
    const desktopIdx = topBarSrc.indexOf("DESKTOP / TABLET LAYOUT");
    expect(desktopIdx).toBeGreaterThan(-1);
    const mobileSection = topBarSrc.slice(0, desktopIdx);
    const desktopSection = topBarSrc.slice(desktopIdx);
    expect(mobileSection).toContain("w-10 h-10");
    expect(desktopSection).not.toContain("grid-cols-5");
    expect(desktopSection).not.toContain("h-9");
    expect(desktopSection).toContain("<DifficultySwitcherMenu");
    expect(desktopSection.indexOf("onToggleScrollDirection")).toBeLessThan(
      desktopSection.indexOf("<ControlsHelpButton"),
    );

    // Parked Start Play Along CTA uses layered primary btn-accent at >=48px inside a unified centered flex overlay
    // (avoiding clipping with the parked Select difficulty bar), and layered .sc-seek-range uses height: 100%
    expect(globalCss).toMatch(/@layer\s+components\s*\{[\s\S]*?\.btn-accent\s*\{/);
    expect(globalCss).toMatch(
      /@layer\s+components\s*\{[\s\S]*?input\[type="range"\]\.sc-seek-range\s*\{[^}]*height:\s*100%/,
    );
    expect(previewerSrc).toContain(
      '"btn-accent min-h-[48px] sm:min-h-[56px]',
    );
    expect(previewerSrc).toContain("[@media(max-height:520px)]:hidden");
    expect(previewerSrc).toMatch(
      /mode\s*===\s*"play"\s*&&\s*!resultsSummary\s*&&\s*\(\s*<ChartTouchPads\b/,
    );
    expect(previewerSrc).toMatch(
      /!\(resultsSummary\s*&&\s*mode\s*===\s*"play"\)\s*&&\s*\(\s*<MobilePlayTopBar\b/,
    );
    expect(previewerSrc).toContain('"Preview song"');
    expect(previewerSrc).not.toContain("bg-[#0A1122]/95");
    expect(previewerSrc).not.toContain("Tap to play");

    // Mobile touch targets (>=40px on transport & mobile top bar; >=36px compact canvas stepper inside h-[38px], never 24px/28px)
    expect(transportSrc).toContain("w-10 h-10 sm:w-8 sm:h-8");
    expect(transportSrc).not.toContain("w-7 h-7");
    expect(previewerSrc).not.toContain("min-w-[24px]");
    expect(previewerSrc).toContain("h-[38px]");
    expect(previewerSrc).toContain("min-w-[36px] min-h-[36px]");

    // Compact transport Play/Pause buttons use distinct "Play song" aria-label so they never duplicate the center Start Play Along CTA
    expect(transportSrc).not.toContain('"Start Play Along"');
    expect(topBarSrc).not.toContain('"Start Play Along"');
  });

  it("enforces iOS Safari / WKWebView playback-lifecycle invariants in ChartPreviewer and chartConstants", () => {
    const previewerSrc = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "ChartPreviewer.tsx"),
        "utf-8",
      ),
    );
    const constantsSrc = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "chartConstants.ts"),
        "utf-8",
      ),
    );

    // Never reload healthy readyState===0 / NETWORK_IDLE elements on iOS Safari
    expect(constantsSrc).toContain("HTMLMediaElement.NETWORK_NO_SOURCE");
    expect(constantsSrc).not.toContain("!== HTMLMediaElement.NETWORK_LOADING");

    // Never issue unguarded audio.currentTime = 0 in ChartPreviewer (throws InvalidStateError when readyState===0)
    expect(previewerSrc).not.toMatch(/\baudio\.currentTime\s*=\s*0\b/);

    // Must wire unmuted gesture unlock, AudioSession, bounded playPending/prime-pause guards, and seekable retry events
    expect(previewerSrc).toContain("primeAudioElementForGesture");
    expect(previewerSrc).toContain("applyAudioSeekIfReady");
    expect(previewerSrc).toContain("configurePlaybackAudioSession");
    expect(previewerSrc).toContain("suppressPrimePauseUntilMsRef");
    expect(previewerSrc).toContain("playsInline");
    expect(previewerSrc).toContain("onLoadedData=");
    expect(previewerSrc).toContain("onCanPlayThrough=");
    expect(previewerSrc).toContain("onProgress=");
    expect(previewerSrc).toContain("onPlaying=");

    // Never mark audio gesture unlocked after a muted play() resolution
    const unlockMatches = previewerSrc.match(/if\s*\(\s*!audio\.muted\s*\)\s*\{\s*audioGestureUnlockedRef\.current\s*=\s*true;/g) ?? [];
    expect(unlockMatches.length).toBeGreaterThanOrEqual(4);

    const launchStart = previewerSrc.indexOf("const launchAudioAtZero =");
    const launchEnd = previewerSrc.indexOf("const beginPlaybackWithLeadIn =");
    expect(launchStart).toBeGreaterThan(-1);
    expect(launchEnd).toBeGreaterThan(launchStart);
    const launchBody = previewerSrc.slice(launchStart, launchEnd);
    expect(launchBody).toContain("playPendingRef.current = true");
    expect(launchBody).not.toContain("needsAudioReload");
  });

  it("syncs every paper/figures/F*.png byte-identically into web/public/paper/", () => {
    const figuresDir = path.resolve(WEB_SRC, "..", "..", "paper", "figures");
    const publicPaperDir = path.resolve(WEB_SRC, "..", "public", "paper");
    const pngs = fs
      .readdirSync(figuresDir)
      .filter((name) => /^F\d+_.*\.png$/.test(name))
      .sort();
    expect(pngs.length).toBeGreaterThanOrEqual(7);
    for (const name of pngs) {
      const syncedPath = path.join(publicPaperDir, name);
      expect(fs.existsSync(syncedPath), `Missing synced PNG: ${syncedPath}`).toBe(true);
      expect(fs.readFileSync(syncedPath).equals(fs.readFileSync(path.join(figuresDir, name)))).toBe(true);
    }
  });
});
