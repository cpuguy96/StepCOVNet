import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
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
    } else if (/\.(?:astro|tsx|ts)$/.test(entry.name)) {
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

function extractJsxTags(src: string, tagName: string): string[] {
  const tags: string[] = [];
  const needle = `<${tagName}`;
  let idx = 0;
  while ((idx = src.indexOf(needle, idx)) !== -1) {
    const nextChar = src[idx + needle.length] ?? "";
    if (!/\s/.test(nextChar) && nextChar !== ">") {
      idx += needle.length;
      continue;
    }
    let depth = 0;
    let quote: string | null = null;
    let end = idx + needle.length;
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

    const benchmarkSrc = [
      "BenchmarkCharts.tsx",
      "benchmarkData.ts",
      "PipelineStageVisual.tsx",
    ]
      .map((f) => fs.readFileSync(path.join(WEB_SRC, "components", f), "utf-8"))
      .join("\n");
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
    // Prevent orphan border-l bars on wrapped feature rows and mid-flag CLI splits
    expect(downloadSrc).not.toContain("sm:border-l");
    for (const flag of ["--audio_path", "--output_dir", "--all_difficulties"]) {
      expect(downloadSrc).toMatch(
        new RegExp(`whitespace-nowrap[^>]*>${flag}</span>`),
      );
    }
    expect(downloadSrc).toContain('id="desktop-alt-divider"');
    expect(downloadSrc).toMatch(/if\s*\(detected\.isMobile\)[\s\S]*?altDivider[\s\S]*?classList\.add\("hidden"\)/);
    // Keep emerald Copied border visible while pointer stays hovered over #copy-cli-btn
    expect(downloadSrc).toContain('btn.classList.toggle("hover:border-white/25", !ok)');
  });

  it("repaints ChartPreviewer canvas immediately after syncCanvasMetrics so desktop idle never renders blank black", () => {
    const previewerSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartPreviewer.tsx"),
      "utf-8",
    );
    expect(previewerSrc).toMatch(/syncCanvasMetrics\(\);\s+renderFrameRef\.current\(\);/);
    expect(previewerSrc).toMatch(/canvas\.width\s*!==\s*expectedW\s*\|\|\s*canvas\.height\s*!==\s*expectedH/);

    // Lock PaperFigures single-row neutral active tab + unified Expand button, calm FIG label,
    // modifier-guarded tab keys, inset/explicit focus rings, and /paper Copy BibTeX emerald feedback
    const paperFigsSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "PaperFigures.tsx"), "utf-8"),
    );
    expect(paperFigsSrc).toContain("bg-[#1E293B]");
    expect(paperFigsSrc).not.toContain("bg-[#161E31]");
    expect(paperFigsSrc).not.toContain("text-[#38BDF8]");
    expect(paperFigsSrc).not.toContain("text-[#7DD3FC]");
    expect(paperFigsSrc).not.toContain("hover:ring-[#38BDF8]");
    expect(paperFigsSrc).not.toContain("hover:decoration-[#38BDF8]");
    for (const modKey of ["metaKey", "ctrlKey", "altKey", "shiftKey"]) {
      expect(paperFigsSrc, `PaperFigures handleTabKeyDown missing ${modKey} guard`).toContain(modKey);
    }
    expect(paperFigsSrc.match(/>Expand</g)).toHaveLength(1);
    const paperFigControls = [
      ...extractJsxTags(paperFigsSrc, "button"),
      ...extractJsxTags(paperFigsSrc, "a"),
    ];
    expect(paperFigControls.length).toBeGreaterThanOrEqual(4);
    for (const ctrl of paperFigControls) {
      expect(ctrl, `PaperFigures control missing focus-visible ring: ${ctrl}`).toContain(
        "focus-visible:ring-2",
      );
    }
    const paperFigTab = paperFigControls.find((t) => t.includes('role="tab"'));
    expect(paperFigTab, "Missing PaperFigures tab button").toBeDefined();
    expect(paperFigTab).toContain("focus-visible:ring-inset");

    const privacySrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "privacy.astro"), "utf-8"),
    );
    const privacyLinks = extractJsxTags(privacySrc, "a");
    expect(privacyLinks.length).toBeGreaterThanOrEqual(1);
    for (const link of privacyLinks) {
      expect(link, `privacy.astro link missing focus-visible ring: ${link}`).toContain(
        "focus-visible:ring-2",
      );
    }

    const paperSrc = fs.readFileSync(path.join(WEB_SRC, "pages", "paper.astro"), "utf-8");
    const paperClientSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "paperPageClient.ts"),
      "utf-8",
    );
    expect(paperSrc).toContain("<PaperLightbox");
    expect(paperSrc).toContain("initPaperPage()");
    expect(paperClientSrc).toContain('btn.classList.toggle("hover:border-white/25", !ok)');
    expect(paperSrc).toContain('id="copy-bibtex-check"');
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

  it("enforces borderless-first single-row desktop toolbars, 2-row zero-orphan <640px toolbars, Zen Play HUD, direct-tap mobile playfield, and >=44px touch targets", () => {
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
    const pauseOverlayFiles = [
      "MobileBeforeOverlay.tsx",
      "MobilePauseOptionsOverlay.tsx",
      "DesktopInlinePauseCard.tsx",
      "DesktopPauseSongPicker.tsx",
      "DesktopFullPauseOverlay.tsx",
      "DesktopFullPauseLiveControls.tsx",
    ];
    const pauseOverlaySrc = pauseOverlayFiles
      .map((f) => fs.readFileSync(path.join(WEB_SRC, "components", "chart", f), "utf-8"))
      .join("\n");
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

    // Embedded ChartControlsBar stays single-row on desktop (sm:flex-nowrap) with uniform h-8 controls,
    // strictly 2 balanced rows on <640px (no w-full Left wrapper stranding Up/Down on an orphan 3rd row,
    // no redundant mobile "Difficulty" prefix, hidden sm:flex when direction toggle is omitted),
    // >=44px mobile touch targets, and fixed-width Difficulty, Speed & Direction slots for 0px shift
    expect(controlsSrc).toContain("sm:flex-nowrap");
    expect(controlsSrc).toContain("sm:justify-start");
    expect(controlsSrc).toContain("sm:ml-auto");
    expect(controlsSrc).toContain("hidden sm:flex");
    expect(controlsSrc).toContain("sm:w-[156px]");
    expect(controlsSrc).toContain("flex-1 min-w-0 sm:flex-none sm:w-[156px]");
    expect(controlsSrc).toContain("min-h-[44px]");
    expect(controlsSrc).toContain("w-11 text-center sc-mono");
    expect(controlsSrc).toContain("w-[74px] sm:w-[64px]");
    expect(controlsSrc).toContain("grid grid-cols-2 w-full sm:inline-flex sm:w-auto");
    expect(controlsSrc).not.toMatch(/flex-wrap[^"]*w-full/);
    expect(controlsSrc).not.toContain(">Difficulty<");
    expect(controlsSrc).not.toContain("h-9");
    expect(controlsSrc).not.toContain("<ControlsHelpButton");

    // DifficultySwitcherMenu keeps readable floor + overflow-hidden + h-11/min-h-[44px] (44px) mobile touch heights
    // + plain-English mid-run restart footer (zero robotic "0:00" copy) and zero redundant eyebrow
    expect(diffMenuSrc).toContain("min-w-[124px]");
    expect(diffMenuSrc).toContain("overflow-hidden");
    expect(diffMenuSrc).toContain("h-11 sm:h-8");
    expect(diffMenuSrc).toContain("min-h-[44px] sm:min-h-0");
    expect(diffMenuSrc).not.toContain("max-height:460px");
    expect(diffMenuSrc).toContain("Starts the song over");
    expect(diffMenuSrc).not.toContain("Restarts from 0:00");
    expect(diffMenuSrc).not.toContain("Select difficulty");

    // TrackSwitcherMenu hugs its title tightly inside a subtle bordered pill (never bg-transparent justify-between),
    // keeps 44px mobile touch height, plain-English mid-run footer, and StudioWidget keeps honest upload label + single mobile options trigger
    expect(trackMenuSrc).toContain("h-11 sm:h-8");
    expect(trackMenuSrc).toContain("inline-flex items-center gap-1 sm:gap-1.5 min-w-0 max-w-full");
    expect(trackMenuSrc).toContain("border-white/[0.12]");
    expect(trackMenuSrc).not.toContain("bg-transparent hover:bg-white/[0.06]");
    expect(trackMenuSrc).toContain("Starts from the beginning");
    expect(trackMenuSrc).not.toContain("Restarts from 0:00");
    expect(studioSrc).toContain("h-11 sm:h-8");
    expect(studioSrc).toContain('aria-label="Chart options and export"');
    expect(studioSrc).toContain("sm:hidden w-11 h-11 min-h-[44px]");
    expect(studioSrc).toContain("Your song:");

    // Zen 1-Row MobilePlayTopBar: Top-Left Accuracy % only, Center Title + separated Difficulty / Lv N,
    // Top-Right Pause (>=44px mobile, h-8 desktop), 2px cyan hairline; no Row 2 grid-cols-5
    expect(topBarSrc).toContain("w-11 h-11");
    expect(topBarSrc).toContain('aria-label="Pause"');
    expect(topBarSrc).not.toContain("grid-cols-5");
    expect(topBarSrc).not.toContain("h-9");
    expect(topBarSrc).not.toContain("<ControlsHelpButton");

    // Pause & Options overlays enforce Space Resume, Gestalt Common Region, plain-English restart copy,
    // and zero orphan Playback sub-headers or robotic "0:00" / "Changes here" phrasing
    expect(pauseOverlaySrc).toContain("Switching difficulty or song starts over");
    expect(pauseOverlaySrc).toContain("Starts new song from the start");
    expect(pauseOverlaySrc).toContain("Apply & restart");
    expect(pauseOverlaySrc).not.toContain("Changes here restart from 0:00");
    expect(pauseOverlaySrc).not.toContain("Will restart from 0:00");
    expect(pauseOverlaySrc).not.toContain("Restarts from 0:00");
    expect(pauseOverlaySrc).not.toContain(">Playback<");
    expect(pauseOverlaySrc).toContain("Back to songs");
    expect(pauseOverlaySrc).toContain(
      "border border-white/[0.1] bg-[#0B0F17]/80",
    );

    // True-mobile auto-Downscroll via (pointer: coarse) and (hover: none), never hardcoded "up",
    // and touch-gated hold-completion haptics respecting host onTapHaptic callbacks
    expect(previewerSrc).toContain("resolveDefaultScrollDirection");
    expect(previewerSrc).not.toContain('defaultScrollDirection = "up"');
    expect(previewerSrc).toContain("lastLaneWasTouchRef.current[col]");
    expect(previewerSrc).toContain("triggerHoldCompleteHaptic(onTapHapticRef.current)");

    // Player-facing upload UI never exposes backend infrastructure copy ("cloud GPU", "audio deleted from server")
    const liveGenSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "LiveGenerator.tsx"), "utf-8"),
    );
    expect(liveGenSrc).not.toMatch(/cloud\s+GPU|audio\s+deleted\s+from\s+server/i);

    // Layered .btn-accent and .sc-seek-range stay in @layer components; direct-tap playfield (no ChartTouchPads);
    // honest Watch Play along CTA (no fake <kbd>D F J K</kbd>), mid-song Resuming countdown,
    // inline Results hiding transport rail, and Full-Screen Next song keeping desktopFullStage active
    expect(globalCss).toMatch(/@layer\s+components\s*\{[\s\S]*?\.btn-accent\s*\{/);
    expect(globalCss).toMatch(
      /@layer\s+components\s*\{[\s\S]*?input\[type="range"\]\.sc-seek-range\s*\{[^}]*height:\s*100%/,
    );
    expect(previewerSrc).not.toContain("<ChartTouchPads");
    expect(previewerSrc).not.toContain("🔇");
    expect(previewerSrc).toContain('"Preview song"');
    expect(previewerSrc).toContain("Play along");
    expect(previewerSrc).not.toMatch(/<kbd[^>]*>\s*D F J K\s*<\/kbd>/);
    expect(previewerSrc).toContain('"Resuming"');
    expect(previewerSrc).toContain("showInlineResults");
    expect(previewerSrc).toContain("showTransportRail");
    expect(previewerSrc).not.toContain("reset to 0:00");
    expect(previewerSrc).not.toContain("bg-[#0A1122]/95");
    expect(previewerSrc).not.toContain("Tap to play");
    // Full-Screen Results Next song must never collapse out of desktop full screen
    const fullResultsIdx = previewerSrc.indexOf("Full-Screen Results");
    expect(fullResultsIdx).toBeGreaterThan(-1);
    const fullResultsSlice = previewerSrc.slice(
      fullResultsIdx,
      previewerSrc.indexOf("{showTransportRail &&", fullResultsIdx),
    );
    expect(fullResultsSlice).not.toContain("setDesktopFullStage(false);\n                  onSelectTrack");

    // Mobile homepage (<640px, inlineLayout="web" with header menu controller) simplifies to 1 header row + single popover + calm canvas + sole 48px bottom Play CTA
    const mobilePopoverSrc = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "MobilePreviewOptionsPopover.tsx"),
      "utf-8",
    );
    expect(previewerSrc).toContain(
      'const compactMobileWeb =\n    inlineLayout === "web" && Boolean(onMobileOptionsOpenChange);',
    );
    expect(previewerSrc).toContain('compactMobileWeb\n                ? "hidden sm:block"');
    expect(previewerSrc).toContain("{!compactMobileWeb && (");
    expect(previewerSrc).toContain("<MobilePreviewOptionsPopover");
    expect(previewerSrc).toContain('compactMobileWeb ? "hidden sm:inline-flex" : "inline-flex"');
    expect(previewerSrc).toContain('compactMobileWeb && mode === "watch" ? "hidden sm:flex" : "flex"');
    expect(previewerSrc).toContain("hideMobileExport={compactMobileWeb && hideDesktopExport}");
    expect(previewerSrc).toContain("onMobilePlay={");
    expect(mobilePopoverSrc).toContain("<DifficultyStepper");
    expect(mobilePopoverSrc).toContain("Speed");
    expect(mobilePopoverSrc).toContain("Direction");
    expect(mobilePopoverSrc).toContain("Export (.zip)");
    expect(mobilePopoverSrc.match(/w-\[164px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(2);
    expect(mobilePopoverSrc).not.toContain("w-[180px] h-11");
    expect(mobilePopoverSrc).toContain("w-11 h-11 min-h-[44px]");
    expect(mobilePopoverSrc).toContain("min-h-[44px] h-11 rounded-md");
    expect(mobilePopoverSrc).toContain("top-[66px]");

    // Mobile touch targets (>=44px on transport + sole 48px Play CTA; >=36px compact studio canvas stepper, never 24px/28px)
    expect(transportSrc).toContain("w-11 h-11 sm:w-8 sm:h-8");
    expect(transportSrc).toContain("h-11 sm:h-7");
    expect(transportSrc).toContain("sm:hidden btn-accent w-full h-12");
    expect(transportSrc).not.toContain("w-7 h-7");
    expect(previewerSrc).not.toContain("min-w-[24px]");
    expect(previewerSrc).toContain("min-h-[44px] sm:min-h-0");
    expect(previewerSrc).toContain("h-[38px]");
    expect(previewerSrc).toContain("min-w-[36px] min-h-[36px]");

    // Compact transport Play/Pause buttons use distinct "Play song" aria-label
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

  it("bans raw native <select> popups and chord <kbd>Shift+R</kbd> badges across chart overlays", () => {
    const chartDir = path.resolve(WEB_SRC, "components", "chart");
    for (const file of fs.readdirSync(chartDir)) {
      if (!file.endsWith(".tsx")) continue;
      const src = fs.readFileSync(path.join(chartDir, file), "utf8");
      expect(src, `Native <select> found in ${file}`).not.toMatch(/<select[\s>]/);
    }
    const pauseSrc = [
      "MobileBeforeOverlay.tsx",
      "MobilePauseOptionsOverlay.tsx",
      "DesktopInlinePauseCard.tsx",
      "DesktopPauseSongPicker.tsx",
      "DesktopFullPauseOverlay.tsx",
      "DesktopFullPauseLiveControls.tsx",
    ]
      .map((f) => fs.readFileSync(path.join(chartDir, f), "utf8"))
      .join("\n");
    expect(pauseSrc).not.toMatch(/<kbd[^>]*>\s*Shift\+R\s*<\/kbd>/);
    expect(pauseSrc).toContain('role="listbox"');
    expect(pauseSrc).toContain('aria-keyshortcuts="Shift+R"');
    // DesktopFullPauseOverlay outer 616px modal card must not use overflow-hidden (clips custom listbox)
    expect(pauseSrc).not.toMatch(/max-w-\[616px\][^"]*overflow-hidden/);
    // Full-Screen Pause clean Escape exits full height (Space resumes; never bind bare F since D F J K owns F)
    expect(pauseSrc).toContain("resolveDesktopFullPauseEscapeAction");
    expect(pauseSrc).toContain("songMenuOpen: menuActive");
    expect(pauseSrc).toContain("onExitFullHeight()");
    expect(pauseSrc).toContain('willRestart ? "Exit full height" : "Exit full height (Esc)"');
    expect(pauseSrc).toContain('aria-keyshortcuts={willRestart ? undefined : "Escape"}');
    expect(pauseSrc).toContain('title={willRestart ? "Undo staged changes (Esc)" : undefined}');
    expect(pauseSrc).toContain("dialogRef.current?.focus({ preventScroll: true })");
    expect(pauseSrc).toContain("useModalFocusRestore(dialogRef, backdropRef)");
    expect(pauseSrc).toContain("useModalFocusRestore(dialogRef, dialogRef, mode)");
    expect(pauseSrc).toContain("useModalFocusRestore(dialogRef)");
    expect(pauseSrc).toContain('e.key === "Escape" || e.code === "Escape"');
    expect(pauseSrc).toContain("e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.repeat");
    expect(pauseSrc).toContain("!el.contains(backdropRef.current)");
    expect(pauseSrc).toContain("active === dialogRef.current");
    expect(pauseSrc).toContain("focusables.length === 0");
    expect(pauseSrc).toContain("last.focus({ preventScroll: true })");
    expect(pauseSrc).toContain("first.focus({ preventScroll: true })");
    const modalFocusSrc = fs.readFileSync(
      path.join(chartDir, "useModalFocusRestore.ts"),
      "utf8",
    );
    expect(modalFocusSrc).toContain("active instanceof HTMLElement");
    expect(modalFocusSrc).toContain("boundary?.contains(cur)");
    expect(modalFocusSrc).toContain('prev.closest("[inert]") === null');
    expect(modalFocusSrc).toContain('!prev.hasAttribute("disabled")');
    expect(modalFocusSrc).toContain('!prev.matches?.(":disabled")');
    expect(modalFocusSrc).toContain('prev.getAttribute("aria-disabled") !== "true"');
    expect(modalFocusSrc).toContain("prev.getClientRects().length > 0");
    const previewerSrc = fs.readFileSync(
      path.join(chartDir, "ChartPreviewer.tsx"),
      "utf8",
    );
    expect(previewerSrc).toContain("resolveExitFullStageFocusTarget");
    expect(previewerSrc).toContain("tabIndex={-1}");
    const helpSrc = fs.readFileSync(
      path.join(chartDir, "ControlsHelpButton.tsx"),
      "utf8",
    );
    expect(helpSrc).toContain("Play / Resume");
    expect(helpSrc).toContain(">Pause<");
    expect(helpSrc).toContain("<KeyCap>Esc</KeyCap>");
    expect(helpSrc).not.toContain("Play / Pause");
  });

  it("enforces >=12px readable typography, >=44px mobile touch targets, uniform h-8 desktop speed buttons, and full-stage background inert occlusion across web/src", () => {
    const files = readUserFacingFiles();
    expect(files.length).toBeGreaterThanOrEqual(15);

    const sub12PxRe = /\btext-\[(?:[1-9]|1[01])(?:\.\d+)?px\]/;
    const sub12RemRe = /\btext-\[0?\.(?:[0-6]\d*|7[0-4]\d*)rem\]/;
    const sub44MinHRe = /(?<![:\w-])min-h-\[(?:38|39|4[0-3])(?:\.\d+)?px\]/;

    for (const { relPath, content } of files) {
      const cleaned = stripCodeComments(content);
      expect(
        cleaned,
        `Sub-12px px typography token found in ${relPath}`,
      ).not.toMatch(sub12PxRe);
      expect(
        cleaned,
        `Sub-12px rem typography token found in ${relPath}`,
      ).not.toMatch(sub12RemRe);
      expect(
        cleaned,
        `Undersized mobile touch floor (<44px) found in ${relPath}`,
      ).not.toMatch(sub44MinHRe);
    }

    const pauseSrc = stripCodeComments(
      [
        "MobileBeforeOverlay.tsx",
        "MobilePauseOptionsOverlay.tsx",
        "DesktopInlinePauseCard.tsx",
        "DesktopPauseSongPicker.tsx",
        "DesktopFullPauseOverlay.tsx",
        "DesktopFullPauseLiveControls.tsx",
      ]
        .map((f) =>
          fs.readFileSync(path.join(WEB_SRC, "components", "chart", f), "utf-8"),
        )
        .join("\n"),
    );
    expect(pauseSrc).not.toContain("grid-cols-2 p-0.5 rounded-lg h-11");
    expect(pauseSrc).toContain("min-h-[44px] h-11 text-xs");

    const controlsSrc = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "ChartControlsBar.tsx"),
        "utf-8",
      ),
    );
    expect(controlsSrc).not.toContain("w-6 h-7");
    expect(controlsSrc).toContain("w-6 h-8");

    const previewerSrc = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "ChartPreviewer.tsx"),
        "utf-8",
      ),
    );
    expect(previewerSrc).toContain('child.setAttribute("inert", "")');
    expect(previewerSrc).toContain('child.setAttribute("aria-hidden", "true")');
    expect(previewerSrc).toContain('el.removeAttribute("inert")');
    expect(previewerSrc).toContain('el.removeAttribute("aria-hidden")');
    expect(previewerSrc).toContain("isExemptSibling");

    // Keep "Live Studio" inside a single inline span so flex alignment on <a> never collapses the space into "LiveStudio"
    const layoutSrc = fs.readFileSync(
      path.join(WEB_SRC, "layouts", "BaseLayout.astro"),
      "utf-8",
    );
    expect(layoutSrc).toContain(
      '<span><span class="hidden sm:inline">Live </span>Studio</span>',
    );

    // Lock Wave 14 listbox keyboard roving, Escape key parity, monochrome static icons, and ControlsHelpButton obsidian toggle
    for (const fileName of ["TrackSwitcherMenu.tsx", "DifficultySwitcherMenu.tsx"]) {
      const menuSrc = stripCodeComments(
        fs.readFileSync(path.join(WEB_SRC, "components", "chart", fileName), "utf-8"),
      );
      expect(menuSrc).toContain('e.key === "Escape" || e.code === "Escape"');
      expect(menuSrc).toContain("getClientRects().length === 0");
      expect(menuSrc).toContain('e.key === "ArrowDown"');
      expect(menuSrc).toContain('e.key === "ArrowUp"');
      expect(menuSrc).toContain("onBlur=");
    }
    const trackSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "TrackSwitcherMenu.tsx"), "utf-8"),
    );
    expect(trackSrc).not.toContain('stroke="#38BDF8"');

    const controlsHelpSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "ControlsHelpButton.tsx"), "utf-8"),
    );
    expect(controlsHelpSrc).not.toContain("bg-[#38BDF8]/15");
    expect(controlsHelpSrc).not.toContain("#64748B");
    expect(controlsHelpSrc).toContain('e.key === "Escape" || e.code === "Escape"');
    expect(controlsHelpSrc).toContain("triggerRef.current?.focus({ preventScroll: true })");

    const indexSrc = fs.readFileSync(path.join(WEB_SRC, "pages", "index.astro"), "utf-8");
    expect(indexSrc).not.toContain("bg-[#38BDF8]/[0.1] border border-[#38BDF8]/25");
    expect(indexSrc).toContain("grid-cols-1 min-[440px]:grid-cols-2");
    expect(indexSrc.match(/\bwhitespace-nowrap\b/g)?.length ?? 0).toBeGreaterThanOrEqual(4);

    // Lock global :where(...):focus-visible fallback inside @layer base across Web & Desktop
    const globalCss = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "styles", "global.css"), "utf-8"),
    );
    const webBaseBlocks: string[] = [];
    const webBaseSpans: Array<[number, number]> = [];
    const webBaseRe = /@layer\s+base\s*\{/g;
    let webBaseMatch: RegExpExecArray | null;
    while ((webBaseMatch = webBaseRe.exec(globalCss)) !== null) {
      const open = globalCss.indexOf("{", webBaseMatch.index);
      let depth = 0;
      let quote: string | null = null;
      for (let i = open; i < globalCss.length; i += 1) {
        const ch = globalCss[i];
        if (quote) {
          if (ch === "\\" && i + 1 < globalCss.length) {
            i += 1;
            continue;
          }
          if (ch === quote) quote = null;
        } else if (ch === '"' || ch === "'") {
          quote = ch;
        } else if (ch === "{") {
          depth += 1;
        } else if (ch === "}") {
          depth -= 1;
          if (depth === 0) {
            webBaseBlocks.push(globalCss.slice(open + 1, i));
            webBaseSpans.push([webBaseMatch.index, i + 1]);
            webBaseRe.lastIndex = i + 1;
            break;
          }
        }
      }
    }
    expect(webBaseBlocks.length).toBeGreaterThanOrEqual(1);
    let webOutsideBase = globalCss;
    for (let i = webBaseSpans.length - 1; i >= 0; i -= 1) {
      const [s, e] = webBaseSpans[i];
      webOutsideBase = webOutsideBase.slice(0, s) + webOutsideBase.slice(e);
    }
    expect(webBaseBlocks.join("\n")).toMatch(/:where\([^)]*\):focus-visible/);
    expect(webOutsideBase).not.toContain(":focus-visible");
    const desktopCssEntry = fs.readFileSync(
      path.resolve(WEB_SRC, "..", "desktop", "desktop.css"),
      "utf-8",
    );
    expect(desktopCssEntry).toContain('@import "../src/styles/global.css";');
    expect(desktopCssEntry).not.toContain(":focus-visible");

    // Repo-wide WCAG 2.4.7 guard on web/src: focus-visible:outline-none must always pair a ring or border
    for (const { relPath, content } of collectSourceFiles(WEB_SRC, "src")) {
      if (!/\.(?:tsx|astro)$/.test(relPath)) continue;
      const cleaned = stripCodeComments(content);
      for (const tag of [
        ...extractJsxTags(cleaned, "button"),
        ...extractJsxTags(cleaned, "a"),
        ...extractJsxTags(cleaned, "div"),
      ]) {
        if (/\bfocus-visible:outline-none\b/.test(tag)) {
          expect(
            tag,
            `focus-visible:outline-none without focus-visible:ring-* or border in ${relPath}: ${tag.slice(0, 140)}`,
          ).toMatch(/\bfocus-visible:(?:ring|border)-/);
        }
      }
    }

    const notFoundSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "404.astro"), "utf-8"),
    );
    expect(notFoundSrc).not.toContain("text-[#38BDF8]");
    const notFoundLinks = extractJsxTags(notFoundSrc, "a");
    expect(notFoundLinks.length).toBeGreaterThanOrEqual(2);
    for (const link of notFoundLinks) {
      expect(link, `404 CTA missing >=44px mobile touch target: ${link}`).toContain("min-h-[44px]");
      expect(link, `404 CTA missing focus-visible ring: ${link}`).toContain("focus-visible:ring-2");
    }
    const primaryNotFound = notFoundLinks.find((l) => l.includes("btn-accent"));
    expect(primaryNotFound, "Missing primary btn-accent CTA on 404.astro").toBeDefined();
    expect(primaryNotFound).toContain("focus-visible:ring-offset-1");

    // Lock /download/ calm neutral badge, obsidian hover borders, and explicit focus-visible rings
    const downloadSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "download.astro"), "utf-8"),
    );
    expect(downloadSrc).not.toContain("hover:border-[#38BDF8]");
    expect(downloadSrc).not.toMatch(/bg-\[#38BDF8\]\/\[0\.1\][^>]*>\s*Latest release/);
    const downloadControls = [
      ...extractJsxTags(downloadSrc, "a"),
      ...extractJsxTags(downloadSrc, "button"),
    ];
    expect(downloadControls.length).toBeGreaterThanOrEqual(9);
    for (const ctrl of downloadControls) {
      expect(ctrl, `/download/ control missing focus-visible ring: ${ctrl}`).toContain(
        "focus-visible:ring-2",
      );
    }
    const mobileColabMatch = downloadSrc.match(/colabCta\.className\s*=\s*["']([^"']+)["']/);
    expect(mobileColabMatch, "Missing mobile colabCta promotion in download.astro script").not.toBeNull();
    expect(mobileColabMatch![1]).toContain("focus-visible:ring-2");
    expect(mobileColabMatch![1]).toContain("focus-visible:ring-offset-1");
    expect(mobileColabMatch![1]).toMatch(/(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/);

    // Lock DifficultyStepper inset focus-visible rings on all 4 buttons inside overflow-hidden wrappers
    const stepperSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "DifficultyStepper.tsx"), "utf-8"),
    );
    const stepperButtons = extractJsxTags(stepperSrc, "button");
    expect(stepperButtons.length).toBe(4);
    for (const btn of stepperButtons) {
      expect(btn, `DifficultyStepper button missing inset focus-visible ring: ${btn}`).toContain(
        "focus-visible:ring-inset",
      );
      expect(btn).toContain("focus-visible:ring-[#38BDF8]/70");
    }

    const liveGenRaw = fs.readFileSync(
      path.join(WEB_SRC, "components", "LiveGenerator.tsx"),
      "utf-8",
    );
    const liveGenClean = stripCodeComments(liveGenRaw);
    expect(liveGenClean).not.toMatch(/grid-cols-2[^\n]*divide-y/);
    expect(liveGenClean).toContain("sm:border-t-0");
    // Lock LiveGenerator plain-English error copy (zero Bot verification, Turnstile load failed, raw Error pass-through,
    // job ID, raw HTTP status leaks, or mismatched Start toast) and AST per-branch focus-visible rings on every interactive control
    expect(liveGenClean).not.toMatch(/\bBot verification\b/i);
    expect(liveGenClean).not.toMatch(/\bTurnstile load failed\b/i);
    expect(liveGenClean).not.toMatch(/\berr\s+instanceof\s+Error\s*\?\s*err\.message\b/);
    expect(liveGenClean).not.toMatch(/\bjob ID\b/i);
    expect(liveGenClean).not.toContain("Press ▶ Start!");
    expect(liveGenClean).not.toMatch(/\bbackend is not connected\b/i);
    expect(liveGenClean).not.toMatch(/\bonline generation\b/i);
    expect(liveGenClean).toContain("toFriendlyUploadError(err)");

    // Repo-wide user-facing web files: ban raw HTTP status code leaks and online generation jargon
    const rawHttpStatusRe =
      /\$\{[^}]*\b(?:res|response|createRes|pollRes)\.(?:status|statusText)\b[^}]*\}|["'(]\s*\+\s*(?:String\()?\s*(?:res|response|createRes|pollRes)\.(?:status|statusText)\b/;
    const ambiguousPrivacyRe =
      /\b(?:Your\s+)?(?:audio|files?|songs?|uploads?)\s+(?:is|are|isn['’]t|aren['’]t|gets?|will\s+be)\s+(?:(?:immediately|automatically|never|not)\s+)?(?:removed|kept|saved|stored|deleted|erased|wiped)(?:\s+online)?\b|\bnever\s+stored\s+online\b/i;
    for (const { relPath, content } of readUserFacingFiles()) {
      const cleaned = stripCodeComments(content);
      expect(cleaned, `Raw HTTP status code leak in ${relPath}`).not.toMatch(rawHttpStatusRe);
      expect(cleaned, `Insider "online generation" wording in ${relPath}`).not.toMatch(
        /["'`][^"'`\n]*\bonline generation\b[^"'`\n]*["'`]/i,
      );
      if (relPath !== path.join("src", "pages", "privacy.astro")) {
        expect(cleaned, `Ambiguous upload privacy wording in ${relPath}`).not.toMatch(
          ambiguousPrivacyRe,
        );
      }
    }

    // TypeScript AST per-branch focus-visible ratchet for Website shell/page TSX components
    // (LiveGenerator, StudioWidget, BenchmarkCharts, PaperFigures, retryableLazy) + Astro pages & layouts
    const combineWebClasses = (a: string[], b: string[]): string[] => {
      const out: string[] = [];
      for (const x of a) for (const y of b) out.push(x && y ? `${x} ${y}` : x || y);
      return out;
    };
    const expandWebClassExpr = (node: ts.Expression): string[] => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return [node.text];
      if (
        ts.isParenthesizedExpression(node) ||
        ts.isAsExpression(node) ||
        ts.isSatisfiesExpression(node) ||
        ts.isNonNullExpression(node)
      ) {
        return expandWebClassExpr(node.expression);
      }
      if (ts.isConditionalExpression(node)) {
        return [...expandWebClassExpr(node.whenTrue), ...expandWebClassExpr(node.whenFalse)];
      }
      if (ts.isTemplateExpression(node)) {
        let acc = [node.head.text];
        for (const span of node.templateSpans) {
          acc = combineWebClasses(acc, expandWebClassExpr(span.expression));
          if (span.literal.text) acc = combineWebClasses(acc, [span.literal.text]);
        }
        return acc;
      }
      if (ts.isArrayLiteralExpression(node)) {
        let acc = [""];
        for (const el of node.elements) {
          if (ts.isSpreadElement(el)) continue;
          acc = combineWebClasses(acc, expandWebClassExpr(el));
        }
        return acc;
      }
      if (ts.isObjectLiteralExpression(node)) {
        let acc = [""];
        for (const prop of node.properties) {
          if (!ts.isPropertyAssignment(prop)) continue;
          const keyText =
            ts.isStringLiteral(prop.name) || ts.isNoSubstitutionTemplateLiteral(prop.name) || ts.isIdentifier(prop.name)
              ? prop.name.text
              : "";
          if (keyText) acc = combineWebClasses(acc, ["", keyText]);
        }
        return acc;
      }
      if (ts.isBinaryExpression(node)) {
        if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
          return ["", ...expandWebClassExpr(node.right)];
        }
        if (
          node.operatorToken.kind === ts.SyntaxKind.BarBarToken ||
          node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken
        ) {
          return [...expandWebClassExpr(node.left), ...expandWebClassExpr(node.right)];
        }
        if (node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
          return combineWebClasses(expandWebClassExpr(node.left), expandWebClassExpr(node.right));
        }
      }
      return [""];
    };
    const parseAstroAttrs = (tag: string): Map<string, { kind: "string" | "expr"; value: string }> => {
      const attrs = new Map<string, { kind: "string" | "expr"; value: string }>();
      let i = tag.search(/\s/);
      if (i === -1) return attrs;
      const limit = tag.endsWith("/>") ? tag.length - 2 : tag.length - 1;
      while (i < limit) {
        while (i < limit && /\s/.test(tag[i])) i += 1;
        if (i >= limit) break;
        const nameStart = i;
        while (i < limit && /[\w:-]/.test(tag[i])) i += 1;
        const name = tag.slice(nameStart, i);
        if (!name) {
          i += 1;
          continue;
        }
        while (i < limit && /\s/.test(tag[i])) i += 1;
        if (tag[i] !== "=") {
          attrs.set(name, { kind: "string", value: "" });
          continue;
        }
        i += 1;
        while (i < limit && /\s/.test(tag[i])) i += 1;
        const ch = tag[i];
        if (ch === '"' || ch === "'") {
          const valStart = i + 1;
          i += 1;
          while (i < limit && tag[i] !== ch) {
            if (tag[i] === "\\" && i + 1 < limit) i += 2;
            else i += 1;
          }
          attrs.set(name, { kind: "string", value: tag.slice(valStart, i) });
          i += 1;
        } else if (ch === "{") {
          const valStart = i + 1;
          let depth = 1;
          let quote: string | null = null;
          i += 1;
          while (i < limit && depth > 0) {
            const c = tag[i];
            if (quote) {
              if (c === "\\" && i + 1 < limit) i += 2;
              else {
                if (c === quote) quote = null;
                i += 1;
              }
            } else if (c === '"' || c === "'" || c === "`") {
              quote = c;
              i += 1;
            } else if (c === "{") {
              depth += 1;
              i += 1;
            } else if (c === "}") {
              depth -= 1;
              if (depth > 0) i += 1;
            } else {
              i += 1;
            }
          }
          attrs.set(name, { kind: "expr", value: tag.slice(valStart, i) });
          i += 1;
        }
      }
      return attrs;
    };
    const expandTsExprText = (exprText: string): string[] => {
      const exprSf = ts.createSourceFile(
        "expr.ts",
        `const _c = (${exprText});`,
        ts.ScriptTarget.Latest,
        true,
        ts.ScriptKind.TS,
      );
      const stmt = exprSf.statements[0];
      if (ts.isVariableStatement(stmt)) {
        const init = stmt.declarationList.declarations[0]?.initializer;
        if (init) return expandWebClassExpr(init);
      }
      return [""];
    };
    const webRingWidthRe =
      /(?<![:\w-])focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
    const webRingColorRe =
      /(?<![:\w-])focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
    const webForbiddenRingRe =
      /(?<![:\w-])focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
    const webRangeOutlineSuppressRe =
      /(?<![\w-])(?:[a-z0-9[\]\-/_]+:)*outline-(?:none|hidden|0|\[0(?:\.0+)?(?:px|rem)?\]|transparent)!?(?=$|[\s"'`])/i;
    const isEffectivelyHiddenWebClass = (branch: string): boolean => {
      const tokens = branch.trim().split(/\s+/).filter(Boolean);
      const hasHidden = tokens.includes("hidden");
      const hasSrOnly = tokens.includes("sr-only");
      const hasUnhideDisplay = tokens.some((t) =>
        /(?:^|:)(?:block|inline|inline-block|flex|inline-flex|grid|inline-grid|table|table-cell|table-row|flow-root|contents|list-item)!?$/.test(
          t,
        ),
      );
      const hasNotSrOnly = tokens.some((t) => /(?:^|:)not-sr-only!?$/.test(t));
      return (hasHidden && !hasUnhideDisplay) || (hasSrOnly && !hasNotSrOnly);
    };
    const webBtnAccentRe = /(?<![:\w-])btn-accent(?=$|[\s"'`])/;
    const webInteractiveRoles = new Set([
      "button",
      "tab",
      "link",
      "menuitem",
      "menuitemcheckbox",
      "menuitemradio",
      "checkbox",
      "radio",
      "option",
      "slider",
      "switch",
      "combobox",
    ]);

    // Repo-wide 100% Website + Shared Chart Player TSX AST per-branch focus-visible ratchet
    // + .btn-accent ring-offset-1 parity + zero ASCII "..." ellipsis in web/src/**/*.{ts,tsx,astro}
    const webAllFiles = collectSourceFiles(WEB_SRC, "src");
    const webTsxFiles = webAllFiles
      .filter((f) => f.relPath.endsWith(".tsx"))
      .map((f) => path.relative("src", f.relPath));
    expect(webTsxFiles.length).toBeGreaterThanOrEqual(17);
    let webTsxControlCount = 0;
    let webBtnAccentCount = 0;
    for (const { relPath, content } of webAllFiles) {
      if (!/\.(?:tsx|ts)$/.test(relPath)) continue;
      const sf = ts.createSourceFile(
        relPath,
        content,
        ts.ScriptTarget.Latest,
        true,
        relPath.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
      );
      const isTsx = relPath.endsWith(".tsx");
      const visit = (node: ts.Node) => {
        if (
          ts.isStringLiteral(node) ||
          ts.isNoSubstitutionTemplateLiteral(node) ||
          ts.isTemplateHead(node) ||
          ts.isTemplateMiddle(node) ||
          ts.isTemplateTail(node) ||
          ts.isJsxText(node)
        ) {
          expect(
            node.text,
            `ASCII "..." ellipsis found in ${relPath}: ${JSON.stringify(node.text)} (use Unicode "…")`,
          ).not.toContain("...");
        }
        if (isTsx && (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node))) {
          const tag = node.tagName.getText(sf);
          let hasInteractiveRole = false;
          let hasSpread = false;
          let inputTypes: string[] = [];
          let branches = [""];
          for (const attr of node.attributes.properties) {
            if (ts.isJsxSpreadAttribute(attr)) {
              hasSpread = true;
              continue;
            }
            if (!ts.isJsxAttribute(attr)) continue;
            const name = attr.name.getText(sf);
            if (name === "role" && attr.initializer) {
              const roleVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandWebClassExpr(attr.initializer.expression)
                  : [];
              if (roleVals.some((r) => webInteractiveRoles.has(r.trim()))) {
                hasInteractiveRole = true;
              }
            }
            if (name === "type" && attr.initializer) {
              const typeVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandWebClassExpr(attr.initializer.expression)
                  : [];
              inputTypes = typeVals.map((t) => t.trim().toLowerCase());
            }
            if (name === "className" && attr.initializer) {
              if (ts.isStringLiteral(attr.initializer)) branches = [attr.initializer.text];
              else if (ts.isJsxExpression(attr.initializer) && attr.initializer.expression) {
                branches = expandWebClassExpr(attr.initializer.expression);
              }
            }
          }
          const isHiddenInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "hidden");
          const isHiddenFileInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "file") &&
            branches.every((b) => isEffectivelyHiddenWebClass(b));
          const isRangeInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "range");
          if (isRangeInput) {
            for (const branch of branches) {
              expect(branch, `${relPath} range input suppresses focus ring: ${branch}`).not.toMatch(
                webForbiddenRingRe,
              );
              if (webRangeOutlineSuppressRe.test(branch)) {
                expect(
                  branch,
                  `${relPath} range input disables outline without explicit ring width: ${branch}`,
                ).toMatch(webRingWidthRe);
                expect(
                  branch,
                  `${relPath} range input disables outline without explicit ring color: ${branch}`,
                ).toMatch(webRingColorRe);
              }
            }
          }
          const isVisibleFormField =
            tag === "textarea" ||
            tag === "select" ||
            (tag === "input" && !isHiddenInput && !isHiddenFileInput && !isRangeInput);
          if (tag === "button" || tag === "a" || hasInteractiveRole || isVisibleFormField) {
            webTsxControlCount += 1;
            for (const branch of branches) {
              expect(branch, `${relPath} control suppresses focus ring: ${branch}`).not.toMatch(
                webForbiddenRingRe,
              );
              expect(branch, `${relPath} control missing explicit focus-visible ring width: ${branch}`).toMatch(
                webRingWidthRe,
              );
              expect(branch, `${relPath} control missing bright focus-visible ring color: ${branch}`).toMatch(
                webRingColorRe,
              );
              if (webBtnAccentRe.test(branch)) {
                webBtnAccentCount += 1;
                expect(branch, `${relPath} .btn-accent missing focus-visible:ring-offset-1: ${branch}`).toMatch(
                  /(?<![:\w-])focus-visible:ring-offset-1(?=$|[\s"'`])/,
                );
                expect(branch, `${relPath} .btn-accent missing dark focus-visible:ring-offset-[#0...]: ${branch}`).toMatch(
                  /(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/,
                );
              }
            }
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
    expect(webTsxControlCount).toBeGreaterThanOrEqual(110);
    expect(webBtnAccentCount).toBeGreaterThanOrEqual(14);

    // Auto-discover EVERY .astro layout & page under web/src: enforce focus-visible rings on every
    // <button>, <a>, or interactive-role element (merging both `class` and `class:list`), plus ban ASCII "..." in Astro HTML/strings
    const webAstroFiles = webAllFiles
      .filter((f) => f.relPath.endsWith(".astro"))
      .map((f) => path.relative("src", f.relPath));
    expect(webAstroFiles.length).toBeGreaterThanOrEqual(7);
    let webAstroControlCount = 0;
    for (const rel of webAstroFiles) {
      const cleaned = stripCodeComments(
        fs.readFileSync(path.join(WEB_SRC, rel), "utf-8"),
      );
      // Strip Astro frontmatter JS/TS (where `...spread` is valid syntax) before checking template HTML & inline scripts for "..."
      const astroBody = cleaned.replace(/^---[\s\S]*?---/, "");
      expect(
        astroBody,
        `ASCII "..." ellipsis found in Astro template ${rel} (use Unicode "…")`,
      ).not.toMatch(/(?<![\s([{,])\.\.\.|\.\.\.(?![A-Za-z_$])/);

      const allAstroTags: string[] = [];
      const openTagRe = /<([a-z][a-z0-9-]*)\b/gi;
      let tm: RegExpExecArray | null;
      while ((tm = openTagRe.exec(astroBody)) !== null) {
        const tagName = tm[1].toLowerCase();
        if (tagName === "script" || tagName === "style") {
          const closeRe = new RegExp(`</${tagName}\\s*>`, "i");
          const closeMatch = closeRe.exec(astroBody.slice(tm.index + tm[0].length));
          openTagRe.lastIndex = closeMatch
            ? tm.index + tm[0].length + closeMatch.index + closeMatch[0].length
            : astroBody.length;
          continue;
        }
        let idx = tm.index + tm[0].length;
        let quote: string | null = null;
        let braceDepth = 0;
        while (idx < astroBody.length) {
          const ch = astroBody[idx];
          if (quote) {
            if (ch === "\\" && idx + 1 < astroBody.length) {
              idx += 2;
              continue;
            }
            if (ch === quote) quote = null;
          } else if (ch === '"' || ch === "'" || ch === "`") {
            quote = ch;
          } else if (ch === "{") {
            braceDepth += 1;
          } else if (ch === "}") {
            braceDepth = Math.max(0, braceDepth - 1);
          } else if (ch === ">" && braceDepth === 0) {
            allAstroTags.push(astroBody.slice(tm.index, idx + 1));
            openTagRe.lastIndex = idx + 1;
            break;
          }
          idx += 1;
        }
      }

      for (const ctrl of allAstroTags) {
        const tagMatch = ctrl.match(/^<([a-z][a-z0-9-]*)\b/i);
        const tagName = tagMatch ? tagMatch[1].toLowerCase() : "";
        const attrs = parseAstroAttrs(ctrl);
        const roleAttr = attrs.get("role");
        const roleVals = !roleAttr
          ? []
          : roleAttr.kind === "string"
            ? [roleAttr.value]
            : expandTsExprText(roleAttr.value);
        const hasInteractiveRole = roleVals.some((r) => webInteractiveRoles.has(r.trim()));
        const staticClassAttr = attrs.get("class");
        const listClassAttr = attrs.get("class:list");
        const staticBranches = !staticClassAttr
          ? [""]
          : staticClassAttr.kind === "string"
            ? [staticClassAttr.value]
            : expandTsExprText(staticClassAttr.value);
        const listBranches = !listClassAttr
          ? [""]
          : listClassAttr.kind === "string"
            ? [listClassAttr.value]
            : expandTsExprText(listClassAttr.value);
        const branches = combineWebClasses(staticBranches, listBranches);
        const hasSpread = /\{\s*\.\.\./.test(ctrl);
        const typeAttr = attrs.get("type");
        const inputTypes = (
          !typeAttr
            ? []
            : typeAttr.kind === "string"
              ? [typeAttr.value]
              : expandTsExprText(typeAttr.value)
        ).map((t) => t.trim().toLowerCase());
        const isHiddenInput =
          tagName === "input" &&
          !hasSpread &&
          inputTypes.length > 0 &&
          inputTypes.every((t) => t === "hidden");
        const isHiddenFileInput =
          tagName === "input" &&
          !hasSpread &&
          inputTypes.length > 0 &&
          inputTypes.every((t) => t === "file") &&
          branches.every((b) => isEffectivelyHiddenWebClass(b));
        const isRangeInput =
          tagName === "input" &&
          !hasSpread &&
          inputTypes.length > 0 &&
          inputTypes.every((t) => t === "range");
        if (isRangeInput) {
          for (const branch of branches) {
            expect(branch, `${rel} range input suppresses focus ring: ${branch}`).not.toMatch(
              webForbiddenRingRe,
            );
            if (webRangeOutlineSuppressRe.test(branch)) {
              expect(
                branch,
                `${rel} range input disables outline without explicit ring width: ${branch}`,
              ).toMatch(webRingWidthRe);
              expect(
                branch,
                `${rel} range input disables outline without explicit ring color: ${branch}`,
              ).toMatch(webRingColorRe);
            }
          }
        }
        const isVisibleFormField =
          tagName === "textarea" ||
          tagName === "select" ||
          (tagName === "input" && !isHiddenInput && !isHiddenFileInput && !isRangeInput);
        if (tagName !== "button" && tagName !== "a" && !hasInteractiveRole && !isVisibleFormField) {
          continue;
        }

        webAstroControlCount += 1;
        for (const branch of branches) {
          expect(branch, `${rel} control suppresses focus ring: ${branch}`).not.toMatch(
            webForbiddenRingRe,
          );
          expect(branch, `${rel} control missing explicit focus-visible ring width: ${branch}`).toMatch(
            webRingWidthRe,
          );
          expect(branch, `${rel} control missing bright focus-visible ring color: ${branch}`).toMatch(
            webRingColorRe,
          );
          if (webBtnAccentRe.test(branch)) {
            expect(branch, `${rel} .btn-accent missing focus-visible:ring-offset-1: ${branch}`).toMatch(
              /(?<![:\w-])focus-visible:ring-offset-1(?=$|[\s"'`])/,
            );
            expect(branch, `${rel} .btn-accent missing dark focus-visible:ring-offset-[#0...]: ${branch}`).toMatch(
              /(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/,
            );
          }
        }
      }
    }
    expect(webAstroControlCount).toBeGreaterThanOrEqual(50);

    // Lock Wave 24B privacy.astro plain-English copy ("We never save your audio." in BOTH upload & mobile sections,
    // Desktop Online mode disclosed, zero "ephemeral") and download.astro calm obsidian mobile note & neutral 01-03 numerals
    const privacyClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "privacy.astro"), "utf-8"),
    );
    expect(privacyClean.match(/We never save your audio\./g)?.length ?? 0).toBeGreaterThanOrEqual(2);
    expect(privacyClean).toContain("Online mode in the desktop app");
    expect(privacyClean).not.toMatch(/\bephemeral\b/i);
    expect(privacyClean).not.toContain("Optional Online Upload");
    expect(downloadSrc).not.toContain("instant ZIP export");
    expect(downloadSrc).not.toContain("bg-[#38BDF8]/[0.08]");
    expect(downloadSrc).not.toContain("text-[#7DD3FC] font-semibold mt-0.5");

    // Lock Wave 23A M4A format completeness, calm obsidian toast, calm BenchmarkCharts tabs, and dynamic scroll-spy TOC focus rings
    const indexClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "index.astro"), "utf-8"),
    );
    expect(indexClean).toContain("MP3, WAV, OGG, FLAC, and M4A");
    expect(indexClean).not.toContain("hover:text-[#38BDF8]");

    const studioWidgetClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "StudioWidget.tsx"), "utf-8"),
    );
    expect(studioWidgetClean).not.toContain("bg-[#161D2E]");
    expect(studioWidgetClean).not.toContain("border-[#3B82F6]");

    const benchClean = stripCodeComments(
      ["BenchmarkCharts.tsx", "benchmarkData.ts", "PipelineStageVisual.tsx"]
        .map((f) => fs.readFileSync(path.join(WEB_SRC, "components", f), "utf-8"))
        .join("\n"),
    );
    expect(benchClean).toContain("MP3, WAV, OGG, FLAC, or M4A");
    expect(benchClean).not.toContain("bg-[#151D30]");
    expect(benchClean).not.toContain("border-[#38BDF8]/50");
    expect(benchClean).not.toContain("border-[#38BDF8]/55");
    expect(benchClean.match(/e\.defaultPrevented \|\| e\.metaKey \|\| e\.ctrlKey \|\| e\.altKey \|\| e\.shiftKey/g)).toHaveLength(2);
    expect(benchClean.match(/\.focus\(\{ preventScroll: true \}\)/g)).toHaveLength(2);

    // Parse paperPageClient.ts applyTocActive via TS AST and validate every link.className branch independently
    const paperClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "paper.astro"), "utf-8"),
    );
    const paperClientClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "paperPageClient.ts"), "utf-8"),
    );
    const paperLightboxClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "PaperLightbox.astro"), "utf-8"),
    );
    const applyTocIdx = paperClientClean.indexOf("function applyTocActive");
    const applyTocEnd = paperClientClean.indexOf("function updateActiveFromScroll", applyTocIdx);
    expect(applyTocIdx).toBeGreaterThan(-1);
    expect(applyTocEnd).toBeGreaterThan(applyTocIdx);
    const tocSf = ts.createSourceFile(
      "applyTocActive.ts",
      paperClientClean.slice(applyTocIdx, applyTocEnd),
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TS,
    );
    const tocBranches: string[] = [];
    const visitToc = (node: ts.Node) => {
      if (
        ts.isBinaryExpression(node) &&
        node.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
        node.left.getText(tocSf) === "link.className"
      ) {
        tocBranches.push(...expandWebClassExpr(node.right));
      }
      ts.forEachChild(node, visitToc);
    };
    visitToc(tocSf);
    expect(tocBranches).toHaveLength(4);
    for (const branch of tocBranches) {
      expect(branch, `applyTocActive TOC branch suppresses focus ring: ${branch}`).not.toMatch(
        webForbiddenRingRe,
      );
      expect(branch, `applyTocActive TOC branch missing ring-inset: ${branch}`).toContain(
        "focus-visible:ring-inset",
      );
      expect(branch, `applyTocActive TOC branch missing ring width: ${branch}`).toMatch(webRingWidthRe);
      expect(branch, `applyTocActive TOC branch missing bright ring color: ${branch}`).toMatch(webRingColorRe);
    }

    // Ban landing-page marketing feature strips & fake 01-03 slogans across interactive upload tools
    for (const toolSrc of [liveGenClean, studioWidgetClean]) {
      expect(toolSrc).not.toMatch(/\b(?:Any song|Beat-synced|5 levels)\b/i);
      expect(toolSrc).not.toMatch(/>\s*(?:0[1-3]|\{\s*["'`]0[1-3]["'`]\s*\})\s*</);
    }

    const desktopVerifyClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "desktop-verify.astro"), "utf-8"),
    );
    expect(desktopVerifyClean).toContain("Running a quick security check…");
    expect(desktopVerifyClean).not.toMatch(/\bonline chart generation\b/i);
    expect(desktopVerifyClean).not.toMatch(/\bOnline (?:security check|verification)\b/i);
    expect(desktopVerifyClean).not.toMatch(/\bPlease retry\b/i);
    expect(desktopVerifyClean).not.toMatch(/\b(?:Play Integrity|Finished job)\b/i);
    expect(desktopVerifyClean).not.toContain("...");

    const pauseSongPickerClean = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "DesktopPauseSongPicker.tsx"),
        "utf-8",
      ),
    );
    expect(pauseSongPickerClean).toContain("songTriggerRef.current?.focus({ preventScroll: true })");
    expect(pauseSongPickerClean).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);

    const verifyModalSrc = stripCodeComments(
      fs.readFileSync(
        path.resolve(WEB_SRC, "..", "desktop", "components", "OnlineVerifyModal.tsx"),
        "utf-8",
      ),
    );
    expect(verifyModalSrc).toContain('window.addEventListener("keydown", onKeyDown, visible)');

    // Dead ChartTouchPads.tsx stays deleted (superseded by direct-tap playfield)
    expect(fs.existsSync(path.join(WEB_SRC, "components", "chart", "ChartTouchPads.tsx"))).toBe(false);

    // PaperFigures spans odd final tab on 2-col mobile grid & exposes accessible Figure N: label
    const paperFigsSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "PaperFigures.tsx"), "utf-8"),
    );
    expect(paperFigsSrc).toContain("figures.length % 2 === 1 && idx === figures.length - 1");
    expect(paperFigsSrc).toContain("col-span-2 sm:col-span-1");
    expect(paperFigsSrc).toContain("aria-label={`Figure ${idx + 1}: ${fig.shortLabel}`}");
    expect(paperFigsSrc).toMatch(/<span\b[^>]*aria-hidden="true"[^>]*>\s*0\{idx \+ 1\}\s*<\/span>/);
    expect(paperFigsSrc).not.toContain('<span className="sr-only"> </span>');

    // /paper mobile CTAs span card width cleanly (both links) & Full paper PDF link hits 44px mobile floor
    const hearIdx = paperClean.indexOf("Hear and play real outputs");
    const figuresIdx = paperClean.indexOf('id="figures"');
    const paperFigsTagIdx = paperClean.indexOf("<PaperFigures", figuresIdx);
    expect(hearIdx).toBeGreaterThan(-1);
    expect(figuresIdx).toBeGreaterThan(hearIdx);
    expect(paperFigsTagIdx).toBeGreaterThan(figuresIdx);
    const hearSlice = paperClean.slice(hearIdx, figuresIdx);
    expect(hearSlice).toContain("flex flex-col sm:flex-row");
    const hearLinks = hearSlice.match(/<a\b[^>]*>[\s\S]*?<\/a>/g) ?? [];
    const openStudioLink = hearLinks.find((l) => l.includes("Open Live Studio"));
    const getDesktopLink = hearLinks.find((l) => l.includes("Get Desktop App"));
    expect(openStudioLink, "Missing Open Live Studio link on /paper").toBeDefined();
    expect(getDesktopLink, "Missing Get Desktop App link on /paper").toBeDefined();
    for (const link of [openStudioLink!, getDesktopLink!]) {
      expect(link).toContain("w-full sm:w-auto");
      expect(link).toContain("min-h-[44px]");
    }
    const figuresSlice = paperClean.slice(figuresIdx, paperFigsTagIdx);
    const pdfLinks = figuresSlice.match(/<a\b[^>]*>[\s\S]*?<\/a>/g) ?? [];
    const mobilePdfLink = pdfLinks.find((l) => l.includes("Full paper PDF"));
    expect(mobilePdfLink, "Missing Full paper PDF link in /paper #figures").toBeDefined();
    expect(mobilePdfLink).toContain("min-[900px]:hidden");
    expect(mobilePdfLink).toContain("min-h-[44px]");
    expect(mobilePdfLink).toContain("inline-flex items-center");

    // TrackSwitcherMenu frees horizontal title room below 400px & BenchmarkCharts balances wrapped titles
    const trackSwitcherSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "TrackSwitcherMenu.tsx"), "utf-8"),
    );
    const trackSf = ts.createSourceFile(
      "TrackSwitcherMenu.tsx",
      trackSwitcherSrc,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let foundTrackTrigger = false;
    let foundTrackNoteIcon = false;
    const visitTrackSwitcher = (node: ts.Node) => {
      if (
        ts.isJsxElement(node) &&
        node.openingElement.tagName.getText(trackSf) === "button" &&
        node.openingElement
          .getText(trackSf)
          .includes("aria-label={`Switch song: ${activeTrack.title}`}")
      ) {
        foundTrackTrigger = true;
        const openText = node.openingElement.getText(trackSf);
        expect(openText).toContain("text-[13px] sm:text-sm");
        expect(openText).toContain("px-2 sm:px-2.5");
        const triggerSvgs: string[] = [];
        const collectSvgs = (child: ts.Node) => {
          if (ts.isJsxOpeningElement(child) && child.tagName.getText(trackSf) === "svg") {
            triggerSvgs.push(child.getText(trackSf));
          }
          ts.forEachChild(child, collectSvgs);
        };
        collectSvgs(node);
        expect(triggerSvgs.length).toBe(2);
        expect(triggerSvgs[0]).toContain('aria-hidden="true"');
        expect(triggerSvgs[0]).toContain("hidden min-[400px]:block");
        foundTrackNoteIcon = true;
      }
      ts.forEachChild(node, visitTrackSwitcher);
    };
    visitTrackSwitcher(trackSf);
    expect(foundTrackTrigger, "Missing TrackSwitcherMenu trigger <button>").toBe(true);
    expect(foundTrackNoteIcon, "Missing TrackSwitcherMenu decorative music-note <svg>").toBe(true);
    const benchChartsSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "BenchmarkCharts.tsx"), "utf-8"),
    );
    expect(benchChartsSrc).toMatch(
      /<h3\b[^>]*className="[^"]*(?<![:\w-])text-balance(?![:\w-])[^"]*"[^>]*>\s*\{activeView\.title\}\s*<\/h3>/,
    );
    const globalCssSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "styles", "global.css"), "utf-8"),
    );
    expect(globalCssSrc).toContain(":where(a, button, input, select, textarea, summary):focus-visible");

    // Lock Wave 28B 320px zero-overflow guards: BaseLayout <360px nav padding, /download CLI card min-w-0
    // + break-all URL, ChartPauseOverlay responsive <360px rails + stacked Difficulty stepper, and zero-flash UploadComingSoonCard
    const baseLayoutClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "layouts", "BaseLayout.astro"), "utf-8"),
    );
    expect(baseLayoutClean.match(/px-2 min-\[360px\]:px-2\.5 sm:px-3/g)).toHaveLength(6);
    expect(downloadSrc).toMatch(/md:col-span-7\s+min-w-0\s+sc-card/);
    const cliBlockIdx = downloadSrc.indexOf('id="cli-block"');
    expect(cliBlockIdx).toBeGreaterThan(-1);
    const cliSlice = downloadSrc.slice(cliBlockIdx, downloadSrc.indexOf("Apache 2.0 code", cliBlockIdx));
    expect(cliSlice).toContain("overflow-x-auto min-w-0");
    expect(cliSlice.match(/<div class="flex gap-2\.5 min-w-0">/g)).toHaveLength(3);
    expect(cliSlice.match(/<code class="min-w-0 flex-1 whitespace-pre-wrap/g)).toHaveLength(3);
    expect(cliSlice).toContain("min-w-0 flex-1 whitespace-pre-wrap break-all sm:break-words");
    const pauseOverlaySrc = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "MobilePauseOptionsOverlay.tsx"),
        "utf-8",
      ),
    );
    expect(pauseOverlaySrc.match(/w-\[156px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(3);
    expect(pauseOverlaySrc).toContain('className="w-full min-[360px]:w-[180px]"');
    const comingSoonSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "UploadComingSoonCard.tsx"), "utf-8"),
    );
    expect(comingSoonSrc.match(/min-h-\[44px\]/g)).toHaveLength(3);
    for (const [label, src] of [
      ["UploadComingSoonCard.tsx", comingSoonSrc],
      ["StudioWidget.tsx", studioWidgetClean],
      ["LiveGenerator.tsx", liveGenClean],
      ["index.astro", indexClean],
    ]) {
      expect(src, `${label} still uses ambiguous 'Online upload' copy`).not.toMatch(
        /Online (?:audio )?upload/i,
      );
    }
    expect(liveGenClean).toMatch(/if\s*\(\s*disabled\s*\)\s*\{\s*return\s*<UploadComingSoonCard\b/);
    const notEnabledIdx = studioWidgetClean.indexOf("{!UPLOAD_ENABLED ?");
    const comingSoonIdx = studioWidgetClean.indexOf("<UploadComingSoonCard", notEnabledIdx);
    const lazyBoundaryIdx = studioWidgetClean.indexOf("<LazyChunkBoundary", notEnabledIdx);
    expect(notEnabledIdx).toBeGreaterThan(-1);
    expect(comingSoonIdx).toBeGreaterThan(notEnabledIdx);
    expect(lazyBoundaryIdx).toBeGreaterThan(comingSoonIdx);

    // Lock Wave 40A 320px Website craft via TS AST + exact whitespace-delimited class tokens:
    // PaperFigures hides decorative 01..07 numerals <360px (+29px label room/tab) + sets aria-busy
    // during swaps, and BenchmarkCharts uses a 3-col segmented switcher below sm + compact <360px cards
    const hasAllTokens = (cls: string, tokens: readonly string[]): boolean => {
      const set = new Set(cls.split(/\s+/).filter(Boolean));
      return tokens.every((tok) => set.has(tok));
    };
    const getJsxAttrText = (
      attrs: ts.JsxAttributes,
      sf: ts.SourceFile,
      name: string,
    ): string | null => {
      for (const prop of attrs.properties) {
        if (ts.isJsxAttribute(prop) && prop.name.getText(sf) === name && prop.initializer) {
          return prop.initializer.getText(sf);
        }
      }
      return null;
    };
    const extractClassStrings = (
      expr: ts.Expression,
      sf: ts.SourceFile,
    ): string[] => {
      if (ts.isStringLiteral(expr) || ts.isNoSubstitutionTemplateLiteral(expr)) {
        return [expr.text];
      }
      if (ts.isTemplateExpression(expr)) {
        return [
          [expr.head.text, ...expr.templateSpans.map((s) => s.literal.text)].join(" "),
        ];
      }
      if (ts.isConditionalExpression(expr)) {
        return [
          ...extractClassStrings(expr.whenTrue, sf),
          ...extractClassStrings(expr.whenFalse, sf),
        ];
      }
      return [expr.getText(sf)];
    };
    const getClassBranches = (
      attrs: ts.JsxAttributes,
      sf: ts.SourceFile,
    ): string[] => {
      for (const prop of attrs.properties) {
        if (ts.isJsxAttribute(prop) && prop.name.getText(sf) === "className" && prop.initializer) {
          if (ts.isStringLiteral(prop.initializer)) return [prop.initializer.text];
          if (ts.isJsxExpression(prop.initializer) && prop.initializer.expression) {
            return extractClassStrings(prop.initializer.expression, sf);
          }
        }
      }
      return [];
    };

    const paperFigsSf = ts.createSourceFile(
      "PaperFigures.tsx",
      paperFigsSrc,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let foundPaperBar = false;
    let foundPaperTab = false;
    let foundPaperNumeral = false;
    let foundPaperPanel = false;
    const visitPaperFigs = (node: ts.Node) => {
      if (ts.isJsxElement(node)) {
        const open = node.openingElement;
        const tag = open.tagName.getText(paperFigsSf);
        const clsList = getClassBranches(open.attributes, paperFigsSf);
        if (tag === "div" && node.getText(paperFigsSf).includes('aria-label="Paper figures"') && clsList.some((c) => hasAllTokens(c, ["px-2.5", "min-[360px]:px-3.5"]))) {
          foundPaperBar = true;
        }
        if (tag === "button" && getJsxAttrText(open.attributes, paperFigsSf, "role") === '"tab"') {
          foundPaperTab = true;
          expect(clsList.length).toBeGreaterThan(0);
          for (const cls of clsList) {
            expect(hasAllTokens(cls, ["min-h-[44px]", "sm:min-h-0", "px-2", "min-[360px]:px-2.5", "sm:px-2"])).toBe(true);
          }
        }
        if (tag === "span" && getJsxAttrText(open.attributes, paperFigsSf, "aria-hidden") === '"true"' && node.getText(paperFigsSf).includes("0{idx + 1}")) {
          foundPaperNumeral = true;
          expect(clsList.some((c) => hasAllTokens(c, ["hidden", "min-[360px]:inline"]))).toBe(true);
        }
        if (tag === "div" && getJsxAttrText(open.attributes, paperFigsSf, "id") === '"paper-fig-panel"') {
          foundPaperPanel = true;
          expect(getJsxAttrText(open.attributes, paperFigsSf, "aria-busy")).toBe("{loading || undefined}");
        }
      }
      ts.forEachChild(node, visitPaperFigs);
    };
    visitPaperFigs(paperFigsSf);
    expect(paperFigsSrc, "PaperFigures missing e.defaultPrevented guard").toContain(
      "e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey",
    );
    expect(paperFigsSrc, "PaperFigures missing unmount loadSeqRef invalidation").toContain(
      "loadSeqRef.current += 1;",
    );
    expect(paperFigsSrc, "PaperFigures tab focus must pass preventScroll").toContain(
      "tabRefs.current[target]?.focus({ preventScroll: true })",
    );
    expect(foundPaperBar, "Missing PaperFigures <360px selector bar wrapper").toBe(true);
    expect(foundPaperTab, "Missing PaperFigures tab button").toBe(true);
    expect(foundPaperNumeral, "Missing PaperFigures hidden <360px numeral span").toBe(true);
    expect(foundPaperPanel, "Missing PaperFigures aria-busy panel").toBe(true);

    const benchSf = ts.createSourceFile(
      "BenchmarkCharts.tsx",
      benchChartsSrc,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let foundBenchTablist = false;
    let foundBenchTab = false;
    let foundStageTab = false;
    let foundFinding3Grid = false;
    let finding3CardCount = 0;
    const visitBench = (node: ts.Node) => {
      if (ts.isJsxElement(node)) {
        const open = node.openingElement;
        const tag = open.tagName.getText(benchSf);
        const clsList = getClassBranches(open.attributes, benchSf);
        if (
          tag === "div" &&
          getJsxAttrText(open.attributes, benchSf, "role") === '"tablist"' &&
          getJsxAttrText(open.attributes, benchSf, "aria-label") === '"Benchmark comparison views"'
        ) {
          foundBenchTablist = true;
          expect(clsList).toHaveLength(1);
          expect(
            hasAllTokens(clsList[0], [
              "grid",
              "grid-cols-3",
              "sm:inline-flex",
              "sm:flex-nowrap",
              "w-full",
              "sm:w-auto",
              "items-stretch",
              "sm:items-center",
              "self-stretch",
              "sm:self-start",
              "xl:self-auto",
            ]),
          ).toBe(true);
        }
        if (
          tag === "button" &&
          getJsxAttrText(open.attributes, benchSf, "role") === '"tab"' &&
          getJsxAttrText(open.attributes, benchSf, "aria-controls") === '"bench-chart-panel"'
        ) {
          foundBenchTab = true;
          expect(clsList).toHaveLength(2);
          for (const cls of clsList) {
            expect(
              hasAllTokens(cls, [
                "min-h-[44px]",
                "sm:min-h-0",
                "px-1.5",
                "min-[360px]:px-2.5",
                "sm:px-3",
                "leading-tight",
                "text-center",
                "inline-flex",
                "items-center",
                "justify-center",
                "sm:whitespace-nowrap",
              ]),
            ).toBe(true);
            expect(cls.split(/\s+/)).not.toContain("whitespace-nowrap");
          }
        }
        if (
          tag === "button" &&
          getJsxAttrText(open.attributes, benchSf, "role") === '"tab"' &&
          getJsxAttrText(open.attributes, benchSf, "aria-controls") === '"pipeline-stage-panel"'
        ) {
          foundStageTab = true;
          expect(clsList).toHaveLength(2);
          for (const cls of clsList) {
            expect(hasAllTokens(cls, ["min-h-[44px]", "px-2.5", "min-[360px]:px-3.5", "py-2.5"])).toBe(true);
          }
        }
        if (
          tag === "div" &&
          clsList.some((c) => hasAllTokens(c, ["grid", "grid-cols-2", "gap-2", "min-[360px]:gap-3"])) &&
          node.getText(benchSf).includes("Arrow match") &&
          node.getText(benchSf).includes("Hold accuracy")
        ) {
          foundFinding3Grid = true;
          for (const child of node.children) {
            if (ts.isJsxElement(child) && child.openingElement.tagName.getText(benchSf) === "div") {
              const cardCls = getClassBranches(child.openingElement.attributes, benchSf);
              if (cardCls.some((c) => hasAllTokens(c, ["p-2.5", "min-[360px]:p-3", "min-w-0"]))) {
                finding3CardCount += 1;
              }
            }
          }
        }
      }
      ts.forEachChild(node, visitBench);
    };
    visitBench(benchSf);
    expect(foundBenchTablist, "Missing BenchmarkCharts 3-col comparison tablist").toBe(true);
    expect(foundBenchTab, "Missing BenchmarkCharts comparison tab button").toBe(true);
    expect(foundStageTab, "Missing BenchmarkCharts pipeline stage tab button").toBe(true);
    expect(foundFinding3Grid, "Missing BenchmarkCharts Finding 03 stat grid").toBe(true);
    expect(finding3CardCount).toBe(2);

    // Lock Wave 44B cross-platform stepper live-region & disabled-cursor parity (AST):
    // DifficultyStepper announces both compact & full readouts; ChartPauseOverlay announces
    // all 4 speed/song readouts and sets disabled:cursor-not-allowed on all 4 speed steppers;
    // desktop-verify.astro uses <h1> + role="status" aria-live="polite" on #verify-status.
    const hasJsxExprText = (root: ts.Node, sf: ts.SourceFile, expected: string): boolean => {
      let hit = false;
      const walk = (n: ts.Node): void => {
        if (hit) return;
        if (ts.isJsxExpression(n) && n.expression?.getText(sf).trim() === expected) {
          hit = true;
          return;
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return hit;
    };
    const hasDescendantTag = (root: ts.Node, sf: ts.SourceFile, tagName: string): boolean => {
      let hit = false;
      const walk = (n: ts.Node): void => {
        if (hit) return;
        if (
          (ts.isJsxOpeningElement(n) || ts.isJsxSelfClosingElement(n)) &&
          n.tagName.getText(sf) === tagName
        ) {
          hit = true;
          return;
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return hit;
    };

    const diffStepperRaw = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "DifficultyStepper.tsx"),
      "utf-8",
    );
    const diffStepperSf = ts.createSourceFile(
      "DifficultyStepper.tsx",
      diffStepperRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const countDiffLiveReadouts = (root: ts.Node): number => {
      let count = 0;
      const walk = (n: ts.Node): void => {
        if (ts.isJsxElement(n) && n.openingElement.tagName.getText(diffStepperSf) === "div") {
          const open = n.openingElement;
          if (
            getJsxAttrText(open.attributes, diffStepperSf, "role") === null &&
            getJsxAttrText(open.attributes, diffStepperSf, "aria-live") === '"polite"' &&
            getJsxAttrText(open.attributes, diffStepperSf, "aria-atomic") === '"true"' &&
            !hasDescendantTag(n, diffStepperSf, "button") &&
            hasJsxExprText(n, diffStepperSf, "active.difficulty") &&
            hasJsxExprText(n, diffStepperSf, "active.meter")
          ) {
            count += 1;
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return count;
    };
    let diffCompactBranch: ts.IfStatement | null = null;
    let diffFnBody: ts.Block | null = null;
    const findDiffStepperFn = (n: ts.Node): void => {
      if (ts.isFunctionDeclaration(n) && n.name?.text === "DifficultyStepper" && n.body) {
        diffFnBody = n.body;
        for (const stmt of n.body.statements) {
          if (ts.isIfStatement(stmt) && stmt.expression.getText(diffStepperSf).trim() === "compact") {
            diffCompactBranch = stmt;
          }
        }
      }
      ts.forEachChild(n, findDiffStepperFn);
    };
    findDiffStepperFn(diffStepperSf);
    expect(diffCompactBranch, "Missing compact branch in DifficultyStepper").not.toBeNull();
    expect(diffFnBody, "Missing DifficultyStepper body").not.toBeNull();
    expect(countDiffLiveReadouts(diffCompactBranch!)).toBe(1);
    const fullDiffReturns = diffFnBody!.statements.filter(ts.isReturnStatement);
    expect(fullDiffReturns.reduce((acc, r) => acc + countDiffLiveReadouts(r), 0)).toBe(1);

    const auditPauseOverlayFn = (fileName: string, fnName: string) => {
      const pauseOverlayRaw = fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", fileName),
        "utf-8",
      );
      const pauseOverlaySf = ts.createSourceFile(
        fileName,
        pauseOverlayRaw,
        ts.ScriptTarget.Latest,
        true,
        ts.ScriptKind.TSX,
      );
      let fnNode: ts.FunctionDeclaration | null = null;
      const findFn = (n: ts.Node): void => {
        if (ts.isFunctionDeclaration(n) && n.name?.text === fnName) fnNode = n;
        ts.forEachChild(n, findFn);
      };
      findFn(pauseOverlaySf);
      expect(fnNode, `Missing ${fnName} in ${fileName}`).not.toBeNull();
      let speedLive = 0;
      let songLive = 0;
      let decBtns = 0;
      let incBtns = 0;
      const walk = (n: ts.Node): void => {
        if (ts.isJsxElement(n)) {
          const open = n.openingElement;
          const tag = open.tagName.getText(pauseOverlaySf);
          if (
            tag === "span" &&
            getJsxAttrText(open.attributes, pauseOverlaySf, "role") === '"status"' &&
            getJsxAttrText(open.attributes, pauseOverlaySf, "aria-live") === '"polite"' &&
            getJsxAttrText(open.attributes, pauseOverlaySf, "aria-atomic") === '"true"'
          ) {
            if (hasJsxExprText(n, pauseOverlaySf, "formatSpeed(speed)")) speedLive += 1;
            if (hasJsxExprText(n, pauseOverlaySf, "stagedTrack.title")) songLive += 1;
          }
          if (tag === "button") {
            const ariaLabel = getJsxAttrText(open.attributes, pauseOverlaySf, "aria-label");
            if (ariaLabel === '"Decrease scroll speed"' || ariaLabel === '"Increase scroll speed"') {
              if (ariaLabel === '"Decrease scroll speed"') decBtns += 1;
              else incBtns += 1;
              const clsList = getClassBranches(open.attributes, pauseOverlaySf);
              expect(clsList.length).toBeGreaterThan(0);
              for (const cls of clsList) {
                expect(hasAllTokens(cls, ["disabled:opacity-30", "disabled:cursor-not-allowed"])).toBe(true);
              }
            }
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(fnNode!);
      return { speedLive, songLive, decBtns, incBtns };
    };
    const mobilePauseStats = auditPauseOverlayFn("MobilePauseOptionsOverlay.tsx", "MobilePauseOptionsOverlay");
    expect(mobilePauseStats).toEqual({ speedLive: 1, songLive: 2, decBtns: 1, incBtns: 1 });
    const desktopOverlayStats = auditPauseOverlayFn(
      "DesktopFullPauseOverlay.tsx",
      "DesktopFullPauseOverlay",
    );
    expect(desktopOverlayStats).toEqual({ speedLive: 0, songLive: 0, decBtns: 0, incBtns: 0 });
    expect(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "DesktopFullPauseOverlay.tsx"),
        "utf-8",
      ),
    ).toContain("<DesktopFullPauseLiveControls");
    const desktopPauseStats = auditPauseOverlayFn(
      "DesktopFullPauseLiveControls.tsx",
      "DesktopFullPauseLiveControls",
    );
    expect(desktopPauseStats).toEqual({ speedLive: 1, songLive: 0, decBtns: 1, incBtns: 1 });
    const desktopLiveRaw = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "DesktopFullPauseLiveControls.tsx"),
      "utf-8",
    );
    expect(desktopLiveRaw).toMatch(/<div\b[^>]*role="group"\s+aria-label="Scroll speed"/);
    expect(desktopLiveRaw).toMatch(/<div\b[^>]*role="group"\s+aria-label="Direction"/);

    const desktopVerifyMarkup = desktopVerifyClean
      .replace(/<script\b[\s\S]*?<\/script>/gi, "")
      .replace(/<style\b[\s\S]*?<\/style>/gi, "");
    const desktopVerifyStyle = desktopVerifyClean.match(/<style\b[^>]*>([\s\S]*?)<\/style>/i)?.[1] ?? "";
    const parseHtmlAttrs = (openTag: string): Map<string, string> => {
      const attrs = new Map<string, string>();
      for (const m of openTag.matchAll(/(?:^|\s)([a-zA-Z_:][-a-zA-Z0-9_:.]*)="([^"]*)"/g)) {
        attrs.set(m[1], m[2]);
      }
      return attrs;
    };
    const verifyHeadingMatch = desktopVerifyMarkup.match(/<h1(\b[^>]*)>Quick security check<\/h1>/);
    expect(verifyHeadingMatch, "Missing <h1>Quick security check</h1> in desktop-verify.astro").not.toBeNull();
    expect(parseHtmlAttrs(verifyHeadingMatch![1]).get("class")).toBe("title");
    expect(desktopVerifyStyle).toMatch(
      /\.title\s*\{[^}]*font-size:\s*13px;[^}]*font-weight:\s*600;[^}]*margin:\s*0 0 6px;/,
    );
    const verifyStatusTags = [...desktopVerifyMarkup.matchAll(/<p(\b[^>]*)>/g)].map((m) =>
      parseHtmlAttrs(m[1]),
    );
    expect(
      verifyStatusTags.some(
        (a) =>
          a.get("id") === "verify-status" &&
          a.get("role") === "status" &&
          a.get("aria-live") === "polite" &&
          a.get("aria-atomic") === "true",
      ),
      "Missing order-independent <p id='verify-status' role='status' aria-live='polite' aria-atomic='true'> in desktop-verify.astro",
    ).toBe(true);

    // Lock Wave 46A ChartTransportRail & ChartControlsBar keyboard/a11y parity (AST):
    const hasJsxAttr = (attrs: ts.JsxAttributes, sf: ts.SourceFile, name: string): boolean =>
      attrs.properties.some((p) => ts.isJsxAttribute(p) && p.name.getText(sf) === name);
    const transportRaw = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartTransportRail.tsx"),
      "utf-8",
    );
    const transportSf = ts.createSourceFile(
      "ChartTransportRail.tsx",
      transportRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let foundSeekValuetext = false;
    let foundProgressValuetext = false;
    let foundMuteBtn = false;
    let muteHasAriaPressed = false;
    let foundExportBtn = false;
    const visitTransport = (n: ts.Node): void => {
      if (ts.isJsxSelfClosingElement(n) && n.tagName.getText(transportSf) === "input") {
        if (getJsxAttrText(n.attributes, transportSf, "aria-label") === '"Song playback position"') {
          if (getJsxAttrText(n.attributes, transportSf, "aria-valuetext") === "{timeValueText}") {
            foundSeekValuetext = true;
          }
        }
      }
      if (ts.isJsxElement(n) && n.openingElement.tagName.getText(transportSf) === "div") {
        const open = n.openingElement;
        if (
          getJsxAttrText(open.attributes, transportSf, "role") === '"progressbar"' &&
          getJsxAttrText(open.attributes, transportSf, "aria-valuetext") === "{timeValueText}"
        ) {
          foundProgressValuetext = true;
        }
      }
      if (ts.isJsxElement(n) && n.openingElement.tagName.getText(transportSf) === "button") {
        const open = n.openingElement;
        const lbl = getJsxAttrText(open.attributes, transportSf, "aria-label") ?? "";
        if (lbl.includes("Unmute audio") && lbl.includes("Mute audio")) {
          foundMuteBtn = true;
          if (hasJsxAttr(open.attributes, transportSf, "aria-pressed")) {
            muteHasAriaPressed = true;
          }
        }
        if (getJsxAttrText(open.attributes, transportSf, "disabled") === "{downloading}") {
          foundExportBtn = true;
          expect(getJsxAttrText(open.attributes, transportSf, "aria-busy")).toBe("{downloading || undefined}");
          const clsList = getClassBranches(open.attributes, transportSf);
          expect(clsList).toHaveLength(3);
          for (const cls of clsList) {
            expect(hasAllTokens(cls, ["disabled:opacity-60", "disabled:cursor-not-allowed"])).toBe(true);
          }
        }
      }
      ts.forEachChild(n, visitTransport);
    };
    visitTransport(transportSf);
    expect(foundSeekValuetext, "Missing aria-valuetext={timeValueText} on Watch seek slider").toBe(true);
    expect(foundProgressValuetext, "Missing aria-valuetext={timeValueText} on Play progressbar").toBe(true);
    expect(foundMuteBtn, "Missing Mute/Unmute button in ChartTransportRail").toBe(true);
    expect(muteHasAriaPressed, "Dynamic Mute/Unmute button must not carry contradictory aria-pressed").toBe(false);
    expect(foundExportBtn, "Missing disabled={downloading} Export button in ChartTransportRail").toBe(true);

    const controlsBarRaw = fs.readFileSync(
      path.join(WEB_SRC, "components", "chart", "ChartControlsBar.tsx"),
      "utf-8",
    );
    const controlsBarSf = ts.createSourceFile(
      "ChartControlsBar.tsx",
      controlsBarRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let scrollDirBtnCount = 0;
    const visitControlsBar = (n: ts.Node): void => {
      if (ts.isJsxElement(n) && n.openingElement.tagName.getText(controlsBarSf) === "button") {
        const onClickAttr = n.openingElement.attributes.properties.find(
          (p): p is ts.JsxAttribute =>
            ts.isJsxAttribute(p) && p.name.getText(controlsBarSf) === "onClick",
        );
        if (
          onClickAttr?.initializer &&
          ts.isJsxExpression(onClickAttr.initializer) &&
          onClickAttr.initializer.expression
        ) {
          const handlerExpr = onClickAttr.initializer.expression;
          if (handlerExpr.getText(controlsBarSf).includes("onToggleScrollDirection()")) {
            scrollDirBtnCount += 1;
            let blurCalls = 0;
            let unguardedBlurCalls = 0;
            const walkHandler = (hn: ts.Node, guardedByDetail: boolean): void => {
              if (
                ts.isIfStatement(hn) &&
                hn.expression.getText(controlsBarSf).replace(/\s+/g, " ") === "e.detail > 0"
              ) {
                walkHandler(hn.thenStatement, true);
                if (hn.elseStatement) walkHandler(hn.elseStatement, guardedByDetail);
                return;
              }
              if (
                ts.isCallExpression(hn) &&
                ts.isPropertyAccessExpression(hn.expression) &&
                hn.expression.name.text === "blur"
              ) {
                blurCalls += 1;
                if (!guardedByDetail) unguardedBlurCalls += 1;
              }
              ts.forEachChild(hn, (child) => walkHandler(child, guardedByDetail));
            };
            walkHandler(handlerExpr, false);
            expect(blurCalls).toBe(1);
            expect(unguardedBlurCalls).toBe(0);
          }
        }
      }
      ts.forEachChild(n, visitControlsBar);
    };
    visitControlsBar(controlsBarSf);
    expect(scrollDirBtnCount).toBe(1);

    // Wave 56A: Copy live-region separation & lightbox alert/keyboard hygiene on /download and /paper
    const downloadCopyBtn = downloadSrc.match(/<button\b[^>]*id="copy-cli-btn"[\s\S]*?<\/button>/)?.[0] ?? "";
    expect(downloadCopyBtn, "Missing copy-cli-btn in download.astro").toBeTruthy();
    expect(downloadCopyBtn, "aria-live must sit outside copy-cli-btn").not.toContain("aria-live=");
    expect(downloadSrc).toMatch(/id="copy-cli-status"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"/);

    const paperBibBtn = paperClean.match(/<button\b[^>]*id="copy-bibtex-btn"[\s\S]*?<\/button>/)?.[0] ?? "";
    expect(paperBibBtn, "Missing copy-bibtex-btn in paper.astro").toBeTruthy();
    expect(paperBibBtn, "aria-live must sit outside copy-bibtex-btn").not.toContain("aria-live=");
    expect(paperClean).toMatch(/id="copy-bibtex-status"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"/);
    expect(paperClean).toMatch(/<section\b[^>]*id="cite"[^>]*aria-labelledby="cite-heading"/);
    expect(paperClean).toMatch(/<h2\b[^>]*id="cite-heading"/);
    const lightboxErrorTag = paperLightboxClean.match(/<div\b[^>]*id="lightbox-error"[^>]*>/)?.[0] ?? "";
    expect(lightboxErrorTag, "lightbox-error wrapping a link must not carry role='alert'").not.toContain('role="alert"');
    expect(paperLightboxClean).toContain('<p role="alert">Could not load this figure preview.</p>');
    expect(paperLightboxClean).toMatch(/<h2\b[^>]*id="lightbox-title"/);
    expect(paperLightboxClean).not.toMatch(/<h3\b[^>]*id="lightbox-title"/);
    const lightboxErrLink = paperLightboxClean.match(/<a\b[^>]*id="lightbox-error-link"[^>]*>/)?.[0] ?? "";
    expect(lightboxErrLink, "lightbox-error-link missing >=44px mobile touch target").toContain("min-h-[44px]");
    expect(paperLightboxClean).toContain(
      '<span>Open<span class="sr-only sm:not-sr-only sm:whitespace-nowrap"> full image</span></span>',
    );
    expect(paperLightboxClean).toMatch(/id="lightbox-live"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"/);
    expect(paperLightboxClean).toMatch(/id="lightbox-loading"[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"/);
    expect(paperClientClean).toContain("lastTriggerEl.isConnected");
    expect(paperClientClean).toContain('lastTriggerEl.closest("[inert]") === null');
    expect(paperClientClean).toContain('!lastTriggerEl.matches(":disabled")');
    expect(paperClientClean).toContain('lastTriggerEl.getAttribute("aria-disabled") !== "true"');
    expect(paperClientClean).toContain("lastTriggerEl.getClientRects().length > 0");
    expect(paperClientClean).toContain("lastTriggerEl.focus({ preventScroll: true })");
    expect(paperClientClean).toContain('event.key === "Escape" || event.code === "Escape"');
    expect(paperClientClean).toContain("event.shiftKey");
    expect(paperClientClean).toMatch(/probe\.onerror\s*=\s*\(\)\s*=>\s*\{[\s\S]*?liveEl\.textContent\s*=\s*""/);

    // Wave 47B: AST-verified active-only aria-controls, safe keyboard listbox open, hidden Escape guard, and focus-safe MobilePlayTopBar
    const flattenOrTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
      if (ts.isParenthesizedExpression(expr)) return flattenOrTerms(expr.expression, sf);
      if (
        ts.isBinaryExpression(expr) &&
        expr.operatorToken.kind === ts.SyntaxKind.BarBarToken
      ) {
        return [...flattenOrTerms(expr.left, sf), ...flattenOrTerms(expr.right, sf)];
      }
      return [expr.getText(sf).replace(/\s+/g, " ")];
    };
    const isRefNullReset = (stmt: ts.Node, sf: ts.SourceFile, refName: string): boolean =>
      ts.isExpressionStatement(stmt) &&
      ts.isBinaryExpression(stmt.expression) &&
      stmt.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      stmt.expression.left.getText(sf) === `${refName}.current` &&
      stmt.expression.right.kind === ts.SyntaxKind.NullKeyword;
    const normCode = (node: ts.Node, sf: ts.SourceFile): string =>
      node.getText(sf).replace(/\s+/g, " ");

    for (const fileName of ["TrackSwitcherMenu.tsx", "DifficultySwitcherMenu.tsx"]) {
      const cleanSrc = stripCodeComments(
        fs.readFileSync(path.join(WEB_SRC, "components", "chart", fileName), "utf-8"),
      );
      const sf = ts.createSourceFile(fileName, cleanSrc, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      let foundTrigger = false;
      let foundControlledList = false;
      let foundOpenFocusEffect = false;
      let foundWindowOnKeyDown = false;
      const visitMenu = (n: ts.Node): void => {
        if (
          ts.isJsxElement(n) &&
          n.openingElement.tagName.getText(sf) === "ul" &&
          getJsxAttrText(n.openingElement.attributes, sf, "role") === '"listbox"' &&
          getJsxAttrText(n.openingElement.attributes, sf, "id") === "{listId}"
        ) {
          foundControlledList = true;
        }
        if (
          ts.isJsxElement(n) &&
          n.openingElement.tagName.getText(sf) === "button" &&
          getJsxAttrText(n.openingElement.attributes, sf, "aria-haspopup") === '"listbox"'
        ) {
          foundTrigger = true;
          expect(
            getJsxAttrText(n.openingElement.attributes, sf, "aria-controls"),
            `${fileName} trigger must gate aria-controls on open`,
          ).toBe("{open ? listId : undefined}");
          if (fileName === "TrackSwitcherMenu.tsx") {
            expect(getJsxAttrText(n.openingElement.attributes, sf, "aria-label")).toBe(
              "{`Switch song: ${activeTrack.title}`}",
            );
          } else {
            expect(getJsxAttrText(n.openingElement.attributes, sf, "aria-label")).toBe(
              "{`Change difficulty: ${activeChart.difficulty} Lv ${activeChart.meter}`}",
            );
          }

          // Trigger onClick must clear pendingFocusRef.current = null before toggling open
          const onClickAttr = n.openingElement.attributes.properties.find(
            (p): p is ts.JsxAttribute =>
              ts.isJsxAttribute(p) && p.name.getText(sf) === "onClick",
          );
          expect(onClickAttr?.initializer, `${fileName} trigger missing onClick`).toBeDefined();
          const onClickFn = (onClickAttr!.initializer as ts.JsxExpression).expression!;
          expect(ts.isArrowFunction(onClickFn) && ts.isBlock(onClickFn.body)).toBe(true);
          const onClickStmts = ((onClickFn as ts.ArrowFunction).body as ts.Block).statements;
          expect(
            onClickStmts.some((s) => isRefNullReset(s, sf, "pendingFocusRef")),
            `${fileName} trigger onClick must clear pendingFocusRef.current = null`,
          ).toBe(true);

          // Trigger onKeyDown AST: early-return OR-chain guard strictly before ArrowDown/ArrowUp open
          const onKeyDownAttr = n.openingElement.attributes.properties.find(
            (p): p is ts.JsxAttribute =>
              ts.isJsxAttribute(p) && p.name.getText(sf) === "onKeyDown",
          );
          expect(onKeyDownAttr?.initializer, `${fileName} trigger missing onKeyDown`).toBeDefined();
          const kdFn = (onKeyDownAttr!.initializer as ts.JsxExpression).expression!;
          expect(ts.isArrowFunction(kdFn) && ts.isBlock(kdFn.body)).toBe(true);
          const kdStmts = ((kdFn as ts.ArrowFunction).body as ts.Block).statements;
          expect(kdStmts.length).toBeGreaterThanOrEqual(2);
          const guardStmt = kdStmts[0];
          expect(ts.isIfStatement(guardStmt)).toBe(true);
          const guardIf = guardStmt as ts.IfStatement;
          const guardTerms = flattenOrTerms(guardIf.expression, sf);
          for (const requiredGuard of [
            "open",
            "isPlaying",
            "e.defaultPrevented",
            "e.repeat",
            "e.metaKey",
            "e.ctrlKey",
            "e.altKey",
            "e.shiftKey",
          ]) {
            expect(guardTerms, `${fileName} trigger onKeyDown OR-guard missing ${requiredGuard}`).toContain(
              requiredGuard,
            );
          }
          expect(
            ts.isReturnStatement(guardIf.thenStatement) ||
              (ts.isBlock(guardIf.thenStatement) &&
                guardIf.thenStatement.statements.some((s) => ts.isReturnStatement(s))),
          ).toBe(true);

          const openStmt = kdStmts[1];
          expect(ts.isIfStatement(openStmt)).toBe(true);
          const openIf = openStmt as ts.IfStatement;
          const openTerms = flattenOrTerms(openIf.expression, sf);
          expect(openTerms).toEqual(['e.key === "ArrowDown"', 'e.key === "ArrowUp"']);
          expect(ts.isBlock(openIf.thenStatement)).toBe(true);
          const openBodyTexts = (openIf.thenStatement as ts.Block).statements.map((s) =>
            normCode(s, sf),
          );
          expect(openBodyTexts).toContain("e.preventDefault();");
          expect(openBodyTexts).toContain("e.stopPropagation();");
          expect(openBodyTexts).toContain(
            'pendingFocusRef.current = e.key === "ArrowUp" ? "last" : "first";',
          );
          expect(openBodyTexts).toContain("setOpen(true);");
        }

        // Open-focus useEffect AST: guards !open || isPlaying, resets pendingFocusRef in both paths, focuses selected/fallback
        if (
          ts.isCallExpression(n) &&
          n.expression.getText(sf) === "useEffect" &&
          n.arguments.length >= 2 &&
          ts.isArrowFunction(n.arguments[0]) &&
          ts.isBlock(n.arguments[0].body)
        ) {
          const stmts = n.arguments[0].body.statements;
          const first = stmts[0];
          if (
            first &&
            ts.isIfStatement(first) &&
            flattenOrTerms(first.expression, sf).includes("!open") &&
            flattenOrTerms(first.expression, sf).includes("isPlaying")
          ) {
            foundOpenFocusEffect = true;
            expect(ts.isBlock(first.thenStatement)).toBe(true);
            const earlyStmts = (first.thenStatement as ts.Block).statements;
            expect(earlyStmts.some((s) => isRefNullReset(s, sf, "pendingFocusRef"))).toBe(true);
            expect(earlyStmts.some((s) => ts.isReturnStatement(s))).toBe(true);
            expect(stmts.some((s) => isRefNullReset(s, sf, "pendingFocusRef"))).toBe(true);
            const focusIf = stmts.find(
              (s): s is ts.IfStatement =>
                ts.isIfStatement(s) && normCode(s.expression, sf) === "focusTarget !== null",
            );
            expect(focusIf, `${fileName} missing focusTarget !== null block`).toBeDefined();
            const focusBlockText = normCode(focusIf!.thenStatement, sf);
            expect(focusBlockText).toContain('[role="option"]:not(:disabled)');
            expect(focusBlockText).toContain('opt.getAttribute("aria-selected") === "true"');
            expect(focusBlockText).toContain(
              'focusTarget === "last" ? options[options.length - 1] : options[0]',
            );
            expect(focusBlockText).toContain("(selectedOption ?? fallbackOption)?.focus({ preventScroll: true })");
            expect(normCode(n.arguments[1], sf)).toBe("[open, isPlaying]");
          }
        }
        if (
          ts.isVariableDeclaration(n) &&
          ts.isIdentifier(n.name) &&
          n.name.text === "onKeyDown" &&
          n.initializer &&
          ts.isArrowFunction(n.initializer) &&
          ts.isBlock(n.initializer.body) &&
          n.initializer.body.statements.length > 0 &&
          ts.isIfStatement(n.initializer.body.statements[0])
        ) {
          const topGuard = n.initializer.body.statements[0];
          const topGuardTerms = flattenOrTerms(topGuard.expression, sf);
          for (const g of ["e.defaultPrevented", "e.metaKey", "e.ctrlKey", "e.altKey"]) {
            expect(topGuardTerms, `${fileName} onKeyDown missing ${g} guard`).toContain(g);
          }
          expect(topGuardTerms, `${fileName} top guard must not block Arrow repeat`).not.toContain("e.repeat");
          expect(
            ts.isReturnStatement(topGuard.thenStatement) ||
              (ts.isBlock(topGuard.thenStatement) &&
                topGuard.thenStatement.statements.some((s) => ts.isReturnStatement(s))),
          ).toBe(true);
          const escBranch = n.initializer.body.statements.find(
            (s): s is ts.IfStatement =>
              ts.isIfStatement(s) &&
              flattenOrTerms(s.expression, sf).includes('e.key === "Escape"') &&
              flattenOrTerms(s.expression, sf).includes('e.code === "Escape"'),
          );
          expect(escBranch, `${fileName} missing Escape branch in onKeyDown`).toBeDefined();
          expect(normCode(escBranch!.thenStatement, sf)).toContain("if (e.repeat) return;");
          foundWindowOnKeyDown = true;
        }
        ts.forEachChild(n, visitMenu);
      };
      visitMenu(sf);
      expect(foundTrigger, `Missing listbox trigger in ${fileName}`).toBe(true);
      expect(foundControlledList, `Missing controlled <ul id={listId} role="listbox"> in ${fileName}`).toBe(true);
      expect(foundOpenFocusEffect, `Missing open-focus useEffect([open, isPlaying]) in ${fileName}`).toBe(true);
      expect(foundWindowOnKeyDown, `Missing window onKeyDown guard in ${fileName}`).toBe(true);
      expect(cleanSrc, `${fileName} has bare .focus() without preventScroll`).not.toMatch(/\.focus\(\s*\)/);
    }

    const helpClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "ControlsHelpButton.tsx"), "utf-8"),
    );
    const helpSf = ts.createSourceFile(
      "ControlsHelpButton.tsx",
      helpClean,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let foundHelpTrigger = false;
    let foundHelpPanel = false;
    let foundHelpHeading = false;
    let foundHiddenEscapeGuard = false;
    expect(helpClean).toContain("const headingId = useId()");
    expect(helpClean, "ControlsHelpButton has bare .focus() without preventScroll").not.toMatch(/\.focus\(\s*\)/);
    const visitHelp = (n: ts.Node): void => {
      if (
        ts.isJsxElement(n) &&
        n.openingElement.tagName.getText(helpSf) === "h2" &&
        getJsxAttrText(n.openingElement.attributes, helpSf, "id") === "{headingId}"
      ) {
        foundHelpHeading = true;
      }
      if (
        ts.isJsxElement(n) &&
        n.openingElement.tagName.getText(helpSf) === "button" &&
        getJsxAttrText(n.openingElement.attributes, helpSf, "aria-label") === '"Keyboard controls"'
      ) {
        foundHelpTrigger = true;
        expect(getJsxAttrText(n.openingElement.attributes, helpSf, "aria-controls")).toBe(
          "{open ? panelId : undefined}",
        );
      }
      if (
        ts.isJsxElement(n) &&
        n.openingElement.tagName.getText(helpSf) === "div" &&
        getJsxAttrText(n.openingElement.attributes, helpSf, "role") === '"region"' &&
        getJsxAttrText(n.openingElement.attributes, helpSf, "id") === "{panelId}"
      ) {
        expect(getJsxAttrText(n.openingElement.attributes, helpSf, "aria-labelledby")).toBe(
          "{headingId}",
        );
        expect(getJsxAttrText(n.openingElement.attributes, helpSf, "data-controls-help-panel")).toBe(
          '"true"',
        );
        foundHelpPanel = true;
      }
      if (
        ts.isIfStatement(n) &&
        flattenOrTerms(n.expression, helpSf).includes('e.key === "Escape"') &&
        ts.isBlock(n.thenStatement)
      ) {
        const escStmts = n.thenStatement.statements;
        const modGuardIdx = escStmts.findIndex((s) => {
          if (!ts.isIfStatement(s)) return false;
          const hasRet =
            ts.isReturnStatement(s.thenStatement) ||
            (ts.isBlock(s.thenStatement) &&
              s.thenStatement.statements.some((cs) => ts.isReturnStatement(cs)));
          if (!hasRet) return false;
          const terms = flattenOrTerms(s.expression, helpSf);
          return ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey"].every(
            (g) => terms.includes(g),
          );
        });
        const hiddenDeclIdx = escStmts.findIndex((s) =>
          normCode(s, helpSf).includes("rootRef.current.getClientRects().length === 0"),
        );
        const hiddenIfIdx = escStmts.findIndex(
          (s) =>
            ts.isIfStatement(s) &&
            normCode(s.expression, helpSf) === "hidden" &&
            ts.isBlock(s.thenStatement) &&
            s.thenStatement.statements.some((cs) => normCode(cs, helpSf) === "setOpen(false);") &&
            s.thenStatement.statements.some((cs) => ts.isReturnStatement(cs)),
        );
        const preventIdx = escStmts.findIndex((s) => normCode(s, helpSf) === "e.preventDefault();");
        const stopIdx = escStmts.findIndex((s) => normCode(s, helpSf) === "e.stopPropagation();");
        const focusIdx = escStmts.findIndex(
          (s) => normCode(s, helpSf) === "triggerRef.current?.focus({ preventScroll: true });",
        );
        if (
          modGuardIdx >= 0 &&
          hiddenDeclIdx > modGuardIdx &&
          hiddenIfIdx > hiddenDeclIdx &&
          preventIdx > hiddenIfIdx &&
          stopIdx > hiddenIfIdx &&
          focusIdx > hiddenIfIdx
        ) {
          foundHiddenEscapeGuard = true;
        }
      }
      ts.forEachChild(n, visitHelp);
    };
    visitHelp(helpSf);
    expect(foundHelpTrigger, "Missing ControlsHelpButton trigger").toBe(true);
    expect(foundHelpPanel, 'Missing controlled <div id={panelId} role="region">').toBe(true);
    expect(foundHelpHeading, "Missing <h2 id={headingId}> inside ControlsHelpButton").toBe(true);
    expect(foundHiddenEscapeGuard, "ControlsHelpButton Escape handler must guard hidden instances before preventDefault/stopPropagation/focus").toBe(true);

    const topBarClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "chart", "MobilePlayTopBar.tsx"), "utf-8"),
    );
    const topBarSf = ts.createSourceFile(
      "MobilePlayTopBar.tsx",
      topBarClean,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let pauseBtnCount = 0;
    let genericProhibitedAriaLabels = 0;
    let progressValuetextFound = false;
    const visitTopBar = (n: ts.Node): void => {
      if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
        const opening = ts.isJsxElement(n) ? n.openingElement : n;
        const tag = opening.tagName.getText(topBarSf);
        const roleAttr = getJsxAttrText(opening.attributes, topBarSf, "role");
        const isGenericRole =
          roleAttr === null ||
          roleAttr === '"generic"' ||
          roleAttr === '"presentation"' ||
          roleAttr === '"none"';
        if (
          (tag === "span" || tag === "div") &&
          isGenericRole &&
          (hasJsxAttr(opening.attributes, topBarSf, "aria-label") ||
            hasJsxAttr(opening.attributes, topBarSf, "aria-labelledby"))
        ) {
          genericProhibitedAriaLabels += 1;
        }
        if (tag === "div" && roleAttr === '"progressbar"') {
          expect(getJsxAttrText(opening.attributes, topBarSf, "aria-valuemin")).toBe("{0}");
          expect(getJsxAttrText(opening.attributes, topBarSf, "aria-valuemax")).toBe("{maxSec}");
          expect(getJsxAttrText(opening.attributes, topBarSf, "aria-valuenow")).toBe("{clampedNow}");
          expect(getJsxAttrText(opening.attributes, topBarSf, "aria-valuetext")).toBe(
            "{timeValueText}",
          );
          progressValuetextFound = true;
        }
        if (
          tag === "button" &&
          getJsxAttrText(opening.attributes, topBarSf, "aria-label") === '"Pause"'
        ) {
          pauseBtnCount += 1;
          const onClickAttr = opening.attributes.properties.find(
            (p): p is ts.JsxAttribute =>
              ts.isJsxAttribute(p) && p.name.getText(topBarSf) === "onClick",
          );
          expect(onClickAttr?.initializer).toBeDefined();
          const handlerExpr = (onClickAttr!.initializer as ts.JsxExpression).expression!;
          let blurCalls = 0;
          let unguardedBlurCalls = 0;
          const walkPause = (hn: ts.Node, guarded: boolean): void => {
            if (
              ts.isIfStatement(hn) &&
              normCode(hn.expression, topBarSf) === "e.detail > 0"
            ) {
              walkPause(hn.thenStatement, true);
              if (hn.elseStatement) walkPause(hn.elseStatement, guarded);
              return;
            }
            if (
              ts.isCallExpression(hn) &&
              ((ts.isPropertyAccessExpression(hn.expression) &&
                hn.expression.name.text === "blur") ||
                (ts.isElementAccessExpression(hn.expression) &&
                  ts.isStringLiteral(hn.expression.argumentExpression) &&
                  hn.expression.argumentExpression.text === "blur"))
            ) {
              blurCalls += 1;
              if (!guarded) unguardedBlurCalls += 1;
            }
            ts.forEachChild(hn, (c) => walkPause(c, guarded));
          };
          walkPause(handlerExpr, false);
          expect(blurCalls).toBe(1);
          expect(unguardedBlurCalls).toBe(0);
        }
      }
      ts.forEachChild(n, visitTopBar);
    };
    visitTopBar(topBarSf);
    expect(pauseBtnCount).toBe(1);
    expect(genericProhibitedAriaLabels).toBe(0);
    expect(progressValuetextFound).toBe(true);

    // DesktopPauseSongPicker: zero deprecated React 19 MutableRefObject; modifier-guarded ArrowDown/ArrowUp open on listbox trigger
    const songPickerRaw = stripCodeComments(
      fs.readFileSync(
        path.join(WEB_SRC, "components", "chart", "DesktopPauseSongPicker.tsx"),
        "utf-8",
      ),
    );
    expect(songPickerRaw).not.toContain("MutableRefObject");
    const songPickerSf = ts.createSourceFile(
      "DesktopPauseSongPicker.tsx",
      songPickerRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const hasTopReturn = (st: ts.Statement): boolean =>
      ts.isReturnStatement(st) ||
      (ts.isBlock(st) && st.statements.some((inner) => ts.isReturnStatement(inner)));
    const flattenAndTermsLocal = (expr: ts.Expression): string[] => {
      if (ts.isParenthesizedExpression(expr)) return flattenAndTermsLocal(expr.expression);
      if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
        return [...flattenAndTermsLocal(expr.left), ...flattenAndTermsLocal(expr.right)];
      }
      return [normCode(expr, songPickerSf)];
    };
    let songPickerTriggersChecked = 0;
    const visitPicker = (n: ts.Node): void => {
      if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
        const open = ts.isJsxElement(n) ? n.openingElement : n;
        if (
          open.tagName.getText(songPickerSf) === "button" &&
          getJsxAttrText(open.attributes, songPickerSf, "aria-haspopup") === '"listbox"'
        ) {
          const kdAttr = open.attributes.properties.find(
            (p): p is ts.JsxAttribute =>
              ts.isJsxAttribute(p) && p.name.getText(songPickerSf) === "onKeyDown",
          );
          expect(kdAttr, "DesktopPauseSongPicker trigger missing onKeyDown").toBeDefined();
          expect(
            kdAttr?.initializer &&
              ts.isJsxExpression(kdAttr.initializer) &&
              kdAttr.initializer.expression &&
              ts.isArrowFunction(kdAttr.initializer.expression) &&
              ts.isBlock(kdAttr.initializer.expression.body),
          ).toBe(true);
          const stmts = (
            ((kdAttr!.initializer as ts.JsxExpression).expression as ts.ArrowFunction)
              .body as ts.Block
          ).statements;
          const modIdx = stmts.findIndex((s) => {
            if (!ts.isIfStatement(s) || !hasTopReturn(s.thenStatement)) return false;
            const terms = flattenOrTerms(s.expression, songPickerSf);
            return ["e.defaultPrevented", "e.metaKey", "e.ctrlKey", "e.altKey"].every((t) =>
              terms.includes(t),
            );
          });
          const openIdx = stmts.findIndex((s) => {
            if (!ts.isIfStatement(s)) return false;
            const andTerms = flattenAndTermsLocal(s.expression);
            if (!andTerms.includes("!songMenuOpen")) return false;
            let hasArrowOr = false;
            const inspect = (en: ts.Node): void => {
              if (ts.isBinaryExpression(en) && en.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
                const orTerms = flattenOrTerms(en, songPickerSf);
                if (orTerms.includes('e.code === "ArrowDown"') && orTerms.includes('e.code === "ArrowUp"')) {
                  hasArrowOr = true;
                }
              }
              ts.forEachChild(en, inspect);
            };
            inspect(s.expression);
            return hasArrowOr;
          });
          expect(modIdx).toBeGreaterThanOrEqual(0);
          expect(openIdx).toBeGreaterThan(modIdx);
          songPickerTriggersChecked += 1;
        }
      }
      ts.forEachChild(n, visitPicker);
    };
    visitPicker(songPickerSf);
    expect(songPickerTriggersChecked).toBe(1);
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
