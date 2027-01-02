import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";

const DESKTOP_DIR = path.resolve(process.cwd(), "desktop");

function collectDesktopFiles(dir = DESKTOP_DIR): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectDesktopFiles(full));
    } else if (/\.(?:tsx|ts|html)$/.test(entry.name)) {
      results.push({
        relPath: path.relative(process.cwd(), full),
        content: fs.readFileSync(full, "utf-8"),
      });
    }
  }
  return results;
}

function stripComments(source: string): string {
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

describe("Desktop Studio UI copy hygiene", () => {
  it("bans alternative game names, raw CLI flags, internal ML jargon, and em-dashes", () => {
    const forbidden: Array<[string, RegExp]> = [
      ["ITGmania", /\bITGmania\b/i],
      ["OutFox", /\bOutFox\b/i],
      ["raw CLI flag", /--(?:intro_notes|intro_holds|beat_tracker|snap_beats|roll_threshold|target_density|output_dir|audio_path)\b/],
      ["MERT", /\bMERT\b/],
      ["DDCL", /\bDDCL\b/],
      ["ITGPT", /\bITGPT\b/],
      ["evF1", /\bevF1\b/i],
      ["simfile", /(?<!\b(?:const|let|var)\s+)\bsimfiles?\b(?!\.[a-zA-Z_$]|\s*[:=])/i],
      ["em-dash", /—/],
      ["browser popup", /\b(?:window\.)?(?:alert|confirm|prompt)\s*\(/],
      ["Documents auto-fill", /Documents\/StepMania/i],
      ["ambiguous Default preset label", /label:\s*["']Default["']/],
      ["legacy Starter preset label", /label:\s*["']Starter["']/],
      ["inconsistent Studio Best label", /\bStudio Best\b/],
      ["redundant Offline preset status", /\bOffline\s*✓|\bReady offline\b/i],
      ["hardcoded RTX 2080 GPU string", /\b(?:RTX|GTX)\s*2080\b/i],
      ["misleading 5-Diff Pack label", /\b5-Diff Pack\b/i],
      ["removed legacy peak picking label", /\bLegacy Peak Picking\b/i],
      ["removed raw .txt export label", /\bSave \.txt\b/i],
      ["removed raw onset threshold slider", /\bOnset Threshold\b/i],
      ["removed raw roll threshold slider", /\bRoll Threshold\b/i],
      ["backend Cloud GPU leak", /\bcloud[\s-]+GPUs?\b/i],
      ["user-facing PyTorch leak", /\bPyTorch\b/i],
      ["raw HTTP status code in template", /\$\{[^}]*\b(?:res|response|createRes|pollRes)\.(?:status|statusText)\b[^}]*\}/],
      ["concatenated HTTP status code", /["'(]\s*\+\s*(?:String\()?\s*(?:res|response|createRes|pollRes)\.(?:status|statusText)\b/],
      ["online generation jargon", /["'`][^"'`\n]*\bonline generation\b[^"'`\n]*["'`]/i],
      ["internal onset/checkpoint tooltip jargon", /\bonset and arrow checkpoints\b/i],
      [
        "ambiguous upload privacy wording",
        /\b(?:Your\s+)?(?:audio|files?|songs?|uploads?)\s+(?:is|are|isn['’]t|aren['’]t|gets?|will\s+be)\s+(?:(?:immediately|automatically|never|not)\s+)?(?:removed|kept|saved|stored|deleted|erased|wiped)(?:\s+online)?\b|\bnever\s+stored\s+online\b/i,
      ],
    ];

    const files = collectDesktopFiles();
    expect(files.length).toBeGreaterThanOrEqual(8);

    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      for (const [label, re] of forbidden) {
        expect(
          cleaned,
          `Forbidden "${label}" found in ${relPath}`,
        ).not.toMatch(re);
      }
    }
  });

  it("bans wordy AI-slop filler sentences in desktop UI files", () => {
    const fillerPatterns: Array<[string, RegExp]> = [
      ["welcome to", /\bwelcome to\b/i],
      ["please select", /\bplease select\b/i],
      ["get started by", /\bget started by\b/i],
      ["click here to", /\bclick here to\b/i],
      ["seamlessly", /\bseamlessly\b/i],
      ["effortlessly", /\beffortlessly\b/i],
      ["powered by ai", /\bpowered by ai\b/i],
    ];

    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
      for (const [label, re] of fillerPatterns) {
        expect(
          cleaned,
          `Verbose filler "${label}" leaked into ${relPath}`,
        ).not.toMatch(re);
      }
    }
  });

  it("ensures desktop range sliders use bare min-w-0 and w-full", () => {
    let rangeCount = 0;
    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
      for (const tag of extractJsxTags(cleaned, "input")) {
        if (!/(?:^|\s)type=(?:["']range["']|\{\s*["'`]range["'`]\s*\})/.test(tag)) {
          continue;
        }
        rangeCount += 1;
        expect(tag, `Range slider missing min-w-0 in ${relPath}: ${tag}`).toMatch(
          /\bmin-w-0\b/,
        );
        expect(tag, `Range slider missing w-full in ${relPath}: ${tag}`).toMatch(
          /\bw-full\b/,
        );
      }
    }
    expect(rangeCount).toBeGreaterThanOrEqual(0);
  });

  it("ensures top-level tablist never uses overflow-x-auto without shrink-0", () => {
    const tablistRe = /<[a-zA-Z]+\b[^>]*role=["']tablist["'][^>]*>/g;
    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
      for (const tag of cleaned.match(tablistRe) ?? []) {
        if (/\boverflow-x-auto\b/.test(tag)) {
          expect(tag, `Tablist in ${relPath} clips without shrink-0: ${tag}`).toMatch(
            /\bshrink-0\b/,
          );
        }
      }
    }
  });

  it("bans static native browser title tooltips in favor of the custom Tooltip component", () => {
    // Allow dynamic truncation titles (e.g. title={outputDir || undefined}),
    // but ban literal static title="..." strings on Desktop Studio JSX controls.
    const staticTitleRe = /\btitle\s*=\s*"[^"]+"/;
    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `Use <Tooltip> instead of native browser title="..." in ${relPath}`,
      ).not.toMatch(staticTitleRe);
    }
  });

  it("bans opposing independent absolute left/right corner overlays across Desktop Studio", () => {
    const classLiteralRe =
      /\bclass(?:Name)?\s*=\s*(?:"([^"]+)"|'([^']+)'|\{`([^`]+)`\})/g;

    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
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

  it("enforces >=12px readable typography across Desktop Studio and lazy-splits heavy overlays/player chunks", () => {
    const files = collectDesktopFiles();
    expect(files.length).toBeGreaterThanOrEqual(8);

    const sub12PxRe = /\btext-\[(?:[1-9]|1[01])(?:\.\d+)?px\]/;
    const sub12RemRe = /\btext-\[0?\.(?:[0-6]\d*|7[0-4]?\d*)rem\]/;

    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `Sub-12px px typography token found in ${relPath}`,
      ).not.toMatch(sub12PxRe);
      expect(
        cleaned,
        `Sub-12px rem typography token found in ${relPath}`,
      ).not.toMatch(sub12RemRe);
    }

    const studioSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "StudioView.tsx"), "utf-8"),
    );
    expect(studioSrc).toContain('import("../../src/components/chart/ChartPreviewer")');
    expect(studioSrc).not.toMatch(/^\s*import\s+ChartPreviewer\b/m);

    const quickPolishSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QuickPolish.tsx"), "utf-8"),
    );
    expect(quickPolishSrc).toContain('import("./EditChartModal")');
    expect(quickPolishSrc).not.toMatch(/^\s*import\s*\{[^}]*EditChartModal/m);

    const appSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "DesktopApp.tsx"), "utf-8"),
    );
    expect(appSrc).toContain('import("./components/OnlineVerifyModal")');
    expect(appSrc).not.toMatch(/^\s*import\s*\{[^}]*OnlineVerifyModal/m);
    expect(appSrc).toContain("lazyQueueView.reset()");
    expect(appSrc).toContain("lazyModelsView.reset()");
    expect(appSrc).toContain("lazyConsoleLogsDrawer.reset()");
    expect(appSrc).toContain("lazyWalkthroughOverlay.reset()");
    expect(appSrc).toContain("lazyOnlineVerifyModal.reset()");

    const previewerSrc = stripComments(
      fs.readFileSync(
        path.resolve(DESKTOP_DIR, "..", "src", "components", "chart", "ChartPreviewer.tsx"),
        "utf-8",
      ),
    );
    expect(previewerSrc).toContain('await import("./SmPackager")');
    expect(previewerSrc).toContain('import("./ChartPauseOverlay")');
    expect(previewerSrc).toContain('import("./ChartResultsOverlay")');
    expect(previewerSrc).not.toMatch(/^\s*import\s+(?!type\b)[^;]*from\s+["']\.\/SmPackager["']/m);
    expect(previewerSrc).not.toMatch(/^\s*import\s+(?!type\b)[^;]*from\s+["']\.\/ChartPauseOverlay["']/m);
    expect(previewerSrc).not.toMatch(/^\s*import\s+(?!type\b)[^;]*from\s+["']\.\/ChartResultsOverlay["']/m);

    const widgetSrc = stripComments(
      fs.readFileSync(
        path.resolve(DESKTOP_DIR, "..", "src", "components", "StudioWidget.tsx"),
        "utf-8",
      ),
    );
    expect(widgetSrc).toContain('import("./LiveGenerator")');
    expect(widgetSrc).not.toMatch(/^\s*import\s+LiveGenerator\b/m);
  });

  it("brands Desktop Studio window title and top bar cleanly for nightly builds", () => {
    const appSrc = fs.readFileSync(
      path.resolve(DESKTOP_DIR, "DesktopApp.tsx"),
      "utf-8",
    );
    expect(appSrc).toContain('document.title = isNightly ? "StepCOVNet Nightly" : "StepCOVNet"');
    expect(appSrc).toContain("release_channel");
    expect(appSrc).toMatch(/isNightly\s*&&[\s\S]*?>\s*Nightly\s*</);
  });

  it("keeps 2-pane Studio side-by-side at MIN_WINDOW_SIZE (940x640) and unifies Desktop Studio HIG heights", () => {
    const studioSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "StudioView.tsx"), "utf-8"),
    );
    expect(studioSrc).toContain("flex-col md:flex-row");
    expect(studioSrc).not.toContain("flex-col lg:flex-row");
    expect(studioSrc).toContain("flex-none md:flex-1 min-w-0 md:min-h-0");
    expect(studioSrc).toContain("md:overflow-y-auto");
    expect(studioSrc).toContain("my-auto w-full");
    expect(studioSrc).not.toMatch(/h-full[^"]*justify-center/);
    expect(studioSrc).toContain('stroke={active ? "#10B981" : "#64748B"}');
    expect(studioSrc).toMatch(
      /aria-expanded=\{advancedOpen\}[\s\S]{0,180}min-h-\[32px\]/,
    );

    const modelsRootSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ModelsView.tsx"), "utf-8"),
    );
    const modelsModuleFiles = [
      "ModelsView.tsx",
      "ModelsEngineCard.tsx",
      "ModelsPresetsSection.tsx",
      "ModelsStorageCard.tsx",
    ] as const;
    const modelsSrc = modelsModuleFiles
      .map((file) =>
        stripComments(
          fs.readFileSync(path.resolve(DESKTOP_DIR, "components", file), "utf-8"),
        ),
      )
      .join("\n");
    // Inspect EVERY <button> tag across ModelsView + extracted cards via brace-aware extraction.
    const modelsButtons = extractJsxTags(modelsSrc, "button");
    expect(modelsButtons.length).toBeGreaterThanOrEqual(15);
    for (const btnTag of modelsButtons) {
      expect(
        btnTag,
        `ModelsView button uses vertical padding instead of fixed h-8/h-7: ${btnTag}`,
      ).not.toMatch(/\bpy-(?:1\.5|2)\b/);
      expect(
        btnTag,
        `ModelsView button missing explicit h-7 or h-8 height: ${btnTag}`,
      ).toMatch(/\bh-[78]\b/);
    }

    const quickPolishSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QuickPolish.tsx"), "utf-8"),
    );
    expect(quickPolishSrc).not.toContain("xl:h-8");
    expect(quickPolishSrc).toMatch(/side=\{showRegenerate \? "top" : "right"\}[\s\S]{0,140}Edit song details/);

    const hwSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "HardwareMenu.tsx"), "utf-8"),
    );
    expect(hwSrc).not.toContain("hidden min-[420px]:inline");
    expect(
      extractJsxTags(hwSrc, "div").some(
        (t) =>
          t.includes("ref={containerRef}") &&
          t.includes('className="relative min-w-0"'),
      ),
    ).toBe(true);
    expect(hwSrc).toContain('className="inline-flex max-w-full min-w-0"');
    const hwTooltipMatch = hwSrc.match(/<Tooltip[\s\S]*?aria-label="Hardware and memory controls"/);
    expect(hwTooltipMatch, "Missing HardwareMenu trigger Tooltip").not.toBeNull();
    expect(hwTooltipMatch![0]).toContain('side="bottom"');
    expect(hwTooltipMatch![0]).not.toMatch(/\b(?:Compute device|VRAM)\b/i);
    expect(hwTooltipMatch![0]).toContain("Online mode");
    expect(hwTooltipMatch![0]).toContain("Offline setup & hardware");
    expect(hwSrc).not.toContain("Compute device");

    const logsSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ConsoleLogsDrawer.tsx"), "utf-8"),
    );
    expect(logsSrc).toContain("h-[min(18rem,36vh)] min-h-[168px]");

    const editModalModuleFiles = [
      "EditChartModal.tsx",
      "EditChartMetadataSection.tsx",
      "EditChartArtworkSection.tsx",
    ] as const;
    const editModalSrc = editModalModuleFiles
      .map((file) =>
        stripComments(
          fs.readFileSync(path.resolve(DESKTOP_DIR, "components", file), "utf-8"),
        ),
      )
      .join("\n");
    expect(editModalSrc).toContain('e.key === "Tab"');
    expect(editModalSrc).toContain("active === dialogRef.current");
    expect(editModalSrc).toContain('child.setAttribute("inert", "")');
    expect(editModalSrc).toContain("max-h-full");
    expect(editModalSrc).not.toContain("max-h-[94vh]");

    const previewerSrc = stripComments(
      fs.readFileSync(
        path.resolve(DESKTOP_DIR, "..", "src", "components", "chart", "ChartPreviewer.tsx"),
        "utf-8",
      ),
    );
    expect(previewerSrc).toContain("flex-wrap sm:flex-nowrap items-center justify-between gap-x-3 gap-y-2");
    expect(previewerSrc).toContain("flex-1 min-h-[220px] xl:min-h-[320px]");

    // Ban forbidden middle-dot chains (3+ dot-separated segments) across Desktop Studio
    for (const { relPath, content } of collectDesktopFiles()) {
      expect(
        stripComments(content),
        `Forbidden middle-dot chain found in ${relPath}; render discrete mono pills instead`,
      ).not.toMatch(/\b[A-Za-z0-9]+\s*·\s*[A-Za-z0-9]+\s*·\s*[A-Za-z0-9]+\b/);
    }

    // Lock unified 2x2 hairline telemetry grid in GrooveRadar sidebar (no 4-box card wall),
    // clamped numeric 5-axis aria-label summary wired to <svg>, and AAA #FF8FA3 validity error badge
    const radarSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "GrooveRadar.tsx"), "utf-8"),
    );
    expect(radarSrc).toMatch(/overflow-hidden\s+grid\s+grid-cols-2/);
    expect(radarSrc).toMatch(
      /const\s+radarSummary\s*=\s*RADAR_AXES\.map\([\s\S]*?clampRadarValue\(radar\[axis\.key\]\)/,
    );
    expect(
      extractJsxTags(radarSrc, "svg").some(
        (t) => t.includes('role="img"') && t.includes("radarSummary"),
      ),
    ).toBe(true);
    expect(
      extractJsxTags(radarSrc, "span").some((t) => {
        const errorBranch = t.match(/:\s*"([^"]+)"/)?.[1] ?? "";
        const toks = new Set(errorBranch.split(/\s+/).filter(Boolean));
        return (
          t.includes("errorCount === 0") &&
          toks.has("border-[#FF3B5C]/45") &&
          toks.has("bg-[#FF3B5C]/10") &&
          toks.has("text-[#FF8FA3]")
        );
      }),
    ).toBe(true);

    // Lock QueueView 3-part workflow (scoped region instead of page-level footer, no unsafe h-full center)
    const queueSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QueueView.tsx"), "utf-8"),
    );
    expect(queueSrc).toContain('role="region"');
    expect(queueSrc).toContain('role="status"');
    expect(queueSrc).not.toMatch(/<footer\b/);
    expect(queueSrc).not.toMatch(/h-full[^"]*justify-center/);
    expect(queueSrc).not.toMatch(/(?:placeholder:)?text-\[#64748B\]/);

    // Lock ModelsView WCAG AA contrast, canonical palette (no reserved architecture #818CF8), and distinct destructive borders
    expect(modelsSrc).not.toMatch(/(?:placeholder:)?text-\[#64748B\]/);
    expect(modelsSrc).not.toContain("#818CF8");
    expect(modelsSrc).toContain("border-[#FF3B5C]/25");

    // Lock semantic <ul aria-label="Supported audio formats"> (bounded to exact <ul> tag) and zero marketing pitch strips across Desktop Studio
    expect(
      extractJsxTags(studioSrc, "ul").some((t) =>
        t.includes('aria-label="Supported audio formats"'),
      ),
    ).toBe(true);
    expect(
      extractJsxTags(queueSrc, "ul").some((t) =>
        t.includes('aria-label="Supported audio formats"'),
      ),
    ).toBe(true);
    expect(studioSrc).not.toMatch(/<div[^>]*aria-label="Supported audio formats"/);
    expect(queueSrc).not.toMatch(/<div[^>]*aria-label="Supported audio formats"/);
    for (const toolSrc of [studioSrc, queueSrc, modelsSrc]) {
      expect(toolSrc).not.toMatch(/\b(?:Any song|Beat-synced|5 levels)\b/i);
      expect(toolSrc).not.toMatch(/>\s*(?:0[1-3]|\{\s*["'`]0[1-3]["'`]\s*\})\s*</);
    }

    // Lock EditChartModal unified divide-y Artwork container + WCAG AA contrast & ConsoleLogsDrawer timestamp contrast
    expect(editModalSrc).toContain("divide-y divide-white/[0.06]");
    expect(editModalSrc).not.toMatch(/(?:placeholder:)?text-\[#(?:475569|64748B)\]/);
    expect(logsSrc).not.toMatch(/(?:placeholder:)?text-\[#(?:475569|64748B)\]/);
    expect(logsSrc).toContain('placeholder="Filter logs"');
    expect(logsSrc).toContain("copyTextWithFallback");

    // Lock Tailwind v4 @source coverage of ../src/lib so LazyChunkBoundary's `contents` & overlay utilities always compile
    const desktopCss = fs.readFileSync(
      path.resolve(DESKTOP_DIR, "desktop.css"),
      "utf-8",
    );
    expect(desktopCss).toContain('@source "../src/lib";');

    // Lock WalkthroughOverlay calm obsidian card, 28px step-dot hit targets, SVG close button,
    // uniform h-8 footer, valid <div role="dialog"> semantics, and deduped sr-only live region
    const walkthroughSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "WalkthroughOverlay.tsx"), "utf-8"),
    );
    expect(walkthroughSrc).not.toContain("border-[#38BDF8]");
    expect(walkthroughSrc).toContain("min-w-[24px] h-7 px-1 inline-flex items-center");
    expect(walkthroughSrc).toContain("w-7 h-7");
    expect(walkthroughSrc).toContain("h-8 px-2.5");
    expect(walkthroughSrc).toContain("h-8 px-3.5");
    expect(walkthroughSrc).toMatch(/const\s+titleId\s*=\s*useId\(\)/);
    expect(walkthroughSrc).toMatch(/const\s+hintId\s*=\s*useId\(\)/);
    expect(
      extractJsxTags(walkthroughSrc, "aside").some((t) => t.includes('role="dialog"')),
    ).toBe(false);
    expect(
      extractJsxTags(walkthroughSrc, "div").some(
        (t) =>
          t.includes('role="dialog"') &&
          t.includes('aria-modal="false"') &&
          t.includes("aria-labelledby={titleId}") &&
          t.includes("aria-describedby={hintId}"),
      ),
    ).toBe(true);
    expect(
      extractJsxTags(walkthroughSrc, "h2").some((t) => t.includes("id={titleId}")),
    ).toBe(true);
    expect(
      extractJsxTags(walkthroughSrc, "p").some((t) => t.includes("id={hintId}")),
    ).toBe(true);
    expect(walkthroughSrc).toMatch(
      /<h2\b[^>]*id=\{titleId\}[^>]*>\s*<span\s+className="sr-only">\s*Walkthrough step/,
    );
    expect(
      extractJsxTags(walkthroughSrc, "div").some(
        (t) =>
          t.includes('role="status"') &&
          t.includes('aria-live="polite"') &&
          t.includes('aria-atomic="true"') &&
          t.includes('className="sr-only"'),
      ),
    ).toBe(true);

    // Lock HelpMenu monochrome static icons and guarded ArrowDown/ArrowUp roving keyboard navigation
    const helpSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "HelpMenu.tsx"), "utf-8"),
    );
    expect(helpSrc).not.toContain("text-[#38BDF8]");
    expect(helpSrc).toContain('e.key === "ArrowDown"');
    expect(helpSrc).toContain('e.key === "ArrowUp"');
    expect(helpSrc).toContain("!e.metaKey &&");
    expect(helpSrc).toContain("target.isContentEditable");
    expect(helpSrc).toContain("!containerRef.current.contains(target)");

    // Lock HardwareMenu unified header status dot (no invisible slate-600), tactile Force CPU switch, and calm obsidian buttons
    expect(hwSrc).not.toContain("#475569");
    expect(hwSrc).not.toContain("border-[#38BDF8]");
    expect(hwSrc).toContain("peer sr-only");
    expect(hwSrc).toContain('role="switch"');

    // Lock ChartResultsOverlay tactile mobile Next song button and uniform Holds/Notes Hit label contrast
    const resultsSrc = stripComments(
      fs.readFileSync(
        path.resolve(DESKTOP_DIR, "..", "src", "components", "chart", "ChartResultsOverlay.tsx"),
        "utf-8",
      ),
    );
    expect(resultsSrc).toContain("bg-[#0B0F18] border border-white/[0.1]");
    expect(resultsSrc).toContain("grid grid-cols-2 py-3 border-y border-white/[0.08]");

    // Lock WalkthroughStagePreview zero competing #2563EB buttons, canonical #FF3B5C Down lane,
    // uniform difficulty pill borders, accessible role="img" summary, and calm obsidian frame
    const stagePreviewSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "WalkthroughStagePreview.tsx"), "utf-8"),
    );
    expect(stagePreviewSrc).not.toContain("#2563EB");
    expect(stagePreviewSrc).not.toContain("#F43F5E");
    expect(stagePreviewSrc).toContain('role="img"');
    expect(stagePreviewSrc).toContain("border-transparent text-[#94A3B8] font-medium");
    expect(stagePreviewSrc).toContain("bg-[#FF3B5C]/15 border-[#FF3B5C]/35 text-[#FF6B84] font-semibold");
    expect(stagePreviewSrc).toContain("Lv 8");
    expect(stagePreviewSrc).toContain("border-[#38BDF8]/65 bg-[#38BDF8]/12");
    expect(stagePreviewSrc).not.toMatch(/sc-instrument[\s\S]{0,120}border-\[#38BDF8\]/);

    // Lock RecentChartsMenu canonical #1E293B active row, #34D399 dot, 28px SVG close icon,
    // aria-current, explicit triggerRef + tooltip-aware Escape, last-item sibling focus handoff,
    // container onBlur, and focus-visible rings on all buttons
    const recentSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "RecentChartsMenu.tsx"), "utf-8"),
    );
    expect(recentSrc).toContain("border-white/[0.16] bg-[#1E293B]");
    expect(recentSrc).toContain("bg-[#34D399]");
    expect(recentSrc).toContain('aria-current={isActive ? "true" : undefined}');
    expect(recentSrc).toContain("triggerRef.current?.focus({ preventScroll: true })");
    expect(recentSrc).toContain("!e.currentTarget.contains(e.relatedTarget)");
    expect(recentSrc).toContain('[role="tooltip"]');
    expect(recentSrc).toContain("e.defaultPrevented || e.repeat");
    expect(recentSrc).toContain("querySelectorAll<HTMLButtonElement>");
    expect(recentSrc).toContain("!containerRef.current?.contains(btn)");
    expect(recentSrc).not.toContain("border-[#38BDF8]");
    expect(recentSrc).not.toContain("×");
    const recentButtons = extractJsxTags(recentSrc, "button");
    expect(recentButtons.length).toBeGreaterThanOrEqual(4);
    for (const btnTag of recentButtons) {
      expect(btnTag, `RecentChartsMenu button missing focus-visible ring: ${btnTag}`).toContain(
        "focus-visible:ring-",
      );
    }
    const removeBtn = recentButtons.find((tag) => tag.includes("from recent"));
    expect(removeBtn, "Missing Remove button in RecentChartsMenu").toBeDefined();
    expect(removeBtn).toContain("w-7 h-7");
    const removeBtnStart = recentSrc.indexOf(removeBtn!);
    const removeBtnEnd = recentSrc.indexOf("</button>", removeBtnStart);
    expect(recentSrc.slice(removeBtnStart, removeBtnEnd)).toContain("<svg");

    // Lock ConsoleLogsDrawer visibility-checked Escape guard behind open modals/menus/popovers/tooltips/inline play
    // plus SVG close icon and focus-visible rings on all buttons
    expect(logsSrc).toContain('[data-controls-help-panel="true"]');
    expect(
      fs.readFileSync(
        path.resolve(DESKTOP_DIR, "..", "src", "components", "chart", "ControlsHelpButton.tsx"),
        "utf-8",
      ),
    ).toContain('data-controls-help-panel="true"');
    expect(logsSrc).toContain('[data-play-escape-active="true"]');
    expect(logsSrc).toContain("getClientRects().length > 0");
    expect(logsSrc).toContain("e.defaultPrevented || e.repeat");
    expect(logsSrc).not.toContain("×");
    const logsButtons = extractJsxTags(logsSrc, "button");
    expect(logsButtons.length).toBeGreaterThanOrEqual(5);
    const logsCloseBtn = logsButtons.find((tag) => tag.includes("Close console logs"));
    expect(logsCloseBtn, "Missing Close button in ConsoleLogsDrawer").toBeDefined();
    const logsCloseStart = logsSrc.indexOf(logsCloseBtn!);
    const logsCloseEnd = logsSrc.indexOf("</button>", logsCloseStart);
    expect(logsSrc.slice(logsCloseStart, logsCloseEnd)).toContain("<svg");
    expect(previewerSrc).toContain("data-play-escape-active=");
    for (const btnTag of logsButtons) {
      expect(btnTag, `ConsoleLogsDrawer button missing focus-visible ring: ${btnTag}`).toContain(
        "focus-visible:ring-",
      );
    }

    // Lock QuickPolish calm obsidian Regenerate hover and keyboard focus-visible rings on EVERY button
    expect(quickPolishSrc).not.toContain("hover:text-[#7DD3FC]");
    const quickPolishButtons = extractJsxTags(quickPolishSrc, "button");
    expect(quickPolishButtons.length).toBeGreaterThanOrEqual(5);
    for (const btnTag of quickPolishButtons) {
      expect(btnTag, `QuickPolish button missing focus-visible ring: ${btnTag}`).toContain(
        "focus-visible:ring-",
      );
    }
    const regenBtn = quickPolishButtons.find((tag) => tag.includes("onRegenerate"));
    expect(regenBtn, "Missing Regenerate button in QuickPolish").toBeDefined();
    expect(regenBtn).not.toContain("hover:border-[#38BDF8]");

    // Lock WaveformPlayer obsidian preview toggle (Generate stays sole #2563EB CTA),
    // pointer-capture drag scrubbing + multi-touch/reset guards, Home/End ARIA slider + valuetext,
    // focus-visible rings on both button and slider, and WCAG AA time separator
    const waveformSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "WaveformPlayer.tsx"), "utf-8"),
    );
    expect(waveformSrc).not.toContain("btn-accent");
    expect(waveformSrc).not.toContain("#475569");
    expect(waveformSrc).toContain("setPointerCapture");
    expect(waveformSrc).toContain("releasePointerCapture");
    expect(waveformSrc).toContain("scrubbingPointerIdRef.current !== null");
    expect(waveformSrc).toContain("scrubbingPointerIdRef.current = null");
    expect(waveformSrc).toContain("onPointerMove={handlePointerMove}");
    expect(waveformSrc).toContain("onLostPointerCapture={handlePointerUpOrCancel}");
    expect(waveformSrc).toContain("touch-none");
    expect(waveformSrc).toContain('e.key === "Home"');
    expect(waveformSrc).toContain('e.key === "End"');
    expect(waveformSrc).toContain("Number.isFinite(audio.currentTime) ? audio.currentTime : nextSec");
    expect(waveformSrc).toContain("`${formatDurationSec(currentTime)} of ${formatDurationSec(duration)}`");
    const waveformButtons = extractJsxTags(waveformSrc, "button");
    expect(waveformButtons.length).toBeGreaterThanOrEqual(1);
    for (const btnTag of waveformButtons) {
      expect(btnTag).toContain("focus-visible:ring-[#38BDF8]/70");
    }
    expect(waveformSrc.match(/focus-visible:ring-\[#38BDF8\]\/70/g)?.length ?? 0).toBeGreaterThanOrEqual(2);

    // Lock EditChartModal typographic minus (−5), monochrome offset input, calm Choose hover, and focus-visible rings on ALL buttons
    expect(editModalSrc).toContain("−5");
    expect(editModalSrc).not.toMatch(/>\s*-5\s*</);
    expect(editModalSrc).not.toContain("text-[#38BDF8]");
    expect(editModalSrc).not.toContain("hover:border-[#38BDF8]");
    const editModalButtons = extractJsxTags(editModalSrc, "button");
    expect(editModalButtons.length).toBeGreaterThanOrEqual(8);
    for (const btnTag of editModalButtons) {
      expect(btnTag, `EditChartModal button missing focus-visible ring: ${btnTag}`).toContain(
        "focus-visible:ring-",
      );
    }

    // Lock repo-wide Desktop Studio zero raw × close/remove buttons (use crisp inline SVG icons instead)
    // and WCAG 2.4.7: every focus-visible:outline-none must pair a focus-visible:ring-* or border
    for (const { relPath, content } of collectDesktopFiles()) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `Raw Unicode × close/remove glyph found in ${relPath}; render an inline SVG close icon instead`,
      ).not.toMatch(
        />\s*(?:×|\{\s*["'](?:×|\\u00[dD]7)["']\s*\}|&times;|&#0*215;|&#x0*[dD]7;)\s*</,
      );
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

    // Lock StudioView calm obsidian Recent card + Drop hover, monochrome BPM/track tiles,
    // WAI-ARIA roving tablist keyboard navigation, and tactile switch with ring-offset
    expect(studioSrc).not.toContain("#101624");
    expect(studioSrc).not.toContain("#0E1422");
    expect(studioSrc).toContain('role="switch"');
    expect(studioSrc).toContain("peer sr-only");
    expect(studioSrc).toContain("peer-focus-visible:ring-offset-1 peer-focus-visible:ring-offset-[#0C1019]");
    const studioTabs = extractJsxTags(studioSrc, "button").filter((t) =>
      t.includes('role="tab"'),
    );
    expect(studioTabs.length).toBe(2);
    for (const tabTag of studioTabs) {
      expect(tabTag, `StudioView tab missing roving tabIndex: ${tabTag}`).toContain("tabIndex={");
      expect(tabTag, `StudioView tab missing focus-visible ring: ${tabTag}`).toContain(
        "focus-visible:ring-",
      );
    }
    const studioTablists = extractJsxTags(studioSrc, "div").filter((t) =>
      t.includes('role="tablist"'),
    );
    expect(studioTablists.length).toBe(1);
    for (const key of ['"ArrowRight"', '"ArrowLeft"', '"Home"', '"End"', "metaKey", ".focus()"]) {
      expect(studioTablists[0]).toContain(key);
    }

    // Lock DesktopApp top workspace tablist roving tabindex + keyboard navigation and h-8 Update pill parity
    const desktopAppSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "DesktopApp.tsx"), "utf-8"),
    );
    const appTabs = extractJsxTags(desktopAppSrc, "button").filter((t) =>
      t.includes('role="tab"'),
    );
    expect(appTabs.length).toBeGreaterThanOrEqual(1);
    for (const tabTag of appTabs) {
      expect(tabTag).toContain("tabIndex={active ? 0 : -1}");
      expect(tabTag).toContain("focus-visible:ring-");
      expect(tabTag).toContain("id={`workspace-tab-${tab.id}`}");
      expect(tabTag).toContain("aria-controls={active ? `workspace-panel-${tab.id}` : undefined}");
    }
    expect(studioSrc).toContain('role="tabpanel"');
    expect(studioSrc).toContain('id="workspace-panel-studio"');
    expect(studioSrc).toContain('aria-labelledby="workspace-tab-studio"');
    expect(studioSrc).toContain('sidebarTab === "chart" ? "studio-sidebar-panel-chart" : undefined');
    expect(studioSrc).toContain('? "studio-sidebar-panel-generate"');
    expect(studioSrc).toContain('id="studio-sidebar-panel-chart"');
    expect(studioSrc).toContain('"studio-sidebar-panel-generate"');
    expect(studioSrc).toContain('"studio-sidebar-tab-generate"');
    expect(studioSrc).not.toMatch(/<fieldset[^>]*role=/);

    // Lock QueueView & ModelsView outer <div role="tabpanel"> wrapping native <main> landmark
    // (never <main role="tabpanel"> which overrides the landmark role), AAA destructive contrast,
    // bottom preset Remove tooltip (never occluding SHA-256), monochrome idle Drop icon,
    // and 100% focus-visible rings on every button
    expect(
      extractJsxTags(queueSrc, "div").some(
        (t) =>
          t.includes('role="tabpanel"') &&
          t.includes('id="workspace-panel-queue"') &&
          t.includes('aria-labelledby="workspace-tab-queue"'),
      ),
    ).toBe(true);
    expect(queueSrc).toContain("<main");
    expect(queueSrc).not.toMatch(/<main[^>]*role=/);
    expect(queueSrc).not.toContain("hover:border-[#38BDF8]");
    expect(queueSrc).not.toContain("text-[#38BDF8]");
    expect(queueSrc).not.toMatch(/text-\[#7DD3FC\][^>]*>[\s\S]{0,120}\bBPM\b/);
    expect(queueSrc).toMatch(/text-\[#CBD5E1\][^>]*>[\s\S]{0,120}\{Math\.round\(item\.chart\.bpm\)\}\s*BPM/);
    expect(queueSrc).not.toContain("text-[#FF5C77]");
    expect(queueSrc).not.toContain("text-[#FF6B84]");
    const queueButtons = extractJsxTags(queueSrc, "button");
    expect(queueButtons.length).toBeGreaterThanOrEqual(11);
    for (const btnTag of queueButtons) {
      expect(
        btnTag,
        `QueueView button missing focus-visible ring: ${btnTag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }

    expect(
      extractJsxTags(modelsRootSrc, "div").some(
        (t) =>
          t.includes('role="tabpanel"') &&
          t.includes('id="workspace-panel-models"') &&
          t.includes('aria-labelledby="workspace-tab-models"'),
      ),
    ).toBe(true);
    expect(modelsRootSrc).toContain("<main");
    expect(modelsSrc).not.toMatch(/<main[^>]*role=/);
    expect(modelsSrc).not.toContain("hover:border-[#38BDF8]");
    expect(modelsSrc).not.toContain("text-[#FF6B84]");
    expect(modelsSrc).not.toContain("text-[#FF5C77]");
    expect(modelsSrc).toContain("text-[#FF8FA3]");
    expect(modelsSrc).toMatch(/<div className="flex justify-end">\s*<Tooltip\s+side="bottom"[^>]*content="Delete this preset's downloaded files/);
    expect(modelsSrc).toMatch(/<div className="flex justify-end">\s*<Tooltip\s+side="bottom"[^>]*content="Shared with Best\./);
    expect(modelsSrc).toMatch(/<div className="flex justify-end">\s*<Tooltip\s+side="bottom"[^>]*content="Stored in another folder outside StepCOVNet/);
    for (const btnTag of modelsButtons) {
      if (btnTag.includes("#FF3B5C")) {
        expect(btnTag, `Destructive ModelsView button must stay compact (not w-full): ${btnTag}`).not.toMatch(
          /(?<![:\w-])w-full(?=$|[\s"'`])/,
        );
      }
    }
    expect(studioSrc).toContain("advancedSectionRef");
    expect(studioSrc).toContain("scrollIntoView");
    expect(studioSrc).toContain("prefers-reduced-motion: reduce");
    expect(studioSrc).toContain("cancelAnimationFrame");
    for (const btnTag of modelsButtons) {
      expect(
        btnTag,
        `ModelsView button missing focus-visible ring: ${btnTag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }
    const appTablists = extractJsxTags(desktopAppSrc, "nav").filter((t) =>
      t.includes('role="tablist"'),
    );
    expect(appTablists.length).toBe(1);
    for (const key of ['"ArrowRight"', '"ArrowLeft"', '"Home"', '"End"', "metaKey", ".focus()"]) {
      expect(appTablists[0]).toContain(key);
    }
    const updateBtn = extractJsxTags(desktopAppSrc, "button").find((t) =>
      t.includes("handleOpenUpdate(updateInfo)"),
    );
    expect(updateBtn, "Missing header Update button in DesktopApp").toBeDefined();
    expect(updateBtn).toContain("h-8");
    expect(updateBtn).toContain("focus-visible:ring-");
    const studioButtons = extractJsxTags(studioSrc, "button");
    for (const label of ["Clear auto-save folder", "Clear BPM override", "from recent"]) {
      const tag = studioButtons.find((b) => b.includes(label));
      expect(tag, `Missing StudioView button matching "${label}"`).toBeDefined();
      expect(tag).toContain("focus-visible:ring-");
      const start = studioSrc.indexOf(tag!);
      const end = studioSrc.indexOf("</button>", start);
      expect(studioSrc.slice(start, end)).toContain("<svg");
    }

    // Repo-wide 100% Desktop Studio interactive control (<button>, <a>, or any element with role="button")
    // TypeScript AST per-branch focus-visible ring width + bright color ratchet (expands ternaries, template literals, &&/||, and parens)
    const combineClasses = (a: string[], b: string[]): string[] => {
      const out: string[] = [];
      for (const x of a) {
        for (const y of b) {
          out.push(x && y ? `${x} ${y}` : x || y);
        }
      }
      return out;
    };
    const expandClassExpr = (node: ts.Expression): string[] => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
        return [node.text];
      }
      if (
        ts.isParenthesizedExpression(node) ||
        ts.isAsExpression(node) ||
        ts.isSatisfiesExpression(node) ||
        ts.isNonNullExpression(node)
      ) {
        return expandClassExpr(node.expression);
      }
      if (ts.isConditionalExpression(node)) {
        return [...expandClassExpr(node.whenTrue), ...expandClassExpr(node.whenFalse)];
      }
      if (ts.isTemplateExpression(node)) {
        let acc = [node.head.text];
        for (const span of node.templateSpans) {
          acc = combineClasses(acc, expandClassExpr(span.expression));
          if (span.literal.text) acc = combineClasses(acc, [span.literal.text]);
        }
        return acc;
      }
      if (ts.isBinaryExpression(node)) {
        if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
          return ["", ...expandClassExpr(node.right)];
        }
        if (
          node.operatorToken.kind === ts.SyntaxKind.BarBarToken ||
          node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken
        ) {
          return [...expandClassExpr(node.left), ...expandClassExpr(node.right)];
        }
        if (node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
          return combineClasses(expandClassExpr(node.left), expandClassExpr(node.right));
        }
      }
      return [""];
    };
    const desktopInteractiveRoles = new Set([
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
    const ringWidthRe =
      /(?<![:\w-])focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
    const ringColorRe =
      /(?<![:\w-])focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
    const forbiddenRingRe =
      /(?<![:\w-])focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
    const peerRingWidthRe =
      /(?<![:\w-])peer-focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
    const peerRingColorRe =
      /(?<![:\w-])peer-focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
    const peerForbiddenRingRe =
      /(?<![:\w-])peer-focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
    const rangeOutlineSuppressRe =
      /(?<![\w-])(?:[a-z0-9[\]\-/_]+:)*outline-(?:none|hidden|0|\[0(?:\.0+)?(?:px|rem)?\]|transparent)!?(?=$|[\s"'`])/i;
    const isEffectivelyHiddenClass = (branch: string): boolean => {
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
    const desktopBtnAccentRe = /(?<![:\w-])btn-accent(?=$|[\s"'`])/;

    const extractClassBranches = (
      attrs: ts.JsxAttributes,
      sf: ts.SourceFile,
    ): string[] => {
      let result = [""];
      for (const attr of attrs.properties) {
        if (!ts.isJsxAttribute(attr) || attr.name.getText(sf) !== "className") continue;
        if (!attr.initializer) result = [""];
        else if (ts.isStringLiteral(attr.initializer)) result = [attr.initializer.text];
        else if (ts.isJsxExpression(attr.initializer) && attr.initializer.expression) {
          result = expandClassExpr(attr.initializer.expression);
        }
      }
      return result;
    };

    let totalDesktopControls = 0;
    let totalDesktopBtnAccents = 0;
    for (const { relPath, content } of collectDesktopFiles()) {
      if (relPath.endsWith(".html")) {
        expect(
          stripComments(content),
          `ASCII "..." ellipsis found in ${relPath} (use Unicode "…")`,
        ).not.toContain("...");
        continue;
      }
      if (!/\.(?:tsx|ts)$/.test(relPath)) continue;
      const sfAll = ts.createSourceFile(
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
          const tagName = node.tagName.getText(sfAll);
          let hasInteractiveRole = false;
          let hasSpread = false;
          let inputTypes: string[] = [];
          for (const attr of node.attributes.properties) {
            if (ts.isJsxSpreadAttribute(attr)) {
              hasSpread = true;
              continue;
            }
            if (!ts.isJsxAttribute(attr)) continue;
            const attrName = attr.name.getText(sfAll);
            if (attrName === "role" && attr.initializer) {
              const roleVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandClassExpr(attr.initializer.expression)
                  : [];
              if (roleVals.some((r) => desktopInteractiveRoles.has(r.trim()))) {
                hasInteractiveRole = true;
              }
            }
            if (attrName === "type" && attr.initializer) {
              const typeVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandClassExpr(attr.initializer.expression)
                  : [];
              inputTypes = typeVals.map((t) => t.trim().toLowerCase());
            }
          }
          const classBranches = extractClassBranches(node.attributes, sfAll);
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
            classBranches.every((b) => isEffectivelyHiddenClass(b));
          const isRangeInput =
            tagName === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "range");
          if (isRangeInput) {
            for (const branch of classBranches) {
              expect(
                branch,
                `Desktop Studio range input suppresses focus ring in ${relPath}: ${branch.slice(0, 140)}`,
              ).not.toMatch(forbiddenRingRe);
              if (rangeOutlineSuppressRe.test(branch)) {
                expect(
                  branch,
                  `Desktop Studio range input disables outline without explicit ring width in ${relPath}: ${branch.slice(0, 140)}`,
                ).toMatch(ringWidthRe);
                expect(
                  branch,
                  `Desktop Studio range input disables outline without explicit ring color in ${relPath}: ${branch.slice(0, 140)}`,
                ).toMatch(ringColorRe);
              }
            }
          }
          const isVisibleFormField =
            tagName === "textarea" ||
            tagName === "select" ||
            (tagName === "input" && !isHiddenInput && !isHiddenFileInput && !isRangeInput);
          if (tagName === "button" || tagName === "a" || hasInteractiveRole || isVisibleFormField) {
            totalDesktopControls += 1;
            const isPeerSrOnlyInput =
              tagName === "input" &&
              !hasSpread &&
              inputTypes.length > 0 &&
              inputTypes.every((t) => t === "checkbox" || t === "radio") &&
              classBranches.every((b) => {
                const tokens = b.trim().split(/\s+/).filter(Boolean);
                return (
                  tokens.includes("peer") &&
                  tokens.includes("sr-only") &&
                  !tokens.some((t) => /(?:^|:)not-sr-only!?$/.test(t))
                );
              });
            if (isPeerSrOnlyInput) {
              // Verify the immediately following sibling JSX element renders the peer-focus-visible ring
              const siblingNode = ts.isJsxOpeningElement(node) ? node.parent : node;
              const container = siblingNode.parent;
              let nextSiblingBranches: string[] | null = null;
              if (container && (ts.isJsxElement(container) || ts.isJsxFragment(container))) {
                const idx = container.children.indexOf(siblingNode as unknown as ts.JsxChild);
                expect(
                  idx,
                  `peer sr-only control failed container child lookup in ${relPath}`,
                ).toBeGreaterThanOrEqual(0);
                for (let i = idx + 1; i < container.children.length; i += 1) {
                  const child = container.children[i];
                  if (ts.isJsxText(child) && !child.text.trim()) continue;
                  if (ts.isJsxExpression(child) && !child.expression) continue;
                  if (ts.isJsxSelfClosingElement(child)) {
                    nextSiblingBranches = extractClassBranches(child.attributes, sfAll);
                  } else if (ts.isJsxElement(child)) {
                    nextSiblingBranches = extractClassBranches(
                      child.openingElement.attributes,
                      sfAll,
                    );
                  }
                  break;
                }
              }
              expect(
                nextSiblingBranches,
                `peer sr-only control missing immediate visual sibling track in ${relPath}`,
              ).not.toBeNull();
              for (const sibBranch of nextSiblingBranches!) {
                expect(
                  sibBranch,
                  `peer sibling suppresses focus ring in ${relPath}: ${sibBranch.slice(0, 140)}`,
                ).not.toMatch(peerForbiddenRingRe);
                expect(
                  sibBranch,
                  `peer sibling missing peer-focus-visible ring width in ${relPath}: ${sibBranch.slice(0, 140)}`,
                ).toMatch(peerRingWidthRe);
                expect(
                  sibBranch,
                  `peer sibling missing bright peer-focus-visible ring color in ${relPath}: ${sibBranch.slice(0, 140)}`,
                ).toMatch(peerRingColorRe);
              }
            } else {
              for (const branch of classBranches) {
                expect(
                  branch,
                  `Desktop Studio control suppresses focus ring in ${relPath}: ${branch.slice(0, 140)}`,
                ).not.toMatch(forbiddenRingRe);
                expect(
                  branch,
                  `Desktop Studio control branch missing explicit focus-visible ring width in ${relPath}: ${branch.slice(0, 140)}`,
                ).toMatch(ringWidthRe);
                expect(
                  branch,
                  `Desktop Studio control branch missing bright focus-visible ring color in ${relPath}: ${branch.slice(0, 140)}`,
                ).toMatch(ringColorRe);
                if (desktopBtnAccentRe.test(branch)) {
                  totalDesktopBtnAccents += 1;
                  expect(
                    branch,
                    `Desktop Studio .btn-accent missing focus-visible:ring-offset-1 in ${relPath}: ${branch.slice(0, 140)}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-1(?=$|[\s"'`])/);
                  expect(
                    branch,
                    `Desktop Studio .btn-accent missing dark focus-visible:ring-offset-[#0...] in ${relPath}: ${branch.slice(0, 140)}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/);
                }
              }
            }
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sfAll);
    }
    const desktopCssSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "desktop.css"), "utf-8"),
    );
    const reducedMotionIdx = desktopCssSrc.indexOf("@media (prefers-reduced-motion: reduce)");
    expect(reducedMotionIdx).toBeGreaterThan(0);
    const beforeReduced = desktopCssSrc.slice(0, reducedMotionIdx);
    expect(beforeReduced).toContain(".sc-toast {");
    expect(beforeReduced).toContain(".sc-tooltip {");
    expect(beforeReduced).toContain("width 220ms cubic-bezier(0.22, 1, 0.36, 1)");
    const reducedMotionTail = desktopCssSrc.slice(reducedMotionIdx);
    const reducedBlockMatch = reducedMotionTail.match(
      /^@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{[\s\S]*?\n\}/,
    );
    expect(reducedBlockMatch, "Missing well-formed @media (prefers-reduced-motion: reduce) block").not.toBeNull();
    const afterReduced = reducedMotionTail.slice(reducedBlockMatch![0].length);
    expect(afterReduced).not.toMatch(/\.sc-(?:toast|tooltip|spotlight)/);
    for (const sel of [
      ".sc-spotlight-ring",
      ".sc-spotlight-ring::after",
      ".sc-spotlight-popover",
      ".sc-tooltip",
      ".sc-toast",
      "animation: none;",
      "transition: none;",
    ]) {
      expect(reducedBlockMatch![0]).toContain(sel);
    }

    expect(totalDesktopControls).toBeGreaterThanOrEqual(107);
    expect(totalDesktopBtnAccents).toBeGreaterThanOrEqual(8);

    // EditChartModal uses typographic minus (−) in Offset tooltip and inset ring on stepper input
    const editModalClean = editModalSrc;
    expect(editModalClean).toContain("decrease (−)");
    expect(editModalClean).not.toContain("(-)");
    const editOffsetInput = extractJsxTags(editModalClean, "input").find((tag) =>
      tag.includes("id={offsetInputId}"),
    );
    expect(editOffsetInput, "Missing offsetInputId <input>").toBeDefined();
    expect(editOffsetInput).toContain("focus-visible:ring-inset");
    expect(editOffsetInput).not.toContain("aria-label=");

    // ConsoleLogsDrawer filter input keeps explicit focus-visible ring parity (bounded to exact <input> tag)
    const logsDrawerSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ConsoleLogsDrawer.tsx"), "utf-8"),
    );
    const logsInputs = extractJsxTags(logsDrawerSrc, "input");
    const filterInput = logsInputs.find((tag) =>
      tag.includes('aria-label="Filter console logs"'),
    );
    expect(filterInput, "Missing ConsoleLogsDrawer filter <input>").toBeDefined();
    expect(filterInput).toContain("focus-visible:ring-2");
    expect(filterInput).toContain("focus-visible:ring-[#38BDF8]/70");

    // Lock player-first preset descriptions in StudioView & ModelsView modules (zero ML ensemble jargon)
    for (const file of ["StudioView.tsx", ...modelsModuleFiles]) {
      const src = stripComments(
        fs.readFileSync(path.resolve(DESKTOP_DIR, "components", file), "utf-8"),
      );
      expect(src, `${file} still contains ML ensemble jargon`).not.toMatch(
        /Multi-model ensemble|Ensemble\s*·\s*slower|Quick\s*·\s*light|Lighter preset/i,
      );
    }
    expect(modelsSrc).toContain(">Saved Models<");

    // Lock Wave 32B compact <=700px height rhythm across StudioView Chart + Generate sidebar & Advanced panel
    const studioViewSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "StudioView.tsx"), "utf-8"),
    );
    const asideTag = extractJsxTags(studioViewSrc, "aside")[0];
    expect(asideTag, "Missing StudioView <aside>").toBeDefined();
    expect(asideTag).toContain("[@media(max-height:700px)]:p-3");
    expect(asideTag).toContain("[@media(max-height:700px)]:gap-2.5");

    const fieldsetTag = extractJsxTags(studioViewSrc, "fieldset")[0];
    expect(fieldsetTag, "Missing StudioView Generate <fieldset>").toBeDefined();
    expect(fieldsetTag).toContain("[@media(max-height:700px)]:gap-2.5");

    const studioDivs = extractJsxTags(studioViewSrc, "div");
    const chartPanelTag = studioDivs.find((t) =>
      t.includes('id="studio-sidebar-panel-chart"'),
    );
    expect(chartPanelTag, "Missing StudioView Chart tab panel").toBeDefined();
    expect(chartPanelTag).toContain("[@media(max-height:700px)]:gap-2.5");

    const optionsGroupTag = studioDivs.find((t) =>
      t.includes('data-walkthrough-target="options"'),
    );
    expect(optionsGroupTag, "Missing StudioView options container").toBeDefined();
    expect(optionsGroupTag).toContain("[@media(max-height:700px)]:space-y-2.5");

    const advancedTag = studioDivs.find((t) => t.includes("ref={advancedSectionRef}"));
    expect(advancedTag, "Missing StudioView Advanced section container").toBeDefined();
    expect(advancedTag).toContain("[@media(max-height:700px)]:pt-2");
    expect(advancedTag).toContain("[@media(max-height:700px)]:space-y-2");
    expect(advancedTag).toContain("scroll-mb-3");

    // Lock Wave 34B EditChartModal native <form noValidate> submit + player-first copy (zero #OFFSET jargon)
    // and WaveformPlayer dynamic Play/Pause label (no contradictory aria-pressed), cross-realm AbortError,
    // attempt-guarded error fallback, and unknown-duration readout
    const editFormTag = extractJsxTags(editModalClean, "form")[0];
    expect(editFormTag, "Missing EditChartModal <form>").toBeDefined();
    expect(editFormTag).toContain("noValidate");
    expect(editFormTag).toContain("e.preventDefault()");
    expect(editFormTag).toContain("if (!busy)");
    const editButtons = extractJsxTags(editModalClean, "button");
    const submitButtons = editButtons.filter((tag) => tag.includes('type="submit"'));
    expect(submitButtons, "EditChartModal must have exactly one submit button (Save Changes)").toHaveLength(1);
    expect(submitButtons[0]).toContain("btn-accent");
    for (const btn of editButtons) {
      if (btn !== submitButtons[0]) {
        expect(btn, `Non-submit button inside EditChartModal must set type="button": ${btn}`).toContain(
          'type="button"',
        );
      }
    }
    expect(editModalClean).not.toContain("#OFFSET");
    expect(editModalClean).toContain("Chart timing offset in milliseconds");

    const waveformBtns = extractJsxTags(waveformSrc, "button");
    const previewToggleBtn = waveformBtns.find((tag) =>
      tag.includes("onClick={togglePlay}"),
    );
    expect(previewToggleBtn, "Missing WaveformPlayer preview toggle button").toBeDefined();
    expect(previewToggleBtn).toContain('aria-label={isPlaying ? "Pause preview" : "Play preview"}');
    expect(previewToggleBtn).not.toContain("aria-pressed");
    expect(previewToggleBtn).toContain("disabled={!authedUrl}");
    expect(waveformSrc).toContain("playAttemptRef.current !== attempt");
    expect(waveformSrc).not.toContain("instanceof DOMException");
    expect(waveformSrc).toContain('name === "AbortError"');
    expect(waveformSrc).toContain("{!isSweep && authedUrl && (");
    expect(waveformSrc).toMatch(
      /if\s*\(\s*isSweep\s*\)\s*\{[^}]*setCurrentTime\(0\);\s*\}\s*return\s*\(\)\s*=>\s*\{\s*audioEl\?\.pause\(\);/,
    );
    expect(waveformSrc).toContain('role="alert"');
    expect(waveformSrc).toContain("Preview unavailable for this audio format");
    expect(waveformSrc).toContain("duration > 0");
    expect(waveformSrc).toContain("(unknown duration)");

    // Lock Wave 36B QuickPolish guarded hover/focus preload + portaled cancellable Suspense fallback
    // + post-commit focus restore, and HardwareMenu onBlur close + tooltip-aware Escape + confirmGpu focus handoff + keyed AAA alert role
    expect(quickPolishSrc).toContain("if (busy) return;");
    expect(quickPolishSrc).toContain("lazyEditChartModal.load().catch(() => {})");
    expect(quickPolishSrc).toContain("onMouseEnter={preloadEditModal}");
    expect(quickPolishSrc).toContain("onFocus={preloadEditModal}");
    expect(quickPolishSrc).toContain("useCallback(");
    expect(quickPolishSrc).not.toContain("fallback={null}");
    expect(quickPolishSrc).toContain('typeof document !== "undefined"');
    expect(quickPolishSrc).toContain("createPortal(content, document.body)");
    expect(quickPolishSrc).toContain('role="dialog"');
    expect(quickPolishSrc).toContain('aria-modal="true"');
    expect(quickPolishSrc).toContain("Loading chart editor…");
    expect(quickPolishSrc).toContain('e.key === "Escape"');
    expect(quickPolishSrc).toContain('e.key === "Tab"');
    expect(quickPolishSrc).toContain("e.target === e.currentTarget");
    expect(quickPolishSrc).toContain("e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey");
    expect(quickPolishSrc).toContain("if (e.repeat)");
    expect(quickPolishSrc).toContain("cancelBtnRef.current?.focus({ preventScroll: true })");
    expect(quickPolishSrc).toContain("prevEditOpenRef");
    expect(quickPolishSrc).toContain("editBtn.focus({ preventScroll: true })");
    expect(quickPolishSrc).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
    const qpRestoreFocusIdx = quickPolishSrc.indexOf("editBtn.focus({ preventScroll: true })");
    for (const guard of [
      "editBtn.isConnected",
      "!editBtn.disabled",
      'editBtn.closest("[inert]") === null',
      'editBtn.getAttribute("aria-disabled") !== "true"',
      "editBtn.getClientRects().length > 0",
    ]) {
      const idx = quickPolishSrc.indexOf(guard);
      expect(idx, `QuickPolish focus restore missing ${guard}`).toBeGreaterThan(-1);
      expect(idx, `QuickPolish guard ${guard} must precede editBtn.focus`).toBeLessThan(qpRestoreFocusIdx);
    }
    expect(quickPolishSrc).toContain("onDismiss={closeEditModal}");
    expect(quickPolishSrc).toContain("onCancel={closeEditModal}");
    expect(quickPolishSrc).toContain("onClose={closeEditModal}");

    expect(hwSrc).toContain("onBlur={(e) => {");
    expect(hwSrc).toContain('[role="tooltip"]');
    expect(hwSrc).toContain("triggerRef.current?.focus({ preventScroll: true })");
    expect(hwSrc).toContain("prevConfirmGpuRef");
    expect(hwSrc).toContain("cancelGpuBtnRef.current?.focus({ preventScroll: true })");
    expect(hwSrc).toContain("!enableGpuBtnRef.current.disabled");
    expect(hwSrc).toContain("enableGpuBtnRef.current.focus({ preventScroll: true })");
    expect(hwSrc).toContain("panelRef.current?.focus({ preventScroll: true })");
    expect(hwSrc).toContain("tabIndex={-1}");
    expect(hwSrc).toContain('key={acceleration.status === "error" ? "error" : "status"}');
    expect(hwSrc).toContain('role={acceleration.status === "error" ? "alert" : "status"}');
    expect(hwSrc).toContain('aria-live={acceleration.status === "error" ? undefined : "polite"}');
    expect(hwSrc).toContain('aria-atomic="true"');
    expect(hwSrc).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
    expect(hwSrc).toContain("text-[#FF8FA3]");

    // Lock Wave 37B QueueView/ModelsView/ConsoleLogsDrawer/RecentChartsMenu craft & AAA contrast
    const queueViewSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QueueView.tsx"), "utf-8"),
    );
    expect(queueViewSrc).toContain("e.currentTarget.contains(e.relatedTarget as Node | null)");
    expect(queueViewSrc).toContain("htmlFor={outputDirId}");
    expect(queueViewSrc).toContain("id={outputDirId}");
    expect(queueViewSrc).not.toContain("queue-output-dir");
    expect(queueViewSrc).not.toContain('aria-label="Batch output folder"');
    expect(queueViewSrc).toContain("Number.isFinite(item.progress)");
    expect(queueViewSrc).toContain("Math.max(0, Math.min(100, Math.round(item.progress * 100)))");
    const queueProgressBar = extractJsxTags(queueViewSrc, "div").find((t) =>
      t.includes('role="progressbar"'),
    );
    expect(queueProgressBar, "Missing QueueView progressbar").toBeDefined();
    expect(queueProgressBar).toContain('aria-label={`${item.title} progress`}');
    expect(queueProgressBar).toContain("aria-valuemin={0}");
    expect(queueProgressBar).toContain("aria-valuemax={100}");
    expect(queueProgressBar).toContain("aria-valuenow={progressPct}");
    const queueAlertDiv = extractJsxTags(queueViewSrc, "div").find((t) =>
      t.includes('role="alert"'),
    );
    expect(queueAlertDiv, "Missing QueueView error alert").toBeDefined();
    expect(queueAlertDiv).toContain("title={item.error}");
    expect(queueAlertDiv).toContain("line-clamp-2 break-words");
    const queueStatusDiv = extractJsxTags(queueViewSrc, "div").find(
      (t) => t.includes('role="status"') && t.includes('aria-live="polite"'),
    );
    expect(queueStatusDiv, "Missing QueueView live status region").toBeDefined();
    const queueRetryBtn = extractJsxTags(queueViewSrc, "button").find((t) =>
      t.includes('aria-label={`Retry ${item.title}`}'),
    );
    expect(queueRetryBtn, "Missing QueueView Retry button").toBeDefined();
    expect(queueViewSrc).toContain('"track" : "tracks"}…');

    const modelsViewSrc = modelsSrc;
    expect(modelsViewSrc).toContain("Number.isFinite(acceleration.progress)");
    expect(modelsViewSrc).toContain(
      "Math.max(0, Math.min(100, Math.round(acceleration.progress * 100)))",
    );
    expect(modelsViewSrc).toContain("Number.isFinite(download.progress)");
    expect(modelsViewSrc).toMatch(
      /Math\.max\(\s*0,\s*Math\.min\(100,\s*Math\.round\(download\.progress \* 100\)\)\s*,?\s*\)/,
    );
    const modelsProgressBars = extractJsxTags(modelsViewSrc, "div").filter((t) =>
      t.includes('role="progressbar"'),
    );
    expect(modelsProgressBars).toHaveLength(2);
    expect(modelsProgressBars[0]).toContain('aria-label="Offline engine setup progress"');
    expect(modelsProgressBars[0]).toContain("aria-valuemin={0}");
    expect(modelsProgressBars[0]).toContain("aria-valuemax={100}");
    expect(modelsProgressBars[0]).toContain("aria-valuenow={accelPct}");
    expect(modelsProgressBars[1]).toContain('aria-label={`${preset.label} download progress`}');
    expect(modelsProgressBars[1]).toContain("aria-valuemin={0}");
    expect(modelsProgressBars[1]).toContain("aria-valuemax={100}");
    expect(modelsProgressBars[1]).toContain("aria-valuenow={dlPct}");
    const modelsStatusDivs = extractJsxTags(modelsViewSrc, "div").filter(
      (t) => t.includes('role="status"') && t.includes('aria-live="polite"'),
    );
    expect(modelsStatusDivs).toHaveLength(2);
    expect(modelsViewSrc).toContain("title={settings.onset_model_path || undefined}");
    expect(modelsViewSrc).toContain("title={settings.arrow_model_path || undefined}");

    const consoleDrawerSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ConsoleLogsDrawer.tsx"), "utf-8"),
    );
    expect(consoleDrawerSrc).not.toContain("#FF5C77");
    expect(consoleDrawerSrc).not.toContain("#FF6B84");
    expect(consoleDrawerSrc).toMatch(/entry\.level === "error"\s*\?\s*"text-\[#FF8FA3\]"/);
    const consoleFilterInput = extractJsxTags(consoleDrawerSrc, "input").find((t) =>
      t.includes('aria-label="Filter console logs"'),
    );
    expect(consoleFilterInput, "Missing ConsoleLogsDrawer filter input").toBeDefined();
    expect(consoleFilterInput).toContain("ref={filterInputRef}");
    expect(consoleFilterInput).toContain("pl-2.5 pr-7");
    expect(consoleDrawerSrc).toContain("query.length > 0 && (");
    expect(consoleDrawerSrc).toContain('window.addEventListener("keydown", onKeyDown, true)');
    expect(consoleDrawerSrc).toMatch(
      /e\.target === filterInputRef\.current &&\s*queryRef\.current\.length > 0[\s\S]*?setQuery\(""\);\s*return;[\s\S]*?onClose\(\);/,
    );
    const clearFilterBtn = extractJsxTags(consoleDrawerSrc, "button").find((t) =>
      t.includes('aria-label="Clear log filter"'),
    );
    expect(clearFilterBtn, "Missing Clear log filter button").toBeDefined();
    expect(clearFilterBtn).toContain("right-0.5 w-6 h-6");
    expect(clearFilterBtn).toContain("focus-visible:ring-2");
    expect(consoleDrawerSrc).toContain("filterInputRef.current?.focus({ preventScroll: true })");
    expect(consoleDrawerSrc).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
    expect(consoleDrawerSrc).not.toContain("disabled:pointer-events-none");

    const recentChartsSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "RecentChartsMenu.tsx"), "utf-8"),
    );
    expect(recentChartsSrc).not.toContain("#FF6B84");
    expect(recentChartsSrc).not.toContain("#FF5C77");
    const recentRemoveBtn = extractJsxTags(recentChartsSrc, "button").find((t) =>
      t.includes('aria-label={`Remove ${item.title} from recent`}'),
    );
    expect(recentRemoveBtn, "Missing RecentChartsMenu remove button").toBeDefined();
    expect(recentRemoveBtn).toContain("hover:text-[#FF8FA3]");
  });

  it("enforces Wave 50B Desktop ARIA, live-region, active-only aria-controls, tooltip-aware Escape, and mid-save guards", () => {
    const getAttrMap = (attrs: ts.JsxAttributes, sf: ts.SourceFile): Map<string, string> => {
      const m = new Map<string, string>();
      for (const p of attrs.properties) {
        if (ts.isJsxAttribute(p)) {
          m.set(p.name.getText(sf), p.initializer ? p.initializer.getText(sf) : "true");
        }
      }
      return m;
    };
    const flattenOrTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
      if (ts.isParenthesizedExpression(expr)) return flattenOrTerms(expr.expression, sf);
      if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
        return [...flattenOrTerms(expr.left, sf), ...flattenOrTerms(expr.right, sf)];
      }
      return [expr.getText(sf).replace(/\s+/g, " ")];
    };
    const normalizeStringAttr = (rawVal: string | undefined): string | null => {
      if (!rawVal) return null;
      const trimmed = rawVal.trim();
      const unbraced =
        trimmed.startsWith("{") && trimmed.endsWith("}")
          ? trimmed.slice(1, -1).trim()
          : trimmed;
      if (
        (unbraced.startsWith('"') && unbraced.endsWith('"')) ||
        (unbraced.startsWith("'") && unbraced.endsWith("'")) ||
        (unbraced.startsWith("`") && unbraced.endsWith("`") && !unbraced.includes("${"))
      ) {
        return unbraced.slice(1, -1);
      }
      return null;
    };
    const findComponentFn = (sf: ts.SourceFile, fnName: string): ts.Node | null => {
      let found: ts.Node | null = null;
      const walk = (n: ts.Node): void => {
        if (found) return;
        if (ts.isFunctionDeclaration(n) && n.name?.text === fnName) {
          found = n;
          return;
        }
        ts.forEachChild(n, walk);
      };
      walk(sf);
      return found;
    };
    const hasUseIdVar = (root: ts.Node, sf: ts.SourceFile, varName: string): boolean => {
      let found = false;
      const walk = (n: ts.Node): void => {
        if (
          ts.isVariableDeclaration(n) &&
          ts.isIdentifier(n.name) &&
          n.name.text === varName &&
          n.initializer &&
          ts.isCallExpression(n.initializer) &&
          n.initializer.expression.getText(sf) === "useId"
        ) {
          found = true;
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return found;
    };
    const hasDirectOpenGuard = (node: ts.Node, sf: ts.SourceFile, guardIdent: string): boolean => {
      let prev: ts.Node = node;
      let cur: ts.Node | undefined = node.parent;
      let sawDirectAnd = false;
      while (cur) {
        if (ts.isFunctionLike(cur)) break;
        if (ts.isBinaryExpression(cur)) {
          if (cur.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
            return false;
          }
          if (
            cur.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken &&
            cur.right === prev &&
            cur.left.getText(sf) === guardIdent
          ) {
            sawDirectAnd = true;
          }
        }
        prev = cur;
        cur = cur.parent;
      }
      return sawDirectAnd;
    };
    const hasNonEmptyTrueBranch = (root: ts.Node, ident: string): boolean => {
      let ok = false;
      const walk = (n: ts.Node): void => {
        if (ok) return;
        if (
          ts.isConditionalExpression(n) &&
          ts.isIdentifier(n.condition) &&
          n.condition.text === ident &&
          ts.isStringLiteralLike(n.whenTrue) &&
          n.whenTrue.text.trim().length > 0
        ) {
          ok = true;
          return;
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return ok;
    };
    const hasUnconditionalTopLevelReturn = (stmt: ts.Statement): boolean => {
      if (ts.isReturnStatement(stmt)) return true;
      if (ts.isBlock(stmt)) {
        return stmt.statements.some((s) => ts.isReturnStatement(s));
      }
      return false;
    };
    const getBoundKeydownListener = (
      root: ts.Node,
      sf: ts.SourceFile,
      expectedCaptureText: string,
    ): ts.ArrowFunction | ts.FunctionDeclaration | null => {
      let boundCall: ts.CallExpression | null = null;
      let boundName: string | null = null;
      const findCall = (n: ts.Node): void => {
        if (boundCall) return;
        if (
          ts.isCallExpression(n) &&
          n.expression.getText(sf) === "window.addEventListener" &&
          n.arguments.length >= 3 &&
          ts.isStringLiteral(n.arguments[0]) &&
          n.arguments[0].text === "keydown" &&
          ts.isIdentifier(n.arguments[1]) &&
          n.arguments[2].getText(sf) === expectedCaptureText
        ) {
          boundCall = n;
          boundName = n.arguments[1].text;
          return;
        }
        ts.forEachChild(n, findCall);
      };
      findCall(root);
      if (!boundCall || !boundName) return null;
      // Walk strictly upward through enclosing lexical blocks from the addEventListener call.
      let scope: ts.Node | undefined = (boundCall as ts.Node).parent;
      while (scope) {
        if (ts.isBlock(scope)) {
          for (const stmt of scope.statements) {
            if (ts.isVariableStatement(stmt)) {
              for (const decl of stmt.declarationList.declarations) {
                if (
                  ts.isIdentifier(decl.name) &&
                  decl.name.text === boundName &&
                  decl.initializer &&
                  ts.isArrowFunction(decl.initializer)
                ) {
                  return decl.initializer;
                }
              }
            }
            if (ts.isFunctionDeclaration(stmt) && stmt.name?.text === boundName) {
              return stmt;
            }
          }
        }
        if (scope === root) break;
        scope = scope.parent;
      }
      return null;
    };
    const flattenAndTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
      if (ts.isParenthesizedExpression(expr)) return flattenAndTerms(expr.expression, sf);
      if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
        return [...flattenAndTerms(expr.left, sf), ...flattenAndTerms(expr.right, sf)];
      }
      return [expr.getText(sf).replace(/\s+/g, " ")];
    };

    // 1. ConsoleLogsDrawer: zero aria-live / live roles on or inside <button> or role="button"; outside-button sr-only atomic status live region with non-empty copied copy; zero disabled:pointer-events-none; WCAG 2.5.3 Copy/Clear labels
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ConsoleLogsDrawer.tsx"), "utf-8");
      expect(raw).not.toContain("disabled:pointer-events-none");
      const sf = ts.createSourceFile("ConsoleLogsDrawer.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      let copyLiveCount = 0;
      let copyBtnChecked = 0;
      let clearBtnChecked = 0;
      let disabledBtnsChecked = 0;
      const walk = (n: ts.Node, inButton: boolean): void => {
        let nextInBtn = inButton;
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          const role = normalizeStringAttr(attrs.get("role"));
          const isBtnEl = tag === "button" || role === "button";
          const isLiveRole = role === "status" || role === "alert" || role === "log";
          if (attrs.has("aria-live") || isLiveRole) {
            expect(
              inButton || isBtnEl,
              "ConsoleLogsDrawer live region must not be on or inside <button>",
            ).toBe(false);
          }
          if (isBtnEl) nextInBtn = true;
          if (tag === "button" && attrs.has("disabled")) {
            disabledBtnsChecked += 1;
            expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
          }
          if (
            tag === "button" &&
            attrs.get("aria-label") === '{copied ? "Copied console logs" : "Copy console logs"}'
          ) {
            copyBtnChecked += 1;
          }
          if (tag === "button" && normalizeStringAttr(attrs.get("aria-label")) === "Clear console logs") {
            clearBtnChecked += 1;
          }
          const cls = normalizeStringAttr(attrs.get("className")) ?? "";
          if (
            ts.isJsxElement(n) &&
            tag === "span" &&
            normalizeStringAttr(attrs.get("role")) === "status" &&
            normalizeStringAttr(attrs.get("aria-live")) === "polite" &&
            normalizeStringAttr(attrs.get("aria-atomic")) === "true" &&
            cls.split(/\s+/).includes("sr-only") &&
            hasNonEmptyTrueBranch(n, "copied")
          ) {
            copyLiveCount += 1;
          }
        }
        ts.forEachChild(n, (c) => walk(c, nextInBtn));
      };
      walk(sf, false);
      expect(copyLiveCount).toBe(1);
      expect(copyBtnChecked).toBe(1);
      expect(clearBtnChecked).toBe(1);
      expect(disabledBtnsChecked).toBe(2);
    }

    // 2. RecentChartsMenu: component-scoped useId() panelId + headingId, active-only aria-controls paired with unique open-gated dialog, focus({ preventScroll: true }) + Clear focus handoff, disabled:cursor-not-allowed without pointer-events-none
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "RecentChartsMenu.tsx"), "utf-8");
      const cleanRaw = stripComments(raw);
      expect(cleanRaw).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
      expect(cleanRaw).toContain("fallback?.focus({ preventScroll: true })");
      expect(cleanRaw).toContain("nextFocus.focus({ preventScroll: true })");
      const sf = ts.createSourceFile("RecentChartsMenu.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const comp = findComponentFn(sf, "RecentChartsMenu");
      expect(comp, "Missing RecentChartsMenu function").not.toBeNull();
      expect(hasUseIdVar(comp!, sf, "panelId")).toBe(true);
      expect(hasUseIdVar(comp!, sf, "headingId")).toBe(true);
      let triggerCount = 0;
      let panelCount = 0;
      let headingInDialogCount = 0;
      let totalHeadingIds = 0;
      let clearFocusBeforeClear = false;
      let totalPanelIds = 0;
      const walk = (n: ts.Node, inDialog: boolean): void => {
        let nextInDialog = inDialog;
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (attrs.get("id") === "{panelId}") totalPanelIds += 1;
          if (attrs.get("id") === "{headingId}") totalHeadingIds += 1;
          if (tag === "button" && normalizeStringAttr(attrs.get("aria-haspopup")) === "dialog") {
            triggerCount += 1;
            expect(attrs.get("aria-controls")).toBe("{open ? panelId : undefined}");
            const cls = attrs.get("className") ?? "";
            expect(cls).toContain("disabled:cursor-not-allowed");
            expect(cls).not.toContain("disabled:pointer-events-none");
          }
          if (
            tag === "div" &&
            attrs.get("id") === "{panelId}" &&
            normalizeStringAttr(attrs.get("role")) === "dialog"
          ) {
            panelCount += 1;
            expect(attrs.get("aria-labelledby")).toBe("{headingId}");
            expect(attrs.has("aria-label")).toBe(false);
            expect(hasDirectOpenGuard(n, sf, "open")).toBe(true);
            nextInDialog = true;
          }
          if (tag === "h2" && attrs.get("id") === "{headingId}" && inDialog) {
            headingInDialogCount += 1;
          }
          if (tag === "button" && normalizeStringAttr(attrs.get("aria-label")) === "Clear recent charts") {
            const onClickText = attrs.get("onClick") ?? "";
            const focusIdx = onClickText.indexOf("focusSiblingFallback()");
            const clearIdx = onClickText.indexOf("onClear()");
            expect(focusIdx, "Clear recent charts button missing focusSiblingFallback()").toBeGreaterThan(-1);
            expect(clearIdx, "Clear recent charts button missing onClear()").toBeGreaterThan(focusIdx);
            clearFocusBeforeClear = true;
          }
        }
        ts.forEachChild(n, (c) => walk(c, nextInDialog));
      };
      walk(comp!, false);
      expect(triggerCount).toBe(1);
      expect(panelCount).toBe(1);
      expect(headingInDialogCount).toBe(1);
      expect(totalHeadingIds).toBe(1);
      expect(clearFocusBeforeClear).toBe(true);
      expect(totalPanelIds).toBe(1);
    }

    // 3. EditChartModal (+ EditChartMetadataSection + EditChartArtworkSection): useId() titleId/descId & section headings,
    // tooltip-aware capture-phase Escape AST, non-stealing focus restore, mid-save disabled inputs/steppers/Undo,
    // WCAG 2.5.3 Undo & Change/Choose aria-labels, aria-busy submit, AAA #FF8FA3 Remove, zero disabled:pointer-events-none
    {
      const editFiles: readonly [string, string][] = [
        ["EditChartModal.tsx", "EditChartModal"],
        ["EditChartMetadataSection.tsx", "EditChartMetadataSection"],
        ["EditChartArtworkSection.tsx", "EditChartArtworkSection"],
      ];
      const rootRaw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "EditChartModal.tsx"), "utf-8");
      const rootSf = ts.createSourceFile("EditChartModal.tsx", rootRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const rootComp = findComponentFn(rootSf, "EditChartModal");
      expect(rootComp, "Missing EditChartModal function").not.toBeNull();
      expect(hasUseIdVar(rootComp!, rootSf, "titleId")).toBe(true);
      expect(hasUseIdVar(rootComp!, rootSf, "descId")).toBe(true);
      const rootClean = stripComments(rootRaw);
      expect(rootClean).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
      expect(rootClean).toContain('prev.closest("[inert]")');
      expect(rootClean).toContain('prev.hasAttribute("disabled")');
      expect(rootClean).toContain('prev.matches?.(":disabled")');
      expect(rootClean).toContain('prev.getAttribute("aria-disabled") === "true"');
      expect(rootClean).toContain("const cur = document.activeElement");
      expect(rootClean).toContain("cur === document.body");
      expect(rootClean).toContain("cur === document.documentElement");
      expect(rootClean).toContain("Boolean(modalEl?.contains(cur))");
      const editKeydownFn = getBoundKeydownListener(rootComp!, rootSf, "true");
      expect(editKeydownFn, "EditChartModal missing capture-phase keydown listener").not.toBeNull();
      let totalDialogs = 0;
      let totalTitleIds = 0;
      let totalDescIds = 0;
      let h2InDialog = 0;
      let pInDialog = 0;
      let namedSectionsCount = 0;
      let inputsChecked = 0;
      let submitChecked = false;
      let decOffsetCount = 0;
      let incOffsetCount = 0;
      let undoCount = 0;
      let removeArtBtnCount = 0;
      let closeBtnChecked = 0;
      let chooseBtnChecked = 0;
      let cancelBtnChecked = 0;
      for (const [fileName, compName] of editFiles) {
        const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", fileName), "utf-8");
        expect(raw, `${fileName} must not use #ff6b84`).not.toMatch(/#ff6b84/i);
        expect(raw, `${fileName} must not use disabled:pointer-events-none`).not.toContain(
          "disabled:pointer-events-none",
        );
        const sf = ts.createSourceFile(fileName, raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
        const comp = findComponentFn(sf, compName);
        expect(comp, `Missing ${compName} function in ${fileName}`).not.toBeNull();
        if (fileName === "EditChartMetadataSection.tsx") {
          expect(hasUseIdVar(comp!, sf, "metadataHeadingId")).toBe(true);
          expect(hasUseIdVar(comp!, sf, "timingHeadingId")).toBe(true);
          expect(hasUseIdVar(comp!, sf, "offsetInputId")).toBe(true);
        }
        if (fileName === "EditChartArtworkSection.tsx") {
          expect(hasUseIdVar(comp!, sf, "artworkHeadingId")).toBe(true);
        }
        const sectionLabelledBy = new Set<string>();
        const h3Ids = new Set<string>();
        const walk = (n: ts.Node, inDialog: boolean): void => {
          let nextInDialog = inDialog;
          if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
            const open = ts.isJsxElement(n) ? n.openingElement : n;
            const tag = open.tagName.getText(sf);
            const attrs = getAttrMap(open.attributes, sf);
            if (attrs.get("id") === "{titleId}") totalTitleIds += 1;
            if (attrs.get("id") === "{descId}") totalDescIds += 1;
            if (tag === "section") {
              const labelledBy = attrs.get("aria-labelledby");
              expect(labelledBy, `<section> in ${fileName} missing aria-labelledby`).toBeTruthy();
              if (labelledBy) sectionLabelledBy.add(labelledBy);
              namedSectionsCount += 1;
            }
            if (tag === "h3") {
              const idVal = attrs.get("id");
              if (idVal) h3Ids.add(idVal);
            }
            if (normalizeStringAttr(attrs.get("role")) === "dialog") {
              totalDialogs += 1;
              expect(attrs.get("aria-labelledby")).toBe("{titleId}");
              expect(attrs.get("aria-describedby")).toBe("{descId}");
              expect(attrs.has("aria-label")).toBe(false);
              nextInDialog = true;
            }
            if (tag === "h2" && attrs.get("id") === "{titleId}" && inDialog) h2InDialog += 1;
            if (tag === "p" && attrs.get("id") === "{descId}" && inDialog) pInDialog += 1;
            if (tag === "input") {
              inputsChecked += 1;
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
            }
            if (tag === "button" && normalizeStringAttr(attrs.get("type")) === "submit") {
              submitChecked = true;
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("aria-busy")).toBe("{busy || undefined}");
            }
            if (tag === "button" && normalizeStringAttr(attrs.get("aria-label")) === "Close edit chart info") {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              closeBtnChecked += 1;
            }
            if (tag === "button" && attrs.get("disabled") === "{busy || !hasSongDir}") {
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              expect(attrs.get("aria-label")).toBe("{`${pickAction} ${slot.label}`}");
              chooseBtnChecked += 1;
            }
            if (
              ts.isJsxElement(n) &&
              tag === "button" &&
              n.children.map((c) => c.getText(sf).trim()).join("") === "Cancel"
            ) {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              cancelBtnChecked += 1;
            }
            if (tag === "button" && normalizeStringAttr(attrs.get("aria-label")) === "Decrease offset by 5 ms") {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              decOffsetCount += 1;
            }
            if (tag === "button" && normalizeStringAttr(attrs.get("aria-label")) === "Increase offset by 5 ms") {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              incOffsetCount += 1;
            }
            if (tag === "button" && attrs.get("aria-label") === "{`Undo ${slot.label} change`}") {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              undoCount += 1;
            }
            if (tag === "button" && attrs.get("aria-label") === "{`Remove ${slot.label}`}") {
              expect(attrs.get("disabled")).toBe("{busy}");
              expect(attrs.get("className") ?? "").toContain("hover:text-[#FF8FA3]");
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
              removeArtBtnCount += 1;
            }
          }
          ts.forEachChild(n, (c) => walk(c, nextInDialog));
        };
        walk(comp!, false);
        for (const idRef of sectionLabelledBy) {
          expect(
            h3Ids.has(idRef),
            `<section aria-labelledby=${idRef}> in ${fileName} missing matching <h3 id=${idRef}>`,
          ).toBe(true);
        }
      }
      let escapeTooltipGuardOk = false;
      if (editKeydownFn?.body && ts.isBlock(editKeydownFn.body)) {
        for (const topStmt of editKeydownFn.body.statements) {
          if (
            ts.isIfStatement(topStmt) &&
            flattenOrTerms(topStmt.expression, rootSf).includes('e.key === "Escape"') &&
            flattenOrTerms(topStmt.expression, rootSf).includes('e.code === "Escape"') &&
            ts.isBlock(topStmt.thenStatement)
          ) {
            const stmts = topStmt.thenStatement.statements;
            const modIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const terms = flattenOrTerms(s.expression, rootSf);
              return ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey", "busy"].every((t) =>
                terms.includes(t),
              );
            });
            const tipIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const exprText = s.expression.getText(rootSf);
              return (
                exprText.includes("document.querySelectorAll") &&
                exprText.includes('[role="tooltip"]') &&
                exprText.includes("getClientRects().length > 0")
              );
            });
            const preventIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(rootSf) === "e.preventDefault",
            );
            const stopIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(rootSf) === "e.stopPropagation",
            );
            const closeIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(rootSf) === "onClose",
            );
            if (
              modIdx >= 0 &&
              tipIdx > modIdx &&
              preventIdx > tipIdx &&
              stopIdx > tipIdx &&
              closeIdx > preventIdx &&
              closeIdx > stopIdx
            ) {
              escapeTooltipGuardOk = true;
            }
          }
        }
      }
      expect(totalDialogs).toBe(1);
      expect(totalTitleIds).toBe(1);
      expect(totalDescIds).toBe(1);
      expect(h2InDialog).toBe(1);
      expect(pInDialog).toBe(1);
      expect(namedSectionsCount).toBe(3);
      expect(inputsChecked).toBe(7);
      expect(submitChecked).toBe(true);
      expect(closeBtnChecked).toBe(1);
      expect(chooseBtnChecked).toBe(1);
      expect(cancelBtnChecked).toBe(1);
      expect(decOffsetCount).toBe(1);
      expect(incOffsetCount).toBe(1);
      expect(undoCount).toBe(1);
      expect(removeArtBtnCount).toBe(1);
      expect(escapeTooltipGuardOk).toBe(true);
    }

    // 4. HardwareMenu: useId() panelId, active-only aria-controls, canInstallCuda-gated confirmGpuRef Escape revert, two role="progressbar" meters, aria-busy on Enable GPU, zero disabled:pointer-events-none
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "HardwareMenu.tsx"), "utf-8");
      expect(raw).not.toContain("disabled:pointer-events-none");
      const sf = ts.createSourceFile("HardwareMenu.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const comp = findComponentFn(sf, "HardwareMenu");
      expect(comp, "Missing HardwareMenu function").not.toBeNull();
      expect(hasUseIdVar(comp!, sf, "panelId")).toBe(true);
      const hwKeydownFn = getBoundKeydownListener(comp!, sf, "true");
      expect(hwKeydownFn, "HardwareMenu missing capture-phase keydown listener").not.toBeNull();
      let triggerCount = 0;
      let panelCount = 0;
      let totalPanelIds = 0;
      let progressbarCount = 0;
      let accelLiveRegionCount = 0;
      let busyEnableBtnCount = 0;
      let totalConfirmGpuRefWrites = 0;
      let topLevelConfirmGpuRefSynced = false;
      let staleConfirmResetEffectOk = false;
      if (ts.isFunctionDeclaration(comp!) && comp.body) {
        for (const stmt of comp.body.statements) {
          if (
            ts.isExpressionStatement(stmt) &&
            ts.isBinaryExpression(stmt.expression) &&
            stmt.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
            stmt.expression.left.getText(sf) === "confirmGpuRef.current"
          ) {
            const rhsTerms = flattenAndTerms(stmt.expression.right, sf);
            if (rhsTerms.includes("confirmGpu") && rhsTerms.includes("canInstallCuda")) {
              topLevelConfirmGpuRefSynced = true;
            }
          }
          if (
            ts.isExpressionStatement(stmt) &&
            ts.isCallExpression(stmt.expression) &&
            stmt.expression.expression.getText(sf) === "useEffect" &&
            stmt.expression.arguments.length >= 2 &&
            ts.isArrowFunction(stmt.expression.arguments[0]) &&
            ts.isBlock(stmt.expression.arguments[0].body) &&
            ts.isArrayLiteralExpression(stmt.expression.arguments[1])
          ) {
            const deps = stmt.expression.arguments[1].elements.map((e) => e.getText(sf));
            const resetsStale = stmt.expression.arguments[0].body.statements.some((s) => {
              if (!ts.isIfStatement(s)) return false;
              const condTerms = flattenAndTerms(s.expression, sf);
              if (!condTerms.includes("!canInstallCuda") || !condTerms.includes("confirmGpu")) {
                return false;
              }
              const bodyStmts = ts.isBlock(s.thenStatement)
                ? s.thenStatement.statements
                : [s.thenStatement];
              return bodyStmts.some(
                (st) =>
                  ts.isExpressionStatement(st) &&
                  ts.isCallExpression(st.expression) &&
                  st.expression.expression.getText(sf) === "setConfirmGpu" &&
                  st.expression.arguments.length === 1 &&
                  st.expression.arguments[0].kind === ts.SyntaxKind.FalseKeyword,
              );
            });
            if (resetsStale && deps.includes("canInstallCuda") && deps.includes("confirmGpu")) {
              staleConfirmResetEffectOk = true;
            }
          }
        }
      }
      const walk = (n: ts.Node): void => {
        if (
          ts.isBinaryExpression(n) &&
          n.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
          n.left.getText(sf) === "confirmGpuRef.current"
        ) {
          totalConfirmGpuRefWrites += 1;
        }
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (attrs.get("id") === "{panelId}") totalPanelIds += 1;
          if (tag === "button" && normalizeStringAttr(attrs.get("aria-haspopup")) === "dialog") {
            triggerCount += 1;
            expect(attrs.get("aria-controls")).toBe("{open ? panelId : undefined}");
          }
          if (
            tag === "div" &&
            attrs.get("id") === "{panelId}" &&
            normalizeStringAttr(attrs.get("role")) === "dialog"
          ) {
            panelCount += 1;
            expect(hasDirectOpenGuard(n, sf, "open")).toBe(true);
          }
          if (normalizeStringAttr(attrs.get("role")) === "progressbar") {
            progressbarCount += 1;
            expect(attrs.get("aria-valuemin")).toBe("{0}");
            expect(attrs.get("aria-valuemax")).toBe("{100}");
            expect(attrs.has("aria-valuenow")).toBe(true);
            expect(attrs.has("aria-valuetext")).toBe(true);
            expect(normalizeStringAttr(attrs.get("aria-label"))).toBeTruthy();
          }
          if (
            tag === "div" &&
            attrs.get("role") === '{acceleration.status === "error" ? "alert" : "status"}'
          ) {
            expect(attrs.get("aria-live")).toBe(
              '{acceleration.status === "error" ? undefined : "polite"}',
            );
            expect(normalizeStringAttr(attrs.get("aria-atomic"))).toBe("true");
            accelLiveRegionCount += 1;
          }
          if (tag === "button" && attrs.get("ref") === "{enableGpuBtnRef}") {
            busyEnableBtnCount += 1;
            expect(attrs.get("aria-busy")).toBe("{accelRunning || undefined}");
            expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
          }
          if (tag === "button" && attrs.has("disabled")) {
            expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(comp!);
      let escapeConfirmGpuRevertOk = false;
      if (hwKeydownFn?.body && ts.isBlock(hwKeydownFn.body)) {
        for (const topStmt of hwKeydownFn.body.statements) {
          if (
            ts.isIfStatement(topStmt) &&
            flattenOrTerms(topStmt.expression, sf).includes('e.key === "Escape"') &&
            flattenOrTerms(topStmt.expression, sf).includes('e.code === "Escape"') &&
            ts.isBlock(topStmt.thenStatement)
          ) {
            const stmts = topStmt.thenStatement.statements;
            const modIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const terms = flattenOrTerms(s.expression, sf);
              return ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey"].every((t) =>
                terms.includes(t),
              );
            });
            const tipIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const exprText = s.expression.getText(sf);
              return (
                exprText.includes("document.querySelectorAll") &&
                exprText.includes('[role="tooltip"]') &&
                exprText.includes("getClientRects().length > 0")
              );
            });
            const preventIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(sf) === "e.preventDefault",
            );
            const stopIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(sf) === "e.stopPropagation",
            );
            const revertIdx = stmts.findIndex((s) => {
              if (
                !ts.isIfStatement(s) ||
                s.expression.getText(sf) !== "confirmGpuRef.current" ||
                !ts.isBlock(s.thenStatement)
              ) {
                return false;
              }
              const inner = s.thenStatement.statements;
              const setFalseIdx = inner.findIndex(
                (st) =>
                  ts.isExpressionStatement(st) &&
                  ts.isCallExpression(st.expression) &&
                  st.expression.expression.getText(sf) === "setConfirmGpu" &&
                  st.expression.arguments.length === 1 &&
                  st.expression.arguments[0].kind === ts.SyntaxKind.FalseKeyword,
              );
              const retIdx = inner.findIndex((st) => ts.isReturnStatement(st));
              return setFalseIdx >= 0 && retIdx > setFalseIdx;
            });
            const closeIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(sf) === "onClose",
            );
            if (
              modIdx >= 0 &&
              tipIdx > modIdx &&
              preventIdx > tipIdx &&
              stopIdx > tipIdx &&
              revertIdx > preventIdx &&
              revertIdx > stopIdx &&
              closeIdx > revertIdx
            ) {
              escapeConfirmGpuRevertOk = true;
            }
          }
        }
      }
      expect(triggerCount).toBe(1);
      expect(panelCount).toBe(1);
      expect(totalPanelIds).toBe(1);
      expect(progressbarCount).toBe(2);
      expect(accelLiveRegionCount).toBe(1);
      expect(busyEnableBtnCount).toBe(1);
      expect(totalConfirmGpuRefWrites).toBe(1);
      expect(topLevelConfirmGpuRefSynced).toBe(true);
      expect(staleConfirmResetEffectOk).toBe(true);
      expect(escapeConfirmGpuRevertOk).toBe(true);
    }

    // 5. QuickPolish: clean modal loading dialog (no aria-busy suppressing live status), atomic status span, Save aria-busy, zero disabled:pointer-events-none
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QuickPolish.tsx"), "utf-8");
      expect(raw).not.toContain("disabled:pointer-events-none");
      const sf = ts.createSourceFile("QuickPolish.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      let loadingDialogCount = 0;
      let loadingStatusCount = 0;
      let saveBusyBtnCount = 0;
      let disabledBtnsChecked = 0;
      const walk = (n: ts.Node): void => {
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (tag === "div" && normalizeStringAttr(attrs.get("role")) === "dialog") {
            loadingDialogCount += 1;
            expect(normalizeStringAttr(attrs.get("aria-modal"))).toBe("true");
            expect(attrs.has("aria-busy")).toBe(false);
          }
          if (tag === "span" && normalizeStringAttr(attrs.get("role")) === "status") {
            loadingStatusCount += 1;
            expect(normalizeStringAttr(attrs.get("aria-live"))).toBe("polite");
            expect(normalizeStringAttr(attrs.get("aria-atomic"))).toBe("true");
            expect(attrs.has("aria-busy")).toBe(false);
          }
          if (tag === "button" && attrs.get("onClick") === "{onSaveChart}") {
            saveBusyBtnCount += 1;
            expect(attrs.get("disabled")).toBe("{busy}");
            expect(attrs.get("aria-busy")).toBe("{busy || undefined}");
          }
          if (tag === "button" && attrs.has("disabled")) {
            disabledBtnsChecked += 1;
            expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(sf);
      expect(loadingDialogCount).toBe(1);
      expect(loadingStatusCount).toBe(1);
      expect(saveBusyBtnCount).toBe(1);
      expect(disabledBtnsChecked).toBe(2);
    }

    // 6. OnlineVerifyModal: useId() titleId aria-labelledby paired with unique <h2>, aria-hidden + tabIndex=-1 when !visible, non-stealing focus restore, defaultPrevented/modifier/repeat-guarded bound Escape listener
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "OnlineVerifyModal.tsx"), "utf-8");
      const cleanVerify = stripComments(raw);
      expect(cleanVerify).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
      const sf = ts.createSourceFile("OnlineVerifyModal.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const comp = findComponentFn(sf, "OnlineVerifyModal");
      expect(comp, "Missing OnlineVerifyModal function").not.toBeNull();
      // AST-verify focus-restore effect cleanup contains full non-stealing guards before prev.focus({ preventScroll: true })
      let verifyFocusRestoreOk = false;
      const walkVerifyEffects = (n: ts.Node): void => {
        if (
          ts.isCallExpression(n) &&
          n.expression.getText(sf) === "useEffect" &&
          n.arguments.length === 2 &&
          n.arguments[1].getText(sf).replace(/\s+/g, "") === "[visible]"
        ) {
          const effText = n.arguments[0].getText(sf);
          if (effText.includes("const dialogEl = dialogRef.current") && effText.includes("prev.focus({ preventScroll: true })")) {
            const retIdx = effText.indexOf("return () => {");
            expect(retIdx, "OnlineVerifyModal focus effect missing cleanup").toBeGreaterThan(-1);
            const cleanup = effText.slice(retIdx);
            const focusIdx = cleanup.indexOf("prev.focus({ preventScroll: true })");
            for (const guard of [
              "!prev || !prev.isConnected",
              'prev.closest("[inert]")',
              'prev.hasAttribute("disabled")',
              'prev.matches?.(":disabled")',
              'prev.getAttribute("aria-disabled") === "true"',
              "prev.getClientRects().length === 0",
              "const cur = document.activeElement",
              "cur === null",
              "cur === document.body",
              "cur === document.documentElement",
              "Boolean(dialogEl?.contains(cur))",
              "if (focusInsideOrLost)",
            ]) {
              const gIdx = cleanup.indexOf(guard);
              expect(gIdx, `OnlineVerifyModal focus cleanup missing ${guard}`).toBeGreaterThan(-1);
              expect(gIdx, `OnlineVerifyModal guard ${guard} must precede prev.focus`).toBeLessThan(focusIdx);
            }
            verifyFocusRestoreOk = true;
          }
        }
        ts.forEachChild(n, walkVerifyEffects);
      };
      walkVerifyEffects(comp!);
      expect(verifyFocusRestoreOk, "Missing OnlineVerifyModal visible focus-restore effect").toBe(true);
      expect(hasUseIdVar(comp!, sf, "titleId")).toBe(true);
      const verifyKeydownFn = getBoundKeydownListener(comp!, sf, "visible");
      expect(verifyKeydownFn, "OnlineVerifyModal missing bound keydown listener").not.toBeNull();
      let dialogCount = 0;
      let totalTitleIds = 0;
      let h2TitleCount = 0;
      let cancelBtnCount = 0;
      let iframeCount = 0;
      const walk = (n: ts.Node, inDialog: boolean): void => {
        let nextInDialog = inDialog;
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (attrs.get("id") === "{titleId}") totalTitleIds += 1;
          if (tag === "div" && attrs.get("role") === '{visible ? "dialog" : undefined}') {
            dialogCount += 1;
            expect(attrs.get("aria-labelledby")).toBe("{visible ? titleId : undefined}");
            expect(attrs.get("aria-hidden")).toBe("{!visible || undefined}");
            expect(attrs.get("inert")).toBe("{!visible || undefined}");
            expect(attrs.has("aria-label")).toBe(false);
            nextInDialog = true;
          }
          if (tag === "h2" && attrs.get("id") === "{titleId}" && inDialog) {
            h2TitleCount += 1;
          }
          if (tag === "button" && inDialog) {
            cancelBtnCount += 1;
            expect(attrs.get("tabIndex")).toBe("{visible ? undefined : -1}");
          }
          if (tag === "iframe" && inDialog) {
            iframeCount += 1;
            expect(attrs.get("tabIndex")).toBe("{visible ? undefined : -1}");
          }
        }
        ts.forEachChild(n, (c) => walk(c, nextInDialog));
      };
      walk(comp!, false);
      let escapeModGuardOk = false;
      if (verifyKeydownFn?.body && ts.isBlock(verifyKeydownFn.body)) {
        const stmts = verifyKeydownFn.body.statements;
        const escIdx = stmts.findIndex((s) => {
          if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
          const terms = flattenAndTerms(s.expression, sf);
          return terms.includes('ev.key !== "Escape"') && terms.includes('ev.code !== "Escape"');
        });
        const modIdx = stmts.findIndex((s) => {
          if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
          const terms = flattenOrTerms(s.expression, sf);
          return ["ev.defaultPrevented", "ev.repeat", "ev.metaKey", "ev.ctrlKey", "ev.altKey"].every((t) =>
            terms.includes(t),
          );
        });
        const visibleIdx = stmts.findIndex((s) => {
          if (
            !ts.isIfStatement(s) ||
            s.expression.getText(sf) !== "visible" ||
            !ts.isBlock(s.thenStatement)
          ) {
            return false;
          }
          const inner = s.thenStatement.statements;
          const hasPrevent = inner.some(
            (st) =>
              ts.isExpressionStatement(st) &&
              ts.isCallExpression(st.expression) &&
              st.expression.expression.getText(sf) === "ev.preventDefault",
          );
          const hasStop = inner.some(
            (st) =>
              ts.isExpressionStatement(st) &&
              ts.isCallExpression(st.expression) &&
              st.expression.expression.getText(sf) === "ev.stopPropagation",
          );
          const hasCancel = inner.some(
            (st) =>
              ts.isExpressionStatement(st) &&
              ts.isCallExpression(st.expression) &&
              st.expression.expression.getText(sf) === "onCancelRef.current",
          );
          return hasPrevent && hasStop && hasCancel;
        });
        if (escIdx >= 0 && modIdx > escIdx && visibleIdx > modIdx) {
          escapeModGuardOk = true;
        }
      }
      expect(dialogCount).toBe(1);
      expect(totalTitleIds).toBe(1);
      expect(h2TitleCount).toBe(1);
      expect(cancelBtnCount).toBe(1);
      expect(iframeCount).toBe(1);
      expect(escapeModGuardOk).toBe(true);
    }

    // 7. ModelsView (+ extracted ModelsEngineCard / ModelsPresetsSection / ModelsStorageCard):
    // zero disabled:pointer-events-none, disabled:cursor-not-allowed on all 15 disabled buttons,
    // progressbar aria-valuetext + atomic status, backend/preset-scoped aria-busy, semantic headings & named sections,
    // WCAG 2.5.3 disambiguating aria-labels, overlay-aware capture-phase Escape confirmation revert + scope-safe stale-confirm reset + cancelConfirmRef focus
    {
      const modelsFiles: readonly [string, string][] = [
        ["ModelsView.tsx", "ModelsView"],
        ["ModelsEngineCard.tsx", "ModelsEngineCard"],
        ["ModelsPresetsSection.tsx", "ModelsPresetsSection"],
        ["ModelsStorageCard.tsx", "ModelsStorageCard"],
      ];
      const rootRaw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "ModelsView.tsx"), "utf-8");
      const rootSf = ts.createSourceFile("ModelsView.tsx", rootRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const rootComp = findComponentFn(rootSf, "ModelsView");
      expect(rootComp, "Missing ModelsView function").not.toBeNull();
      const modelsKeydownFn = getBoundKeydownListener(rootComp!, rootSf, "true");
      expect(modelsKeydownFn, "ModelsView missing capture-phase Escape listener").not.toBeNull();
      let progressbarCount = 0;
      let statusCount = 0;
      let disabledBtnsCount = 0;
      let busyCpuBtnCount = 0;
      let busyCudaBtnCount = 0;
      let busyDownloadBtnCount = 0;
      let totalAriaBusyCount = 0;
      let cancelConfirmBtnCount = 0;
      let namedSectionsCount = 0;
      let h1Count = 0;
      let h2Count = 0;
      let h3Count = 0;
      let browseOnsetLabeled = false;
      let browseArrowLabeled = false;
      let presetRemoveLabeledCount = 0;
      let confirmRemovePresetLabeled = false;
      let presetActionLabeled = false;
      let cancelLabelMatchesCount = 0;
      let staleResetEffectOk = false;
      let focusRestoreEffectOk = false;
      const callsSetterWithArg = (
        stmt: ts.Statement,
        fnName: string,
        expectedKind: ts.SyntaxKind,
        sf: ts.SourceFile = rootSf,
      ): boolean => {
        const bodyStmts = ts.isBlock(stmt) ? stmt.statements : [stmt];
        return bodyStmts.some(
          (st) =>
            ts.isExpressionStatement(st) &&
            ts.isCallExpression(st.expression) &&
            st.expression.expression.getText(sf) === fnName &&
            st.expression.arguments.length === 1 &&
            st.expression.arguments[0].kind === expectedKind,
        );
      };
      if (ts.isFunctionDeclaration(rootComp!) && rootComp.body) {
        for (const stmt of rootComp.body.statements) {
          if (
            ts.isExpressionStatement(stmt) &&
            ts.isCallExpression(stmt.expression) &&
            stmt.expression.expression.getText(rootSf) === "useEffect" &&
            stmt.expression.arguments.length >= 2 &&
            ts.isArrowFunction(stmt.expression.arguments[0]) &&
            ts.isBlock(stmt.expression.arguments[0].body) &&
            ts.isArrayLiteralExpression(stmt.expression.arguments[1])
          ) {
            const stmts = stmt.expression.arguments[0].body.statements;
            const deps = stmt.expression.arguments[1].elements.map((e) => e.getText(rootSf));
            const clearsPreset = stmts.some(
              (s) =>
                ts.isIfStatement(s) &&
                flattenAndTerms(s.expression, rootSf).includes("confirmRemovePreset !== null") &&
                flattenAndTerms(s.expression, rootSf).includes("activeConfirmPreset === null") &&
                callsSetterWithArg(s.thenStatement, "setConfirmRemovePreset", ts.SyntaxKind.NullKeyword),
            );
            const clearsScope = stmts.some(
              (s) =>
                ts.isIfStatement(s) &&
                flattenAndTerms(s.expression, rootSf).includes("confirmRemoveScope !== null") &&
                flattenAndTerms(s.expression, rootSf).includes("activeConfirmRemoveScope === null") &&
                callsSetterWithArg(s.thenStatement, "setConfirmRemoveScope", ts.SyntaxKind.NullKeyword),
            );
            const clearsCache = stmts.some(
              (s) =>
                ts.isIfStatement(s) &&
                flattenAndTerms(s.expression, rootSf).includes("confirmClear") &&
                flattenAndTerms(s.expression, rootSf).includes("!hasLocalCache") &&
                callsSetterWithArg(s.thenStatement, "setConfirmClear", ts.SyntaxKind.FalseKeyword),
            );
            if (
              clearsPreset &&
              clearsScope &&
              clearsCache &&
              [
                "confirmRemovePreset",
                "activeConfirmPreset",
                "confirmRemoveScope",
                "activeConfirmRemoveScope",
                "confirmClear",
                "hasLocalCache",
              ].every((d) => deps.includes(d))
            ) {
              staleResetEffectOk = true;
            }
            const effectBodyText = stmt.expression.arguments[0].body.getText(rootSf);
            if (
              deps.length === 1 &&
              deps[0] === "activeConfirmKey" &&
              effectBodyText.includes("cancelConfirmRef.current?.focus({ preventScroll: true })") &&
              effectBodyText.includes("restoreTriggerOnCancelRef.current") &&
              effectBodyText.includes("target.isConnected") &&
              effectBodyText.includes("!target.disabled") &&
              effectBodyText.includes("target.focus({ preventScroll: true })")
            ) {
              focusRestoreEffectOk = true;
            }
          }
        }
      }
      for (const [fileName, compName] of modelsFiles) {
        const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", fileName), "utf-8");
        expect(raw, `${fileName} must not use disabled:pointer-events-none`).not.toContain(
          "disabled:pointer-events-none",
        );
        const sf = ts.createSourceFile(fileName, raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
        const comp = findComponentFn(sf, compName);
        expect(comp, `Missing ${compName} function in ${fileName}`).not.toBeNull();
        const sectionLabelledBy = new Set<string>();
        const h2Ids = new Set<string>();
        const walk = (n: ts.Node): void => {
          if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
            const open = ts.isJsxElement(n) ? n.openingElement : n;
            const tag = open.tagName.getText(sf);
            const attrs = getAttrMap(open.attributes, sf);
            if (tag === "section") {
              expect(
                attrs.has("aria-labelledby") || attrs.has("aria-label"),
                `<section> in ${fileName} must have aria-labelledby or aria-label`,
              ).toBe(true);
              const labelledBy = attrs.get("aria-labelledby");
              if (labelledBy) sectionLabelledBy.add(labelledBy);
              namedSectionsCount += 1;
            }
            if (tag === "h1") h1Count += 1;
            if (tag === "h2") {
              h2Count += 1;
              const idVal = attrs.get("id");
              if (idVal) h2Ids.add(idVal);
            }
            if (tag === "h3") h3Count += 1;
            if (normalizeStringAttr(attrs.get("role")) === "progressbar") {
              progressbarCount += 1;
              expect(attrs.get("aria-valuemin")).toBe("{0}");
              expect(attrs.get("aria-valuemax")).toBe("{100}");
              expect(attrs.has("aria-label")).toBe(true);
              const vNow = attrs.get("aria-valuenow");
              const vText = attrs.get("aria-valuetext");
              expect(
                (vNow === "{accelPct}" && vText === "{`${accelPct}%`}") ||
                  (vNow === "{dlPct}" && vText === "{`${dlPct}%`}"),
              ).toBe(true);
            }
            if (normalizeStringAttr(attrs.get("role")) === "status") {
              statusCount += 1;
              expect(normalizeStringAttr(attrs.get("aria-live"))).toBe("polite");
              expect(normalizeStringAttr(attrs.get("aria-atomic"))).toBe("true");
              expect(attrs.has("aria-busy")).toBe(false);
            }
            if (tag === "button" && attrs.has("disabled")) {
              disabledBtnsCount += 1;
              expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
            }
            if (tag === "button") {
              const ariaLabelRaw = attrs.get("aria-label") ?? "";
              const ariaLabel = normalizeStringAttr(attrs.get("aria-label"));
              if (ariaLabel === "Browse custom onset model") browseOnsetLabeled = true;
              if (ariaLabel === "Browse custom arrow model") browseArrowLabeled = true;
              if (
                ariaLabelRaw === "{`Remove ${preset.label} preset`}" ||
                ariaLabelRaw === "{`Remove partial ${preset.label} files`}"
              ) {
                presetRemoveLabeledCount += 1;
              }
              if (ariaLabelRaw === "{`Confirm Remove ${preset.label} preset`}") {
                confirmRemovePresetLabeled = true;
              }
              if (ariaLabelRaw === "{actionAriaLabel}") {
                presetActionLabeled = true;
              }
            }
            if (attrs.has("aria-busy")) {
              totalAriaBusyCount += 1;
            }
            if (tag === "button" && attrs.get("aria-busy") === "{accelCpuRunning || undefined}") {
              busyCpuBtnCount += 1;
            }
            if (tag === "button" && attrs.get("aria-busy") === "{accelCudaRunning || undefined}") {
              busyCudaBtnCount += 1;
            }
            if (tag === "button" && attrs.get("aria-busy") === "{isDownloading || undefined}") {
              busyDownloadBtnCount += 1;
            }
            if (tag === "button" && attrs.get("ref") === "{cancelConfirmRef}") {
              cancelConfirmBtnCount += 1;
              const cancelLabel = attrs.get("aria-label") ?? "";
              if (
                cancelLabel.includes("Cancel removing") ||
                cancelLabel.includes("Cancel clearing cache")
              ) {
                cancelLabelMatchesCount += 1;
              }
            }
          }
          ts.forEachChild(n, walk);
        };
        walk(comp!);
        for (const idRef of sectionLabelledBy) {
          expect(
            h2Ids.has(idRef),
            `<section aria-labelledby=${idRef}> in ${fileName} missing matching <h2 id=${idRef}>`,
          ).toBe(true);
        }
      }
      let escapeRevertOk = false;
      if (modelsKeydownFn?.body && ts.isBlock(modelsKeydownFn.body)) {
        for (const topStmt of modelsKeydownFn.body.statements) {
          if (
            ts.isIfStatement(topStmt) &&
            flattenOrTerms(topStmt.expression, rootSf).includes('e.key === "Escape"') &&
            flattenOrTerms(topStmt.expression, rootSf).includes('e.code === "Escape"') &&
            ts.isBlock(topStmt.thenStatement)
          ) {
            const stmts = topStmt.thenStatement.statements;
            const modIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const terms = flattenOrTerms(s.expression, rootSf);
              return ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey"].every((t) =>
                terms.includes(t),
              );
            });
            const overlayIdx = stmts.findIndex((s) => {
              if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
              const exprText = s.expression.getText(rootSf);
              return (
                exprText.includes("document.querySelectorAll") &&
                exprText.includes('[role="tooltip"]') &&
                exprText.includes('[aria-modal="true"]') &&
                exprText.includes('[role="dialog"]') &&
                exprText.includes('[role="menu"]') &&
                exprText.includes('[role="listbox"]') &&
                exprText.includes("getClientRects().length > 0")
              );
            });
            const preventIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(rootSf) === "e.preventDefault",
            );
            const stopIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(rootSf) === "e.stopPropagation",
            );
            const restoreFlagIdx = stmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isBinaryExpression(s.expression) &&
                s.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
                s.expression.left.getText(rootSf) === "restoreTriggerOnCancelRef.current" &&
                s.expression.right.kind === ts.SyntaxKind.TrueKeyword,
            );
            const resetPresetIdx = stmts.findIndex((s) =>
              callsSetterWithArg(s, "setConfirmRemovePreset", ts.SyntaxKind.NullKeyword),
            );
            const resetScopeIdx = stmts.findIndex((s) =>
              callsSetterWithArg(s, "setConfirmRemoveScope", ts.SyntaxKind.NullKeyword),
            );
            const resetClearIdx = stmts.findIndex((s) =>
              callsSetterWithArg(s, "setConfirmClear", ts.SyntaxKind.FalseKeyword),
            );
            if (
              modIdx >= 0 &&
              overlayIdx > modIdx &&
              preventIdx > overlayIdx &&
              stopIdx > overlayIdx &&
              restoreFlagIdx > stopIdx &&
              resetPresetIdx > restoreFlagIdx &&
              resetScopeIdx > restoreFlagIdx &&
              resetClearIdx > restoreFlagIdx
            ) {
              escapeRevertOk = true;
            }
          }
        }
      }
      expect(namedSectionsCount).toBe(4);
      expect(h1Count).toBe(1);
      expect(h2Count).toBe(3);
      expect(h3Count).toBe(1);
      expect(browseOnsetLabeled).toBe(true);
      expect(browseArrowLabeled).toBe(true);
      expect(presetRemoveLabeledCount).toBe(2);
      expect(confirmRemovePresetLabeled).toBe(true);
      expect(presetActionLabeled).toBe(true);
      expect(cancelLabelMatchesCount).toBe(3);
      expect(progressbarCount).toBe(2);
      expect(statusCount).toBe(2);
      expect(disabledBtnsCount).toBe(15);
      expect(totalAriaBusyCount).toBe(3);
      expect(busyCpuBtnCount).toBe(1);
      expect(busyCudaBtnCount).toBe(1);
      expect(busyDownloadBtnCount).toBe(1);
      expect(cancelConfirmBtnCount).toBe(3);
      expect(staleResetEffectOk).toBe(true);
      expect(focusRestoreEffectOk).toBe(true);
      expect(escapeRevertOk).toBe(true);
    }

    // 8. QueueView: useId() outputDirId/requiredHintId/packSetupHeadingId/trackQueueHeadingId, sr-only <h1> + named <section> landmarks, native <label htmlFor> without overriding aria-label, disambiguated Browse/Clear, progressbar aria-valuetext + label, atomic live status regions
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QueueView.tsx"), "utf-8");
      const sf = ts.createSourceFile("QueueView.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const comp = findComponentFn(sf, "QueueView");
      expect(comp, "Missing QueueView function").not.toBeNull();
      expect(hasUseIdVar(comp!, sf, "outputDirId")).toBe(true);
      expect(hasUseIdVar(comp!, sf, "requiredHintId")).toBe(true);
      expect(hasUseIdVar(comp!, sf, "packSetupHeadingId")).toBe(true);
      expect(hasUseIdVar(comp!, sf, "trackQueueHeadingId")).toBe(true);
      let h1Count = 0;
      let totalOutputDirIds = 0;
      let outputLabelCount = 0;
      let totalRequiredIds = 0;
      let requiredSpanCount = 0;
      let outputInputCount = 0;
      let packSectionCount = 0;
      let packHeadingCount = 0;
      let trackSectionCount = 0;
      let trackHeadingCount = 0;
      let browseBtnLabeled = 0;
      let clearBtnLabeled = 0;
      let progressbarCount = 0;
      let statusCount = 0;
      const walk = (n: ts.Node): void => {
        if (ts.isJsxElement(n) || ts.isJsxSelfClosingElement(n)) {
          const open = ts.isJsxElement(n) ? n.openingElement : n;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (attrs.get("id") === "{outputDirId}") totalOutputDirIds += 1;
          if (attrs.get("id") === "{requiredHintId}") totalRequiredIds += 1;
          if (
            tag === "h1" &&
            (normalizeStringAttr(attrs.get("className")) ?? "").split(/\s+/).includes("sr-only") &&
            ts.isJsxElement(n) &&
            n.getText(sf).includes("Batch Queue")
          ) {
            h1Count += 1;
          }
          if (tag === "section" && attrs.get("aria-labelledby") === "{packSetupHeadingId}") {
            packSectionCount += 1;
          }
          if (tag === "h2" && attrs.get("id") === "{packSetupHeadingId}") {
            packHeadingCount += 1;
          }
          if (tag === "section" && attrs.get("aria-labelledby") === "{trackQueueHeadingId}") {
            trackSectionCount += 1;
          }
          if (tag === "h2" && attrs.get("id") === "{trackQueueHeadingId}") {
            trackHeadingCount += 1;
          }
          if (tag === "label" && attrs.get("htmlFor") === "{outputDirId}") {
            outputLabelCount += 1;
          }
          if (tag === "span" && attrs.get("id") === "{requiredHintId}") {
            requiredSpanCount += 1;
            expect(hasDirectOpenGuard(n, sf, "outputRequiredNow")).toBe(true);
          }
          if (tag === "input" && attrs.get("id") === "{outputDirId}") {
            outputInputCount += 1;
            expect(attrs.has("aria-label")).toBe(false);
            expect(attrs.get("aria-describedby")).toBe("{outputRequiredNow ? requiredHintId : undefined}");
            expect(attrs.get("aria-invalid")).toBe("{outputRequiredNow || undefined}");
          }
          if (
            tag === "button" &&
            normalizeStringAttr(attrs.get("aria-label")) === "Browse output folder" &&
            ts.isJsxElement(n) &&
            n.getText(sf).includes("Browse")
          ) {
            browseBtnLabeled += 1;
          }
          if (
            tag === "button" &&
            normalizeStringAttr(attrs.get("aria-label")) === "Clear track queue" &&
            ts.isJsxElement(n) &&
            n.getText(sf).includes("Clear")
          ) {
            clearBtnLabeled += 1;
          }
          if (normalizeStringAttr(attrs.get("role")) === "progressbar") {
            progressbarCount += 1;
            expect(attrs.get("aria-label")).toBe("{`${item.title} progress`}");
            expect(attrs.get("aria-valuemin")).toBe("{0}");
            expect(attrs.get("aria-valuemax")).toBe("{100}");
            expect(attrs.get("aria-valuenow")).toBe("{progressPct}");
            expect(attrs.get("aria-valuetext")).toBe("{`${progressPct}%`}");
          }
          if (normalizeStringAttr(attrs.get("role")) === "status") {
            statusCount += 1;
            expect(normalizeStringAttr(attrs.get("aria-live"))).toBe("polite");
            expect(normalizeStringAttr(attrs.get("aria-atomic"))).toBe("true");
            expect(attrs.has("aria-busy")).toBe(false);
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(comp!);
      expect(h1Count).toBe(1);
      expect(totalOutputDirIds).toBe(1);
      expect(outputLabelCount).toBe(1);
      expect(packSectionCount).toBe(1);
      expect(packHeadingCount).toBe(1);
      expect(trackSectionCount).toBe(1);
      expect(trackHeadingCount).toBe(1);
      expect(browseBtnLabeled).toBe(1);
      expect(clearBtnLabeled).toBe(1);
      expect(totalRequiredIds).toBe(1);
      expect(requiredSpanCount).toBe(1);
      expect(outputInputCount).toBe(1);
      expect(progressbarCount).toBe(1);
      expect(statusCount).toBe(2);
    }

    // 9. WalkthroughOverlay: extracted layout helpers keep component <=550 L with lossless re-exports; capture-phase Escape/Arrow listener guards defaultPrevented/repeat/modifiers, yields to other visible overlays, and guards isEditable before Arrows
    {
      const raw = fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "WalkthroughOverlay.tsx"), "utf-8");
      const layoutRaw = fs.readFileSync(
        path.resolve(DESKTOP_DIR, "components", "walkthroughLayout.ts"),
        "utf-8",
      );
      expect(raw.split(/\r?\n/).length).toBeLessThanOrEqual(550);
      expect(stripComments(raw)).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
      expect(stripComments(layoutRaw)).not.toMatch(/\.focus\((?!\s*\{\s*preventScroll:\s*true\s*\}\s*\))/);
      expect(layoutRaw).toContain("export function computePopoverPlacement");
      const restoreFnStart = layoutRaw.indexOf("export function restoreFocusIfSafe");
      expect(restoreFnStart, "walkthroughLayout.ts missing restoreFocusIfSafe").toBeGreaterThan(-1);
      const restoreFnBody = layoutRaw.slice(restoreFnStart);
      const restoreFocusCallIdx = restoreFnBody.indexOf("prev.focus({ preventScroll: true })");
      expect(restoreFocusCallIdx, "restoreFocusIfSafe missing preventScroll focus call").toBeGreaterThan(-1);
      for (const guard of [
        "!prev || !prev.isConnected",
        'typeof document === "undefined"',
        'prev.closest("[inert]")',
        'prev.hasAttribute("disabled")',
        'prev.matches?.(":disabled")',
        'prev.getAttribute("aria-disabled") === "true"',
        "prev.getClientRects().length === 0",
        "cur === null",
        "cur === document.body",
        "cur === document.documentElement",
        "Boolean(boundary?.contains(cur))",
        "if (focusInsideOrLost)",
      ]) {
        const gIdx = restoreFnBody.indexOf(guard);
        expect(gIdx, `restoreFocusIfSafe missing ${guard}`).toBeGreaterThan(-1);
        expect(gIdx, `restoreFocusIfSafe guard ${guard} must precede prev.focus`).toBeLessThan(restoreFocusCallIdx);
      }
      expect(raw).toContain("restoreFocusIfSafe(prev, popoverEl)");
      const sf = ts.createSourceFile("WalkthroughOverlay.tsx", raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const reExportedNames = new Set<string>();
      for (const stmt of sf.statements) {
        if (ts.isExportDeclaration(stmt) && stmt.exportClause && ts.isNamedExports(stmt.exportClause)) {
          for (const el of stmt.exportClause.elements) {
            reExportedNames.add(el.name.text);
          }
        }
      }
      for (const sym of [
        "WALKTHROUGH_STEPS",
        "clampSpotlightRect",
        "computePopoverPlacement",
        "formatWalkthroughAnnouncement",
        "resolveNextWalkthroughStep",
        "resolvePreviousWalkthroughStep",
        "resolveWalkthroughStepCopy",
        "restoreFocusIfSafe",
        "PopoverPlacement",
        "PopoverSide",
        "SpotlightRect",
        "WalkthroughStep",
        "WalkthroughStepDef",
        "WalkthroughTargetId",
      ]) {
        expect(reExportedNames.has(sym), `WalkthroughOverlay missing re-export ${sym}`).toBe(true);
      }
      const comp = findComponentFn(sf, "WalkthroughOverlay");
      expect(comp, "Missing WalkthroughOverlay function").not.toBeNull();
      const wtKeydownFn = getBoundKeydownListener(comp!, sf, "true");
      expect(wtKeydownFn, "WalkthroughOverlay missing capture-phase keydown listener").not.toBeNull();
      let wtGuardOk = false;
      if (wtKeydownFn?.body && ts.isBlock(wtKeydownFn.body)) {
        const stmts = wtKeydownFn.body.statements;
        const modIdx = stmts.findIndex((s) => {
          if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
          const terms = flattenOrTerms(s.expression, sf);
          return ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey"].every((t) =>
            terms.includes(t),
          );
        });
        const overlayIdx = stmts.findIndex((s) => {
          if (!ts.isIfStatement(s) || !hasUnconditionalTopLevelReturn(s.thenStatement)) return false;
          const andTerms = flattenAndTerms(s.expression, sf);
          if (!andTerms.includes('typeof document !== "undefined"')) return false;
          let foundSelector = false;
          let foundSomePredicate = false;
          const inspectExpr = (en: ts.Node): void => {
            if (
              ts.isCallExpression(en) &&
              en.expression.getText(sf) === "document.querySelectorAll" &&
              en.arguments.length === 1 &&
              ts.isStringLiteral(en.arguments[0])
            ) {
              const sel = en.arguments[0].text;
              if (
                [
                  '[role="tooltip"]',
                  '[aria-modal="true"]',
                  '[role="dialog"]',
                  '[role="menu"]',
                  '[role="listbox"]',
                ].every((roleSel) => sel.includes(roleSel))
              ) {
                foundSelector = true;
              }
            }
            if (
              ts.isCallExpression(en) &&
              ts.isPropertyAccessExpression(en.expression) &&
              en.expression.name.text === "some" &&
              en.arguments.length === 1 &&
              ts.isArrowFunction(en.arguments[0]) &&
              !ts.isBlock(en.arguments[0].body)
            ) {
              const predTerms = flattenAndTerms(en.arguments[0].body, sf);
              if (
                predTerms.includes("el !== popoverRef.current") &&
                predTerms.includes("!popoverRef.current?.contains(el)") &&
                predTerms.includes("el.getClientRects().length > 0")
              ) {
                foundSomePredicate = true;
              }
            }
            ts.forEachChild(en, inspectExpr);
          };
          inspectExpr(s.expression);
          return foundSelector && foundSomePredicate;
        });
        const escIdx = stmts.findIndex(
          (s) =>
            ts.isIfStatement(s) &&
            flattenOrTerms(s.expression, sf).includes('e.key === "Escape"') &&
            flattenOrTerms(s.expression, sf).includes('e.code === "Escape"') &&
            hasUnconditionalTopLevelReturn(s.thenStatement),
        );
        const editableIdx = stmts.findIndex(
          (s) =>
            ts.isIfStatement(s) &&
            s.expression.getText(sf) === "isEditable" &&
            hasUnconditionalTopLevelReturn(s.thenStatement),
        );
        const arrowIdx = stmts.findIndex(
          (s) =>
            ts.isIfStatement(s) &&
            s.expression.getText(sf) === 'e.key === "ArrowRight"' &&
            s.elseStatement &&
            ts.isIfStatement(s.elseStatement) &&
            s.elseStatement.expression.getText(sf) === 'e.key === "ArrowLeft"',
        );
        if (
          modIdx >= 0 &&
          overlayIdx > modIdx &&
          escIdx > overlayIdx &&
          editableIdx > escIdx &&
          arrowIdx > editableIdx
        ) {
          wtGuardOk = true;
        }
      }
      expect(wtGuardOk).toBe(true);
    }
  });
});
