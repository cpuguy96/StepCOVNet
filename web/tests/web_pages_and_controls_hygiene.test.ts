import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  WEB_SRC,
  expandWebClassExpr,
  getJsxAttrText,
  hasJsxAttr,
  stripCodeComments,
  webForbiddenRingRe,
  webRingColorRe,
  webRingWidthRe,
} from "./_webHygieneHelpers";

describe("Website pages, 320px craft, chart controls, and lightbox hygiene", () => {
  it("enforces privacy/download/paper craft, 320px layouts, stepper live regions, and lightbox a11y", () => {
    const downloadSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "download.astro"), "utf-8"),
    );
    const liveGenClean = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "components", "LiveGenerator.tsx"), "utf-8"),
    );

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

    // Lock Wave 28B & 70B/72B 320px zero-overflow guards: BaseLayout <360px nav padding, /download CLI card min-w-0
    // + [overflow-wrap:anywhere] & <wbr /> URL, ChartPauseOverlay responsive <360px rails + stacked Difficulty stepper, and zero-flash UploadComingSoonCard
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
    expect(cliSlice).toContain("min-w-0 flex-1 whitespace-pre-wrap [overflow-wrap:anywhere] sm:break-words");
    expect(cliSlice).toContain("https://github.com/<wbr />cpuguy96/<wbr />StepCOVNet.git");
    expect(cliSlice).toContain("px-4 sm:px-5 py-3 border-t border-white/[0.07]");
    expect(downloadSrc).toContain(
      "flex flex-col min-[420px]:flex-row min-[420px]:items-center justify-between gap-3",
    );
    const copyCliBtnTag = downloadSrc.match(/<button\b[^>]*id="copy-cli-btn"[^>]*>/)?.[0] ?? "";
    expect(copyCliBtnTag).toContain("w-full min-[420px]:w-auto");
    expect(copyCliBtnTag).toContain("min-h-[44px] lg:min-h-0");
    expect(copyCliBtnTag).toContain("py-2 lg:py-1.5");
    expect(copyCliBtnTag).not.toContain("sm:min-h-0");
    expect(copyCliBtnTag).not.toContain("sm:py-1.5");
    expect(downloadSrc).toMatch(/<section\b[^>]*aria-labelledby="playing-charts-heading"/);
    expect(downloadSrc).toMatch(/<h2\b[^>]*id="playing-charts-heading"/);
    const notFoundPageSrc = stripCodeComments(
      fs.readFileSync(path.join(WEB_SRC, "pages", "404.astro"), "utf-8"),
    );
    expect(notFoundPageSrc).toContain('href="/paper"');
    expect(notFoundPageSrc).not.toContain('href="/paper/"');
    expect(notFoundPageSrc).not.toContain("sm:min-h-0");
    expect(notFoundPageSrc.match(/<a\b[^>]*min-h-\[44px\][^>]*>/g)).toHaveLength(2);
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
    let foundPaperTablist = false;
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
        if (
          tag === "div" &&
          getJsxAttrText(open.attributes, paperFigsSf, "role") === '"tablist"' &&
          getJsxAttrText(open.attributes, paperFigsSf, "aria-label") === '"Paper figures"'
        ) {
          foundPaperTablist = true;
          expect(clsList).toHaveLength(1);
          expect(
            hasAllTokens(clsList[0], [
              "grid",
              "grid-cols-2",
              "sm:flex",
              "sm:flex-wrap",
              "xl:flex-nowrap",
              "xl:overflow-x-auto",
              "gap-1.5",
              "lg:gap-1",
            ]),
          ).toBe(true);
          expect(clsList[0]).not.toContain("sm:flex-nowrap");
          expect(clsList[0]).not.toContain("sm:overflow-x-auto");
        }
        if (tag === "button" && getJsxAttrText(open.attributes, paperFigsSf, "role") === '"tab"') {
          foundPaperTab = true;
          expect(clsList.length).toBeGreaterThan(0);
          for (const cls of clsList) {
            expect(
              hasAllTokens(cls, [
                "min-h-[44px]",
                "lg:min-h-0",
                "px-2",
                "min-[360px]:px-2.5",
                "lg:px-2",
                "py-2",
                "lg:py-1.5",
                "gap-1.5",
                "lg:gap-1",
              ]),
            ).toBe(true);
            expect(cls).not.toContain("sm:min-h-0");
            expect(cls).not.toContain("sm:px-2");
            expect(cls).not.toContain("sm:py-1.5");
            expect(cls).not.toContain("sm:gap-1");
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
    expect(foundPaperTablist, "Missing PaperFigures tablet-wrapping tablist").toBe(true);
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
                "lg:min-h-0",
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
    const lightboxDialogTag = paperLightboxClean.match(/<dialog\b[^>]*id="figure-lightbox"[^>]*>/)?.[0] ?? "";
    expect(lightboxDialogTag).toContain("max-h-[90vh]");
    expect(paperLightboxClean).toContain("contents sm:flex sm:items-center sm:gap-3 sm:min-w-0");
    expect(paperLightboxClean).toContain("order-1 sm:order-none");
    expect(paperLightboxClean).toContain("order-2 sm:order-none");
    expect(paperLightboxClean).toContain("order-3 sm:order-none basis-full sm:basis-auto");
    expect(paperLightboxClean).toContain("sm:truncate");
    expect(paperLightboxClean).toContain("shrink-0 px-3.5 sm:px-5 py-2.5 sm:py-3.5 [@media(max-height:480px)]:py-2");
    expect(paperLightboxClean).toContain("shrink-0 px-3.5 sm:px-5 py-3 sm:py-3.5 [@media(max-height:480px)]:py-2");
    expect(paperLightboxClean).toContain("[@media(max-height:480px)]:flex-row sm:items-center [@media(max-height:480px)]:items-center justify-between gap-3 [@media(max-height:480px)]:gap-2");
    expect(paperLightboxClean).toContain("[@media(max-height:480px)]:text-xs [@media(max-height:480px)]:line-clamp-2");
    const lightboxStageTag = paperLightboxClean.match(/<div\b[^>]*overflow-auto[^>]*>/)?.[0] ?? "";
    expect(lightboxStageTag).toContain("flex-1 min-h-0 [@media(min-height:500px)]:min-h-[140px] [@media(min-height:600px)]:sm:min-h-[260px]");
    expect(lightboxStageTag).toContain("[@media(max-height:480px)]:p-2");
    expect(lightboxStageTag, "overflow-auto stage must use child my-auto instead of items-center to prevent unreachable top clipping").not.toContain("items-center");
    expect(paperLightboxClean.match(/class="hidden my-auto\b/g)).toHaveLength(3);
    expect(paperLightboxClean).toContain("[@media(max-height:480px)]:max-h-[44vh]");
    expect(paperClientClean.match(/"my-auto rounded-xl\b/g)).toHaveLength(2);
    expect(paperClientClean.match(/\[@media\(max-height:480px\)\]:max-h-\[44vh\]/g)).toHaveLength(2);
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

    // Wave 75B: Tablet (768x1024) >=44px touch-target parity across shared chrome, /paper, lightbox, and fallbacks
    const tabletParityFiles = [
      "layouts/BaseLayout.astro",
      "pages/paper.astro",
      "components/BenchmarkCharts.tsx",
      "components/PaperFigures.tsx",
      "components/PaperLightbox.astro",
      "components/UploadComingSoonCard.tsx",
      "lib/retryableLazy.tsx",
    ];
    for (const relPath of tabletParityFiles) {
      const src = stripCodeComments(fs.readFileSync(path.join(WEB_SRC, relPath), "utf-8"));
      expect(src, `${relPath} must use lg:min-h-0 instead of sm:min-h-0 for tablet touch targets`).not.toContain(
        "sm:min-h-0",
      );
      expect(src, `${relPath} must preserve min-h-[44px] mobile/tablet floor`).toContain("min-h-[44px]");
    }
    expect(baseLayoutClean).not.toContain("sm:min-w-0");
    expect(baseLayoutClean).toContain("lg:min-w-0 lg:min-h-0");
    const githubNavTag =
      baseLayoutClean.match(/<a\b[^>]*aria-label="StepCOVNet on GitHub"[^>]*>/)?.[0] ?? "";
    expect(githubNavTag).toContain("min-h-[44px] lg:min-h-0");
  });
});
