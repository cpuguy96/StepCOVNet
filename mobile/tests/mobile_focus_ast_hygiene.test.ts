import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  MOBILE_SRC,
  collectSourceFiles,
  extractAllJsxOpeningTags,
  extractMatchingJsxTags,
  stripComments,
} from "./_hygieneHelpers";

describe("Mobile repo-wide AST focus-visible, accent-ring, and copy hygiene", () => {
  it("enforces 100% Mobile TSX AST per-branch focus-visible rings, .btn-accent parity, and zero ASCII ellipsis/minus", () => {
    const settingsSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SettingsScreen.tsx"), "utf-8"),
    );
    const prepSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    const genSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "GenerateScreen.tsx"), "utf-8"),
    );
    const audioPreviewSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioPreviewCard.tsx"), "utf-8"),
    );
    const genCombinedSrc = `${genSrc}\n${audioPreviewSrc}`;
    const resultsSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayResultsView.tsx"), "utf-8"),
    );
    const playScreenSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayAlongScreen.tsx"), "utf-8"),
    );
    const playPauseSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayPauseOverlay.tsx"), "utf-8"),
    );

    // Repo-wide 100% Mobile TSX AST per-branch focus-visible ring ratchet (<button>, <a>, interactive roles)
    // + 100% .btn-accent focus-visible:ring-offset-1 parity + zero ASCII -5 stepper labels
    const combineMobileClasses = (a: string[], b: string[]): string[] => {
      const out: string[] = [];
      for (const x of a) for (const y of b) out.push(x && y ? `${x} ${y}` : x || y);
      return out;
    };
    const expandMobileClassExpr = (node: ts.Expression): string[] => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return [node.text];
      if (
        ts.isParenthesizedExpression(node) ||
        ts.isAsExpression(node) ||
        ts.isSatisfiesExpression(node) ||
        ts.isNonNullExpression(node)
      ) {
        return expandMobileClassExpr(node.expression);
      }
      if (ts.isConditionalExpression(node)) {
        return [...expandMobileClassExpr(node.whenTrue), ...expandMobileClassExpr(node.whenFalse)];
      }
      if (ts.isTemplateExpression(node)) {
        let acc = [node.head.text];
        for (const span of node.templateSpans) {
          acc = combineMobileClasses(acc, expandMobileClassExpr(span.expression));
          if (span.literal.text) acc = combineMobileClasses(acc, [span.literal.text]);
        }
        return acc;
      }
      if (ts.isArrayLiteralExpression(node)) {
        let acc = [""];
        for (const el of node.elements) {
          if (ts.isSpreadElement(el)) continue;
          acc = combineMobileClasses(acc, expandMobileClassExpr(el));
        }
        return acc;
      }
      if (ts.isBinaryExpression(node)) {
        if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
          return ["", ...expandMobileClassExpr(node.right)];
        }
        if (
          node.operatorToken.kind === ts.SyntaxKind.BarBarToken ||
          node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken
        ) {
          return [...expandMobileClassExpr(node.left), ...expandMobileClassExpr(node.right)];
        }
        if (node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
          return combineMobileClasses(
            expandMobileClassExpr(node.left),
            expandMobileClassExpr(node.right),
          );
        }
      }
      return [""];
    };
    const interactiveRoles = new Set([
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
    const mobileRingWidthRe =
      /(?<![:\w-])focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
    const mobileRingColorRe =
      /(?<![:\w-])focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
    const mobileForbiddenRingRe =
      /(?<![:\w-])focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
    const mobileRangeOutlineSuppressRe =
      /(?<![\w-])(?:[a-z0-9[\]\-/_]+:)*outline-(?:none|hidden|0|\[0(?:\.0+)?(?:px|rem)?\]|transparent)!?(?=$|[\s"'`])/i;
    const isEffectivelyHiddenMobileClass = (branch: string): boolean => {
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

    // Self-verify ratchet regex edge cases (strict suffix/opacity bounds)
    for (const badColor of [
      "focus-visible:ring-white/39",
      "focus-visible:ring-white/10",
      "focus-visible:ring-white/[0]",
      "focus-visible:ring-[#38BDF8]/05",
      "focus-visible:ring-[#38BDF8]/00",
      "focus-visible:ring-[#38BDF8]/700",
      "focus-visible:ring-[#38BDF8]-foo",
    ]) {
      expect(badColor).not.toMatch(mobileRingColorRe);
    }
    for (const badWidth of [
      "focus-visible:ring-2-bad",
      "focus-visible:ring-2/50",
      "focus-visible:ring-[2px]foo",
      "sm:focus-visible:ring-2",
    ]) {
      expect(badWidth).not.toMatch(mobileRingWidthRe);
    }
    for (const forbiddenRing of [
      "focus-visible:ring-0",
      "focus-visible:ring-[0.0px]",
      "focus-visible:ring-[#000]",
      "focus-visible:ring-[#38BDF8]/00",
      "focus-visible:ring-white/[0]",
      "focus-visible:ring-opacity-0",
    ]) {
      expect(forbiddenRing).toMatch(mobileForbiddenRingRe);
    }

    let totalMobileControls = 0;
    let totalBtnAccentControls = 0;
    for (const { relPath, content } of collectSourceFiles(MOBILE_SRC, "src", /\.tsx$/)) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `ASCII -5 stepper label found in ${relPath}; use typographic minus −5`,
      ).not.toMatch(/>\s*(?:-5|\{\s*(?:["'`]-5["'`]|-5)\s*\})\s*</);
      const sf = ts.createSourceFile(relPath, content, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const visit = (node: ts.Node) => {
        if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
          const tag = node.tagName.getText(sf);
          let hasInteractiveRole = false;
          let hasNegativeTabIndex = false;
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
                  ? expandMobileClassExpr(attr.initializer.expression)
                  : [];
              if (roleVals.some((r) => interactiveRoles.has(r.trim()))) {
                hasInteractiveRole = true;
              }
            }
            if (name === "type" && attr.initializer) {
              const typeVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandMobileClassExpr(attr.initializer.expression)
                  : [];
              inputTypes = typeVals.map((t) => t.trim().toLowerCase());
            }
            if (name === "tabIndex" && attr.initializer) {
              const rawTab = attr.initializer.getText(sf).replace(/[\s{}'"]/g, "");
              if (rawTab === "-1") hasNegativeTabIndex = true;
            }
            if (name === "className" && attr.initializer) {
              if (ts.isStringLiteral(attr.initializer)) branches = [attr.initializer.text];
              else if (ts.isJsxExpression(attr.initializer) && attr.initializer.expression) {
                branches = expandMobileClassExpr(attr.initializer.expression);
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
            branches.every((b) => isEffectivelyHiddenMobileClass(b));
          const isRangeInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "range");
          if (isRangeInput) {
            for (const branch of branches) {
              expect(
                branch,
                `Mobile range input suppresses focus ring in ${relPath}: ${branch}`,
              ).not.toMatch(mobileForbiddenRingRe);
              if (mobileRangeOutlineSuppressRe.test(branch)) {
                expect(
                  branch,
                  `Mobile range input disables outline without explicit ring width in ${relPath}: ${branch}`,
                ).toMatch(mobileRingWidthRe);
                expect(
                  branch,
                  `Mobile range input disables outline without explicit ring color in ${relPath}: ${branch}`,
                ).toMatch(mobileRingColorRe);
              }
            }
          }
          const isVisibleFormField =
            tag === "textarea" ||
            tag === "select" ||
            (tag === "input" && !isHiddenInput && !isHiddenFileInput && !isRangeInput);
          if (tag === "button" || tag === "a" || hasInteractiveRole || isVisibleFormField) {
            const isFullViewportScrim =
              hasNegativeTabIndex &&
              branches.every(
                (b) => /\bsc-sheet-backdrop\b/.test(b) && /\babsolute\s+inset-0\b/.test(b),
              );
            if (!isFullViewportScrim) {
              totalMobileControls += 1;
              for (const branch of branches) {
                expect(
                  branch,
                  `Mobile control suppresses focus ring in ${relPath}: ${branch}`,
                ).not.toMatch(mobileForbiddenRingRe);
                expect(
                  branch,
                  `Mobile control missing explicit focus-visible ring width in ${relPath}: ${branch}`,
                ).toMatch(mobileRingWidthRe);
                expect(
                  branch,
                  `Mobile control missing bright focus-visible ring color in ${relPath}: ${branch}`,
                ).toMatch(mobileRingColorRe);
                if (/\bbtn-accent\b/.test(branch)) {
                  totalBtnAccentControls += 1;
                  expect(
                    branch,
                    `.btn-accent CTA missing focus-visible:ring-offset-1 in ${relPath}: ${branch}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-1(?=$|[\s"'`])/);
                  expect(
                    branch,
                    `.btn-accent CTA missing dark focus-visible:ring-offset-[#0...] color in ${relPath}: ${branch}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/);
                }
              }
            }
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
    expect(totalMobileControls).toBeGreaterThanOrEqual(85);
    expect(totalBtnAccentControls).toBeGreaterThanOrEqual(13);

    // Lock SongPrepSheet typographic −5, monochrome BPM fallback, inset steppers, and z-10 Direction buttons
    expect(prepSrc).toContain("−5");
    expect(prepSrc).not.toContain("text-[#38BDF8]");
    const prepButtons = extractMatchingJsxTags(prepSrc, /<button\b/g);
    const prepDecSpeed = prepButtons.find((t) => t.includes("Decrease scroll speed"));
    const prepIncSpeed = prepButtons.find((t) => t.includes("Increase scroll speed"));
    const prepDecSync = prepButtons.find((t) => t.includes("Decrease audio sync"));
    const prepIncSync = prepButtons.find((t) => t.includes("Increase audio sync"));
    const prepDirBtn = prepButtons.find((t) => t.includes("handleDirectionChange"));
    expect(prepDecSpeed).toContain("rounded-l-xl");
    expect(prepDecSpeed).toContain("focus-visible:ring-inset");
    expect(prepIncSpeed).toContain("rounded-r-xl");
    expect(prepIncSpeed).toContain("focus-visible:ring-inset");
    expect(prepDecSync).toContain("rounded-l-xl");
    expect(prepDecSync).toContain("focus-visible:ring-inset");
    expect(prepIncSync).toContain("rounded-r-xl");
    expect(prepIncSync).toContain("focus-visible:ring-inset");
    expect(prepDirBtn, "Missing SongPrepSheet Direction toggle button").toBeDefined();
    expect(prepDirBtn).toContain("focus-visible:z-10");

    // Lock LibraryScreen monochrome icons/hover, z-10 filter pills & row Play, search input focus border, and AAA PlayResultsView holdNgCount
    const libSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "LibraryScreen.tsx"), "utf-8"),
    );
    expect(libSrc).not.toContain("text-[#38BDF8]");
    expect(libSrc).not.toContain("hover:border-[#38BDF8]");
    const libButtons = extractMatchingJsxTags(libSrc, /<button\b/g);
    const libFilterBtn = libButtons.find((t) => t.includes("setFilter("));
    expect(libFilterBtn, "Missing LibraryScreen filter button").toBeDefined();
    expect(libFilterBtn).toContain("focus-visible:z-10");
    const libPlayBtn = libButtons.find((t) => t.includes("Play ${song.title}"));
    expect(libPlayBtn, "Missing LibraryScreen row Play button").toBeDefined();
    expect(libPlayBtn).toContain("focus-visible:z-10");
    const libMoreBtn = libButtons.find((t) =>
      t.includes("More options for ${song.title}"),
    );
    expect(libMoreBtn, "Missing LibraryScreen row More button").toBeDefined();
    expect(libPlayBtn).toContain("w-11 h-11");
    expect(libMoreBtn).toContain("w-11 h-11");
    expect(libMoreBtn).toContain("relative");
    expect(libMoreBtn).toContain("focus-visible:z-10");
    const libInputs = extractMatchingJsxTags(libSrc, /<input\b/g);
    expect(libSrc).toContain(
      "flex flex-wrap items-center gap-x-1 min-[360px]:gap-x-1.5 gap-y-1 pt-0.5 min-w-0",
    );
    expect(libSrc).toContain("whitespace-nowrap shrink-0");
    expect(libSrc).toContain("Clear search");
    expect(libSrc).not.toContain("Clear Search");
    expect(libInputs.length).toBe(1);
    expect(libInputs[0]).toContain("focus:border-[#38BDF8] focus:outline-none");

    expect(resultsSrc).toContain("text-[#FF8FA3]");
    expect(resultsSrc).not.toMatch(/<span[^>]*text-\[#FF6B84\][^>]*>\s*\{summary\.holdNgCount\}/);
    // Lock PlayResultsView landscape height compaction across header, scroll container, and both Autoplay + Play stacks
    expect(resultsSrc).toContain(
      "[@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.25rem)] [@media(max-height:500px)]:pb-1.5",
    );
    expect(resultsSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)]",
    );
    const resultsCompactStacks = resultsSrc.match(
      /\[@media\(max-height:500px\)\]:py-1\.5 \[@media\(max-height:500px\)\]:space-y-3/g,
    );
    expect(resultsCompactStacks).toHaveLength(2);

    // Lock Wave 28B narrow-320px & compact-height layout guards on SettingsScreen & PlayAlongScreen
    expect(settingsSrc.match(/w-\[164px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(2);
    expect(
      settingsSrc.match(
        /\[@media\(min-height:451px\)_and_\(max-height:600px\)\]:py-2\.5/g,
      ),
    ).toHaveLength(4);
    expect(settingsSrc.match(/\[@media\(max-height:450px\)\]:py-2(?![.\d])/g)).toHaveLength(4);
    const settingsBtns = extractMatchingJsxTags(settingsSrc, /<button\b/g);
    const clearCacheBtn = settingsBtns.find((t) => t.includes("onClearCache"));
    expect(clearCacheBtn, "Missing SettingsScreen Clear Cache button").toBeDefined();
    expect(clearCacheBtn).toContain("shrink-0");
    expect(playPauseSrc.match(/w-\[156px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(3);
    expect(playPauseSrc).toContain("w-full min-[360px]:w-[180px] shrink-0");
    expect(playPauseSrc).toContain("[@media(max-height:500px)]:space-y-2");
    const playSteppers = extractMatchingJsxTags(playPauseSrc, /<DifficultyStepper\b/g);
    expect(playSteppers).toHaveLength(1);
    expect(playSteppers[0]).toContain('className="w-full"');

    // Lock Wave 32B <360px compact LibraryScreen song rows (frees +38px title width & keeps 44x44 actions)
    expect(libSrc).toContain(
      "gap-1 min-[360px]:gap-2 pr-1 pl-2 py-2 min-[360px]:pr-1.5 min-[360px]:pl-2.5 min-[360px]:py-2.5",
    );
    expect(libSrc).toContain("gap-2 min-[360px]:gap-3");
    expect(libSrc).toContain("w-12 h-12 min-[360px]:w-16 min-[360px]:h-16");
    expect(libSrc).toContain("space-y-0.5 min-[360px]:space-y-1");
    expect(libSrc).toContain("text-[14px] min-[360px]:text-[15px]");
    expect(libSrc).toContain("px-1 min-[360px]:px-1.5");
    expect(libSrc).toContain("gap-0 min-[360px]:gap-0.5");
    expect(libSrc).toContain(
      "px-3 min-[360px]:px-4 pt-2.5 min-[360px]:pt-3 pb-6 max-w-lg mx-auto space-y-3 min-[360px]:space-y-4",
    );

    // Lock Wave 34B <360px zero-crowd layout guards & aria-live parity on SongPrepSheet, PlayAlongScreen, SongEditSheet & AudioSyncModal
    const prepNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    expect(prepNarrowSrc.match(/w-\[156px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(3);
    expect(prepNarrowSrc).toContain("p-3.5 min-[360px]:p-4");
    expect(prepNarrowSrc).toContain("grid-cols-[1fr_auto_1fr]");
    expect(prepNarrowSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSpeed\(scrollSpeed\)\}/);
    expect(prepNarrowSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(audioOffsetMs\)\}/);
    // Options summary button must not override its visible summary text with aria-label="Options"
    const prepOptionsBtn = extractMatchingJsxTags(prepNarrowSrc, /<button\b/g).find((t) =>
      t.includes("setOptionsOpen(true)"),
    );
    expect(prepOptionsBtn, "Missing SongPrepSheet Options trigger button").toBeDefined();
    expect(prepOptionsBtn).not.toContain('aria-label="Options"');

    // Sibling PlayPauseOverlay Options steppers also announce live value changes
    expect(playPauseSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSpeed\(scrollSpeed\)\}/);
    expect(playPauseSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(audioOffsetMs\)\}/);

    const editNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongEditSheet.tsx"), "utf-8"),
    );
    expect(editNarrowSrc.match(/min-w-\[140px\] flex-1/g)).toHaveLength(2);
    expect(editNarrowSrc.match(/flex items-center gap-2 shrink-0 ml-auto/g)).toHaveLength(2);

    const syncNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioSyncModal.tsx"), "utf-8"),
    );
    expect(syncNarrowSrc).toContain("p-3.5 min-[360px]:p-4");
    expect(syncNarrowSrc).toContain("grid-cols-[1fr_auto_1fr]");
    expect(syncNarrowSrc).toContain("w-[164px] min-[360px]:w-[180px]");

    // Lock Wave 36B: full-screen overlays covering BottomNav use uniform +1rem bottom
    // breathing room (matching AudioSyncModal) instead of BottomNav's tighter pb-safe-nav (+0.5rem),
    // and PlayResultsView scales hero metrics + spans Holds/Notes Hit full-width to prevent 320px/360px label crushes
    expect(prepNarrowSrc).not.toContain("pb-safe-nav");
    expect(
      prepNarrowSrc.match(/pb-\[calc\(var\(--sc-safe-bottom\)\+1rem\)\]/g),
    ).toHaveLength(2);
    expect(prepNarrowSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)]",
    );
    expect(prepNarrowSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)]",
    );
    expect(playScreenSrc).not.toContain("pb-safe-nav");
    expect(playPauseSrc).not.toContain("pb-safe-nav");
    expect(playPauseSrc).toContain("pb-[calc(var(--sc-safe-bottom)+1rem)]");
    expect(playPauseSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)]",
    );
    expect(resultsSrc).not.toContain("pb-safe-nav");
    expect(resultsSrc).toContain("pb-[calc(var(--sc-safe-bottom)+1rem)]");
    expect(resultsSrc.match(/text-\[24px\] min-\[360px\]:text-\[28px\]/g)).toHaveLength(2);
    expect(resultsSrc).toContain("gap-x-3 min-[360px]:gap-x-5");
    expect(resultsSrc).toContain("text-[13px] min-[360px]:text-[14px]");
    expect(resultsSrc).toContain(
      'col-span-2 pt-2 mt-0.5 border-t border-white/[0.06] flex items-center justify-between',
    );

    // Lock Wave 38A: GenerateScreen form Enter-submit + non-contradictory Play/Pause label + live status,
    // and SettingsScreen AudioSync preload + live offset readout + disabled cursor parity
    const genFormMatch = genSrc.match(/<form\b[\s\S]*?<\/form>/);
    expect(genFormMatch, "Missing GenerateScreen selected-audio <form>").not.toBeNull();
    const genFormBlock = genFormMatch![0];
    const genFormTags = extractAllJsxOpeningTags(genSrc).filter((t) =>
      /^<form\b/.test(t),
    );
    expect(genFormTags).toHaveLength(1);
    expect(genFormTags[0]).toContain("noValidate");
    expect(genFormTags[0]).toMatch(
      /onSubmit=\{\(e\) => \{\s*e\.preventDefault\(\);\s*if \(customTitle\.trim\(\)\.length === 0\) return;\s*stopPreviewNow\(\);\s*onStartGenerate\(\);\s*\}\}/,
    );
    expect(genFormBlock).toContain("<AudioPreviewCard");
    expect(genFormBlock).toContain("id={titleInputId}");
    expect(genFormBlock).toContain("id={artistInputId}");
    expect(genFormBlock).toMatch(/<button[^>]*type="submit"[^>]*>\s*Generate Chart\s*<\/button>/);

    const genBtnTags = extractAllJsxOpeningTags(genCombinedSrc).filter((t) =>
      /^<button\b/.test(t),
    );
    const genSubmitBtns = genBtnTags.filter((t) => t.includes('type="submit"'));
    expect(genSubmitBtns).toHaveLength(1);
    for (const nonSubmitBtn of genBtnTags.filter((t) => !t.includes('type="submit"'))) {
      expect(
        nonSubmitBtn,
        `Non-submit GenerateScreen button missing explicit type="button": ${nonSubmitBtn.slice(0, 120)}`,
      ).toContain('type="button"');
    }
    for (const disabledBtn of genBtnTags.filter((t) => /\bdisabled(?==|\s|>|$)/.test(t))) {
      expect(
        disabledBtn,
        `Disabled GenerateScreen button missing disabled:cursor-not-allowed: ${disabledBtn.slice(0, 120)}`,
      ).toContain("disabled:cursor-not-allowed");
    }
    const genRangeInputs = extractAllJsxOpeningTags(genCombinedSrc).filter(
      (t) => /^<input\b/.test(t) && t.includes('type="range"'),
    );
    expect(genRangeInputs.length).toBeGreaterThanOrEqual(1);
    for (const genRangeInput of genRangeInputs) {
      expect(genRangeInput).toContain("disabled:cursor-not-allowed");
    }

    const genPlayBtn = genBtnTags.find((t) =>
      t.includes('previewActive ? "Pause audio preview" : "Play audio preview"'),
    );
    expect(genPlayBtn, "Missing AudioPreviewCard preview Play/Pause button").toBeDefined();
    expect(genPlayBtn).not.toContain("aria-pressed");
    expect(audioPreviewSrc).toMatch(
      /<div[^>]*title=\{filename\}[^>]*truncate[^>]*>\s*\{filename\}\s*<\/div>/,
    );
    expect(genSrc).toMatch(
      /<div[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>(?:(?!<\/div>)[\s\S])*?Chart ready to resume/,
    );
    expect(audioPreviewSrc).toMatch(
      /<p[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>\s*\{previewError\}\s*<\/p>/,
    );

    expect(settingsSrc).toMatch(
      /const preloadAudioSync = \(\) => \{\s*if \(onOpenAudioSync\) return;\s*void lazyAudioSyncModal\.load\(\)\.catch\(\(\) => \{\}\);\s*\};/,
    );
    const settingsBtnTags = extractAllJsxOpeningTags(settingsSrc).filter((t) =>
      /^<button\b/.test(t),
    );
    const calibrateBtn = settingsBtnTags.find(
      (t) => t.includes("onOpenAudioSync") && t.includes("setCalibratorOpen"),
    );
    expect(calibrateBtn, "Missing SettingsScreen Calibrate button").toBeDefined();
    expect(calibrateBtn).toContain("onMouseEnter={preloadAudioSync}");
    expect(calibrateBtn).toContain("onFocus={preloadAudioSync}");
    expect(calibrateBtn).toContain("onTouchStart={preloadAudioSync}");
    expect(settingsSrc).toMatch(
      /aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(settings\.audioOffsetMs\)\}/,
    );
    for (const label of ["Decrease scroll speed", "Increase scroll speed"]) {
      const btn = settingsBtnTags.find((t) => t.includes(`aria-label="${label}"`));
      expect(btn, `Missing SettingsScreen ${label} button`).toBeDefined();
      expect(btn).toContain("disabled:cursor-not-allowed");
    }
    const settingsClearCacheBtn = settingsBtnTags.find((t) =>
      t.includes("disabled={clearingCache}"),
    );
    expect(settingsClearCacheBtn, "Missing SettingsScreen Clear Cache button").toBeDefined();
    expect(settingsClearCacheBtn).toContain("disabled:cursor-not-allowed");

    // Lock Wave 42B Mobile App reliability & iOS audio-session parity via TypeScript AST:
    // configurePlaybackAudioSession in Play launch/start/resume, persistent live-region toast
    // outside inert containers, fresh storageBytes after clearCache, and guarded catch handlers
    const appRaw = fs.readFileSync(path.join(MOBILE_SRC, "App.tsx"), "utf-8");
    const appSf = ts.createSourceFile("App.tsx", appRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    const playRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "screens", "PlayAlongScreen.tsx"),
      "utf-8",
    );
    const playSf = ts.createSourceFile(
      "PlayAlongScreen.tsx",
      playRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const extractUseCallbackBody = (sf: ts.SourceFile, varName: string): ts.Block => {
      let found: ts.Block | null = null;
      const walk = (node: ts.Node): void => {
        if (found) return;
        if (
          ts.isVariableDeclaration(node) &&
          ts.isIdentifier(node.name) &&
          node.name.text === varName &&
          node.initializer &&
          ts.isCallExpression(node.initializer) &&
          ts.isIdentifier(node.initializer.expression) &&
          node.initializer.expression.text === "useCallback" &&
          node.initializer.arguments.length >= 1
        ) {
          const cb = node.initializer.arguments[0];
          if (ts.isArrowFunction(cb) && ts.isBlock(cb.body)) {
            found = cb.body;
            return;
          }
        }
        ts.forEachChild(node, walk);
      };
      walk(sf);
      expect(found, `Missing useCallback(${varName})`).not.toBeNull();
      return found!;
    };
    const hasCallTo = (root: ts.Node, calleeName: string): boolean => {
      let hit = false;
      const walk = (node: ts.Node): void => {
        if (hit) return;
        if (
          ts.isCallExpression(node) &&
          ts.isIdentifier(node.expression) &&
          node.expression.text === calleeName
        ) {
          hit = true;
          return;
        }
        ts.forEachChild(node, walk);
      };
      walk(root);
      return hit;
    };
    const findTryCatchBlock = (root: ts.Node): ts.TryStatement | null => {
      let hit: ts.TryStatement | null = null;
      const walk = (node: ts.Node): void => {
        if (hit) return;
        if (ts.isTryStatement(node) && node.catchClause) {
          hit = node;
          return;
        }
        ts.forEachChild(node, walk);
      };
      walk(root);
      return hit;
    };

    expect(
      hasCallTo(extractUseCallbackBody(appSf, "handleLaunchPlay"), "configurePlaybackAudioSession"),
    ).toBe(true);
    expect(
      hasCallTo(extractUseCallbackBody(playSf, "startPlaybackRun"), "configurePlaybackAudioSession"),
    ).toBe(true);
    expect(
      hasCallTo(extractUseCallbackBody(playSf, "handleResume"), "configurePlaybackAudioSession"),
    ).toBe(true);

    // Every storage & settings mutation handler catches errors via showToast(toFriendlyMobileError(...))
    const genHookRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "hooks", "useMobileGeneration.ts"),
      "utf-8",
    );
    const genHookSf = ts.createSourceFile(
      "useMobileGeneration.ts",
      genHookRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const libHookRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "hooks", "useMobileLibrary.ts"),
      "utf-8",
    );
    const libHookSf = ts.createSourceFile(
      "useMobileLibrary.ts",
      libHookRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    for (const [sf, handlerName] of [
      [genHookSf, "handleDiscardPending"],
      [libHookSf, "handleResetScores"],
      [libHookSf, "handleDeleteSong"],
      [libHookSf, "handleClearCache"],
      [libHookSf, "handleChangeOffset"],
      [libHookSf, "handleToggleHaptics"],
      [libHookSf, "handleChangeScrollDirection"],
      [libHookSf, "handleChangeScrollSpeed"],
    ] as const) {
      const body = extractUseCallbackBody(sf, handlerName);
      const tryStmt = findTryCatchBlock(body);
      expect(tryStmt, `${handlerName} missing try/catch`).not.toBeNull();
      expect(
        hasCallTo(tryStmt!.catchClause!, "toFriendlyMobileError"),
        `${handlerName} catch missing toFriendlyMobileError`,
      ).toBe(true);
      expect(
        hasCallTo(tryStmt!.catchClause!, "showToast"),
        `${handlerName} catch missing showToast`,
      ).toBe(true);
    }
    expect(appRaw).not.toContain('sharedAudioRef.current.src = ""');
    expect(appRaw).toContain('sharedAudioRef.current.removeAttribute("src")');
    expect(appRaw).toContain("sharedAudioRef.current.load()");
    const clearCacheBody = extractUseCallbackBody(libHookSf, "handleClearCache");
    const clearCacheTryText = findTryCatchBlock(clearCacheBody)!.tryBlock.getText(libHookSf);
    expect(clearCacheTryText).toContain("libraryStore.clearCache()");
    expect(clearCacheTryText).toMatch(/libraryStore\s*\.getStorageUsageBytes\(\)\s*\.catch\(\(\) => null\)/);
    expect(clearCacheTryText).toContain("setStorageBytes(nextBytes)");
    expect(clearCacheTryText).toContain('showToast("Cache cleared.")');

    // Persistent live-region toast: unconditionally mounted (not inside a conditional expression),
    // outside any inert ancestor, toggles visible styling vs "sr-only", and renders {toast ?? ""}.
    let toastNode: ts.JsxElement | null = null;
    const findToastNode = (node: ts.Node): void => {
      if (toastNode) return;
      if (ts.isJsxElement(node) && node.openingElement.tagName.getText(appSf) === "div") {
        const attrMap = new Map<string, string>();
        for (const prop of node.openingElement.attributes.properties) {
          if (ts.isJsxAttribute(prop) && prop.initializer) {
            attrMap.set(prop.name.getText(appSf), prop.initializer.getText(appSf));
          }
        }
        if (
          attrMap.get("role") === '"status"' &&
          attrMap.get("aria-live") === '"polite"' &&
          attrMap.get("aria-atomic") === '"true"'
        ) {
          toastNode = node;
          return;
        }
      }
      ts.forEachChild(node, findToastNode);
    };
    findToastNode(appSf);
    expect(toastNode, "Missing persistent aria-live toast <div> in App.tsx").not.toBeNull();
    let ancestor: ts.Node | undefined = toastNode!.parent;
    while (ancestor) {
      expect(
        ts.isBinaryExpression(ancestor) || ts.isConditionalExpression(ancestor),
        "Toast live region must be unconditionally mounted (not conditionally rendered)",
      ).toBe(false);
      if (ts.isJsxElement(ancestor)) {
        const hasInert = ancestor.openingElement.attributes.properties.some(
          (p) => ts.isJsxAttribute(p) && p.name.getText(appSf) === "inert",
        );
        expect(
          hasInert,
          "Toast live region must sit outside inert overlay/background wrappers",
        ).toBe(false);
      }
      ancestor = ancestor.parent;
    }
    const toastClsAttr = toastNode!.openingElement.attributes.properties.find(
      (p): p is ts.JsxAttribute => ts.isJsxAttribute(p) && p.name.getText(appSf) === "className",
    );
    expect(toastClsAttr?.initializer && ts.isJsxExpression(toastClsAttr.initializer)).toBe(true);
    const toastClsExpr = (toastClsAttr!.initializer as ts.JsxExpression).expression!;
    expect(ts.isConditionalExpression(toastClsExpr)).toBe(true);
    const toastCond = toastClsExpr as ts.ConditionalExpression;
    expect(toastCond.condition.getText(appSf)).toBe("toast");
    expect(ts.isStringLiteral(toastCond.whenTrue) && toastCond.whenTrue.text.includes("sc-toast-offset")).toBe(true);
    expect(ts.isStringLiteral(toastCond.whenFalse) && toastCond.whenFalse.text === "sr-only").toBe(true);
    const toastChildExprs = toastNode!.children.filter(ts.isJsxExpression);
    expect(toastChildExprs.some((c) => c.expression?.getText(appSf) === 'toast ?? ""')).toBe(true);

    // Lock Wave 44A via TypeScript AST: BottomNav sr-only pending indicator (zero aria-label on <span>),
    // inactive-only hover/focus/touch tab chunk preloading wired in App.tsx, and OverlayLoadingFallback
    // aria-busy + 2000ms delayed Cancel keyed on boolean hasCancel (immune to parent re-render churn)
    const navRaw = fs.readFileSync(path.join(MOBILE_SRC, "components", "BottomNav.tsx"), "utf-8");
    const navSf = ts.createSourceFile("BottomNav.tsx", navRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let navSpanHasAriaLabel = false;
    let navPreloadGuarded = false;
    let navBtnHasPreloadHandlers = false;
    const walkNav = (node: ts.Node): void => {
      if (ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) {
        const tag = node.tagName.getText(navSf);
        if (tag === "span") {
          for (const p of node.attributes.properties) {
            if (ts.isJsxAttribute(p) && p.name.getText(navSf) === "aria-label") {
              navSpanHasAriaLabel = true;
            }
          }
        }
        if (tag === "button") {
          const attrs = new Map<string, string>();
          for (const p of node.attributes.properties) {
            if (ts.isJsxAttribute(p) && p.initializer) {
              attrs.set(p.name.getText(navSf), p.initializer.getText(navSf));
            }
          }
          if (
            attrs.get("onMouseEnter") === "{preload}" &&
            attrs.get("onFocus") === "{preload}" &&
            attrs.get("onTouchStart") === "{preload}"
          ) {
            navBtnHasPreloadHandlers = true;
          }
        }
      }
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "preload" &&
        node.initializer &&
        ts.isConditionalExpression(node.initializer)
      ) {
        const condText = node.initializer.condition.getText(navSf).replace(/\s+/g, " ");
        if (condText === "!active && onPreloadTab") {
          navPreloadGuarded = true;
        }
      }
      ts.forEachChild(node, walkNav);
    };
    walkNav(navSf);
    expect(navSpanHasAriaLabel, "BottomNav must not put aria-label on a generic <span>").toBe(false);
    expect(navPreloadGuarded, "BottomNav preload must be guarded by !active && onPreloadTab").toBe(true);
    expect(navBtnHasPreloadHandlers, "BottomNav tab button missing preload mouse/focus/touch handlers").toBe(true);

    // App.tsx <BottomNav onPreloadTab={...} /> must warm lazyGenerateScreen & lazySettingsScreen per tab
    let appPreloadBody: ts.Node | null = null;
    const findAppBottomNav = (node: ts.Node): void => {
      if (appPreloadBody) return;
      if (
        (ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) &&
        node.tagName.getText(appSf) === "BottomNav"
      ) {
        for (const p of node.attributes.properties) {
          if (
            ts.isJsxAttribute(p) &&
            p.name.getText(appSf) === "onPreloadTab" &&
            p.initializer &&
            ts.isJsxExpression(p.initializer) &&
            p.initializer.expression
          ) {
            appPreloadBody = p.initializer.expression;
            return;
          }
        }
      }
      ts.forEachChild(node, findAppBottomNav);
    };
    findAppBottomNav(appSf);
    expect(appPreloadBody, "Missing onPreloadTab prop on <BottomNav /> in App.tsx").not.toBeNull();
    const appPreloadText = appPreloadBody!.getText(appSf);
    expect(appPreloadText).toMatch(/tab === "generate"[\s\S]*?lazyGenerateScreen\.load\(\)\.catch\(\(\) => \{\}\)/);
    expect(appPreloadText).toMatch(/tab === "settings"[\s\S]*?lazySettingsScreen\.load\(\)\.catch\(\(\) => \{\}\)/);

    // ChunkErrorBoundary.tsx OverlayLoadingFallback AST locks:
    const boundaryRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "components", "ChunkErrorBoundary.tsx"),
      "utf-8",
    );
    const boundarySf = ts.createSourceFile(
      "ChunkErrorBoundary.tsx",
      boundaryRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let delayVal = "";
    let overlayFn: ts.FunctionDeclaration | null = null;
    const walkBoundaryTop = (node: ts.Node): void => {
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "OVERLAY_CANCEL_DELAY_MS" &&
        node.initializer
      ) {
        delayVal = node.initializer.getText(boundarySf);
      }
      if (ts.isFunctionDeclaration(node) && node.name?.text === "OverlayLoadingFallback") {
        overlayFn = node;
      }
      ts.forEachChild(node, walkBoundaryTop);
    };
    walkBoundaryTop(boundarySf);
    expect(delayVal).toBe("2000");
    expect(overlayFn, "Missing OverlayLoadingFallback function").not.toBeNull();
    let overlayHasAtomicStatus = false;
    let overlayHasClearTimeout = false;
    let overlayDepsMatchHasCancel = false;
    let overlayHasCancelBtn = false;
    const walkOverlay = (node: ts.Node, inStatus: boolean): void => {
      let nextInStatus = inStatus;
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(boundarySf);
        const attrs = new Map<string, string>();
        for (const p of open.attributes.properties) {
          if (ts.isJsxAttribute(p)) {
            attrs.set(
              p.name.getText(boundarySf),
              p.initializer ? p.initializer.getText(boundarySf) : "true",
            );
          }
        }
        expect(attrs.has("aria-busy"), "OverlayLoadingFallback must not suppress status via aria-busy").toBe(false);
        if (
          tag === "div" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"'
        ) {
          overlayHasAtomicStatus = true;
          nextInStatus = true;
        }
        if (
          tag === "button" &&
          attrs.get("type") === '"button"' &&
          attrs.get("onClick") === "{onCancel}" &&
          (attrs.get("className") ?? "").includes("min-h-[44px]") &&
          (attrs.get("className") ?? "").includes("focus-visible:ring-2")
        ) {
          expect(inStatus, "OverlayLoadingFallback Cancel button must sit outside role='status'").toBe(false);
          overlayHasCancelBtn = true;
        }
      }
      if (
        ts.isCallExpression(node) &&
        ts.isIdentifier(node.expression) &&
        node.expression.text === "useEffect" &&
        node.arguments.length === 2
      ) {
        const depsText = node.arguments[1].getText(boundarySf).replace(/\s+/g, " ");
        if (depsText === "[hasCancel, initialShowCancel]") {
          overlayDepsMatchHasCancel = true;
          if (node.arguments[0].getText(boundarySf).includes("clearTimeout")) {
            overlayHasClearTimeout = true;
          }
        }
      }
      ts.forEachChild(node, (c) => walkOverlay(c, nextInStatus));
    };
    walkOverlay(overlayFn!, false);
    expect(overlayHasAtomicStatus, "OverlayLoadingFallback missing atomic role='status'").toBe(true);
    expect(overlayDepsMatchHasCancel, "OverlayLoadingFallback timer must depend on [hasCancel, initialShowCancel]").toBe(true);
    expect(overlayHasClearTimeout, "OverlayLoadingFallback effect missing clearTimeout cleanup").toBe(true);
    expect(overlayHasCancelBtn, "OverlayLoadingFallback missing >=44px focus-visible Cancel button").toBe(true);
  });
});
