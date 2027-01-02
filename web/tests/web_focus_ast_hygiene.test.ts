import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  WEB_SRC,
  collectSourceFiles,
  combineWebClasses,
  expandTsExprText,
  expandWebClassExpr,
  extractJsxTags,
  isEffectivelyHiddenWebClass,
  parseAstroAttrs,
  readUserFacingFiles,
  stripCodeComments,
  webBtnAccentRe,
  webForbiddenRingRe,
  webInteractiveRoles,
  webRangeOutlineSuppressRe,
  webRingColorRe,
  webRingWidthRe,
} from "./_webHygieneHelpers";

describe("Website typography, touch-target, and AST focus-visible hygiene", () => {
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

  });
});
