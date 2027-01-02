import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  DESKTOP_DIR,
  collectDesktopFiles,
  extractJsxTags,
  stripComments,
} from "./_desktopHygieneHelpers";

describe("Desktop Studio repo-wide AST focus-visible, accent-ring, and Escape hygiene", () => {
  it("enforces 100% Desktop TSX AST per-branch focus-visible rings, .btn-accent parity, and zero ASCII ellipsis/minus", () => {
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
    const quickPolishSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "QuickPolish.tsx"), "utf-8"),
    );
    const hwSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "HardwareMenu.tsx"), "utf-8"),
    );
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
    const waveformSrc = stripComments(
      fs.readFileSync(path.resolve(DESKTOP_DIR, "components", "WaveformPlayer.tsx"), "utf-8"),
    );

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
});
