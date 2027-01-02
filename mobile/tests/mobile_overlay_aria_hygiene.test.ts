import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { MOBILE_SRC } from "./_hygieneHelpers";

describe("Mobile overlay and play-along ARIA hygiene", () => {
  it("enforces Wave 48A active-only aria-controls, aria-busy, aria-atomic, disabled:cursor-not-allowed, and AAA delete contrast across mobile overlays", () => {
    const getAttrMap = (
      attrs: ts.JsxAttributes,
      sf: ts.SourceFile,
    ): Map<string, string> => {
      const m = new Map<string, string>();
      for (const p of attrs.properties) {
        if (ts.isJsxAttribute(p)) {
          m.set(
            p.name.getText(sf),
            p.initializer ? p.initializer.getText(sf) : "true",
          );
        }
      }
      return m;
    };
    const getAttrNode = (
      attrs: ts.JsxAttributes,
      sf: ts.SourceFile,
      name: string,
    ): ts.JsxAttribute | undefined =>
      attrs.properties.find(
        (p): p is ts.JsxAttribute =>
          ts.isJsxAttribute(p) && p.name.getText(sf) === name,
      );
    const combineCls = (a: string[], b: string[]): string[] => {
      const out: string[] = [];
      for (const x of a) for (const y of b) out.push(x && y ? `${x} ${y}` : x || y);
      return out;
    };
    const expandClassExpr = (node: ts.Expression): string[] => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return [node.text];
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
          acc = combineCls(acc, expandClassExpr(span.expression));
          if (span.literal.text) acc = combineCls(acc, [span.literal.text]);
        }
        return acc;
      }
      return [""];
    };
    const getClassBranches = (attrs: ts.JsxAttributes, sf: ts.SourceFile): string[] => {
      const attr = getAttrNode(attrs, sf, "className");
      if (!attr?.initializer) return [""];
      if (ts.isStringLiteral(attr.initializer)) return [attr.initializer.text];
      if (ts.isJsxExpression(attr.initializer) && attr.initializer.expression) {
        return expandClassExpr(attr.initializer.expression);
      }
      return [""];
    };
    const hasExactToken = (branch: string, token: string): boolean =>
      branch.trim().split(/\s+/).includes(token);
    const parseSource = (relPath: string) => {
      const raw = fs.readFileSync(path.join(MOBILE_SRC, relPath), "utf-8");
      const sf = ts.createSourceFile(
        relPath,
        raw,
        ts.ScriptTarget.Latest,
        true,
        ts.ScriptKind.TSX,
      );
      return { raw, sf };
    };
    const parseScreen = (fileName: string) => parseSource(path.join("screens", fileName));
    const hasUseIdVar = (sf: ts.SourceFile, varName: string): boolean => {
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
      walk(sf);
      return found;
    };
    const assertExportAriaLabelTernary = (
      open: ts.JsxOpeningLikeElement,
      sf: ts.SourceFile,
      titleExpr: string,
    ): void => {
      const labelAttr = getAttrNode(open.attributes, sf, "aria-label");
      expect(labelAttr?.initializer).toBeDefined();
      expect(ts.isJsxExpression(labelAttr!.initializer!)).toBe(true);
      const expr = (labelAttr!.initializer as ts.JsxExpression).expression!;
      expect(ts.isConditionalExpression(expr)).toBe(true);
      const cond = expr as ts.ConditionalExpression;
      expect(cond.condition.getText(sf)).toBe("exporting");
      expect(cond.whenTrue.getText(sf)).toBe(`\`Exporting \${${titleExpr}}\``);
      expect(cond.whenFalse.getText(sf)).toBe(
        `\`Export \${${titleExpr}} as StepMania ZIP\``,
      );
    };
    const hasConditionalParent = (
      node: ts.Node,
      sf: ts.SourceFile,
      guardIdent: string,
    ): boolean => {
      let cur: ts.Node | undefined = node.parent;
      while (cur) {
        if (
          ts.isBinaryExpression(cur) &&
          cur.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken &&
          cur.left.getText(sf) === guardIdent
        ) {
          return true;
        }
        cur = cur.parent;
      }
      return false;
    };

    // 1. Every disabled non-backdrop <button> across all overlay screens & extracted panels must include exact token
    // disabled:cursor-not-allowed on EVERY className branch, with zero nested aria-live inside <button>
    // and aria-atomic="true" on every aria-live element.
    const minDisabledCounts: Record<string, number> = {
      "screens/SongPrepSheet.tsx": 5,
      "screens/PlayResultsView.tsx": 1,
      "screens/SongEditSheet.tsx": 10,
      "components/SongTimingPanel.tsx": 5,
    };
    for (const [relPath, minCount] of Object.entries(minDisabledCounts)) {
      const { sf } = parseSource(relPath);
      let disabledBtnCount = 0;
      const walkControls = (node: ts.Node, insideButton: boolean): void => {
        const isJsx = ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node);
        let nextInsideButton = insideButton;
        if (isJsx) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (attrs.has("aria-live")) {
            expect(
              insideButton,
              `${relPath}: aria-live must not be nested inside <button>`,
            ).toBe(false);
            expect(
              attrs.get("aria-atomic"),
              `${relPath}: every aria-live region must set aria-atomic="true"`,
            ).toBe('"true"');
          }
          if (tag === "button") {
            nextInsideButton = true;
            const branches = getClassBranches(open.attributes, sf);
            const isBackdrop =
              branches.every(
                (b) =>
                  hasExactToken(b, "sc-sheet-backdrop") &&
                  hasExactToken(b, "absolute") &&
                  hasExactToken(b, "inset-0"),
              ) && attrs.get("tabIndex") === "{-1}";
            if (attrs.has("disabled") && !isBackdrop) {
              disabledBtnCount += 1;
              for (const b of branches) {
                expect(
                  hasExactToken(b, "disabled:cursor-not-allowed"),
                  `${relPath} disabled button branch missing disabled:cursor-not-allowed: ${b}`,
                ).toBe(true);
                expect(
                  b,
                  `${relPath} disabled button overrides cursor-not-allowed: ${b}`,
                ).not.toMatch(/\bdisabled:cursor-(?!not-allowed\b)\S+/);
              }
            }
          }
        }
        ts.forEachChild(node, (child) => walkControls(child, nextInsideButton));
      };
      walkControls(sf, false);
      expect(disabledBtnCount, `${relPath} disabled button count`).toBeGreaterThanOrEqual(minCount);
    }

    // 2. SongPrepSheet: useId() optionsTitleId, Options dialog aria-labelledby + unique nested h2, Export ternary & aria-busy, 2 live steppers
    {
      const { sf } = parseScreen("SongPrepSheet.tsx");
      expect(hasUseIdVar(sf, "optionsTitleId")).toBe(true);
      let foundExportBusy = false;
      let optionsDialogCount = 0;
      let optionsHeadingTotal = 0;
      let optionsHeadingInsideDialog = 0;
      let foundSpeedGroup = false;
      let foundSyncGroup = false;
      let foundHiddenAutoplayTrack = false;
      const liveExprs: string[] = [];
      const walkPrep = (node: ts.Node, inOptionsDialog: boolean): void => {
        let nextInDialog = inOptionsDialog;
        if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (tag === "button" && attrs.get("disabled") === "{exporting}") {
            foundExportBusy = true;
            expect(attrs.get("aria-busy")).toBe("{exporting || undefined}");
            assertExportAriaLabelTernary(open, sf, "song.title");
          }
          if (
            tag === "div" &&
            attrs.get("role") === '"dialog"' &&
            attrs.get("aria-labelledby") === "{optionsTitleId}"
          ) {
            optionsDialogCount += 1;
            expect(attrs.has("aria-label")).toBe(false);
            nextInDialog = true;
          }
          if (tag === "h2" && attrs.get("id") === "{optionsTitleId}") {
            optionsHeadingTotal += 1;
            if (inOptionsDialog) optionsHeadingInsideDialog += 1;
          }
          if (inOptionsDialog && tag === "div" && attrs.get("role") === '"group"') {
            if (attrs.get("aria-label") === '"Scroll speed"') foundSpeedGroup = true;
            if (attrs.get("aria-label") === '"Audio sync"') foundSyncGroup = true;
          }
          if (
            inOptionsDialog &&
            ts.isJsxElement(node) &&
            tag === "button" &&
            attrs.get("role") === '"switch"' &&
            attrs.get("aria-label") === '"Toggle autoplay"'
          ) {
            for (const child of node.children) {
              if (ts.isJsxElement(child) && child.openingElement.tagName.getText(sf) === "span") {
                const trackAttrs = getAttrMap(child.openingElement.attributes, sf);
                if (trackAttrs.get("aria-hidden") === '"true"') {
                  foundHiddenAutoplayTrack = true;
                }
              }
            }
          }
          if (
            ts.isJsxElement(node) &&
            tag === "span" &&
            attrs.get("role") === '"status"' &&
            attrs.get("aria-live") === '"polite"' &&
            attrs.get("aria-atomic") === '"true"'
          ) {
            liveExprs.push(node.getText(sf));
          }
        }
        ts.forEachChild(node, (c) => walkPrep(c, nextInDialog));
      };
      walkPrep(sf, false);
      expect(foundExportBusy).toBe(true);
      expect(optionsDialogCount).toBe(1);
      expect(optionsHeadingTotal).toBe(1);
      expect(optionsHeadingInsideDialog).toBe(1);
      expect(foundSpeedGroup, "SongPrepSheet Options missing Scroll speed group").toBe(true);
      expect(foundSyncGroup, "SongPrepSheet Options missing Audio sync group").toBe(true);
      expect(foundHiddenAutoplayTrack, "SongPrepSheet Autoplay switch track missing aria-hidden='true'").toBe(true);
      expect(liveExprs.some((t) => t.includes("{formatSpeed(scrollSpeed)}"))).toBe(true);
      expect(liveExprs.some((t) => t.includes("{formatSignedOffsetMs(audioOffsetMs)}"))).toBe(true);
      expect(liveExprs).toHaveLength(2);
    }

    // 3. PlayResultsView: useId() timingPanelId, Export ternary & aria-busy, active-only Timing aria-controls + unique gated panel
    {
      const { sf } = parseScreen("PlayResultsView.tsx");
      expect(hasUseIdVar(sf, "timingPanelId")).toBe(true);
      let foundExportBusy = false;
      let timingBtnCount = 0;
      let timingPanelCount = 0;
      const walkResults = (node: ts.Node): void => {
        if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          if (tag === "button" && attrs.get("disabled") === "{exporting}") {
            foundExportBusy = true;
            expect(attrs.get("aria-busy")).toBe("{exporting || undefined}");
            assertExportAriaLabelTernary(open, sf, "songTitle");
          }
          if (tag === "button" && attrs.get("aria-expanded") === "{timingOpen}") {
            timingBtnCount += 1;
            expect(attrs.get("aria-controls")).toBe("{timingOpen ? timingPanelId : undefined}");
          }
          if (tag === "div" && attrs.get("id") === "{timingPanelId}") {
            timingPanelCount += 1;
            expect(hasConditionalParent(node, sf, "timingOpen")).toBe(true);
          }
        }
        ts.forEachChild(node, walkResults);
      };
      walkResults(sf);
      expect(foundExportBusy).toBe(true);
      expect(timingBtnCount).toBe(1);
      expect(timingPanelCount).toBe(1);
    }

    // 4. SongEditSheet (+ extracted SongTimingPanel): useId() timingPanelId, aria-busy on Cover/Save/Export/Listen,
    // active-only gated Timing panel, scoped timing stepper labels, sr-only atomic live timing readout outside <button>,
    // and AAA #FF8FA3 on all 3 delete elements (case-insensitive #ff6b84 ban)
    {
      const { raw, sf } = parseScreen("SongEditSheet.tsx");
      const { raw: panelRaw, sf: panelSf } = parseSource("components/SongTimingPanel.tsx");
      expect(raw).not.toMatch(/#ff6b84/i);
      expect(panelRaw).not.toMatch(/#ff6b84/i);
      expect(raw).not.toMatch(/(?:id|htmlFor)="sc-/);
      expect(panelRaw).not.toMatch(/(?:id|htmlFor)="sc-/);
      expect(hasUseIdVar(sf, "formId")).toBe(true);
      expect(hasUseIdVar(sf, "titleInputId")).toBe(true);
      expect(hasUseIdVar(sf, "artistInputId")).toBe(true);
      expect(hasUseIdVar(sf, "timingPanelId")).toBe(true);
      let foundFormId = false;
      let foundTitleLabel = false;
      let foundTitleInput = false;
      let foundArtistLabel = false;
      let foundArtistInput = false;
      let foundCoverBusy = false;
      let foundSaveBusy = false;
      let foundExportBusy = false;
      let foundTimingPanelUse = false;
      let foundListenBusy = false;
      let timingBtnCount = 0;
      let timingPanelCount = 0;
      let timingGroupCount = 0;
      let liveOffsetCount = 0;
      let previewErrorStatusCount = 0;
      const scopedTimingLabels = new Set<string>();
      let deletePromptAaa = false;
      let deleteConfirmAaa = false;
      let deleteActionAaa = false;
      const walkEdit = (node: ts.Node): void => {
        if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(sf);
          const attrs = getAttrMap(open.attributes, sf);
          const branches = getClassBranches(open.attributes, sf);
          if (tag === "form" && attrs.get("id") === "{formId}") {
            foundFormId = true;
          }
          if (tag === "label" && attrs.get("htmlFor") === "{titleInputId}") {
            foundTitleLabel = true;
          }
          if (tag === "input" && attrs.get("id") === "{titleInputId}") {
            foundTitleInput = true;
          }
          if (tag === "label" && attrs.get("htmlFor") === "{artistInputId}") {
            foundArtistLabel = true;
          }
          if (tag === "input" && attrs.get("id") === "{artistInputId}") {
            foundArtistInput = true;
          }
          if (tag === "SongTimingPanel" && attrs.get("panelId") === "{timingPanelId}") {
            foundTimingPanelUse = true;
          }
          if (tag === "button" && attrs.get("disabled") === "{pickingCover || saving}") {
            foundCoverBusy = true;
            expect(attrs.get("aria-busy")).toBe("{pickingCover || undefined}");
          }
          if (tag === "button" && attrs.get("type") === '"submit"') {
            foundSaveBusy = true;
            expect(attrs.get("disabled")).toBe("{!canSave}");
            expect(attrs.get("aria-busy")).toBe("{saving || undefined}");
          }
          if (tag === "button" && attrs.get("disabled") === "{exporting || saving}") {
            foundExportBusy = true;
            expect(attrs.get("aria-busy")).toBe("{exporting || undefined}");
          }
          if (ts.isJsxElement(node)) {
            const text = node.getText(sf);
            if (tag === "span" && text.includes("Delete saved song?")) {
              deletePromptAaa = branches.every((b) => hasExactToken(b, "text-[#FF8FA3]"));
            }
            if (tag === "button" && attrs.get("onClick")?.includes("onDeleteSong(song)")) {
              deleteConfirmAaa = branches.every((b) => hasExactToken(b, "text-[#FF8FA3]"));
            }
            if (tag === "button" && text.includes("Delete Song")) {
              deleteActionAaa = branches.every((b) => hasExactToken(b, "text-[#FF8FA3]"));
            }
          }
        }
        ts.forEachChild(node, walkEdit);
      };
      walkEdit(sf);

      const walkPanel = (node: ts.Node, inTimingGroup: boolean): void => {
        let nextInTimingGroup = inTimingGroup;
        if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(panelSf);
          const attrs = getAttrMap(open.attributes, panelSf);
          if (tag === "button" && attrs.get("aria-expanded") === "{open}") {
            timingBtnCount += 1;
            expect(attrs.get("aria-controls")).toBe("{open ? panelId : undefined}");
          }
          if (tag === "button" && attrs.get("onClick") === "{onTogglePreview}") {
            foundListenBusy = true;
            expect(attrs.get("aria-busy")).toBe("{isLoading || undefined}");
          }
          if (tag === "div" && attrs.get("id") === "{panelId}") {
            timingPanelCount += 1;
            expect(hasConditionalParent(node, panelSf, "open")).toBe(true);
          }
          if (
            tag === "div" &&
            attrs.get("role") === '"group"' &&
            attrs.get("aria-label") === '"Song timing"'
          ) {
            timingGroupCount += 1;
            nextInTimingGroup = true;
          }
          if (inTimingGroup && tag === "button" && attrs.has("aria-label")) {
            scopedTimingLabels.add(attrs.get("aria-label")!);
          }
          if (
            ts.isJsxElement(node) &&
            tag === "span" &&
            attrs.get("role") === '"status"' &&
            attrs.get("aria-live") === '"polite"' &&
            attrs.get("aria-atomic") === '"true"' &&
            node.getText(panelSf).includes("{formatSignedOffsetMs(effectiveOffsetMs)}")
          ) {
            liveOffsetCount += 1;
          }
          if (
            ts.isJsxElement(node) &&
            tag === "div" &&
            attrs.get("role") === '"status"' &&
            attrs.get("aria-live") === '"polite"' &&
            attrs.get("aria-atomic") === '"true"' &&
            node.getText(panelSf).includes("{previewError")
          ) {
            previewErrorStatusCount += 1;
          }
        }
        ts.forEachChild(node, (c) => walkPanel(c, nextInTimingGroup));
      };
      walkPanel(panelSf, false);

      expect(foundFormId).toBe(true);
      expect(foundTitleLabel).toBe(true);
      expect(foundTitleInput).toBe(true);
      expect(foundArtistLabel).toBe(true);
      expect(foundArtistInput).toBe(true);
      expect(foundCoverBusy).toBe(true);
      expect(foundSaveBusy).toBe(true);
      expect(foundExportBusy).toBe(true);
      expect(foundTimingPanelUse).toBe(true);
      expect(foundListenBusy).toBe(true);
      expect(timingBtnCount).toBe(1);
      expect(timingPanelCount).toBe(1);
      expect(timingGroupCount).toBe(1);
      expect(liveOffsetCount).toBe(1);
      expect(previewErrorStatusCount).toBe(1);
      expect(scopedTimingLabels).toEqual(
        new Set([
          '"Decrease song timing (−5 ms)"',
          '"Reset song timing"',
          '"Increase song timing (+5 ms)"',
        ]),
      );
      expect(deletePromptAaa, '"Delete saved song?" must use AAA text-[#FF8FA3]').toBe(true);
      expect(deleteConfirmAaa, 'Confirm "Delete" button must use AAA text-[#FF8FA3]').toBe(true);
      expect(deleteActionAaa, '"Delete Song" button must use AAA text-[#FF8FA3]').toBe(true);
    }
  });

  it("enforces Wave 49A PlayAlongHud GPU scaleX/ARIA/pointer-only blur and PlayAlongScreen playfield region + keyboard modifier guards", () => {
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

    const hudRaw = fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayAlongHud.tsx"), "utf-8");
    const hudSf = ts.createSourceFile("PlayAlongHud.tsx", hudRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let pauseBtnCount = 0;
    let progressBarCount = 0;
    let gpuScaleFillCount = 0;
    let countdownLiveCount = 0;
    let prohibitedGenericAria = 0;
    const walkHud = (node: ts.Node): void => {
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(hudSf);
        const attrs = getAttrMap(open.attributes, hudSf);
        const role = attrs.get("role") ?? null;
        const isGeneric = role === null || role === '"generic"' || role === '"presentation"' || role === '"none"';
        if ((tag === "span" || tag === "div") && isGeneric && (attrs.has("aria-label") || attrs.has("aria-labelledby"))) {
          prohibitedGenericAria += 1;
        }
        if (tag === "div" && role === '"progressbar"') {
          progressBarCount += 1;
          expect(attrs.get("aria-valuemin")).toBe("{0}");
          expect(attrs.get("aria-valuemax")).toBe("{100}");
          expect(attrs.get("aria-valuenow")).toBe("{roundedPct}");
          expect(attrs.get("aria-valuetext")).toBe("{`${roundedPct}%`}");
        }
        if (tag === "div" && (attrs.get("style") ?? "").includes("scaleX(")) {
          gpuScaleFillCount += 1;
          expect(attrs.get("className") ?? "").toContain("origin-left");
          expect(attrs.get("className") ?? "").toContain("will-change-transform");
          expect(attrs.get("className") ?? "").not.toContain("transition-[width]");
        }
        if (tag === "div" && attrs.get("aria-live") === '"assertive"') {
          countdownLiveCount += 1;
          expect(attrs.get("aria-atomic")).toBe('"true"');
        }
        if (tag === "button" && attrs.get("aria-label") === '"Pause game"') {
          pauseBtnCount += 1;
          const onClickProp = open.attributes.properties.find(
            (p): p is ts.JsxAttribute => ts.isJsxAttribute(p) && p.name.getText(hudSf) === "onClick",
          );
          expect(onClickProp?.initializer).toBeDefined();
          const handler = (onClickProp!.initializer as ts.JsxExpression).expression!;
          let blurCalls = 0;
          let unguardedBlurCalls = 0;
          const walkPause = (hn: ts.Node, guarded: boolean): void => {
            if (ts.isIfStatement(hn) && hn.expression.getText(hudSf).replace(/\s+/g, " ") === "e.detail > 0") {
              walkPause(hn.thenStatement, true);
              if (hn.elseStatement) walkPause(hn.elseStatement, guarded);
              return;
            }
            if (
              ts.isCallExpression(hn) &&
              ((ts.isPropertyAccessExpression(hn.expression) && hn.expression.name.text === "blur") ||
                (ts.isElementAccessExpression(hn.expression) &&
                  ts.isStringLiteral(hn.expression.argumentExpression) &&
                  hn.expression.argumentExpression.text === "blur"))
            ) {
              blurCalls += 1;
              if (!guarded) unguardedBlurCalls += 1;
            }
            ts.forEachChild(hn, (c) => walkPause(c, guarded));
          };
          walkPause(handler, false);
          expect(blurCalls).toBe(1);
          expect(unguardedBlurCalls).toBe(0);
        }
      }
      ts.forEachChild(node, walkHud);
    };
    walkHud(hudSf);
    expect(pauseBtnCount).toBe(1);
    expect(progressBarCount).toBe(1);
    expect(gpuScaleFillCount).toBe(1);
    expect(countdownLiveCount).toBe(1);
    expect(prohibitedGenericAria).toBe(0);

    const playRaw = fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayAlongScreen.tsx"), "utf-8");
    const playSf = ts.createSourceFile("PlayAlongScreen.tsx", playRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    const playInputRaw = fs.readFileSync(path.join(MOBILE_SRC, "hooks", "usePlayAlongInput.ts"), "utf-8");
    const playInputSf = ts.createSourceFile("usePlayAlongInput.ts", playInputRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
    const playEffectsRaw = fs.readFileSync(path.join(MOBILE_SRC, "hooks", "usePlayAlongEffects.ts"), "utf-8");
    expect(playRaw).not.toContain('audio.src = ""');
    expect(playEffectsRaw).not.toContain('audio.src = ""');
    expect(playEffectsRaw).toContain('audio.removeAttribute("src")');
    expect(playEffectsRaw).toContain("audio.load()");
    expect(playEffectsRaw).toContain("let cancelled = false");
    let playfieldRegionFound = false;
    let keyDownModifierGuardFound = false;
    const walkPlay = (node: ts.Node, sf: ts.SourceFile): void => {
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const attrs = getAttrMap(open.attributes, sf);
        if (attrs.get("aria-label") === '"Playfield touch lanes"') {
          expect(attrs.get("role")).toBe('"region"');
          playfieldRegionFound = true;
        }
      }
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "onKeyDown" &&
        node.initializer &&
        ts.isArrowFunction(node.initializer) &&
        ts.isBlock(node.initializer.body)
      ) {
        const stmts = node.initializer.body.statements;
        const guardIdx = stmts.findIndex(
          (s) =>
            ts.isIfStatement(s) &&
            (ts.isReturnStatement(s.thenStatement) ||
              (ts.isBlock(s.thenStatement) && s.thenStatement.statements.some(ts.isReturnStatement))),
        );
        const keyToLaneIdx = stmts.findIndex((s) => s.getText(sf).includes("keyToLane("));
        if (guardIdx >= 0 && keyToLaneIdx > guardIdx) {
          const guardIf = stmts[guardIdx] as ts.IfStatement;
          const terms = flattenOrTerms(guardIf.expression, sf);
          for (const g of ["e.defaultPrevented", "e.repeat", "e.metaKey", "e.ctrlKey", "e.altKey"]) {
            expect(terms, `PlayAlongScreen onKeyDown missing ${g} guard`).toContain(g);
          }
          keyDownModifierGuardFound = true;
        }
      }
      ts.forEachChild(node, (child) => walkPlay(child, sf));
    };
    walkPlay(playSf, playSf);
    walkPlay(playInputSf, playInputSf);
    expect(playfieldRegionFound, "PlayAlongScreen playfield div must carry role='region'").toBe(true);
    expect(keyDownModifierGuardFound, "PlayAlongScreen onKeyDown must guard modifiers before keyToLane()").toBe(true);
  });
});
