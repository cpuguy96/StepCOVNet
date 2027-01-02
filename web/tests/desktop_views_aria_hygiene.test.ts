import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  DESKTOP_DIR,
  findComponentFn,
  flattenAndTerms,
  flattenOrTerms,
  getAttrMap,
  getBoundKeydownListener,
  hasDirectOpenGuard,
  hasUnconditionalTopLevelReturn,
  hasUseIdVar,
  normalizeStringAttr,
  stripComments,
} from "./_desktopHygieneHelpers";

describe("Desktop Studio views, walkthrough, and verify modal ARIA hygiene", () => {
  it("enforces QuickPolish, ModelsView, QueueView, WalkthroughOverlay, and OnlineVerifyModal ARIA and focus guards", () => {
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
