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
  hasNonEmptyTrueBranch,
  hasUnconditionalTopLevelReturn,
  hasUseIdVar,
  normalizeStringAttr,
  stripComments,
} from "./_desktopHygieneHelpers";

describe("Desktop Studio menus and modal ARIA hygiene", () => {
  it("enforces ConsoleLogsDrawer, RecentChartsMenu, EditChartModal, and HardwareMenu ARIA and Escape guards", () => {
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

  });
});
