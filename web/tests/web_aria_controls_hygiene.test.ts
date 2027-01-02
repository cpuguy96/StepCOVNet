import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  WEB_SRC,
  getJsxAttrText,
  hasJsxAttr,
  stripCodeComments,
} from "./_webHygieneHelpers";

describe("Website and shared chart ARIA controls, menus, and Escape hygiene", () => {
  it("enforces active-only aria-controls, safe keyboard listbox open, hidden Escape guards, and DesktopPauseSongPicker", () => {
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
});
