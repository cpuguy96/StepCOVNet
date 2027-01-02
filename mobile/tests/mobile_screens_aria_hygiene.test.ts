import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { MOBILE_SRC, collectSourceFiles } from "./_hygieneHelpers";

describe("Mobile screens ARIA, zero-bare-focus, and re-entrancy hygiene", () => {
  it("enforces Wave 50A LibraryScreen generic-ARIA/status/search-focus and AudioSyncModal dialog/live-region/pointer guards", () => {
    const getAttrMap = (attrs: ts.JsxAttributes, sf: ts.SourceFile): Map<string, string> => {
      const m = new Map<string, string>();
      for (const p of attrs.properties) {
        if (ts.isJsxAttribute(p)) {
          m.set(p.name.getText(sf), p.initializer ? p.initializer.getText(sf) : "true");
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
        (p): p is ts.JsxAttribute => ts.isJsxAttribute(p) && p.name.getText(sf) === name,
      );
    const flattenOrTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
      if (ts.isParenthesizedExpression(expr)) return flattenOrTerms(expr.expression, sf);
      if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
        return [...flattenOrTerms(expr.left, sf), ...flattenOrTerms(expr.right, sf)];
      }
      return [expr.getText(sf).replace(/\s+/g, " ")];
    };
    const isGenericRoleAttr = (role: string | undefined): boolean => {
      if (!role) return true;
      const clean = role.replace(/^\{|\}$/g, "").trim();
      return (
        clean === "undefined" ||
        /^["'`]?(?:generic|presentation|none)["'`]?$/.test(clean)
      );
    };
    const hasJsxIdentifierRef = (root: ts.Node, ident: string): boolean => {
      let found = false;
      const walk = (n: ts.Node): void => {
        if (found) return;
        if (ts.isIdentifier(n) && n.text === ident) found = true;
        ts.forEachChild(n, walk);
      };
      walk(root);
      return found;
    };
    const hasJsxCall = (root: ts.Node, sf: ts.SourceFile, fnName: string, argName?: string): boolean => {
      let found = false;
      const walk = (n: ts.Node): void => {
        if (found) return;
        if (ts.isCallExpression(n) && n.expression.getText(sf) === fnName) {
          if (!argName || n.arguments.some((a) => a.getText(sf) === argName)) {
            found = true;
          }
        }
        ts.forEachChild(n, walk);
      };
      walk(root);
      return found;
    };

    // 1. LibraryScreen: zero prohibited generic aria-label/aria-labelledby, status live loading + empty search <p> (not wrapper), clear-search AST focus restore
    const libRaw = fs.readFileSync(path.join(MOBILE_SRC, "screens", "LibraryScreen.tsx"), "utf-8");
    const libSf = ts.createSourceFile("LibraryScreen.tsx", libRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let libGenericAria = 0;
    let libLoadingStatus = 0;
    let libEmptySearchStatus = 0;
    let libSearchInputs = 0;
    let libInlineClearBtn = 0;
    let libEmptyClearBtn = 0;
    let libClearFocusesInput = false;
    const walkLib = (node: ts.Node, insideButton: boolean): void => {
      let nextInBtn = insideButton;
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(libSf);
        const attrs = getAttrMap(open.attributes, libSf);
        if (tag === "button") nextInBtn = true;
        if (
          (tag === "span" || tag === "div" || tag === "p") &&
          isGenericRoleAttr(attrs.get("role")) &&
          (attrs.has("aria-label") || attrs.has("aria-labelledby"))
        ) {
          libGenericAria += 1;
        }
        if (
          tag === "div" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"' &&
          !attrs.has("aria-busy")
        ) {
          libLoadingStatus += 1;
        }
        if (
          tag === "p" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"' &&
          !attrs.has("aria-busy")
        ) {
          expect(insideButton, "LibraryScreen empty-search status <p> must not be inside <button>").toBe(false);
          // Ancestors around empty-search <p> and Clear search <button> must not carry role="status", aria-live, or aria-busy
          let anc: ts.Node | undefined = node.parent;
          while (anc) {
            if (ts.isJsxElement(anc)) {
              const parentAttrs = getAttrMap(anc.openingElement.attributes, libSf);
              expect(parentAttrs.has("role")).toBe(false);
              expect(parentAttrs.has("aria-live")).toBe(false);
              expect(parentAttrs.has("aria-busy")).toBe(false);
            }
            anc = anc.parent;
          }
          libEmptySearchStatus += 1;
        }
        if (tag === "input" && attrs.get("type") === '"search"') {
          libSearchInputs += 1;
          expect(attrs.get("ref"), "Every <input type='search'> must attach ref={searchInputRef}").toBe(
            "{searchInputRef}",
          );
        }
        if (tag === "button" && attrs.get("onClick") === "{handleClearSearch}") {
          if (attrs.get("aria-label") === '"Clear search"') {
            libInlineClearBtn += 1;
          } else if (
            ts.isJsxElement(node) &&
            node.children.some((c) => ts.isJsxText(c) && c.text.trim() === "Clear search")
          ) {
            libEmptyClearBtn += 1;
          }
        }
      }
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "handleClearSearch" &&
        node.initializer &&
        ts.isCallExpression(node.initializer) &&
        node.initializer.expression.getText(libSf) === "useCallback" &&
        node.initializer.arguments.length >= 1 &&
        ts.isArrowFunction(node.initializer.arguments[0]) &&
        ts.isBlock(node.initializer.arguments[0].body)
      ) {
        const stmts = node.initializer.arguments[0].body.statements;
        const setQueryIdx = stmts.findIndex(
          (s) =>
            ts.isExpressionStatement(s) &&
            ts.isCallExpression(s.expression) &&
            s.expression.expression.getText(libSf) === "setQuery" &&
            s.expression.arguments.length === 1 &&
            ts.isStringLiteral(s.expression.arguments[0]) &&
            s.expression.arguments[0].text === "",
        );
        const focusIdx = stmts.findIndex(
          (s) =>
            ts.isExpressionStatement(s) &&
            ts.isCallExpression(s.expression) &&
            s.expression.getText(libSf) ===
              "searchInputRef.current?.focus({ preventScroll: true })",
        );
        libClearFocusesInput = setQueryIdx >= 0 && focusIdx > setQueryIdx;
      }
      ts.forEachChild(node, (c) => walkLib(c, nextInBtn));
    };
    walkLib(libSf, false);
    expect(libGenericAria).toBe(0);
    expect(libLoadingStatus).toBe(1);
    expect(libEmptySearchStatus).toBe(1);
    expect(libSearchInputs).toBe(1);
    expect(libInlineClearBtn).toBe(1);
    expect(libEmptyClearBtn).toBe(1);
    expect(libClearFocusesInput).toBe(true);

    // 2. AudioSyncModal: useId() aria-labelledby + unique nested h2, AST primary-pointer-only guard before recordTap(),
    // WCAG 2.5.3 matching tap pad name + aria-busy, outside-button sr-only atomic live tapping status (deduped on audioError),
    // atomic preview readout, labeled Reset button, and aria-hidden duplicate stepper readout
    const syncRaw = fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioSyncModal.tsx"), "utf-8");
    const syncSf = ts.createSourceFile("AudioSyncModal.tsx", syncRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let syncTitleUseId = false;
    let totalDialogs = 0;
    let totalTitleIds = 0;
    let syncH2InDialog = 0;
    let syncTapPadChecked = false;
    let syncTapLiveCount = 0;
    let syncPreviewLiveCount = 0;
    let syncResetLabeled = false;
    let syncHiddenStepperReadout = false;
    let syncGroupCount = 0;
    let syncAlertSpanCount = 0;
    const syncStepperLabels = new Set<string>();
    const walkSync = (
      node: ts.Node,
      inDialog: boolean,
      inButton: boolean,
      inAlert: boolean,
      inSyncGroup: boolean,
    ): void => {
      let nextDialog = inDialog;
      let nextButton = inButton;
      let nextAlert = inAlert;
      let nextSyncGroup = inSyncGroup;
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "titleId" &&
        node.initializer &&
        ts.isCallExpression(node.initializer) &&
        node.initializer.expression.getText(syncSf) === "useId"
      ) {
        syncTitleUseId = true;
      }
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(syncSf);
        const attrs = getAttrMap(open.attributes, syncSf);
        const role = attrs.get("role");
        const isLiveRole =
          role === '"status"' || role === '"alert"' || role === '"log"';
        if (attrs.has("aria-live") || isLiveRole) {
          expect(
            inButton,
            "AudioSyncModal live region / live role must not be nested inside <button>",
          ).toBe(false);
        }
        if (role === '"alert"') {
          nextAlert = true;
          if (tag === "span") syncAlertSpanCount += 1;
        }
        if (
          tag === "div" &&
          attrs.get("role") === '"group"' &&
          attrs.get("aria-label") === '"Audio sync"'
        ) {
          syncGroupCount += 1;
          nextSyncGroup = true;
        }
        if (attrs.has("aria-live")) {
          expect(
            attrs.get("aria-atomic"),
            "AudioSyncModal aria-live must set aria-atomic='true'",
          ).toBe('"true"');
        }
        if (attrs.get("id") === "{titleId}") {
          totalTitleIds += 1;
          if (tag === "h2" && inDialog) syncH2InDialog += 1;
        }
        if (role === '"dialog"') {
          totalDialogs += 1;
          expect(attrs.get("aria-labelledby")).toBe("{titleId}");
          expect(attrs.has("aria-label")).toBe(false);
          nextDialog = true;
        }
        if (tag === "button") {
          expect(
            inAlert,
            "AudioSyncModal interactive <button> must not sit inside role='alert'",
          ).toBe(false);
          nextButton = true;
          if (inSyncGroup && attrs.has("aria-label")) {
            syncStepperLabels.add(attrs.get("aria-label")!);
          }
          if (attrs.get("ref") === "{padRef}") {
            // WCAG 2.5.3: tap pad must not override visible status text with hardcoded aria-label
            expect(attrs.has("aria-label")).toBe(false);
            expect(attrs.get("aria-busy")).toBe("{(!audioPlaying && !audioError) || undefined}");
            const pdAttr = getAttrNode(open.attributes, syncSf, "onPointerDown");
            expect(pdAttr?.initializer && ts.isJsxExpression(pdAttr.initializer)).toBe(true);
            const pdFn = (pdAttr!.initializer as ts.JsxExpression).expression!;
            expect(ts.isArrowFunction(pdFn) && ts.isBlock(pdFn.body)).toBe(true);
            const pdStmts = ((pdFn as ts.ArrowFunction).body as ts.Block).statements;
            const guardIdx = pdStmts.findIndex(
              (s) =>
                ts.isIfStatement(s) &&
                (ts.isReturnStatement(s.thenStatement) ||
                  (ts.isBlock(s.thenStatement) &&
                    s.thenStatement.statements.some(ts.isReturnStatement))),
            );
            const tapCallIdx = pdStmts.findIndex(
              (s) =>
                ts.isExpressionStatement(s) &&
                ts.isCallExpression(s.expression) &&
                s.expression.expression.getText(syncSf) === "recordTap",
            );
            expect(guardIdx).toBeGreaterThanOrEqual(0);
            expect(tapCallIdx).toBeGreaterThan(guardIdx);
            const guardTerms = flattenOrTerms((pdStmts[guardIdx] as ts.IfStatement).expression, syncSf);
            for (const req of ['e.pointerType === "touch"', "!e.isPrimary", "e.button !== 0"]) {
              expect(guardTerms, `AudioSyncModal tap pad onPointerDown missing ${req}`).toContain(req);
            }
            syncTapPadChecked = true;
          }
          if (attrs.get("aria-label") === '"Reset audio sync"') {
            syncResetLabeled = true;
          }
        }
        if (
          ts.isJsxElement(node) &&
          tag === "span" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"' &&
          (attrs.get("className") ?? "").includes("sr-only") &&
          hasJsxIdentifierRef(node, "CALIBRATION_TARGET_TAPS")
        ) {
          syncTapLiveCount += 1;
        }
        if (
          ts.isJsxElement(node) &&
          tag === "div" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"' &&
          hasJsxCall(node, syncSf, "formatSignedOffsetMs", "draftOffsetMs")
        ) {
          syncPreviewLiveCount += 1;
        }
        if (
          ts.isJsxElement(node) &&
          tag === "span" &&
          attrs.get("aria-hidden") === '"true"' &&
          hasJsxCall(node, syncSf, "formatSignedOffsetMs", "draftOffsetMs")
        ) {
          syncHiddenStepperReadout = true;
        }
      }
      ts.forEachChild(node, (c) =>
        walkSync(c, nextDialog, nextButton, nextAlert, nextSyncGroup),
      );
    };
    walkSync(syncSf, false, false, false, false);
    expect(syncTitleUseId).toBe(true);
    expect(totalDialogs).toBe(1);
    expect(totalTitleIds).toBe(1);
    expect(syncH2InDialog).toBe(1);
    expect(syncTapPadChecked).toBe(true);
    expect(syncTapLiveCount).toBe(1);
    expect(syncPreviewLiveCount).toBe(1);
    expect(syncResetLabeled).toBe(true);
    expect(syncHiddenStepperReadout).toBe(true);
    expect(syncGroupCount).toBe(1);
    expect(syncAlertSpanCount).toBe(1);
    expect(syncStepperLabels).toEqual(
      new Set(['"Decrease audio sync (−5)"', '"Increase audio sync (+5)"']),
    );

    // 3. SettingsScreen: atomic live readouts (outside button & aria-busy), Clear Cache aria-busy, and standalone Calibrate focus restore
    const setRaw = fs.readFileSync(path.join(MOBILE_SRC, "screens", "SettingsScreen.tsx"), "utf-8");
    const setSf = ts.createSourceFile("SettingsScreen.tsx", setRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let setLiveAtomicCount = 0;
    let setClearBusyBtn = 0;
    let setCalibrateRefBtn = 0;
    let setCalibrateFocusRestoreOk = false;
    const walkSet = (node: ts.Node, inButton: boolean, inBusy: boolean): void => {
      let nextInBtn = inButton;
      let nextInBusy = inBusy;
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(setSf);
        const attrs = getAttrMap(open.attributes, setSf);
        const isBusyAttr = attrs.get("aria-busy") === '"true"';
        if (attrs.has("aria-live")) {
          expect(inButton || tag === "button", "SettingsScreen live readout must not be inside <button>").toBe(false);
          expect(inBusy || attrs.has("aria-busy"), "SettingsScreen live readout must not be inside aria-busy").toBe(
            false,
          );
          expect(attrs.get("aria-atomic"), "SettingsScreen live readout missing aria-atomic='true'").toBe('"true"');
          setLiveAtomicCount += 1;
        }
        if (tag === "button") nextInBtn = true;
        if (isBusyAttr) nextInBusy = true;
        if (tag === "button" && attrs.get("onClick") === "{onClearCache}") {
          expect(attrs.get("disabled")).toBe("{clearingCache}");
          expect(attrs.get("aria-busy")).toBe("{clearingCache || undefined}");
          setClearBusyBtn += 1;
        }
        if (
          tag === "button" &&
          attrs.get("ref") === "{calibrateBtnRef}" &&
          (attrs.get("onClick") ?? "").includes("setCalibratorOpen(true)")
        ) {
          setCalibrateRefBtn += 1;
        }
      }
      if (
        ts.isCallExpression(node) &&
        node.expression.getText(setSf) === "useEffect" &&
        node.arguments.length >= 2 &&
        ts.isArrowFunction(node.arguments[0]) &&
        ts.isBlock(node.arguments[0].body) &&
        ts.isArrayLiteralExpression(node.arguments[1])
      ) {
        const deps = node.arguments[1].elements.map((e) => e.getText(setSf));
        const stmts = node.arguments[0].body.statements;
        if (deps.length === 1 && deps[0] === "standaloneModalOpen") {
          const updatesPrevRef = stmts.some(
            (s) =>
              ts.isExpressionStatement(s) &&
              ts.isBinaryExpression(s.expression) &&
              s.expression.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
              s.expression.left.getText(setSf) === "prevStandaloneOpenRef.current" &&
              s.expression.right.getText(setSf) === "standaloneModalOpen",
          );
          const hasFocusCall = (root: ts.Node): boolean => {
            let found = false;
            const walkBody = (bn: ts.Node): void => {
              if (found) return;
              if (
                ts.isCallExpression(bn) &&
                ts.isPropertyAccessExpression(bn.expression) &&
                bn.expression.name.text === "focus" &&
                bn.arguments.some((a) => a.getText(setSf).includes("preventScroll: true"))
              ) {
                found = true;
                return;
              }
              ts.forEachChild(bn, walkBody);
            };
            walkBody(root);
            return found;
          };
          const hasInertGuard = (root: ts.Node): boolean => {
            let found = false;
            const walkBody = (bn: ts.Node): void => {
              if (found) return;
              if (
                ts.isCallExpression(bn) &&
                ts.isPropertyAccessExpression(bn.expression) &&
                bn.expression.name.text === "closest" &&
                bn.arguments.length === 1 &&
                ts.isStringLiteral(bn.arguments[0]) &&
                bn.arguments[0].text === "[inert]"
              ) {
                found = true;
                return;
              }
              ts.forEachChild(bn, walkBody);
            };
            walkBody(root);
            return found;
          };
          const restoresOnClose = stmts.some(
            (s) =>
              ts.isIfStatement(s) &&
              s.expression.getText(setSf) === "wasOpen && !standaloneModalOpen" &&
              hasInertGuard(s.thenStatement) &&
              hasFocusCall(s.thenStatement),
          );
          if (updatesPrevRef && restoresOnClose) {
            setCalibrateFocusRestoreOk = true;
          }
        }
      }
      ts.forEachChild(node, (c) => walkSet(c, nextInBtn, nextInBusy));
    };
    walkSet(setSf, false, false);
    expect(setLiveAtomicCount).toBe(2);
    expect(setClearBusyBtn).toBe(1);
    expect(setCalibrateRefBtn).toBe(1);
    expect(setCalibrateFocusRestoreOk).toBe(true);

    // 4. GenerateScreen (+ AudioPreviewCard): zero live regions inside aria-busy="true", wrapping <button>, or referencing elapsedSec;
    // busy pipeline aria-busy container + progressbar aria-valuetext + active step aria-current="step" + aria-hidden step badges,
    // useId() titleInputId/artistInputId (zero static sc-* IDs), required title input, previewLoading & BOTH handlePickCover buttons aria-busy,
    // WCAG 2.5.3 Label-in-Name across cover tile/Change/Choose & preview −10s/+10s, and pickingCover-disabled Remove cover
    const genFiles: readonly string[] = [
      path.join(MOBILE_SRC, "screens", "GenerateScreen.tsx"),
      path.join(MOBILE_SRC, "components", "AudioPreviewCard.tsx"),
    ];
    let genUseIdTitle = false;
    let genUseIdArtist = false;
    let genTitleLabelWired = 0;
    let genArtistLabelWired = 0;
    let genArtistInputWired = 0;
    let genBusyPipelineContainer = 0;
    let genProgressbarChecked = 0;
    let genStepLiChecked = 0;
    let genStepBadgeHidden = 0;
    let genStepCompletedSrOnly = 0;
    let genTitleRequiredChecked = 0;
    let genPreviewBusyBtn = 0;
    let genCoverBusyBtn = 0;
    let genCoverTileLabeled = 0;
    let genRemoveCoverDisabledBtn = 0;
    let genChangeAudioLabeled = 0;
    let genCoverActionLabeled = 0;
    const genPreviewStepLabels = new Set<string>();
    let genStatusCount = 0;
    for (const filePath of genFiles) {
      const genRaw = fs.readFileSync(filePath, "utf-8");
      expect(genRaw, `${path.basename(filePath)} must not use static sc-* form IDs`).not.toMatch(
        /(?:id|htmlFor)="sc-/,
      );
      const genSf = ts.createSourceFile(path.basename(filePath), genRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const walkGen = (node: ts.Node, inLive: boolean, inBusy: boolean): void => {
        let nextInLive = inLive;
        let nextInBusy = inBusy;
        if (
          ts.isVariableDeclaration(node) &&
          ts.isIdentifier(node.name) &&
          node.initializer &&
          ts.isCallExpression(node.initializer) &&
          node.initializer.expression.getText(genSf) === "useId"
        ) {
          if (node.name.text === "titleInputId") genUseIdTitle = true;
          if (node.name.text === "artistInputId") genUseIdArtist = true;
        }
        if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
          const open = ts.isJsxElement(node) ? node.openingElement : node;
          const tag = open.tagName.getText(genSf);
          const attrs = getAttrMap(open.attributes, genSf);
          const role = attrs.get("role");
          const isLiveRole = role === '"status"' || role === '"alert"' || role === '"log"';
          const isLiveRegion = attrs.has("aria-live") || isLiveRole;
          const isBusyAttr = attrs.get("aria-busy") === '"true"';
          if (isLiveRegion) {
            expect(attrs.has("aria-busy"), `${path.basename(filePath)} live region must not carry aria-busy`).toBe(false);
            expect(inBusy, `${path.basename(filePath)} live region must not be inside aria-busy='true'`).toBe(false);
            nextInLive = true;
            if (role === '"status"') {
              expect(attrs.get("aria-atomic"), `${path.basename(filePath)} status region missing aria-atomic="true"`).toBe('"true"');
              genStatusCount += 1;
            }
          }
          if (isBusyAttr) nextInBusy = true;
          if (tag === "button") {
            expect(inLive, `${path.basename(filePath)} <button> must not be nested inside a live region`).toBe(false);
          }
          if (tag === "div" && isBusyAttr && !attrs.has("role") && !attrs.has("aria-live")) {
            genBusyPipelineContainer += 1;
          }
          if (role === '"progressbar"') {
            expect(attrs.has("aria-valuetext")).toBe(true);
            expect(attrs.get("aria-valuemin")).toBe("{0}");
            expect(attrs.get("aria-valuemax")).toBe("{100}");
            genProgressbarChecked += 1;
          }
          if (tag === "li" && attrs.get("aria-current") === '{active ? "step" : undefined}') {
            genStepLiChecked += 1;
            if (ts.isJsxElement(node)) {
              const liText = node.getText(genSf);
              if (liText.includes('aria-hidden="true"') && liText.includes("<CheckIcon />")) {
                genStepBadgeHidden += 1;
              }
              if (liText.includes('className="sr-only"') && liText.includes("(completed)")) {
                genStepCompletedSrOnly += 1;
              }
            }
          }
          if (tag === "label" && attrs.get("htmlFor") === "{titleInputId}") {
            genTitleLabelWired += 1;
          }
          if (tag === "label" && attrs.get("htmlFor") === "{artistInputId}") {
            genArtistLabelWired += 1;
          }
          if (tag === "input" && attrs.get("id") === "{titleInputId}") {
            expect(attrs.has("required")).toBe(true);
            expect(attrs.get("aria-required")).toBe('"true"');
            genTitleRequiredChecked += 1;
          }
          if (tag === "input" && attrs.get("id") === "{artistInputId}") {
            genArtistInputWired += 1;
          }
          if (tag === "button" && attrs.get("onClick") === "{onTogglePreview}") {
            expect(attrs.get("aria-busy")).toBe("{previewLoading || undefined}");
            genPreviewBusyBtn += 1;
          }
          if (
            tag === "button" &&
            (attrs.get("onClick") ?? "").includes("onStepPreview") &&
            attrs.has("aria-label")
          ) {
            genPreviewStepLabels.add(attrs.get("aria-label")!);
          }
          if (
            tag === "button" &&
            (attrs.get("onClick") ?? "").includes("handlePickCover")
          ) {
            expect(attrs.get("disabled")).toBe("{pickingCover}");
            expect(attrs.get("aria-busy")).toBe("{pickingCover || undefined}");
            genCoverBusyBtn += 1;
            const lbl = attrs.get("aria-label") ?? "";
            if (
              lbl.includes("Opening… cover image") &&
              lbl.includes("Change cover image") &&
              lbl.includes("Choose cover image")
            ) {
              genCoverActionLabeled += 1;
            }
            if (
              lbl.includes("customCover.filename") &&
              lbl.includes("custom cover: change image") &&
              lbl.includes("Cover art, default: choose custom cover image")
            ) {
              genCoverTileLabeled += 1;
            }
          }
          if (tag === "button" && attrs.get("aria-label") === '"Remove custom cover"') {
            expect(attrs.get("disabled")).toBe("{pickingCover}");
            expect(attrs.get("className") ?? "").toContain("disabled:cursor-not-allowed");
            genRemoveCoverDisabledBtn += 1;
          }
          if (tag === "button" && attrs.get("aria-label") === '"Change audio file"') {
            genChangeAudioLabeled += 1;
          }
        }
        if (inLive && ts.isIdentifier(node) && node.text === "elapsedSec") {
          expect(inLive, "GenerateScreen 1s ticking elapsedSec must not appear inside a live region").toBe(false);
        }
        ts.forEachChild(node, (c) => walkGen(c, nextInLive, nextInBusy));
      };
      walkGen(genSf, false, false);
    }
    expect(genUseIdTitle).toBe(true);
    expect(genUseIdArtist).toBe(true);
    expect(genTitleLabelWired).toBe(1);
    expect(genArtistLabelWired).toBe(1);
    expect(genArtistInputWired).toBe(1);
    expect(genBusyPipelineContainer).toBe(1);
    expect(genProgressbarChecked).toBe(1);
    expect(genStepLiChecked).toBe(1);
    expect(genStepBadgeHidden).toBe(1);
    expect(genStepCompletedSrOnly).toBe(1);
    expect(genTitleRequiredChecked).toBe(1);
    expect(genPreviewBusyBtn).toBe(1);
    expect(genCoverBusyBtn).toBe(2);
    expect(genCoverTileLabeled).toBe(1);
    expect(genRemoveCoverDisabledBtn).toBe(1);
    expect(genCoverActionLabeled).toBe(1);
    expect(genChangeAudioLabeled).toBe(1);
    expect(genPreviewStepLabels).toEqual(
      new Set(['"Rewind preview (−10s)"', '"Skip preview forward (+10s)"']),
    );
    expect(genStatusCount).toBe(3);

    // 5. Repo-wide mobile/src/ AST zero-bare-.focus() invariant + ChunkErrorBoundary AST restore/Tab-trap/alertdialog locks
    for (const file of collectSourceFiles(MOBILE_SRC, "src", /\.(?:tsx|ts)$/)) {
      const fileSf = ts.createSourceFile(
        file.relPath,
        file.content,
        ts.ScriptTarget.Latest,
        true,
        file.relPath.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
      );
      const checkFocusCalls = (node: ts.Node): void => {
        if (
          ts.isCallExpression(node) &&
          ts.isPropertyAccessExpression(node.expression) &&
          node.expression.name.text === "focus"
        ) {
          const arg0 = node.arguments[0];
          const hasPreventScrollTrue =
            node.arguments.length === 1 &&
            Boolean(arg0) &&
            ts.isObjectLiteralExpression(arg0) &&
            arg0.properties.some(
              (p) =>
                ts.isPropertyAssignment(p) &&
                p.name.getText(fileSf) === "preventScroll" &&
                p.initializer.kind === ts.SyntaxKind.TrueKeyword,
            );
          expect(
            hasPreventScrollTrue,
            `${file.relPath} .focus() call must pass { preventScroll: true }: ${node.getText(fileSf)}`,
          ).toBe(true);
        }
        ts.forEachChild(node, checkFocusCalls);
      };
      checkFocusCalls(fileSf);
    }

    const cebRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "components", "ChunkErrorBoundary.tsx"),
      "utf-8",
    );
    const cebSf = ts.createSourceFile(
      "ChunkErrorBoundary.tsx",
      cebRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let cebRestoreGuarded = false;
    let cebTabTrapGuarded = false;
    let cebTitleUseId = false;
    let cebDescUseId = false;
    let cebAlertDialog = 0;
    let cebH2Wired = 0;
    let cebDescWired = 0;
    const walkCeb = (node: ts.Node, scope: "root" | "useDialogFocus" | "ErrorAlertDialog", inAlertDialog: boolean): void => {
      let nextScope = scope;
      let nextInAlert = inAlertDialog;
      if (ts.isFunctionDeclaration(node) && node.name?.text === "useDialogFocus") {
        nextScope = "useDialogFocus";
      } else if (ts.isFunctionDeclaration(node) && node.name?.text === "ErrorAlertDialog") {
        nextScope = "ErrorAlertDialog";
      }
      if (
        nextScope === "useDialogFocus" &&
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.initializer &&
        ts.isArrowFunction(node.initializer) &&
        ts.isBlock(node.initializer.body)
      ) {
        const stmts = node.initializer.body.statements;
        if (node.name.text === "restore") {
          const guardStmt = stmts.find(
            (s): s is ts.IfStatement =>
              ts.isIfStatement(s) &&
              (ts.isReturnStatement(s.thenStatement) ||
                (ts.isBlock(s.thenStatement) &&
                  s.thenStatement.statements.some(ts.isReturnStatement))),
          );
          expect(guardStmt, "useDialogFocus restore missing early-return guard").toBeDefined();
          const terms = flattenOrTerms(guardStmt!.expression, cebSf);
          for (const req of [
            "!target.isConnected",
            'target.closest("[inert]")',
            'target.hasAttribute("disabled")',
            'target.matches?.(":disabled")',
            'target.getAttribute("aria-disabled") === "true"',
            "target.getClientRects().length === 0",
          ]) {
            expect(terms, `useDialogFocus restore guard missing ${req}`).toContain(req);
          }
          cebRestoreGuarded = true;
        }
        if (node.name.text === "onKeyDown") {
          const guardStmt = stmts.find(
            (s): s is ts.IfStatement =>
              ts.isIfStatement(s) &&
              (ts.isReturnStatement(s.thenStatement) ||
                (ts.isBlock(s.thenStatement) &&
                  s.thenStatement.statements.some(ts.isReturnStatement))),
          );
          expect(guardStmt, "useDialogFocus Tab trap missing early-return guard").toBeDefined();
          const terms = flattenOrTerms(guardStmt!.expression, cebSf);
          for (const req of [
            "e.defaultPrevented",
            "e.metaKey",
            "e.ctrlKey",
            "e.altKey",
            'e.key !== "Tab"',
            "!dialogRef.current",
          ]) {
            expect(terms, `useDialogFocus Tab trap guard missing ${req}`).toContain(req);
          }
          cebTabTrapGuarded = true;
        }
      }
      if (
        nextScope === "ErrorAlertDialog" &&
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.initializer &&
        ts.isCallExpression(node.initializer) &&
        node.initializer.expression.getText(cebSf) === "useId"
      ) {
        if (node.name.text === "titleId") cebTitleUseId = true;
        if (node.name.text === "descId") cebDescUseId = true;
      }
      if (nextScope === "ErrorAlertDialog" && (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node))) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(cebSf);
        const attrs = getAttrMap(open.attributes, cebSf);
        if (attrs.get("role") === '"alertdialog"') {
          cebAlertDialog += 1;
          expect(attrs.get("aria-modal")).toBe('"true"');
          expect(attrs.get("aria-labelledby")).toBe("{titleId}");
          expect(attrs.get("aria-describedby")).toBe("{descId}");
          expect(attrs.has("aria-label")).toBe(false);
          nextInAlert = true;
        }
        if (inAlertDialog && tag === "h2" && attrs.get("id") === "{titleId}") {
          cebH2Wired += 1;
        }
        if (inAlertDialog && tag === "p" && attrs.get("id") === "{descId}") {
          cebDescWired += 1;
        }
      }
      ts.forEachChild(node, (c) => walkCeb(c, nextScope, nextInAlert));
    };
    walkCeb(cebSf, "root", false);
    expect(cebRestoreGuarded).toBe(true);
    expect(cebTabTrapGuarded).toBe(true);
    expect(cebTitleUseId).toBe(true);
    expect(cebDescUseId).toBe(true);
    expect(cebAlertDialog).toBe(1);
    expect(cebH2Wired).toBe(1);
    expect(cebDescWired).toBe(1);

    // 6. useMobileGeneration AST re-entrancy guards (prevent double upload on rapid tap, foreground-resume race, & discard during active run)
    const genHookRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "hooks", "useMobileGeneration.ts"),
      "utf-8",
    );
    const genHookSf = ts.createSourceFile(
      "useMobileGeneration.ts",
      genHookRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TS,
    );
    let hasStartingRef = false;
    let startGuardedAndResetInFinally = false;
    let discardGuarded = false;
    let resumeBtnGuarded = false;
    let appResumeGuarded = false;
    const walkGenHook = (node: ts.Node): void => {
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "startingRef" &&
        node.initializer?.getText(genHookSf).startsWith("useRef")
      ) {
        hasStartingRef = true;
      }
      if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
        const text = node.initializer.getText(genHookSf);
        if (node.name.text === "handleStartGenerate") {
          let foundFinallyReset = false;
          const inspectTry = (n: ts.Node): void => {
            if (
              ts.isTryStatement(n) &&
              n.finallyBlock &&
              n.finallyBlock.getText(genHookSf).includes("startingRef.current = false")
            ) {
              foundFinallyReset = true;
            }
            ts.forEachChild(n, inspectTry);
          };
          inspectTry(node.initializer);
          startGuardedAndResetInFinally =
            text.includes("if (!selectedAudio || resumingRef.current || startingRef.current) return;") &&
            text.includes("startingRef.current = true;") &&
            foundFinallyReset;
        }
        if (node.name.text === "handleDiscardPending") {
          discardGuarded = text.includes(
            "if (!pendingJob || resumingRef.current || startingRef.current) return;",
          );
        }
        if (node.name.text === "handleResumePending") {
          resumeBtnGuarded = text.includes(
            "if (pendingJob && !resumingRef.current && !startingRef.current)",
          );
        }
      }
      if (
        ts.isCallExpression(node) &&
        node.expression.getText(genHookSf) === "subscribeAppResume"
      ) {
        const bodyText = node.getText(genHookSf);
        appResumeGuarded =
          bodyText.includes("if (resumingRef.current || startingRef.current) return;") &&
          bodyText.includes("if (rec && !resumingRef.current && !startingRef.current)");
      }
      ts.forEachChild(node, walkGenHook);
    };
    walkGenHook(genHookSf);
    expect(hasStartingRef).toBe(true);
    expect(startGuardedAndResetInFinally).toBe(true);
    expect(discardGuarded).toBe(true);
    expect(resumeBtnGuarded).toBe(true);
    expect(appResumeGuarded).toBe(true);
  });
});
