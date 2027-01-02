import fs from "node:fs";
import path from "node:path";
import ts from "typescript";

export const WEB_SRC = path.resolve(process.cwd(), "src");

export function collectSourceFiles(
  dir: string,
  relBase: string,
): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    const rel = path.join(relBase, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(full, rel));
    } else if (/\.(?:astro|tsx|ts)$/.test(entry.name)) {
      results.push({
        relPath: rel,
        content: fs.readFileSync(full, "utf-8"),
      });
    }
  }
  return results;
}

export function readUserFacingFiles(): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  for (const sub of ["pages", "components", "layouts", "data"]) {
    results.push(
      ...collectSourceFiles(path.join(WEB_SRC, sub), path.join("src", sub)),
    );
  }
  return results;
}

export function stripCodeComments(source: string): string {
  return source
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

export function extractJsxTags(src: string, tagName: string): string[] {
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

export const combineWebClasses = (a: string[], b: string[]): string[] => {
  const out: string[] = [];
  for (const x of a) for (const y of b) out.push(x && y ? `${x} ${y}` : x || y);
  return out;
};
export const expandWebClassExpr = (node: ts.Expression): string[] => {
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return [node.text];
  if (
    ts.isParenthesizedExpression(node) ||
    ts.isAsExpression(node) ||
    ts.isSatisfiesExpression(node) ||
    ts.isNonNullExpression(node)
  ) {
    return expandWebClassExpr(node.expression);
  }
  if (ts.isConditionalExpression(node)) {
    return [...expandWebClassExpr(node.whenTrue), ...expandWebClassExpr(node.whenFalse)];
  }
  if (ts.isTemplateExpression(node)) {
    let acc = [node.head.text];
    for (const span of node.templateSpans) {
      acc = combineWebClasses(acc, expandWebClassExpr(span.expression));
      if (span.literal.text) acc = combineWebClasses(acc, [span.literal.text]);
    }
    return acc;
  }
  if (ts.isArrayLiteralExpression(node)) {
    let acc = [""];
    for (const el of node.elements) {
      if (ts.isSpreadElement(el)) continue;
      acc = combineWebClasses(acc, expandWebClassExpr(el));
    }
    return acc;
  }
  if (ts.isObjectLiteralExpression(node)) {
    let acc = [""];
    for (const prop of node.properties) {
      if (!ts.isPropertyAssignment(prop)) continue;
      const keyText =
        ts.isStringLiteral(prop.name) || ts.isNoSubstitutionTemplateLiteral(prop.name) || ts.isIdentifier(prop.name)
          ? prop.name.text
          : "";
      if (keyText) acc = combineWebClasses(acc, ["", keyText]);
    }
    return acc;
  }
  if (ts.isBinaryExpression(node)) {
    if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
      return ["", ...expandWebClassExpr(node.right)];
    }
    if (
      node.operatorToken.kind === ts.SyntaxKind.BarBarToken ||
      node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken
    ) {
      return [...expandWebClassExpr(node.left), ...expandWebClassExpr(node.right)];
    }
    if (node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
      return combineWebClasses(expandWebClassExpr(node.left), expandWebClassExpr(node.right));
    }
  }
  return [""];
};
export const parseAstroAttrs = (tag: string): Map<string, { kind: "string" | "expr"; value: string }> => {
  const attrs = new Map<string, { kind: "string" | "expr"; value: string }>();
  let i = tag.search(/\s/);
  if (i === -1) return attrs;
  const limit = tag.endsWith("/>") ? tag.length - 2 : tag.length - 1;
  while (i < limit) {
    while (i < limit && /\s/.test(tag[i])) i += 1;
    if (i >= limit) break;
    const nameStart = i;
    while (i < limit && /[\w:-]/.test(tag[i])) i += 1;
    const name = tag.slice(nameStart, i);
    if (!name) {
      i += 1;
      continue;
    }
    while (i < limit && /\s/.test(tag[i])) i += 1;
    if (tag[i] !== "=") {
      attrs.set(name, { kind: "string", value: "" });
      continue;
    }
    i += 1;
    while (i < limit && /\s/.test(tag[i])) i += 1;
    const ch = tag[i];
    if (ch === '"' || ch === "'") {
      const valStart = i + 1;
      i += 1;
      while (i < limit && tag[i] !== ch) {
        if (tag[i] === "\\" && i + 1 < limit) i += 2;
        else i += 1;
      }
      attrs.set(name, { kind: "string", value: tag.slice(valStart, i) });
      i += 1;
    } else if (ch === "{") {
      const valStart = i + 1;
      let depth = 1;
      let quote: string | null = null;
      i += 1;
      while (i < limit && depth > 0) {
        const c = tag[i];
        if (quote) {
          if (c === "\\" && i + 1 < limit) i += 2;
          else {
            if (c === quote) quote = null;
            i += 1;
          }
        } else if (c === '"' || c === "'" || c === "`") {
          quote = c;
          i += 1;
        } else if (c === "{") {
          depth += 1;
          i += 1;
        } else if (c === "}") {
          depth -= 1;
          if (depth > 0) i += 1;
        } else {
          i += 1;
        }
      }
      attrs.set(name, { kind: "expr", value: tag.slice(valStart, i) });
      i += 1;
    }
  }
  return attrs;
};
export const expandTsExprText = (exprText: string): string[] => {
  const exprSf = ts.createSourceFile(
    "expr.ts",
    `const _c = (${exprText});`,
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TS,
  );
  const stmt = exprSf.statements[0];
  if (ts.isVariableStatement(stmt)) {
    const init = stmt.declarationList.declarations[0]?.initializer;
    if (init) return expandWebClassExpr(init);
  }
  return [""];
};
export const webRingWidthRe =
  /(?<![:\w-])focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
export const webRingColorRe =
  /(?<![:\w-])focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
export const webForbiddenRingRe =
  /(?<![:\w-])focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
export const webRangeOutlineSuppressRe =
  /(?<![\w-])(?:[a-z0-9[\]\-/_]+:)*outline-(?:none|hidden|0|\[0(?:\.0+)?(?:px|rem)?\]|transparent)!?(?=$|[\s"'`])/i;
export const isEffectivelyHiddenWebClass = (branch: string): boolean => {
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
export const webBtnAccentRe = /(?<![:\w-])btn-accent(?=$|[\s"'`])/;
export const webInteractiveRoles = new Set([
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


export const getJsxAttrText = (
  attrs: ts.JsxAttributes,
  sf: ts.SourceFile,
  name: string,
): string | null => {
  for (const prop of attrs.properties) {
    if (ts.isJsxAttribute(prop) && prop.name.getText(sf) === name && prop.initializer) {
      return prop.initializer.getText(sf);
    }
  }
  return null;
};

export const hasJsxAttr = (attrs: ts.JsxAttributes, sf: ts.SourceFile, name: string): boolean =>
  attrs.properties.some((p) => ts.isJsxAttribute(p) && p.name.getText(sf) === name);
