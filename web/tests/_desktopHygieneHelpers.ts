import fs from "node:fs";
import path from "node:path";
import ts from "typescript";

export const DESKTOP_DIR = path.resolve(process.cwd(), "desktop");

export function collectDesktopFiles(dir = DESKTOP_DIR): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectDesktopFiles(full));
    } else if (/\.(?:tsx|ts|html)$/.test(entry.name)) {
      results.push({
        relPath: path.relative(process.cwd(), full),
        content: fs.readFileSync(full, "utf-8"),
      });
    }
  }
  return results;
}

export function stripComments(source: string): string {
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

export const getAttrMap = (attrs: ts.JsxAttributes, sf: ts.SourceFile): Map<string, string> => {
  const m = new Map<string, string>();
  for (const p of attrs.properties) {
    if (ts.isJsxAttribute(p)) {
      m.set(p.name.getText(sf), p.initializer ? p.initializer.getText(sf) : "true");
    }
  }
  return m;
};
export const flattenOrTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
  if (ts.isParenthesizedExpression(expr)) return flattenOrTerms(expr.expression, sf);
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
    return [...flattenOrTerms(expr.left, sf), ...flattenOrTerms(expr.right, sf)];
  }
  return [expr.getText(sf).replace(/\s+/g, " ")];
};
export const normalizeStringAttr = (rawVal: string | undefined): string | null => {
  if (!rawVal) return null;
  const trimmed = rawVal.trim();
  const unbraced =
    trimmed.startsWith("{") && trimmed.endsWith("}")
      ? trimmed.slice(1, -1).trim()
      : trimmed;
  if (
    (unbraced.startsWith('"') && unbraced.endsWith('"')) ||
    (unbraced.startsWith("'") && unbraced.endsWith("'")) ||
    (unbraced.startsWith("`") && unbraced.endsWith("`") && !unbraced.includes("${"))
  ) {
    return unbraced.slice(1, -1);
  }
  return null;
};
export const findComponentFn = (sf: ts.SourceFile, fnName: string): ts.Node | null => {
  let found: ts.Node | null = null;
  const walk = (n: ts.Node): void => {
    if (found) return;
    if (ts.isFunctionDeclaration(n) && n.name?.text === fnName) {
      found = n;
      return;
    }
    ts.forEachChild(n, walk);
  };
  walk(sf);
  return found;
};
export const hasUseIdVar = (root: ts.Node, sf: ts.SourceFile, varName: string): boolean => {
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
  walk(root);
  return found;
};
export const hasDirectOpenGuard = (node: ts.Node, sf: ts.SourceFile, guardIdent: string): boolean => {
  let prev: ts.Node = node;
  let cur: ts.Node | undefined = node.parent;
  let sawDirectAnd = false;
  while (cur) {
    if (ts.isFunctionLike(cur)) break;
    if (ts.isBinaryExpression(cur)) {
      if (cur.operatorToken.kind === ts.SyntaxKind.BarBarToken) {
        return false;
      }
      if (
        cur.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken &&
        cur.right === prev &&
        cur.left.getText(sf) === guardIdent
      ) {
        sawDirectAnd = true;
      }
    }
    prev = cur;
    cur = cur.parent;
  }
  return sawDirectAnd;
};
export const hasNonEmptyTrueBranch = (root: ts.Node, ident: string): boolean => {
  let ok = false;
  const walk = (n: ts.Node): void => {
    if (ok) return;
    if (
      ts.isConditionalExpression(n) &&
      ts.isIdentifier(n.condition) &&
      n.condition.text === ident &&
      ts.isStringLiteralLike(n.whenTrue) &&
      n.whenTrue.text.trim().length > 0
    ) {
      ok = true;
      return;
    }
    ts.forEachChild(n, walk);
  };
  walk(root);
  return ok;
};
export const hasUnconditionalTopLevelReturn = (stmt: ts.Statement): boolean => {
  if (ts.isReturnStatement(stmt)) return true;
  if (ts.isBlock(stmt)) {
    return stmt.statements.some((s) => ts.isReturnStatement(s));
  }
  return false;
};
export const getBoundKeydownListener = (
  root: ts.Node,
  sf: ts.SourceFile,
  expectedCaptureText: string,
): ts.ArrowFunction | ts.FunctionDeclaration | null => {
  let boundCall: ts.CallExpression | null = null;
  let boundName: string | null = null;
  const findCall = (n: ts.Node): void => {
    if (boundCall) return;
    if (
      ts.isCallExpression(n) &&
      n.expression.getText(sf) === "window.addEventListener" &&
      n.arguments.length >= 3 &&
      ts.isStringLiteral(n.arguments[0]) &&
      n.arguments[0].text === "keydown" &&
      ts.isIdentifier(n.arguments[1]) &&
      n.arguments[2].getText(sf) === expectedCaptureText
    ) {
      boundCall = n;
      boundName = n.arguments[1].text;
      return;
    }
    ts.forEachChild(n, findCall);
  };
  findCall(root);
  if (!boundCall || !boundName) return null;
  // Walk strictly upward through enclosing lexical blocks from the addEventListener call.
  let scope: ts.Node | undefined = (boundCall as ts.Node).parent;
  while (scope) {
    if (ts.isBlock(scope)) {
      for (const stmt of scope.statements) {
        if (ts.isVariableStatement(stmt)) {
          for (const decl of stmt.declarationList.declarations) {
            if (
              ts.isIdentifier(decl.name) &&
              decl.name.text === boundName &&
              decl.initializer &&
              ts.isArrowFunction(decl.initializer)
            ) {
              return decl.initializer;
            }
          }
        }
        if (ts.isFunctionDeclaration(stmt) && stmt.name?.text === boundName) {
          return stmt;
        }
      }
    }
    if (scope === root) break;
    scope = scope.parent;
  }
  return null;
};
export const flattenAndTerms = (expr: ts.Expression, sf: ts.SourceFile): string[] => {
  if (ts.isParenthesizedExpression(expr)) return flattenAndTerms(expr.expression, sf);
  if (ts.isBinaryExpression(expr) && expr.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
    return [...flattenAndTerms(expr.left, sf), ...flattenAndTerms(expr.right, sf)];
  }
  return [expr.getText(sf).replace(/\s+/g, " ")];
};

