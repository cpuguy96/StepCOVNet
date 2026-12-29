import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const repoRoot = path.resolve(import.meta.dirname, "../..");
const tokensPath = path.join(repoRoot, "web/src/styles/tokens.css");
const webCssPath = path.join(repoRoot, "web/src/styles/global.css");
const desktopCssPath = path.join(repoRoot, "web/desktop/desktop.css");
const mobileCssPath = path.join(repoRoot, "mobile/src/index.css");
const designDocPath = path.join(repoRoot, "docs/DESIGN_SYSTEM.md");

const SHARED_CORE_TOKENS = [
  "--sc-bg",
  "--sc-surface",
  "--sc-surface-solid",
  "--sc-surface-elev",
  "--sc-scrim",
  "--sc-overlay-card",
  "--sc-border",
  "--sc-border-strong",
  "--sc-text",
  "--sc-muted",
  "--sc-primary",
  "--sc-blue",
  "--sc-cyan",
  "--sc-crimson",
  "--sc-violet",
  "--sc-amber",
  "--sc-emerald",
  "--sc-touch-min",
  "--sc-cta-min",
  "--sc-status-bar",
  "--sc-gesture-guard",
  "--sc-gutter",
  "--sc-control-rail-w",
  "--sc-space-1",
  "--sc-space-2",
  "--sc-space-3",
  "--sc-space-4",
  "--sc-space-6",
] as const;

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

describe("Cross-platform design system token parity", () => {
  it("keeps canonical tokens in web/src/styles/tokens.css and documents them", () => {
    expect(fs.existsSync(designDocPath)).toBe(true);
    const docText = fs.readFileSync(designDocPath, "utf8");
    expect(docText).toContain("web/src/styles/tokens.css");

    const tokensCss = stripCssComments(fs.readFileSync(tokensPath, "utf8"));
    for (const token of SHARED_CORE_TOKENS) {
      expect(tokensCss, `tokens.css missing ${token}`).toMatch(
        new RegExp(`(?<![\\w-])${token}\\s*:`),
      );
    }
  });

  it("imports tokens.css in web, desktop (via global.css), and mobile without forking core tokens", () => {
    const webCss = stripCssComments(fs.readFileSync(webCssPath, "utf8"));
    const desktopCss = stripCssComments(fs.readFileSync(desktopCssPath, "utf8"));
    const mobileCss = stripCssComments(fs.readFileSync(mobileCssPath, "utf8"));

    expect(webCss).toMatch(/@import\s+["']\.\/tokens\.css["'];/);
    expect(desktopCss).toMatch(/@import\s+["']\.\.\/src\/styles\/global\.css["'];/);
    expect(mobileCss).toMatch(/@import\s+["']\.\.\/\.\.\/web\/src\/styles\/tokens\.css["'];/);

    for (const [label, css] of [
      ["web/src/styles/global.css", webCss],
      ["web/desktop/desktop.css", desktopCss],
      ["mobile/src/index.css", mobileCss],
    ] as const) {
      for (const token of SHARED_CORE_TOKENS) {
        const re = new RegExp(`(?<![\\w-])${token}\\s*:`);
        expect(
          css,
          `${label} must inherit ${token} from tokens.css rather than forking it`,
        ).not.toMatch(re);
      }
    }
  });
});
