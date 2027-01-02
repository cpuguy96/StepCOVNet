import fs from "node:fs";
import path from "node:path";
import ts from "typescript";
import type { LibrarySong } from "../src/types/song";

export const MOBILE_SRC = path.resolve(import.meta.dirname, "..", "src");

export function collectSourceFiles(
  dir: string,
  relBase = "src",
  extensions = /\.(?:tsx|ts|css)$/,
): Array<{ relPath: string; content: string }> {
  const results: Array<{ relPath: string; content: string }> = [];
  if (!fs.existsSync(dir)) return results;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    const rel = path.join(relBase, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectSourceFiles(full, rel, extensions));
    } else if (extensions.test(entry.name)) {
      results.push({ relPath: rel, content: fs.readFileSync(full, "utf-8") });
    }
  }
  return results;
}

/**
 * Strips JSX `{/* ... *\/}`, CSS/JS block comments, and full-line `//` comments
 * without breaking on string literals (`accept="image/*"`), URLs (`https://`),
 * or JSX prose apostrophes (`Don't`).
 */
export function stripComments(source: string): string {
  return source
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
    .replace(/(^|\s)\/\*[\s\S]*?\*\//gm, "$1")
    .replace(/^\s*\/\/.*$/gm, "");
}

export function extractAllJsxOpeningTags(src: string): string[] {
  const sf = ts.createSourceFile(
    "component.tsx",
    src,
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  );
  const tags: string[] = [];
  const visit = (node: ts.Node) => {
    if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
      tags.push(node.getText(sf));
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  return tags;
}

export function extractMatchingJsxTags(src: string, filterRe: RegExp): string[] {
  return extractAllJsxOpeningTags(src).filter((tag) => {
    filterRe.lastIndex = 0;
    return filterRe.test(tag);
  });
}

export const STARTER_SONG: LibrarySong = {
  id: "starter-1",
  title: "Fight for Better Future",
  subtitle: "Rock / Pop",
  bpm: 155,
  durationSec: 48,
  isStarter: true,
  audioUrl: "./samples/fight-for-better-future.mp3",
  audioFilename: "fight-for-better-future.mp3",
  difficulties: [{ difficulty: "Easy", meter: 4 }],
  smText: "#TITLE:Fight for Better Future;#BPMS:0.000=155.000;",
};

export const USER_SONG: LibrarySong = {
  id: "user-1",
  title: "My Custom Track",
  subtitle: "Saved offline",
  bpm: 132,
  durationSec: 90,
  isStarter: false,
  audioUrl: "file:///track.mp3",
  audioFilename: "track.mp3",
  difficulties: [{ difficulty: "Medium", meter: 6 }],
  smText: "#TITLE:My Custom Track;#BPMS:0.000=132.000;",
};
