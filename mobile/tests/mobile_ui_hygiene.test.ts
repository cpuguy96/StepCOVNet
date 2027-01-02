import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { BottomNav } from "../src/components/BottomNav";
import { createRetryableLazy } from "../src/components/ChunkErrorBoundary";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import type { LibrarySong } from "../src/types/song";

const MOBILE_SRC = path.resolve(import.meta.dirname, "..", "src");

function collectSourceFiles(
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
function stripComments(source: string): string {
  return source
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
    .replace(/(^|\s)\/\*[\s\S]*?\*\//gm, "$1")
    .replace(/^\s*\/\/.*$/gm, "");
}

function extractAllJsxOpeningTags(src: string): string[] {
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

function extractMatchingJsxTags(src: string, filterRe: RegExp): string[] {
  return extractAllJsxOpeningTags(src).filter((tag) => {
    filterRe.lastIndex = 0;
    return filterRe.test(tag);
  });
}

const STARTER_SONG: LibrarySong = {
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

const USER_SONG: LibrarySong = {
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

describe("Mobile UI Apple HIG, accessibility & anti-slop hygiene", () => {
  it("enforces >=12px readable typography across all mobile source files", () => {
    const files = collectSourceFiles(MOBILE_SRC);
    expect(files.length).toBeGreaterThanOrEqual(10);

    const sub12PxRe = /\btext-\[(?:[1-9]|1[01])(?:\.\d+)?px\]/;
    const sub12RemRe = /\btext-\[0?\.(?:[0-6]\d*|7[0-4]\d*)rem\]/;
    const cssSub12Re = /font-size\s*:\s*(?:[1-9]|1[01])(?:\.\d+)?px\b/;

    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `Sub-12px px typography token found in ${relPath}`,
      ).not.toMatch(sub12PxRe);
      expect(
        cleaned,
        `Sub-12px rem typography token found in ${relPath}`,
      ).not.toMatch(sub12RemRe);
      if (relPath.endsWith(".css")) {
        expect(
          cleaned,
          `Sub-12px CSS font-size found in ${relPath}`,
        ).not.toMatch(cssSub12Re);
      }
    }
  });

  it("enforces >=44px touch targets on mobile interactive controls", () => {
    const files = collectSourceFiles(MOBILE_SRC, "src", /\.tsx$/);
    expect(files.length).toBeGreaterThanOrEqual(10);

    // Reject standalone or prefixed h-1..h-10, min-h-1..min-h-10, or arbitrary <44px height tokens on interactive elements
    const sub44Re =
      /(?<![-\w])(?:min-h|h)-(?:[1-9]|10|\[(?:[1-3]?\d|4[0-3])(?:\.\d+)?px\])(?![-\w])/;

    let checkedCount = 0;
    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      for (const tag of extractMatchingJsxTags(
        cleaned,
        /<(?:button|a)\b|role=["']button["']/g,
      )) {
        // Ignore only non-tabbable full-screen modal backdrop scrims (`sc-sheet-backdrop` + `absolute inset-0` + `tabIndex={-1}`)
        if (
          /\bsc-sheet-backdrop\b/.test(tag) &&
          /\babsolute\s+inset-0\b/.test(tag) &&
          /\btabIndex=\{\s*-1\s*\}/.test(tag)
        ) {
          continue;
        }
        checkedCount += 1;
        expect(
          tag,
          `Interactive control below 44px touch target minimum in ${relPath}: ${tag.slice(0, 160)}`,
        ).not.toMatch(sub44Re);
      }
    }
    expect(checkedCount).toBeGreaterThanOrEqual(20);
  });

  it("bans backend jargon, AI filler, and em-dashes across mobile UI and service copy", () => {
    const files = collectSourceFiles(MOBILE_SRC, "src", /\.(?:tsx|ts)$/);
    expect(files.length).toBeGreaterThanOrEqual(10);

    const forbidden: Array<[string, RegExp]> = [
      ["em-dash", /—/],
      ["cloud GPU", /\bcloud\s+GPU\b/i],
      ["cold start", /\bcold\s+start\b/i],
      ["ephemerally", /\bephemerally\b/i],
      ["storage permission", /\bstorage\s+permission\b/i],
      ["system picker", /\bsystem\s+picker\b/i],
      ["encoder delay", /\bencoder\s+delay\b/i],
      ["powered by AI", /\bpowered\s+by\s+AI\b/i],
      ["seamlessly", /\bseamlessly\b/i],
      ["effortlessly", /\beffortlessly\b/i],
      ["insider simfile copy", /["'][^"'\n]*\bsimfiles?\b[^"'\n]*["']/i],
      ["raw HTTP status code in user message", /\$\{[^}]*\.status\}/],
      ["concatenated HTTP status code", /["']\(\s*["']\s*\+\s*[^+]*\.status/],
      ["server returned error leak", /["'`][^"'`\n]*\bServer returned\b[^"'`\n]*["'`]/i],
      ["online generation jargon", /["'`][^"'`\n]*\bonline generation\b[^"'`\n]*["'`]/i],
      ["Play Integrity user-facing leak", /["'`][^"'`\n]*\bPlay Integrity\b[^"'`\n]*["'`]/i],
      ["Finished job insider jargon", /["'`][^"'`\n]*\bFinished job\b[^"'`\n]*["'`]/i],
      [
        "ambiguous upload privacy wording",
        /\b(?:Your\s+)?(?:audio|files?|songs?|uploads?)\s+(?:is|are|isn['’]t|aren['’]t|gets?|will\s+be)\s+(?:(?:immediately|automatically|never|not)\s+)?(?:removed|kept|saved|stored|deleted|erased|wiped)(?:\s+online)?\b|\bnever\s+stored\s+online\b/i,
      ],
    ];

    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      for (const [label, re] of forbidden) {
        expect(
          cleaned,
          `Forbidden player-facing copy "${label}" found in ${relPath}`,
        ).not.toMatch(re);
      }

      // AST check: ban ASCII triple-dot "..." inside every string literal, template literal chunk,
      // and JSX text node (catches standalone "...", interpolated `${x}...`, digit-preceded, and multi-line strings
      // without ever matching comments or JS ...spread syntax).
      const sf = ts.createSourceFile(
        relPath,
        content,
        ts.ScriptTarget.Latest,
        true,
        relPath.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
      );
      const checkEllipsis = (node: ts.Node) => {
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
        ts.forEachChild(node, checkEllipsis);
      };
      checkEllipsis(sf);
    }
  });

  it("marks every mobile dialog with aria-modal, layers safe-area CSS below utilities, and guards lazy routes", () => {
    const files = collectSourceFiles(MOBILE_SRC, "src", /\.tsx$/);
    expect(files.length).toBeGreaterThanOrEqual(10);

    let dialogCount = 0;
    for (const { relPath, content } of files) {
      const cleaned = stripComments(content);
      for (const tag of extractMatchingJsxTags(
        cleaned,
        /\brole=["'](?:alert)?dialog["']/g,
      )) {
        dialogCount += 1;
        expect(
          tag,
          `Dialog missing truthy aria-modal in ${relPath}: ${tag}`,
        ).toMatch(/\baria-modal=(?:"true"|\{(?!\s*false\s*\}))/);
      }
    }
    expect(dialogCount).toBeGreaterThanOrEqual(7);

    const appSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "App.tsx"), "utf-8"),
    );
    expect(appSrc).toContain("hasBlockingOverlay");
    expect(appSrc).toContain("audioSyncOpen");
    expect(appSrc).toContain("setAudioSyncOpen(false)");
    expect(appSrc).toContain("inert={hasBlockingOverlay}");
    expect(appSrc).toContain("ChunkErrorBoundary");
    expect(appSrc).toContain("OverlayLoadingFallback");
    expect(appSrc).toContain("createRetryableLazy");
    expect(appSrc).toContain(".catch(() => {})");

    // SettingsScreen must not statically import/re-export AudioSyncModal (handles single- and multi-line imports)
    const settingsSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SettingsScreen.tsx"), "utf-8"),
    );
    expect(settingsSrc).not.toMatch(
      /^\s*(?:import|export)\s+(?!type\b)[^;]*?\bfrom\s+["'][^"']*AudioSyncModal["']/m,
    );

    // Extract the actual @layer components { ... } block via brace matching so unlayered
    // rules outside the block can never pass the cascade check.
    const cssSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "index.css"), "utf-8"),
    );
    const layerStart = cssSrc.search(/@layer\s+components\s*\{/);
    expect(layerStart, "Missing @layer components block in mobile/src/index.css").toBeGreaterThanOrEqual(0);
    const braceStart = cssSrc.indexOf("{", layerStart);
    let depth = 0;
    let braceEnd = -1;
    for (let i = braceStart; i < cssSrc.length; i += 1) {
      if (cssSrc[i] === "{") depth += 1;
      else if (cssSrc[i] === "}") {
        depth -= 1;
        if (depth === 0) {
          braceEnd = i;
          break;
        }
      }
    }
    expect(braceEnd).toBeGreaterThan(braceStart);
    const componentsBlock = cssSrc.slice(braceStart + 1, braceEnd);
    const outsideComponents = cssSrc.slice(0, layerStart) + cssSrc.slice(braceEnd + 1);
    for (const cls of [
      ".btn-accent",
      ".sc-card",
      ".sc-card-elev",
      ".sc-safe-top-bar",
      ".pb-safe-nav",
      ".pt-safe-top",
      ".sc-toast-offset",
    ]) {
      expect(componentsBlock, `${cls} must live inside @layer components`).toContain(cls);
      expect(outsideComponents, `${cls} must not be duplicated outside @layer components`).not.toContain(cls);
    }
  });

  it("re-invokes loader through stable Component wrapper after createRetryableLazy.reset()", async () => {
    let calls = 0;
    const handle = createRetryableLazy(() => {
      calls += 1;
      if (calls === 1) {
        return Promise.reject(new Error("simulated chunk failure"));
      }
      return Promise.resolve({
        default: () => createElement("span", null, "recovered"),
      });
    });
    const StableWrapper = handle.Component;
    type LazyWrapperFn = (p: Record<string, never>) => {
      type: { _init: (p: unknown) => unknown; _payload: unknown };
    };
    const invokeWrapper = StableWrapper as unknown as LazyWrapperFn;

    // First attempt triggers load #1 via StableWrapper's internal lazy payload
    const firstEl = invokeWrapper({});
    try {
      firstEl.type._init(firstEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) {
        await thrown.catch(() => {});
      }
    }
    expect(calls).toBe(1);

    // Reset swaps internal lazy handle; SAME StableWrapper reference now invokes load #2
    handle.reset();
    const secondEl = invokeWrapper({});
    expect(secondEl.type).not.toBe(firstEl.type);
    try {
      secondEl.type._init(secondEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) {
        await thrown;
      }
    }
    expect(calls).toBe(2);
    expect(renderToStaticMarkup(createElement(StableWrapper))).toBe(
      "<span>recovered</span>",
    );

    // Preloading populates the synchronous cache (zero Suspense flash on first mount)
    let syncCalls = 0;
    const preloaded = createRetryableLazy(() => {
      syncCalls += 1;
      const ver = syncCalls;
      return Promise.resolve({
        default: () => createElement("span", null, `sync-v${ver}`),
      });
    });
    await Promise.all([preloaded.load(), preloaded.load()]);
    expect(syncCalls).toBe(1);
    expect(renderToStaticMarkup(createElement(preloaded.Component))).toBe(
      "<span>sync-v1</span>",
    );
    preloaded.reset();
    await preloaded.load();
    expect(syncCalls).toBe(2);
    expect(renderToStaticMarkup(createElement(preloaded.Component))).toBe(
      "<span>sync-v2</span>",
    );

    // Generation guard: stale resolve/reject after reset() never clobbers fresh load
    let resolveStale!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let resolveFresh!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let raceCalls = 0;
    const raceHandle = createRetryableLazy(() => {
      raceCalls += 1;
      return new Promise<{ default: () => ReturnType<typeof createElement> }>(
        (resolve) => {
          if (raceCalls === 1) resolveStale = resolve;
          else resolveFresh = resolve;
        },
      );
    });
    const staleP = raceHandle.load();
    raceHandle.reset();
    const freshP = raceHandle.load();
    resolveStale({ default: () => createElement("span", null, "stale") });
    await staleP;
    type LazyProbeFn = (p: Record<string, never>) => {
      type: { $$typeof?: symbol; _init: (p: unknown) => unknown; _payload: unknown };
    };
    const coldMobileEl = (raceHandle.Component as unknown as LazyProbeFn)({});
    expect(coldMobileEl.type.$$typeof).toBe(Symbol.for("react.lazy"));
    let mobileThrown: Promise<unknown> | null = null;
    try {
      coldMobileEl.type._init(coldMobileEl.type._payload);
    } catch (thrown) {
      if (thrown instanceof Promise) mobileThrown = thrown;
    }
    expect(mobileThrown).not.toBeNull();
    resolveFresh({ default: () => createElement("span", null, "fresh") });
    await Promise.all([freshP, mobileThrown]);
    expect((raceHandle.Component as unknown as LazyProbeFn)({}).type).toBe(
      coldMobileEl.type,
    );
    expect(renderToStaticMarkup(createElement(raceHandle.Component))).toBe(
      "<span>fresh</span>",
    );

    let rejectStale!: (e: Error) => void;
    let resolveAfterReject!: (m: { default: () => ReturnType<typeof createElement> }) => void;
    let rejCalls = 0;
    const rejHandle = createRetryableLazy(() => {
      rejCalls += 1;
      return new Promise<{ default: () => ReturnType<typeof createElement> }>(
        (resolve, reject) => {
          if (rejCalls === 1) rejectStale = reject;
          else resolveAfterReject = resolve;
        },
      );
    });
    const rejP1 = rejHandle.load();
    rejHandle.reset();
    const rejP2 = rejHandle.load();
    rejectStale(new Error("old chunk error"));
    await expect(rejP1).rejects.toThrow("old chunk error");
    expect(rejHandle.load()).toBe(rejP2);
    expect(rejCalls).toBe(2);
    resolveAfterReject({ default: () => createElement("span", null, "ok") });
    await rejP2;
    expect(renderToStaticMarkup(createElement(rejHandle.Component))).toBe(
      "<span>ok</span>",
    );

    // Direct .load() rejection clears pending and recovers on retry
    let failOnceMobile = 0;
    const retryMobileHandle = createRetryableLazy(() => {
      failOnceMobile += 1;
      if (failOnceMobile === 1) return Promise.reject(new Error("mobile blip"));
      return Promise.resolve({
        default: () => createElement("span", null, "mobile-retry-ok"),
      });
    });
    await expect(retryMobileHandle.load()).rejects.toThrow("mobile blip");
    await retryMobileHandle.load();
    expect(failOnceMobile).toBe(2);
    expect(renderToStaticMarkup(createElement(retryMobileHandle.Component))).toBe(
      "<span>mobile-retry-ok</span>",
    );
  });

  it("renders neutral #1E293B active tabs/filters, >=44px filter pills, and toggles header Add button strictly with user songs", () => {
    const emptyLibHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [STARTER_SONG],
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    const activeFilterMatch = emptyLibHtml.match(
      /<button[^>]*aria-pressed="true"[^>]*>All<\/button>/,
    );
    expect(activeFilterMatch, "Missing active All filter button").not.toBeNull();
    expect(activeFilterMatch![0]).toContain("min-h-[44px]");
    expect(activeFilterMatch![0]).toContain("bg-[#1E293B]");
    expect(
      activeFilterMatch![0].replace(
        /focus-visible:ring-\[#38BDF8\](?:\/(?:[1-9]\d|100)\b)?(?!\/)/g,
        "",
      ),
    ).not.toContain("#38BDF8");
    expect(emptyLibHtml).toContain("line-clamp-2");
    expect(emptyLibHtml).not.toContain('aria-label="Add song"');

    const populatedLibHtml = renderToStaticMarkup(
      createElement(LibraryScreen, {
        songs: [USER_SONG, STARTER_SONG],
        personalBests: {},
        loading: false,
        onPlaySong: () => {},
        onEditSong: () => {},
        onGoToGenerate: () => {},
      }),
    );
    expect(populatedLibHtml).toContain('aria-label="Add song"');

    const navHtml = renderToStaticMarkup(
      createElement(BottomNav, {
        activeTab: "library",
        onSelectTab: () => {},
      }),
    );
    expect(navHtml).toContain("bg-[#1E293B]");
    expect(navHtml).not.toContain("bg-[#38BDF8]/[0.14]");
  });

  it("locks WCAG AA muted/placeholder contrast, retryable lazy Settings modal, and elevated Mobile UI craft", () => {
    const screenFiles = collectSourceFiles(
      path.join(MOBILE_SRC, "screens"),
      "src/screens",
      /\.tsx$/,
    );
    const componentFiles = collectSourceFiles(
      path.join(MOBILE_SRC, "components"),
      "src/components",
      /\.tsx$/,
    );
    const uiFiles = [...screenFiles, ...componentFiles];
    expect(screenFiles.length).toBeGreaterThanOrEqual(5);
    for (const { relPath, content } of uiFiles) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `Sub-AA #64748B text or placeholder found in ${relPath}; use #94A3B8 or #94A3B8/80 instead`,
      ).not.toMatch(/(?:placeholder:)?text-\[#64748B\]/);
    }

    const settingsSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SettingsScreen.tsx"), "utf-8"),
    );
    expect(settingsSrc).toContain("createRetryableLazy");
    expect(settingsSrc).toContain("OverlayLoadingFallback");
    expect(settingsSrc).toContain("inert={standaloneModalOpen}");
    expect(settingsSrc).not.toMatch(/\blazy\s*\(/);
    // Clear Cache must stay neutral obsidian (storageBytes tracks saved songs, not cache)
    expect(settingsSrc).not.toContain("#FF3B5C");

    const prepSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    expect(prepSrc).toContain("w-32 h-32 [@media(max-height:500px)]:w-16 [@media(max-height:500px)]:h-16");
    expect(prepSrc).toContain("[@media(max-height:500px)]:flex-row");
    expect(prepSrc).toContain("[@media(max-height:500px)]:line-clamp-2");
    expect(prepSrc).not.toContain("line-clamp-1");

    const genSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "GenerateScreen.tsx"), "utf-8"),
    );
    const audioPreviewSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioPreviewCard.tsx"), "utf-8"),
    );
    const genCombinedSrc = `${genSrc}\n${audioPreviewSrc}`;
    expect(genSrc).toContain("AUDIO_FORMAT_PILLS");
    expect(
      extractMatchingJsxTags(genSrc, /<ul\b/g).some((t) =>
        t.includes('aria-label="Supported audio formats"'),
      ),
    ).toBe(true);
    expect(genCombinedSrc).not.toContain("<dl");
    // Ban landing-page marketing strips, fake 01-03 slogans, & vague upload deletion wording across mobile screens & components
    for (const { relPath, content } of uiFiles) {
      const cleaned = stripComments(content);
      expect(cleaned, `Marketing strip copy found in ${relPath}`).not.toMatch(
        /\b(?:Beat-synced|5 levels|5 difficulties)\b/i,
      );
      if (!relPath.endsWith("LibraryScreen.tsx")) {
        expect(cleaned, `Promotional "Any song" copy found in ${relPath}`).not.toMatch(
          /\bAny song\b/i,
        );
      }
      expect(cleaned, `Decorative 01-03 badge found in ${relPath}`).not.toMatch(
        />\s*(?:0[1-3]|\{\s*["'`]0[1-3]["'`]\s*\})\s*</,
      );
      expect(cleaned, `Ambiguous upload privacy wording found in ${relPath}; use "We never save your audio."`).not.toMatch(
        /\b(?:Your\s+)?(?:audio|files?|songs?|uploads?)\s+(?:is|are|isn['’]t|aren['’]t|gets?|will\s+be)\s+(?:(?:immediately|automatically|never|not)\s+)?(?:removed|kept|saved|stored|deleted|erased|wiped)(?:\s+online)?\b|\bnever\s+stored\s+online\b/i,
      );
    }

    const resultsSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayResultsView.tsx"), "utf-8"),
    );
    expect(resultsSrc).toContain('role="img"');
    expect(resultsSrc).toContain("percent accuracy");

    // Lock keyboard focus-visible rings on BottomNav tabs and AudioSyncModal controls
    const bottomNavSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "BottomNav.tsx"), "utf-8"),
    );
    expect(bottomNavSrc).toContain("focus-visible:ring-[#38BDF8]/70");

    const audioSyncSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioSyncModal.tsx"), "utf-8"),
    );
    expect(audioSyncSrc).not.toContain("pb-safe-nav");
    expect(audioSyncSrc).toContain("var(--sc-safe-bottom)");
    expect(audioSyncSrc).toContain("[@media(max-height:500px)]:p-3");
    const audioSyncButtons = extractMatchingJsxTags(audioSyncSrc, /<button\b/g).filter(
      (tag) => !/\binset-0\b/.test(tag),
    );
    expect(audioSyncButtons.length).toBeGreaterThanOrEqual(8);
    for (const tag of audioSyncButtons) {
      expect(
        tag,
        `AudioSyncModal button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }

    // Lock opaque sheet slide-up (no opacity ghosting) & @layer base :where(...):focus-visible cascade
    const indexCssSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "index.css"), "utf-8"),
    );
    const slideUpMatch = indexCssSrc.match(/@keyframes\s+scSlideUp\s*\{[\s\S]*?\n\}/);
    expect(slideUpMatch, "Missing @keyframes scSlideUp in mobile/src/index.css").not.toBeNull();
    expect(slideUpMatch![0]).not.toContain("opacity");
    const mobileBaseBlocks: string[] = [];
    let mobileOutsideBase = indexCssSrc;
    const baseRe = /@layer\s+base\s*\{/g;
    let baseMatch: RegExpExecArray | null;
    const baseSpans: Array<[number, number]> = [];
    while ((baseMatch = baseRe.exec(indexCssSrc)) !== null) {
      const open = indexCssSrc.indexOf("{", baseMatch.index);
      let d = 0;
      let quote: string | null = null;
      for (let i = open; i < indexCssSrc.length; i += 1) {
        const ch = indexCssSrc[i];
        if (quote) {
          if (ch === "\\" && i + 1 < indexCssSrc.length) {
            i += 1;
            continue;
          }
          if (ch === quote) quote = null;
        } else if (ch === '"' || ch === "'") {
          quote = ch;
        } else if (ch === "{") {
          d += 1;
        } else if (ch === "}") {
          d -= 1;
          if (d === 0) {
            mobileBaseBlocks.push(indexCssSrc.slice(open + 1, i));
            baseSpans.push([baseMatch.index, i + 1]);
            baseRe.lastIndex = i + 1;
            break;
          }
        }
      }
    }
    expect(mobileBaseBlocks.length).toBeGreaterThanOrEqual(1);
    for (let i = baseSpans.length - 1; i >= 0; i -= 1) {
      const [s, e] = baseSpans[i];
      mobileOutsideBase = mobileOutsideBase.slice(0, s) + mobileOutsideBase.slice(e);
    }
    expect(mobileBaseBlocks.join("\n")).toMatch(/:where\([^)]*\):focus-visible/);
    expect(mobileOutsideBase).not.toContain(":focus-visible");

    // Lock AudioSyncModal matched corner radii directly on the −5 / +5 stepper buttons
    const decSyncBtn = audioSyncButtons.find((t) => t.includes("Decrease audio sync"));
    const incSyncBtn = audioSyncButtons.find((t) => t.includes("Increase audio sync"));
    expect(decSyncBtn, "Missing Decrease audio sync button").toBeDefined();
    expect(incSyncBtn, "Missing Increase audio sync button").toBeDefined();
    expect(decSyncBtn).toContain("rounded-l-xl");
    expect(incSyncBtn).toContain("rounded-r-xl");

    // Repo-wide WCAG 2.4.7 guard: any element suppressing outline on focus-visible MUST provide a ring or border
    for (const { relPath, content } of collectSourceFiles(MOBILE_SRC, "src", /\.tsx$/)) {
      const cleaned = stripComments(content);
      for (const tag of extractMatchingJsxTags(cleaned, /\bfocus-visible:outline-none\b/g)) {
        expect(
          tag,
          `focus-visible:outline-none without replacement focus-visible:ring-* or border in ${relPath}: ${tag.slice(0, 140)}`,
        ).toMatch(/\bfocus-visible:(?:ring|border)-/);
      }
    }

    // Lock SongEditSheet WCAG AA destructive contrast, sole #2563EB Save CTA, canonical #0C1019 surface,
    // monochrome BPM fallback, landscape compaction, input focus polish, and focus-visible rings on all buttons
    const editSheetSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongEditSheet.tsx"), "utf-8"),
    );
    expect(editSheetSrc).not.toContain("pb-safe-nav");
    expect(editSheetSrc).toContain("var(--sc-safe-bottom)");
    expect(editSheetSrc).toContain("[@media(max-height:500px)]:py-1");
    expect(editSheetSrc).not.toMatch(/\bbg-\[#FF3B5C\](?!\/\d)/);
    expect(editSheetSrc).not.toContain("bg-[#2563EB]");
    expect(editSheetSrc).not.toContain("#101624");
    expect(editSheetSrc).not.toContain("text-[#38BDF8]");
    expect(editSheetSrc).toContain("bg-[#FF3B5C]/15 border border-[#FF3B5C]/45");
    expect(editSheetSrc).toContain("text-[#FF8FA3]");
    expect(editSheetSrc).toContain("bg-[#F59E0B]/15 border border-[#F59E0B]/40");
    expect(editSheetSrc).toContain("text-[#FCD34D]");
    const editFormTags = extractMatchingJsxTags(editSheetSrc, /<form\b/g);
    expect(editFormTags.length).toBeGreaterThanOrEqual(1);
    expect(editFormTags[0]).toContain("[@media(max-height:500px)]:space-y-2.5");
    const editSheetInputs = extractMatchingJsxTags(editSheetSrc, /<input\b/g);
    expect(editSheetInputs.length).toBeGreaterThanOrEqual(2);
    for (const inputTag of editSheetInputs) {
      expect(
        inputTag,
        `SongEditSheet input missing focus border: ${inputTag.slice(0, 140)}`,
      ).toContain("focus:border-[#38BDF8] focus:outline-none");
    }
    const editSheetButtons = extractMatchingJsxTags(editSheetSrc, /<button\b/g).filter(
      (tag) => !/\binset-0\b/.test(tag),
    );
    expect(editSheetButtons.length).toBeGreaterThanOrEqual(12);
    for (const tag of editSheetButtons) {
      expect(
        tag,
        `SongEditSheet button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }

    // Lock PlayAlongScreen & extracted PlayPauseOverlay typographic minus (−5), z-10 Direction focus rings,
    // disabled:cursor-not-allowed on all 4 Options steppers, centered grid-cols-[1fr_auto_1fr] header,
    // semantic aria-labelledby dialog, and focus-visible rings on all buttons
    const playScreenSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayAlongScreen.tsx"), "utf-8"),
    );
    const playHudSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayAlongHud.tsx"), "utf-8"),
    );
    const playPauseSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "PlayPauseOverlay.tsx"), "utf-8"),
    );
    expect(playPauseSrc).toContain("−5");
    expect(playPauseSrc).not.toMatch(/>\s*-5\s*</);
    expect(playPauseSrc).toContain("focus-visible:z-10");
    expect(playPauseSrc).toContain("grid-cols-[1fr_auto_1fr]");
    expect(playPauseSrc).not.toContain("grid-cols-[88px_1fr_88px]");
    expect(playPauseSrc).toMatch(/const\s+titleId\s*=\s*useId\(\)/);
    expect(
      extractMatchingJsxTags(playPauseSrc, /<div\b/g).some(
        (t) =>
          t.includes('role="dialog"') &&
          t.includes('aria-modal="true"') &&
          t.includes("aria-labelledby={titleId}"),
      ),
    ).toBe(true);
    expect(playPauseSrc).toMatch(
      /<div\b[^>]*aria-hidden="true"[^>]*>\s*Paused\s*<\/div>/,
    );
    const playPauseHeadings = extractMatchingJsxTags(playPauseSrc, /<h2\b/g);
    expect(playPauseHeadings).toHaveLength(2);
    for (const h2 of playPauseHeadings) {
      expect(h2).toContain("id={titleId}");
    }
    expect(playPauseHeadings[1]).toContain("whitespace-nowrap");
    const playHudButtons = extractMatchingJsxTags(playHudSrc, /<button\b/g);
    const playPauseButtons = extractMatchingJsxTags(playPauseSrc, /<button\b/g);
    expect(playHudButtons.length).toBeGreaterThanOrEqual(1);
    expect(playPauseButtons.length).toBeGreaterThanOrEqual(11);
    for (const tag of [...playHudButtons, ...playPauseButtons]) {
      expect(
        tag,
        `PlayAlongHud/PlayPauseOverlay button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }
    for (const label of [
      "Decrease scroll speed",
      "Increase scroll speed",
      "Decrease audio sync",
      "Increase audio sync",
    ]) {
      const btn = playPauseButtons.find((t) => t.includes(`aria-label="${label}"`));
      expect(btn, `Missing PlayPauseOverlay button "${label}"`).toBeDefined();
      expect(btn).toContain("disabled:cursor-not-allowed");
    }

    // Lock SettingsScreen rounded Privacy Policy focus pill, inset Speed stepper rings, z-10 Direction buttons, and focus-visible rings on all buttons
    const settingsButtons = extractMatchingJsxTags(settingsSrc, /<button\b/g);
    expect(settingsButtons.length).toBeGreaterThanOrEqual(6);
    for (const tag of settingsButtons) {
      expect(
        tag,
        `SettingsScreen button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }
    const decSpeedSettings = settingsButtons.find((t) => t.includes("Decrease scroll speed"));
    const incSpeedSettings = settingsButtons.find((t) => t.includes("Increase scroll speed"));
    expect(decSpeedSettings).toContain("rounded-l-xl");
    expect(decSpeedSettings).toContain("focus-visible:ring-inset");
    expect(incSpeedSettings).toContain("rounded-r-xl");
    expect(incSpeedSettings).toContain("focus-visible:ring-inset");
    const dirSettingsBtn = settingsButtons.find((t) => t.includes("onChangeScrollDirection"));
    expect(dirSettingsBtn).toContain("focus-visible:z-10");
    const privacyLink = extractMatchingJsxTags(settingsSrc, /<a\b/g).find((t) =>
      t.includes("stepcov.net/privacy"),
    );
    expect(privacyLink, "Missing Privacy Policy link in SettingsScreen").toBeDefined();
    expect(privacyLink).toContain("rounded-lg");
    expect(privacyLink).toContain("focus-visible:ring-");

    // Lock GenerateScreen (+ AudioPreviewCard) monochrome idle icons, obsidian preview Play (sole #2563EB Generate Chart CTA),
    // input focus borders, and focus-visible rings on all buttons
    expect(genCombinedSrc).not.toContain("text-[#38BDF8]");
    expect(genCombinedSrc).not.toContain("bg-[#2563EB]/25");
    const genButtons = extractMatchingJsxTags(genCombinedSrc, /<button\b/g);
    expect(genButtons.length).toBeGreaterThanOrEqual(9);
    for (const tag of genButtons) {
      expect(
        tag,
        `GenerateScreen button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }
    const genTextInputs = extractMatchingJsxTags(genCombinedSrc, /<input\b/g).filter((t) =>
      t.includes('type="text"'),
    );
    expect(genTextInputs.length).toBe(2);
    for (const inp of genTextInputs) {
      expect(inp, `GenerateScreen text input missing focus border: ${inp}`).toContain(
        "focus:border-[#38BDF8] focus:outline-none",
      );
    }

    // Repo-wide 100% Mobile TSX AST per-branch focus-visible ring ratchet (<button>, <a>, interactive roles)
    // + 100% .btn-accent focus-visible:ring-offset-1 parity + zero ASCII -5 stepper labels
    const combineMobileClasses = (a: string[], b: string[]): string[] => {
      const out: string[] = [];
      for (const x of a) for (const y of b) out.push(x && y ? `${x} ${y}` : x || y);
      return out;
    };
    const expandMobileClassExpr = (node: ts.Expression): string[] => {
      if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return [node.text];
      if (
        ts.isParenthesizedExpression(node) ||
        ts.isAsExpression(node) ||
        ts.isSatisfiesExpression(node) ||
        ts.isNonNullExpression(node)
      ) {
        return expandMobileClassExpr(node.expression);
      }
      if (ts.isConditionalExpression(node)) {
        return [...expandMobileClassExpr(node.whenTrue), ...expandMobileClassExpr(node.whenFalse)];
      }
      if (ts.isTemplateExpression(node)) {
        let acc = [node.head.text];
        for (const span of node.templateSpans) {
          acc = combineMobileClasses(acc, expandMobileClassExpr(span.expression));
          if (span.literal.text) acc = combineMobileClasses(acc, [span.literal.text]);
        }
        return acc;
      }
      if (ts.isArrayLiteralExpression(node)) {
        let acc = [""];
        for (const el of node.elements) {
          if (ts.isSpreadElement(el)) continue;
          acc = combineMobileClasses(acc, expandMobileClassExpr(el));
        }
        return acc;
      }
      if (ts.isBinaryExpression(node)) {
        if (node.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
          return ["", ...expandMobileClassExpr(node.right)];
        }
        if (
          node.operatorToken.kind === ts.SyntaxKind.BarBarToken ||
          node.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken
        ) {
          return [...expandMobileClassExpr(node.left), ...expandMobileClassExpr(node.right)];
        }
        if (node.operatorToken.kind === ts.SyntaxKind.PlusToken) {
          return combineMobileClasses(
            expandMobileClassExpr(node.left),
            expandMobileClassExpr(node.right),
          );
        }
      }
      return [""];
    };
    const interactiveRoles = new Set([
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
    const mobileRingWidthRe =
      /(?<![:\w-])focus-visible:ring-(?:[1-9]\d*|\[(?:[1-9]\d*(?:\.\d+)?|0?\.[1-9]\d*)(?:px|rem)\])(?=$|[\s"'`])/;
    const mobileRingColorRe =
      /(?<![:\w-])focus-visible:ring-(?:\[#38BDF8\]|white)(?:\/(?:[4-9]\d|100))?(?=$|[\s"'`])/;
    const mobileForbiddenRingRe =
      /(?<![:\w-])focus-visible:ring-(?:(?:0|\[0(?:\.0+)?(?:px|rem)?\]|transparent|current|inherit|opacity-0)!?|(?:black|(?:slate|zinc|gray|neutral|stone)-9(?:00|50)|\[#(?:000|0[0-9a-fA-F]{5}|0[0-9a-fA-F]{7})\])(?:\/(?:\d+|\[[^\]]+\]))?!?|(?:white|\[#38BDF8\])\/(?:0+|[1-3]?\d|\[0(?:\.[0-3]\d*)?\])!?)(?=$|[\s"'`])/i;
    const mobileRangeOutlineSuppressRe =
      /(?<![\w-])(?:[a-z0-9[\]\-/_]+:)*outline-(?:none|hidden|0|\[0(?:\.0+)?(?:px|rem)?\]|transparent)!?(?=$|[\s"'`])/i;
    const isEffectivelyHiddenMobileClass = (branch: string): boolean => {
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

    // Self-verify ratchet regex edge cases (strict suffix/opacity bounds)
    for (const badColor of [
      "focus-visible:ring-white/39",
      "focus-visible:ring-white/10",
      "focus-visible:ring-white/[0]",
      "focus-visible:ring-[#38BDF8]/05",
      "focus-visible:ring-[#38BDF8]/00",
      "focus-visible:ring-[#38BDF8]/700",
      "focus-visible:ring-[#38BDF8]-foo",
    ]) {
      expect(badColor).not.toMatch(mobileRingColorRe);
    }
    for (const badWidth of [
      "focus-visible:ring-2-bad",
      "focus-visible:ring-2/50",
      "focus-visible:ring-[2px]foo",
      "sm:focus-visible:ring-2",
    ]) {
      expect(badWidth).not.toMatch(mobileRingWidthRe);
    }
    for (const forbiddenRing of [
      "focus-visible:ring-0",
      "focus-visible:ring-[0.0px]",
      "focus-visible:ring-[#000]",
      "focus-visible:ring-[#38BDF8]/00",
      "focus-visible:ring-white/[0]",
      "focus-visible:ring-opacity-0",
    ]) {
      expect(forbiddenRing).toMatch(mobileForbiddenRingRe);
    }

    let totalMobileControls = 0;
    let totalBtnAccentControls = 0;
    for (const { relPath, content } of collectSourceFiles(MOBILE_SRC, "src", /\.tsx$/)) {
      const cleaned = stripComments(content);
      expect(
        cleaned,
        `ASCII -5 stepper label found in ${relPath}; use typographic minus −5`,
      ).not.toMatch(/>\s*(?:-5|\{\s*(?:["'`]-5["'`]|-5)\s*\})\s*</);
      const sf = ts.createSourceFile(relPath, content, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
      const visit = (node: ts.Node) => {
        if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
          const tag = node.tagName.getText(sf);
          let hasInteractiveRole = false;
          let hasNegativeTabIndex = false;
          let hasSpread = false;
          let inputTypes: string[] = [];
          let branches = [""];
          for (const attr of node.attributes.properties) {
            if (ts.isJsxSpreadAttribute(attr)) {
              hasSpread = true;
              continue;
            }
            if (!ts.isJsxAttribute(attr)) continue;
            const name = attr.name.getText(sf);
            if (name === "role" && attr.initializer) {
              const roleVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandMobileClassExpr(attr.initializer.expression)
                  : [];
              if (roleVals.some((r) => interactiveRoles.has(r.trim()))) {
                hasInteractiveRole = true;
              }
            }
            if (name === "type" && attr.initializer) {
              const typeVals = ts.isStringLiteral(attr.initializer)
                ? [attr.initializer.text]
                : ts.isJsxExpression(attr.initializer) && attr.initializer.expression
                  ? expandMobileClassExpr(attr.initializer.expression)
                  : [];
              inputTypes = typeVals.map((t) => t.trim().toLowerCase());
            }
            if (name === "tabIndex" && attr.initializer) {
              const rawTab = attr.initializer.getText(sf).replace(/[\s{}'"]/g, "");
              if (rawTab === "-1") hasNegativeTabIndex = true;
            }
            if (name === "className" && attr.initializer) {
              if (ts.isStringLiteral(attr.initializer)) branches = [attr.initializer.text];
              else if (ts.isJsxExpression(attr.initializer) && attr.initializer.expression) {
                branches = expandMobileClassExpr(attr.initializer.expression);
              }
            }
          }
          const isHiddenInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "hidden");
          const isHiddenFileInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "file") &&
            branches.every((b) => isEffectivelyHiddenMobileClass(b));
          const isRangeInput =
            tag === "input" &&
            !hasSpread &&
            inputTypes.length > 0 &&
            inputTypes.every((t) => t === "range");
          if (isRangeInput) {
            for (const branch of branches) {
              expect(
                branch,
                `Mobile range input suppresses focus ring in ${relPath}: ${branch}`,
              ).not.toMatch(mobileForbiddenRingRe);
              if (mobileRangeOutlineSuppressRe.test(branch)) {
                expect(
                  branch,
                  `Mobile range input disables outline without explicit ring width in ${relPath}: ${branch}`,
                ).toMatch(mobileRingWidthRe);
                expect(
                  branch,
                  `Mobile range input disables outline without explicit ring color in ${relPath}: ${branch}`,
                ).toMatch(mobileRingColorRe);
              }
            }
          }
          const isVisibleFormField =
            tag === "textarea" ||
            tag === "select" ||
            (tag === "input" && !isHiddenInput && !isHiddenFileInput && !isRangeInput);
          if (tag === "button" || tag === "a" || hasInteractiveRole || isVisibleFormField) {
            const isFullViewportScrim =
              hasNegativeTabIndex &&
              branches.every(
                (b) => /\bsc-sheet-backdrop\b/.test(b) && /\babsolute\s+inset-0\b/.test(b),
              );
            if (!isFullViewportScrim) {
              totalMobileControls += 1;
              for (const branch of branches) {
                expect(
                  branch,
                  `Mobile control suppresses focus ring in ${relPath}: ${branch}`,
                ).not.toMatch(mobileForbiddenRingRe);
                expect(
                  branch,
                  `Mobile control missing explicit focus-visible ring width in ${relPath}: ${branch}`,
                ).toMatch(mobileRingWidthRe);
                expect(
                  branch,
                  `Mobile control missing bright focus-visible ring color in ${relPath}: ${branch}`,
                ).toMatch(mobileRingColorRe);
                if (/\bbtn-accent\b/.test(branch)) {
                  totalBtnAccentControls += 1;
                  expect(
                    branch,
                    `.btn-accent CTA missing focus-visible:ring-offset-1 in ${relPath}: ${branch}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-1(?=$|[\s"'`])/);
                  expect(
                    branch,
                    `.btn-accent CTA missing dark focus-visible:ring-offset-[#0...] color in ${relPath}: ${branch}`,
                  ).toMatch(/(?<![:\w-])focus-visible:ring-offset-\[#0[0-9a-fA-F]{5}\](?=$|[\s"'`])/);
                }
              }
            }
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
    expect(totalMobileControls).toBeGreaterThanOrEqual(85);
    expect(totalBtnAccentControls).toBeGreaterThanOrEqual(13);

    // Lock SongPrepSheet typographic −5, monochrome BPM fallback, inset steppers, and z-10 Direction buttons
    expect(prepSrc).toContain("−5");
    expect(prepSrc).not.toContain("text-[#38BDF8]");
    const prepButtons = extractMatchingJsxTags(prepSrc, /<button\b/g);
    const prepDecSpeed = prepButtons.find((t) => t.includes("Decrease scroll speed"));
    const prepIncSpeed = prepButtons.find((t) => t.includes("Increase scroll speed"));
    const prepDecSync = prepButtons.find((t) => t.includes("Decrease audio sync"));
    const prepIncSync = prepButtons.find((t) => t.includes("Increase audio sync"));
    const prepDirBtn = prepButtons.find((t) => t.includes("handleDirectionChange"));
    expect(prepDecSpeed).toContain("rounded-l-xl");
    expect(prepDecSpeed).toContain("focus-visible:ring-inset");
    expect(prepIncSpeed).toContain("rounded-r-xl");
    expect(prepIncSpeed).toContain("focus-visible:ring-inset");
    expect(prepDecSync).toContain("rounded-l-xl");
    expect(prepDecSync).toContain("focus-visible:ring-inset");
    expect(prepIncSync).toContain("rounded-r-xl");
    expect(prepIncSync).toContain("focus-visible:ring-inset");
    expect(prepDirBtn, "Missing SongPrepSheet Direction toggle button").toBeDefined();
    expect(prepDirBtn).toContain("focus-visible:z-10");

    // Lock LibraryScreen monochrome icons/hover, z-10 filter pills & row Play, search input focus border, and AAA PlayResultsView holdNgCount
    const libSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "LibraryScreen.tsx"), "utf-8"),
    );
    expect(libSrc).not.toContain("text-[#38BDF8]");
    expect(libSrc).not.toContain("hover:border-[#38BDF8]");
    const libButtons = extractMatchingJsxTags(libSrc, /<button\b/g);
    const libFilterBtn = libButtons.find((t) => t.includes("setFilter("));
    expect(libFilterBtn, "Missing LibraryScreen filter button").toBeDefined();
    expect(libFilterBtn).toContain("focus-visible:z-10");
    const libPlayBtn = libButtons.find((t) => t.includes("Play ${song.title}"));
    expect(libPlayBtn, "Missing LibraryScreen row Play button").toBeDefined();
    expect(libPlayBtn).toContain("focus-visible:z-10");
    const libMoreBtn = libButtons.find((t) =>
      t.includes("More options for ${song.title}"),
    );
    expect(libMoreBtn, "Missing LibraryScreen row More button").toBeDefined();
    expect(libPlayBtn).toContain("w-11 h-11");
    expect(libMoreBtn).toContain("w-11 h-11");
    expect(libMoreBtn).toContain("relative");
    expect(libMoreBtn).toContain("focus-visible:z-10");
    const libInputs = extractMatchingJsxTags(libSrc, /<input\b/g);
    expect(libSrc).toContain(
      "flex flex-wrap items-center gap-x-1 min-[360px]:gap-x-1.5 gap-y-1 pt-0.5 min-w-0",
    );
    expect(libSrc).toContain("whitespace-nowrap shrink-0");
    expect(libSrc).toContain("Clear search");
    expect(libSrc).not.toContain("Clear Search");
    expect(libInputs.length).toBe(1);
    expect(libInputs[0]).toContain("focus:border-[#38BDF8] focus:outline-none");

    expect(resultsSrc).toContain("text-[#FF8FA3]");
    expect(resultsSrc).not.toMatch(/<span[^>]*text-\[#FF6B84\][^>]*>\s*\{summary\.holdNgCount\}/);
    // Lock PlayResultsView landscape height compaction across header, scroll container, and both Autoplay + Play stacks
    expect(resultsSrc).toContain(
      "[@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.25rem)] [@media(max-height:500px)]:pb-1.5",
    );
    expect(resultsSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)]",
    );
    const resultsCompactStacks = resultsSrc.match(
      /\[@media\(max-height:500px\)\]:py-1\.5 \[@media\(max-height:500px\)\]:space-y-3/g,
    );
    expect(resultsCompactStacks).toHaveLength(2);

    // Lock Wave 28B narrow-320px & compact-height layout guards on SettingsScreen & PlayAlongScreen
    expect(settingsSrc.match(/w-\[164px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(2);
    expect(settingsSrc.match(/\[@media\(max-height:600px\)\]:py-2\.5/g)).toHaveLength(4);
    const settingsBtns = extractMatchingJsxTags(settingsSrc, /<button\b/g);
    const clearCacheBtn = settingsBtns.find((t) => t.includes("onClearCache"));
    expect(clearCacheBtn, "Missing SettingsScreen Clear Cache button").toBeDefined();
    expect(clearCacheBtn).toContain("shrink-0");
    expect(playPauseSrc.match(/w-\[156px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(3);
    expect(playPauseSrc).toContain("w-full min-[360px]:w-[180px] shrink-0");
    expect(playPauseSrc).toContain("[@media(max-height:500px)]:space-y-2");
    const playSteppers = extractMatchingJsxTags(playPauseSrc, /<DifficultyStepper\b/g);
    expect(playSteppers).toHaveLength(1);
    expect(playSteppers[0]).toContain('className="w-full"');

    // Lock Wave 32B <360px compact LibraryScreen song rows (frees +38px title width & keeps 44x44 actions)
    expect(libSrc).toContain(
      "gap-1 min-[360px]:gap-2 pr-1 pl-2 py-2 min-[360px]:pr-1.5 min-[360px]:pl-2.5 min-[360px]:py-2.5",
    );
    expect(libSrc).toContain("gap-2 min-[360px]:gap-3");
    expect(libSrc).toContain("w-12 h-12 min-[360px]:w-16 min-[360px]:h-16");
    expect(libSrc).toContain("space-y-0.5 min-[360px]:space-y-1");
    expect(libSrc).toContain("text-[14px] min-[360px]:text-[15px]");
    expect(libSrc).toContain("px-1 min-[360px]:px-1.5");
    expect(libSrc).toContain("gap-0 min-[360px]:gap-0.5");
    expect(libSrc).toContain(
      "px-3 min-[360px]:px-4 pt-2.5 min-[360px]:pt-3 pb-6 max-w-lg mx-auto space-y-3 min-[360px]:space-y-4",
    );

    // Lock Wave 34B <360px zero-crowd layout guards & aria-live parity on SongPrepSheet, PlayAlongScreen, SongEditSheet & AudioSyncModal
    const prepNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    expect(prepNarrowSrc.match(/w-\[156px\] min-\[360px\]:w-\[180px\]/g)).toHaveLength(3);
    expect(prepNarrowSrc).toContain("p-3.5 min-[360px]:p-4");
    expect(prepNarrowSrc).toContain("grid-cols-[1fr_auto_1fr]");
    expect(prepNarrowSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSpeed\(scrollSpeed\)\}/);
    expect(prepNarrowSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(audioOffsetMs\)\}/);
    // Options summary button must not override its visible summary text with aria-label="Options"
    const prepOptionsBtn = extractMatchingJsxTags(prepNarrowSrc, /<button\b/g).find((t) =>
      t.includes("setOptionsOpen(true)"),
    );
    expect(prepOptionsBtn, "Missing SongPrepSheet Options trigger button").toBeDefined();
    expect(prepOptionsBtn).not.toContain('aria-label="Options"');

    // Sibling PlayPauseOverlay Options steppers also announce live value changes
    expect(playPauseSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSpeed\(scrollSpeed\)\}/);
    expect(playPauseSrc).toMatch(/aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(audioOffsetMs\)\}/);

    const editNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongEditSheet.tsx"), "utf-8"),
    );
    expect(editNarrowSrc.match(/min-w-\[140px\] flex-1/g)).toHaveLength(2);
    expect(editNarrowSrc.match(/flex items-center gap-2 shrink-0 ml-auto/g)).toHaveLength(2);

    const syncNarrowSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioSyncModal.tsx"), "utf-8"),
    );
    expect(syncNarrowSrc).toContain("p-3.5 min-[360px]:p-4");
    expect(syncNarrowSrc).toContain("grid-cols-[1fr_auto_1fr]");
    expect(syncNarrowSrc).toContain("w-[164px] min-[360px]:w-[180px]");

    // Lock Wave 36B: full-screen overlays covering BottomNav use uniform +1rem bottom
    // breathing room (matching AudioSyncModal) instead of BottomNav's tighter pb-safe-nav (+0.5rem),
    // and PlayResultsView scales hero metrics + spans Holds/Notes Hit full-width to prevent 320px/360px label crushes
    expect(prepNarrowSrc).not.toContain("pb-safe-nav");
    expect(
      prepNarrowSrc.match(/pb-\[calc\(var\(--sc-safe-bottom\)\+1rem\)\]/g),
    ).toHaveLength(2);
    expect(prepNarrowSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)]",
    );
    expect(prepNarrowSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)]",
    );
    expect(playScreenSrc).not.toContain("pb-safe-nav");
    expect(playPauseSrc).not.toContain("pb-safe-nav");
    expect(playPauseSrc).toContain("pb-[calc(var(--sc-safe-bottom)+1rem)]");
    expect(playPauseSrc).toContain(
      "[@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)]",
    );
    expect(resultsSrc).not.toContain("pb-safe-nav");
    expect(resultsSrc).toContain("pb-[calc(var(--sc-safe-bottom)+1rem)]");
    expect(resultsSrc.match(/text-\[24px\] min-\[360px\]:text-\[28px\]/g)).toHaveLength(2);
    expect(resultsSrc).toContain("gap-x-3 min-[360px]:gap-x-5");
    expect(resultsSrc).toContain("text-[13px] min-[360px]:text-[14px]");
    expect(resultsSrc).toContain(
      'col-span-2 pt-2 mt-0.5 border-t border-white/[0.06] flex items-center justify-between',
    );

    // Lock Wave 38A: GenerateScreen form Enter-submit + non-contradictory Play/Pause label + live status,
    // and SettingsScreen AudioSync preload + live offset readout + disabled cursor parity
    const genFormMatch = genSrc.match(/<form\b[\s\S]*?<\/form>/);
    expect(genFormMatch, "Missing GenerateScreen selected-audio <form>").not.toBeNull();
    const genFormBlock = genFormMatch![0];
    const genFormTags = extractAllJsxOpeningTags(genSrc).filter((t) =>
      /^<form\b/.test(t),
    );
    expect(genFormTags).toHaveLength(1);
    expect(genFormTags[0]).toContain("noValidate");
    expect(genFormTags[0]).toMatch(
      /onSubmit=\{\(e\) => \{\s*e\.preventDefault\(\);\s*if \(customTitle\.trim\(\)\.length === 0\) return;\s*stopPreviewNow\(\);\s*onStartGenerate\(\);\s*\}\}/,
    );
    expect(genFormBlock).toContain("<AudioPreviewCard");
    expect(genFormBlock).toContain("id={titleInputId}");
    expect(genFormBlock).toContain("id={artistInputId}");
    expect(genFormBlock).toMatch(/<button[^>]*type="submit"[^>]*>\s*Generate Chart\s*<\/button>/);

    const genBtnTags = extractAllJsxOpeningTags(genCombinedSrc).filter((t) =>
      /^<button\b/.test(t),
    );
    const genSubmitBtns = genBtnTags.filter((t) => t.includes('type="submit"'));
    expect(genSubmitBtns).toHaveLength(1);
    for (const nonSubmitBtn of genBtnTags.filter((t) => !t.includes('type="submit"'))) {
      expect(
        nonSubmitBtn,
        `Non-submit GenerateScreen button missing explicit type="button": ${nonSubmitBtn.slice(0, 120)}`,
      ).toContain('type="button"');
    }
    for (const disabledBtn of genBtnTags.filter((t) => /\bdisabled(?==|\s|>|$)/.test(t))) {
      expect(
        disabledBtn,
        `Disabled GenerateScreen button missing disabled:cursor-not-allowed: ${disabledBtn.slice(0, 120)}`,
      ).toContain("disabled:cursor-not-allowed");
    }
    const genRangeInputs = extractAllJsxOpeningTags(genCombinedSrc).filter(
      (t) => /^<input\b/.test(t) && t.includes('type="range"'),
    );
    expect(genRangeInputs.length).toBeGreaterThanOrEqual(1);
    for (const genRangeInput of genRangeInputs) {
      expect(genRangeInput).toContain("disabled:cursor-not-allowed");
    }

    const genPlayBtn = genBtnTags.find((t) =>
      t.includes('previewActive ? "Pause audio preview" : "Play audio preview"'),
    );
    expect(genPlayBtn, "Missing AudioPreviewCard preview Play/Pause button").toBeDefined();
    expect(genPlayBtn).not.toContain("aria-pressed");
    expect(audioPreviewSrc).toMatch(
      /<div[^>]*title=\{filename\}[^>]*truncate[^>]*>\s*\{filename\}\s*<\/div>/,
    );
    expect(genSrc).toMatch(
      /<div[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>(?:(?!<\/div>)[\s\S])*?Chart ready to resume/,
    );
    expect(audioPreviewSrc).toMatch(
      /<p[^>]*role="status"[^>]*aria-live="polite"[^>]*aria-atomic="true"[^>]*>\s*\{previewError\}\s*<\/p>/,
    );

    expect(settingsSrc).toMatch(
      /const preloadAudioSync = \(\) => \{\s*if \(onOpenAudioSync\) return;\s*void lazyAudioSyncModal\.load\(\)\.catch\(\(\) => \{\}\);\s*\};/,
    );
    const settingsBtnTags = extractAllJsxOpeningTags(settingsSrc).filter((t) =>
      /^<button\b/.test(t),
    );
    const calibrateBtn = settingsBtnTags.find(
      (t) => t.includes("onOpenAudioSync") && t.includes("setCalibratorOpen"),
    );
    expect(calibrateBtn, "Missing SettingsScreen Calibrate button").toBeDefined();
    expect(calibrateBtn).toContain("onMouseEnter={preloadAudioSync}");
    expect(calibrateBtn).toContain("onFocus={preloadAudioSync}");
    expect(calibrateBtn).toContain("onTouchStart={preloadAudioSync}");
    expect(settingsSrc).toMatch(
      /aria-live="polite"[^>]*>\s*\{formatSignedOffsetMs\(settings\.audioOffsetMs\)\}/,
    );
    for (const label of ["Decrease scroll speed", "Increase scroll speed"]) {
      const btn = settingsBtnTags.find((t) => t.includes(`aria-label="${label}"`));
      expect(btn, `Missing SettingsScreen ${label} button`).toBeDefined();
      expect(btn).toContain("disabled:cursor-not-allowed");
    }
    const settingsClearCacheBtn = settingsBtnTags.find((t) =>
      t.includes("disabled={clearingCache}"),
    );
    expect(settingsClearCacheBtn, "Missing SettingsScreen Clear Cache button").toBeDefined();
    expect(settingsClearCacheBtn).toContain("disabled:cursor-not-allowed");

    // Lock Wave 42B Mobile App reliability & iOS audio-session parity via TypeScript AST:
    // configurePlaybackAudioSession in Play launch/start/resume, persistent live-region toast
    // outside inert containers, fresh storageBytes after clearCache, and guarded catch handlers
    const appRaw = fs.readFileSync(path.join(MOBILE_SRC, "App.tsx"), "utf-8");
    const appSf = ts.createSourceFile("App.tsx", appRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    const playRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "screens", "PlayAlongScreen.tsx"),
      "utf-8",
    );
    const playSf = ts.createSourceFile(
      "PlayAlongScreen.tsx",
      playRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const extractUseCallbackBody = (sf: ts.SourceFile, varName: string): ts.Block => {
      let found: ts.Block | null = null;
      const walk = (node: ts.Node): void => {
        if (found) return;
        if (
          ts.isVariableDeclaration(node) &&
          ts.isIdentifier(node.name) &&
          node.name.text === varName &&
          node.initializer &&
          ts.isCallExpression(node.initializer) &&
          ts.isIdentifier(node.initializer.expression) &&
          node.initializer.expression.text === "useCallback" &&
          node.initializer.arguments.length >= 1
        ) {
          const cb = node.initializer.arguments[0];
          if (ts.isArrowFunction(cb) && ts.isBlock(cb.body)) {
            found = cb.body;
            return;
          }
        }
        ts.forEachChild(node, walk);
      };
      walk(sf);
      expect(found, `Missing useCallback(${varName})`).not.toBeNull();
      return found!;
    };
    const hasCallTo = (root: ts.Node, calleeName: string): boolean => {
      let hit = false;
      const walk = (node: ts.Node): void => {
        if (hit) return;
        if (
          ts.isCallExpression(node) &&
          ts.isIdentifier(node.expression) &&
          node.expression.text === calleeName
        ) {
          hit = true;
          return;
        }
        ts.forEachChild(node, walk);
      };
      walk(root);
      return hit;
    };
    const findTryCatchBlock = (root: ts.Node): ts.TryStatement | null => {
      let hit: ts.TryStatement | null = null;
      const walk = (node: ts.Node): void => {
        if (hit) return;
        if (ts.isTryStatement(node) && node.catchClause) {
          hit = node;
          return;
        }
        ts.forEachChild(node, walk);
      };
      walk(root);
      return hit;
    };

    expect(
      hasCallTo(extractUseCallbackBody(appSf, "handleLaunchPlay"), "configurePlaybackAudioSession"),
    ).toBe(true);
    expect(
      hasCallTo(extractUseCallbackBody(playSf, "startPlaybackRun"), "configurePlaybackAudioSession"),
    ).toBe(true);
    expect(
      hasCallTo(extractUseCallbackBody(playSf, "handleResume"), "configurePlaybackAudioSession"),
    ).toBe(true);

    // Every storage & settings mutation handler catches errors via showToast(toFriendlyMobileError(...))
    const genHookRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "hooks", "useMobileGeneration.ts"),
      "utf-8",
    );
    const genHookSf = ts.createSourceFile(
      "useMobileGeneration.ts",
      genHookRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    const libHookRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "hooks", "useMobileLibrary.ts"),
      "utf-8",
    );
    const libHookSf = ts.createSourceFile(
      "useMobileLibrary.ts",
      libHookRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    for (const [sf, handlerName] of [
      [genHookSf, "handleDiscardPending"],
      [libHookSf, "handleResetScores"],
      [libHookSf, "handleDeleteSong"],
      [libHookSf, "handleClearCache"],
      [libHookSf, "handleChangeOffset"],
      [libHookSf, "handleToggleHaptics"],
      [libHookSf, "handleChangeScrollDirection"],
      [libHookSf, "handleChangeScrollSpeed"],
    ] as const) {
      const body = extractUseCallbackBody(sf, handlerName);
      const tryStmt = findTryCatchBlock(body);
      expect(tryStmt, `${handlerName} missing try/catch`).not.toBeNull();
      expect(
        hasCallTo(tryStmt!.catchClause!, "toFriendlyMobileError"),
        `${handlerName} catch missing toFriendlyMobileError`,
      ).toBe(true);
      expect(
        hasCallTo(tryStmt!.catchClause!, "showToast"),
        `${handlerName} catch missing showToast`,
      ).toBe(true);
    }
    expect(appRaw).not.toContain('sharedAudioRef.current.src = ""');
    expect(appRaw).toContain('sharedAudioRef.current.removeAttribute("src")');
    expect(appRaw).toContain("sharedAudioRef.current.load()");
    const clearCacheBody = extractUseCallbackBody(libHookSf, "handleClearCache");
    const clearCacheTryText = findTryCatchBlock(clearCacheBody)!.tryBlock.getText(libHookSf);
    expect(clearCacheTryText).toContain("libraryStore.clearCache()");
    expect(clearCacheTryText).toMatch(/libraryStore\s*\.getStorageUsageBytes\(\)\s*\.catch\(\(\) => null\)/);
    expect(clearCacheTryText).toContain("setStorageBytes(nextBytes)");
    expect(clearCacheTryText).toContain('showToast("Cache cleared.")');

    // Persistent live-region toast: unconditionally mounted (not inside a conditional expression),
    // outside any inert ancestor, toggles visible styling vs "sr-only", and renders {toast ?? ""}.
    let toastNode: ts.JsxElement | null = null;
    const findToastNode = (node: ts.Node): void => {
      if (toastNode) return;
      if (ts.isJsxElement(node) && node.openingElement.tagName.getText(appSf) === "div") {
        const attrMap = new Map<string, string>();
        for (const prop of node.openingElement.attributes.properties) {
          if (ts.isJsxAttribute(prop) && prop.initializer) {
            attrMap.set(prop.name.getText(appSf), prop.initializer.getText(appSf));
          }
        }
        if (
          attrMap.get("role") === '"status"' &&
          attrMap.get("aria-live") === '"polite"' &&
          attrMap.get("aria-atomic") === '"true"'
        ) {
          toastNode = node;
          return;
        }
      }
      ts.forEachChild(node, findToastNode);
    };
    findToastNode(appSf);
    expect(toastNode, "Missing persistent aria-live toast <div> in App.tsx").not.toBeNull();
    let ancestor: ts.Node | undefined = toastNode!.parent;
    while (ancestor) {
      expect(
        ts.isBinaryExpression(ancestor) || ts.isConditionalExpression(ancestor),
        "Toast live region must be unconditionally mounted (not conditionally rendered)",
      ).toBe(false);
      if (ts.isJsxElement(ancestor)) {
        const hasInert = ancestor.openingElement.attributes.properties.some(
          (p) => ts.isJsxAttribute(p) && p.name.getText(appSf) === "inert",
        );
        expect(
          hasInert,
          "Toast live region must sit outside inert overlay/background wrappers",
        ).toBe(false);
      }
      ancestor = ancestor.parent;
    }
    const toastClsAttr = toastNode!.openingElement.attributes.properties.find(
      (p): p is ts.JsxAttribute => ts.isJsxAttribute(p) && p.name.getText(appSf) === "className",
    );
    expect(toastClsAttr?.initializer && ts.isJsxExpression(toastClsAttr.initializer)).toBe(true);
    const toastClsExpr = (toastClsAttr!.initializer as ts.JsxExpression).expression!;
    expect(ts.isConditionalExpression(toastClsExpr)).toBe(true);
    const toastCond = toastClsExpr as ts.ConditionalExpression;
    expect(toastCond.condition.getText(appSf)).toBe("toast");
    expect(ts.isStringLiteral(toastCond.whenTrue) && toastCond.whenTrue.text.includes("sc-toast-offset")).toBe(true);
    expect(ts.isStringLiteral(toastCond.whenFalse) && toastCond.whenFalse.text === "sr-only").toBe(true);
    const toastChildExprs = toastNode!.children.filter(ts.isJsxExpression);
    expect(toastChildExprs.some((c) => c.expression?.getText(appSf) === 'toast ?? ""')).toBe(true);

    // Lock Wave 44A via TypeScript AST: BottomNav sr-only pending indicator (zero aria-label on <span>),
    // inactive-only hover/focus/touch tab chunk preloading wired in App.tsx, and OverlayLoadingFallback
    // aria-busy + 2000ms delayed Cancel keyed on boolean hasCancel (immune to parent re-render churn)
    const navRaw = fs.readFileSync(path.join(MOBILE_SRC, "components", "BottomNav.tsx"), "utf-8");
    const navSf = ts.createSourceFile("BottomNav.tsx", navRaw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
    let navSpanHasAriaLabel = false;
    let navPreloadGuarded = false;
    let navBtnHasPreloadHandlers = false;
    const walkNav = (node: ts.Node): void => {
      if (ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) {
        const tag = node.tagName.getText(navSf);
        if (tag === "span") {
          for (const p of node.attributes.properties) {
            if (ts.isJsxAttribute(p) && p.name.getText(navSf) === "aria-label") {
              navSpanHasAriaLabel = true;
            }
          }
        }
        if (tag === "button") {
          const attrs = new Map<string, string>();
          for (const p of node.attributes.properties) {
            if (ts.isJsxAttribute(p) && p.initializer) {
              attrs.set(p.name.getText(navSf), p.initializer.getText(navSf));
            }
          }
          if (
            attrs.get("onMouseEnter") === "{preload}" &&
            attrs.get("onFocus") === "{preload}" &&
            attrs.get("onTouchStart") === "{preload}"
          ) {
            navBtnHasPreloadHandlers = true;
          }
        }
      }
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "preload" &&
        node.initializer &&
        ts.isConditionalExpression(node.initializer)
      ) {
        const condText = node.initializer.condition.getText(navSf).replace(/\s+/g, " ");
        if (condText === "!active && onPreloadTab") {
          navPreloadGuarded = true;
        }
      }
      ts.forEachChild(node, walkNav);
    };
    walkNav(navSf);
    expect(navSpanHasAriaLabel, "BottomNav must not put aria-label on a generic <span>").toBe(false);
    expect(navPreloadGuarded, "BottomNav preload must be guarded by !active && onPreloadTab").toBe(true);
    expect(navBtnHasPreloadHandlers, "BottomNav tab button missing preload mouse/focus/touch handlers").toBe(true);

    // App.tsx <BottomNav onPreloadTab={...} /> must warm lazyGenerateScreen & lazySettingsScreen per tab
    let appPreloadBody: ts.Node | null = null;
    const findAppBottomNav = (node: ts.Node): void => {
      if (appPreloadBody) return;
      if (
        (ts.isJsxSelfClosingElement(node) || ts.isJsxOpeningElement(node)) &&
        node.tagName.getText(appSf) === "BottomNav"
      ) {
        for (const p of node.attributes.properties) {
          if (
            ts.isJsxAttribute(p) &&
            p.name.getText(appSf) === "onPreloadTab" &&
            p.initializer &&
            ts.isJsxExpression(p.initializer) &&
            p.initializer.expression
          ) {
            appPreloadBody = p.initializer.expression;
            return;
          }
        }
      }
      ts.forEachChild(node, findAppBottomNav);
    };
    findAppBottomNav(appSf);
    expect(appPreloadBody, "Missing onPreloadTab prop on <BottomNav /> in App.tsx").not.toBeNull();
    const appPreloadText = appPreloadBody!.getText(appSf);
    expect(appPreloadText).toMatch(/tab === "generate"[\s\S]*?lazyGenerateScreen\.load\(\)\.catch\(\(\) => \{\}\)/);
    expect(appPreloadText).toMatch(/tab === "settings"[\s\S]*?lazySettingsScreen\.load\(\)\.catch\(\(\) => \{\}\)/);

    // ChunkErrorBoundary.tsx OverlayLoadingFallback AST locks:
    const boundaryRaw = fs.readFileSync(
      path.join(MOBILE_SRC, "components", "ChunkErrorBoundary.tsx"),
      "utf-8",
    );
    const boundarySf = ts.createSourceFile(
      "ChunkErrorBoundary.tsx",
      boundaryRaw,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    let delayVal = "";
    let overlayFn: ts.FunctionDeclaration | null = null;
    const walkBoundaryTop = (node: ts.Node): void => {
      if (
        ts.isVariableDeclaration(node) &&
        ts.isIdentifier(node.name) &&
        node.name.text === "OVERLAY_CANCEL_DELAY_MS" &&
        node.initializer
      ) {
        delayVal = node.initializer.getText(boundarySf);
      }
      if (ts.isFunctionDeclaration(node) && node.name?.text === "OverlayLoadingFallback") {
        overlayFn = node;
      }
      ts.forEachChild(node, walkBoundaryTop);
    };
    walkBoundaryTop(boundarySf);
    expect(delayVal).toBe("2000");
    expect(overlayFn, "Missing OverlayLoadingFallback function").not.toBeNull();
    let overlayHasAtomicStatus = false;
    let overlayHasClearTimeout = false;
    let overlayDepsMatchHasCancel = false;
    let overlayHasCancelBtn = false;
    const walkOverlay = (node: ts.Node, inStatus: boolean): void => {
      let nextInStatus = inStatus;
      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const open = ts.isJsxElement(node) ? node.openingElement : node;
        const tag = open.tagName.getText(boundarySf);
        const attrs = new Map<string, string>();
        for (const p of open.attributes.properties) {
          if (ts.isJsxAttribute(p)) {
            attrs.set(
              p.name.getText(boundarySf),
              p.initializer ? p.initializer.getText(boundarySf) : "true",
            );
          }
        }
        expect(attrs.has("aria-busy"), "OverlayLoadingFallback must not suppress status via aria-busy").toBe(false);
        if (
          tag === "div" &&
          attrs.get("role") === '"status"' &&
          attrs.get("aria-live") === '"polite"' &&
          attrs.get("aria-atomic") === '"true"'
        ) {
          overlayHasAtomicStatus = true;
          nextInStatus = true;
        }
        if (
          tag === "button" &&
          attrs.get("type") === '"button"' &&
          attrs.get("onClick") === "{onCancel}" &&
          (attrs.get("className") ?? "").includes("min-h-[44px]") &&
          (attrs.get("className") ?? "").includes("focus-visible:ring-2")
        ) {
          expect(inStatus, "OverlayLoadingFallback Cancel button must sit outside role='status'").toBe(false);
          overlayHasCancelBtn = true;
        }
      }
      if (
        ts.isCallExpression(node) &&
        ts.isIdentifier(node.expression) &&
        node.expression.text === "useEffect" &&
        node.arguments.length === 2
      ) {
        const depsText = node.arguments[1].getText(boundarySf).replace(/\s+/g, " ");
        if (depsText === "[hasCancel, initialShowCancel]") {
          overlayDepsMatchHasCancel = true;
          if (node.arguments[0].getText(boundarySf).includes("clearTimeout")) {
            overlayHasClearTimeout = true;
          }
        }
      }
      ts.forEachChild(node, (c) => walkOverlay(c, nextInStatus));
    };
    walkOverlay(overlayFn!, false);
    expect(overlayHasAtomicStatus, "OverlayLoadingFallback missing atomic role='status'").toBe(true);
    expect(overlayDepsMatchHasCancel, "OverlayLoadingFallback timer must depend on [hasCancel, initialShowCancel]").toBe(true);
    expect(overlayHasClearTimeout, "OverlayLoadingFallback effect missing clearTimeout cleanup").toBe(true);
    expect(overlayHasCancelBtn, "OverlayLoadingFallback missing >=44px focus-visible Cancel button").toBe(true);
  });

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
    const parseScreen = (fileName: string) => {
      const raw = fs.readFileSync(path.join(MOBILE_SRC, "screens", fileName), "utf-8");
      const sf = ts.createSourceFile(
        fileName,
        raw,
        ts.ScriptTarget.Latest,
        true,
        ts.ScriptKind.TSX,
      );
      return { raw, sf };
    };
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

    // 1. Every disabled non-backdrop <button> across all 3 overlay screens must include exact token
    // disabled:cursor-not-allowed on EVERY className branch, with zero nested aria-live inside <button>
    // and aria-atomic="true" on every aria-live element.
    const minDisabledCounts: Record<string, number> = {
      "SongPrepSheet.tsx": 5,
      "PlayResultsView.tsx": 1,
      "SongEditSheet.tsx": 14,
    };
    for (const [fileName, minCount] of Object.entries(minDisabledCounts)) {
      const { sf } = parseScreen(fileName);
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
              `${fileName}: aria-live must not be nested inside <button>`,
            ).toBe(false);
            expect(
              attrs.get("aria-atomic"),
              `${fileName}: every aria-live region must set aria-atomic="true"`,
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
                  `${fileName} disabled button branch missing disabled:cursor-not-allowed: ${b}`,
                ).toBe(true);
                expect(
                  b,
                  `${fileName} disabled button overrides cursor-not-allowed: ${b}`,
                ).not.toMatch(/\bdisabled:cursor-(?!not-allowed\b)\S+/);
              }
            }
          }
        }
        ts.forEachChild(node, (child) => walkControls(child, nextInsideButton));
      };
      walkControls(sf, false);
      expect(disabledBtnCount, `${fileName} disabled button count`).toBeGreaterThanOrEqual(minCount);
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

    // 4. SongEditSheet: useId() timingPanelId, aria-busy on Cover/Save/Export, active-only gated Timing panel,
    // scoped timing stepper labels, sr-only atomic live timing readout outside <button>, and AAA #FF8FA3 on all 3 delete elements (case-insensitive #ff6b84 ban)
    {
      const { raw, sf } = parseScreen("SongEditSheet.tsx");
      expect(raw).not.toMatch(/#ff6b84/i);
      expect(raw).not.toMatch(/(?:id|htmlFor)="sc-/);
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
      let timingBtnCount = 0;
      let timingPanelCount = 0;
      let timingGroupCount = 0;
      let liveOffsetCount = 0;
      const scopedTimingLabels = new Set<string>();
      let deletePromptAaa = false;
      let deleteConfirmAaa = false;
      let deleteActionAaa = false;
      const walkEdit = (node: ts.Node, inTimingGroup: boolean): void => {
        let nextInTimingGroup = inTimingGroup;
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
          if (tag === "button" && attrs.get("aria-expanded") === "{timingOpen}") {
            timingBtnCount += 1;
            expect(attrs.get("aria-controls")).toBe("{timingOpen ? timingPanelId : undefined}");
          }
          if (tag === "div" && attrs.get("id") === "{timingPanelId}") {
            timingPanelCount += 1;
            expect(hasConditionalParent(node, sf, "timingOpen")).toBe(true);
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
            node.getText(sf).includes("{formatSignedOffsetMs(effectiveOffsetMs)}")
          ) {
            liveOffsetCount += 1;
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
        ts.forEachChild(node, (c) => walkEdit(c, nextInTimingGroup));
      };
      walkEdit(sf, false);
      expect(foundFormId).toBe(true);
      expect(foundTitleLabel).toBe(true);
      expect(foundTitleInput).toBe(true);
      expect(foundArtistLabel).toBe(true);
      expect(foundArtistInput).toBe(true);
      expect(foundCoverBusy).toBe(true);
      expect(foundSaveBusy).toBe(true);
      expect(foundExportBusy).toBe(true);
      expect(timingBtnCount).toBe(1);
      expect(timingPanelCount).toBe(1);
      expect(timingGroupCount).toBe(1);
      expect(liveOffsetCount).toBe(1);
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
