import fs from "node:fs";
import path from "node:path";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import { BottomNav } from "../src/components/BottomNav";
import { createRetryableLazy } from "../src/components/ChunkErrorBoundary";
import { LibraryScreen } from "../src/screens/LibraryScreen";
import {
  MOBILE_SRC,
  STARTER_SONG,
  USER_SONG,
  collectSourceFiles,
  extractMatchingJsxTags,
  stripComments,
} from "./_hygieneHelpers";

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
    // Mutually exclusive height bands prevent Tailwind v4 lexicographic @media sort from letting 600px override 450px
    expect(settingsSrc).not.toContain("[@media(max-height:600px)]:");
    expect(settingsSrc).toContain("[@media(min-height:451px)_and_(max-height:600px)]:py-2.5");
    expect(settingsSrc).toContain("[@media(max-height:450px)]:py-2");
    expect(settingsSrc).not.toMatch(/\blazy\s*\(/);
    // Clear Cache must stay neutral obsidian (storageBytes tracks saved songs, not cache)
    expect(settingsSrc).not.toContain("#FF3B5C");

    const prepSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    expect(prepSrc).not.toContain("[@media(max-height:600px)]:");
    expect(prepSrc).toContain(
      "w-32 h-32 [@media(min-height:501px)_and_(max-height:600px)]:w-24 [@media(min-height:501px)_and_(max-height:600px)]:h-24 [@media(max-height:500px)]:w-16 [@media(max-height:500px)]:h-16",
    );
    expect(prepSrc).toContain("[@media(max-height:500px)_and_(min-width:420px)]:flex-row");
    expect(prepSrc).toContain("[@media(max-height:500px)]:line-clamp-2");
    expect(prepSrc).toContain("[@media(max-height:500px)]:space-y-1.5");
    const prepButtons = extractMatchingJsxTags(prepSrc, /<button\b/g);
    const prepDoneBtn = prepButtons.find((t) => t.includes("setOptionsOpen(false)") && t.includes("btn-accent"));
    expect(prepDoneBtn, "Missing SongPrepSheet Options Done button").toBeDefined();
    expect(prepDoneBtn).toContain("[@media(max-height:500px)]:h-11");
    for (const label of ["Decrease audio sync", "Increase audio sync"]) {
      const btn = prepButtons.find((t) => t.includes(`aria-label="${label}"`));
      expect(btn, `Missing SongPrepSheet button "${label}"`).toBeDefined();
      expect(btn).toContain("text-[14px]");
    }
    // Every visible middot in SongPrepSheet must be wrapped in aria-hidden="true"
    expect(prepSrc.replace(/<span aria-hidden="true">·<\/span>/g, "")).not.toContain("·");
    expect(prepSrc).not.toContain("line-clamp-1");

    const genSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "GenerateScreen.tsx"), "utf-8"),
    );
    const audioPreviewSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "AudioPreviewCard.tsx"), "utf-8"),
    );
    const genCombinedSrc = `${genSrc}\n${audioPreviewSrc}`;
    expect(genSrc).toContain("AUDIO_FORMAT_PILLS");
    expect(genSrc).toContain("[@media(max-height:500px)]:pt-2 [@media(max-height:500px)]:pb-2.5");
    expect(genSrc).toContain("[@media(max-height:500px)]:gap-2");
    expect(genSrc).toContain("[@media(max-height:500px)]:space-y-2 ");
    expect(genSrc).toContain("[@media(max-height:500px)]:pt-0");
    expect(genSrc).toContain("[@media(max-height:500px)]:text-[18px]");
    expect(genSrc).toContain("[@media(max-height:500px)]:p-3 space-y-4 [@media(max-height:500px)]:space-y-2.5");
    expect(genSrc).toContain("[@media(max-height:500px)]:space-y-2.5 text-center py-3 [@media(max-height:500px)]:py-0.5");
    expect(genSrc).toContain("[@media(max-height:500px)]:w-9 [@media(max-height:500px)]:h-9 [@media(max-height:500px)]:rounded-xl");
    expect(genSrc).toContain("[@media(max-height:500px)]:space-y-1.5");
    expect(genSrc).toContain("[@media(max-height:500px)]:min-h-[44px]");
    expect(
      extractMatchingJsxTags(genSrc, /<ul\b/g).some((t) =>
        t.includes('aria-label="Supported audio formats"'),
      ),
    ).toBe(true);
    expect(genCombinedSrc).not.toContain("<dl");

    // Lock Wave 71B/72B: Android PlayIntegrityPlugin uses application context, catches sync RuntimeException,
    // guards null tokenTask, null-checks response, and rejects on Task cancellation so JS Promises never hang.
    const playIntegrityJava = stripComments(
      fs.readFileSync(
        path.join(
          MOBILE_SRC,
          "..",
          "android",
          "app",
          "src",
          "main",
          "java",
          "net",
          "stepcov",
          "app",
          "PlayIntegrityPlugin.java",
        ),
        "utf-8",
      ),
    );
    expect(playIntegrityJava).toContain("context.getApplicationContext()");
    expect(playIntegrityJava).toContain("appContext != null ? appContext : context");
    expect(playIntegrityJava).toContain("IntegrityManagerFactory.create(integrityContext)");
    expect(playIntegrityJava).toContain("integrityContext.getString(");
    expect(playIntegrityJava).toMatch(
      /catch\s*\(RuntimeException\s+error\)\s*\{[^}]*call\.reject\(message,\s*error\);[^}]*return;/,
    );
    expect(playIntegrityJava).toMatch(
      /if\s*\(tokenTask\s*==\s*null\)\s*\{[^}]*call\.reject\([^}]*return;/,
    );
    expect(playIntegrityJava).toContain("response != null ? response.token() : null");
    expect(playIntegrityJava).toMatch(
      /tokenTask\.addOnCanceledListener\(\(\)\s*->[^;]*call\.reject\(/,
    );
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

    // Lock AudioSyncModal matched corner radii & 14px stepper parity directly on the −5 / +5 buttons
    const decSyncBtn = audioSyncButtons.find((t) => t.includes("Decrease audio sync"));
    const incSyncBtn = audioSyncButtons.find((t) => t.includes("Increase audio sync"));
    expect(decSyncBtn, "Missing Decrease audio sync button").toBeDefined();
    expect(incSyncBtn, "Missing Increase audio sync button").toBeDefined();
    expect(decSyncBtn).toContain("rounded-l-xl");
    expect(decSyncBtn).toContain("text-[14px]");
    expect(incSyncBtn).toContain("rounded-r-xl");
    expect(incSyncBtn).toContain("text-[14px]");
    const resetSyncBtn = audioSyncButtons.find((t) => t.includes('aria-label="Reset audio sync"'));
    expect(resetSyncBtn, "Missing Reset audio sync button").toBeDefined();
    expect(resetSyncBtn).toContain("disabled:opacity-50");
    expect(resetSyncBtn).toContain("text-[#E2E8F0]");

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

    // Lock SongEditSheet (+ extracted SongTimingPanel) WCAG AA destructive contrast, sole #2563EB Save CTA,
    // canonical #0C1019 surface, monochrome BPM fallback, landscape compaction, input focus polish, and focus-visible rings on all buttons
    const editSheetSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "screens", "SongEditSheet.tsx"), "utf-8"),
    );
    const timingPanelSrc = stripComments(
      fs.readFileSync(path.join(MOBILE_SRC, "components", "SongTimingPanel.tsx"), "utf-8"),
    );
    const editCombinedSrc = `${editSheetSrc}\n${timingPanelSrc}`;
    expect(editSheetSrc).not.toContain("pb-safe-nav");
    expect(editSheetSrc).toContain("var(--sc-safe-bottom)");
    expect(editSheetSrc).toContain("[@media(max-height:500px)]:py-1");
    expect(editSheetSrc).toContain('<span aria-hidden="true">·</span>');
    expect(editSheetSrc.replace(/<span aria-hidden="true">·<\/span>/g, "")).not.toContain("·");
    expect(editCombinedSrc).not.toMatch(/\bbg-\[#FF3B5C\](?!\/\d)/);
    expect(editCombinedSrc).not.toContain("bg-[#2563EB]");
    expect(editCombinedSrc).not.toContain("#101624");
    expect(editCombinedSrc).not.toContain("text-[#38BDF8]");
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
    const editSheetButtons = extractMatchingJsxTags(editCombinedSrc, /<button\b/g).filter(
      (tag) => !/\binset-0\b/.test(tag),
    );
    expect(editSheetButtons.length).toBeGreaterThanOrEqual(13);
    for (const tag of editSheetButtons) {
      expect(
        tag,
        `SongEditSheet/SongTimingPanel button missing focus-visible ring: ${tag.slice(0, 140)}`,
      ).toContain("focus-visible:ring-");
    }

    // Lock PlayAlongScreen & extracted PlayPauseOverlay typographic minus (−5), z-10 Direction focus rings,
    // disabled:cursor-not-allowed on all 4 Options steppers, centered grid-cols-[1fr_auto_1fr] header,
    // semantic aria-labelledby dialog, and focus-visible rings on all buttons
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
      if (label.includes("audio sync")) {
        expect(btn).toContain("text-[14px]");
      }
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

  });
});
