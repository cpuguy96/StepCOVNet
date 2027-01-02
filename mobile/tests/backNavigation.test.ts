import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { shouldLibraryBackClearSearch } from "../src/screens/LibraryScreen";
import {
  resolvePlayAlongBackAction,
  type PauseView,
  type StagePhase,
} from "../src/screens/PlayAlongScreen";
import { resolveSongEditBackAction } from "../src/screens/SongEditSheet";
import {
  BACK_PRIORITY,
  bindBackNavigation,
  createBackNavigationController,
  defaultBackNavigationController,
  dispatchBackNavigation,
  installBackNavigationRoot,
  registerBackHandler,
  type NativeAppBackAdapter,
} from "../src/services/backNavigation";

function stripComments(source: string): string {
  return source
    .replace(/\{\/\*[\s\S]*?\*\/\}/g, "")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

function createFakeWindow() {
  const listeners = new Set<(e: KeyboardEvent) => void>();
  return {
    addEventListener(type: string, fn: EventListenerOrEventListenerObject) {
      if (type === "keydown" && typeof fn === "function") {
        listeners.add(fn as (e: KeyboardEvent) => void);
      }
    },
    removeEventListener(type: string, fn: EventListenerOrEventListenerObject) {
      if (type === "keydown" && typeof fn === "function") {
        listeners.delete(fn as (e: KeyboardEvent) => void);
      }
    },
    dispatchKeyDown(init: {
      code?: string;
      key?: string;
      repeat?: boolean;
      defaultPrevented?: boolean;
    }) {
      let prevented = Boolean(init.defaultPrevented);
      const event = {
        code: init.code ?? "",
        key: init.key ?? "",
        repeat: Boolean(init.repeat),
        get defaultPrevented() {
          return prevented;
        },
        preventDefault() {
          prevented = true;
        },
      } as unknown as KeyboardEvent;
      for (const fn of [...listeners]) {
        fn(event);
      }
      return { prevented };
    },
    listenerCount() {
      return listeners.size;
    },
  };
}

function createFakeNativeApp(opts?: {
  minimizeImpl?: (() => Promise<void>) | null;
  exitImpl?: (() => Promise<void>) | null;
  removeImpl?: () => Promise<void>;
  rejectAddListener?: Error;
  deferResolve?: boolean;
}) {
  let rawListener: (() => void) | null = null;
  let activeListener: (() => void) | null = null;
  let resolveHandle: ((handle: { remove: () => Promise<void> }) => void) | null =
    null;
  const removeSpy = vi.fn(
    opts?.removeImpl ??
      (async () => {
        activeListener = null;
      }),
  );
  const minimizeSpy =
    opts?.minimizeImpl === null
      ? undefined
      : vi.fn(opts?.minimizeImpl ?? (async () => undefined));
  const exitSpy =
    opts?.exitImpl === null
      ? undefined
      : vi.fn(opts?.exitImpl ?? (async () => undefined));

  const adapter: NativeAppBackAdapter = {
    addListener(_eventName, fn) {
      if (opts?.rejectAddListener) {
        return Promise.reject(opts.rejectAddListener);
      }
      rawListener = fn;
      activeListener = fn;
      if (opts?.deferResolve) {
        return new Promise((resolve) => {
          resolveHandle = resolve;
        });
      }
      return Promise.resolve({ remove: removeSpy });
    },
    ...(minimizeSpy ? { minimizeApp: minimizeSpy } : {}),
    ...(exitSpy ? { exitApp: exitSpy } : {}),
  };

  return {
    adapter,
    fireBack() {
      activeListener?.();
    },
    fireRawStaleBack() {
      rawListener?.();
    },
    resolvePendingListener() {
      resolveHandle?.({ remove: removeSpy });
    },
    removeSpy,
    minimizeSpy,
    exitSpy,
  };
}

afterEach(() => {
  defaultBackNavigationController.clear();
  vi.restoreAllMocks();
});

describe("mobile backNavigation controller & singleton exports", () => {
  it("dispatches strictly from highest priority to lowest and stops after first consumer", () => {
    const controller = createBackNavigationController();
    const calls: string[] = [];

    controller.register(BACK_PRIORITY.ROOT_TAB, () => {
      calls.push("root_tab");
      return true;
    });
    controller.register(BACK_PRIORITY.SONG_PREP, () => {
      calls.push("song_prep");
      return true;
    });
    controller.register(BACK_PRIORITY.EDIT_SHEET, () => {
      calls.push("edit_sheet");
      return true;
    });

    expect(controller.dispatch()).toBe(true);
    expect(calls).toEqual(["edit_sheet"]);
  });

  it("falls through when higher-priority handlers return false and breaks ties LIFO", () => {
    const controller = createBackNavigationController();
    const calls: string[] = [];

    controller.register(BACK_PRIORITY.MODAL, () => {
      calls.push("modal_first");
      return true;
    });
    controller.register(BACK_PRIORITY.MODAL, () => {
      calls.push("modal_second_passthrough");
      return false;
    });
    controller.register(BACK_PRIORITY.PLAY_STAGE, () => {
      calls.push("play_passthrough");
      return false;
    });

    expect(controller.dispatch()).toBe(true);
    expect(calls).toEqual([
      "play_passthrough",
      "modal_second_passthrough",
      "modal_first",
    ]);
  });

  it("supports idempotent unregistration, self-removal during dispatch, and clear()", () => {
    const controller = createBackNavigationController();
    const calls: string[] = [];

    const removeLower = controller.register(BACK_PRIORITY.SONG_PREP, () => {
      calls.push("prep");
      return true;
    });
    const removeTop = controller.register(BACK_PRIORITY.MODAL, () => {
      calls.push("modal");
      removeTop();
      return true;
    });

    expect(controller.size()).toBe(2);
    expect(controller.dispatch()).toBe(true);
    expect(calls).toEqual(["modal"]);
    expect(controller.size()).toBe(1);

    expect(controller.dispatch()).toBe(true);
    expect(calls).toEqual(["modal", "prep"]);

    removeLower();
    removeLower();
    expect(controller.size()).toBe(0);

    controller.register(BACK_PRIORITY.ROOT_TAB, () => true);
    expect(controller.size()).toBe(1);
    controller.clear();
    expect(controller.size()).toBe(0);
    expect(controller.dispatch()).toBe(false);
  });

  it("wires default singleton helpers (registerBackHandler, dispatchBackNavigation, installBackNavigationRoot)", () => {
    const hits: string[] = [];
    const remove = registerBackHandler(BACK_PRIORITY.SONG_PREP, () => {
      hits.push("singleton");
      return true;
    });
    expect(defaultBackNavigationController.size()).toBe(1);
    expect(dispatchBackNavigation()).toBe(true);
    expect(hits).toEqual(["singleton"]);
    remove();
    expect(dispatchBackNavigation()).toBe(false);

    // Non-native Node environment: installBackNavigationRoot binds/cleans up safely without throwing
    const uninstall = installBackNavigationRoot();
    uninstall();
    uninstall();
  });
});

describe("exported screen back-action resolvers", () => {
  it("resolves PlayAlongScreen back actions across all playback, countdown, pause, options, and results phases", () => {
    const activePhases: StagePhase[] = [
      "start-countdown",
      "leadin",
      "playing",
      "countdown",
    ];
    for (const phase of activePhases) {
      expect(resolvePlayAlongBackAction(phase, "pause")).toBe("pause");
      expect(resolvePlayAlongBackAction(phase, "options")).toBe("pause");
    }
    expect(resolvePlayAlongBackAction("paused", "options")).toBe("close-options");
    expect(resolvePlayAlongBackAction("paused", "pause")).toBe("resume");
    expect(resolvePlayAlongBackAction("results", "pause")).toBe("exit");
    expect(resolvePlayAlongBackAction("results", "options")).toBe("exit");
  });

  it("resolves SongEditSheet back actions: absorb while saving, cancel confirm prompts before closing", () => {
    expect(
      resolveSongEditBackAction({
        saving: true,
        confirmDelete: true,
        confirmReset: true,
      }),
    ).toBe("absorb");
    expect(
      resolveSongEditBackAction({
        saving: false,
        confirmDelete: true,
        confirmReset: false,
      }),
    ).toBe("cancel-delete");
    expect(
      resolveSongEditBackAction({
        saving: false,
        confirmDelete: false,
        confirmReset: true,
      }),
    ).toBe("cancel-reset");
    expect(
      resolveSongEditBackAction({
        saving: false,
        confirmDelete: false,
        confirmReset: false,
      }),
    ).toBe("close");
  });

  it("gates LibraryScreen search-clear strictly on visible search input and non-blank query", () => {
    expect(shouldLibraryBackClearSearch(false, "cyber")).toBe(false);
    expect(shouldLibraryBackClearSearch(true, "")).toBe(false);
    expect(shouldLibraryBackClearSearch(true, "   \t ")).toBe(false);
    expect(shouldLibraryBackClearSearch(true, "cyber")).toBe(true);
  });

  it("unwinds nested mobile layers using the real screen resolvers one swipe at a time", async () => {
    const controller = createBackNavigationController();
    const native = createFakeNativeApp();
    const cleanup = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: native.adapter,
      targetWindow: null,
    });

    let activeTab: "library" | "settings" = "settings";
    let libraryQuery = "moonlight";
    const showSearch = true;
    let prepOpen = true;
    let prepOptionsOpen = true;
    let editOpen = true;
    let editConfirmDelete = true;
    let playPhase: StagePhase | null = "start-countdown";
    let pauseView: PauseView = "pause";

    const unsubs = [
      controller.register(BACK_PRIORITY.ROOT_TAB, () => {
        if (activeTab === "library") return false;
        activeTab = "library";
        return true;
      }),
      controller.register(BACK_PRIORITY.TAB_SUBSTATE, () => {
        if (!shouldLibraryBackClearSearch(showSearch, libraryQuery)) return false;
        libraryQuery = "";
        return true;
      }),
      controller.register(BACK_PRIORITY.SONG_PREP, () => {
        if (!prepOpen) return false;
        prepOpen = false;
        return true;
      }),
      controller.register(BACK_PRIORITY.MODAL, () => {
        if (!prepOptionsOpen) return false;
        prepOptionsOpen = false;
        return true;
      }),
      controller.register(BACK_PRIORITY.EDIT_SHEET, () => {
        if (!editOpen) return false;
        const action = resolveSongEditBackAction({
          saving: false,
          confirmDelete: editConfirmDelete,
          confirmReset: false,
        });
        if (action === "cancel-delete") editConfirmDelete = false;
        else if (action === "close") editOpen = false;
        return true;
      }),
      controller.register(BACK_PRIORITY.PLAY_STAGE, () => {
        if (playPhase === null) return false;
        const action = resolvePlayAlongBackAction(playPhase, pauseView);
        if (action === "exit") playPhase = null;
        else if (action === "close-options") pauseView = "pause";
        else if (action === "resume") playPhase = "countdown";
        else playPhase = "paused";
        return true;
      }),
    ];

    // 1. Start-countdown -> Paused
    native.fireBack();
    expect(playPhase).toBe("paused");

    // 2. Pause -> Options -> Back returns to Pause
    pauseView = "options";
    native.fireBack();
    expect(playPhase).toBe("paused");
    expect(pauseView).toBe("pause");

    // 3. Pause -> Back resumes
    native.fireBack();
    expect(playPhase).toBe("countdown");

    // 4. Results -> Back exits play stage
    playPhase = "results";
    native.fireBack();
    expect(playPhase).toBeNull();
    expect(editOpen).toBe(true);

    // 5. Edit sheet confirmDelete -> cancels confirmation first
    native.fireBack();
    expect(editConfirmDelete).toBe(false);
    expect(editOpen).toBe(true);

    // 6. Edit sheet -> closes edit sheet while leaving SongPrep intact
    native.fireBack();
    expect(editOpen).toBe(false);
    expect(prepOptionsOpen).toBe(true);

    // 7. SongPrep Options -> closes Options modal
    native.fireBack();
    expect(prepOptionsOpen).toBe(false);
    expect(prepOpen).toBe(true);

    // 8. SongPrep -> closes SongPrep
    native.fireBack();
    expect(prepOpen).toBe(false);

    // 9. Library search filter clears before minimizing
    native.fireBack();
    expect(libraryQuery).toBe("");

    // 10. Non-root tab (Settings) -> returns to Library
    native.fireBack();
    expect(activeTab).toBe("library");
    expect(native.minimizeSpy).not.toHaveBeenCalled();

    // 11. Root Library -> minimizes app cleanly
    native.fireBack();
    await Promise.resolve();
    expect(native.minimizeSpy).toHaveBeenCalledTimes(1);

    for (const unsub of unsubs) unsub();
    cleanup();
  });
});

describe("bindBackNavigation native & keyboard adapters", () => {
  it("falls back to exitApp when minimizeApp rejects (and stays non-throwing if both reject)", async () => {
    const controller = createBackNavigationController();
    const native = createFakeNativeApp({
      minimizeImpl: async () => {
        throw new Error("minimize unavailable");
      },
      exitImpl: async () => {
        throw new Error("exit unavailable");
      },
    });
    const cleanup = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: native.adapter,
      targetWindow: null,
    });

    native.fireBack();
    await Promise.resolve();
    await Promise.resolve();
    expect(native.minimizeSpy).toHaveBeenCalledTimes(1);
    expect(native.exitSpy).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("calls exitApp directly when minimizeApp is omitted on native adapter", async () => {
    const controller = createBackNavigationController();
    const native = createFakeNativeApp({ minimizeImpl: null });
    const cleanup = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: native.adapter,
      targetWindow: null,
    });

    native.fireBack();
    await Promise.resolve();
    expect(native.exitSpy).toHaveBeenCalledTimes(1);
    cleanup();
  });

  it("ignores stale native callback after cleanup before addListener resolves and removes handle on resolve", async () => {
    const controller = createBackNavigationController();
    const native = createFakeNativeApp({ deferResolve: true });
    const handledSpy = vi.fn(() => true);
    controller.register(BACK_PRIORITY.SONG_PREP, handledSpy);

    const cleanup = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: native.adapter,
      targetWindow: null,
    });
    cleanup();
    // Stale callback firing BEFORE handle resolves must be ignored via `removed` guard
    native.fireRawStaleBack();
    expect(handledSpy).not.toHaveBeenCalled();

    native.resolvePendingListener();
    await Promise.resolve();
    expect(native.removeSpy).toHaveBeenCalledTimes(1);
  });

  it("removes resolved native handle once on idempotent cleanup and warns on adapter failures", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const controller = createBackNavigationController();

    // Cleanup AFTER addListener resolves (plus idempotent second cleanup)
    const resolvedNative = createFakeNativeApp({
      removeImpl: async () => {
        throw new Error("remove boom");
      },
    });
    const cleanupResolved = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: resolvedNative.adapter,
      targetWindow: null,
    });
    await Promise.resolve();
    cleanupResolved();
    cleanupResolved();
    await Promise.resolve();
    expect(resolvedNative.removeSpy).toHaveBeenCalledTimes(1);
    expect(warnSpy).toHaveBeenCalled();

    // addListener rejection logs warning instead of silently failing
    warnSpy.mockClear();
    const failingNative = createFakeNativeApp({
      rejectAddListener: new Error("plugin missing"),
    });
    const cleanupFailing = bindBackNavigation({
      controller,
      isNative: true,
      nativeApp: failingNative.adapter,
      targetWindow: null,
    });
    await Promise.resolve();
    await Promise.resolve();
    expect(warnSpy).toHaveBeenCalledWith(
      "[backNavigation] Failed to register native backButton listener:",
      expect.any(Error),
    );
    cleanupFailing();
  });

  it("dispatches Escape on code or key, respects repeat & defaultPrevented, and never minimizes", () => {
    const controller = createBackNavigationController();
    const fakeWin = createFakeWindow();
    const native = createFakeNativeApp();
    let count = 0;
    controller.register(BACK_PRIORITY.SONG_PREP, () => {
      if (count >= 2) return false;
      count += 1;
      return true;
    });

    const cleanup = bindBackNavigation({
      controller,
      isNative: false,
      nativeApp: native.adapter,
      targetWindow: fakeWin as unknown as Window,
    });

    expect(fakeWin.listenerCount()).toBe(1);
    expect(
      fakeWin.dispatchKeyDown({ code: "Escape", repeat: true }).prevented,
    ).toBe(false);
    expect(
      fakeWin.dispatchKeyDown({ code: "Escape", defaultPrevented: true })
        .prevented,
    ).toBe(true);
    expect(count).toBe(0);
    expect(fakeWin.dispatchKeyDown({ code: "Space" }).prevented).toBe(false);

    // Works via code === "Escape"
    expect(fakeWin.dispatchKeyDown({ code: "Escape" }).prevented).toBe(true);
    expect(count).toBe(1);

    // Works via key === "Escape" even when code is empty
    expect(fakeWin.dispatchKeyDown({ code: "", key: "Escape" }).prevented).toBe(
      true,
    );
    expect(count).toBe(2);

    // Unhandled at root: does NOT preventDefault and never minimizes
    expect(fakeWin.dispatchKeyDown({ code: "Escape" }).prevented).toBe(false);
    expect(native.minimizeSpy).not.toHaveBeenCalled();

    cleanup();
    expect(fakeWin.listenerCount()).toBe(0);
  });
});

describe("mobile back-gesture wiring invariants (anti-regression gate)", () => {
  const mobileRoot = path.resolve(import.meta.dirname, "..");
  const mobileSrc = path.join(mobileRoot, "src");

  function listTsFiles(dir: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        out.push(...listTsFiles(full));
      } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
        out.push(full);
      }
    }
    return out;
  }

  it("forbids scattered backButton listeners, legacy backbutton DOM listeners, removeAllListeners, and disabled native back handling", () => {
    const files = listTsFiles(mobileSrc);
    const backButtonCallers: string[] = [];

    for (const filePath of files) {
      const rel = path.relative(mobileSrc, filePath);
      const cleaned = stripComments(fs.readFileSync(filePath, "utf-8"));

      if (/addListener\s*\(\s*["']backButton["']/.test(cleaned)) {
        backButtonCallers.push(rel);
      }
      // Legacy Cordova document "backbutton" event installs a dummy listener in Capacitor's native-bridge.js
      expect(cleaned, `Legacy backbutton listener in ${rel}`).not.toMatch(
        /addEventListener\s*\(\s*["']backbutton["']/i,
      );
      // App.removeAllListeners() would wipe out the single permanent root backButton listener
      expect(cleaned, `App.removeAllListeners in ${rel}`).not.toMatch(
        /\bApp\.removeAllListeners\s*\(/,
      );
      // toggleBackButtonHandler calls OnBackPressedCallback.setEnabled off the Android UI thread
      expect(cleaned, `toggleBackButtonHandler in ${rel}`).not.toMatch(
        /toggleBackButtonHandler\s*\(/,
      );
    }

    expect(backButtonCallers).toEqual([path.join("services", "backNavigation.ts")]);

    const capConfig = stripComments(
      fs.readFileSync(path.join(mobileRoot, "capacitor.config.ts"), "utf-8"),
    );
    expect(capConfig).not.toMatch(/disableBackButtonHandler\s*:\s*true/);
  });

  it("wires installBackNavigationRoot and bounded useBackHandler calls across every mobile screen, sheet, and modal", () => {
    const appSrc = stripComments(
      fs.readFileSync(path.join(mobileSrc, "App.tsx"), "utf-8"),
    );
    expect(appSrc).toMatch(/useEffect\(\(\)\s*=>\s*installBackNavigationRoot\(\),\s*\[\]\)/);
    expect(appSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.ROOT_TAB,[\s\S]*?setActiveTab\("library"\)[\s\S]*?activeTab\s*!==\s*"library"/,
    );

    const librarySrc = stripComments(
      fs.readFileSync(path.join(mobileSrc, "screens", "LibraryScreen.tsx"), "utf-8"),
    );
    expect(librarySrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.TAB_SUBSTATE,[\s\S]*?setQuery\(""\)[\s\S]*?shouldLibraryBackClearSearch\(showSearch,\s*query\)/,
    );

    const prepSrc = stripComments(
      fs.readFileSync(path.join(mobileSrc, "screens", "SongPrepSheet.tsx"), "utf-8"),
    );
    expect(prepSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.MODAL,[\s\S]*?setOptionsOpen\(false\)[\s\S]*?optionsOpen\s*,?\s*\)/,
    );
    expect(prepSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.SONG_PREP,[\s\S]*?onBack\(\)/,
    );

    const editSrc = stripComments(
      fs.readFileSync(path.join(mobileSrc, "screens", "SongEditSheet.tsx"), "utf-8"),
    );
    expect(editSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.EDIT_SHEET,[\s\S]*?resolveSongEditBackAction\(/,
    );

    const syncSrc = stripComments(
      fs.readFileSync(
        path.join(mobileSrc, "components", "AudioSyncModal.tsx"),
        "utf-8",
      ),
    );
    expect(syncSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.MODAL,[\s\S]*?handleClose\(\)/,
    );

    const playSrc = stripComments(
      fs.readFileSync(
        path.join(mobileSrc, "screens", "PlayAlongScreen.tsx"),
        "utf-8",
      ),
    );
    expect(playSrc).toMatch(
      /useBackHandler\(\s*BACK_PRIORITY\.PLAY_STAGE,[\s\S]*?resolvePlayAlongBackAction\(/,
    );
    // Ensure pauseViewRef is updated synchronously alongside setPauseView (zero raw setPauseView outside updatePauseView)
    expect(playSrc).toMatch(/pauseViewRef\.current\s*=\s*next;\s*setPauseView\(next\)/);
    expect(playSrc.match(/\bsetPauseView\s*\(/g)).toEqual(["setPauseView("]);
  });

  it("ignores modifier-chord Escape keys and skips handlers unregistered mid-dispatch", () => {
    const controller = createBackNavigationController();
    const calls: string[] = [];
    const removeLow = controller.register(BACK_PRIORITY.ROOT_TAB, () => {
      calls.push("low");
      return true;
    });
    controller.register(BACK_PRIORITY.MODAL, () => {
      calls.push("high");
      removeLow();
      return false;
    });

    const listeners = new Map<string, (e: KeyboardEvent) => void>();
    const fakeWin = {
      addEventListener(type: string, fn: EventListenerOrEventListenerObject) {
        listeners.set(type, fn as (e: KeyboardEvent) => void);
      },
      removeEventListener(type: string) {
        listeners.delete(type);
      },
    };
    const cleanup = bindBackNavigation({
      controller,
      isNative: false,
      targetWindow: fakeWin as unknown as Window,
    });
    try {
      const onKeyDown = listeners.get("keydown")!;
      for (const mod of [{ metaKey: true }, { ctrlKey: true }, { altKey: true }]) {
        let prevented = false;
        onKeyDown({
          key: "Escape",
          code: "Escape",
          repeat: false,
          defaultPrevented: false,
          metaKey: false,
          ctrlKey: false,
          altKey: false,
          ...mod,
          preventDefault: () => {
            prevented = true;
          },
        } as unknown as KeyboardEvent);
        expect(prevented).toBe(false);
        expect(calls).toEqual([]);
      }

      // Unmodified Escape invokes high, which unregisters low before returning false -> low must NOT run
      let prevented = false;
      onKeyDown({
        key: "Escape",
        code: "Escape",
        repeat: false,
        defaultPrevented: false,
        metaKey: false,
        ctrlKey: false,
        altKey: false,
        preventDefault: () => {
          prevented = true;
        },
      } as unknown as KeyboardEvent);
      expect(calls).toEqual(["high"]);
      expect(prevented).toBe(false);
    } finally {
      cleanup();
    }
  });

  it("skips remaining queued handlers when a higher-priority handler calls clear() mid-dispatch", () => {
    const controller = createBackNavigationController();
    const calls: string[] = [];
    controller.register(BACK_PRIORITY.ROOT_TAB, () => {
      calls.push("low");
      return true;
    });
    controller.register(BACK_PRIORITY.MODAL, () => {
      calls.push("high-clears");
      controller.clear();
      return false;
    });

    expect(controller.dispatch()).toBe(false);
    expect(calls).toEqual(["high-clears"]);
    expect(controller.size()).toBe(0);
  });
});
