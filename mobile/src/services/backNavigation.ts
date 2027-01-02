import { useEffect, useLayoutEffect, useRef } from "react";
import { App } from "@capacitor/app";
import { Capacitor } from "@capacitor/core";

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

/**
 * Priority layers for Android back-gesture / hardware back button & Escape key
 * navigation. Higher priority layers intercept first; returning `true` consumes
 * the event and stops propagation to lower layers.
 */
export const BACK_PRIORITY = {
  /** Non-home bottom-navigation tabs returning to the Library start tab. */
  ROOT_TAB: 10,
  /** Sub-state inside a root tab (e.g. clearing an active Library search query). */
  TAB_SUBSTATE: 20,
  /** Full-screen Song Prep (Ready Card) sheet above Library. */
  SONG_PREP: 30,
  /** Scrimmed modals (SongPrep Options, Settings Audio Sync calibrator). */
  MODAL: 35,
  /** Song Edit / Song Info slide-up sheet (can open above SongPrep or Library). */
  EDIT_SHEET: 40,
  /** Full-screen active gameplay / pause / pause-options / results stage. */
  PLAY_STAGE: 50,
} as const;

export type BackPriority = (typeof BACK_PRIORITY)[keyof typeof BACK_PRIORITY];

/** Return `true` when the back action was consumed, or `false` to fall through. */
export type BackHandler = () => boolean;

interface BackHandlerEntry {
  id: number;
  priority: number;
  handler: BackHandler;
  active: boolean;
}

export interface BackNavigationController {
  register: (priority: number, handler: BackHandler) => () => void;
  dispatch: () => boolean;
  size: () => number;
  clear: () => void;
}

export interface NativeAppBackAdapter {
  addListener: (
    eventName: "backButton",
    listener: () => void,
  ) => Promise<{ remove: () => Promise<void> }>;
  minimizeApp?: () => Promise<void>;
  exitApp?: () => Promise<void>;
}

export interface BindBackNavigationOptions {
  controller?: BackNavigationController;
  isNative: boolean;
  nativeApp?: NativeAppBackAdapter;
  targetWindow?: Pick<Window, "addEventListener" | "removeEventListener"> | null;
}

export function createBackNavigationController(): BackNavigationController {
  let nextId = 0;
  let entries: BackHandlerEntry[] = [];

  return {
    register(priority: number, handler: BackHandler): () => void {
      const id = ++nextId;
      const entry: BackHandlerEntry = { id, priority, handler, active: true };
      entries.push(entry);
      return () => {
        if (!entry.active) return;
        entry.active = false;
        entries = entries.filter((e) => e.id !== id);
      };
    },

    dispatch(): boolean {
      const ordered = [...entries].sort(
        (a, b) => b.priority - a.priority || b.id - a.id,
      );
      for (const entry of ordered) {
        if (!entry.active) continue;
        if (entry.handler()) {
          return true;
        }
      }
      return false;
    },

    size(): number {
      return entries.length;
    },

    clear(): void {
      for (const entry of entries) {
        entry.active = false;
      }
      entries = [];
    },
  };
}

export const defaultBackNavigationController = createBackNavigationController();

export function registerBackHandler(
  priority: number,
  handler: BackHandler,
): () => void {
  return defaultBackNavigationController.register(priority, handler);
}

export function dispatchBackNavigation(): boolean {
  return defaultBackNavigationController.dispatch();
}

/**
 * Bind Android's Capacitor `backButton` event (for edge swipe-back gestures and
 * the hardware back button) plus `Escape` keyboard dismissal to a single
 * priority-ordered controller.
 *
 * Capacitor's AppPlugin swallows all back gestures when no JS `backButton`
 * listener is active and `WebView.canGoBack()` is false (standard for SPAs).
 * Registering a single permanent root listener ensures every back swipe either
 * navigates up one in-app layer or cleanly minimizes the app from the root tab.
 */
export function bindBackNavigation({
  controller = defaultBackNavigationController,
  isNative,
  nativeApp,
  targetWindow,
}: BindBackNavigationOptions): () => void {
  let removed = false;
  let removeNative: (() => Promise<void>) | null = null;

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.repeat || e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) {
      return;
    }
    if (e.code !== "Escape" && e.key !== "Escape") return;
    if (controller.dispatch()) {
      e.preventDefault();
    }
  };

  if (targetWindow) {
    targetWindow.addEventListener("keydown", onKeyDown);
  }

  if (isNative && nativeApp) {
    void nativeApp
      .addListener("backButton", () => {
        if (removed) return;
        const handled = controller.dispatch();
        if (!handled) {
          if (nativeApp.minimizeApp) {
            void nativeApp.minimizeApp().catch(() => {
              void nativeApp.exitApp?.().catch(() => undefined);
            });
          } else if (nativeApp.exitApp) {
            void nativeApp.exitApp().catch(() => undefined);
          }
        }
      })
      .then((handle) => {
        if (removed) {
          void handle.remove().catch((err) => {
            console.warn(
              "[backNavigation] Failed to remove stale backButton listener:",
              err,
            );
          });
        } else {
          removeNative = () => handle.remove();
        }
      })
      .catch((err) => {
        console.warn(
          "[backNavigation] Failed to register native backButton listener:",
          err,
        );
      });
  }

  return () => {
    if (removed) return;
    removed = true;
    if (targetWindow) {
      targetWindow.removeEventListener("keydown", onKeyDown);
    }
    if (removeNative) {
      const cleanup = removeNative;
      removeNative = null;
      void cleanup().catch((err) => {
        console.warn(
          "[backNavigation] Failed to clean up native backButton listener:",
          err,
        );
      });
    }
  };
}

/**
 * Install the root native back-gesture + Escape key bridge once in `App.tsx`.
 */
export function installBackNavigationRoot(): () => void {
  return bindBackNavigation({
    controller: defaultBackNavigationController,
    isNative: Capacitor.isNativePlatform(),
    nativeApp: App,
    targetWindow: typeof window !== "undefined" ? window : null,
  });
}

/**
 * Register a component's back-gesture / Escape handler at a fixed priority.
 * Keeps the latest callback in a ref so re-renders never tear down registration.
 */
export function useBackHandler(
  priority: number,
  handler: BackHandler,
  enabled = true,
): void {
  const handlerRef = useRef<BackHandler>(handler);
  useIsomorphicLayoutEffect(() => {
    handlerRef.current = handler;
  });

  useEffect(() => {
    if (!enabled) return;
    return defaultBackNavigationController.register(
      priority,
      () => handlerRef.current(),
    );
  }, [priority, enabled]);
}
