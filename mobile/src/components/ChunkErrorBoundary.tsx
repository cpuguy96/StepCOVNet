import {
  Component,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
  type RefObject,
  createElement,
  lazy,
  useEffect,
  useId,
  useRef,
  useState,
} from "react";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface RetryableLazy<T extends ComponentType<any>> {
  load: () => Promise<{ default: T }>;
  Component: ComponentType<ComponentProps<T>>;
  reset: () => void;
}

/**
 * Wraps React.lazy inside a stable function component so ChunkErrorBoundary
 * retries read the freshly created lazy handle on remount without requiring
 * the parent component to re-render new JSX elements. Once preloaded via
 * `.load()` before first mount, renders the resolved component synchronously
 * with zero Suspense flash, generation-guarded against `.reset()` races.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function createRetryableLazy<T extends ComponentType<any>>(
  load: () => Promise<{ default: T }>,
): RetryableLazy<T> {
  let epoch = 0;
  let resolved: T | null = null;
  let pending: Promise<{ default: T }> | null = null;
  let renderedLazy = false;
  const loadOnce = (): Promise<{ default: T }> => {
    if (resolved) {
      return Promise.resolve({ default: resolved });
    }
    if (!pending) {
      const myEpoch = epoch;
      pending = load().then(
        (mod) => {
          if (myEpoch === epoch) {
            resolved = mod.default;
            pending = null;
          }
          return mod;
        },
        (err) => {
          if (myEpoch === epoch) {
            pending = null;
          }
          throw err;
        },
      );
    }
    return pending;
  };
  let current = lazy(loadOnce);
  function RetryableLazyWrapper(props: ComponentProps<T>) {
    if (resolved && !renderedLazy) {
      return createElement(resolved, props);
    }
    renderedLazy = true;
    return createElement(current, props);
  }
  return {
    load: loadOnce,
    Component: RetryableLazyWrapper,
    reset: () => {
      epoch += 1;
      resolved = null;
      pending = null;
      renderedLazy = false;
      current = lazy(loadOnce);
    },
  };
}

let lastFocusedElement: HTMLElement | null = null;
let focusTrackerInstalled = false;

function isDialogShell(el: HTMLElement): boolean {
  const role = el.getAttribute("role");
  return (
    (role === "dialog" || role === "alertdialog") &&
    el.getAttribute("tabindex") === "-1"
  );
}

function ensureFocusTracker(): void {
  if (focusTrackerInstalled || typeof document === "undefined") return;
  focusTrackerInstalled = true;
  document.addEventListener(
    "focusin",
    (e) => {
      if (
        e.target instanceof HTMLElement &&
        e.target !== document.body &&
        e.target !== document.documentElement &&
        !isDialogShell(e.target)
      ) {
        lastFocusedElement = e.target;
      }
    },
    { capture: true, passive: true },
  );
}

// Install eagerly on module load so even the very first focus before any dialog
// mounts (e.g. pressing Enter on a Library card) is captured prior to `inert`.
ensureFocusTracker();

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export interface UseDialogFocusOptions {
  /** Whether this dialog is the topmost un-occluded dialog (defaults to true). */
  active?: boolean;
  /** Re-focus the dialog container when an inner sub-view swaps (e.g. Pause <-> Options). */
  focusKey?: string | number;
}

/**
 * Moves keyboard focus inside an active modal dialog, traps Tab while topmost,
 * and restores focus to the pre-inert triggering element when the dialog closes.
 */
export function useDialogFocus(
  open: boolean,
  dialogRef: RefObject<HTMLElement | null>,
  options: UseDialogFocusOptions = {},
): void {
  const { active = true, focusKey } = options;
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const restoreRafRef = useRef<number | null>(null);

  // Capture trigger once when `open` becomes true (never clobbered by child modal occlusion),
  // and restore it after React removes `inert` when `open` closes or unmounts.
  useEffect(() => {
    if (typeof document === "undefined") return;
    ensureFocusTracker();
    if (!open) return;
    if (restoreRafRef.current !== null && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(restoreRafRef.current);
      restoreRafRef.current = null;
    }

    const dialog = dialogRef.current;
    const activeNow = document.activeElement;
    const triggerFromActive =
      activeNow instanceof HTMLElement &&
      activeNow !== document.body &&
      activeNow !== document.documentElement &&
      !isDialogShell(activeNow) &&
      !dialog?.contains(activeNow)
        ? activeNow
        : null;
    const triggerFromTracker =
      lastFocusedElement &&
      lastFocusedElement.isConnected &&
      !dialog?.contains(lastFocusedElement)
        ? lastFocusedElement
        : null;
    previousFocusRef.current = triggerFromActive ?? triggerFromTracker;

    return () => {
      const target = previousFocusRef.current;
      previousFocusRef.current = null;
      if (!target) return;
      const restore = () => {
        restoreRafRef.current = null;
        if (
          !target.isConnected ||
          target.closest("[inert]") ||
          target.hasAttribute("disabled") ||
          target.matches?.(":disabled") ||
          target.getAttribute("aria-disabled") === "true" ||
          target.getClientRects().length === 0
        ) {
          return;
        }
        const cur = document.activeElement;
        const focusIsUnassignedOrDialogShell =
          !cur ||
          cur === document.body ||
          cur === document.documentElement ||
          (cur instanceof HTMLElement && isDialogShell(cur));
        if (focusIsUnassignedOrDialogShell) {
          target.focus({ preventScroll: true });
        }
      };
      if (typeof window.requestAnimationFrame === "function") {
        restoreRafRef.current = window.requestAnimationFrame(restore);
      } else {
        restore();
      }
    };
  }, [open, dialogRef]);

  // Focus dialog container & trap Tab only while open and topmost (`active`).
  useEffect(() => {
    if (!open || !active || typeof document === "undefined") return;
    const dialog = dialogRef.current;
    if (dialog && !dialog.contains(document.activeElement)) {
      dialog.focus({ preventScroll: true });
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.defaultPrevented ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        e.key !== "Tab" ||
        !dialogRef.current
      ) {
        return;
      }
      const root = dialogRef.current;
      const focusables = Array.from(
        root.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
      ).filter((el) => el.offsetParent !== null && !el.closest("[inert]"));
      if (focusables.length === 0) {
        e.preventDefault();
        root.focus({ preventScroll: true });
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const currentEl = document.activeElement as HTMLElement | null;
      if (e.shiftKey) {
        if (
          !currentEl ||
          currentEl === root ||
          currentEl === first ||
          !root.contains(currentEl)
        ) {
          e.preventDefault();
          last.focus({ preventScroll: true });
        }
      } else if (!currentEl || currentEl === last || !root.contains(currentEl)) {
        e.preventDefault();
        first.focus({ preventScroll: true });
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, active, focusKey, dialogRef]);
}

interface ErrorAlertDialogProps {
  backPriority?: number;
  dismissLabel: string;
  onRetry: () => void;
  onDismiss?: () => void;
}

function ErrorAlertDialog({
  backPriority = BACK_PRIORITY.MODAL,
  dismissLabel,
  onRetry,
  onDismiss,
}: ErrorAlertDialogProps) {
  const titleId = useId();
  const descId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(true, dialogRef);
  useBackHandler(
    backPriority,
    () => {
      if (onDismiss) {
        onDismiss();
      }
      return true;
    },
    true,
  );

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="alertdialog"
      aria-modal="true"
      aria-labelledby={titleId}
      aria-describedby={descId}
      className="absolute inset-0 z-50 bg-[#06080C]/95 backdrop-blur-md flex items-center justify-center p-6 focus:outline-none"
    >
      <div className="w-full max-w-[340px] rounded-2xl border border-white/[0.12] bg-[#0C1019] p-5 text-center space-y-4 shadow-2xl">
        <div className="space-y-1.5">
          <h2 id={titleId} className="text-[16px] font-semibold text-[#F8FAFC]">
            Could not load view
          </h2>
          <p id={descId} className="text-[13px] text-[#94A3B8] leading-relaxed">
            Check your connection and try again.
          </p>
        </div>
        <div className="flex flex-col gap-2">
          <button
            type="button"
            onClick={onRetry}
            className="btn-accent w-full min-h-[44px] rounded-xl text-[14px] font-semibold text-white cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
          >
            Try Again
          </button>
          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              className="w-full min-h-[44px] rounded-xl border border-white/[0.12] hover:border-white/[0.24] bg-[#131927] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              {dismissLabel}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export interface ChunkErrorBoundaryProps {
  children: ReactNode;
  resetKey?: string | number;
  backPriority?: number;
  dismissLabel?: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}

interface ChunkErrorBoundaryState {
  hasError: boolean;
  retryNonce: number;
}

export class ChunkErrorBoundary extends Component<
  ChunkErrorBoundaryProps,
  ChunkErrorBoundaryState
> {
  state: ChunkErrorBoundaryState = { hasError: false, retryNonce: 0 };

  static getDerivedStateFromError(): Partial<ChunkErrorBoundaryState> {
    return { hasError: true };
  }

  componentDidUpdate(prevProps: ChunkErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false });
    }
  }

  private handleRetry = () => {
    this.props.onRetry?.();
    this.setState((prev) => ({
      hasError: false,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  private handleDismiss = () => {
    this.setState({ hasError: false });
    this.props.onDismiss?.();
  };

  render() {
    if (this.state.hasError) {
      return (
        <ErrorAlertDialog
          backPriority={this.props.backPriority}
          dismissLabel={this.props.dismissLabel ?? "Back"}
          onRetry={this.handleRetry}
          onDismiss={this.props.onDismiss ? this.handleDismiss : undefined}
        />
      );
    }

    return (
      <div key={this.state.retryNonce} className="contents">
        {this.props.children}
      </div>
    );
  }
}

export const OVERLAY_CANCEL_DELAY_MS = 2000;

export interface OverlayLoadingFallbackProps {
  label?: string;
  backPriority?: number;
  onCancel?: () => void;
  /** Render the escape Cancel button immediately (used by tests; defaults to delayed reveal). */
  initialShowCancel?: boolean;
}

/**
 * Non-null obsidian fallback shown while a lazy overlay chunk resolves.
 * Captures Back / Escape at the target priority so back gestures never leak
 * underneath while the chunk loads, and reveals a delayed Cancel control so
 * iOS users without a hardware Back button can escape a stalled chunk load.
 */
export function OverlayLoadingFallback({
  label = "Loading…",
  backPriority = BACK_PRIORITY.MODAL,
  onCancel,
  initialShowCancel = false,
}: OverlayLoadingFallbackProps) {
  const hasCancel = Boolean(onCancel);
  const [showCancel, setShowCancel] = useState(
    hasCancel && initialShowCancel,
  );

  useEffect(() => {
    if (!hasCancel) {
      setShowCancel(false);
      return;
    }
    if (initialShowCancel) {
      setShowCancel(true);
      return;
    }
    setShowCancel(false);
    if (typeof window === "undefined") return;
    const id = window.setTimeout(() => setShowCancel(true), OVERLAY_CANCEL_DELAY_MS);
    return () => window.clearTimeout(id);
  }, [hasCancel, initialShowCancel]);

  useBackHandler(
    backPriority,
    () => {
      if (onCancel) {
        onCancel();
      }
      return true;
    },
    true,
  );

  return (
    <div className="absolute inset-0 z-50 bg-[#06080C] flex flex-col items-center justify-center gap-4 px-6">
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="flex flex-col items-center"
      >
        <span
          aria-hidden="true"
          className="w-7 h-7 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin"
        />
        <span className="sr-only">{label}</span>
      </div>
      {onCancel && showCancel && (
        <button
          type="button"
          onClick={onCancel}
          className="min-h-[44px] px-5 rounded-xl bg-[#0C1019] border border-white/[0.12] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          Cancel
        </button>
      )}
    </div>
  );
}

export function TabLoadingFallback() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-atomic="true"
      className="flex items-center justify-center py-20"
    >
      <span
        aria-hidden="true"
        className="w-6 h-6 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin"
      />
      <span className="sr-only">Loading view</span>
    </div>
  );
}
