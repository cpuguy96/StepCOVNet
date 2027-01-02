import {
  Component,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
  createElement,
  lazy,
  useEffect,
  useId,
  useRef,
} from "react";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export interface RetryableLazy<T extends ComponentType<any>> {
  load: () => Promise<{ default: T }>;
  Component: ComponentType<ComponentProps<T>>;
  reset: () => void;
}

/**
 * Wraps React.lazy inside a stable component so error-boundary retries
 * invoke a fresh lazy handle instead of re-throwing React 19's cached rejection.
 * Once preloaded via `.load()` before first mount, renders the resolved component
 * synchronously to prevent one-frame `<Suspense fallback>` flashes (e.g. Results).
 * Generation-guarded against in-flight `.load()` promises racing `.reset()`.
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

export type LazyChunkBoundaryVariant = "inline" | "overlay" | "fixed";

export interface LazyChunkBoundaryProps {
  children: ReactNode;
  resetKey?: string | number;
  /** Set false for kept-mounted hidden views so errors hide & defer retry until reopened. */
  active?: boolean;
  label?: string;
  variant?: LazyChunkBoundaryVariant;
  onRetry?: () => void;
  onDismiss?: () => void;
}

interface LazyChunkBoundaryState {
  hasError: boolean;
  retryNonce: number;
}

function ErrorRecoveryView({
  label,
  variant,
  onRetry,
  onDismiss,
}: {
  label: string;
  variant: LazyChunkBoundaryVariant;
  onRetry: () => void;
  onDismiss?: () => void;
}) {
  const titleId = useId();
  const cardRef = useRef<HTMLDivElement | null>(null);
  const retryBtnRef = useRef<HTMLButtonElement | null>(null);
  const isModal = variant !== "inline";

  useEffect(() => {
    if (
      !isModal ||
      typeof document === "undefined" ||
      typeof window === "undefined"
    ) {
      return;
    }
    const active = document.activeElement;
    const prev =
      active instanceof HTMLElement &&
      active !== document.body &&
      active !== document.documentElement
        ? active
        : null;
    const cardEl = cardRef.current;
    retryBtnRef.current?.focus({ preventScroll: true });
    const onTabKeyDown = (e: KeyboardEvent) => {
      if (
        e.defaultPrevented ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        e.key !== "Tab" ||
        !cardRef.current
      ) {
        return;
      }
      const focusables = Array.from(
        cardRef.current.querySelectorAll<HTMLElement>(
          'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter(
        (el) =>
          el.getAttribute("aria-disabled") !== "true" &&
          el.closest("[inert]") === null &&
          el.getClientRects().length > 0,
      );
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const cur = document.activeElement as HTMLElement | null;
      if (e.shiftKey) {
        if (!cur || cur === first || !cardRef.current.contains(cur)) {
          e.preventDefault();
          last.focus({ preventScroll: true });
        }
      } else if (!cur || cur === last || !cardRef.current.contains(cur)) {
        e.preventDefault();
        first.focus({ preventScroll: true });
      }
    };
    window.addEventListener("keydown", onTabKeyDown, true);
    return () => {
      window.removeEventListener("keydown", onTabKeyDown, true);
      const cur = document.activeElement;
      const focusStillInDialog =
        !cur ||
        cur === document.body ||
        cur === document.documentElement ||
        Boolean(cardEl?.contains(cur));
      if (
        focusStillInDialog &&
        prev &&
        prev.isConnected &&
        prev.closest("[inert]") === null &&
        !prev.hasAttribute("disabled") &&
        !prev.matches?.(":disabled") &&
        prev.getAttribute("aria-disabled") !== "true" &&
        prev.getClientRects().length > 0
      ) {
        prev.focus({ preventScroll: true });
      }
    };
  }, [isModal]);

  useEffect(() => {
    if (!onDismiss || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        onDismiss();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onDismiss]);

  const card = (
    <div
      ref={cardRef}
      role={isModal ? "alertdialog" : undefined}
      aria-modal={isModal ? "true" : undefined}
      aria-labelledby={isModal ? titleId : undefined}
      className="w-full max-w-xs rounded-xl border border-white/[0.12] bg-[#0C1019] p-4 text-center space-y-3 shadow-2xl"
    >
      <p
        id={isModal ? titleId : undefined}
        role={isModal ? undefined : "alert"}
        className="text-xs text-[#CBD5E1]"
      >
        Could not load {label}.
      </p>
      <div className="flex items-center justify-center gap-2">
        <button
          ref={retryBtnRef}
          type="button"
          onClick={onRetry}
          className="btn-accent min-h-[44px] sm:min-h-0 px-3.5 py-2 sm:py-1.5 rounded-lg text-xs font-semibold text-white cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
        >
          Try Again
        </button>
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            className="min-h-[44px] sm:min-h-0 px-3.5 py-2 sm:py-1.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/25 hover:text-[#F8FAFC] text-xs font-medium text-[#E2E8F0] transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Close
          </button>
        )}
      </div>
    </div>
  );

  if (variant === "fixed") {
    return (
      <div className="fixed inset-0 z-[75] bg-[#03050A]/80 backdrop-blur-sm flex items-center justify-center p-4">
        {card}
      </div>
    );
  }
  if (variant === "overlay") {
    return (
      <div className="absolute inset-0 z-40 bg-[#06080C]/88 backdrop-blur-md flex items-center justify-center p-4">
        {card}
      </div>
    );
  }
  return <div className="flex items-center justify-center p-4">{card}</div>;
}

export class LazyChunkBoundary extends Component<
  LazyChunkBoundaryProps,
  LazyChunkBoundaryState
> {
  state: LazyChunkBoundaryState = { hasError: false, retryNonce: 0 };

  static getDerivedStateFromError(): Partial<LazyChunkBoundaryState> {
    return { hasError: true };
  }

  componentDidUpdate(prevProps: LazyChunkBoundaryProps) {
    if (!this.state.hasError) return;
    const isActive = this.props.active !== false;
    const wasActive = prevProps.active !== false;
    const reopened = !wasActive && isActive;
    const keyChangedWhileActive =
      isActive && prevProps.resetKey !== this.props.resetKey;
    if (reopened || keyChangedWhileActive) {
      this.props.onRetry?.();
      this.setState((prev) => ({
        hasError: false,
        retryNonce: prev.retryNonce + 1,
      }));
    }
  }

  componentWillUnmount() {
    if (this.state.hasError) {
      this.props.onRetry?.();
    }
  }

  handleRetry = () => {
    this.props.onRetry?.();
    this.setState((prev) => ({
      hasError: false,
      retryNonce: prev.retryNonce + 1,
    }));
  };

  handleDismiss = () => {
    this.props.onRetry?.();
    this.setState((prev) => ({
      hasError: false,
      retryNonce: prev.retryNonce + 1,
    }));
    this.props.onDismiss?.();
  };

  render() {
    if (this.state.hasError) {
      if (this.props.active === false) {
        return null;
      }
      return (
        <ErrorRecoveryView
          label={this.props.label ?? "this view"}
          variant={this.props.variant ?? "inline"}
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
