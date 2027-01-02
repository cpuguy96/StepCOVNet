import { useEffect, useId, useRef, useState } from "react";

export interface ControlsHelpButtonProps {
  isPlaying: boolean;
  inFullStage?: boolean;
  exitLabel?: string;
  size?: "compact" | "stage";
}

function KeyCap({ children }: { children: string }) {
  return (
    <kbd className="inline-flex items-center justify-center min-w-[20px] px-1.5 py-0.5 rounded bg-white/[0.08] border border-white/[0.15] text-xs sc-mono font-semibold text-[#E2E8F0] leading-none">
      {children}
    </kbd>
  );
}

export function ControlsHelpButton({
  isPlaying,
  inFullStage = false,
  exitLabel = "Exit full height",
  size = "compact",
}: ControlsHelpButtonProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelId = useId();
  const headingId = useId();
  const sizeClass = "w-8 h-8 rounded-lg";
  const idleClass =
    size === "stage"
      ? "border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-white/[0.22]"
      : "border-white/[0.12] bg-[#0B0F18] text-[#94A3B8] hover:text-[#F8FAFC] hover:border-white/[0.22]";

  // Auto-dismiss as soon as gameplay begins so incoming notes are never obscured
  useEffect(() => {
    if (isPlaying) setOpen(false);
  }, [isPlaying]);

  // Also close if viewport shrinks below sm: (640px) so hidden popover never swallows Escape
  useEffect(() => {
    if (
      !open ||
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mq = window.matchMedia("(min-width: 640px)");
    const onMqChange = (ev: MediaQueryListEvent) => {
      if (!ev.matches) setOpen(false);
    };
    if (!mq.matches) {
      setOpen(false);
      return;
    }
    mq.addEventListener("change", onMqChange);
    return () => mq.removeEventListener("change", onMqChange);
  }, [open]);

  useEffect(() => {
    if (!open) return;

    const onPointerDown = (e: PointerEvent) => {
      if (
        rootRef.current &&
        e.target instanceof Node &&
        !rootRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };

    // Capture phase so Escape closes this popover before Full Height's Escape handler fires
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (
          e.defaultPrevented ||
          e.repeat ||
          e.metaKey ||
          e.ctrlKey ||
          e.altKey
        ) {
          return;
        }
        const hidden =
          rootRef.current !== null &&
          rootRef.current.getClientRects().length === 0;
        if (hidden) {
          setOpen(false);
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus({ preventScroll: true });
      }
    };

    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open]);

  return (
    <div
      ref={rootRef}
      className="relative hidden sm:inline-flex shrink-0"
      onBlur={(e) => {
        if (
          open &&
          e.relatedTarget instanceof Node &&
          !e.currentTarget.contains(e.relatedTarget)
        ) {
          setOpen(false);
        }
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          setOpen((v) => !v);
        }}
        aria-label="Keyboard controls"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        title="Keyboard controls"
        className={`${sizeClass} border inline-flex items-center justify-center shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
          open
            ? "border-white/[0.16] bg-[#1E293B] text-[#F8FAFC]"
            : idleClass
        }`}
      >
        <svg
          width="13"
          height="13"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="10" />
          <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
      </button>

      {open && (
        <div
          id={panelId}
          role="region"
          aria-labelledby={headingId}
          data-controls-help-panel="true"
          className="absolute right-0 top-full mt-2 z-40 w-64 rounded-xl bg-[#0D121F]/98 backdrop-blur-md border border-white/[0.14] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-3 text-left"
        >
          <div className="flex items-center justify-between pb-2 mb-2 border-b border-white/[0.08]">
            <h2 id={headingId} className="text-xs font-semibold text-[#F8FAFC]">
              Keyboard Controls
            </h2>
            <button
              type="button"
              onClick={(e) => {
                const isPointer = e.detail > 0;
                if (isPointer) e.currentTarget.blur();
                setOpen(false);
                if (!isPointer) triggerRef.current?.focus({ preventScroll: true });
              }}
              aria-label="Close keyboard controls"
              className="w-7 h-7 -mr-1 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.08] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
          <dl className="space-y-2 text-xs">
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Hit arrows</dt>
              <dd className="flex items-center gap-1">
                <KeyCap>D</KeyCap>
                <KeyCap>F</KeyCap>
                <KeyCap>J</KeyCap>
                <KeyCap>K</KeyCap>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Alt arrows</dt>
              <dd className="flex items-center gap-1">
                <KeyCap>←</KeyCap>
                <KeyCap>↓</KeyCap>
                <KeyCap>↑</KeyCap>
                <KeyCap>→</KeyCap>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Play / Resume</dt>
              <dd>
                <KeyCap>Space</KeyCap>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Pause</dt>
              <dd>
                <KeyCap>Esc</KeyCap>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Restart</dt>
              <dd className="flex items-center gap-1 text-[#94A3B8]">
                <KeyCap>Shift</KeyCap>
                <span aria-hidden="true">+</span>
                <KeyCap>R</KeyCap>
              </dd>
            </div>
            <div className="flex items-center justify-between gap-2">
              <dt className="text-[#94A3B8]">Mute</dt>
              <dd className="flex items-center gap-1 text-[#94A3B8]">
                <KeyCap>Shift</KeyCap>
                <span aria-hidden="true">+</span>
                <KeyCap>M</KeyCap>
              </dd>
            </div>
            {inFullStage && (
              <div className="flex items-center justify-between gap-2">
                <dt className="text-[#94A3B8]">{exitLabel} (when paused)</dt>
                <dd>
                  <KeyCap>Esc</KeyCap>
                </dd>
              </div>
            )}
          </dl>
        </div>
      )}
    </div>
  );
}
