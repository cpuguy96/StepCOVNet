import { useEffect, useId, useRef, useState } from "react";
import { DIFF_DOT_COLORS, DIFFICULTY_STYLES } from "./chartConstants";
import type { DifficultyName, ParsedChart } from "./SmParser";

export interface DifficultySwitcherMenuProps {
  charts: ReadonlyArray<ParsedChart>;
  activeDifficulty: DifficultyName | undefined;
  isPlaying: boolean;
  /** True while mid-song (playing or inline-paused) so the open dropdown warns it starts the song over. */
  midRun?: boolean;
  size?: "compact" | "default";
  onSelectDifficulty: (difficulty: DifficultyName) => void;
}

export function DifficultySwitcherMenu({
  charts,
  activeDifficulty,
  isPlaying,
  midRun = false,
  size = "default",
  onSelectDifficulty,
}: DifficultySwitcherMenuProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listId = useId();

  const activeChart =
    charts.find((c) => c.difficulty === activeDifficulty) ?? charts[0];

  useEffect(() => {
    if (isPlaying) setOpen(false);
  }, [isPlaying]);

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

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        // Hidden menus across responsive breakpoints must never swallow Escape
        if (rootRef.current && rootRef.current.offsetParent === null) {
          setOpen(false);
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const mq =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(min-width: 640px)")
        : null;
    const onBreakpointChange = () => setOpen(false);

    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    mq?.addEventListener("change", onBreakpointChange);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
      mq?.removeEventListener("change", onBreakpointChange);
    };
  }, [open]);

  if (!activeChart) return null;

  const activeStyle = DIFFICULTY_STYLES[activeChart.difficulty];
  const dotColor = DIFF_DOT_COLORS[activeChart.difficulty];

  const heightCls =
    size === "compact"
      ? "h-10 sm:h-8 [@media(max-height:460px)]:h-8"
      : "h-10 [@media(max-height:460px)]:h-8";
  const textCls = "text-xs";

  return (
    <div ref={rootRef} className="relative min-w-[124px] flex-1">
      <button
        ref={triggerRef}
        type="button"
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          setOpen((v) => !v);
        }}
        aria-label={`Change difficulty: ${activeChart.difficulty} level ${activeChart.meter}`}
        title="Change difficulty"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        className={`w-full min-w-0 overflow-hidden ${heightCls} px-2.5 gap-1.5 rounded-lg border flex items-center justify-between ${textCls} font-semibold transition cursor-pointer ${activeStyle.active}`}
      >
        <span className="flex items-center gap-1.5 min-w-0 overflow-hidden">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${dotColor}`}
            aria-hidden="true"
          />
          <span className="inline-flex items-baseline gap-1.5 min-w-0 overflow-hidden leading-none">
            <span className="truncate">{activeChart.difficulty}</span>
            <span className="sc-mono text-xs text-[#F8FAFC] shrink-0">
              Lv {activeChart.meter}
            </span>
          </span>
        </span>
        <svg
          width="12"
          height="12"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
          className={`shrink-0 opacity-95 transition-transform duration-150 ${
            open ? "rotate-180" : ""
          }`}
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </button>

      {open && (
        <ul
          id={listId}
          role="listbox"
          aria-label="Difficulty"
          className="absolute left-0 top-full mt-1.5 z-40 w-48 max-w-[calc(100vw-1.5rem)] max-h-[60vh] overflow-y-auto rounded-xl bg-[#0B101C]/98 backdrop-blur-md border border-white/[0.14] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-1.5 space-y-0.5"
        >
          {charts.map((chart) => {
            const selected = chart.difficulty === activeChart.difficulty;
            return (
              <li key={chart.difficulty} role="none">
                <button
                  type="button"
                  role="option"
                  aria-selected={selected}
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    setOpen(false);
                    onSelectDifficulty(chart.difficulty);
                  }}
                  className={`w-full min-h-[40px] sm:min-h-0 px-2.5 py-2 rounded-lg text-left text-xs flex items-center justify-between gap-2 transition cursor-pointer ${
                    selected
                      ? `${DIFFICULTY_STYLES[chart.difficulty].active} border font-semibold`
                      : "border border-transparent text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] font-medium"
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${DIFF_DOT_COLORS[chart.difficulty]}`}
                      aria-hidden="true"
                    />
                    <span className="truncate leading-normal">
                      {chart.difficulty}
                    </span>
                  </span>
                  <span className="sc-mono tabular-nums text-xs shrink-0">
                    Lv {chart.meter}
                  </span>
                </button>
              </li>
            );
          })}
          {midRun && (
            <li
              role="presentation"
              className="mt-1 pt-1.5 pb-1 px-2.5 border-t border-white/[0.08] text-xs text-[#94A3B8] flex items-center gap-1.5"
            >
              <svg
                width="11"
                height="11"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                className="shrink-0"
              >
                <polyline points="1 4 1 10 7 10" />
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
              </svg>
              <span>Starts the song over</span>
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
