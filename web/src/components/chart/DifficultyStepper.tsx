import {
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  DIFFICULTY_STYLES,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface DifficultyStepperProps {
  charts: ReadonlyArray<DifficultyChoice>;
  selected: DifficultyName;
  onSelect: (difficulty: DifficultyName) => void;
  /** Compact inline mode fits inside the 180px mobile Options right-hand rail. */
  compact?: boolean;
  /** Optional amber highlight when staged mid-song (signals restart from 0:00). */
  dirty?: boolean;
  /** Optional width override for compact mode (defaults to ``w-[180px]``). */
  className?: string;
  ariaLabel?: string;
}

/**
 * Mobile-native silent difficulty stepper (‹ Difficulty / Lv N › + indicator pips).
 * Zero layout shift across Beginner..Challenge, >=44px touch targets, and strict
 * separation of difficulty name and mono Lv rating (never "Challenge 9").
 */
export function DifficultyStepper({
  charts,
  selected,
  onSelect,
  compact = false,
  dirty = false,
  className,
  ariaLabel = "Difficulty",
}: DifficultyStepperProps) {
  if (charts.length === 0) return null;
  const rawIdx = charts.findIndex((c) => c.difficulty === selected);
  const idx = rawIdx >= 0 ? rawIdx : charts.length - 1;
  const active = charts[idx];
  const canPrev = idx > 0;
  const canNext = idx < charts.length - 1;
  const tone = DIFFICULTY_STYLES[active.difficulty];
  const tonalText = DIFF_TONAL_TEXT[active.difficulty];
  // Strip difficulty border utility when dirty so amber dirty border never loses CSS cascade order.
  const surfaceCls = dirty
    ? `${tone.active.replace(/\bborder-\S+/g, "").trim()} border-[#F59E0B]/60`
    : tone.active;

  const stepBy = (delta: number) => {
    const nextIdx = Math.max(0, Math.min(charts.length - 1, idx + delta));
    if (nextIdx !== idx) {
      onSelect(charts[nextIdx].difficulty);
    }
  };

  if (compact) {
    return (
      <div
        role="group"
        aria-label={ariaLabel}
        className={`shrink-0 flex items-center rounded-lg overflow-hidden border transition-colors ${className?.trim() || "w-[180px]"} ${surfaceCls}`}
      >
        <button
          type="button"
          disabled={!canPrev}
          onClick={() => stepBy(-1)}
          aria-label="Easier difficulty"
          className="w-11 shrink-0 h-11 rounded-l-lg flex items-center justify-center border-r border-white/[0.08] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.3"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="15 18 9 12 15 6" />
          </svg>
        </button>

        <div
          aria-live="polite"
          aria-atomic="true"
          className="flex-1 min-w-0 flex flex-col items-center justify-center leading-tight px-1"
        >
          <span
            className={`text-xs font-semibold truncate max-w-full ${tonalText}`}
          >
            {active.difficulty}
          </span>{" "}
          <span className="sc-mono tabular-nums text-xs text-[#E2E8F0]">
            Lv {active.meter}
          </span>
        </div>

        <button
          type="button"
          disabled={!canNext}
          onClick={() => stepBy(1)}
          aria-label="Harder difficulty"
          className="w-11 shrink-0 h-11 rounded-r-lg flex items-center justify-center border-l border-white/[0.08] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
        >
          <svg
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.3"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="9 18 15 12 9 6" />
          </svg>
        </button>
      </div>
    );
  }

  return (
    <div role="group" aria-label={ariaLabel} className="space-y-2">
      <div
        className={`flex items-center rounded-xl overflow-hidden border transition-colors ${surfaceCls}`}
      >
        <button
          type="button"
          disabled={!canPrev}
          onClick={() => stepBy(-1)}
          aria-label="Easier difficulty"
          className="w-12 shrink-0 h-12 rounded-l-xl flex items-center justify-center border-r border-white/[0.08] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
        >
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.3"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="15 18 9 12 15 6" />
          </svg>
        </button>

        <div
          aria-live="polite"
          aria-atomic="true"
          className="flex-1 min-w-0 flex items-center justify-center gap-2 px-2"
        >
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${DIFF_DOT_COLORS[active.difficulty]}`}
            aria-hidden="true"
          />
          <span className={`text-sm font-bold truncate ${tonalText}`}>
            {active.difficulty}
          </span>{" "}
          <span className="px-1.5 py-0.5 rounded bg-black/35 text-xs sc-mono tabular-nums font-semibold text-[#F8FAFC] leading-none shrink-0">
            Lv {active.meter}
          </span>
        </div>

        <button
          type="button"
          disabled={!canNext}
          onClick={() => stepBy(1)}
          aria-label="Harder difficulty"
          className="w-12 shrink-0 h-12 rounded-r-xl flex items-center justify-center border-l border-white/[0.08] cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
        >
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.3"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="9 18 15 12 9 6" />
          </svg>
        </button>
      </div>

      {charts.length > 1 && (
        <div
          aria-hidden="true"
          className="flex items-center justify-center gap-2"
        >
          {charts.map((opt, i) => {
            const isActive = i === idx;
            return (
              <span
                key={opt.difficulty}
                className={`h-1.5 rounded-full transition-all ${
                  isActive
                    ? `w-5 ${DIFF_DOT_COLORS[opt.difficulty]}`
                    : "w-1.5 bg-white/[0.2]"
                }`}
              />
            );
          })}
        </div>
      )}
    </div>
  );
}
