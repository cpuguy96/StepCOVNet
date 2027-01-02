import {
  DIFF_TONAL_TEXT,
  DIFFICULTY_STYLES,
  MOBILE_DIFF_LABELS,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface DifficultyStripProps {
  charts: ReadonlyArray<DifficultyChoice>;
  selected: DifficultyName;
  onSelect: (difficulty: DifficultyName) => void;
  ariaLabel?: string;
}

/**
 * Desktop-native 1-click single-row horizontal difficulty bar (Beg / Lv 1 .. Chal / Lv 9).
 * Avoids multi-row card walls and 4-click mobile stepping on fine-pointer screens,
 * keeping 0px layout shift and separated Difficulty + mono Lv rating.
 */
export function DifficultyStrip({
  charts,
  selected,
  onSelect,
  ariaLabel = "Difficulty",
}: DifficultyStripProps) {
  if (charts.length === 0) return null;

  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className="grid gap-1 p-1 rounded-xl bg-[#070A10] border border-white/[0.14]"
      style={{
        gridTemplateColumns: `repeat(${charts.length}, minmax(0, 1fr))`,
      }}
    >
      {charts.map((opt) => {
        const isActive = opt.difficulty === selected;
        const tone = DIFFICULTY_STYLES[opt.difficulty];
        const tonalText = DIFF_TONAL_TEXT[opt.difficulty];
        const shortLabel = MOBILE_DIFF_LABELS[opt.difficulty];
        return (
          <button
            key={opt.difficulty}
            type="button"
            aria-pressed={isActive}
            title={
              shortLabel !== opt.difficulty
                ? `${opt.difficulty} (Lv ${opt.meter})`
                : undefined
            }
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onSelect(opt.difficulty);
            }}
            className={`py-1.5 px-1 rounded-lg border text-center cursor-pointer transition flex flex-col items-center justify-center leading-tight min-w-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
              isActive
                ? `${tone.active} font-semibold`
                : "border-transparent text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.04] font-medium"
            }`}
          >
            <span
              className={`text-xs truncate max-w-full ${
                isActive ? tonalText : ""
              }`}
            >
              {shortLabel}
            </span>
            <span
              className={`sc-mono tabular-nums text-xs mt-0.5 whitespace-nowrap ${
                isActive ? "text-[#F8FAFC]" : "text-[#94A3B8]"
              }`}
            >
              Lv {opt.meter}
            </span>
          </button>
        );
      })}
    </div>
  );
}
