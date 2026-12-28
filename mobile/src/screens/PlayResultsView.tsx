import { useState } from "react";
import {
  GRADE_COLORS,
  computeSuggestedAudioOffsetMs,
  formatSignedOffsetMs,
} from "@chart/chartConstants";
import { JUDGMENT_META, type GameSummary, type Judgment } from "@chart/GameEngine";
import type { DifficultyName } from "@chart/SmParser";
import { CheckIcon, RestartIcon, ShareIcon } from "../components/Icons";

export interface PlayResultsViewProps {
  songTitle: string;
  difficulty: DifficultyName;
  meter: number;
  summary: GameSummary;
  audioOffsetMs: number;
  autoplay: boolean;
  isNewBest: boolean;
  exporting?: boolean;
  onApplySuggestedOffset?: (nextOffsetMs: number) => void;
  onPlayAgain: () => void;
  onExportSm: () => void;
  onExitLibrary: () => void;
}

const JUDGMENT_ROWS: readonly Judgment[] = [
  "marvelous",
  "perfect",
  "great",
  "good",
  "miss",
];

export function PlayResultsView({
  songTitle,
  difficulty,
  meter,
  summary,
  audioOffsetMs,
  autoplay,
  isNewBest,
  exporting = false,
  onApplySuggestedOffset,
  onPlayAgain,
  onExportSm,
  onExitLibrary,
}: PlayResultsViewProps) {
  // Freeze the run's starting offset so applying calibration does not double-add meanOffsetMs.
  const [runOffsetMs] = useState<number>(audioOffsetMs);
  const [appliedOffsetMs, setAppliedOffsetMs] = useState<number | null>(null);

  const suggestedOffsetMs =
    !autoplay && onApplySuggestedOffset
      ? computeSuggestedAudioOffsetMs(runOffsetMs, summary.meanOffsetMs)
      : null;
  const showCalibrationButton =
    suggestedOffsetMs !== null && suggestedOffsetMs !== runOffsetMs;
  const calibrationApplied =
    appliedOffsetMs !== null && appliedOffsetMs === suggestedOffsetMs;

  const maxBarCount = Math.max(
    1,
    summary.counts.marvelous,
    summary.counts.perfect,
    summary.counts.great,
    summary.counts.good,
    summary.counts.miss,
  );

  return (
    <div
      role="dialog"
      aria-label="Play results"
      className="absolute inset-0 z-30 bg-[#06080C]/95 backdrop-blur-md flex flex-col overflow-hidden"
    >
      {/* Header */}
      <header className="px-4 pt-safe-top pb-2 text-center shrink-0">
        <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-full bg-white/[0.06] border border-white/[0.1] text-[11px] font-bold uppercase tracking-wider text-[#CBD5E1] sc-mono">
          <span>{autoplay ? "AUTOPLAY" : `${difficulty.toUpperCase()} · ${meter}`}</span>
        </div>
        <h1 className="text-[19px] font-bold text-[#F8FAFC] truncate mt-1.5">
          {songTitle}
        </h1>
      </header>

      {/* Scrollable results body */}
      <div className="flex-1 min-h-0 sc-scroll px-4 py-3 space-y-4">
        {/* Hero Grade & Accuracy */}
        <section className="rounded-3xl bg-[#0C1019] border border-white/[0.1] px-5 py-5 flex items-center justify-between gap-4">
          <div className="flex items-center gap-4 min-w-0">
            <div
              className={`w-20 h-20 rounded-2xl border-2 flex items-center justify-center text-[48px] font-black leading-none shrink-0 shadow-lg ${GRADE_COLORS[summary.grade]}`}
            >
              {summary.grade}
            </div>
            <div className="min-w-0">
              <div className="text-[34px] font-black text-[#F8FAFC] sc-mono tabular-nums leading-none">
                {summary.accuracyPct.toFixed(1)}%
              </div>
              <div className="text-[12px] text-[#94A3B8] mt-1 sc-mono tabular-nums">
                Max Combo {summary.maxCombo}
              </div>
            </div>
          </div>

          <div className="flex flex-col items-end gap-1.5 shrink-0">
            {summary.fullCombo && !autoplay && (
              <span className="px-2.5 py-1 rounded-lg bg-[#10B981]/20 border border-[#10B981]/50 text-[#6EE7B7] text-[11px] font-extrabold tracking-wide">
                FULL COMBO
              </span>
            )}
            {isNewBest && !autoplay && (
              <span className="px-2.5 py-1 rounded-lg bg-[#F59E0B]/20 border border-[#F59E0B]/55 text-[#FDE68A] text-[11px] font-extrabold tracking-wide">
                NEW BEST
              </span>
            )}
          </div>
        </section>

        {/* 5-row judgment breakdown */}
        <section
          aria-label="Judgment breakdown"
          className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-2.5"
        >
          {JUDGMENT_ROWS.map((key) => {
            const count = summary.counts[key];
            const meta = JUDGMENT_META[key];
            const pct = Math.round((count / maxBarCount) * 100);
            return (
              <div key={key} className="grid grid-cols-[88px_1fr_44px] items-center gap-3">
                <span
                  className="text-[12px] font-extrabold tracking-wide"
                  style={{ color: meta.color }}
                >
                  {meta.label}
                </span>
                <div className="h-2.5 rounded-full bg-white/[0.06] overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{
                      width: `${count > 0 ? Math.max(4, pct) : 0}%`,
                      backgroundColor: meta.color,
                    }}
                  />
                </div>
                <span className="text-right text-[14px] font-bold sc-mono tabular-nums text-[#F8FAFC]">
                  {count}
                </span>
              </div>
            );
          })}

          <div className="pt-2.5 mt-1 border-t border-white/[0.08] flex items-center justify-between text-[13px] sc-mono tabular-nums">
            <span className="text-[#94A3B8]">
              Holds{" "}
              <strong className="text-[#10B981]">OK {summary.holdOkCount}</strong>
              {" / "}
              <strong className="text-[#FF5C77]">NG {summary.holdNgCount}</strong>
            </span>
            <span className="text-[#94A3B8]">
              Combo <strong className="text-[#F8FAFC]">{summary.maxCombo}</strong>
            </span>
          </div>
        </section>

        {/* Timing offset & one-tap calibration */}
        {!autoplay && summary.meanOffsetMs !== null && (
          <section
            aria-label="Timing offset"
            className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-3"
          >
            <div className="flex items-center justify-between text-[13px]">
              <span className="font-semibold text-[#E2E8F0]">Timing Offset</span>
              <span className="sc-mono tabular-nums text-[#38BDF8] font-bold">
                {formatSignedOffsetMs(summary.meanOffsetMs)}
              </span>
            </div>
            <div className="flex items-center justify-between text-[12px] sc-mono tabular-nums text-[#94A3B8]">
              <span>Early {summary.earlyCount}</span>
              <span>Current {formatSignedOffsetMs(runOffsetMs)}</span>
              <span>Late {summary.lateCount}</span>
            </div>

            {showCalibrationButton && suggestedOffsetMs !== null && (
              <button
                type="button"
                disabled={calibrationApplied}
                onClick={() => {
                  onApplySuggestedOffset?.(suggestedOffsetMs);
                  setAppliedOffsetMs(suggestedOffsetMs);
                }}
                className={`w-full min-h-[48px] rounded-xl border text-[14px] font-semibold inline-flex items-center justify-center gap-2 cursor-pointer transition ${
                  calibrationApplied
                    ? "bg-[#10B981]/20 border-[#10B981]/50 text-[#6EE7B7]"
                    : "bg-[#131927] border-[#38BDF8]/55 text-[#7DD3FC] active:scale-[0.985]"
                }`}
              >
                {calibrationApplied ? (
                  <>
                    <CheckIcon />
                    <span>Applied {formatSignedOffsetMs(suggestedOffsetMs)} Calibration</span>
                  </>
                ) : (
                  <span>
                    Apply {formatSignedOffsetMs(suggestedOffsetMs)} Calibration
                  </span>
                )}
              </button>
            )}
          </section>
        )}
      </div>

      {/* Big bottom thumb action buttons */}
      <footer className="px-4 pt-2 pb-safe-nav space-y-2.5 shrink-0 bg-gradient-to-t from-[#06080C] via-[#06080C] to-transparent">
        <button
          type="button"
          onClick={onPlayAgain}
          className="btn-accent w-full h-[52px] rounded-2xl text-[16px] font-bold inline-flex items-center justify-center gap-2 cursor-pointer"
        >
          <RestartIcon />
          <span>Play Again</span>
        </button>

        <div className="grid grid-cols-2 gap-2.5">
          <button
            type="button"
            disabled={exporting}
            onClick={onExportSm}
            className="h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
          >
            <ShareIcon />
            <span>{exporting ? "Exporting..." : "Export .sm"}</span>
          </button>
          <button
            type="button"
            onClick={onExitLibrary}
            className="h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#E2E8F0] inline-flex items-center justify-center cursor-pointer"
          >
            Library
          </button>
        </div>
      </footer>
    </div>
  );
}
