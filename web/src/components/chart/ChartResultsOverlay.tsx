import { useEffect, useState } from "react";
import {
  clampAudioOffsetMs,
  computeSuggestedAudioOffsetMs,
  DIFFICULTY_STYLES,
  formatSignedOffsetMs,
  formatSpeed,
} from "./chartConstants";
import type { GameSummary, LetterGrade } from "./GameEngine";
import type { DifficultyName } from "./SmParser";

export interface ChartResultsOverlayProps {
  title: string;
  difficulty?: DifficultyName;
  meter?: number;
  speed?: number;
  resultsSummary: GameSummary;
  downloading: boolean;
  nextDifficulty?: { difficulty: DifficultyName; meter: number } | null;
  nextTrackTitle?: string | null;
  audioOffsetMs?: number;
  onApplySuggestedOffset?: (nextOffsetMs: number) => void;
  onPlayAgain: () => void;
  onDownloadZip: () => void;
  onSelectNextDifficulty?: (difficulty: DifficultyName) => void;
  onSelectNextTrack?: () => void;
}

const GRADE_THEME: Record<
  LetterGrade,
  {
    stroke: string;
    text: string;
    glow: string;
    topBar: string;
  }
> = {
  S: {
    stroke: "#38BDF8",
    text: "text-[#38BDF8]",
    glow: "drop-shadow-[0_0_12px_rgba(56,189,248,0.45)]",
    topBar: "from-[#38BDF8] via-[#60A5FA] to-[#38BDF8]/30",
  },
  A: {
    stroke: "#10B981",
    text: "text-[#34D399]",
    glow: "drop-shadow-[0_0_12px_rgba(16,185,129,0.4)]",
    topBar: "from-[#10B981] via-[#34D399] to-[#10B981]/30",
  },
  B: {
    stroke: "#60A5FA",
    text: "text-[#60A5FA]",
    glow: "drop-shadow-[0_0_10px_rgba(96,165,250,0.35)]",
    topBar: "from-[#3B82F6] via-[#60A5FA] to-[#3B82F6]/30",
  },
  C: {
    stroke: "#F59E0B",
    text: "text-[#FBBF24]",
    glow: "drop-shadow-[0_0_10px_rgba(245,158,11,0.35)]",
    topBar: "from-[#F59E0B] via-[#FBBF24] to-[#F59E0B]/30",
  },
  D: {
    stroke: "#FF3B5C",
    text: "text-[#FF5C77]",
    glow: "drop-shadow-[0_0_10px_rgba(255,59,92,0.35)]",
    topBar: "from-[#FF3B5C] via-[#FF5C77] to-[#FF3B5C]/30",
  },
};

const DIFF_DOT_COLORS: Record<DifficultyName, string> = {
  Beginner: "bg-[#38BDF8]",
  Easy: "bg-[#4ADE80]",
  Medium: "bg-[#FBBF24]",
  Hard: "bg-[#FF5C77]",
  Challenge: "bg-[#C084FC]",
};

export function ChartResultsOverlay({
  title,
  difficulty,
  meter,
  speed = 1,
  resultsSummary,
  downloading,
  nextDifficulty,
  nextTrackTitle,
  audioOffsetMs = 0,
  onApplySuggestedOffset,
  onPlayAgain,
  onDownloadZip,
  onSelectNextDifficulty,
  onSelectNextTrack,
}: ChartResultsOverlayProps) {
  const [appliedOffsetMs, setAppliedOffsetMs] = useState<number | null>(null);

  useEffect(() => {
    setAppliedOffsetMs(null);
  }, [resultsSummary]);

  const { counts } = resultsSummary;
  const theme = GRADE_THEME[resultsSummary.grade];

  const currentOffsetMs = Math.round(clampAudioOffsetMs(audioOffsetMs));
  const suggestedOffsetMs = onApplySuggestedOffset
    ? computeSuggestedAudioOffsetMs(currentOffsetMs, resultsSummary.meanOffsetMs)
    : null;
  const showCalibrationAction =
    Boolean(onApplySuggestedOffset) &&
    (appliedOffsetMs !== null ||
      (suggestedOffsetMs !== null && suggestedOffsetMs !== currentOffsetMs));

  const allMarvelous =
    resultsSummary.fullCombo &&
    counts.perfect === 0 &&
    counts.great === 0 &&
    counts.good === 0;
  const allPerfect =
    resultsSummary.fullCombo && counts.great === 0 && counts.good === 0;

  const clearBadge = allMarvelous
    ? {
        label: "ALL MARVELOUS",
        cls: "bg-[#38BDF8]/18 border-[#38BDF8]/55 text-[#7DD3FC]",
      }
    : allPerfect
      ? {
          label: "ALL PERFECT",
          cls: "bg-[#FACC15]/16 border-[#FACC15]/50 text-[#FDE047]",
        }
      : resultsSummary.fullCombo
        ? {
            label: "FULL COMBO",
            cls: "bg-[#10B981]/16 border-[#10B981]/50 text-[#34D399]",
          }
        : null;

  // Circular SVG accuracy dial geometry
  const ringRadius = 29;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const rawAcc = Number.isFinite(resultsSummary.accuracyPct)
    ? resultsSummary.accuracyPct
    : 0;
  const clampedAcc = Math.min(100, Math.max(0, rawAcc));
  const ringOffset = ringCircumference * (1 - clampedAcc / 100);

  const tapTotal =
    counts.marvelous +
    counts.perfect +
    counts.great +
    counts.good +
    counts.miss;
  const hitsTotal = Math.max(0, tapTotal - counts.miss);
  const holdTotal = resultsSummary.holdOkCount + resultsSummary.holdNgCount;
  const earlyLateTotal = resultsSummary.earlyCount + resultsSummary.lateCount;
  const earlyPct =
    earlyLateTotal > 0
      ? (resultsSummary.earlyCount / earlyLateTotal) * 100
      : 50;

  const meanMs = resultsSummary.meanOffsetMs;
  const timingReadout =
    meanMs === null || !Number.isFinite(meanMs)
      ? { label: "Avg Timing", value: "--", cls: "text-[#64748B]" }
      : Math.abs(meanMs) < 1
        ? { label: "Avg Timing", value: "On beat", cls: "text-[#34D399]" }
        : {
            label: "Avg Timing",
            value: formatSignedOffsetMs(meanMs),
            cls:
              Math.abs(meanMs) <= 10
                ? "text-[#34D399]"
                : meanMs < 0
                  ? "text-[#7DD3FC]"
                  : "text-[#FBBF24]",
          };

  const judgmentRows = [
    {
      label: "Marvelous",
      count: counts.marvelous,
      barColor: "bg-[#38BDF8]",
      numColor: "text-[#38BDF8]",
    },
    {
      label: "Perfect",
      count: counts.perfect,
      barColor: "bg-[#FACC15]",
      numColor: "text-[#FACC15]",
    },
    {
      label: "Great",
      count: counts.great,
      barColor: "bg-[#10B981]",
      numColor: "text-[#34D399]",
    },
    {
      label: "Good",
      count: counts.good,
      barColor: "bg-[#60A5FA]",
      numColor: "text-[#60A5FA]",
    },
    {
      label: "Miss",
      count: counts.miss,
      barColor: "bg-[#FF3B5C]",
      numColor: counts.miss > 0 ? "text-[#FF5C77]" : "text-[#64748B]",
    },
  ] as const;

  const showNextDiff = Boolean(nextDifficulty && onSelectNextDifficulty);
  const showNextTrack = Boolean(nextTrackTitle && onSelectNextTrack);

  return (
    <div
      role="region"
      aria-label="Chart completion results"
      className="absolute inset-0 z-20 bg-[#06080C]/88 backdrop-blur-md flex items-center justify-center p-2.5 sm:p-4 overflow-y-auto"
    >
      <div className="my-auto w-full max-w-[432px] rounded-2xl bg-gradient-to-b from-[#111726] to-[#0B0F19] border border-white/[0.12] shadow-[0_28px_72px_-16px_rgba(0,0,0,0.94)] overflow-hidden">
        {/* Grade-accented machined top hairline */}
        <div
          aria-hidden="true"
          className={`h-[2px] w-full bg-gradient-to-r ${theme.topBar}`}
        />

        <div className="p-3.5 sm:p-4 space-y-3">
          {/* Header: Status + Song + Difficulty | Circular Accuracy Ring & Grade */}
          <div className="flex items-center justify-between gap-3">
            <div className="min-w-0 flex-1 space-y-1.5">
              <div className="flex flex-wrap items-center gap-1.5">
                {clearBadge ? (
                  <span
                    className={`px-2 py-0.5 rounded-md border text-[11px] font-bold sc-mono tracking-wide leading-tight ${clearBadge.cls}`}
                  >
                    {clearBadge.label}
                  </span>
                ) : (
                  <span className="text-xs font-semibold text-[#94A3B8]">
                    Song Clear
                  </span>
                )}
                {difficulty && (
                  <span
                    className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border text-[11px] font-semibold leading-tight ${DIFFICULTY_STYLES[difficulty].active}`}
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${DIFF_DOT_COLORS[difficulty]}`}
                      aria-hidden="true"
                    />
                    <span>{difficulty}</span>
                    {meter !== undefined && (
                      <span className="sc-mono opacity-85">Lv {meter}</span>
                    )}
                  </span>
                )}
                {Math.abs(speed - 1) > 0.01 && (
                  <span className="px-1.5 py-0.5 rounded-md bg-white/[0.05] border border-white/[0.1] text-[11px] sc-mono text-[#CBD5E1] leading-tight">
                    {formatSpeed(speed)}
                  </span>
                )}
              </div>

              <h3 className="text-[15px] sm:text-base font-bold tracking-tight text-[#F8FAFC] truncate">
                {title}
              </h3>
            </div>

            {/* Machined Circular SVG Accuracy Dial + Grade */}
            <div
              role="img"
              className="relative w-[66px] h-[66px] sm:w-[72px] sm:h-[72px] shrink-0 flex items-center justify-center"
              aria-label={`Grade ${resultsSummary.grade}, ${clampedAcc.toFixed(1)} percent accuracy`}
            >
              <svg
                viewBox="0 0 72 72"
                className="w-full h-full -rotate-90"
                aria-hidden="true"
              >
                <circle
                  cx="36"
                  cy="36"
                  r={ringRadius}
                  fill="rgba(7, 10, 16, 0.72)"
                  stroke="rgba(255, 255, 255, 0.09)"
                  strokeWidth="5"
                />
                <circle
                  cx="36"
                  cy="36"
                  r={ringRadius}
                  fill="none"
                  stroke={theme.stroke}
                  strokeWidth="5"
                  strokeLinecap="round"
                  strokeDasharray={ringCircumference}
                  strokeDashoffset={ringOffset}
                />
              </svg>
              <span
                aria-hidden="true"
                className={`absolute inset-0 flex items-center justify-center text-2xl sm:text-[28px] font-black sc-mono leading-none ${theme.text} ${theme.glow}`}
              >
                {resultsSummary.grade}
              </span>
            </div>
          </div>

          {/* 3-Column Headline Telemetry Strip */}
          <div className="grid grid-cols-3 rounded-xl bg-[#080B13]/90 border border-white/[0.07] divide-x divide-white/[0.07]">
            <div className="px-2.5 py-2 text-center">
              <div className="text-[11px] font-medium text-[#94A3B8]">
                Accuracy
              </div>
              <div className="text-base sm:text-lg font-extrabold sc-mono tabular-nums text-[#F8FAFC] leading-tight mt-0.5">
                {clampedAcc.toFixed(1)}%
              </div>
            </div>
            <div className="px-2.5 py-2 text-center">
              <div className="text-[11px] font-medium text-[#94A3B8]">
                Max Combo
              </div>
              <div className="text-base sm:text-lg font-extrabold sc-mono tabular-nums text-[#F8FAFC] leading-tight mt-0.5">
                {resultsSummary.maxCombo}
                {resultsSummary.totalNotes > 0 && (
                  <span className="text-[11px] font-medium text-[#64748B]">
                    /{resultsSummary.totalNotes}
                  </span>
                )}
              </div>
            </div>
            <div className="px-2.5 py-2 text-center">
              <div className="text-[11px] font-medium text-[#94A3B8]">
                {timingReadout.label}
              </div>
              <div
                className={`text-sm sm:text-base font-bold sc-mono tabular-nums leading-tight mt-1 ${timingReadout.cls}`}
              >
                {timingReadout.value}
              </div>
            </div>
          </div>

          {/* Stacked Proportional Judgment Distribution Bar + 2x3 Crisp Grid */}
          <div className="space-y-2">
            {tapTotal > 0 && (
              <div
                aria-hidden="true"
                className="w-full h-1.5 rounded-full bg-white/[0.06] overflow-hidden flex gap-[1px]"
              >
                {judgmentRows.map((row) =>
                  row.count > 0 ? (
                    <div
                      key={row.label}
                      className={`h-full ${row.barColor}`}
                      style={{ width: `${(row.count / tapTotal) * 100}%` }}
                    />
                  ) : null,
                )}
              </div>
            )}

            <div className="grid grid-cols-2 gap-1.5 text-xs">
              {judgmentRows.map((row) => (
                <div
                  key={row.label}
                  className="flex items-center justify-between gap-2 rounded-lg bg-[#080B13]/85 border border-white/[0.06] px-2.5 py-1.5"
                >
                  <span className="flex items-center gap-2 text-[#CBD5E1] font-medium">
                    <span
                      className={`w-[3px] h-3.5 rounded-full shrink-0 ${row.barColor}`}
                      aria-hidden="true"
                    />
                    <span>{row.label}</span>
                  </span>
                  <span
                    className={`sc-mono tabular-nums font-bold ${row.numColor}`}
                  >
                    {row.count}
                  </span>
                </div>
              ))}

              {/* 6th Balanced Cell: Holds (when present) or Notes Hit */}
              <div className="flex items-center justify-between gap-2 rounded-lg bg-[#080B13]/85 border border-white/[0.06] px-2.5 py-1.5">
                {holdTotal > 0 ? (
                  <>
                    <span className="flex items-center gap-2 text-[#CBD5E1] font-medium">
                      <span
                        className="w-[3px] h-3.5 rounded-full shrink-0 bg-[#34D399]"
                        aria-hidden="true"
                      />
                      <span>Holds</span>
                    </span>
                    <span className="sc-mono tabular-nums font-bold">
                      <span className="text-[#34D399]">
                        {resultsSummary.holdOkCount} OK
                      </span>
                      {resultsSummary.holdNgCount > 0 && (
                        <span className="text-[#FF5C77] ml-1.5">
                          {resultsSummary.holdNgCount} NG
                        </span>
                      )}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="flex items-center gap-2 text-[#CBD5E1] font-medium">
                      <span
                        className="w-[3px] h-3.5 rounded-full shrink-0 bg-[#94A3B8]"
                        aria-hidden="true"
                      />
                      <span>Notes Hit</span>
                    </span>
                    <span className="sc-mono tabular-nums font-bold text-[#F8FAFC]">
                      {hitsTotal}
                      <span className="text-[#64748B] font-medium">
                        /{tapTotal}
                      </span>
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          {/* Early / Late Visual Timing Balance */}
          {earlyLateTotal > 0 && (
            <div className="rounded-lg bg-[#080B13]/85 border border-white/[0.06] px-2.5 py-1.5 space-y-1">
              <div className="flex items-center justify-between text-[11px] sc-mono tabular-nums">
                <span className="text-[#7DD3FC] font-semibold">
                  Early {resultsSummary.earlyCount}
                </span>
                <span className="text-[#94A3B8] text-[10px]">
                  Timing Balance
                </span>
                <span className="text-[#FBBF24] font-semibold">
                  Late {resultsSummary.lateCount}
                </span>
              </div>
              <div
                aria-hidden="true"
                className="relative h-1.5 w-full rounded-full bg-white/[0.08] overflow-hidden flex"
              >
                <div
                  className="h-full bg-[#38BDF8]"
                  style={{ width: `${earlyPct}%` }}
                />
                <div
                  className="h-full bg-[#F59E0B]"
                  style={{ width: `${100 - earlyPct}%` }}
                />
                <div className="absolute left-1/2 top-0 bottom-0 w-[2px] -translate-x-1/2 bg-[#06080C]" />
              </div>
            </div>
          )}

          {/* Optional One-Tap Audio Offset Calibration */}
          {showCalibrationAction && (
            appliedOffsetMs !== null ? (
              <button
                type="button"
                disabled
                aria-live="polite"
                className="w-full h-8 px-2.5 rounded-lg border border-[#10B981]/40 bg-[#10B981]/12 text-[#6EE7B7] text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-default"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="20 6 9 17 4 12" />
                </svg>
                <span>Applied ({formatSignedOffsetMs(appliedOffsetMs)})</span>
              </button>
            ) : suggestedOffsetMs !== null ? (
              <button
                type="button"
                onClick={() => {
                  if (!onApplySuggestedOffset) return;
                  onApplySuggestedOffset(suggestedOffsetMs);
                  setAppliedOffsetMs(suggestedOffsetMs);
                }}
                className="w-full h-8 px-2.5 rounded-lg border border-[#38BDF8]/40 bg-[#38BDF8]/10 hover:bg-[#38BDF8]/18 hover:border-[#38BDF8]/70 text-[#BAE6FD] text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer transition"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <circle cx="12" cy="12" r="9" />
                  <polyline points="12 7 12 12 15.5 14" />
                </svg>
                <span>
                  Apply {formatSignedOffsetMs(suggestedOffsetMs)} calibration
                </span>
              </button>
            ) : null
          )}

          {/* Primary Actions */}
          <div className="space-y-1.5 pt-0.5">
            <div className="grid grid-cols-2 gap-2 text-[13px]">
              <button
                type="button"
                onClick={onPlayAgain}
                className="btn-accent h-10 rounded-xl font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="1 4 1 10 7 10" />
                  <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                </svg>
                <span>Play Again</span>
              </button>
              <button
                type="button"
                disabled={downloading}
                onClick={onDownloadZip}
                title="Export this song & chart folder (.zip) for StepMania"
                className="h-10 rounded-xl sc-card-elev text-[#F8FAFC] hover:border-[#38BDF8] font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-60 transition"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="7 10 12 15 17 10" />
                  <line x1="12" y1="15" x2="12" y2="3" />
                </svg>
                <span>{downloading ? "Exporting…" : "Export Chart"}</span>
              </button>
            </div>

            {/* Smart Contextual Next Step */}
            {(showNextDiff || showNextTrack) && (
              <div
                className={
                  showNextDiff && showNextTrack
                    ? "grid grid-cols-2 gap-2"
                    : "flex"
                }
              >
                {showNextDiff && nextDifficulty && onSelectNextDifficulty && (
                  <button
                    type="button"
                    onClick={() =>
                      onSelectNextDifficulty(nextDifficulty.difficulty)
                    }
                    className="flex-1 min-w-0 h-9 px-2.5 rounded-lg border border-white/[0.1] bg-white/[0.03] hover:bg-white/[0.07] hover:border-white/[0.2] text-xs font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 truncate cursor-pointer transition"
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[nextDifficulty.difficulty]}`}
                      aria-hidden="true"
                    />
                    <span className="truncate">
                      Try {nextDifficulty.difficulty} Lv {nextDifficulty.meter}
                    </span>
                  </button>
                )}
                {showNextTrack && nextTrackTitle && onSelectNextTrack && (
                  <button
                    type="button"
                    onClick={onSelectNextTrack}
                    aria-label={`Next song: ${nextTrackTitle}`}
                    title={`Next song: ${nextTrackTitle}`}
                    className="flex-1 min-w-0 h-9 px-2.5 rounded-lg border border-white/[0.1] bg-white/[0.03] hover:bg-white/[0.07] hover:border-white/[0.2] text-xs font-semibold text-[#CBD5E1] hover:text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition"
                  >
                    <span>Next Song</span>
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
                      className="shrink-0"
                    >
                      <polyline points="9 18 15 12 9 6" />
                    </svg>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
