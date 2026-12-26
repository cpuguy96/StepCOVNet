import { formatSignedOffsetMs, GRADE_COLORS } from "./chartConstants";
import type { GameSummary } from "./GameEngine";

export interface ChartResultsOverlayProps {
  title: string;
  resultsSummary: GameSummary;
  downloading: boolean;
  onPlayAgain: () => void;
  onDownloadZip: () => void;
}

export function ChartResultsOverlay({
  title,
  resultsSummary,
  downloading,
  onPlayAgain,
  onDownloadZip,
}: ChartResultsOverlayProps) {
  return (
    <div className="absolute inset-0 z-20 bg-[#070A10]/90 backdrop-blur-sm flex items-center justify-center p-2.5 sm:p-4">
      <div className="w-full max-w-sm rounded-2xl bg-[#111622] border border-[#26334A] p-3 sm:p-3.5 space-y-2 sm:space-y-2.5 shadow-2xl">
        <div className="flex items-center justify-between gap-2.5">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-wider text-[#94A3B8] font-semibold">
                Song Clear
              </span>
              {resultsSummary.fullCombo && (
                <span className="px-1.5 py-0.5 rounded bg-[#38BDF8]/15 border border-[#38BDF8]/45 text-[#38BDF8] text-[9px] font-bold sc-mono tracking-wide leading-none">
                  FULL COMBO
                </span>
              )}
            </div>
            <div className="text-xs sm:text-sm font-bold text-[#F8FAFC] truncate max-w-[215px]">
              {title}
            </div>
            <div className="text-[11px] sm:text-xs sc-mono text-[#CBD5E1]">
              {resultsSummary.accuracyPct.toFixed(1)}% · Max Combo{" "}
              {resultsSummary.maxCombo}
            </div>
          </div>
          <div
            className={`w-10 h-10 sm:w-11 sm:h-11 rounded-xl border flex items-center justify-center text-xl sm:text-2xl font-black sc-mono shrink-0 ${GRADE_COLORS[resultsSummary.grade]}`}
          >
            {resultsSummary.grade}
          </div>
        </div>

        <div className="grid grid-cols-5 gap-1 text-center text-[10px] sc-mono">
          <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
            <div className="text-[#38BDF8] font-bold">
              {resultsSummary.counts.marvelous}
            </div>
            <div className="text-[#94A3B8]">Marv</div>
          </div>
          <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
            <div className="text-[#FACC15] font-bold">
              {resultsSummary.counts.perfect}
            </div>
            <div className="text-[#94A3B8]">Perf</div>
          </div>
          <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
            <div className="text-[#10B981] font-bold">
              {resultsSummary.counts.great}
            </div>
            <div className="text-[#94A3B8]">Great</div>
          </div>
          <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
            <div className="text-[#60A5FA] font-bold">
              {resultsSummary.counts.good}
            </div>
            <div className="text-[#94A3B8]">Good</div>
          </div>
          <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
            <div className="text-[#FF3B5C] font-bold">
              {resultsSummary.counts.miss}
            </div>
            <div className="text-[#94A3B8]">Miss</div>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 px-2 py-1 rounded-lg bg-[#0B0F18]/80 border border-[#1F293B] text-[10px] sm:text-[11px] sc-mono text-[#94A3B8]">
          <span>
            Early{" "}
            <span className="text-[#38BDF8] font-semibold">
              {resultsSummary.earlyCount}
            </span>{" "}
            / Late{" "}
            <span className="text-[#F59E0B] font-semibold">
              {resultsSummary.lateCount}
            </span>
          </span>
          {resultsSummary.meanOffsetMs !== null && (
            <span>
              Offset{" "}
              <span className="text-[#E2E8F0] font-semibold">
                {formatSignedOffsetMs(resultsSummary.meanOffsetMs)}
              </span>
            </span>
          )}
          {resultsSummary.holdOkCount + resultsSummary.holdNgCount > 0 && (
            <span>
              OK{" "}
              <span className="text-[#10B981] font-semibold">
                {resultsSummary.holdOkCount}
              </span>{" "}
              / NG{" "}
              <span className="text-[#FF3B5C] font-semibold">
                {resultsSummary.holdNgCount}
              </span>
            </span>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2 text-xs">
          <button
            type="button"
            onClick={onPlayAgain}
            className="btn-accent py-1.5 sm:py-2 rounded-lg font-semibold cursor-pointer"
          >
            Play Again
          </button>
          <button
            type="button"
            disabled={downloading}
            onClick={onDownloadZip}
            title="Export this song & chart folder (.zip) for StepMania"
            className="py-1.5 sm:py-2 rounded-lg sc-card-elev text-[#F8FAFC] hover:border-[#38BDF8] font-semibold cursor-pointer disabled:opacity-60"
          >
            {downloading ? "Exporting…" : "Export Chart"}
          </button>
        </div>
      </div>
    </div>
  );
}
