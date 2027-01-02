import { useRef, useState } from "react";
import { BENCHMARK_DATA } from "../data/benchmarks.generated";
import {
  COMPARISON_VIEWS,
  PIPELINE_STAGES,
  type ComparisonView,
} from "./benchmarkData";
import { StageVisual } from "./PipelineStageVisual";

function HeroComparisonGraph() {
  const [viewId, setViewId] = useState<ComparisonView["id"]>("timing");
  const benchTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const activeView =
    COMPARISON_VIEWS.find((v) => v.id === viewId) ?? COMPARISON_VIEWS[0];

  const handleBenchTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) {
      return;
    }
    let target: number | null = null;
    if (e.key === "ArrowRight") target = (idx + 1) % COMPARISON_VIEWS.length;
    else if (e.key === "ArrowLeft")
      target = (idx - 1 + COMPARISON_VIEWS.length) % COMPARISON_VIEWS.length;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = COMPARISON_VIEWS.length - 1;
    if (target === null) return;
    e.preventDefault();
    setViewId(COMPARISON_VIEWS[target].id);
    benchTabRefs.current[target]?.focus({ preventScroll: true });
  };

  const {
    beatSyncPct,
    onBeatTimingPct,
    unseenTimingRange,
    playabilityErrors,
  } = BENCHMARK_DATA;

  return (
    <section
      id="benchmarks"
      className="space-y-5 scroll-mt-32 min-[900px]:scroll-mt-24"
      aria-label="Benchmark performance compared to prior systems"
    >
      <div className="flex flex-col xl:flex-row xl:items-end justify-between gap-4">
        <div className="min-w-0 space-y-1">
          <h2 className="sc-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-[#F8FAFC]">
            Performance vs. prior systems
          </h2>
          <p className="text-sm text-[#94A3B8]">
            Head-to-head results against published rhythm-chart generators on the same benchmark split.
          </p>
        </div>

        {/* Segmented Metric View Switcher (3-col pill grid on narrow phones so Unseen Packs never orphans onto row 2) */}
        <div
          role="tablist"
          aria-label="Benchmark comparison views"
          className="grid grid-cols-3 sm:inline-flex sm:flex-nowrap w-full sm:w-auto shrink-0 items-stretch sm:items-center p-1 rounded-xl bg-[#0A0E16] border border-white/[0.09] self-stretch sm:self-start xl:self-auto"
        >
          {COMPARISON_VIEWS.map((view, idx) => {
            const selected = view.id === activeView.id;
            return (
              <button
                key={view.id}
                ref={(el) => {
                  benchTabRefs.current[idx] = el;
                }}
                type="button"
                role="tab"
                id={`bench-tab-${view.id}`}
                tabIndex={selected ? 0 : -1}
                aria-selected={selected}
                aria-controls="bench-chart-panel"
                onClick={() => setViewId(view.id)}
                onKeyDown={(e) => handleBenchTabKeyDown(e, idx)}
                className={
                  selected
                    ? "min-h-[44px] lg:min-h-0 px-1.5 min-[360px]:px-2.5 sm:px-3 py-1.5 rounded-lg bg-[#1E293B] text-[#F8FAFC] text-xs font-semibold leading-tight text-center inline-flex items-center justify-center border border-white/[0.16] shadow-sm transition cursor-pointer sm:whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                    : "min-h-[44px] lg:min-h-0 px-1.5 min-[360px]:px-2.5 sm:px-3 py-1.5 rounded-lg text-[#94A3B8] hover:text-[#E2E8F0] text-xs font-medium leading-tight text-center inline-flex items-center justify-center border border-transparent transition cursor-pointer sm:whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                }
              >
                {view.tabLabel}
              </button>
            );
          })}
        </div>
      </div>

      {/* Flagship Comparison Chart Instrument */}
      <div
        id="bench-chart-panel"
        role="tabpanel"
        aria-labelledby={`bench-tab-${activeView.id}`}
        className="sc-instrument rounded-2xl overflow-hidden"
      >
        {/* Chart Header */}
        <div className="px-5 py-4 border-b border-white/[0.08] bg-[#0A0E16] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-0.5 min-w-0">
            <h3 className="sc-display text-base font-semibold tracking-[-0.01em] text-[#F8FAFC] text-balance">
              {activeView.title}
            </h3>
            <p className="text-xs sm:text-sm text-[#94A3B8]">
              {activeView.subtitle}
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0 self-start sm:self-center">
            <span className="sc-mono text-xs px-2.5 py-1 rounded-md bg-[#10B981]/[0.12] border border-[#10B981]/35 text-[#34D399] font-semibold tabular-nums whitespace-nowrap">
              {activeView.deltaHighlight}
            </span>
          </div>
        </div>

        {/* Plot Area */}
        <div className="p-4 sm:p-6 bg-[#06080E] space-y-4">
          <div className="px-3.5 flex items-center justify-between text-xs sc-mono text-[#94A3B8]">
            <span>Model</span>
            <span>{activeView.metricLabel}</span>
          </div>

          <div
            className="space-y-2.5 sm:min-h-[346px] flex flex-col justify-start"
            role="list"
            aria-label={activeView.title}
          >
            {activeView.bars.map((bar) => {
              const pct = Math.max(
                0,
                Math.min(100, (bar.value / activeView.maxScale) * 100),
              );
              const barColor = bar.featured
                ? "bg-gradient-to-r from-[#2563EB] to-[#38BDF8]"
                : bar.secondaryStepCov
                  ? "bg-[#E2E8F0]/80"
                  : "bg-[#475569]";
              const isZeroWin = Boolean(bar.featured && bar.value === 0);

              return (
                <div
                  key={bar.id}
                  role="listitem"
                  className={
                    isZeroWin
                      ? "rounded-xl px-3.5 py-3 bg-[#10B981]/[0.07] border border-[#10B981]/30 grid grid-cols-1 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)_3.75rem] gap-2 sm:gap-4 items-center"
                      : bar.featured
                        ? "rounded-xl px-3.5 py-3 bg-[#38BDF8]/[0.07] border border-[#38BDF8]/30 grid grid-cols-1 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)_3.75rem] gap-2 sm:gap-4 items-center"
                        : "rounded-xl px-3.5 py-2.5 bg-[#0A0E16]/70 border border-white/[0.06] grid grid-cols-1 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)_3.75rem] gap-2 sm:gap-4 items-center"
                  }
                >
                  {/* Model label & score (mobile shows score inline on top-right) */}
                  <div className="flex items-baseline justify-between gap-2 min-w-0">
                    <div className="min-w-0">
                      <div
                        className={`text-sm font-semibold truncate ${
                          bar.featured ? "text-[#F8FAFC]" : "text-[#CBD5E1]"
                        }`}
                      >
                        {bar.label}
                      </div>
                      <div className="text-xs text-[#94A3B8] truncate">
                        {bar.sublabel}
                      </div>
                    </div>
                    <span
                      className={`sm:hidden sc-mono text-sm font-bold tabular-nums shrink-0 ${
                        isZeroWin
                          ? "text-[#34D399]"
                          : bar.featured
                            ? "text-[#38BDF8]"
                            : "text-[#CBD5E1]"
                      }`}
                    >
                      {bar.displayValue}
                    </span>
                  </div>

                  {/* Proportional Bar Track with subtle scale gridlines */}
                  <div className="relative h-7 rounded-md bg-[#0B0F18] border border-white/[0.06] overflow-hidden flex items-center">
                    {activeView.ticks.slice(1, -1).map((tick) => (
                      <div
                        key={tick.pos}
                        aria-hidden="true"
                        style={{ left: `${tick.pos}%` }}
                        className="absolute inset-y-0 w-px bg-white/[0.06] pointer-events-none"
                      />
                    ))}

                    {bar.value > 0 ? (
                      <div
                        aria-hidden="true"
                        style={{ width: `${pct}%` }}
                        className={`h-full rounded-r-md ${barColor} transition-[width] duration-300 ease-out`}
                      />
                    ) : (
                      <div className="flex items-center gap-2 pl-2">
                        <span
                          className="w-1 h-4 rounded-full bg-[#10B981]"
                          aria-hidden="true"
                        />
                        {bar.zeroBadge && (
                          <span className="sc-mono text-xs font-semibold text-[#34D399]">
                            {bar.zeroBadge}
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Desktop right-aligned tabular score */}
                  <div className="hidden sm:block text-right">
                    <span
                      className={`sc-mono text-sm font-bold tabular-nums whitespace-nowrap ${
                        isZeroWin
                          ? "text-[#34D399]"
                          : bar.featured
                            ? "text-[#38BDF8]"
                            : bar.secondaryStepCov
                              ? "text-[#F8FAFC]"
                              : "text-[#94A3B8]"
                      }`}
                    >
                      {bar.displayValue}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Mathematically Aligned Horizontal Axis Scale */}
          <div
            aria-hidden="true"
            className="px-3.5 grid grid-cols-1 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)_3.75rem] gap-2 sm:gap-4 pt-0.5"
          >
            <div className="hidden sm:block" />
            <div className="relative h-4 sc-mono text-xs text-[#94A3B8] tabular-nums">
              {activeView.ticks.map((tick) => {
                const alignClass =
                  tick.pos === 0
                    ? "left-0"
                    : tick.pos === 100
                      ? "right-0"
                      : "-translate-x-1/2";
                return (
                  <span
                    key={tick.label}
                    style={
                      tick.pos === 100 ? undefined : { left: `${tick.pos}%` }
                    }
                    className={`absolute top-0 ${alignClass}`}
                  >
                    {tick.label}
                  </span>
                );
              })}
            </div>
            <div className="hidden sm:block" />
          </div>

          {/* Apples-to-Apples Methodology Footnote */}
          <p className="text-xs text-[#94A3B8] leading-relaxed pt-2.5 border-t border-white/[0.06] sm:min-h-[44px]">
            {activeView.footnote}
          </p>
        </div>

        {/* Full-Scale End-to-End Summary Strip (crisp 1px hairlines on both 2x2 mobile & 4-col desktop) */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-px bg-white/[0.07] border-t border-white/[0.08]">
          <div className="px-4 py-3.5 bg-[#0A0E16]">
            <div className="sc-mono text-base sm:text-lg font-bold text-[#F8FAFC] tabular-nums">
              {beatSyncPct}
            </div>
            <div className="text-xs text-[#94A3B8] mt-0.5">
              Raw-audio beat sync
            </div>
          </div>
          <div className="px-4 py-3.5 bg-[#0A0E16]">
            <div className="sc-mono text-base sm:text-lg font-bold text-[#F8FAFC] tabular-nums">
              {onBeatTimingPct}
            </div>
            <div className="text-xs text-[#94A3B8] mt-0.5">
              In-domain timing match
            </div>
          </div>
          <div className="px-4 py-3.5 bg-[#0A0E16]">
            <div className="sc-mono text-base sm:text-lg font-bold text-[#F8FAFC] tabular-nums">
              {unseenTimingRange}
            </div>
            <div className="text-xs text-[#94A3B8] mt-0.5">
              Unseen song packs
            </div>
          </div>
          <div className="px-4 py-3.5 bg-[#0A0E16]">
            <div className="sc-mono text-base sm:text-lg font-bold text-[#34D399] tabular-nums">
              {playabilityErrors}
            </div>
            <div className="text-xs text-[#94A3B8] mt-0.5">
              Playability errors
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export default function BenchmarkCharts() {
  const [activeStage, setActiveStage] = useState(0);
  const stageTabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const handleStageKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) {
      return;
    }
    let target: number | null = null;
    if (e.key === "ArrowRight") target = (idx + 1) % PIPELINE_STAGES.length;
    else if (e.key === "ArrowLeft")
      target = (idx - 1 + PIPELINE_STAGES.length) % PIPELINE_STAGES.length;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = PIPELINE_STAGES.length - 1;
    if (target === null) return;
    e.preventDefault();
    setActiveStage(target);
    stageTabRefs.current[target]?.focus({ preventScroll: true });
  };

  return (
    <div className="space-y-16">
      {/* 1. Interactive Visual Signal Chain (Explains how it works FIRST) */}
      <section
        id="how-it-works"
        className="space-y-5 scroll-mt-32 min-[900px]:scroll-mt-24"
        aria-label="How StepCOVNet works"
      >
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="space-y-1">
            <h2 className="sc-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-[#F8FAFC]">
              How a song becomes a playable chart
            </h2>
            <p className="text-sm text-[#94A3B8]">
              Select any stage to trace how raw audio becomes beat-synced 4-panel footwork.
            </p>
          </div>
          <button
            type="button"
            data-lightbox-index="7"
            className="min-h-[44px] lg:min-h-0 px-3.5 py-2 lg:py-1.5 rounded-lg bg-white/[0.04] border border-white/[0.1] text-xs sm:text-sm font-medium text-[#E2E8F0] hover:bg-white/[0.08] hover:border-white/25 transition shrink-0 cursor-pointer inline-flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
              className="shrink-0 opacity-80"
            >
              <polyline points="15 3 21 3 21 9" />
              <polyline points="9 21 3 21 3 15" />
              <line x1="21" y1="3" x2="14" y2="10" />
              <line x1="3" y1="21" x2="10" y2="14" />
            </svg>
            <span>Full architecture diagram</span>
          </button>
        </div>

        <div className="sc-instrument rounded-2xl p-4 sm:p-5 space-y-4">
          <div
            className="grid grid-cols-2 sm:grid-cols-4 gap-2"
            role="tablist"
            aria-label="Chart generation stages"
          >
            {PIPELINE_STAGES.map((stage, idx) => {
              const selected = idx === activeStage;
              return (
                <button
                  key={stage.num}
                  ref={(el) => {
                    stageTabRefs.current[idx] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`pipeline-stage-tab-${idx}`}
                  tabIndex={selected ? 0 : -1}
                  aria-selected={selected}
                  aria-controls="pipeline-stage-panel"
                  onClick={() => setActiveStage(idx)}
                  onKeyDown={(e) => handleStageKeyDown(e, idx)}
                  className={
                    selected
                      ? "min-h-[44px] text-left px-2.5 min-[360px]:px-3.5 py-2.5 rounded-xl bg-[#1E293B] border border-white/[0.18] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      : "min-h-[44px] text-left px-2.5 min-[360px]:px-3.5 py-2.5 rounded-xl bg-[#080B13] border border-white/[0.08] hover:border-white/[0.18] hover:bg-white/[0.04] transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  }
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`sc-mono text-xs font-semibold ${
                        selected ? "text-[#CBD5E1]" : "text-[#94A3B8]"
                      }`}
                    >
                      {stage.num}
                    </span>
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        selected ? "bg-[#38BDF8]" : "bg-white/[0.14]"
                      }`}
                      aria-hidden="true"
                    />
                  </div>
                  <div
                    className={`sc-display text-sm font-semibold mt-1 ${
                      selected ? "text-[#F8FAFC]" : "text-[#CBD5E1]"
                    }`}
                  >
                    {stage.shortTitle}
                  </div>
                </button>
              );
            })}
          </div>

          <StageVisual activeIdx={activeStage} />
        </div>
      </section>

      {/* 2. ONE Clear Hero Performance Comparison Graph */}
      <HeroComparisonGraph />

      {/* 3. Three Key Research Findings (Complements the benchmark chart without repeating it) */}
      <section
        id="findings"
        className="space-y-6 scroll-mt-32 min-[900px]:scroll-mt-24"
        aria-label="Key research findings"
      >
        <div className="space-y-1">
          <h2 className="sc-display text-xl sm:text-2xl font-bold tracking-[-0.02em] text-[#F8FAFC]">
            Why StepCOVNet outperforms prior models
          </h2>
          <p className="text-sm text-[#94A3B8]">
            Three controlled discoveries from the paper explain the gain in timing and feel.
          </p>
        </div>

        <div className="divide-y divide-white/[0.08] border-y border-white/[0.08]">
          {/* Finding 1: Representation vs Architecture + Audio Grounding */}
          <article className="py-7 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-7 space-y-2">
              <div className="sc-mono text-xs text-[#94A3B8]">Finding 01</div>
              <h3 className="sc-display text-lg font-bold tracking-[-0.02em] text-[#F8FAFC]">
                Better musical listening beats bigger networks
              </h3>
              <p className="text-sm text-[#94A3B8] leading-relaxed">
                When we shuffled the audio underneath prior chart models, the 2025 ConvLSTM dropped only 1.8 points because it leaned on generic rhythm templates instead of listening. Swapping raw spectrograms for pretrained music features delivered nearly all of the accuracy gain and made the model respond directly to melody, phrasing, and drum hits.
              </p>
            </div>
            <div className="md:col-span-5 rounded-xl bg-[#0A0E16] border border-white/[0.08] p-4 space-y-3">
              <div className="text-xs font-medium text-[#CBD5E1]">
                What drove step-timing gains
              </div>
              <div className="space-y-2.5 text-xs sc-mono">
                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[#F8FAFC]">Pretrained music features</span>
                    <span className="text-[#34D399] font-semibold tabular-nums">+7.1 pts</span>
                  </div>
                  <div className="h-2 rounded-full bg-white/[0.07] overflow-hidden">
                    <div className="h-full w-[92%] rounded-full bg-gradient-to-r from-[#2563EB] to-[#38BDF8]" />
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[#94A3B8]">Swapping network architecture</span>
                    <span className="text-[#94A3B8] tabular-nums">+0.1 pts</span>
                  </div>
                  <div className="h-2 rounded-full bg-white/[0.07] overflow-hidden">
                    <div className="h-full w-[1.5%] min-w-[3px] rounded-full bg-[#64748B]" />
                  </div>
                </div>
              </div>
            </div>
          </article>

          {/* Finding 2: Raw-audio beat lattice + attack snapping progression */}
          <article className="py-7 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-7 space-y-2">
              <div className="sc-mono text-xs text-[#94A3B8]">Finding 02</div>
              <h3 className="sc-display text-lg font-bold tracking-[-0.02em] text-[#F8FAFC]">
                Drum-snapped beat alignment removes manual BPM prep
              </h3>
              <p className="text-sm text-[#94A3B8] leading-relaxed">
                Off-the-shelf beat trackers drift by ~13 ms from rhythm-game judgment windows. Aligning detected beats to a steady musical lattice and snapping each section to drum transients adds 24 points of ±20 ms timing accuracy, matching hand-timed human beat grids completely automatically.
              </p>
            </div>
            <div className="md:col-span-5 rounded-xl bg-[#0A0E16] border border-white/[0.08] p-4 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[#CBD5E1]">Raw-audio beat pipeline</span>
                <span className="sc-mono text-[#94A3B8]">±20 ms F1</span>
              </div>
              <div className="space-y-2.5 text-xs sc-mono">
                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[#94A3B8]">Off-the-shelf beat tracker</span>
                    <span className="text-[#94A3B8] tabular-nums">58.0%</span>
                  </div>
                  <div className="h-2 rounded-full bg-white/[0.07] overflow-hidden">
                    <div className="h-full w-[58%] rounded-full bg-[#475569]" />
                  </div>
                </div>
                <div className="space-y-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[#F8FAFC]">Lattice + drum-attack snap</span>
                    <span className="text-[#38BDF8] font-semibold tabular-nums">82.0%</span>
                  </div>
                  <div className="h-2 rounded-full bg-white/[0.07] overflow-hidden">
                    <div className="h-full w-[82%] rounded-full bg-gradient-to-r from-[#2563EB] to-[#38BDF8]" />
                  </div>
                </div>
                <div className="pt-1 text-xs text-[#94A3B8]">
                  Hand-timed human grid reference: 81.3%
                </div>
              </div>
            </div>
          </article>

          {/* Finding 3: Phrase memory & hold tracking */}
          <article className="py-7 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-7 space-y-2">
              <div className="sc-mono text-xs text-[#94A3B8]">Finding 03</div>
              <h3 className="sc-display text-lg font-bold tracking-[-0.02em] text-[#F8FAFC]">
                Musical phrase memory makes footwork feel authored
              </h3>
              <p className="text-sm text-[#94A3B8] leading-relaxed">
                Human charters repeat recognizable footwork motifs when a chorus or drum fill returns. Conditioning arrow generation on recurring musical phrases alongside active hold tracking lifts single-model exact arrow prediction by over 9 points and hold accuracy by over 13 points on multi-pack benchmarks.
              </p>
            </div>
            <div className="md:col-span-5 rounded-xl bg-[#0A0E16] border border-white/[0.08] p-4 space-y-3">
              <div className="text-xs font-medium text-[#CBD5E1]">
                Multi-pack choreography accuracy (single model)
              </div>
              <div className="grid grid-cols-2 gap-2 min-[360px]:gap-3 pt-0.5">
                <div className="rounded-lg bg-[#06080E] border border-white/[0.08] p-2.5 min-[360px]:p-3 min-w-0">
                  <div className="sc-mono text-xs text-[#94A3B8]">
                    Arrow match
                  </div>
                  <div className="sc-display text-xl font-bold text-[#F8FAFC] tabular-nums mt-1">
                    65.2%
                  </div>
                  <div className="sc-mono text-xs text-[#34D399] tabular-nums mt-0.5">
                    +9.4 pts vs. no memory
                  </div>
                </div>
                <div className="rounded-lg bg-[#06080E] border border-white/[0.08] p-2.5 min-[360px]:p-3 min-w-0">
                  <div className="sc-mono text-xs text-[#94A3B8]">
                    Hold accuracy
                  </div>
                  <div className="sc-display text-xl font-bold text-[#F8FAFC] tabular-nums mt-1">
                    55.0%
                  </div>
                  <div className="sc-mono text-xs text-[#34D399] tabular-nums mt-0.5">
                    +13.3 pts vs. no memory
                  </div>
                </div>
              </div>
            </div>
          </article>
        </div>
      </section>
    </div>
  );
}
