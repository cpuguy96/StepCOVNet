import { useRef, useState } from "react";
import { BENCHMARK_DATA } from "../data/benchmarks.generated";

const PIPELINE_STAGES = [
  {
    num: "01",
    shortTitle: "Raw Audio",
    title: "Raw Audio Input",
    summary:
      "Start with any MP3, WAV, OGG, FLAC, or M4A file. No manual BPM tapping, timing offsets, or hand-built beat grids needed.",
    detail:
      "StepCOVNet reads full-bandwidth stereo audio directly and handles shifting tempos and song intros automatically.",
  },
  {
    num: "02",
    shortTitle: "Music & Drums",
    title: "Musical Listening",
    summary:
      "Separates drums and extracts rich musical phrasing so steps follow percussion, melody, and energy rather than raw loudness spikes.",
    detail:
      "Pretrained music understanding hears chords, vocal phrasing, and drum hits across genres, preventing robotic or off-beat patterns.",
  },
  {
    num: "03",
    shortTitle: "Beat & Steps",
    title: "Beat Sync & Note Planning",
    summary:
      "Tracks musical beats, snaps them to drum attacks, and plans taps, holds, and jumps aligned within ±20 ms of human timing.",
    detail:
      "Musical listening and beat alignment run once per song and are reused across every difficulty from Beginner to Challenge, while full-song lookahead plans sustained holds cleanly.",
  },
  {
    num: "04",
    shortTitle: "Footwork",
    title: "Playable Choreography & Verification",
    summary:
      "Turns planned steps into left, down, up, and right arrows designed for alternating feet, recurring motifs, and zero impossible moves.",
    detail:
      "Tracks held panels in real time, respects pad symmetry, ranks multiple candidate takes on flow and legality, and exports one playable StepMania song folder.",
  },
] as const;

interface ComparisonBar {
  id: string;
  label: string;
  sublabel: string;
  value: number;
  displayValue: string;
  featured?: boolean;
  secondaryStepCov?: boolean;
  zeroBadge?: string;
}

interface ComparisonView {
  id: "timing" | "errors" | "packs";
  tabLabel: string;
  title: string;
  subtitle: string;
  metricLabel: string;
  deltaHighlight: string;
  maxScale: number;
  ticks: readonly { pos: number; label: string }[];
  footnote: string;
  bars: readonly ComparisonBar[];
}

// All values verified verbatim against paper/sections/05_results.tex (Tables 3, 4, 5, and 7).
const COMPARISON_VIEWS: readonly ComparisonView[] = [
  {
    id: "timing",
    tabLabel: "Step Timing",
    title: "Step timing accuracy (±20 ms window)",
    subtitle:
      "Exact same 45-chart standard benchmark. Higher is better.",
    metricLabel: "±20 ms timing F1",
    deltaHighlight: "+9.1 pts vs. best prior",
    maxScale: 100,
    ticks: [
      { pos: 0, label: "0%" },
      { pos: 25, label: "25%" },
      { pos: 50, label: "50%" },
      { pos: 75, label: "75%" },
      { pos: 100, label: "100%" },
    ],
    footnote:
      "Evaluated on the same 45-chart benchmark split (Paper Tables 3 & 4). Prior 2025 and 2026 models require hand-timed beat grids prepared in advance; StepCOVNet (Raw audio) detects beats and places steps directly from audio and reaches 101.0% of hand-timed grid accuracy. *Peak-picked ±20 ms F1 on the same split.",
    bars: [
      {
        id: "sc-raw",
        label: "StepCOVNet (Raw audio)",
        sublabel: "Zero manual BPM or beat grid",
        value: 82.0,
        displayValue: "82.0%",
        featured: true,
      },
      {
        id: "sc-grid",
        label: "StepCOVNet (Hand-timed grid)",
        sublabel: "Same model with human beat grid",
        value: 81.3,
        displayValue: "81.3%",
        secondaryStepCov: true,
      },
      {
        id: "omalley-2026",
        label: "O'Malley (2026)",
        sublabel: "Transformer, hand-timed grid",
        value: 72.9,
        displayValue: "72.9%",
      },
      {
        id: "omalley-2025",
        label: "O'Malley (2025)",
        sublabel: "ConvLSTM, hand-timed grid",
        value: 70.1,
        displayValue: "70.1%",
      },
      {
        id: "donahue-2017",
        label: "Donahue et al. (2017)*",
        sublabel: "Dance Dance Convolution",
        value: 65.2,
        displayValue: "65.2%",
      },
    ],
  },
  {
    id: "errors",
    tabLabel: "Playability Errors",
    title: "Unplayable step errors (free-run)",
    subtitle:
      "Conflicting holds, overlapping arrows, or invalid moves on the same benchmark. Lower is better.",
    metricLabel: "Free-run errors",
    deltaHighlight: "100% eliminated",
    maxScale: 400,
    ticks: [
      { pos: 0, label: "0" },
      { pos: 25, label: "100" },
      { pos: 50, label: "200" },
      { pos: 75, label: "300" },
      { pos: 100, label: "400" },
    ],
    footnote:
      "Counts illegal free-run moves across the 45-chart benchmark (Paper Table 5 & Fig. 3). Donahue et al. (2017) avoids conflicting holds largely by under-generating holds (4.3× hold collapse). Removing hold-state tracking from a pretrained music Transformer produces 617 errors; StepCOVNet maintains zero errors across all 5 benchmark suites.",
    bars: [
      {
        id: "sc-errors",
        label: "StepCOVNet",
        sublabel: "Real-time hold tracking & pad symmetry",
        value: 0,
        displayValue: "0",
        featured: true,
        zeroBadge: "Zero errors",
      },
      {
        id: "omalley-2025-err",
        label: "O'Malley (2025)",
        sublabel: "ConvLSTM baseline",
        value: 277,
        displayValue: "277",
      },
      {
        id: "omalley-2026-err",
        label: "O'Malley (2026)",
        sublabel: "Transformer baseline",
        value: 383,
        displayValue: "383",
      },
    ],
  },
  {
    id: "packs",
    tabLabel: "Unseen Packs",
    title: "Raw-audio timing on unseen song packs",
    subtitle:
      "End-to-end ±20 ms step timing directly from audio on song packs never seen during training. Higher is better.",
    metricLabel: "Raw-audio ±20 ms F1",
    deltaHighlight: "0 errors on all 4",
    maxScale: 100,
    ticks: [
      { pos: 0, label: "0%" },
      { pos: 25, label: "25%" },
      { pos: 50, label: "50%" },
      { pos: 75, label: "75%" },
      { pos: 100, label: "100%" },
    ],
    footnote:
      "Full end-to-end evaluation from raw audio with zero manual BPM metadata (Paper Table 7). Every benchmark passes with 0 playability errors, 0 tick collisions, and 0 false steps during silent intros or breakdowns.",
    bars: [
      {
        id: "pack-id",
        label: "In-Domain Dance Packs",
        sublabel: "Held-out multi-pack validation, 0 errors",
        value: 86.0,
        displayValue: "86.0%",
        featured: true,
      },
      {
        id: "pack-sweet3",
        label: "Sweet Arrows Vol. 3",
        sublabel: "Unseen pack, 0 errors",
        value: 85.3,
        displayValue: "85.3%",
        secondaryStepCov: true,
      },
      {
        id: "pack-cute",
        label: "Fraxtil's Cute Charts",
        sublabel: "Unseen pack, 0 errors",
        value: 84.1,
        displayValue: "84.1%",
        secondaryStepCov: true,
      },
      {
        id: "pack-mg",
        label: "5-Pack Multi-Genre Suite",
        sublabel: "Unseen rock, pop & electronic (198 charts)",
        value: 82.6,
        displayValue: "82.6%",
        secondaryStepCov: true,
      },
    ],
  },
] as const;

const WAVE_BARS = [
  16, 28, 44, 22, 18, 52, 34, 24, 62, 48, 26, 20, 56, 38, 28, 18, 64, 46, 30,
  24, 42, 32, 58, 40, 22, 16, 50, 34,
];

function StageVisual({ activeIdx }: { activeIdx: number }) {
  return (
    <div
      id="pipeline-stage-panel"
      role="tabpanel"
      aria-labelledby={`pipeline-stage-tab-${activeIdx}`}
      className="rounded-xl bg-[#06080E] border border-white/[0.08] p-4 sm:p-5 overflow-hidden"
    >
      <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
        {/* Bespoke darkroom signal-chain SVG showing how one musical bar becomes 4-panel steps */}
        <div className="md:col-span-7">
          <svg
            viewBox="0 0 460 176"
            className="w-full h-auto block"
            role="img"
            aria-label="Visual schematic showing audio waveform transforming into beat grid and 4-panel dance arrows"
          >
            <rect
              x="0"
              y="0"
              width="460"
              height="176"
              rx="10"
              fill="#070A11"
            />

            {[46, 102, 158, 214, 270].map((x, i) => (
              <g key={x}>
                <line
                  x1={x}
                  y1="14"
                  x2={x}
                  y2="162"
                  stroke={
                    activeIdx === 2
                      ? "rgba(56, 189, 248, 0.45)"
                      : "rgba(148, 163, 184, 0.14)"
                  }
                  strokeWidth={i % 2 === 0 ? 1.25 : 0.9}
                  strokeDasharray={i % 2 === 0 ? undefined : "3 3"}
                />
                <text
                  x={x}
                  y="12"
                  textAnchor="middle"
                  fill={activeIdx === 2 ? "#38BDF8" : "#94A3B8"}
                  fontSize="8"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {`B${i + 1}`}
                </text>
              </g>
            ))}

            {/* Stage 01: Raw audio waveform */}
            <g opacity={activeIdx === 0 ? 1 : 0.72}>
              <text
                x="10"
                y="34"
                fill={activeIdx === 0 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                AUDIO
              </text>
              {WAVE_BARS.map((h, i) => {
                const bx = 46 + i * 8.4;
                const bh = h * 0.42;
                const isPeak = h >= 50;
                return (
                  <rect
                    key={i}
                    x={bx}
                    y={46 - bh / 2}
                    width="4"
                    height={bh}
                    rx="2"
                    fill={
                      activeIdx === 0 && isPeak
                        ? "#38BDF8"
                        : activeIdx === 0
                          ? "#CBD5E1"
                          : "#475569"
                    }
                  />
                );
              })}
            </g>

            {/* Stage 02: Separated drum attacks + melodic contour */}
            <g opacity={activeIdx === 1 ? 1 : 0.72}>
              <text
                x="10"
                y="90"
                fill={activeIdx === 1 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                MUSIC
              </text>
              <path
                d="M 46 96 C 72 78, 88 106, 114 84 C 138 68, 162 104, 188 86 C 212 72, 238 98, 270 80"
                fill="none"
                stroke={activeIdx === 1 ? "#38BDF8" : "#475569"}
                strokeWidth={activeIdx === 1 ? 2.2 : 1.4}
                strokeLinecap="round"
              />
              {[46, 102, 158, 186, 214, 270].map((cx) => (
                <circle
                  key={cx}
                  cx={cx}
                  cy="96"
                  r={activeIdx === 1 ? 3.5 : 2.5}
                  fill={activeIdx === 1 ? "#38BDF8" : "#94A3B8"}
                />
              ))}
            </g>

            {/* Stage 03: Beat-aligned step triggers & hold span */}
            <g opacity={activeIdx === 2 ? 1 : 0.72}>
              <text
                x="10"
                y="142"
                fill={activeIdx === 2 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                STEPS
              </text>
              <rect
                x="214"
                y="134"
                width="56"
                height="8"
                rx="4"
                fill={
                  activeIdx === 2
                    ? "rgba(16, 185, 129, 0.35)"
                    : "rgba(16, 185, 129, 0.16)"
                }
                stroke="#10B981"
                strokeWidth="1.2"
              />
              {[
                { x: 46, color: "#38BDF8" },
                { x: 102, color: "#38BDF8" },
                { x: 158, color: "#38BDF8" },
                { x: 186, color: "#CBD5E1" },
                { x: 214, color: "#10B981" },
              ].map((pt) => (
                <circle
                  key={pt.x}
                  cx={pt.x}
                  cy="138"
                  r={activeIdx === 2 ? 5.2 : 4}
                  fill={pt.color}
                  stroke="#06080E"
                  strokeWidth="1.5"
                />
              ))}
            </g>

            <path
              d="M 288 88 L 314 88 M 308 82 L 314 88 L 308 94"
              fill="none"
              stroke={activeIdx === 3 ? "#38BDF8" : "#475569"}
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Stage 04: 4-Panel Dance Chart Preview with L/R foot alternation */}
            <g opacity={activeIdx === 3 ? 1 : 0.72}>
              <rect
                x="324"
                y="14"
                width="124"
                height="148"
                rx="8"
                fill="#0B0F18"
                stroke={
                  activeIdx === 3
                    ? "rgba(56, 189, 248, 0.55)"
                    : "rgba(255, 255, 255, 0.1)"
                }
                strokeWidth="1.25"
              />
              {[355, 386, 417].map((lx) => (
                <line
                  key={lx}
                  x1={lx}
                  y1="16"
                  x2={lx}
                  y2="160"
                  stroke="rgba(148, 163, 184, 0.1)"
                  strokeWidth="1"
                />
              ))}
              {[
                { cx: 339.5, rot: 180 },
                { cx: 370.5, rot: 90 },
                { cx: 401.5, rot: -90 },
                { cx: 432.5, rot: 0 },
              ].map((r) => (
                <g
                  key={r.cx}
                  transform={`translate(${r.cx}, 32) rotate(${r.rot})`}
                >
                  <path
                    d="M 7 0 L 0 -6.5 L -2 -4.5 L 1.5 -1.8 L -6.5 -1.8 L -6.5 1.8 L 1.5 1.8 L -2 4.5 L 0 6.5 Z"
                    fill="none"
                    stroke="#475569"
                    strokeWidth="1.3"
                  />
                </g>
              ))}
              <rect
                x="427"
                y="128"
                width="11"
                height="26"
                rx="4"
                fill="rgba(16, 185, 129, 0.3)"
                stroke="#10B981"
                strokeWidth="1.2"
              />
              {[
                {
                  cx: 339.5,
                  cy: 62,
                  rot: 180,
                  color: "#FF3B5C",
                  foot: "L",
                  labelDy: 14,
                },
                {
                  cx: 401.5,
                  cy: 84,
                  rot: -90,
                  color: "#FF3B5C",
                  foot: "R",
                  labelDy: 14,
                },
                {
                  cx: 370.5,
                  cy: 104,
                  rot: 90,
                  color: "#38BDF8",
                  foot: "L",
                  labelDy: 14,
                },
                {
                  cx: 432.5,
                  cy: 124,
                  rot: 0,
                  color: "#FF3B5C",
                  foot: "R",
                  labelDy: -11,
                },
              ].map((n) => (
                <g key={`${n.cx}-${n.cy}`}>
                  <g transform={`translate(${n.cx}, ${n.cy}) rotate(${n.rot})`}>
                    <path
                      d="M 7 0 L 0 -6.5 L -2 -4.5 L 1.5 -1.8 L -6.5 -1.8 L -6.5 1.8 L 1.5 1.8 L -2 4.5 L 0 6.5 Z"
                      fill={n.color}
                      stroke="#06080E"
                      strokeWidth="1.2"
                    />
                  </g>
                  <text
                    x={n.cx}
                    y={n.cy + n.labelDy}
                    textAnchor="middle"
                    fill={activeIdx === 3 ? "#E2E8F0" : "#94A3B8"}
                    fontSize="7.5"
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight="700"
                  >
                    {n.foot}
                  </text>
                </g>
              ))}
            </g>
          </svg>
        </div>

        {/* Active stage plain-English caption */}
        <div className="md:col-span-5 space-y-2.5 md:pl-2">
          <div className="flex items-center gap-2 sc-mono text-xs">
            <span className="text-[#38BDF8] font-semibold">
              Stage {PIPELINE_STAGES[activeIdx].num}
            </span>
            <span className="text-[#475569]" aria-hidden="true">
              /
            </span>
            <span className="text-[#94A3B8]">04</span>
          </div>
          <h3 className="sc-display text-lg font-bold tracking-[-0.02em] text-[#F8FAFC]">
            {PIPELINE_STAGES[activeIdx].title}
          </h3>
          <p className="text-sm text-[#CBD5E1] leading-relaxed">
            {PIPELINE_STAGES[activeIdx].summary}
          </p>
          <p className="text-sm text-[#94A3B8] leading-relaxed">
            {PIPELINE_STAGES[activeIdx].detail}
          </p>
        </div>
      </div>
    </div>
  );
}

function HeroComparisonGraph() {
  const [viewId, setViewId] = useState<ComparisonView["id"]>("timing");
  const benchTabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const activeView =
    COMPARISON_VIEWS.find((v) => v.id === viewId) ?? COMPARISON_VIEWS[0];

  const handleBenchTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    let target: number | null = null;
    if (e.key === "ArrowRight") target = (idx + 1) % COMPARISON_VIEWS.length;
    else if (e.key === "ArrowLeft")
      target = (idx - 1 + COMPARISON_VIEWS.length) % COMPARISON_VIEWS.length;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = COMPARISON_VIEWS.length - 1;
    if (target === null) return;
    e.preventDefault();
    setViewId(COMPARISON_VIEWS[target].id);
    benchTabRefs.current[target]?.focus();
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
                    ? "min-h-[44px] sm:min-h-0 px-1.5 min-[360px]:px-2.5 sm:px-3 py-1.5 rounded-lg bg-[#1E293B] text-[#F8FAFC] text-xs font-semibold leading-tight text-center inline-flex items-center justify-center border border-white/[0.16] shadow-sm transition cursor-pointer sm:whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                    : "min-h-[44px] sm:min-h-0 px-1.5 min-[360px]:px-2.5 sm:px-3 py-1.5 rounded-lg text-[#94A3B8] hover:text-[#E2E8F0] text-xs font-medium leading-tight text-center inline-flex items-center justify-center border border-transparent transition cursor-pointer sm:whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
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
          <div className="px-3.5 grid grid-cols-1 sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)_3.75rem] gap-2 sm:gap-4 pt-0.5">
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
    if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
    let target: number | null = null;
    if (e.key === "ArrowRight") target = (idx + 1) % PIPELINE_STAGES.length;
    else if (e.key === "ArrowLeft")
      target = (idx - 1 + PIPELINE_STAGES.length) % PIPELINE_STAGES.length;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = PIPELINE_STAGES.length - 1;
    if (target === null) return;
    e.preventDefault();
    setActiveStage(target);
    stageTabRefs.current[target]?.focus();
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
            className="min-h-[44px] sm:min-h-0 px-3.5 py-2 sm:py-1.5 rounded-lg bg-white/[0.04] border border-white/[0.1] text-xs sm:text-sm font-medium text-[#E2E8F0] hover:bg-white/[0.08] hover:border-white/25 transition shrink-0 cursor-pointer inline-flex items-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                      ? "text-left px-2.5 min-[360px]:px-3.5 py-2.5 rounded-xl bg-[#1E293B] border border-white/[0.18] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      : "text-left px-2.5 min-[360px]:px-3.5 py-2.5 rounded-xl bg-[#080B13] border border-white/[0.08] hover:border-white/[0.18] hover:bg-white/[0.04] transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
