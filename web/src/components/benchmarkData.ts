export const PIPELINE_STAGES = [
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

export interface ComparisonBar {
  id: string;
  label: string;
  sublabel: string;
  value: number;
  displayValue: string;
  featured?: boolean;
  secondaryStepCov?: boolean;
  zeroBadge?: string;
}

export interface ComparisonView {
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
export const COMPARISON_VIEWS: readonly ComparisonView[] = [
  {
    id: "timing",
    tabLabel: "Step Timing",
    title: "Step timing accuracy (±20 ms window)",
    subtitle: "Exact same 45-chart standard benchmark. Higher is better.",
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

export const WAVE_BARS = [
  16, 28, 44, 22, 18, 52, 34, 24, 62, 48, 26, 20, 56, 38, 28, 18, 64, 46, 30,
  24, 42, 32, 58, 40, 22, 16, 50, 34,
] as const;
