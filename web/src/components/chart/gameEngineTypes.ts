import type { ParsedNote } from "./SmParser";

export type LaneIndex = 0 | 1 | 2 | 3;

export type Judgment = "marvelous" | "perfect" | "great" | "good" | "miss";

export type HoldJudgment = "ok" | "ng";

export type LetterGrade = "S" | "A" | "B" | "C" | "D";

export const TIMING_WINDOWS_SEC = {
  marvelous: 0.028,
  perfect: 0.055,
  great: 0.1,
  good: 0.145,
  miss: 0.18,
} as const;

export const JUDGMENT_WEIGHTS: Record<Judgment, number> = {
  marvelous: 1.0,
  perfect: 0.95,
  great: 0.65,
  good: 0.3,
  miss: 0.0,
};

export const JUDGMENT_META: Record<
  Judgment,
  { label: string; color: string }
> = {
  marvelous: { label: "MARVELOUS", color: "#38BDF8" },
  perfect: { label: "PERFECT", color: "#10B981" },
  great: { label: "GREAT", color: "#F59E0B" },
  good: { label: "GOOD", color: "#64748B" },
  miss: { label: "MISS", color: "#FF3B5C" },
};

export interface NotePlayEntry {
  readonly id: number;
  readonly note: ParsedNote;
  status: "pending" | "hit" | "missed" | "skipped";
  holdStatus?: "active" | HoldJudgment;
  holdLastHeldSec: number;
  rollExpiresSec: number;
}

export interface JudgmentBanner {
  judgment: Judgment;
  timing: "early" | "late" | null;
  deltaSec?: number;
  atMs: number;
}

export interface RecentHitDelta {
  deltaSec: number;
  judgment: Judgment;
  atMs: number;
}

export interface ComboMilestone {
  combo: number;
  atMs: number;
}

export interface HoldBanner {
  result: HoldJudgment;
  atMs: number;
}

export interface LaneBurst {
  color: string;
  atMs: number;
}

export interface JudgmentCounts {
  marvelous: number;
  perfect: number;
  great: number;
  good: number;
  miss: number;
}

export interface GameSummary {
  counts: JudgmentCounts;
  okCount: number;
  ngCount: number;
  holdOkCount: number;
  holdNgCount: number;
  earlyCount: number;
  lateCount: number;
  meanOffsetMs: number | null;
  fullCombo: boolean;
  combo: number;
  maxCombo: number;
  judgedCount: number;
  totalNotes: number;
  accuracyPct: number;
  grade: LetterGrade;
}

export type GameResultsSummary = GameSummary;

export interface GameState {
  entries: NotePlayEntry[];
  /** Monotonic scan cursor so advanceGameTime stays O(1) amortized per frame. */
  nextPendingCursor: number;
  /** At most one active hold/roll per lane for O(1) per-frame updates. */
  activeHolds: [
    NotePlayEntry | null,
    NotePlayEntry | null,
    NotePlayEntry | null,
    NotePlayEntry | null,
  ];
  pressedLanes: [boolean, boolean, boolean, boolean];
  lanePressMs: [number, number, number, number];
  laneReleaseMs: [number, number, number, number];
  laneBursts: [
    LaneBurst | null,
    LaneBurst | null,
    LaneBurst | null,
    LaneBurst | null,
  ];
  holdFeedback: [
    HoldBanner | null,
    HoldBanner | null,
    HoldBanner | null,
    HoldBanner | null,
  ];
  lastJudgment: JudgmentBanner | null;
  recentDeltas: RecentHitDelta[];
  earlyCount: number;
  lateCount: number;
  deltaSumSec: number;
  timedHitCount: number;
  counts: JudgmentCounts;
  okCount: number;
  ngCount: number;
  holdOkCount: number;
  holdNgCount: number;
  combo: number;
  maxCombo: number;
  milestoneCombo: ComboMilestone | null;
  judgedCount: number;
  weightedScore: number;
}
