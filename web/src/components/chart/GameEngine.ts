/**
 * Pure TypeScript 4-panel rhythm-game timing & scoring engine for StepCOVNet.
 * Handles tap/jump/hold/roll judging, combo & accuracy calculation, and seek resets
 * with zero DOM dependencies so it stays fast and unit-testable.
 */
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
  miss: 0.165,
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

const HOLD_RELEASE_GRACE_SEC = 0.25;
const ROLL_TIMEOUT_SEC = 0.45;
const HOLD_COMPLETE_TOLERANCE_SEC = 0.06;
const ROLL_POST_GRACE_SEC = 0.3;
const GHOST_TAP_ACTIVE_WINDOW_SEC = 0.35;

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
  /** Song time when each lane last completed a roll (forgives trailing drum taps during tail/reaction window). */
  lastRollEndSec: [number, number, number, number];
  /** Latest note/tail timestamp across all non-skipped entries. */
  maxChartEndSec: number;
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

const MAX_RECENT_DELTAS = 8;

function isMilestoneCombo(combo: number): boolean {
  return combo === 25 || (combo >= 50 && combo % 50 === 0);
}

export function keyToLane(code: string): LaneIndex | null {
  switch (code) {
    case "ArrowLeft":
    case "KeyD":
      return 0;
    case "ArrowDown":
    case "KeyF":
      return 1;
    case "ArrowUp":
    case "KeyJ":
      return 2;
    case "ArrowRight":
    case "KeyK":
      return 3;
    default:
      return null;
  }
}

export function createGameState(notes: readonly ParsedNote[]): GameState {
  const playable = notes
    .filter((n) => n.kind !== "mine")
    .slice()
    .sort((a, b) => (a.timeSec !== b.timeSec ? a.timeSec - b.timeSec : a.col - b.col));

  const entries: NotePlayEntry[] = playable.map((note, idx) => ({
    id: idx,
    note,
    status: "pending",
    holdStatus: undefined,
    holdLastHeldSec: 0,
    rollExpiresSec: 0,
  }));

  let maxChartEndSec = -Infinity;
  for (const entry of entries) {
    const end = Math.max(
      entry.note.timeSec,
      entry.note.endTimeSec ?? entry.note.timeSec,
    );
    if (end > maxChartEndSec) maxChartEndSec = end;
  }

  return {
    entries,
    nextPendingCursor: 0,
    activeHolds: [null, null, null, null],
    lastRollEndSec: [-Infinity, -Infinity, -Infinity, -Infinity],
    maxChartEndSec,
    pressedLanes: [false, false, false, false],
    lanePressMs: [0, 0, 0, 0],
    laneReleaseMs: [0, 0, 0, 0],
    laneBursts: [null, null, null, null],
    holdFeedback: [null, null, null, null],
    lastJudgment: null,
    recentDeltas: [],
    earlyCount: 0,
    lateCount: 0,
    deltaSumSec: 0,
    timedHitCount: 0,
    counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 0 },
    okCount: 0,
    ngCount: 0,
    holdOkCount: 0,
    holdNgCount: 0,
    combo: 0,
    maxCombo: 0,
    milestoneCombo: null,
    judgedCount: 0,
    weightedScore: 0,
  };
}

export function resetGameForSeek(
  state: GameState,
  targetTimeSec: number,
): void {
  const cutoffSec = targetTimeSec <= 0.1 ? -Infinity : targetTimeSec - 0.05;
  let firstPending = state.entries.length;
  let maxChartEndSec = -Infinity;
  for (let i = 0; i < state.entries.length; i++) {
    const entry = state.entries[i];
    entry.holdStatus = undefined;
    entry.holdLastHeldSec = 0;
    entry.rollExpiresSec = 0;
    if (entry.note.timeSec < cutoffSec) {
      entry.status = "skipped";
    } else {
      entry.status = "pending";
      const end = Math.max(
        entry.note.timeSec,
        entry.note.endTimeSec ?? entry.note.timeSec,
      );
      if (end > maxChartEndSec) maxChartEndSec = end;
      if (firstPending === state.entries.length) {
        firstPending = i;
      }
    }
  }
  state.nextPendingCursor = firstPending;
  state.activeHolds = [null, null, null, null];
  state.lastRollEndSec = [-Infinity, -Infinity, -Infinity, -Infinity];
  state.maxChartEndSec = maxChartEndSec;
  state.pressedLanes = [false, false, false, false];
  state.lanePressMs = [0, 0, 0, 0];
  state.laneReleaseMs = [0, 0, 0, 0];
  state.laneBursts = [null, null, null, null];
  state.holdFeedback = [null, null, null, null];
  state.lastJudgment = null;
  state.recentDeltas = [];
  state.earlyCount = 0;
  state.lateCount = 0;
  state.deltaSumSec = 0;
  state.timedHitCount = 0;
  state.counts = { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 0 };
  state.okCount = 0;
  state.ngCount = 0;
  state.holdOkCount = 0;
  state.holdNgCount = 0;
  state.combo = 0;
  state.maxCombo = 0;
  state.milestoneCombo = null;
  state.judgedCount = 0;
  state.weightedScore = 0;
}

export function classifyDelta(absDeltaSec: number): Judgment | null {
  if (absDeltaSec <= TIMING_WINDOWS_SEC.marvelous) return "marvelous";
  if (absDeltaSec <= TIMING_WINDOWS_SEC.perfect) return "perfect";
  if (absDeltaSec <= TIMING_WINDOWS_SEC.great) return "great";
  if (absDeltaSec <= TIMING_WINDOWS_SEC.good) return "good";
  return null;
}

export function advanceGameTime(
  state: GameState,
  timeSec: number,
  nowMs: number,
): void {
  const missCutoff = timeSec - TIMING_WINDOWS_SEC.miss;

  while (state.nextPendingCursor < state.entries.length) {
    const entry = state.entries[state.nextPendingCursor];
    if (entry.status !== "pending") {
      state.nextPendingCursor += 1;
      continue;
    }
    if (entry.note.timeSec >= missCutoff) {
      break;
    }
    entry.status = "missed";
    if (entry.note.kind === "hold" || entry.note.kind === "roll") {
      entry.holdStatus = "ng";
    }
    state.counts.miss += 1;
    state.judgedCount += 1;
    state.combo = 0;
    state.milestoneCombo = null;
    state.lastJudgment = {
      judgment: "miss",
      timing: null,
      atMs: nowMs,
    };
    state.nextPendingCursor += 1;
  }

  // Update active holds & rolls in O(1) (at most 1 per lane)
  for (let col = 0; col < 4; col++) {
    const entry = state.activeHolds[col];
    if (!entry || entry.holdStatus !== "active") {
      state.activeHolds[col] = null;
      continue;
    }
    const endSec = entry.note.endTimeSec;
    if (endSec === undefined) {
      entry.holdStatus = "ok";
      state.activeHolds[col] = null;
      continue;
    }
    if (entry.note.kind === "hold") {
      const completeAt = endSec - HOLD_COMPLETE_TOLERANCE_SEC;
      if (state.pressedLanes[col]) {
        entry.holdLastHeldSec = timeSec;
      }
      const survivedToEnd =
        state.pressedLanes[col] ||
        completeAt <= entry.holdLastHeldSec + HOLD_RELEASE_GRACE_SEC;
      const stillAlive =
        state.pressedLanes[col] ||
        timeSec - entry.holdLastHeldSec <= HOLD_RELEASE_GRACE_SEC;

      if (timeSec >= completeAt && survivedToEnd) {
        entry.holdStatus = "ok";
        state.activeHolds[col] = null;
        state.okCount += 1;
        state.holdOkCount += 1;
        state.judgedCount += 1;
        state.weightedScore += 1.0;
        state.holdFeedback[col] = { result: "ok", atMs: nowMs };
        state.laneBursts[col] = { color: "#10B981", atMs: nowMs };
      } else if (!stillAlive) {
        entry.holdStatus = "ng";
        state.activeHolds[col] = null;
        state.ngCount += 1;
        state.holdNgCount += 1;
        state.judgedCount += 1;
        state.combo = 0;
        state.milestoneCombo = null;
        state.holdFeedback[col] = { result: "ng", atMs: nowMs };
      }
    } else if (entry.note.kind === "roll") {
      const completeAt = endSec - HOLD_COMPLETE_TOLERANCE_SEC;
      if (timeSec >= completeAt && completeAt <= entry.rollExpiresSec) {
        entry.holdStatus = "ok";
        state.activeHolds[col] = null;
        state.lastRollEndSec[col] = endSec;
        state.okCount += 1;
        state.holdOkCount += 1;
        state.judgedCount += 1;
        state.weightedScore += 1.0;
        state.holdFeedback[col] = { result: "ok", atMs: nowMs };
        state.laneBursts[col] = { color: "#F59E0B", atMs: nowMs };
      } else if (timeSec > entry.rollExpiresSec) {
        entry.holdStatus = "ng";
        state.activeHolds[col] = null;
        state.ngCount += 1;
        state.holdNgCount += 1;
        state.judgedCount += 1;
        state.combo = 0;
        state.milestoneCombo = null;
        state.holdFeedback[col] = { result: "ng", atMs: nowMs };
      }
    }
  }
}

/**
 * Finalize any remaining pending notes and active holds/rolls when audio ends,
 * including tails that extend slightly past the trimmed audio duration.
 */
export function finalizeGame(
  state: GameState,
  audioEndSec: number,
  nowMs: number,
): void {
  let maxEndSec = audioEndSec;
  for (let i = state.nextPendingCursor; i < state.entries.length; i++) {
    const n = state.entries[i].note;
    if (n.timeSec > maxEndSec) maxEndSec = n.timeSec;
    if (n.endTimeSec !== undefined && n.endTimeSec > maxEndSec) {
      maxEndSec = n.endTimeSec;
    }
  }
  for (let col = 0; col < 4; col++) {
    const active = state.activeHolds[col];
    if (active?.note.endTimeSec !== undefined && active.note.endTimeSec > maxEndSec) {
      maxEndSec = active.note.endTimeSec;
    }
  }
  advanceGameTime(state, maxEndSec + TIMING_WINDOWS_SEC.miss + 0.05, nowMs);
}

export function pressLane(
  state: GameState,
  col: LaneIndex,
  timeSec: number,
  nowMs: number,
): Judgment | null {
  advanceGameTime(state, timeSec, nowMs);
  state.pressedLanes[col] = true;
  state.lanePressMs[col] = nowMs;

  // Refresh any active hold or roll on this lane immediately (handles sub-frame re-press)
  const activeHold = state.activeHolds[col];
  let refreshedActiveHold = false;
  if (activeHold && activeHold.holdStatus === "active") {
    if (activeHold.note.kind === "roll") {
      activeHold.rollExpiresSec = timeSec + ROLL_TIMEOUT_SEC;
      state.laneBursts[col] = { color: "#F59E0B", atMs: nowMs };
      refreshedActiveHold = true;
    } else if (activeHold.note.kind === "hold") {
      activeHold.holdLastHeldSec = timeSec;
      refreshedActiveHold = true;
    }
  }

  // Find earliest pending note in this lane within the hit window
  const maxTime = timeSec + TIMING_WINDOWS_SEC.good;
  let target: NotePlayEntry | null = null;
  let lateDeadzoneTarget: NotePlayEntry | null = null;
  for (let i = state.nextPendingCursor; i < state.entries.length; i++) {
    const entry = state.entries[i];
    if (entry.note.timeSec > maxTime) break;
    if (entry.status !== "pending" || entry.note.col !== col) continue;
    const delta = timeSec - entry.note.timeSec;
    const absDelta = Math.abs(delta);
    if (absDelta <= TIMING_WINDOWS_SEC.good) {
      target = entry;
      break;
    }
    if (
      lateDeadzoneTarget === null &&
      delta > TIMING_WINDOWS_SEC.good &&
      delta <= TIMING_WINDOWS_SEC.miss
    ) {
      lateDeadzoneTarget = entry;
    }
  }

  if (!target) {
    if (refreshedActiveHold) {
      return null;
    }
    if (lateDeadzoneTarget !== null) {
      state.lastRollEndSec[col] = -Infinity;
      lateDeadzoneTarget.status = "missed";
      if (
        lateDeadzoneTarget.note.kind === "hold" ||
        lateDeadzoneTarget.note.kind === "roll"
      ) {
        lateDeadzoneTarget.holdStatus = "ng";
      }
      state.counts.miss += 1;
      state.judgedCount += 1;
      state.combo = 0;
      state.milestoneCombo = null;
      state.lastJudgment = {
        judgment: "miss",
        timing: "late",
        atMs: nowMs,
      };
      state.laneBursts[col] = {
        color: JUDGMENT_META.miss.color,
        atMs: nowMs,
      };
      return "miss";
    }
    const sinceRoll = timeSec - state.lastRollEndSec[col];
    if (
      sinceRoll >= -HOLD_COMPLETE_TOLERANCE_SEC &&
      sinceRoll <= ROLL_POST_GRACE_SEC
    ) {
      // Players rapidly drumming a roll naturally land 2-3 trailing taps across
      // the 60ms early-completion tail and ~300ms human stop-reaction window;
      // forgive same-lane trailing taps until the window expires or a new note
      // on this lane is judged.
      return null;
    }

    // Penalize empty / wrong-lane spam presses whenever gameplay is active,
    // while forgiving pre-song warmup taps (>350ms before first note) and post-song taps.
    let hasPendingNotes = false;
    let noteNearNow = false;
    for (let i = state.nextPendingCursor; i < state.entries.length; i++) {
      const entry = state.entries[i];
      if (entry.status !== "pending") continue;
      hasPendingNotes = true;
      if (entry.note.timeSec - timeSec <= GHOST_TAP_ACTIVE_WINDOW_SEC) {
        noteNearNow = true;
      }
      break;
    }
    const withinChartEnd =
      state.maxChartEndSec > -Infinity &&
      timeSec <= state.maxChartEndSec + TIMING_WINDOWS_SEC.miss;
    const hasActiveHold = state.activeHolds.some((h) => h !== null);
    const chartActive = hasPendingNotes || hasActiveHold || withinChartEnd;
    if (chartActive && (state.judgedCount > 0 || noteNearNow)) {
      state.counts.miss += 1;
      state.judgedCount += 1;
      state.combo = 0;
      state.milestoneCombo = null;
      state.lastJudgment = {
        judgment: "miss",
        timing: null,
        atMs: nowMs,
      };
      state.laneBursts[col] = {
        color: JUDGMENT_META.miss.color,
        atMs: nowMs,
      };
      return "miss";
    }
    return null;
  }

  const deltaSec = timeSec - target.note.timeSec;
  const absDelta = Math.abs(deltaSec);
  const judgment = classifyDelta(absDelta);
  if (!judgment) return null;

  target.status = "hit";
  state.lastRollEndSec[col] = -Infinity;
  state.counts[judgment] += 1;
  state.judgedCount += 1;
  state.weightedScore += JUDGMENT_WEIGHTS[judgment];
  state.combo += 1;
  if (state.combo > state.maxCombo) {
    state.maxCombo = state.combo;
  }
  if (isMilestoneCombo(state.combo)) {
    state.milestoneCombo = { combo: state.combo, atMs: nowMs };
  }

  state.deltaSumSec += deltaSec;
  state.timedHitCount += 1;
  state.recentDeltas.push({ deltaSec, judgment, atMs: nowMs });
  if (state.recentDeltas.length > MAX_RECENT_DELTAS) {
    state.recentDeltas.shift();
  }

  const timing: "early" | "late" | null =
    absDelta <= TIMING_WINDOWS_SEC.marvelous
      ? null
      : deltaSec < 0
        ? "early"
        : "late";
  if (timing === "early") {
    state.earlyCount += 1;
  } else if (timing === "late") {
    state.lateCount += 1;
  }

  if (target.note.kind === "hold" || target.note.kind === "roll") {
    if (
      target.note.endTimeSec !== undefined &&
      target.note.endTimeSec > target.note.timeSec + 0.05
    ) {
      const prevHold = state.activeHolds[col];
      if (prevHold && prevHold.holdStatus === "active") {
        prevHold.holdStatus = "ok";
        state.okCount += 1;
        state.holdOkCount += 1;
        state.judgedCount += 1;
        state.weightedScore += 1.0;
        state.holdFeedback[col] = { result: "ok", atMs: nowMs };
      }
      target.holdStatus = "active";
      target.holdLastHeldSec = timeSec;
      target.rollExpiresSec = timeSec + ROLL_TIMEOUT_SEC;
      state.activeHolds[col] = target;
    } else {
      // Ultra-short hold/roll completes visually with the head hit
      target.holdStatus = "ok";
      if (target.note.kind === "roll") {
        state.lastRollEndSec[col] = target.note.endTimeSec ?? target.note.timeSec;
      }
    }
  }

  state.lastJudgment = {
    judgment,
    timing,
    deltaSec,
    atMs: nowMs,
  };
  state.laneBursts[col] = {
    color: JUDGMENT_META[judgment].color,
    atMs: nowMs,
  };

  return judgment;
}

export function releaseLane(
  state: GameState,
  col: LaneIndex,
  nowMs?: number,
): void {
  state.pressedLanes[col] = false;
  if (typeof nowMs === "number" && Number.isFinite(nowMs)) {
    state.laneReleaseMs[col] = nowMs;
  } else {
    state.laneReleaseMs[col] = state.lanePressMs[col];
  }
}

export function computeAccuracyPct(state: GameState): number {
  if (state.judgedCount === 0) return 100;
  return (state.weightedScore / state.judgedCount) * 100;
}

export function computeGrade(accuracyPct: number): LetterGrade {
  if (accuracyPct >= 95) return "S";
  if (accuracyPct >= 88) return "A";
  if (accuracyPct >= 78) return "B";
  if (accuracyPct >= 65) return "C";
  return "D";
}

export function summarizeGame(state: GameState): GameSummary {
  const accuracyPct = computeAccuracyPct(state);
  let meanOffsetMs: number | null = null;
  if (state.timedHitCount > 0) {
    const rounded = Math.round((state.deltaSumSec / state.timedHitCount) * 10000) / 10;
    meanOffsetMs = Object.is(rounded, -0) ? 0 : rounded;
  }
  return {
    counts: { ...state.counts },
    okCount: state.okCount,
    ngCount: state.ngCount,
    holdOkCount: state.holdOkCount,
    holdNgCount: state.holdNgCount,
    earlyCount: state.earlyCount,
    lateCount: state.lateCount,
    meanOffsetMs,
    fullCombo:
      state.counts.miss === 0 && state.ngCount === 0 && state.judgedCount > 0,
    combo: state.combo,
    maxCombo: state.maxCombo,
    judgedCount: state.judgedCount,
    totalNotes: state.entries.length,
    accuracyPct,
    grade: computeGrade(accuracyPct),
  };
}
