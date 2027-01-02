import type { GameSummary } from "@chart/GameEngine";
import type { ParsedNote } from "@chart/SmParser";
import type { PauseView } from "./PlayPauseOverlay";

export type StagePhase =
  | "start-countdown"
  | "leadin"
  | "playing"
  | "paused"
  | "countdown"
  | "results";

export type PlayAlongBackAction =
  | "exit"
  | "close-options"
  | "resume"
  | "pause";

export function resolvePlayAlongBackAction(
  phase: StagePhase,
  pauseView: PauseView,
): PlayAlongBackAction {
  if (phase === "results") return "exit";
  if (phase === "paused") {
    return pauseView === "options" ? "close-options" : "resume";
  }
  return "pause";
}

export const START_COUNTDOWN_SEC = 1.8;
export const RESUME_COUNTDOWN_SEC = 1.8;

/**
 * Decide whether an unmounting PlayAlongScreen effect should pause/reset the
 * audio element. When switching difficulties directly on the same song, the
 * sibling launch bumps `scUnlockSeq` synchronously inside the tap gesture so
 * the outgoing instance must preserve the new unlock state.
 */
export function shouldReleaseAudioOnUnmount(
  ownsAudio: boolean,
  currentUnlockSeq: string | undefined,
  ownedUnlockSeq: string | undefined,
): boolean {
  return (
    ownsAudio ||
    !currentUnlockSeq ||
    currentUnlockSeq === ownedUnlockSeq
  );
}

export function computeCountdownStep(
  remainingSec: number,
  totalSec: number,
): number {
  if (!Number.isFinite(remainingSec) || remainingSec <= 0) return 1;
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 1;
  return Math.max(1, Math.min(3, Math.ceil((remainingSec / safeTotal) * 3)));
}

/**
 * Resolve song playback time & phase during pre-play preparation.
 * While `elapsedSec < START_COUNTDOWN_SEC`, the playfield stays parked at
 * `-chartLeadInSec` so `3-2-1` prepares the player without implying beat timing
 * for the first note. Once prep finishes, arrows smoothly glide down any natural
 * `chartLeadInSec` runway before audio begins at `t = 0`.
 */
export function resolveStartCountdownFrame(
  elapsedSec: number,
  chartLeadInSec: number,
  countdownSec = START_COUNTDOWN_SEC,
): {
  phase: "start-countdown" | "leadin" | "playing";
  songTimeSec: number;
  countdownStep: number | null;
} {
  const safeLeadIn =
    Number.isFinite(chartLeadInSec) && chartLeadInSec > 0.02
      ? chartLeadInSec
      : 0;
  const safeElapsed = Number.isFinite(elapsedSec) ? Math.max(0, elapsedSec) : 0;
  if (safeElapsed < countdownSec) {
    return {
      phase: "start-countdown",
      songTimeSec: -safeLeadIn,
      countdownStep: computeCountdownStep(
        countdownSec - safeElapsed,
        countdownSec,
      ),
    };
  }
  const runwayElapsed = safeElapsed - countdownSec;
  if (safeLeadIn > 0 && runwayElapsed < safeLeadIn) {
    return {
      phase: "leadin",
      songTimeSec: -safeLeadIn + runwayElapsed,
      countdownStep: null,
    };
  }
  return {
    phase: "playing",
    songTimeSec: 0,
    countdownStep: null,
  };
}

export function buildAutoplaySummary(
  notes: readonly ParsedNote[],
): GameSummary {
  const playableNotes = notes.filter((n) => n.kind !== "mine").length;
  const holdCount = notes.filter(
    (n) => n.kind === "hold" || n.kind === "roll",
  ).length;
  return {
    counts: {
      marvelous: playableNotes,
      perfect: 0,
      great: 0,
      good: 0,
      miss: 0,
    },
    okCount: 0,
    ngCount: 0,
    holdOkCount: holdCount,
    holdNgCount: 0,
    earlyCount: 0,
    lateCount: 0,
    meanOffsetMs: null,
    fullCombo: true,
    combo: playableNotes,
    maxCombo: playableNotes,
    judgedCount: playableNotes,
    totalNotes: playableNotes,
    accuracyPct: 100,
    grade: "S",
  };
}
