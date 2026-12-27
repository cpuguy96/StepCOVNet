import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  advanceGameTime,
  classifyDelta,
  computeAccuracyPct,
  computeGrade,
  createGameState,
  finalizeGame,
  keyToLane,
  pressLane,
  releaseLane,
  resetGameForSeek,
  summarizeGame,
} from "../src/components/chart/GameEngine";
import { parseSm, type ParsedNote } from "../src/components/chart/SmParser";

function makeTap(timeSec: number, col: 0 | 1 | 2 | 3): ParsedNote {
  return { beat: timeSec * 2, timeSec, col, kind: "tap", quant: 4 };
}

function makeHold(
  timeSec: number,
  endTimeSec: number,
  col: 0 | 1 | 2 | 3,
  kind: "hold" | "roll" = "hold",
): ParsedNote {
  return {
    beat: timeSec * 2,
    timeSec,
    endBeat: endTimeSec * 2,
    endTimeSec,
    col,
    kind,
    quant: 4,
  };
}

describe("GameEngine", () => {
  it("maps Arrow keys and DFJK to 4 lanes", () => {
    expect(keyToLane("ArrowLeft")).toBe(0);
    expect(keyToLane("KeyD")).toBe(0);
    expect(keyToLane("ArrowDown")).toBe(1);
    expect(keyToLane("KeyF")).toBe(1);
    expect(keyToLane("ArrowUp")).toBe(2);
    expect(keyToLane("KeyJ")).toBe(2);
    expect(keyToLane("ArrowRight")).toBe(3);
    expect(keyToLane("KeyK")).toBe(3);
    expect(keyToLane("Space")).toBeNull();
    expect(keyToLane("KeyA")).toBeNull();
  });

  it("classifies timing windows and early/late indicators accurately", () => {
    expect(classifyDelta(0.01)).toBe("marvelous");
    expect(classifyDelta(0.04)).toBe("perfect");
    expect(classifyDelta(0.08)).toBe("great");
    expect(classifyDelta(0.13)).toBe("good");
    expect(classifyDelta(0.2)).toBeNull();

    const state = createGameState([
      makeTap(1.0, 0),
      makeTap(2.0, 1),
      makeTap(3.0, 2),
      makeTap(4.0, 3),
    ]);

    // Empty press well before first note gives null and zero penalty
    expect(pressLane(state, 0, 0.2, 200)).toBeNull();
    expect(state.judgedCount).toBe(0);

    // Marvelous (within 28ms -> timing null)
    expect(pressLane(state, 0, 1.01, 1010)).toBe("marvelous");
    expect(state.lastJudgment?.timing).toBeNull();
    expect(state.combo).toBe(1);

    // Early Perfect
    expect(pressLane(state, 1, 1.96, 1960)).toBe("perfect");
    expect(state.lastJudgment?.timing).toBe("early");
    expect(state.combo).toBe(2);

    // Late Great
    expect(pressLane(state, 2, 3.08, 3080)).toBe("great");
    expect(state.lastJudgment?.timing).toBe("late");
    expect(state.combo).toBe(3);

    // Late Good
    expect(pressLane(state, 3, 4.13, 4130)).toBe("good");
    expect(state.combo).toBe(4);
    expect(state.maxCombo).toBe(4);
  });

  it("handles simultaneous jump notes independently and auto-misses unhit notes", () => {
    const state = createGameState([
      makeTap(1.0, 0),
      makeTap(1.0, 3),
      makeTap(2.0, 1),
    ]);

    expect(pressLane(state, 3, 1.005, 1005)).toBe("marvelous");
    expect(pressLane(state, 0, 1.012, 1012)).toBe("marvelous");
    expect(state.combo).toBe(2);

    // Advance past miss window for note at 2.0s
    advanceGameTime(state, 2.2, 2200);
    expect(state.counts.miss).toBe(1);
    expect(state.combo).toBe(0);
    expect(state.maxCombo).toBe(2);

    // Advancing further must not double-miss
    advanceGameTime(state, 3.0, 3000);
    expect(state.counts.miss).toBe(1);
  });

  it("tracks hold OK, hold release grace, and hold NG", () => {
    // Successful hold with brief re-press within 250ms grace
    const okState = createGameState([makeHold(1.0, 2.0, 1, "hold")]);
    expect(pressLane(okState, 1, 1.0, 1000)).toBe("marvelous");
    advanceGameTime(okState, 1.3, 1300);
    releaseLane(okState, 1);
    advanceGameTime(okState, 1.45, 1450); // 150ms gap <= 250ms grace
    expect(okState.ngCount).toBe(0);
    pressLane(okState, 1, 1.48, 1480);
    advanceGameTime(okState, 1.96, 1960);
    expect(okState.okCount).toBe(1);
    expect(okState.ngCount).toBe(0);
    expect(okState.combo).toBe(1);

    // Dropped hold (> 250ms released)
    const ngState = createGameState([makeHold(1.0, 2.0, 2, "hold")]);
    expect(pressLane(ngState, 2, 1.0, 1000)).toBe("marvelous");
    releaseLane(ngState, 2);
    advanceGameTime(ngState, 1.35, 1350);
    expect(ngState.ngCount).toBe(1);
    expect(ngState.combo).toBe(0);

    // Missed hold head should not double-count ngCount
    const missedHead = createGameState([makeHold(1.0, 2.0, 0, "hold")]);
    advanceGameTime(missedHead, 1.3, 1300);
    expect(missedHead.counts.miss).toBe(1);
    expect(missedHead.ngCount).toBe(0);
    expect(missedHead.entries[0].holdStatus).toBe("ng");
  });

  it("tracks roll refreshes and roll expiration", () => {
    const okRoll = createGameState([makeHold(1.0, 1.8, 0, "roll")]);
    expect(pressLane(okRoll, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(okRoll, 0);
    advanceGameTime(okRoll, 1.35, 1350);
    pressLane(okRoll, 0, 1.38, 1380); // refresh roll before 1.45 expiry
    advanceGameTime(okRoll, 1.76, 1760);
    expect(okRoll.okCount).toBe(1);
    expect(okRoll.ngCount).toBe(0);

    const droppedRoll = createGameState([makeHold(1.0, 2.0, 0, "roll")]);
    expect(pressLane(droppedRoll, 0, 1.0, 1000)).toBe("marvelous");
    advanceGameTime(droppedRoll, 1.5, 1500); // > 0.45s without re-tap
    expect(droppedRoll.ngCount).toBe(1);
    expect(droppedRoll.combo).toBe(0);
  });

  it("skips prior notes cleanly on forward seek and resets fully on restart", () => {
    const state = createGameState([
      makeTap(1.0, 0),
      makeTap(2.0, 1),
      makeTap(10.0, 2),
      makeTap(11.0, 3),
    ]);

    resetGameForSeek(state, 9.5);
    advanceGameTime(state, 9.6, 9600);
    expect(state.counts.miss).toBe(0);
    expect(state.judgedCount).toBe(0);
    expect(computeAccuracyPct(state)).toBe(100);

    expect(pressLane(state, 2, 10.0, 10000)).toBe("marvelous");
    expect(state.combo).toBe(1);

    // Restart to 0 restores all notes as pending
    resetGameForSeek(state, 0);
    expect(state.entries.every((e) => e.status === "pending")).toBe(true);
    expect(state.combo).toBe(0);
    expect(state.judgedCount).toBe(0);
  });

  it("computes letter grades and plays through a real bundled sample .sm chart cleanly", () => {
    expect(computeGrade(96.5)).toBe("S");
    expect(computeGrade(90.0)).toBe("A");
    expect(computeGrade(80.0)).toBe("B");
    expect(computeGrade(67.0)).toBe("C");
    expect(computeGrade(42.0)).toBe("D");

    const samplesDir = path.resolve(process.cwd(), "public", "samples");
    const credits = JSON.parse(
      fs.readFileSync(path.join(samplesDir, "credits.json"), "utf-8"),
    ) as Array<{ id: string }>;
    const smPath = path.join(samplesDir, `${credits[0].id}.sm`);
    const parsed = parseSm(fs.readFileSync(smPath, "utf-8"));
    const challenge = parsed.charts.find((c) => c.difficulty === "Challenge")!;
    const state = createGameState(challenge.notes);

    const events: Array<{ timeSec: number; col: 0 | 1 | 2 | 3; type: "press" | "release" }> = [];
    for (const entry of state.entries) {
      events.push({ timeSec: entry.note.timeSec, col: entry.note.col, type: "press" });
      const releaseTime =
        (entry.note.kind === "hold" || entry.note.kind === "roll") &&
        entry.note.endTimeSec !== undefined
          ? entry.note.endTimeSec + 0.01
          : entry.note.timeSec + 0.02;
      events.push({ timeSec: releaseTime, col: entry.note.col, type: "release" });
    }
    events.sort((a, b) =>
      a.timeSec !== b.timeSec ? a.timeSec - b.timeSec : a.type === "press" ? -1 : 1,
    );

    for (const ev of events) {
      if (ev.type === "press") {
        expect(pressLane(state, ev.col, ev.timeSec, ev.timeSec * 1000)).toBe(
          "marvelous",
        );
      } else {
        advanceGameTime(state, ev.timeSec, ev.timeSec * 1000);
        releaseLane(state, ev.col);
      }
    }

    const summary = summarizeGame(state);
    expect(summary.counts.miss).toBe(0);
    expect(summary.accuracyPct).toBeCloseTo(100, 5);
    expect(summary.grade).toBe("S");
    expect(summary.maxCombo).toBe(state.entries.length);
  });

  it("finalizes song-end and lag-spike holds/rolls accurately without false NG", () => {
    // Hold released 100ms before tail (within 250ms grace of 59.94s completeAt), then finalized at 60.2s
    const holdState = createGameState([makeHold(59.0, 60.0, 0, "hold")]);
    expect(pressLane(holdState, 0, 59.0, 59000)).toBe("marvelous");
    advanceGameTime(holdState, 59.9, 59900);
    releaseLane(holdState, 0);
    finalizeGame(holdState, 60.0, 60200);
    expect(holdState.okCount).toBe(1);
    expect(holdState.ngCount).toBe(0);

    // Roll alive past its own tail (expires at 60.10s > completeAt 59.89s), finalized past expiry
    const rollState = createGameState([makeHold(59.0, 59.95, 1, "roll")]);
    expect(pressLane(rollState, 1, 59.0, 59000)).toBe("marvelous");
    releaseLane(rollState, 1);
    pressLane(rollState, 1, 59.35, 59350); // rollExpiresSec = 59.80
    releaseLane(rollState, 1);
    pressLane(rollState, 1, 59.65, 59650); // rollExpiresSec = 60.10
    finalizeGame(rollState, 60.0, 60200);
    expect(rollState.okCount).toBe(1);
    expect(rollState.ngCount).toBe(0);

    // Hold tail slightly past trimmed audio duration while still held finalizes OK
    const tailPastAudio = createGameState([makeHold(59.0, 60.8, 2, "hold")]);
    expect(pressLane(tailPastAudio, 2, 59.0, 59000)).toBe("marvelous");
    finalizeGame(tailPastAudio, 60.0, 60000);
    expect(tailPastAudio.okCount).toBe(1);
    expect(tailPastAudio.activeHolds[2]).toBeNull();
  });

  it("handles exact timing boundaries, late deadzone, fast jacks, and mine filtering", () => {
    expect(classifyDelta(0.028)).toBe("marvelous");
    expect(classifyDelta(0.055)).toBe("perfect");
    expect(classifyDelta(0.1)).toBe("great");
    expect(classifyDelta(0.145)).toBe("good");
    expect(classifyDelta(0.146)).toBeNull();

    const mine: ParsedNote = {
      beat: 1,
      timeSec: 0.5,
      col: 0,
      kind: "mine",
      quant: 4,
    };
    const state = createGameState([
      mine,
      makeTap(1.0, 0),
      makeTap(1.1, 0), // 100ms fast jack on same lane
      makeTap(2.0, 1),
    ]);
    expect(state.entries).toHaveLength(3); // mine excluded

    // Fast jack: pressing at 1.04 hits earliest note (1.0), second press at 1.11 hits second note (1.1)
    expect(pressLane(state, 0, 1.04, 1040)).toBe("perfect");
    expect(pressLane(state, 0, 1.11, 1110)).toBe("marvelous");
    expect(state.combo).toBe(2);

    // Late deadzone (0.145 < delta <= 0.165): records late miss immediately without double-missing on advance
    expect(pressLane(state, 1, 2.155, 2155)).toBe("miss");
    expect(state.counts.miss).toBe(1);
    expect(state.combo).toBe(0);
    advanceGameTime(state, 2.17, 2170);
    expect(state.counts.miss).toBe(1);
  });

  it("penalizes wrong-lane and spam presses so mashing cannot rack up full combo", () => {
    const notes = [
      makeTap(1.0, 0),
      makeTap(1.5, 1),
      makeTap(2.0, 2),
      makeTap(2.5, 3),
      makeTap(3.0, 0),
    ];
    const quadState = createGameState(notes);

    // Quad-mashing all 4 lanes on every beat hits the real note + triggers 3 wrong-lane misses each beat.
    for (const n of notes) {
      for (const col of [0, 1, 2, 3] as const) {
        const res = pressLane(quadState, col, n.timeSec, Math.round(n.timeSec * 1000));
        expect(res).toBe(col === n.col ? "marvelous" : "miss");
        releaseLane(quadState, col);
      }
    }
    const quadSummary = summarizeGame(quadState);
    expect(quadSummary.fullCombo).toBe(false);
    expect(quadSummary.counts.miss).toBe(15);
    expect(quadSummary.combo).toBe(0);
    expect(quadSummary.maxCombo).toBeLessThan(notes.length);
    expect(quadSummary.accuracyPct).toBeCloseTo(25, 1);
    expect(quadSummary.grade).toBe("D");

    // Rapidly mashing a lane in empty gaps between notes breaks combo and fails fullCombo.
    const mashState = createGameState([makeTap(1.0, 0), makeTap(2.0, 0)]);
    expect(pressLane(mashState, 0, 1.0, 1000)).toBe("marvelous");
    expect(mashState.combo).toBe(1);
    expect(pressLane(mashState, 0, 1.4, 1400)).toBe("miss");
    expect(mashState.combo).toBe(0);
    expect(pressLane(mashState, 0, 2.0, 2000)).toBe("marvelous");
    expect(mashState.combo).toBe(1);
    expect(summarizeGame(mashState).fullCombo).toBe(false);

    // Post-song presses after all notes finish do NOT ruin a legitimate Full Combo.
    const cleanState = createGameState([makeTap(1.0, 0), makeTap(1.5, 1)]);
    expect(pressLane(cleanState, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(cleanState, 1, 1.5, 1500)).toBe("marvelous");
    advanceGameTime(cleanState, 1.8, 1800);
    expect(pressLane(cleanState, 2, 1.9, 1900)).toBeNull();
    expect(summarizeGame(cleanState).fullCombo).toBe(true);
    expect(cleanState.counts.miss).toBe(0);

    // Multiple trailing drum taps across the 60ms early-completion tail and 300ms
    // post-roll reaction window are forgiven on the roll lane, while taps after
    // the 300ms window or on a wrong lane still break combo.
    const rollEarlyGrace = createGameState([
      makeHold(1.0, 1.8, 0, "roll"),
      makeTap(3.0, 1),
    ]);
    expect(pressLane(rollEarlyGrace, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(rollEarlyGrace, 0);
    expect(pressLane(rollEarlyGrace, 0, 1.4, 1400)).toBeNull();
    releaseLane(rollEarlyGrace, 0);
    advanceGameTime(rollEarlyGrace, 1.76, 1760);
    expect(rollEarlyGrace.okCount).toBe(1);
    // Natural fast drumming across the visual tail (1.77s, 1.86s, 1.98s) must NOT miss.
    expect(pressLane(rollEarlyGrace, 0, 1.77, 1770)).toBeNull();
    releaseLane(rollEarlyGrace, 0);
    expect(pressLane(rollEarlyGrace, 0, 1.86, 1860)).toBeNull();
    releaseLane(rollEarlyGrace, 0);
    expect(pressLane(rollEarlyGrace, 0, 1.98, 1980)).toBeNull();
    releaseLane(rollEarlyGrace, 0);
    expect(rollEarlyGrace.counts.miss).toBe(0);
    expect(rollEarlyGrace.combo).toBe(1);
    // Wrong-lane press right after the roll still misses immediately.
    expect(pressLane(rollEarlyGrace, 2, 2.02, 2020)).toBe("miss");
    expect(rollEarlyGrace.counts.miss).toBe(1);

    const rollState = createGameState([
      makeHold(1.0, 1.8, 0, "roll"),
      makeTap(3.0, 1),
    ]);
    expect(pressLane(rollState, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(rollState, 0);
    expect(pressLane(rollState, 0, 1.35, 1350)).toBeNull();
    releaseLane(rollState, 0);
    advanceGameTime(rollState, 1.76, 1760);
    expect(rollState.okCount).toBe(1);
    expect(pressLane(rollState, 0, 1.85, 1850)).toBeNull();
    expect(pressLane(rollState, 0, 1.95, 1950)).toBeNull();
    expect(rollState.counts.miss).toBe(0);
    expect(rollState.combo).toBe(1);
    // Spam press after the 300ms post-roll window (> 2.10s) breaks combo.
    expect(pressLane(rollState, 0, 2.15, 2150)).toBe("miss");
    expect(rollState.counts.miss).toBe(1);
    expect(rollState.combo).toBe(0);

    // Ultra-short roll (<=50ms) also forgives immediate trailing drum taps on its lane.
    const shortRollState = createGameState([
      makeHold(1.0, 1.04, 1, "roll"),
      makeTap(2.5, 0),
    ]);
    expect(pressLane(shortRollState, 1, 1.0, 1000)).toBe("marvelous");
    releaseLane(shortRollState, 1);
    expect(pressLane(shortRollState, 1, 1.12, 1120)).toBeNull();
    expect(shortRollState.counts.miss).toBe(0);
    expect(shortRollState.combo).toBe(1);

    // Pre-song warmup (>350ms before first note) is forgiven; wrong-lane press <=350ms before first note misses.
    const warmupState = createGameState([makeTap(1.0, 2)]);
    expect(pressLane(warmupState, 0, 0.5, 500)).toBeNull();
    expect(warmupState.counts.miss).toBe(0);
    expect(pressLane(warmupState, 0, 0.75, 750)).toBe("miss");
    expect(warmupState.counts.miss).toBe(1);
    expect(summarizeGame(warmupState).fullCombo).toBe(false);

    // Wrong-lane press while holding an active hold on another lane triggers a miss.
    const holdWrongLane = createGameState([
      makeHold(1.0, 3.0, 0, "hold"),
      makeTap(2.0, 1),
    ]);
    expect(pressLane(holdWrongLane, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(holdWrongLane, 3, 1.5, 1500)).toBe("miss");
    expect(holdWrongLane.combo).toBe(0);

    // Earlier long hold outliving a final tap keeps maxChartEndSec active even after the hold drops.
    const longHoldEnd = createGameState([
      makeHold(1.0, 4.0, 0, "hold"),
      makeTap(2.0, 1),
    ]);
    expect(pressLane(longHoldEnd, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(longHoldEnd, 1, 2.0, 2000)).toBe("marvelous");
    releaseLane(longHoldEnd, 0);
    advanceGameTime(longHoldEnd, 2.5, 2500); // hold NG, no pending notes left, but timeSec <= 4.0 + 0.165
    expect(pressLane(longHoldEnd, 2, 3.5, 3500)).toBe("miss");
    // Late-deadzone tap immediately after a roll still judges as late miss (not swallowed by roll grace).
    const rollToTap = createGameState([
      makeHold(1.0, 1.8, 0, "roll"),
      makeTap(1.85, 0),
    ]);
    expect(pressLane(rollToTap, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(rollToTap, 0);
    expect(pressLane(rollToTap, 0, 1.4, 1400)).toBeNull();
    releaseLane(rollToTap, 0);
    advanceGameTime(rollToTap, 1.76, 1760);
    expect(rollToTap.okCount).toBe(1);
    expect(pressLane(rollToTap, 0, 2.005, 2005)).toBe("miss");
    expect(rollToTap.lastJudgment?.timing).toBe("late");
    expect(rollToTap.counts.miss).toBe(1);
    // Subsequent spam press inside the old roll's 200ms window must NOT be forgiven
    // because late-missing the tap cleared lastRollEndSec.
    expect(pressLane(rollToTap, 0, 1.99, 1990)).toBe("miss");

    // Hitting a tap right after a roll also clears lastRollEndSec so an extra spam
    // tap inside [endSec, endSec + 0.20] is penalized as a miss.
    const rollHitThenSpam = createGameState([
      makeHold(1.0, 1.8, 0, "roll"),
      makeTap(1.85, 0),
      makeTap(3.0, 1),
    ]);
    expect(pressLane(rollHitThenSpam, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(rollHitThenSpam, 0);
    expect(pressLane(rollHitThenSpam, 0, 1.4, 1400)).toBeNull();
    releaseLane(rollHitThenSpam, 0);
    advanceGameTime(rollHitThenSpam, 1.76, 1760);
    expect(rollHitThenSpam.okCount).toBe(1);
    expect(pressLane(rollHitThenSpam, 0, 1.85, 1850)).toBe("marvelous");
    expect(pressLane(rollHitThenSpam, 0, 1.92, 1920)).toBe("miss");
    expect(rollHitThenSpam.counts.miss).toBe(1);
    expect(rollHitThenSpam.combo).toBe(0);
  });

  it("handles mid-play backward seeks, back-to-back holds, ultra-short holds, and sub-frame hold re-press", () => {
    // Mid-play backward seek restores previously hit/missed notes & clears active holds
    const seekState = createGameState([
      makeTap(1.0, 0),
      makeHold(2.0, 3.0, 1, "hold"),
      makeTap(4.0, 2),
    ]);
    expect(pressLane(seekState, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(seekState, 1, 2.0, 2000)).toBe("marvelous");
    resetGameForSeek(seekState, 1.5);
    expect(seekState.entries[0].status).toBe("skipped");
    expect(seekState.entries[1].status).toBe("pending");
    expect(seekState.entries[1].holdStatus).toBeUndefined();
    expect(seekState.activeHolds[1]).toBeNull();
    expect(seekState.entries[2].status).toBe("pending");

    // Back-to-back holds on same lane hit early (before Hold 1 completeAt=1.44) still credit Hold 1 OK
    const b2b = createGameState([
      makeHold(1.0, 1.5, 0, "hold"),
      makeHold(1.5, 2.0, 0, "hold"),
    ]);
    expect(pressLane(b2b, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(b2b, 0, 1.41, 1410)).toBe("great");
    expect(b2b.okCount).toBe(1);
    expect(b2b.judgedCount).toBe(3); // 2 heads + 1 completed hold
    expect(b2b.activeHolds[0]?.note.timeSec).toBe(1.5);

    // Ultra-short hold (<= 0.05s) marks holdStatus "ok" immediately without staying active
    const tiny = createGameState([makeHold(1.0, 1.04, 3, "hold")]);
    expect(pressLane(tiny, 3, 1.0, 1000)).toBe("marvelous");
    expect(tiny.entries[0].holdStatus).toBe("ok");
    expect(tiny.activeHolds[3]).toBeNull();

    // Sub-frame hold re-press + release refreshes holdLastHeldSec
    const subFrame = createGameState([makeHold(1.0, 2.0, 2, "hold")]);
    expect(pressLane(subFrame, 2, 1.0, 1000)).toBe("marvelous");
    releaseLane(subFrame, 2);
    // Re-press and immediately release at 1.20s (within grace), no advanceGameTime between them
    pressLane(subFrame, 2, 1.2, 1200);
    releaseLane(subFrame, 2);
    // At 1.40s (200ms after 1.20s re-press, 400ms after 1.0s initial press) hold must still be alive
    advanceGameTime(subFrame, 1.4, 1400);
    expect(subFrame.ngCount).toBe(0);
    expect(subFrame.activeHolds[2]?.holdStatus).toBe("active");
  });

  it("tracks signed deltaSec, recentDeltas cap (max 8), early/late counts, and meanOffsetMs", () => {
    const notes: ParsedNote[] = [];
    for (let i = 0; i < 11; i++) {
      notes.push(makeTap(1.0 + i, (i % 4) as 0 | 1 | 2 | 3));
    }
    const state = createGameState(notes);

    // Before any hits: meanOffsetMs is null, fullCombo is false
    const emptySummary = summarizeGame(state);
    expect(emptySummary.meanOffsetMs).toBeNull();
    expect(emptySummary.fullCombo).toBe(false);
    expect(emptySummary.earlyCount).toBe(0);
    expect(emptySummary.lateCount).toBe(0);

    // 10 hits with known signed deltas (in seconds)
    const offsets = [
      -0.01, // 0: marvelous (within 28ms -> neither early nor late)
      -0.04, // 1: early perfect
      0.04, // 2: late perfect
      -0.08, // 3: early great
      0.08, // 4: late great
      -0.12, // 5: early good
      0.01, // 6: marvelous
      -0.05, // 7: early perfect
      0.03, // 8: late perfect
      -0.02, // 9: marvelous
    ];

    for (let i = 0; i < offsets.length; i++) {
      const pressTime = 1.0 + i + offsets[i];
      const nowMs = Math.round(pressTime * 1000);
      const judgment = pressLane(state, (i % 4) as 0 | 1 | 2 | 3, pressTime, nowMs);
      expect(judgment).not.toBeNull();
      expect(state.lastJudgment?.deltaSec).toBeCloseTo(offsets[i], 6);
    }

    // recentDeltas capped at latest 8 entries (indices 2..9)
    expect(state.recentDeltas).toHaveLength(8);
    expect(state.recentDeltas[0].deltaSec).toBeCloseTo(offsets[2], 6);
    expect(state.recentDeltas[7].deltaSec).toBeCloseTo(offsets[9], 6);

    expect(state.earlyCount).toBe(4);
    expect(state.lateCount).toBe(3);
    expect(state.timedHitCount).toBe(10);

    const expectedMeanMs =
      Math.round((offsets.reduce((acc, v) => acc + v, 0) / offsets.length) * 10000) / 10;
    const fcSummary = summarizeGame(state);
    expect(fcSummary.earlyCount).toBe(4);
    expect(fcSummary.lateCount).toBe(3);
    expect(fcSummary.meanOffsetMs).toBeCloseTo(expectedMeanMs, 5);
    expect(fcSummary.fullCombo).toBe(true);

    // Missing the 11th note sets lastJudgment.deltaSec to undefined and clears fullCombo
    advanceGameTime(state, 11.3, 11300);
    expect(state.lastJudgment?.judgment).toBe("miss");
    expect(state.lastJudgment?.deltaSec).toBeUndefined();
    const missedSummary = summarizeGame(state);
    expect(missedSummary.fullCombo).toBe(false);
    // Misses must not pollute timedHitCount / meanOffsetMs
    expect(missedSummary.meanOffsetMs).toBeCloseTo(expectedMeanMs, 5);
  });

  it("tracks holdOkCount/holdNgCount, combo milestones (25, 50, 100, 150), and resets all new state on seek", () => {
    const notes: ParsedNote[] = [];
    for (let i = 0; i < 155; i++) {
      notes.push(makeTap(1.0 + i * 0.5, (i % 4) as 0 | 1 | 2 | 3));
    }
    const state = createGameState(notes);

    const triggered: number[] = [];
    let prevAtMs: number | null = null;
    for (let i = 0; i < 155; i++) {
      const t = 1.0 + i * 0.5;
      const nowMs = Math.round(t * 1000);
      expect(pressLane(state, (i % 4) as 0 | 1 | 2 | 3, t, nowMs)).toBe("marvelous");
      if (state.milestoneCombo && state.milestoneCombo.atMs !== prevAtMs) {
        triggered.push(state.milestoneCombo.combo);
        prevAtMs = state.milestoneCombo.atMs;
      }
    }

    expect(triggered).toEqual([25, 50, 100, 150]);
    expect(state.milestoneCombo?.combo).toBe(150);

    const summary = summarizeGame(state);
    expect(summary.fullCombo).toBe(true);
    expect(summary.meanOffsetMs).toBe(0);

    // Holds & rolls update holdOkCount / holdNgCount and NG clears milestoneCombo
    const holdState = createGameState([
      makeHold(1.0, 1.8, 0, "hold"),
      makeHold(2.0, 2.8, 1, "roll"),
    ]);
    expect(pressLane(holdState, 0, 1.0, 1000)).toBe("marvelous");
    advanceGameTime(holdState, 1.76, 1760);
    releaseLane(holdState, 0);
    expect(holdState.holdOkCount).toBe(1);
    expect(holdState.holdNgCount).toBe(0);

    expect(pressLane(holdState, 1, 2.0, 2000)).toBe("marvelous");
    advanceGameTime(holdState, 2.55, 2550); // roll expires
    expect(holdState.holdOkCount).toBe(1);
    expect(holdState.holdNgCount).toBe(1);
    expect(holdState.milestoneCombo).toBeNull();

    const holdSummary = summarizeGame(holdState);
    expect(holdSummary.holdOkCount).toBe(1);
    expect(holdSummary.holdNgCount).toBe(1);
    expect(holdSummary.okCount).toBe(1);
    expect(holdSummary.ngCount).toBe(1);
    expect(holdSummary.fullCombo).toBe(false);

    // resetGameForSeek clears all new telemetry fields cleanly
    resetGameForSeek(state, 0);
    expect(state.recentDeltas).toEqual([]);
    expect(state.earlyCount).toBe(0);
    expect(state.lateCount).toBe(0);
    expect(state.deltaSumSec).toBe(0);
    expect(state.timedHitCount).toBe(0);
    expect(state.holdOkCount).toBe(0);
    expect(state.holdNgCount).toBe(0);
    expect(state.milestoneCombo).toBeNull();
    expect(summarizeGame(state).meanOffsetMs).toBeNull();
    expect(summarizeGame(state).fullCombo).toBe(false);
  });
});
