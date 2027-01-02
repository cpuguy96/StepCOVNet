import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  advanceGameTime,
  classifyDelta,
  clearVisualLaneGlow,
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

    // Late deadzone (0.145 < delta <= 0.180): records late miss immediately without double-missing on advance
    expect(pressLane(state, 1, 2.155, 2155)).toBe("miss");
    expect(state.lastJudgment?.timing).toBe("late");
    expect(state.counts.miss).toBe(1);
    expect(state.combo).toBe(0);
    advanceGameTime(state, 2.25, 2250);
    expect(state.counts.miss).toBe(1);
  });

  it("enforces StepMania/ITG per-lane rules: empty columns never miss, symmetric early/late miss on real notes, and strict note conservation", () => {
    // 1. Pressing an empty column while notes exist in OTHER columns NEVER counts as a miss
    //    or breaks combo (matches StepMania 5 / ITGmania / DDR / osu!mania).
    const multiColState = createGameState([
      makeTap(1.0, 0),
      makeTap(1.0, 2), // jump on lanes 0 & 2 while lanes 1 & 3 are empty
      makeTap(1.5, 3),
      makeTap(2.0, 0),
    ]);

    // Pressing empty Down (col 1) or Right (col 3) right on the beat does NOT miss
    expect(pressLane(multiColState, 1, 1.0, 1000)).toBeNull();
    expect(pressLane(multiColState, 3, 1.0, 1000)).toBeNull();
    expect(multiColState.counts.miss).toBe(0);
    expect(multiColState.judgedCount).toBe(0);
    expect(multiColState.pressedLanes[1]).toBe(true); // visual feedback still lights lane
    releaseLane(multiColState, 1, 1020);
    releaseLane(multiColState, 3, 1020);

    // Hitting the actual jump arrows scores Marvelous cleanly
    expect(pressLane(multiColState, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(multiColState, 2, 1.0, 1000)).toBe("marvelous");
    expect(multiColState.combo).toBe(2);

    // Pressing empty Down (col 1) in a gap between notes or alongside col 3's note does NOT break combo
    expect(pressLane(multiColState, 1, 1.25, 1250)).toBeNull();
    expect(pressLane(multiColState, 1, 1.5, 1500)).toBeNull();
    expect(multiColState.combo).toBe(2);
    expect(pressLane(multiColState, 3, 1.5, 1500)).toBe("marvelous");
    expect(multiColState.combo).toBe(3);

    // Wrong-column press (pressing col 2 instead of col 0 at 2.0s) does NOT double-penalize:
    // col 2 is ignored (0 misses), and col 0's unhit note misses once at 2.18s -> total misses = 1 (not 2)
    expect(pressLane(multiColState, 2, 2.0, 2000)).toBeNull();
    expect(multiColState.counts.miss).toBe(0);
    finalizeGame(multiColState, 2.5, 2500);
    const multiSummary = summarizeGame(multiColState);
    expect(multiSummary.counts.miss).toBe(1);
    expect(
      multiSummary.counts.marvelous +
        multiSummary.counts.perfect +
        multiSummary.counts.great +
        multiSummary.counts.good +
        multiSummary.counts.miss,
    ).toBe(multiSummary.totalNotes);

    // 2. Empty-lane press while holding an active hold on another lane keeps hold & combo intact
    const holdOtherLane = createGameState([
      makeHold(1.0, 3.0, 0, "hold"),
      makeTap(2.0, 2),
    ]);
    expect(pressLane(holdOtherLane, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(holdOtherLane, 1, 1.5, 1500)).toBeNull(); // col 1 empty
    expect(holdOtherLane.counts.miss).toBe(0);
    expect(holdOtherLane.combo).toBe(1);
    expect(holdOtherLane.activeHolds[0]?.holdStatus).toBe("active");

    // 3. Symmetric early-miss (StepMania W5 / Boo: 145ms < |delta| <= 180ms) on a REAL note in THAT column:
    //    - Pressing well outside ±180ms (e.g. 250ms early) is ignored (no miss)
    //    - Pressing 160ms early consumes THAT note as an early miss without double-missing later
    const earlyMissState = createGameState([
      makeTap(1.0, 0),
      makeTap(2.0, 0),
      makeHold(3.0, 3.8, 1, "hold"),
    ]);
    expect(pressLane(earlyMissState, 0, 0.75, 750)).toBeNull(); // 250ms early -> outside 180ms
    expect(earlyMissState.counts.miss).toBe(0);
    expect(pressLane(earlyMissState, 0, 1.0, 1000)).toBe("marvelous");
    expect(earlyMissState.combo).toBe(1);

    // 160ms early on col 0's 2.0s note -> early miss, breaks combo, marks note missed
    expect(pressLane(earlyMissState, 0, 1.84, 1840)).toBe("miss");
    expect(earlyMissState.lastJudgment?.timing).toBe("early");
    expect(earlyMissState.counts.miss).toBe(1);
    expect(earlyMissState.combo).toBe(0);
    // Passing 2.25s must NOT double-miss the 2.0s note
    advanceGameTime(earlyMissState, 2.25, 2250);
    expect(earlyMissState.counts.miss).toBe(1);

    // 160ms early on a hold head marks holdStatus "ng" without double-counting ngCount
    expect(pressLane(earlyMissState, 1, 2.84, 2840)).toBe("miss");
    expect(earlyMissState.lastJudgment?.timing).toBe("early");
    expect(earlyMissState.entries[2].holdStatus).toBe("ng");
    expect(earlyMissState.ngCount).toBe(0);
    finalizeGame(earlyMissState, 4.0, 4000);
    expect(earlyMissState.counts.miss).toBe(2);
    expect(
      earlyMissState.counts.marvelous +
        earlyMissState.counts.perfect +
        earlyMissState.counts.great +
        earlyMissState.counts.good +
        earlyMissState.counts.miss,
    ).toBe(earlyMissState.entries.length);

    // 4. Skipped-note recovery: if Note 1 is in late deadzone (+160ms) while Note 2 is dead-on (0ms),
    //    pressing hits Note 2 cleanly instead of wasting the tap on Note 1's late deadzone.
    const recoveryState = createGameState([makeTap(1.0, 0), makeTap(1.16, 0)]);
    expect(pressLane(recoveryState, 0, 1.16, 1160)).toBe("marvelous");
    expect(recoveryState.entries[1].status).toBe("hit");
    expect(recoveryState.entries[0].status).toBe("pending");
    advanceGameTime(recoveryState, 1.2, 1200);
    expect(recoveryState.entries[0].status).toBe("missed");
    expect(recoveryState.counts.miss).toBe(1);
    expect(recoveryState.counts.marvelous).toBe(1);

    // 5. Drumming an active roll refreshes the roll without prematurely hitting or early-missing
    //    a note right after the roll; trailing drum taps after the roll ends on an empty lane also never miss.
    const rollNearTap = createGameState([
      makeHold(1.0, 1.8, 0, "roll"),
      makeTap(1.86, 0),
    ]);
    expect(pressLane(rollNearTap, 0, 1.0, 1000)).toBe("marvelous");
    releaseLane(rollNearTap, 0);
    // Keep roll alive past 1.45s timeout before drumming near its tail
    expect(pressLane(rollNearTap, 0, 1.35, 1350)).toBeNull();
    releaseLane(rollNearTap, 0);
    // At 1.70s, roll is still active (completeAt = 1.74s) and next tap at 1.86s is 160ms away (early deadzone).
    // Drumming at 1.70s MUST refresh the roll and NOT early-miss the 1.86s tap!
    expect(pressLane(rollNearTap, 0, 1.7, 1700)).toBeNull();
    releaseLane(rollNearTap, 0);
    expect(rollNearTap.entries[1].status).toBe("pending");
    expect(rollNearTap.counts.miss).toBe(0);
    advanceGameTime(rollNearTap, 1.76, 1760);
    expect(rollNearTap.okCount).toBe(1);
    // Now hit the 1.86s tap cleanly, followed by a trailing empty tap at 2.0s (no next note -> null)
    expect(pressLane(rollNearTap, 0, 1.86, 1860)).toBe("marvelous");
    releaseLane(rollNearTap, 0);
    expect(pressLane(rollNearTap, 0, 2.0, 2000)).toBeNull();
    expect(rollNearTap.counts.miss).toBe(0);
    expect(summarizeGame(rollNearTap).fullCombo).toBe(true);

    // 6. Exact ±145ms (good) and ±180ms (miss) IEEE-754 boundaries + active-hold refresh suppressing early deadzone miss
    const goodBoundaryState = createGameState([makeTap(1.0, 0), makeTap(2.0, 1)]);
    expect(pressLane(goodBoundaryState, 0, 0.855, 855)).toBe("good"); // exact -145ms (never swallowed)
    expect(goodBoundaryState.lastJudgment?.timing).toBe("early");
    expect(pressLane(goodBoundaryState, 1, 2.145, 2145)).toBe("good"); // exact +145ms (never swallowed)
    expect(goodBoundaryState.lastJudgment?.timing).toBe("late");
    expect(goodBoundaryState.counts.good).toBe(2);

    const boundaryState = createGameState([makeTap(1.0, 0), makeTap(2.0, 1)]);
    expect(pressLane(boundaryState, 0, 0.819, 819)).toBeNull(); // -181ms -> outside ±180ms
    expect(pressLane(boundaryState, 0, 0.82, 820)).toBe("miss"); // exact -180ms -> early miss
    expect(boundaryState.lastJudgment?.timing).toBe("early");
    expect(pressLane(boundaryState, 1, 2.18, 2180)).toBe("miss"); // exact +180ms -> late miss
    expect(boundaryState.lastJudgment?.timing).toBe("late");
    expect(boundaryState.counts.miss).toBe(2);

    const holdRefreshNoEarlyMiss = createGameState([
      makeHold(1.0, 2.0, 0, "hold"),
      makeTap(2.09, 0),
    ]);
    expect(pressLane(holdRefreshNoEarlyMiss, 0, 1.0, 1000)).toBe("marvelous");
    advanceGameTime(holdRefreshNoEarlyMiss, 1.85, 1850);
    releaseLane(holdRefreshNoEarlyMiss, 0);
    // Re-grabbing active hold at 1.92s (within 250ms grace, before completeAt=1.94s,
    // and 170ms before next tap at 2.09s -> early deadzone) refreshes hold grace
    // and MUST NOT early-miss the 2.09s tap!
    expect(pressLane(holdRefreshNoEarlyMiss, 0, 1.92, 1920)).toBeNull();
    expect(holdRefreshNoEarlyMiss.entries[1].status).toBe("pending");
    expect(holdRefreshNoEarlyMiss.counts.miss).toBe(0);
    advanceGameTime(holdRefreshNoEarlyMiss, 1.96, 1960);
    expect(holdRefreshNoEarlyMiss.okCount).toBe(1);
    releaseLane(holdRefreshNoEarlyMiss, 0);
    expect(pressLane(holdRefreshNoEarlyMiss, 0, 2.09, 2090)).toBe("marvelous");
    expect(summarizeGame(holdRefreshNoEarlyMiss).fullCombo).toBe(true);

    // 7. Post-song presses never ruin a legitimate Full Combo
    const cleanState = createGameState([makeTap(1.0, 0), makeTap(1.5, 1)]);
    expect(pressLane(cleanState, 0, 1.0, 1000)).toBe("marvelous");
    expect(pressLane(cleanState, 1, 1.5, 1500)).toBe("marvelous");
    advanceGameTime(cleanState, 1.8, 1800);
    expect(pressLane(cleanState, 2, 1.9, 1900)).toBeNull();
    expect(summarizeGame(cleanState).fullCombo).toBe(true);
    expect(cleanState.counts.miss).toBe(0);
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

  it("never flashes unpressed lanes on releaseLane and clears all visual lane glow via clearVisualLaneGlow", () => {
    const state = createGameState([makeTap(1.0, 0)]);

    // Calling releaseLane on unpressed lanes must NOT stamp laneReleaseMs
    releaseLane(state, 0, 500);
    releaseLane(state, 1, 500);
    releaseLane(state, 2, 500);
    releaseLane(state, 3, 500);
    expect(state.pressedLanes).toEqual([false, false, false, false]);
    expect(state.laneReleaseMs).toEqual([0, 0, 0, 0]);

    // Pressing then releasing stamps only the pressed lane; double-release preserves first timestamp
    pressLane(state, 1, 1.0, 1000);
    releaseLane(state, 1, 1030);
    releaseLane(state, 1, 1500);
    expect(state.lanePressMs[1]).toBe(1000);
    expect(state.laneReleaseMs[1]).toBe(1030);
    expect(state.laneReleaseMs[0]).toBe(0);

    // Omitting nowMs falls back to lanePressMs[col] cleanly on an active press
    pressLane(state, 0, 1.02, 1020);
    releaseLane(state, 0);
    expect(state.pressedLanes[0]).toBe(false);
    expect(state.laneReleaseMs[0]).toBe(1020);

    pressLane(state, 2, 1.05, 1050);
    expect(state.pressedLanes[2]).toBe(true);
    clearVisualLaneGlow(state);
    expect(state.pressedLanes).toEqual([false, false, false, false]);
    expect(state.lanePressMs).toEqual([0, 0, 0, 0]);
    expect(state.laneReleaseMs).toEqual([0, 0, 0, 0]);
  });

  it("ignores non-finite timestamps in advanceGameTime/pressLane and finalizes holds cleanly when audioEndSec is NaN", () => {
    const hold: ParsedNote = {
      beat: 2,
      timeSec: 1.0,
      col: 0,
      kind: "hold",
      quant: 4,
      endBeat: 4,
      endTimeSec: 2.0,
    };
    const state = createGameState([hold, makeTap(3.0, 1)]);

    // Non-finite press/advance calls must never poison state or mark notes missed
    expect(pressLane(state, 0, Number.NaN, 500)).toBeNull();
    advanceGameTime(state, Number.POSITIVE_INFINITY, 600);
    expect(state.counts.miss).toBe(0);
    expect(state.judgedCount).toBe(0);

    // Hit hold head cleanly and keep lane pressed through audio EOF with NaN audioEndSec
    expect(pressLane(state, 0, 1.0, 1000)).toBe("marvelous");
    advanceGameTime(state, 1.95, 1950);
    finalizeGame(state, Number.NaN, 3500);

    // Held note completes as OK (not NG!), and unhit tap at 3.0s is finalized as Miss
    expect(state.holdOkCount).toBe(1);
    expect(state.holdNgCount).toBe(0);
    expect(state.counts.miss).toBe(1);

    // resetGameForSeek with NaN/negative resets all notes cleanly to pending
    resetGameForSeek(state, Number.NaN);
    expect(state.nextPendingCursor).toBe(0);
    expect(state.entries.every((e) => e.status === "pending")).toBe(true);
  });
});
