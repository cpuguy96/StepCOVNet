import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { createGameState } from "@chart/GameEngine";
import type { ParsedNote } from "@chart/SmParser";
import {
  START_COUNTDOWN_SEC,
  resolveStartCountdownFrame,
} from "../src/screens/PlayAlongScreen";
import {
  LANE_BEAM_DECAY_MS,
  MOBILE_QUANT_COLORS,
  computeJudgmentY,
  computeLanePressGlow,
  computeMobilePxPerBeat,
  computeMobileReceptorY,
  computeUpscrollThumbGuideY,
  drawMobilePlayCanvas,
  noteBeatToY,
  resolveTouchCol,
} from "../src/components/MobilePlayCanvas";

function createMockCtx() {
  const grad = { addColorStop: vi.fn() };
  return {
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "round",
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    clearRect: vi.fn(),
    beginPath: vi.fn(),
    closePath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    arcTo: vi.fn(),
    fill: vi.fn(),
    stroke: vi.fn(),
    clip: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    scale: vi.fn(),
    fillText: vi.fn(),
    strokeText: vi.fn(),
    drawImage: vi.fn(),
    createLinearGradient: vi.fn(() => grad),
    createRadialGradient: vi.fn(() => grad),
  } as unknown as CanvasRenderingContext2D;
}

const SAMPLE_NOTES: ParsedNote[] = [
  { beat: 1, timeSec: 0.5, col: 0, kind: "tap", quant: 4 },
  { beat: 1.5, timeSec: 0.75, col: 1, kind: "tap", quant: 8 },
  {
    beat: 2,
    timeSec: 1.0,
    col: 2,
    kind: "hold",
    quant: 4,
    endBeat: 4,
    endTimeSec: 2.0,
  },
  {
    beat: 2.5,
    timeSec: 1.25,
    col: 3,
    kind: "roll",
    quant: 16,
    endBeat: 3.5,
    endTimeSec: 1.75,
  },
  { beat: 3, timeSec: 1.5, col: 0, kind: "mine", quant: 4 },
];

describe("MobilePlayCanvas geometry", () => {
  it("places receptors in Hoober thumb sweet-spot for downscroll (~79-80%) and mirrored ~19% for upscroll", () => {
    const downY = computeMobileReceptorY(780, "down");
    const upY = computeMobileReceptorY(780, "up");
    // 780 * 0.19 = 148 -> clamped to 144px bottom clearance -> 636 (~81.5%)
    expect(downY).toBe(780 - 144);
    expect(upY).toBe(Math.round(780 * 0.19));
    expect(downY).toBeGreaterThan(upY + 400);
    // Mid-size playfield 640px -> 640 - round(640*0.19) = 518 (~80.9%)
    expect(computeMobileReceptorY(640, "down")).toBe(640 - Math.round(640 * 0.19));

    // Clamping on short screens
    expect(computeMobileReceptorY(180, "down")).toBe(140);
    expect(computeMobileReceptorY(180, "up")).toBe(40);
    expect(computeMobileReceptorY(Number.NaN, "down")).toBe(
      640 - Math.round(640 * 0.19),
    );
  });

  it("maps beats downward for downscroll and upward for upscroll", () => {
    const receptorDown = 600;
    const pxPerBeat = 200;
    // Upcoming note enters from top (y < receptorY) and moves DOWN toward receptor
    const yFarDown = noteBeatToY(4, 2, receptorDown, pxPerBeat, "down");
    const yNearDown = noteBeatToY(3, 2, receptorDown, pxPerBeat, "down");
    const yHitDown = noteBeatToY(2, 2, receptorDown, pxPerBeat, "down");
    expect(yFarDown).toBe(200);
    expect(yNearDown).toBe(400);
    expect(yHitDown).toBe(600);
    expect(yFarDown).toBeLessThan(yNearDown);
    expect(yNearDown).toBeLessThan(yHitDown);

    // Upscroll: upcoming note enters from bottom (y > receptorY) and moves UP toward receptor
    const receptorUp = 130;
    const yFarUp = noteBeatToY(4, 2, receptorUp, pxPerBeat, "up");
    const yNearUp = noteBeatToY(3, 2, receptorUp, pxPerBeat, "up");
    const yHitUp = noteBeatToY(2, 2, receptorUp, pxPerBeat, "up");
    expect(yFarUp).toBe(530);
    expect(yNearUp).toBe(330);
    expect(yHitUp).toBe(130);
    expect(yFarUp).toBeGreaterThan(yNearUp);
    expect(yNearUp).toBeGreaterThan(yHitUp);
  });

  it("resolves horizontal touch coordinates across 4 gapless lanes with clamping", () => {
    expect(resolveTouchCol(-20, 10, 400)).toBe(0);
    expect(resolveTouchCol(10, 10, 400)).toBe(0);
    expect(resolveTouchCol(109, 10, 400)).toBe(0);
    expect(resolveTouchCol(110, 10, 400)).toBe(1);
    expect(resolveTouchCol(210, 10, 400)).toBe(2);
    expect(resolveTouchCol(310, 10, 400)).toBe(3);
    expect(resolveTouchCol(999, 10, 400)).toBe(3);
    expect(resolveTouchCol(100, 0, 0)).toBe(0);
    expect(resolveTouchCol(Number.NaN, 0, 400)).toBe(0);
  });

  it("scales pxPerBeat cleanly with speed and BPM and uses distinct quant colors", () => {
    const base = computeMobilePxPerBeat(1.0, 780, 616, "down", 120);
    const faster = computeMobilePxPerBeat(2.0, 780, 616, "down", 120);
    expect(faster).toBeCloseTo(base * 2, 4);
    expect(MOBILE_QUANT_COLORS[4]).toBe("#FF3B5C");
    expect(MOBILE_QUANT_COLORS[8]).toBe("#3B82F6");
    expect(MOBILE_QUANT_COLORS[12]).toBe("#A855F7");
    expect(MOBILE_QUANT_COLORS[16]).toBe("#FACC15");
    expect(MOBILE_QUANT_COLORS[24]).toBe("#14B8A6");
  });

  it("places Judgment/Combo in upper-middle sightline clear of bottom thumbs", () => {
    const downReceptor = computeMobileReceptorY(800, "down");
    const downJudge = computeJudgmentY(800, "down", downReceptor);
    expect(downJudge).toBeLessThan(downReceptor - 100);
    expect(downJudge).toBeGreaterThan(90);

    const upReceptor = computeMobileReceptorY(800, "up");
    const upJudge = computeJudgmentY(800, "up", upReceptor);
    expect(upJudge).toBeGreaterThan(upReceptor + 100);
    expect(upJudge).toBeLessThan(660);
  });

  it("renders downscroll, upscroll, autoplay, and backdrop without throwing", () => {
    const ctx = createMockCtx();
    const state = createGameState(SAMPLE_NOTES);
    state.pressedLanes[0] = true;
    state.lastJudgment = { judgment: "marvelous", timing: null, atMs: 1000 };
    state.combo = 12;
    state.laneBursts[0] = { color: "#38BDF8", atMs: 1020 };

    const bgImage = {
      complete: true,
      naturalWidth: 512,
      naturalHeight: 512,
      width: 512,
      height: 512,
    } as unknown as HTMLImageElement;

    expect(() =>
      drawMobilePlayCanvas({
        ctx,
        width: 390,
        height: 760,
        timeSec: 1.0,
        beatPos: 2.0,
        bpm: 120,
        speed: 1.0,
        scrollDirection: "down",
        notes: SAMPLE_NOTES,
        gameState: state,
        autoplay: false,
        pressedLanes: [true, false, false, false],
        nowMs: 1050,
        bgImage,
      }),
    ).not.toThrow();

    expect(() =>
      drawMobilePlayCanvas({
        ctx,
        width: 390,
        height: 760,
        timeSec: 1.1,
        beatPos: 2.2,
        bpm: 120,
        speed: 1.5,
        scrollDirection: "up",
        notes: SAMPLE_NOTES,
        gameState: null,
        autoplay: true,
        nowMs: 1100,
      }),
    ).not.toThrow();

    expect(ctx.drawImage).toHaveBeenCalled();
    expect(ctx.fillText).toHaveBeenCalled();
  });

  it("renders bottom thumb-guide chevrons only in upscroll mode", () => {
    const countTranslatesAt = (
      direction: "down" | "up",
      predicate: (y: number) => boolean,
    ) => {
      const ctx = createMockCtx();
      drawMobilePlayCanvas({
        ctx,
        width: 390,
        height: 760,
        timeSec: -2.0,
        beatPos: -4.0,
        bpm: 120,
        speed: 1.0,
        scrollDirection: direction,
        notes: [],
        gameState: null,
        autoplay: false,
        nowMs: 100,
      });
      const calls = (ctx.translate as unknown as ReturnType<typeof vi.fn>).mock.calls;
      return calls.filter((args) => predicate(Number(args[1]))).length;
    };

    const downReceptorY = computeMobileReceptorY(760, "down");
    const upReceptorY = computeMobileReceptorY(760, "up");
    const expectedGuideY = computeUpscrollThumbGuideY(760, upReceptorY);
    // Strictly clear of the 34px gesture guard (never H - 56)
    expect(760 - expectedGuideY).toBeGreaterThanOrEqual(76);

    // In downscroll, no duplicate mini guide chevrons are drawn below the bottom receptors.
    expect(countTranslatesAt("down", (y) => y > downReceptorY + 24)).toBe(0);

    // In upscroll, 4 subtle guide chevrons are drawn at ~80% height (computeUpscrollThumbGuideY).
    expect(countTranslatesAt("up", (y) => y === expectedGuideY)).toBe(4);
  });

  it("parks playfield calmly during 3-2-1 start countdown before gliding into natural runway", () => {
    expect(START_COUNTDOWN_SEC).toBe(1.8);
    expect(resolveStartCountdownFrame(0.0, 0.97)).toEqual({
      phase: "start-countdown",
      songTimeSec: -0.97,
      countdownStep: 3,
    });
    expect(resolveStartCountdownFrame(0.85, 0.97)).toEqual({
      phase: "start-countdown",
      songTimeSec: -0.97,
      countdownStep: 2,
    });
    expect(resolveStartCountdownFrame(1.5, 0.97)).toEqual({
      phase: "start-countdown",
      songTimeSec: -0.97,
      countdownStep: 1,
    });
    const inRunway = resolveStartCountdownFrame(2.2, 0.97);
    expect(inRunway.phase).toBe("leadin");
    expect(inRunway.countdownStep).toBeNull();
    expect(inRunway.songTimeSec).toBeCloseTo(-0.57, 5);

    expect(resolveStartCountdownFrame(2.8, 0.97)).toEqual({
      phase: "playing",
      songTimeSec: 0,
      countdownStep: null,
    });
    // Track with 0s lead-in starts playing cleanly right after 3-2-1 finishes
    expect(resolveStartCountdownFrame(1.8, 0)).toEqual({
      phase: "playing",
      songTimeSec: 0,
      countdownStep: null,
    });
  });

  it("computes smooth decaying press beams and lifts hold OK/NG badges above thumbs without fake MARVELOUS in Autoplay", () => {
    expect(computeLanePressGlow(true, 1000, 0, 1050)).toBe(1);
    expect(computeLanePressGlow(false, 1000, 1010, 1040)).toBeGreaterThan(0.5);
    expect(
      computeLanePressGlow(false, 1000, 1010, 1010 + LANE_BEAM_DECAY_MS + 10),
    ).toBe(0);

    // Manual play: hold OK badge renders well above bottom receptor so thumbs never cover it
    const playCtx = createMockCtx();
    const state = createGameState(SAMPLE_NOTES);
    state.holdFeedback[2] = { result: "ok", atMs: 1000 };
    const downReceptorY = computeMobileReceptorY(760, "down");
    drawMobilePlayCanvas({
      ctx: playCtx,
      width: 390,
      height: 760,
      timeSec: 2.0,
      beatPos: 4.0,
      bpm: 120,
      speed: 1.0,
      scrollDirection: "down",
      notes: SAMPLE_NOTES,
      gameState: state,
      autoplay: false,
      pressedLanes: [false, false, false, false],
      pressedPressMs: [0, 0, 990, 0],
      pressedReleaseMs: [0, 0, 1010, 0],
      nowMs: 1040,
    });
    const playFillCalls = (
      playCtx.fillText as unknown as ReturnType<typeof vi.fn>
    ).mock.calls;
    const okCall = playFillCalls.find((call) => call[0] === "OK");
    expect(okCall).toBeDefined();
    expect(Number(okCall![2])).toBeLessThan(downReceptorY - 50);

    // Autoplay renders calm AUTOPLAY cue and never fakes player MARVELOUS judgments
    const autoCtx = createMockCtx();
    drawMobilePlayCanvas({
      ctx: autoCtx,
      width: 390,
      height: 760,
      timeSec: 0.52,
      beatPos: 1.04,
      bpm: 120,
      speed: 1.0,
      scrollDirection: "down",
      notes: SAMPLE_NOTES,
      gameState: null,
      autoplay: true,
      nowMs: 1000,
    });
    const autoTexts = (
      autoCtx.fillText as unknown as ReturnType<typeof vi.fn>
    ).mock.calls.map((call) => String(call[0]));
    expect(autoTexts).toContain("AUTOPLAY");
    expect(autoTexts).not.toContain("MARVELOUS");
  });

  it("locks each touch to its initial lane on touchmove and fires hold completion haptics in PlayAlongScreen", () => {
    const screenSrc = fs.readFileSync(
      path.resolve(process.cwd(), "src", "screens", "PlayAlongScreen.tsx"),
      "utf-8",
    );
    const inputSrc = fs.readFileSync(
      path.resolve(process.cwd(), "src", "hooks", "usePlayAlongInput.ts"),
      "utf-8",
    );
    const loopSrc = fs.readFileSync(
      path.resolve(process.cwd(), "src", "hooks", "usePlayAlongRenderLoop.ts"),
      "utf-8",
    );
    const effectsSrc = fs.readFileSync(
      path.resolve(process.cwd(), "src", "hooks", "usePlayAlongEffects.ts"),
      "utf-8",
    );
    const combinedSrc = `${screenSrc}\n${inputSrc}\n${loopSrc}\n${effectsSrc}`;
    expect(loopSrc).toContain("triggerHoldCompleteHaptic");
    const touchMoveStart = inputSrc.indexOf("const handleTouchMove =");
    const touchMoveEnd = inputSrc.indexOf("const handleTouchEnd =", touchMoveStart);
    expect(touchMoveStart).toBeGreaterThan(-1);
    expect(touchMoveEnd).toBeGreaterThan(touchMoveStart);
    const touchMoveBody = inputSrc.slice(touchMoveStart, touchMoveEnd);
    expect(touchMoveBody).toContain("e.preventDefault()");
    expect(touchMoveBody).not.toContain("triggerLaneDown(");
    expect(touchMoveBody).not.toContain("triggerLaneUp(");
    expect(touchMoveBody).not.toContain("resolveTouchCol(");

    // Pointer fallback locks per pointerId without slide-to-switch onPointerMove and ignores non-primary mouse buttons
    expect(combinedSrc).not.toContain("handlePointerMove");
    expect(combinedSrc).not.toContain("onPointerMove");
    expect(inputSrc).toContain("pointerLanesRef");
    expect(inputSrc).toContain('e.pointerType === "mouse" && e.button !== 0');
    expect(screenSrc).toContain("onLostPointerCapture={handlePointerUp}");

    // Lead-in hits are judged identically to Web (unclamped signed songTimeRef.current + advanceGameTime in leadin)
    const laneDownStart = inputSrc.indexOf("const triggerLaneDown =");
    const laneDownEnd = inputSrc.indexOf("const triggerLaneUp =", laneDownStart);
    expect(laneDownStart).toBeGreaterThan(-1);
    expect(laneDownEnd).toBeGreaterThan(laneDownStart);
    const laneDownBody = inputSrc.slice(laneDownStart, laneDownEnd);
    expect(laneDownBody).toContain('phaseRef.current !== "playing" && phaseRef.current !== "leadin"');
    expect(laneDownBody).toMatch(
      /applyAudioOffsetSec\(\s*songTimeRef\.current\s*,\s*audioOffsetRef\.current\s*,?\s*\)/,
    );
    expect(laneDownBody).not.toContain("Math.max(0");

    const leadInStart = loopSrc.indexOf('else if (curPhase === "leadin")');
    const leadInEnd = loopSrc.indexOf('else if (curPhase === "countdown")', leadInStart);
    expect(leadInStart).toBeGreaterThan(-1);
    expect(leadInEnd).toBeGreaterThan(leadInStart);
    expect(loopSrc.slice(leadInStart, leadInEnd)).toContain("advanceGameTime(");

    // releaseAllInputs never flashes unpressed lanes and supports clearing visual glow on pause/restart/finish
    const releaseAllStart = inputSrc.indexOf("const releaseAllInputs =");
    const laneDownDecl = inputSrc.indexOf("const triggerLaneDown =", releaseAllStart);
    expect(releaseAllStart).toBeGreaterThan(-1);
    expect(laneDownDecl).toBeGreaterThan(releaseAllStart);
    const releaseAllBody = inputSrc.slice(releaseAllStart, laneDownDecl);
    expect(releaseAllBody).toMatch(
      /const wasPressed = pressedVisualRef\.current\[c\];[\s\S]*?else if \(wasPressed\)\s*\{\s*pressedReleaseMsRef\.current\[c\] = nowMs;/,
    );
    expect(releaseAllBody).toContain("clearVisualLaneGlow(gameStateRef.current)");

    // triggerLaneUp also gates pressedReleaseMsRef on wasPressed
    const laneUpStart = inputSrc.indexOf("const triggerLaneUp =");
    const keydownEffectStart = inputSrc.indexOf("const onKeyDown =", laneUpStart);
    expect(laneUpStart).toBeGreaterThan(-1);
    expect(keydownEffectStart).toBeGreaterThan(laneUpStart);
    expect(inputSrc.slice(laneUpStart, keydownEffectStart)).toMatch(
      /const wasPressed = pressedVisualRef\.current\[col\];[\s\S]*?if \(wasPressed\)\s*\{\s*pressedReleaseMsRef\.current\[col\] = nowMs;/,
    );

    // finishRun calls finalizeGame BEFORE releaseAllInputs(true) (strictly bounded within finishRun)
    const finishStart = screenSrc.indexOf("const finishRun =");
    const finishEnd = screenSrc.indexOf("const startPlaybackRun =", finishStart);
    expect(finishStart).toBeGreaterThan(-1);
    expect(finishEnd).toBeGreaterThan(finishStart);
    const finishBody = screenSrc.slice(finishStart, finishEnd);
    const finalizeIdx = finishBody.indexOf("finalizeGame(");
    const releaseIdx = finishBody.indexOf("releaseAllInputs(true)");
    expect(finalizeIdx).toBeGreaterThan(-1);
    expect(releaseIdx).toBeGreaterThan(finalizeIdx);

    // startPlaybackRun & handlePause clear visual glow via releaseAllInputs(true), and window.blur releases held inputs
    const pauseStart = screenSrc.indexOf("const handlePause =", finishEnd);
    const effectsCallStart = screenSrc.indexOf("usePlayAlongEffects(", pauseStart);
    expect(pauseStart).toBeGreaterThan(finishEnd);
    expect(effectsCallStart).toBeGreaterThan(pauseStart);
    expect(screenSrc.slice(finishEnd, pauseStart)).toContain("releaseAllInputs(true)");
    expect(screenSrc.slice(pauseStart, effectsCallStart)).toContain("releaseAllInputs(true)");

    const blurEffectStart = effectsSrc.indexOf("const onVisibility = () => {");
    expect(blurEffectStart).toBeGreaterThan(-1);
    const blurEffectBody = effectsSrc.slice(blurEffectStart);
    expect(blurEffectBody).toMatch(/const onWindowBlur = \(\) => \{\s*onReleaseAllInputs\(\);/);
    expect(blurEffectBody).toContain('window.addEventListener("blur", onWindowBlur)');
    expect(blurEffectBody).toContain('window.removeEventListener("blur", onWindowBlur)');

    // handleTouchEnd does not suppress clicks when paused/results with zero tracked touches
    const touchEndStart = inputSrc.indexOf("const handleTouchEnd =");
    const touchAddStart = inputSrc.indexOf('surface.addEventListener("touchstart"', touchEndStart);
    expect(touchEndStart).toBeGreaterThan(-1);
    expect(touchAddStart).toBeGreaterThan(touchEndStart);
    const touchEndBody = inputSrc.slice(touchEndStart, touchAddStart);
    expect(touchEndBody.indexOf("touchLanesRef.current.size === 0")).toBeGreaterThan(-1);
    expect(touchEndBody.indexOf("e.preventDefault()")).toBeGreaterThan(
      touchEndBody.indexOf("touchLanesRef.current.size === 0"),
    );
  });
});
