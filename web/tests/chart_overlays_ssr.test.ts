import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  computeTimingBreakdown,
  formatMissDetail,
  formatPlainTimingSummary,
  pickSuggestedDifficulty,
} from "../src/components/chart/chartConstants";
import ChartPreviewer, {
  resolveExitFullStageFocusTarget,
  type ChartPreviewerProps,
  type GameResultsSummary,
} from "../src/components/chart/ChartPreviewer";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import { DifficultyStepper } from "../src/components/chart/DifficultyStepper";
import { ControlsHelpButton } from "../src/components/chart/ControlsHelpButton";
import { DifficultySwitcherMenu } from "../src/components/chart/DifficultySwitcherMenu";
import { TrackSwitcherMenu } from "../src/components/chart/TrackSwitcherMenu";
import {
  DesktopFullPauseOverlay,
  DesktopInlinePauseCard,
  MobileBeforeOverlay,
  MobilePauseOptionsOverlay,
  resolveDesktopFullPauseEscapeAction,
} from "../src/components/chart/ChartPauseOverlay";
import { ChartResultsOverlay } from "../src/components/chart/ChartResultsOverlay";

const MINIMAL_SM = `#TITLE:Offset Test;
#ARTIST:Test;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
     dance-single:
     :
     Hard:
     5:
     0,0,0,0,0:
0000
0000
0000
0000
,
1000
0100
0010
0001
;`;

function makeSummary(
  overrides: Partial<GameResultsSummary> = {},
): GameResultsSummary {
  return {
    counts: { marvelous: 10, perfect: 2, great: 0, good: 0, miss: 0 },
    okCount: 0,
    ngCount: 0,
    holdOkCount: 0,
    holdNgCount: 0,
    earlyCount: 0,
    lateCount: 2,
    meanOffsetMs: 45,
    fullCombo: true,
    combo: 12,
    maxCombo: 12,
    judgedCount: 12,
    totalNotes: 12,
    accuracyPct: 99.1,
    grade: "S",
    ...overrides,
  };
}

describe("ChartResultsOverlay, pause overlays, and ChartPreviewer rendering", () => {
  it("formats average timing in plain English and keeps ChartResultsOverlay strictly read-only", () => {
    expect(formatPlainTimingSummary(null).label).toBe("--");
    expect(formatPlainTimingSummary(0)).toMatchObject({ label: "On beat", tone: "emerald" });
    expect(formatPlainTimingSummary(4)).toMatchObject({ label: "On beat", tone: "emerald" });
    expect(formatPlainTimingSummary(-15)).toMatchObject({ label: "15 ms early", tone: "cyan" });
    expect(formatPlainTimingSummary(45)).toMatchObject({ label: "45 ms late", tone: "amber" });

    const baseProps = {
      title: "Offset Test",
      difficulty: "Hard" as const,
      meter: 5,
      resultsSummary: makeSummary({ meanOffsetMs: 45 }),
      downloading: false,
      onPlayAgain: () => {},
      onDownloadZip: () => {},
    };

    const positiveHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, baseProps),
    );
    expect(positiveHtml).toContain("Timing details");
    expect(positiveHtml).toContain("45 ms late");
    expect(positiveHtml).not.toContain("+45 ms");
    expect(positiveHtml).not.toMatch(/calibrat|apply/i);
    expect(positiveHtml).not.toMatch(/\b\d+(?:\.\d+)?x\b/);

    const negativeHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        ...baseProps,
        resultsSummary: makeSummary({ meanOffsetMs: -55 }),
      }),
    );
    expect(negativeHtml).toContain("55 ms early");
    expect(negativeHtml).not.toContain("-55 ms");
    expect(negativeHtml).not.toMatch(/calibrat|apply/i);
  });

  it("renders silent DifficultyStrip/DifficultyStepper on ChartResultsOverlay with monotonic ramp and spatial continuity", () => {
    const charts = [
      { difficulty: "Beginner" as const, meter: 1 },
      { difficulty: "Easy" as const, meter: 3 },
      { difficulty: "Medium" as const, meter: 6 },
      { difficulty: "Hard" as const, meter: 8 },
      { difficulty: "Challenge" as const, meter: 10 },
    ];

    expect(pickSuggestedDifficulty(charts, "Hard", 49.0)).toEqual({
      difficulty: "Medium",
      meter: 6,
    });
    expect(pickSuggestedDifficulty(charts, "Hard", 70.0)).toEqual({
      difficulty: "Challenge",
      meter: 10,
    });
    expect(pickSuggestedDifficulty(charts, "Beginner", 45.0)).toBeNull();
    expect(pickSuggestedDifficulty([charts[3]], "Hard", 90)).toBeNull();

    // Desktop Inline (compactInline) inside StudioWidget: frameless header, omits duplicate Export when hideExport=true
    const compactHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 49.0, grade: "D" }),
        downloading: false,
        compactInline: true,
        hideExport: true,
        availableDifficulties: charts,
        onExit: () => {},
        onEnterFullScreen: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(compactHtml).toContain("Play again");
    expect(compactHtml).toContain("Beg");
    expect(compactHtml).toContain("Chal");
    expect(compactHtml).toContain("Lv 8");
    expect(compactHtml).toContain("bg-[#06080C] flex flex-col");
    expect(compactHtml).toContain("Full screen results");
    expect(compactHtml).not.toContain(">Export<");
    // Monotonic ramp & neutral counts (no rainbow numbers, no Try a new difficulty / Suggested / Song Clear)
    expect(compactHtml).toContain("#38BDF8");
    expect(compactHtml).toContain("#10B981");
    expect(compactHtml).toContain("#F59E0B");
    expect(compactHtml).toContain("#64748B");
    expect(compactHtml).toContain("#FF3B5C");
    expect(compactHtml).not.toContain("Try a new difficulty");
    expect(compactHtml).not.toContain("Suggested:");
    expect(compactHtml).not.toContain("Timing Balance");
    expect(compactHtml).not.toContain("Song Clear");

    // Full-stage desktop 2-col results render Back, Export, Next song, Space hint,
    // consistent Notes Hit denominator (totalNotes even with ghost-tap misses), and 3-part Early / On beat / Late timing
    const ghostTapSummary = makeSummary({
      counts: { marvelous: 165, perfect: 85, great: 38, good: 5, miss: 7 },
      holdOkCount: 0,
      holdNgCount: 0,
      earlyCount: 15,
      lateCount: 113,
      meanOffsetMs: 20,
      maxCombo: 135,
      totalNotes: 297,
      judgedCount: 300,
      accuracyPct: 90.6,
      grade: "A",
    });
    const tb = computeTimingBreakdown(ghostTapSummary);
    expect(tb.hitsTotal).toBe(293);
    expect(tb.totalNotes).toBe(297);
    expect(tb.missedNotes).toBe(4);
    expect(tb.extraTaps).toBe(3);
    expect(tb.earlyCount + tb.onBeatCount + tb.lateCount).toBe(293);
    expect(tb.onBeatCount).toBe(165);
    expect(tb.earlyPct + tb.onBeatPct + tb.latePct).toBeCloseTo(100, 6);

    // All-Marvelous run keeps 100% On beat bar (early=0, late=0)
    const am = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 297, perfect: 0, great: 0, good: 0, miss: 0 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 297,
      }),
    );
    expect(am.onBeatCount).toBe(297);
    expect(am.onBeatPct).toBe(100);
    expect(am.extraTaps).toBe(0);

    // Zero-hit run produces 0% widths with no NaN
    const zeroHits = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 50 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 50,
      }),
    );
    expect(zeroHits.timingTotal).toBe(0);
    expect(zeroHits.earlyPct).toBe(0);
    expect(zeroHits.onBeatPct).toBe(0);
    expect(zeroHits.latePct).toBe(0);

    // Edge cases: all-zero, synthetic totalNotes=0 fallback, hits > totalNotes clamp,
    // early+late > hits conservation, and NaN/Infinity/negative field sanitization
    const allZero = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 0 },
        earlyCount: 0,
        lateCount: 0,
        totalNotes: 0,
      }),
    );
    expect(allZero.totalNotes).toBe(0);
    expect(allZero.notesHit).toBe(0);
    expect(allZero.timingTotal).toBe(0);

    const syntheticZeroTotal = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 6, perfect: 3, great: 1, good: 0, miss: 2 },
        earlyCount: 2,
        lateCount: 2,
        totalNotes: 0,
      }),
    );
    expect(syntheticZeroTotal.totalNotes).toBe(12);
    expect(syntheticZeroTotal.notesHit).toBe(10);
    expect(syntheticZeroTotal.onBeatCount).toBe(6);

    const clampedHits = computeTimingBreakdown(
      makeSummary({
        counts: { marvelous: 20, perfect: 10, great: 0, good: 0, miss: 0 },
        earlyCount: 5,
        lateCount: 5,
        totalNotes: 25,
      }),
    );
    expect(clampedHits.notesHit).toBe(25);
    expect(clampedHits.missedNotes).toBe(0);

    const malformed = computeTimingBreakdown(
      makeSummary({
        counts: {
          marvelous: Number.NaN,
          perfect: 10,
          great: -5,
          good: 0,
          miss: Number.POSITIVE_INFINITY,
        },
        earlyCount: 8,
        lateCount: 9,
        totalNotes: Number.POSITIVE_INFINITY,
      }),
    );
    expect(malformed.hitsTotal).toBe(10);
    expect(malformed.judgedTotal).toBe(10);
    expect(malformed.notesHit).toBe(10);
    expect(malformed.totalNotes).toBe(10);
    expect(malformed.missedNotes).toBe(0);
    expect(malformed.extraTaps).toBe(0);
    expect(malformed.earlyCount).toBe(8);
    expect(malformed.lateCount).toBe(2);
    expect(malformed.onBeatCount).toBe(0);
    expect(malformed.timingTotal).toBe(10);
    expect(malformed.earlyPct + malformed.onBeatPct + malformed.latePct).toBeCloseTo(100, 6);

    // formatMissDetail handles 0/malformed extra taps, singular/plural, and 0 missed notes cleanly
    expect(formatMissDetail(4, 0)).toBeUndefined();
    expect(formatMissDetail(4, Number.NaN)).toBeUndefined();
    expect(formatMissDetail(Number.NaN, 2)).toBe("2 extra taps");
    expect(formatMissDetail(1, 1)).toBe("1 missed note · 1 extra tap");
    expect(formatMissDetail(4, 3)).toBe("4 missed notes · 3 extra taps");
    expect(formatMissDetail(0, 3)).toBe("3 extra taps");
    expect(formatMissDetail(0, 1)).toBe("1 extra tap");

    const fullDesktopHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        fullStage: true,
        isMobile: false,
        exitLabel: "Back",
        availableDifficulties: charts,
        nextTrackTitle: "Fight for Better Future",
        onExit: () => {},
        onExitFullHeight: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
        onSelectNextTrack: () => {},
      }),
    );
    expect(fullDesktopHtml).toContain('role="dialog"');
    expect(fullDesktopHtml).toContain('aria-modal="true"');
    expect(fullDesktopHtml).toContain(">Back<");
    expect(fullDesktopHtml).toContain(">Export<");
    expect(fullDesktopHtml).toContain("Next song");
    expect(fullDesktopHtml).toContain(">Space<");
    expect(fullDesktopHtml).not.toContain("Export Chart");
    expect(fullDesktopHtml).not.toMatch(/text-\[(?:10|11)px\]/);
    // Notes Hit shares totalNotes (297) with Max Combo, never inflated to 300 by extra taps
    expect(fullDesktopHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(fullDesktopHtml).not.toContain("/300");
    expect(fullDesktopHtml).not.toContain("/ 300");
    expect(fullDesktopHtml).toContain('title="4 missed notes · 3 extra taps"');
    expect(fullDesktopHtml).toContain('<span class="sr-only"> (4 missed notes · 3 extra taps)</span>');
    expect(fullDesktopHtml).not.toMatch(/<div[^>]*aria-label="Miss:/);
    // 3-part timing breakdown sums to 100% of hits (15 + 165 + 113 = 293)
    expect(fullDesktopHtml).toContain("Early 15");
    expect(fullDesktopHtml).toContain("On beat 165");
    expect(fullDesktopHtml).toContain("Late 113");
    expect(fullDesktopHtml).toContain("bg-[#38BDF8]");
    expect(fullDesktopHtml).toContain("bg-[#10B981]");
    expect(fullDesktopHtml).toContain("bg-[#F59E0B]");
    expect(fullDesktopHtml).not.toContain("Early hits:");
    expect(fullDesktopHtml).not.toContain("Late hits:");

    // All-Marvelous desktop render keeps 100% emerald On beat bar; zero-hit hides timing bar
    const allMarvelousHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: { marvelous: 297, perfect: 0, great: 0, good: 0, miss: 0 },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: 0,
          fullCombo: true,
          maxCombo: 297,
          totalNotes: 297,
          accuracyPct: 100,
          grade: "S",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(allMarvelousHtml).toContain("On beat 297");
    expect(allMarvelousHtml).toContain('bg-[#10B981]" style="width:100%"');

    const zeroHitHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: { marvelous: 0, perfect: 0, great: 0, good: 0, miss: 50 },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: 0,
          lateCount: 0,
          meanOffsetMs: null,
          maxCombo: 0,
          totalNotes: 50,
          accuracyPct: 0,
          grade: "D",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(zeroHitHtml).not.toContain("Early 0");
    expect(zeroHitHtml).not.toContain("On beat 0");

    // Malformed summary never leaks Infinity/NaN or negative CSS bar widths
    const malformedHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: makeSummary({
          counts: {
            marvelous: Number.NaN,
            perfect: 10,
            great: -5,
            good: 0,
            miss: Number.POSITIVE_INFINITY,
          },
          holdOkCount: 0,
          holdNgCount: 0,
          earlyCount: Number.NaN,
          lateCount: Number.POSITIVE_INFINITY,
          meanOffsetMs: null,
          maxCombo: 4,
          totalNotes: Number.POSITIVE_INFINITY,
          accuracyPct: Number.NaN,
          grade: "D",
        }),
        downloading: false,
        fullStage: true,
        isMobile: false,
        onPlayAgain: () => {},
        onDownloadZip: () => {},
      }),
    );
    expect(malformedHtml).not.toContain("Infinity");
    expect(malformedHtml).not.toContain("NaN");
    expect(malformedHtml).not.toMatch(/width:-/);

    // Desktop Inline (compactInline) also shows 3-part Early / On beat / Late summing to hitsTotal
    const inlineGhostHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        compactInline: true,
        hideExport: true,
        availableDifficulties: charts,
        onExit: () => {},
        onEnterFullScreen: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(inlineGhostHtml).toContain("Early 15");
    expect(inlineGhostHtml).toContain("On beat 165");
    expect(inlineGhostHtml).toContain("Late 113");
    expect(inlineGhostHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(inlineGhostHtml).not.toContain("/300");

    // Mobile Web expanded Timing details render 3-part Early / On beat / Late + 3-segment bar
    const mobileExpandedHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Cyberpunk Moonlight",
        difficulty: "Challenge",
        meter: 10,
        resultsSummary: ghostTapSummary,
        downloading: false,
        fullStage: true,
        isMobile: true,
        initialTimingOpen: true,
        availableDifficulties: charts,
        onExit: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(mobileExpandedHtml).toMatch(/293<span[^>]*>\s*\/ 297<\/span>/);
    expect(mobileExpandedHtml).toContain("4 missed notes · 3 extra taps");
    expect(mobileExpandedHtml).toContain("Early 15");
    expect(mobileExpandedHtml).toContain("On beat 165");
    expect(mobileExpandedHtml).toContain("Late 113");
    expect(mobileExpandedHtml).toContain("bg-[#38BDF8]");
    expect(mobileExpandedHtml).toContain("bg-[#10B981]");
    expect(mobileExpandedHtml).toContain("bg-[#F59E0B]");

    // Full-stage mobile frameless results use silent DifficultyStepper + safe areas
    const fullMobileHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Fight for Better Future",
        difficulty: "Challenge",
        meter: 9,
        resultsSummary: makeSummary({ accuracyPct: 73.1, grade: "C" }),
        downloading: true,
        fullStage: true,
        isMobile: true,
        availableDifficulties: charts,
        onExit: () => {},
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(fullMobileHtml).toContain("Easier difficulty");
    expect(fullMobileHtml).toContain("Harder difficulty");
    expect(fullMobileHtml).toContain("Exporting…");
    expect(fullMobileHtml).toContain("safe-area-inset-top");
    expect(fullMobileHtml).toContain("safe-area-inset-bottom");
    // Mobile results Back & Export controls use tactile bordered obsidian surfaces
    expect(fullMobileHtml).toContain(
      "min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80",
    );

    // Single-chart song hides difficulty selector cleanly
    const singleChartHtml = renderToStaticMarkup(
      createElement(ChartResultsOverlay, {
        title: "Solo Chart",
        difficulty: "Hard",
        meter: 8,
        resultsSummary: makeSummary({ accuracyPct: 90.0, grade: "A" }),
        downloading: false,
        isMobile: true,
        availableDifficulties: [{ difficulty: "Hard", meter: 8 }],
        onPlayAgain: () => {},
        onDownloadZip: () => {},
        onSelectNextDifficulty: () => {},
      }),
    );
    expect(singleChartHtml).not.toContain("Easier difficulty");
  });

  it("renders Desktop Inline Pause, Full-Screen 2-Col Pause, and Mobile Before/Pause Options overlays", () => {
    const charts = [
      { difficulty: "Easy" as const, meter: 3 },
      { difficulty: "Hard" as const, meter: 8 },
      { difficulty: "Challenge" as const, meter: 10 },
    ];

    // Desktop Inline Pause: compact canvas-scoped card with centered Resume [Space], clean Restart (tooltip hotkey only), Full screen
    const inlinePauseHtml = renderToStaticMarkup(
      createElement(DesktopInlinePauseCard, {
        currentTime: 42,
        totalSec: 120,
        onResume: () => {},
        onRestart: () => {},
        onEnterFullScreen: () => {},
      }),
    );
    expect(inlinePauseHtml).toContain("Paused");
    expect(inlinePauseHtml).toContain("0:42 / 2:00");
    expect(inlinePauseHtml).toContain("Resume");
    expect(inlinePauseHtml).toContain(">Space<");
    expect(inlinePauseHtml).not.toContain(">Esc<");
    expect(inlinePauseHtml).toContain("Restart");
    expect(inlinePauseHtml).not.toContain(">Shift+R<");
    expect(inlinePauseHtml).toContain('title="Restart song (Shift+R)"');
    expect(inlinePauseHtml).toContain('aria-keyshortcuts="Shift+R"');
    const inlineRegion = inlinePauseHtml.match(/<div\b[^>]*role="region"[^>]*>/)?.[0] ?? "";
    const inlineTitleId = inlineRegion.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(inlineTitleId, "DesktopInlinePauseCard missing aria-labelledby").toBeTruthy();
    expect(inlinePauseHtml).toContain(`<h2 id="${inlineTitleId}"`);
    const badTimeInlineHtml = renderToStaticMarkup(
      createElement(DesktopInlinePauseCard, {
        currentTime: Number.NaN,
        totalSec: -10,
        onResume: () => {},
        onRestart: () => {},
        onEnterFullScreen: () => {},
      }),
    );
    expect(badTimeInlineHtml).toContain("0:00 / 0:00");
    expect(inlinePauseHtml).not.toContain("justify-between");
    expect(inlinePauseHtml).toContain("Full screen");
    expect(inlinePauseHtml).not.toContain("Scroll Speed");

    // Desktop Full-Screen 2-Col Pause: centered action stack + custom obsidian listbox Song picker (zero native <select>)
    const fullPauseHtml = renderToStaticMarkup(
      createElement(DesktopFullPauseOverlay, {
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        volume: 0.85,
        volumeAdjustable: true,
        onResume: () => {},
        onRestart: () => {},
        onExitFullHeight: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onApplyRestart: () => {},
      }),
    );
    expect(fullPauseHtml).toContain("Exit full height");
    const desktopPauseDialog = fullPauseHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const desktopTitleId = desktopPauseDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(desktopTitleId, "DesktopFullPauseOverlay missing aria-labelledby").toBeTruthy();
    expect(fullPauseHtml).toContain(`<h2 id="${desktopTitleId}"`);
    expect(fullPauseHtml).toContain('role="group" aria-label="Scroll speed"');
    expect(fullPauseHtml).toContain('role="group" aria-label="Direction"');
    expect(fullPauseHtml).toContain('aria-pressed="false" aria-label="Mute audio" aria-keyshortcuts="Shift+M"');
    expect(fullPauseHtml).toContain('aria-label="Audio volume" aria-valuetext="85%"');
    // DifficultyStrip keeps visible text as accessible name (WCAG 2.5.3 Label-in-Name)
    // and exposes full difficulty name via title when abbreviated (e.g. Chal -> Challenge).
    expect(fullPauseHtml).toContain('title="Challenge (Lv 10)"');
    expect(fullPauseHtml).not.toContain('aria-label="Challenge, Lv 10"');
    const mutedPauseHtml = renderToStaticMarkup(
      createElement(DesktopFullPauseOverlay, {
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: true,
        volume: 0.85,
        volumeAdjustable: true,
        onResume: () => {},
        onRestart: () => {},
        onExitFullHeight: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onToggleMute: () => {},
        onVolumeChange: () => {},
        onApplyRestart: () => {},
      }),
    );
    expect(mutedPauseHtml).toContain('aria-pressed="true" aria-label="Mute audio" aria-keyshortcuts="Shift+M"');
    expect(mutedPauseHtml).toContain('aria-label="Audio volume" aria-valuetext="0%"');
    expect(fullPauseHtml).toContain('role="status" aria-live="polite" aria-atomic="true">Switching difficulty or song starts over</span>');
    expect(fullPauseHtml).toContain(">Esc<");
    expect(fullPauseHtml).toContain('title="Exit full height (Esc)"');
    expect(fullPauseHtml).toContain('aria-keyshortcuts="Escape"');
    expect(fullPauseHtml).toContain("Scroll Speed");
    expect(fullPauseHtml).toContain("Volume");
    expect(fullPauseHtml).toContain(">Space<");
    expect(fullPauseHtml).not.toContain(">Shift+R<");
    expect(fullPauseHtml).toContain('title="Restart song (Shift+R)"');
    expect(fullPauseHtml).toContain('aria-keyshortcuts="Shift+R"');
    expect(fullPauseHtml).not.toContain("<select");
    expect(fullPauseHtml).toContain('aria-haspopup="listbox"');
    expect(fullPauseHtml).toContain("155 BPM");
    expect(fullPauseHtml).toContain("Switching difficulty or song starts over");
    expect(fullPauseHtml).not.toContain("Changes here restart from 0:00");
    expect(fullPauseHtml).not.toContain(">Playback<");

    // Two-step Escape unwinding in Full-Screen Desktop Pause:
    // close Song listbox -> revert dirty staged edits -> exit full height (Space resumes).
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: true,
        willRestart: true,
      }),
    ).toBe("close-song-menu");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: true,
        willRestart: false,
      }),
    ).toBe("close-song-menu");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: false,
        willRestart: true,
      }),
    ).toBe("revert-staged");
    expect(
      resolveDesktopFullPauseEscapeAction({
        songMenuOpen: false,
        willRestart: false,
      }),
    ).toBe("exit-full-height");

    // Exiting full-screen Play mode focuses the non-button stage container (`tabIndex={-1}`)
    // instead of the `Full screen` button so immediate `Space` resumes rather than re-expanding.
    expect(resolveExitFullStageFocusTarget("play")).toBe("stage-root");
    expect(resolveExitFullStageFocusTarget("watch")).toBe("play-mode-btn");

    // TrackSwitcherMenu hugs its song title inside a subtle bordered pill with grouped prev/next arrows
    const trackMenuHtml = renderToStaticMarkup(
      createElement(TrackSwitcherMenu, {
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        isPlaying: false,
        midRun: true,
        onSelectTrack: () => {},
      }),
    );
    expect(trackMenuHtml).toContain("Fight for Better Future");
    expect(trackMenuHtml).toContain('aria-label="Switch song: Fight for Better Future"');
    expect(trackMenuHtml).not.toContain("aria-controls=");
    expect(trackMenuHtml).toContain("border-white/[0.12]");
    expect(trackMenuHtml).not.toContain("justify-between");

    const diffMenuHtml = renderToStaticMarkup(
      createElement(DifficultySwitcherMenu, {
        charts: charts.map((c) => ({
          stepType: "dance-single",
          description: "",
          difficulty: c.difficulty,
          meter: c.meter,
          notes: [],
          stepRows: 0,
          durationSec: 112,
        })),
        activeDifficulty: "Hard",
        isPlaying: false,
        onSelectDifficulty: () => {},
      }),
    );
    expect(diffMenuHtml).toContain('aria-label="Change difficulty: Hard Lv 8"');
    expect(diffMenuHtml).not.toContain("aria-controls=");

    const helpBtnHtml = renderToStaticMarkup(
      createElement(ControlsHelpButton, { isPlaying: false }),
    );
    expect(helpBtnHtml).toContain('aria-label="Keyboard controls"');
    expect(helpBtnHtml).not.toContain("aria-controls=");

    // Mobile Before Ready Card + Before -> Options (omits Difficulty) + Pause -> Options (Common Region)
    const mobileBeforeHtml = renderToStaticMarkup(
      createElement(MobileBeforeOverlay, {
        title: "Fight for Better Future",
        bpm: 155,
        totalSec: 112,
        charts,
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onBack: () => {},
        onSelectDifficulty: () => {},
        onPlay: () => {},
        onOpenOptions: () => {},
      }),
    );
    expect(mobileBeforeHtml).toContain('role="dialog"');
    expect(mobileBeforeHtml).toContain('aria-modal="true"');
    const mobileBeforeDialog = mobileBeforeHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const mobileBeforeTitleId = mobileBeforeDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(mobileBeforeTitleId, "MobileBeforeOverlay missing aria-labelledby").toBeTruthy();
    expect(mobileBeforeHtml).toContain(`<h2 id="${mobileBeforeTitleId}"`);
    expect(mobileBeforeHtml).toContain("Back");
    expect(mobileBeforeHtml).toContain(
      "border border-white/[0.1] bg-[#0B0F17]/80",
    );
    expect(mobileBeforeHtml).toContain(">Play<");
    expect(mobileBeforeHtml).toContain("Options");
    expect(mobileBeforeHtml).toContain("Easier difficulty");

    const beforeOptsHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "options",
        source: "before",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(beforeOptsHtml).toContain("Done");
    expect(beforeOptsHtml).not.toContain("Easier difficulty");
    expect(beforeOptsHtml).not.toContain(">Playback<");

    const pauseOptsHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "options",
        source: "pause",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        tracks: [
          { id: "t1", title: "Fight for Better Future", bpm: 155 },
          { id: "t2", title: "Cyberpunk Moonlight", bpm: 216 },
        ],
        activeTrackId: "t1",
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(pauseOptsHtml).toContain("Switching difficulty or song starts over");
    expect(pauseOptsHtml).toContain('role="status" aria-live="polite" aria-atomic="true">Switching difficulty or song starts over</span>');
    const optsDialog = pauseOptsHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const optsTitleId = optsDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(optsTitleId, "MobilePauseOptionsOverlay options mode missing aria-labelledby").toBeTruthy();
    expect(pauseOptsHtml).toContain(`<h2 id="${optsTitleId}"`);
    expect(pauseOptsHtml).toContain('role="group" aria-label="Direction"');
    expect(pauseOptsHtml).toContain('role="group" aria-label="Sound"');
    expect(pauseOptsHtml).not.toContain("Changes here restart from 0:00");
    expect(pauseOptsHtml).toContain("Easier difficulty");
    expect(pauseOptsHtml).toContain("Resume");

    // Mobile Pause root renders tactile bordered Back to songs button with leading left chevron
    const pauseRootHtml = renderToStaticMarkup(
      createElement(MobilePauseOptionsOverlay, {
        mode: "pause",
        source: "pause",
        title: "Fight for Better Future",
        charts,
        activeDifficulty: "Hard",
        meter: 8,
        speed: 1.0,
        scrollDirection: "down",
        isMuted: false,
        onResume: () => {},
        onRestart: () => {},
        onBackToSongs: () => {},
        onOpenOptions: () => {},
        onCloseOptions: () => {},
        onStepSpeed: () => {},
        onSetDirection: () => {},
        onSetMuted: () => {},
        onCommitChanges: () => {},
      }),
    );
    expect(pauseRootHtml).toContain("Back to songs");
    const pauseRootDialog = pauseRootHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const pauseRootTitleId = pauseRootDialog.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(pauseRootTitleId, "MobilePauseOptionsOverlay pause mode missing aria-labelledby").toBeTruthy();
    expect(pauseRootHtml).toContain(`<h2 id="${pauseRootTitleId}"`);
    expect(pauseRootHtml).toContain("polyline points=\"15 18 9 12 15 6\"");
    expect(pauseRootHtml).toContain(
      "bg-[#0B0F18] border border-white/[0.1]",
    );
  });

  it("renders ChartControlsBar with accessible difficulty picker and ChartPreviewer inline Watch/Play modes", () => {
    const controlsHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        mode: "play",
        isPlaying: false,
        midRun: true,
        currentTime: 0,
        charts: [
          {
            stepType: "dance-single",
            difficulty: "Hard",
            meter: 8,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
          {
            stepType: "dance-single",
            difficulty: "Challenge",
            meter: 10,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "down",
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onToggleScrollDirection: () => {},
        onRestart: () => {},
        onEnterFullStage: () => {},
      }),
    );
    expect(controlsHtml).toContain("Change difficulty: Hard Lv 8");
    expect(controlsHtml).toContain("Full screen");
    expect(controlsHtml).toContain('role="group" aria-label="Playback mode"');
    expect(controlsHtml).toContain('role="status" aria-live="polite" aria-atomic="true"');
    const dirBtnTag = controlsHtml.match(/<button\b[^>]*Scroll direction:[^>]*>/)?.[0] ?? "";
    expect(dirBtnTag).toContain("Scroll direction: Downscroll. Switch to Upscroll");
    expect(dirBtnTag).not.toContain("aria-pressed=");
    // <640px 2-row zero-orphan invariants: >=44px mobile touch height on every button & trigger,
    // fixed-width direction button directly adjacent to flex-1 Difficulty wrapper,
    // zero redundant "Difficulty" prefix span, and right slot collapses via hidden sm:flex when direction toggle is omitted
    expect(controlsHtml).toContain("min-h-[44px]");
    expect(controlsHtml).toContain("h-11 sm:h-8");
    expect(controlsHtml).toContain("flex-1 min-w-0 sm:flex-none sm:w-[156px]");
    expect(controlsHtml).toContain("w-[74px] sm:w-[64px]");
    expect(controlsHtml).not.toContain(">Difficulty<");
    expect(controlsHtml).not.toContain("hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto");

    const controlsNoDirHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        mode: "watch",
        isPlaying: false,
        currentTime: 0,
        charts: [
          {
            stepType: "dance-single",
            difficulty: "Hard",
            meter: 8,
            notes: [],
            description: "",
            stepRows: 0,
            durationSec: 60,
          },
        ],
        activeDifficulty: "Hard",
        speed: 1.0,
        scrollDirection: "up",
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onRestart: () => {},
        onEnterFullStage: () => {},
      }),
    );
    expect(controlsNoDirHtml).toContain("hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto");
    expect(controlsNoDirHtml).not.toContain("Scroll direction:");

    const baseProps: ChartPreviewerProps = {
      title: "Offset Test",
      smText: MINIMAL_SM,
      audioUrl: "https://example.com/audio.mp3",
      audioFilename: "audio.mp3",
    };

    const watchHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, baseProps),
    );
    expect(watchHtml).toContain("Watch");
    expect(watchHtml).toContain("Play along");
    expect(watchHtml).not.toContain(">D F J K<");
    expect(watchHtml).toContain("Full screen");
    // Strictly ONE #2563EB (btn-accent) primary CTA in standalone parked Watch mode (no dual-blue competition)
    expect((watchHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(1);
    const studioWatchHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, { ...baseProps, inlineLayout: "studio" }),
    );
    expect((studioWatchHtml.match(/\bbtn-accent\b/g) ?? []).length).toBe(1);

    // Dirty DifficultyStepper strips conflicting difficulty border color so amber dirty border never loses CSS cascade on Hard
    const dirtyHardStepperHtml = renderToStaticMarkup(
      createElement(DifficultyStepper, {
        compact: true,
        dirty: true,
        charts: [
          { difficulty: "Easy", meter: 3 },
          { difficulty: "Hard", meter: 8 },
        ],
        selected: "Hard",
        onSelect: () => {},
      }),
    );
    expect(dirtyHardStepperHtml).toContain("border-[#F59E0B]/60");
    expect(dirtyHardStepperHtml).not.toContain("border-[#FF3B5C]/50");

    const playHtml = renderToStaticMarkup(
      createElement(ChartPreviewer, {
        ...baseProps,
        initialPlayMode: "play",
        onExitPlayAlong: () => {},
        audioOffsetMs: 45,
        onTapHaptic: () => {},
        onFinishResult: () => {},
        onExportZip: () => {},
      }),
    );
    expect(playHtml).toContain(">Play<");
    expect(playHtml).toContain(">Space<");
    expect(playHtml).not.toContain("4-panel dance pads");
  });
});
