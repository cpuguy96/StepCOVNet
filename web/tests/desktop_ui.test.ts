import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  TOKEN_HEADER,
  basename,
  buildAuthHeaders,
  canStartGeneration,
  clearConsoleLogs,
  clearRecentCharts,
  computeAdjustedOffsetSec,
  formatBytes,
  formatDurationSec,
  formatHardwareLabel,
  formatOffsetMs,
  formatVramUsage,
  getAppUpdateStatus,
  getConsoleLogs,
  isNativeDialogOpen,
  openExternalUrl,
  pickAudioFileNative,
  pickFolderNative,
  previewImageFile,
  removeInstalledModels,
  removeRecentChart,
  saveChartToFolder,
  setApiToken,
  startAccelerationSwitch,
  startGenerationJob,
  startQueue,
  withTokenQuery,
} from "../desktop/api";
import { mapGamepadButtonsToLanes } from "../desktop/components/GamepadListener";
import {
  GrooveRadar,
  buildRadarPolygonPoints,
  buildRadarVertex,
  clampRadarValue,
} from "../desktop/components/GrooveRadar";
import {
  ConsoleLogsDrawer,
  filterConsoleEntries,
  formatLogTimestamp,
} from "../desktop/components/ConsoleLogsDrawer";
import {
  EditChartArtworkSection,
  EMPTY_ART,
} from "../desktop/components/EditChartArtworkSection";
import { EditChartModal, resolveInitialOffsetMs } from "../desktop/components/EditChartModal";
import { ChartControlsBar } from "../src/components/chart/ChartControlsBar";
import { HardwareMenu } from "../desktop/components/HardwareMenu";
import { HelpMenu } from "../desktop/components/HelpMenu";
import { ModelsView, formatLoadedPresetLabel } from "../desktop/components/ModelsView";
import { OnlineVerifyModal } from "../desktop/components/OnlineVerifyModal";
import { QuickPolish } from "../desktop/components/QuickPolish";
import { RecentChartsMenu } from "../desktop/components/RecentChartsMenu";
import {
  WALKTHROUGH_STEPS,
  WalkthroughOverlay,
  clampSpotlightRect,
  computePopoverPlacement,
  formatWalkthroughAnnouncement,
  resolveNextWalkthroughStep,
  resolvePreviousWalkthroughStep,
  restoreFocusIfSafe,
} from "../desktop/components/WalkthroughOverlay";
import { QueueView } from "../desktop/components/QueueView";
import {
  StudioView,
  isStudioGenerateDirty,
  resolveSidebarPrimaryCtaOwnership,
  resolveTrackCoverUrl,
} from "../desktop/components/StudioView";
import {
  applyPolishToTrack,
  applyRecentTrackInspection,
  isPrunedChartError,
  resolvePostInspectionTrack,
} from "../desktop/DesktopApp";
import {
  INTERACTIVE_TARGET_SELECTOR,
  computeTooltipPlacement,
  isInteractiveTooltipTarget,
  shouldOpenTooltipOnFocus,
} from "../desktop/components/Tooltip";
import {
  WAVEFORM_BAR_COUNT,
  WaveformPlayer,
  buildSyntheticPeaks,
  downsampleAudioPeaks,
} from "../desktop/components/WaveformPlayer";
import { ALL_DIFFICULTIES, DEFAULT_PREFS, DEFAULT_SETTINGS } from "../desktop/types";

describe("Desktop API auth and guards", () => {
  afterEach(() => {
    setApiToken(null);
    vi.restoreAllMocks();
  });

  it("attaches X-StepCOVNet-Token header and query token without double-encoding", () => {
    setApiToken("tok-abc+123");
    const headers = buildAuthHeaders({ "Content-Type": "application/json" });
    expect(headers[TOKEN_HEADER]).toBe("tok-abc+123");
    expect(headers["Content-Type"]).toBe("application/json");

    expect(withTokenQuery("/api/media/m1")).toBe("/api/media/m1?token=tok-abc%2B123");
    expect(withTokenQuery("/api/media/m1?download=1")).toBe(
      "/api/media/m1?download=1&token=tok-abc%2B123",
    );
    expect(withTokenQuery("/api/media/m1?token=existing")).toBe(
      "/api/media/m1?token=existing",
    );
    expect(withTokenQuery("blob:http://127.0.0.1/uuid")).toBe(
      "blob:http://127.0.0.1/uuid",
    );
  });

  it("keeps output folder blank by default, optional in Studio, and required for save/queue", async () => {
    expect(DEFAULT_PREFS.remember_output_folder).toBe(false);
    expect(DEFAULT_PREFS.saved_output_dir).toBe("");
    expect(DEFAULT_PREFS.walkthrough_completed).toBe(false);
    expect(DEFAULT_SETTINGS.difficulties).toEqual([...ALL_DIFFICULTIES]);
    expect(canStartGeneration("")).toBe(false);
    expect(canStartGeneration("/tmp/song.mp3")).toBe(true);

    await expect(
      startGenerationJob({ audio_path: "   ", output_dir: "" }),
    ).rejects.toBeInstanceOf(ApiError);
    await expect(saveChartToFolder("c1", "   ")).rejects.toBeInstanceOf(ApiError);
    await expect(
      startQueue({ output_dir: "" }),
    ).rejects.toBeInstanceOf(ApiError);
  });

  it("posts opt-in acceleration switch payload with auth token", async () => {
    setApiToken("tok-gpu");
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          op_id: "op1",
          backend: "cuda",
          status: "relaunching",
          relaunching: true,
          restart_required: false,
          progress: 0.15,
          message: "Switching",
          error: null,
        }),
        { status: 202, headers: { "Content-Type": "application/json" } },
      ),
    );
    const res = await startAccelerationSwitch("cuda");
    expect(res.relaunching).toBe(true);
    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/models/acceleration",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ backend: "cuda" }),
      }),
    );

    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({ ok: true, url: "/api/media/cov1", filename: "art.png" }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const prev = await previewImageFile("/tmp/art.png");
    expect(prev).toEqual({ ok: true, url: "/api/media/cov1", filename: "art.png" });
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/media/preview",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ path: "/tmp/art.png" }),
      }),
    );

    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          ok: true,
          removed_files: 15,
          freed_bytes: 780_000_000,
          models: {
            hardware: {},
            session: {},
            disk: { app_root: "", models_bytes: 0, cache_bytes: 0 },
            mirror_url: null,
            presets: [],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const rem = await removeInstalledModels("champion");
    expect(rem.removed_files).toBe(15);
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/models/remove",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ preset: "champion" }),
      }),
    );

    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          checked: true,
          current_version: "2.1.1",
          latest_version: "2.1.2",
          update_available: true,
          release_url: "https://stepcov.net/download",
          download_url: "https://stepcov.net/download",
          channel: "direct",
          release_notes: "",
          checked_at: 1,
          cached: false,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const upd = await getAppUpdateStatus(true);
    expect(upd.update_available).toBe(true);
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/updates?force=1",
      expect.objectContaining({ method: "GET" }),
    );

    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    expect(await openExternalUrl("https://stepcov.net/download")).toEqual({
      ok: true,
    });

    fetchSpy.mockResolvedValueOnce(
      new Response(
        JSON.stringify({ entries: [], last_seq: 3, total: 0 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    expect(await getConsoleLogs(2)).toEqual({
      entries: [],
      last_seq: 3,
      total: 0,
    });
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/logs?after=2",
      expect.objectContaining({ method: "GET" }),
    );

    fetchSpy.mockResolvedValueOnce(
      new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    expect(await clearConsoleLogs()).toEqual({ ok: true });
    expect(fetchSpy).toHaveBeenLastCalledWith(
      "/api/logs/clear",
      expect.objectContaining({ method: "POST" }),
    );

    // Non-JSON HTML error pages or 200 SPA fallbacks sanitize cleanly without leaking raw HTTP codes
    fetchSpy.mockResolvedValueOnce(
      new Response("<!DOCTYPE HTML><html><body>Not found</body></html>", {
        status: 404,
        headers: { "Content-Type": "text/html; charset=utf-8" },
      }),
    );
    await expect(getConsoleLogs(0)).rejects.toMatchObject({
      status: 404,
      message: "Could not reach the StepCOVNet app engine. Try restarting the app.",
    });
    fetchSpy.mockResolvedValueOnce(
      new Response("<!DOCTYPE html><html><body>SPA</body></html>", {
        status: 200,
        headers: { "Content-Type": "text/html; charset=utf-8" },
      }),
    );
    await expect(getConsoleLogs(0)).rejects.toMatchObject({
      status: 200,
      message: "Could not reach the StepCOVNet app engine. Try restarting the app.",
    });
    // Raw plain-text proxy errors (e.g. 502 Bad Gateway) must never leak verbatim into user toasts
    fetchSpy.mockResolvedValueOnce(
      new Response("502 Bad Gateway", {
        status: 502,
        headers: { "Content-Type": "text/plain" },
      }),
    );
    await expect(getConsoleLogs(0)).rejects.toMatchObject({
      status: 502,
      message: "Could not complete that action. Please try again.",
    });
  });

  it("formats Quick Polish offset math and path helpers accurately", () => {
    expect(computeAdjustedOffsetSec(0, 5)).toBe(0.005);
    expect(computeAdjustedOffsetSec(0.005, -5)).toBe(0);
    expect(computeAdjustedOffsetSec(-0.02, -5)).toBe(-0.025);
    expect(formatOffsetMs(0)).toBe("+0 ms");
    expect(formatOffsetMs(-0.0)).toBe("+0 ms");
    expect(formatOffsetMs(0.015)).toBe("+15 ms");
    expect(formatOffsetMs(-0.012)).toBe("-12 ms");
    expect(basename("C:\\Music\\track.mp3")).toBe("track.mp3");
    expect(basename("/home/user/song.ogg")).toBe("song.ogg");
    expect(formatBytes(0)).toBe("0 MB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
    expect(formatBytes(2.5 * 1024 * 1024 * 1024)).toBe("2.50 GB");
    expect(formatDurationSec(125)).toBe("2:05");
    expect(formatLoadedPresetLabel("fast||")).toBe("Fast");
    expect(formatLoadedPresetLabel("champion||")).toBe("Best");
    expect(formatLoadedPresetLabel("default||")).toBe("Fallback");
    expect(formatLoadedPresetLabel("custom|/a.pt|/b.pt")).toBe("Custom");
    expect(formatLoadedPresetLabel(null)).toBe("");

    // Deduplicated hardware and VRAM formatting across CUDA, MPS, and CPU.
    expect(
      formatHardwareLabel(
        { device_type: "cuda", device_name: "NVIDIA GeForce RTX 4090" },
        { compact: true },
      ),
    ).toBe("CUDA · GeForce RTX 4090");
    expect(
      formatHardwareLabel(
        { device_type: "cuda", device_name: "NVIDIA GeForce RTX 4090" },
        { compact: false },
      ),
    ).toBe("CUDA · NVIDIA GeForce RTX 4090");
    expect(
      formatHardwareLabel({ device_type: "mps", device_name: "Apple Silicon (MPS)" }),
    ).toBe("MPS · Apple Silicon");
    expect(
      formatHardwareLabel({ device_type: "cpu", device_name: "CPU" }),
    ).toBe("CPU");
    expect(
      formatHardwareLabel({ device_type: "cpu", device_name: "CPU (forced)" }),
    ).toBe("CPU · Forced");
    expect(formatHardwareLabel(null)).toBe("CPU");
    expect(formatVramUsage(0, 8192)).toBe("0 MB / 8.0 GB");
    expect(formatVramUsage(256, 8192)).toBe("256 MB / 8.0 GB");
    expect(formatVramUsage(2048, 8192)).toBe("2.0 GB / 8.0 GB");
    expect(formatVramUsage(512, null)).toBe("512 MB");
  });
});

describe("Walkthrough spotlight tour and Studio clarity", () => {
  it("defines 4 guided spotlight steps covering track, options, generate, and stage", () => {
    expect(WALKTHROUGH_STEPS).toHaveLength(4);
    expect(WALKTHROUGH_STEPS.map((s) => s.target)).toEqual([
      "track",
      "options",
      "generate",
      "stage",
    ]);
  });

  it("computes clamped spotlight rects and anchored popover sides cleanly across viewports", () => {
    const vp = { width: 1280, height: 800 };
    const leftRailSpot = clampSpotlightRect(
      { top: 80, left: 16, width: 288, height: 96 },
      vp,
    );
    expect(leftRailSpot.left).toBe(8);
    expect(leftRailSpot.right).toBe(312);

    const rightPlace = computePopoverPlacement(leftRailSpot, vp);
    expect(rightPlace.side).toBe("right");
    expect(rightPlace.left).toBeGreaterThan(leftRailSpot.right);

    const rightCardSpot = clampSpotlightRect(
      { top: 560, left: 820, width: 420, height: 180 },
      vp,
    );
    const leftPlace = computePopoverPlacement(rightCardSpot, vp);
    expect(leftPlace.side).toBe("left");
    expect(leftPlace.left + 316).toBeLessThan(rightCardSpot.left);

    const narrowVp = { width: 480, height: 700 };
    const bottomSpot = clampSpotlightRect(
      { top: 480, left: 40, width: 400, height: 150 },
      narrowVp,
    );
    expect(computePopoverPlacement(bottomSpot, narrowVp).side).toBe("top");

    const topSpot = clampSpotlightRect(
      { top: 20, left: 40, width: 400, height: 150 },
      narrowVp,
    );
    expect(computePopoverPlacement(topSpot, narrowVp).side).toBe("bottom");

    expect(computePopoverPlacement(null, vp).side).toBe("center");

    // Minimum desktop window (940×640) Step 4 stage spotlight: narrow side placement avoids
    // overlapping the spotlighted playfield / D F J K preview instead of falling back to center.
    const minWinVp = { width: 940, height: 640 };
    const stageSpot940 = clampSpotlightRect(
      { top: 141.5, left: 312, width: 597, height: 405 },
      minWinVp,
    );
    const step4Place = computePopoverPlacement(stageSpot940, minWinVp, {
      width: 316,
      height: 204,
    });
    expect(step4Place.side).toBe("left");
    expect(step4Place.width).toBeGreaterThanOrEqual(248);
    expect(step4Place.width).toBeLessThanOrEqual(274);
    expect(step4Place.left).toBeGreaterThanOrEqual(14);
    expect(step4Place.left + step4Place.width).toBeLessThanOrEqual(
      stageSpot940.left - 16,
    );

    // Symmetric right-side compact placement when space is 248..315px on the right
    const leftWideSpot = clampSpotlightRect(
      { top: 141.5, left: 31, width: 597, height: 405 },
      minWinVp,
    );
    const compactRight = computePopoverPlacement(leftWideSpot, minWinVp, {
      width: 316,
      height: 204,
    });
    expect(compactRight.side).toBe("right");
    expect(compactRight.width).toBeGreaterThanOrEqual(248);
    expect(compactRight.width).toBeLessThanOrEqual(274);
    expect(compactRight.left).toBeGreaterThanOrEqual(leftWideSpot.right + 16);
    expect(compactRight.left + compactRight.width).toBeLessThanOrEqual(
      minWinVp.width - 14,
    );
    expect(compactRight.top).toBeGreaterThanOrEqual(14);
    expect(compactRight.top + 204).toBeLessThanOrEqual(minWinVp.height - 14);
    expect(compactRight.arrowOffset).toBeGreaterThanOrEqual(22);
    expect(compactRight.arrowOffset).toBeLessThanOrEqual(204 - 22);

    // Compact-side-to-center fallback when neither left nor right clears 248 + 16 = 264px
    const crampedSpot = clampSpotlightRect(
      { top: 80, left: 260, width: 420, height: 480 },
      minWinVp,
    );
    expect(
      computePopoverPlacement(crampedSpot, minWinVp, {
        width: 316,
        height: 204,
      }).side,
    ).toBe("center");

    // Extreme narrow viewports (< 248px and < 148px): width tracks viewport-28 cleanly
    // (matching CSS max-w-[calc(100vw-28px)]) and arrow stays inside card even when span < 44px.
    const tinyVp = { width: 200, height: 640 };
    const tinySpot = clampSpotlightRect(
      { top: 440, left: 170, width: 24, height: 80 },
      tinyVp,
    );
    const tinyPlace = computePopoverPlacement(tinySpot, tinyVp, {
      width: 316,
      height: 168,
    });
    expect(tinyPlace.side).toBe("top");
    expect(tinyPlace.width).toBe(172);
    expect(tinyPlace.arrowOffset).toBeGreaterThanOrEqual(22);
    expect(tinyPlace.arrowOffset).toBeLessThanOrEqual(tinyPlace.width - 22);

    const ultraNarrowVp = { width: 100, height: 640 };
    const ultraSpot = clampSpotlightRect(
      { top: 440, left: 72, width: 20, height: 80 },
      ultraNarrowVp,
    );
    const ultraPlace = computePopoverPlacement(ultraSpot, ultraNarrowVp, {
      width: 316,
      height: 36,
    });
    expect(ultraPlace.side).toBe("top");
    expect(ultraPlace.width).toBe(72);
    expect(ultraPlace.arrowOffset).toBeGreaterThanOrEqual(22);
    expect(ultraPlace.arrowOffset).toBeLessThanOrEqual(72 - 22);

    const shortSidePlace = computePopoverPlacement(leftRailSpot, vp, {
      width: 316,
      height: 36,
    });
    expect(shortSidePlace.side).toBe("right");
    expect(shortSidePlace.arrowOffset).toBe(18);

    // Walkthrough copy stays player-first across every copy field
    for (const s of WALKTHROUGH_STEPS) {
      for (const field of [
        s.title,
        s.hint,
        s.emptyTrackHint,
        s.readyTitle,
        s.readyHint,
        s.loadedStageHint,
      ]) {
        if (field) {
          expect(field).not.toMatch(/multi-model ensemble|smaller download/i);
        }
      }
    }
  });

  it("auto-advances only on initial track selection, supports replay reset, and steps back cleanly", () => {
    // First-run: selecting a track (false -> true) auto-advances from step 0 to step 1.
    expect(resolveNextWalkthroughStep(0, false, false)).toBe(0);
    expect(resolveNextWalkthroughStep(0, true, false)).toBe(1);
    expect(resolveNextWalkthroughStep(1, true, false)).toBe(1);

    // Replay / Back when a track is already loaded (true -> true): MUST stay on step 0.
    expect(resolveNextWalkthroughStep(0, true, true)).toBe(0);
    expect(resolveNextWalkthroughStep(1, true, true)).toBe(1);

    // Explicit Back navigation steps backwards and clamps at 0.
    expect(resolvePreviousWalkthroughStep(3)).toBe(2);
    expect(resolvePreviousWalkthroughStep(1)).toBe(0);
    expect(resolvePreviousWalkthroughStep(0)).toBe(0);

    // Rendered JSX: Step 0 shows 1 / 4, spotlight overlay SVG, Next without Back, and Close.
    const step0Html = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 0,
        hasTrack: true,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step0Html).toContain('data-walkthrough-overlay="true"');
    expect(step0Html).not.toMatch(/<aside\b[^>]*role="dialog"/);
    const dialogMatch = step0Html.match(
      /<div\b[^>]*role="dialog"[^>]*aria-modal="false"[^>]*aria-labelledby="([^"]+)"[^>]*aria-describedby="([^"]+)"[^>]*>/,
    );
    expect(dialogMatch).not.toBeNull();
    const [, step0TitleId, step0HintId] = dialogMatch!;
    expect(step0TitleId.length).toBeGreaterThan(0);
    expect(step0HintId.length).toBeGreaterThan(0);
    expect(step0Html).toContain(
      `<h2 id="${step0TitleId}" class="text-sm font-semibold text-[#F8FAFC]"><span class="sr-only">Walkthrough step 1 of 4: </span>Pick a song</h2>`,
    );
    expect(step0Html).toContain(
      `<p id="${step0HintId}" class="text-xs leading-relaxed text-[#CBD5E1]">`,
    );
    // Dedicated sr-only live region starts empty on initial open so dialog focus does not double-announce.
    expect(step0Html).toContain(
      '<div role="status" aria-live="polite" aria-atomic="true" class="sr-only"></div>',
    );
    expect(
      formatWalkthroughAnnouncement(1, 4, {
        title: "Choose difficulties & quality",
        hint: "Toggle difficulties.",
      }),
    ).toBe(
      "Walkthrough step 2 of 4: Choose difficulties & quality. Toggle difficulties.",
    );
    // Two mounted instances yield distinct useId() title/hint IDs (zero duplicate-ID collisions).
    const dualWalkthroughHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(WalkthroughOverlay, {
          open: true,
          step: 0,
          hasTrack: true,
          onStepChange: () => {},
          onComplete: () => {},
        }),
        createElement(WalkthroughOverlay, {
          open: true,
          step: 1,
          hasTrack: true,
          onStepChange: () => {},
          onComplete: () => {},
        }),
      ),
    );
    const dualTitleIds = [
      ...dualWalkthroughHtml.matchAll(/aria-labelledby="([^"]+)"/g),
    ].map((m) => m[1]);
    const dualHintIds = [
      ...dualWalkthroughHtml.matchAll(/aria-describedby="([^"]+)"/g),
    ].map((m) => m[1]);
    expect(dualTitleIds).toHaveLength(2);
    expect(dualHintIds).toHaveLength(2);
    expect(new Set(dualTitleIds).size).toBe(2);
    expect(new Set(dualHintIds).size).toBe(2);
    expect(step0Html).toContain("1 / 4");
    expect(step0Html).toContain(">Next<");
    expect(step0Html).toContain('aria-label="Close walkthrough"');
    expect(step0Html).not.toContain(">Back<");

    // Step 0 adapts when Quick Tour is reopened with a chart already loaded (no stale Choose File copy).
    const step0ReadyHtml = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 0,
        hasTrack: true,
        hasChart: true,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step0ReadyHtml).toContain("Current song");
    expect(step0ReadyHtml).toContain("Switch to the Generate tab");
    expect(step0ReadyHtml).not.toContain("Choose File");

    // Step 2 adapts copy when no song is loaded yet and avoids unnecessary hotkey clutter.
    const step2EmptyHtml = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 2,
        hasTrack: false,
        hasChart: false,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step2EmptyHtml).toContain("Once a song is loaded, press Generate");
    expect(step2EmptyHtml).not.toContain("Ctrl+Enter");

    // Step 3 pairs with the live visual stage preview when no chart is generated yet,
    // and switches to Play, sync & save once a real chart is ready.
    const step3EmptyHtml = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 3,
        hasTrack: false,
        hasChart: false,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step3EmptyHtml).toContain("Preview, play &amp; save");
    expect(step3EmptyHtml).toContain("After generating, your chart opens right here");
    expect(step3EmptyHtml).not.toContain("Play, edit &amp; save");

    const step3LoadedHtml = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 3,
        hasTrack: true,
        hasChart: false,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step3LoadedHtml).toContain("Preview, play &amp; save");
    expect(step3LoadedHtml).toContain("Once generation finishes");

    const step3Html = renderToStaticMarkup(
      createElement(WalkthroughOverlay, {
        open: true,
        step: 3,
        hasTrack: true,
        hasChart: true,
        onStepChange: () => {},
        onComplete: () => {},
      }),
    );
    expect(step3Html).toContain(
      '<span class="sr-only">Walkthrough step 4 of 4: </span>Play, edit &amp; save</h2>',
    );
    expect(step3Html).toContain("4 / 4");
    expect(step3Html).toContain("customize timing offset or artwork in Edit Info");
    expect(step3Html).toContain(">Back<");
    expect(step3Html).toContain(">Done<");

    // HelpMenu surfaces Quick Tour, explicit Check for Updates, and clean version footer.
    const helpMenuHtml = renderToStaticMarkup(
      createElement(HelpMenu, {
        open: true,
        updateInfo: {
          checked: true,
          current_version: "2.1.1",
          latest_version: "2.1.2",
          update_available: true,
          release_url: "https://stepcov.net/download",
          download_url: "https://stepcov.net/download",
          channel: "direct",
          release_notes: "",
          checked_at: 1,
          cached: false,
        },
        checkingUpdate: false,
        onToggle: () => {},
        onClose: () => {},
        onStartTour: () => {},
        onToggleLogs: () => {},
        onCheckUpdate: () => {},
        onOpenUpdate: () => {},
      }),
    );
    expect(helpMenuHtml).toContain("Quick Tour");
    expect(helpMenuHtml).toContain("Console Logs");
    expect(helpMenuHtml).toContain("Check for Updates");
    expect(helpMenuHtml).toContain("Get v2.1.2");
    expect(helpMenuHtml).toContain("v2.1.1");
  });

  it("renders ConsoleLogsDrawer filters, copy/clear controls, and timestamp formatting", () => {
    const sampleEntries = [
      { seq: 1, ts: 1700000000, stream: "system", level: "info" as const, text: "Studio ready" },
      { seq: 2, ts: 1700000005, stream: "stderr", level: "warning" as const, text: "Slow cache warning" },
      { seq: 3, ts: 1700000010, stream: "stderr", level: "error" as const, text: "Traceback: failed" },
    ];
    expect(filterConsoleEntries(sampleEntries, "all", "")).toHaveLength(3);
    expect(filterConsoleEntries(sampleEntries, "warnings", "")).toHaveLength(2);
    expect(filterConsoleEntries(sampleEntries, "errors", "")).toHaveLength(1);
    expect(filterConsoleEntries(sampleEntries, "all", "cache")).toHaveLength(1);
    expect(formatLogTimestamp(0)).toBe("--:--:--");
    expect(formatLogTimestamp(1700000000)).toMatch(/^\d{2}:\d{2}:\d{2}$/);

    const drawerHtml = renderToStaticMarkup(
      createElement(ConsoleLogsDrawer, {
        open: true,
        entries: sampleEntries,
        onClose: () => {},
        onClear: () => {},
        onCopySuccess: () => {},
      }),
    );
    expect(drawerHtml).toContain('role="region"');
    expect(drawerHtml).toContain('aria-label="Console logs"');
    expect(drawerHtml).toContain("Studio ready");
    expect(drawerHtml).toContain("Traceback: failed");
    expect(drawerHtml).toContain(">Copy<");
    expect(drawerHtml).toContain(">Clear<");
    const copyBtnMatch = drawerHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Copy<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(copyBtnMatch, "Missing Copy button in ConsoleLogsDrawer").not.toBeNull();
    expect(copyBtnMatch![0]).not.toMatch(/\baria-live=/);
    expect(copyBtnMatch![0]).not.toMatch(/\brole="(?:status|alert|log)"/);
    expect(drawerHtml).toMatch(
      /<span\b(?=[^>]*\bclass="(?:[^"]*\s)?sr-only(?:\s[^"]*)?")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*><\/span>/,
    );
  });

  it("renders QuickPolish with inline offset edit, Edit Info modal, and full metadata/artwork slots", () => {
    const chartFixture = {
      id: "c1",
      title: "Zombie Maker",
      artist: "Demo",
      subtitle: "Remix",
      genre: "Electronic",
      credit: "StepCOVNet",
      bpm: 140,
      offset_sec: 0.015,
      sample_start_sec: 30,
      sample_length_sec: 15,
      preset: "fast",
      saved: false,
      sm_path: "/tmp/song/song.sm",
      sm_text: "",
      audio_path: "/tmp/song/song.ogg",
      audio_url: "/api/media/a1",
      cover_url: "/api/media/cov1",
      banner_url: "/api/media/ban1",
      bg_url: "/api/media/bg1",
      output_dir: "",
      song_dir: "/tmp/song",
      created_at: "2026-12-27T00:00:00Z",
      difficulties: [],
      playability_errors: 0,
    };
    const html = renderToStaticMarkup(
      createElement(QuickPolish, {
        chart: chartFixture,
        busy: false,
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerate: () => {},
      }),
    );
    expect(html).toContain(">Edit Info<");
    expect(html).not.toContain(">Edit<");
    // Sync lives solely inside Edit Chart Info modal (never duplicated outside).
    expect(html).not.toContain(">Sync<");
    expect(html).toContain("Save playable song folder");
    expect(html).toContain("Export a shareable .zip archive");
    expect(html).toContain("Generate a fresh chart for this track.");
    expect(html).not.toContain("aria-busy=");
    expect(html).not.toContain("disabled:pointer-events-none");

    const busyQuickHtml = renderToStaticMarkup(
      createElement(QuickPolish, {
        chart: chartFixture,
        busy: true,
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerate: () => {},
      }),
    );
    const saveQuickBtn = busyQuickHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Save…<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    )?.[0] ?? "";
    expect(saveQuickBtn).toContain('disabled=""');
    expect(saveQuickBtn).toContain('aria-busy="true"');
    expect(saveQuickBtn).toContain("disabled:cursor-not-allowed");
    const editInfoQuickBtn = busyQuickHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?>Edit Info<(?:(?!<\/button>)[\s\S])*?<\/button>/,
    )?.[0] ?? "";
    expect(editInfoQuickBtn).toContain('disabled=""');
    expect(editInfoQuickBtn).toContain("disabled:cursor-not-allowed");

    const modalHtml = renderToStaticMarkup(
      createElement(EditChartModal, {
        open: true,
        chart: chartFixture,
        busy: false,
        onClose: () => {},
        onSave: async () => {},
      }),
    );
    expect(modalHtml).toContain('role="dialog"');
    const editDialogTag = modalHtml.match(/<div\b[^>]*role="dialog"[^>]*>/)?.[0] ?? "";
    const editTitleId = editDialogTag.match(/aria-labelledby="([^"]+)"/)?.[1];
    const editDescId = editDialogTag.match(/aria-describedby="([^"]+)"/)?.[1];
    expect(editTitleId, "EditChartModal dialog missing aria-labelledby").toBeTruthy();
    expect(editDescId, "EditChartModal dialog missing aria-describedby").toBeTruthy();
    expect(editTitleId).not.toBe(editDescId);
    expect(editDialogTag).not.toContain("aria-label=");
    const escTitleId = editTitleId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const escDescId = editDescId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(modalHtml.match(new RegExp(`\\sid="${escTitleId}"`, "g"))).toHaveLength(1);
    expect(modalHtml.match(new RegExp(`\\sid="${escDescId}"`, "g"))).toHaveLength(1);
    expect(modalHtml).toMatch(new RegExp(`<h2\\b[^>]*id="${escTitleId}"[^>]*>Edit Chart Info</h2>`));
    expect(modalHtml).toMatch(new RegExp(`<p\\b[^>]*id="${escDescId}"[^>]*>`));
    expect(modalHtml).not.toMatch(/#ff6b84/i);
    expect(modalHtml).not.toContain("disabled:pointer-events-none");
    for (const artLabel of ["Remove Cover / Jacket", "Remove Banner", "Remove Background"]) {
      const removeArtBtn = modalHtml.match(
        new RegExp(`<button\\b[^>]*aria-label="${artLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(removeArtBtn, `Missing ${artLabel} button`).toContain("hover:text-[#FF8FA3]");
      expect(removeArtBtn, `${artLabel} missing disabled:cursor-not-allowed`).toContain(
        "disabled:cursor-not-allowed",
      );
    }
    expect(modalHtml).not.toContain("aria-busy=");
    expect(modalHtml).toMatch(/<form\b[^>]*\bnoValidate(?:="")?/i);
    expect(modalHtml).toContain('type="submit"');
    expect(modalHtml).not.toContain("#OFFSET");
    expect(modalHtml).toContain('aria-label="Chart genre"');
    for (const sectionHeading of ["Song Metadata", "Timing &amp; Song Preview", "Artwork"]) {
      const m = modalHtml.match(
        new RegExp(`<h3\\b[^>]*id="([^"]+)"[^>]*>${sectionHeading}</h3>`),
      );
      expect(m, `Missing <h3 id="..."> for ${sectionHeading}`).not.toBeNull();
      expect(modalHtml).toContain(`aria-labelledby="${m![1]}"`);
    }
    for (const slotLabel of ["Cover / Jacket", "Banner", "Background"]) {
      expect(modalHtml).toContain(`aria-label="Change ${slotLabel}"`);
    }

    // Direct EditChartArtworkSection SSR check for Choose + WCAG 2.5.3 Undo labels
    const artSectionHtml = renderToStaticMarkup(
      createElement(EditChartArtworkSection, {
        hasSongDir: true,
        busy: false,
        onPickSlot: () => {},
        onResetSlot: () => {},
        artSlots: [
          {
            key: "cover",
            label: "Cover / Jacket",
            hint: "Square song-list jacket",
            dialogTitle: "Select Cover Image",
            currentUrl: null,
            state: EMPTY_ART,
            thumbClass: "w-11 h-11",
          },
          {
            key: "banner",
            label: "Banner",
            hint: "Wide song-wheel & header banner",
            dialogTitle: "Select Banner Image",
            currentUrl: "/api/media/b.png",
            state: { stagedPath: "/tmp/new-banner.png", previewUrl: null, cleared: false },
            thumbClass: "w-16 h-9",
          },
        ],
      }),
    );
    expect(artSectionHtml).toContain('aria-label="Choose Cover / Jacket"');
    expect(artSectionHtml).toContain('aria-label="Change Banner"');
    expect(artSectionHtml).toContain('aria-label="Undo Banner change"');
    expect(artSectionHtml).not.toContain('aria-label="Revert Banner"');

    // Dual-instance useId() uniqueness for EditChartModal (dialogs + 3 section headings each)
    const dualModalHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(EditChartModal, {
          open: true,
          chart: chartFixture,
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
        createElement(EditChartModal, {
          open: true,
          chart: chartFixture,
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
      ),
    );
    const dualEditTitleIds = Array.from(
      dualModalHtml.matchAll(/<div\b[^>]*role="dialog"[^>]*aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualEditDescIds = Array.from(
      dualModalHtml.matchAll(/<div\b[^>]*role="dialog"[^>]*aria-describedby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualSectionIds = Array.from(
      dualModalHtml.matchAll(/<section\b[^>]*aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    const dualOffsetInputIds = Array.from(
      dualModalHtml.matchAll(/<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/g),
      (m) => m[1],
    );
    expect(dualEditTitleIds).toHaveLength(2);
    expect(new Set(dualEditTitleIds).size).toBe(2);
    expect(dualEditDescIds).toHaveLength(2);
    expect(new Set(dualEditDescIds).size).toBe(2);
    expect(dualSectionIds).toHaveLength(6);
    expect(new Set(dualSectionIds).size).toBe(6);
    expect(dualOffsetInputIds).toHaveLength(2);
    expect(new Set(dualOffsetInputIds).size).toBe(2);
    expect(new Set([...dualEditTitleIds, ...dualEditDescIds, ...dualSectionIds, ...dualOffsetInputIds]).size).toBe(12);

    // Busy saving state exposes aria-busy="true" on Save Changes and disables all inputs & controls
    const busyModalHtml = renderToStaticMarkup(
      createElement(EditChartModal, {
        open: true,
        chart: chartFixture,
        busy: true,
        onClose: () => {},
        onSave: async () => {},
      }),
    );
    const busySubmitBtn = busyModalHtml.match(
      /<button\b[^>]*type="submit"[^>]*>(?:(?!<\/button>)[\s\S])*?Saving…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    );
    expect(busySubmitBtn, "Missing busy Save Changes button").not.toBeNull();
    expect(busySubmitBtn![0]).toContain('disabled=""');
    expect(busySubmitBtn![0]).toContain('aria-busy="true"');
    const busyCloseBtn =
      busyModalHtml.match(/<button\b[^>]*aria-label="Close edit chart info"[^>]*>/)?.[0] ?? "";
    expect(busyCloseBtn).toContain('disabled=""');
    const busyCancelBtn =
      busyModalHtml.match(/<button\b[^>]*>\s*Cancel\s*<\/button>/)?.[0] ?? "";
    expect(busyCancelBtn).toContain('disabled=""');
    const busyChangeBtns = Array.from(
      busyModalHtml.matchAll(/<button\b[^>]*>\s*(?:Change|Choose)\s*<\/button>/g),
      (m) => m[0],
    );
    expect(busyChangeBtns).toHaveLength(3);
    for (const btn of busyChangeBtns) {
      expect(btn).toContain('disabled=""');
    }
    for (const artLabel of ["Remove Cover / Jacket", "Remove Banner", "Remove Background"]) {
      const btn =
        busyModalHtml.match(new RegExp(`<button\\b[^>]*aria-label="${artLabel}"[^>]*>`))?.[0] ?? "";
      expect(btn, `Busy ${artLabel} missing disabled`).toContain('disabled=""');
    }
    for (const stepperLabel of ["Decrease offset by 5 ms", "Increase offset by 5 ms"]) {
      const btn = busyModalHtml.match(
        new RegExp(`<button\\b[^>]*aria-label="${stepperLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(btn, `Busy ${stepperLabel} missing disabled`).toContain('disabled=""');
    }
    for (const inputLabel of [
      "Chart title",
      "Chart artist",
      "Chart subtitle",
      "Chart genre",
    ]) {
      const inp = busyModalHtml.match(
        new RegExp(`<input\\b[^>]*aria-label="${inputLabel}"[^>]*>`),
      )?.[0] ?? "";
      expect(inp, `Busy ${inputLabel} missing disabled`).toContain('disabled=""');
    }
    // Numeric inputs rely on visible <label> for WCAG 2.5.3 Label-in-Name (no overriding aria-label)
    const busyNumInputs = Array.from(
      busyModalHtml.matchAll(/<input\b[^>]*type="number"[^>]*>/g),
      (m) => m[0],
    );
    expect(busyNumInputs).toHaveLength(3);
    for (const inp of busyNumInputs) {
      expect(inp).toContain('disabled=""');
      expect(inp).not.toContain("aria-label=");
    }

    // WaveformPlayer: empty audioUrl disables Play & omits <audio>; duration=0 uses (unknown duration); no contradictory aria-pressed
    const emptyWaveHtml = renderToStaticMarkup(
      createElement(WaveformPlayer, {
        audioUrl: "",
        titleSeed: "Demo Track",
        durationHintSec: 0,
      }),
    );
    expect(emptyWaveHtml).not.toContain("<audio");
    expect(emptyWaveHtml).toContain('aria-label="Play preview"');
    expect(emptyWaveHtml).not.toContain("aria-pressed");
    expect(emptyWaveHtml).toContain("disabled");
    expect(emptyWaveHtml).toContain("0:00 (unknown duration)");

    const sweepWaveHtml = renderToStaticMarkup(
      createElement(WaveformPlayer, {
        audioUrl: "/api/media/song.mp3",
        titleSeed: "Demo Track",
        sweepProgress: 0.4,
        progressLabel: "Analyzing audio",
      }),
    );
    expect(sweepWaveHtml).not.toContain("<audio");
    expect(sweepWaveHtml).toContain('role="progressbar"');
    expect(modalHtml).not.toContain("Chart Credit");
    expect(modalHtml).not.toContain('aria-label="Chart credit"');
    // Numeric inputs rely on visible <label> for WCAG 2.5.3 Label-in-Name
    const offsetLabelMatch = modalHtml.match(
      /<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/,
    );
    expect(offsetLabelMatch, "Missing <label for> for Offset (ms)").not.toBeNull();
    expect(modalHtml).toMatch(
      new RegExp(`<input\\b[^>]*id="${offsetLabelMatch![1].replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"[^>]*type="number"`),
    );
    expect(modalHtml).toMatch(
      /<label\b[^>]*>\s*<span\b[^>]*>Preview Start \(s\)<\/span>\s*<input\b[^>]*type="number"[^>]*>\s*<\/label>/,
    );
    expect(modalHtml).toMatch(
      /<label\b[^>]*>\s*<span\b[^>]*>Preview Length \(s\)<\/span>\s*<input\b[^>]*type="number"[^>]*>\s*<\/label>/,
    );
    expect(modalHtml).not.toContain('aria-label="Timing offset in milliseconds"');
    expect(modalHtml).not.toContain('aria-label="Song preview start seconds"');
    expect(modalHtml).not.toContain('aria-label="Song preview length seconds"');
    expect(modalHtml).toContain("Cover / Jacket");
    expect(modalHtml).toContain("Banner");
    expect(modalHtml).toContain("Background");
    expect(modalHtml).toContain("/api/media/bg1");
    // Artwork rows stack actions below thumbnail+text on narrow viewports (<460px) and
    // clip titles cleanly so Banner/Background labels never collide with Change/Remove buttons.
    expect(modalHtml).toContain('data-art-slot="cover"');
    expect(modalHtml).toContain('data-art-slot="banner"');
    expect(modalHtml).toContain('data-art-slot="bg"');
    expect(modalHtml).toContain("flex-col min-[460px]:flex-row");
    expect(modalHtml).toContain("min-w-0 flex-1 overflow-hidden");
    expect(modalHtml).toContain("text-xs font-medium text-[#F8FAFC] truncate");
    expect(modalHtml).toContain('placeholder="0"');

    // Missing or non-finite offset_sec must resolve to 0 and render "0" instead of blank/NaN.
    expect(resolveInitialOffsetMs(undefined)).toBe(0);
    expect(resolveInitialOffsetMs(Number.NaN)).toBe(0);
    expect(resolveInitialOffsetMs(Number.POSITIVE_INFINITY)).toBe(0);
    expect(resolveInitialOffsetMs(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(resolveInitialOffsetMs(-0.0154)).toBe(-15);

    for (const badOffset of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const missingOffsetHtml = renderToStaticMarkup(
        createElement(EditChartModal, {
          open: true,
          chart: { ...chartFixture, offset_sec: badOffset },
          busy: false,
          onClose: () => {},
          onSave: async () => {},
        }),
      );
      expect(missingOffsetHtml).toContain('aria-modal="true"');
      const missingOffsetLabel = missingOffsetHtml.match(
        /<label\b[^>]*for="([^"]+)"[^>]*>Offset \(ms\)<\/label>/,
      );
      expect(missingOffsetLabel).not.toBeNull();
      expect(missingOffsetHtml).toContain(`id="${missingOffsetLabel![1]}"`);
      expect(missingOffsetHtml).toContain('value="0"');
      expect(missingOffsetHtml).not.toContain('value="NaN"');
      expect(missingOffsetHtml).not.toContain('value="Infinity"');
    }

    // ChartControlsBar keeps Exit full height clickable below sm: even when scroll toggle is omitted.
    const fullStageBarHtml = renderToStaticMarkup(
      createElement(ChartControlsBar, {
        charts: [],
        activeDifficulty: undefined,
        speed: 1.0,
        mode: "watch",
        isPlaying: false,
        inFullStage: true,
        currentTime: 0,
        onSelectDifficulty: () => {},
        onStepSpeed: () => {},
        onSelectWatchMode: () => {},
        onSelectPlayMode: () => {},
        onRestart: () => {},
        onExitFullStage: () => {},
      }),
    );
    expect(fullStageBarHtml).toContain('aria-label="Exit full height"');
    expect(fullStageBarHtml).toContain('class="flex items-center gap-1 shrink-0 sm:ml-auto"');
    expect(fullStageBarHtml).not.toContain('class="hidden sm:flex items-center gap-1 shrink-0 sm:ml-auto"');
    expect(fullStageBarHtml).not.toMatch(/aria-label="Exit full height"[^>]*class="[^"]*hidden sm:inline-flex/);
    expect(fullStageBarHtml).toContain("w-11 h-11 sm:w-8 sm:h-8");
  });

  it("clarifies Fast vs Best quality presets and Models vs Cache storage in StudioView and ModelsView", () => {
    const modelsFixture = {
      hardware: {
        device_type: "cuda",
        device_name: "NVIDIA GeForce RTX 4070",
        cuda_available: true,
        mps_available: false,
        torch_version: "2.6.0",
        force_cpu: false,
        nvidia_gpu_name: "NVIDIA GeForce RTX 4070",
        can_install_cuda: false,
        can_switch_to_cpu: false,
      },
      session: {
        loaded: false,
        warm_preset: null,
        device: null,
        vram_mb: 256,
        vram_total_mb: 8192,
      },
      disk: {
        app_root: "/tmp/app",
        presets_bytes: 900_000_000,
        encoders_bytes: 400_000_000,
        models_bytes: 1_300_000_000,
        cache_bytes: 5_000_000,
      },
      mirror_url: "https://mirror.example",
      fallback_models_ready: false,
      presets: [
        {
          key: "fast" as const,
          label: "Fast",
          available: true,
          ready: true,
          ready_file_count: 3,
          version: "v1",
          description: "",
          mirror_available: true,
          file_count: 3,
          total_bytes: 500_000_000,
          sha_verified: true,
        },
        {
          key: "champion" as const,
          label: "Best",
          available: true,
          ready: false,
          ready_file_count: 0,
          version: "v1",
          description: "",
          mirror_available: true,
          file_count: 18,
          total_bytes: 0,
          sha_verified: false,
        },
      ],
    };

    const studioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: modelsFixture,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(studioHtml).toContain("Quicker");
    expect(studioHtml).toContain("Top quality");
    expect(studioHtml).toContain(
      "Builds charts faster with a smaller download.",
    );
    expect(studioHtml).toContain('data-walkthrough-target="track"');
    expect(studioHtml).toContain('data-walkthrough-target="options"');
    expect(studioHtml).toContain('data-walkthrough-target="generate"');
    expect(studioHtml).toContain('data-walkthrough-target="stage"');
    // Semantic check & download icons replace mystery colored dots.
    expect(studioHtml).toContain('stroke="#10B981"');
    expect(studioHtml).toContain('stroke="#94A3B8"');
    expect(studioHtml).not.toContain('background-color:#F59E0B');

    const modelsHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          presets: [
            {
              ...modelsFixture.presets[0],
              removable_bytes: 0,
              shared_only: true,
            },
            {
              ...modelsFixture.presets[1],
              ready: true,
              ready_file_count: 18,
              total_bytes: 900_000_000,
              removable_bytes: 750_000_000,
              shared_only: false,
            },
          ],
        },
        settings: {
          ...DEFAULT_SETTINGS,
          onset_model_path: "/tmp/custom_onset.pt",
          arrow_model_path: "/tmp/custom_arrow.pt",
        },
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsHtml).toContain(
      "Builds charts faster with a smaller download.",
    );
    expect(modelsHtml).toContain(
      "Highest chart quality; takes longer to generate.",
    );
    expect(modelsHtml).toContain("Saved Models");
    expect(modelsHtml).toContain("preserved when clearing cache");
    expect(modelsHtml).toContain("installer wheel cache");
    expect(modelsHtml).toContain("disabled:cursor-not-allowed");
    expect(modelsHtml).not.toContain("disabled:pointer-events-none");
    expect(modelsHtml).toContain("Included with Best");
    expect(modelsHtml).toContain(">Ready<");
    expect(modelsHtml).not.toContain("Offline ✓");
    expect(modelsHtml).toContain("Offline AI Engine");
    expect(modelsHtml).toContain(">Installed<");
    expect(modelsHtml).not.toContain("Studio Best");
    expect(modelsHtml).toContain("Presets");
    expect(modelsHtml).toContain("Audio Encoders");
    expect(modelsHtml).not.toContain("Force CPU");
    expect(modelsHtml).not.toContain(">Import Folder<");
    expect(modelsHtml).not.toContain("Import offline folder");
    expect(modelsHtml).not.toMatch(/<button[^>]*disabled[^>]*>Included with Best</);
    expect(modelsHtml).toContain('aria-label="Remove Best preset"');
    expect(modelsHtml).toContain(">Remove<");
    expect(modelsHtml).toContain(">Remove Models<");
    expect(modelsHtml).toContain('aria-label="Browse custom onset model"');
    expect(modelsHtml).toContain('aria-label="Clear custom onset model"');
    expect(modelsHtml).toContain('aria-label="Browse custom arrow model"');
    expect(modelsHtml).toContain('aria-label="Clear custom arrow model"');

    // HardwareMenu moves GPU/VRAM, Force CPU, Enable GPU, and Unload into the top-right popover.
    const hwPopoverIdleHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: modelsFixture,
        settings: DEFAULT_SETTINGS,
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwPopoverIdleHtml).toContain("CUDA · GeForce RTX 4070");
    expect(hwPopoverIdleHtml).toContain("md:hidden");
    expect(hwPopoverIdleHtml).toContain(">CUDA<");
    expect(hwPopoverIdleHtml).toContain("fixed right-3 top-14 sm:absolute");
    expect(hwPopoverIdleHtml).toContain("256 MB / 8.0 GB");
    expect(hwPopoverIdleHtml).toContain("Force CPU");
    expect(hwPopoverIdleHtml).toContain("No models loaded in memory");
    expect(hwPopoverIdleHtml).not.toContain(">Unload Models<");
    expect(hwPopoverIdleHtml).not.toContain("disabled:pointer-events-none");
    const hwTriggerTag =
      hwPopoverIdleHtml.match(/<button\b[^>]*aria-haspopup="dialog"[^>]*>/)?.[0] ?? "";
    const hwPanelId = hwTriggerTag.match(/aria-controls="([^"]+)"/)?.[1];
    expect(hwPanelId, "Open HardwareMenu trigger missing aria-controls").toBeTruthy();
    const escHwPanelId = hwPanelId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(hwPopoverIdleHtml.match(new RegExp(`\\sid="${escHwPanelId}"`, "g"))).toHaveLength(1);
    expect(hwPopoverIdleHtml).toMatch(
      new RegExp(`<div\\b(?=[^>]*\\bid="${escHwPanelId}")(?=[^>]*\\brole="dialog")[^>]*>`),
    );
    const vramBarTag =
      hwPopoverIdleHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(vramBarTag).toContain('aria-label="GPU memory usage"');
    expect(vramBarTag).toContain('aria-valuemin="0"');
    expect(vramBarTag).toContain('aria-valuemax="100"');
    expect(vramBarTag).toContain('aria-valuenow="3"');
    expect(vramBarTag).toContain('aria-valuetext="3%"');

    // Closed HardwareMenu omits aria-controls; dual open instances produce unique panel IDs
    const hwClosedHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: false,
        models: modelsFixture,
        settings: DEFAULT_SETTINGS,
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwClosedHtml).not.toContain("aria-controls=");
    const hwDualHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(HardwareMenu, {
          open: true,
          models: modelsFixture,
          settings: DEFAULT_SETTINGS,
          acceleration: null,
          busy: false,
          onToggle: () => {},
          onClose: () => {},
          onUnload: () => {},
          onToggleForceCpu: () => {},
          onEnableGpu: () => {},
        }),
        createElement(HardwareMenu, {
          open: true,
          models: modelsFixture,
          settings: DEFAULT_SETTINGS,
          acceleration: null,
          busy: false,
          onToggle: () => {},
          onClose: () => {},
          onUnload: () => {},
          onToggleForceCpu: () => {},
          onEnableGpu: () => {},
        }),
      ),
    );
    const dualHwIds = Array.from(
      hwDualHtml.matchAll(/aria-controls="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualHwIds).toHaveLength(2);
    expect(new Set(dualHwIds).size).toBe(2);

    // Acceleration install progressbar clamps non-finite/out-of-range progress and exposes aria-busy on Installing GPU…
    const hwAccelHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          ...modelsFixture,
          hardware: {
            ...modelsFixture.hardware,
            device_type: "cpu",
            cuda_available: false,
            can_install_cuda: true,
          },
        },
        settings: DEFAULT_SETTINGS,
        acceleration: {
          op_id: "op-1",
          backend: "cuda",
          status: "running",
          progress: 1.4,
          message: "Installing CUDA packages…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    const accelBarTag =
      hwAccelHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(accelBarTag).toContain('aria-label="GPU acceleration install progress"');
    expect(accelBarTag).toContain('aria-valuenow="100"');
    expect(accelBarTag).toContain('aria-valuetext="100%"');
    const installingGpuBtn = hwAccelHtml.match(
      /<button\b[^>]*>(?:(?!<\/button>)[\s\S])*?Installing GPU…(?:(?!<\/button>)[\s\S])*?<\/button>/,
    )?.[0] ?? "";
    expect(installingGpuBtn).toContain('disabled=""');
    expect(installingGpuBtn).toContain('aria-busy="true"');
    expect(installingGpuBtn).toContain("disabled:cursor-not-allowed");

    const hwAccelNanHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          ...modelsFixture,
          session: {
            ...modelsFixture.session,
            vram_mb: Number.NaN,
            vram_total_mb: 8192,
          },
        },
        settings: DEFAULT_SETTINGS,
        acceleration: {
          op_id: "op-2",
          backend: "cuda",
          status: "running",
          progress: Number.NaN,
          message: "Starting install…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwAccelNanHtml).not.toContain('aria-label="GPU memory usage"');
    const accelNanBarTag =
      hwAccelNanHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(accelNanBarTag).toContain('aria-label="GPU acceleration install progress"');
    expect(accelNanBarTag).toContain('aria-valuemin="0"');
    expect(accelNanBarTag).toContain('aria-valuemax="100"');
    expect(accelNanBarTag).toContain('aria-valuenow="0"');
    expect(accelNanBarTag).toContain('aria-valuetext="0%"');

    // Out-of-range negative/overflow VRAM & install progress clamp cleanly into [0, 100]
    const hwClampedBoundsHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          ...modelsFixture,
          session: {
            ...modelsFixture.session,
            vram_mb: 16384,
            vram_total_mb: 8192,
          },
        },
        settings: DEFAULT_SETTINGS,
        acceleration: {
          op_id: "op-3",
          backend: "cuda",
          status: "running",
          progress: -0.5,
          message: "Preparing…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    const boundedBars = Array.from(
      hwClampedBoundsHtml.matchAll(/<div\b[^>]*role="progressbar"[^>]*>/g),
      (m) => m[0],
    );
    expect(boundedBars).toHaveLength(2);
    expect(boundedBars[0]).toContain('aria-label="GPU memory usage"');
    expect(boundedBars[0]).toContain('aria-valuenow="100"');
    expect(boundedBars[0]).toContain('aria-valuetext="100%"');
    expect(boundedBars[1]).toContain('aria-label="GPU acceleration install progress"');
    expect(boundedBars[1]).toContain('aria-valuenow="0"');
    expect(boundedBars[1]).toContain('aria-valuetext="0%"');

    const hwInfinityHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          ...modelsFixture,
          session: {
            ...modelsFixture.session,
            vram_mb: Number.POSITIVE_INFINITY,
            vram_total_mb: 8192,
          },
        },
        settings: DEFAULT_SETTINGS,
        acceleration: {
          op_id: "op-4",
          backend: "cuda",
          status: "running",
          progress: Number.POSITIVE_INFINITY,
          message: "Preparing…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwInfinityHtml).not.toContain('aria-label="GPU memory usage"');
    const infBarTag =
      hwInfinityHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(infBarTag).toContain('aria-valuenow="0"');
    expect(infBarTag).toContain('aria-valuetext="0%"');
    expect(hwInfinityHtml).toMatch(
      /<div\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>Preparing…<\/div>/,
    );

    const hwAccelErrHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: modelsFixture,
        settings: DEFAULT_SETTINGS,
        acceleration: {
          op_id: "op-err",
          backend: "cuda",
          status: "error",
          progress: 0,
          message: "",
          error: "GPU install failed",
          restart_required: false,
          relaunching: false,
        },
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwAccelErrHtml).toMatch(
      /<div\b(?=[^>]*\brole="alert")(?=[^>]*\baria-atomic="true")(?![^>]*\baria-live=)[^>]*>GPU install failed<\/div>/,
    );

    const hwPopoverWarmHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          ...modelsFixture,
          session: {
            ...modelsFixture.session,
            loaded: true,
            warm_preset: "champion",
          },
        },
        settings: DEFAULT_SETTINGS,
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(hwPopoverWarmHtml).toContain("Loaded: Best");
    expect(hwPopoverWarmHtml).toContain(">Unload Models<");
    expect(hwPopoverWarmHtml).toContain(
      "Frees GPU and RAM memory without deleting any downloaded models.",
    );

    // External/read-only weights (removable_bytes=0, shared_only=false) must never
    // render a dead disabled Remove or Remove Models button, and hides Import offline
    // folder when all presets are already Ready.
    const modelsExternalHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          disk: {
            app_root: "/tmp/app",
            presets_bytes: 0,
            encoders_bytes: 0,
            models_bytes: 0,
            cache_bytes: 0,
          },
          presets: [
            {
              ...modelsFixture.presets[0],
              ready: true,
              removable_bytes: 0,
              shared_only: false,
            },
            {
              ...modelsFixture.presets[1],
              ready: true,
              removable_bytes: 0,
              shared_only: false,
            },
          ],
        },
        settings: DEFAULT_SETTINGS,
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsExternalHtml).toContain("Loaded outside app folder");
    expect(modelsExternalHtml).toContain("Outside app folder");
    expect(modelsExternalHtml).toContain(
      "Models are managed outside this app folder",
    );
    expect(modelsExternalHtml).not.toContain("External weights");
    expect(modelsExternalHtml).not.toContain(">Weights<");
    expect(modelsExternalHtml).not.toContain("Import offline folder");
    expect(modelsExternalHtml).not.toContain(">Remove<");
    expect(modelsExternalHtml).not.toContain(">Remove Models<");
    expect(modelsExternalHtml).not.toContain(">Clear Cache<");

    // External presets + local Audio Encoders displays external preset footprint
    // and labels the cleanup button "Remove Encoders" instead of "Remove Models".
    const modelsExternalWithEncodersHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          disk: {
            app_root: "/tmp/app",
            presets_bytes: 0,
            external_presets_bytes: 955_000_000,
            encoders_bytes: 400_000_000,
            models_bytes: 400_000_000,
            cache_bytes: 5_000_000,
          },
          presets: [
            {
              ...modelsFixture.presets[0],
              ready: true,
              removable_bytes: 0,
              shared_only: false,
            },
            {
              ...modelsFixture.presets[1],
              ready: true,
              removable_bytes: 0,
              shared_only: false,
            },
          ],
        },
        settings: DEFAULT_SETTINGS,
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsExternalWithEncodersHtml).toContain("911 MB (outside app)");
    expect(modelsExternalWithEncodersHtml).toContain("Audio Encoders");
    expect(modelsExternalWithEncodersHtml).toContain(">Remove Encoders<");
    expect(modelsExternalWithEncodersHtml).not.toContain(">Remove Models<");

    // Mixed local + external presets shows both sizes and keeps "Remove Models".
    const modelsMixedHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          disk: {
            app_root: "/tmp/app",
            presets_bytes: 132 * 1024 * 1024,
            external_presets_bytes: 800 * 1024 * 1024,
            encoders_bytes: 400 * 1024 * 1024,
            models_bytes: 532 * 1024 * 1024,
            cache_bytes: 0,
          },
        },
        settings: DEFAULT_SETTINGS,
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsMixedHtml).toContain("132 MB (+800 MB outside app)");
    expect(modelsMixedHtml).toContain(">Remove Models<");
    expect(modelsMixedHtml).toContain("Import offline folder");

    // Local Audio Encoders only (no external presets ready) uses "Remove Encoders".
    const modelsEncodersOnlyHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          disk: {
            app_root: "/tmp/app",
            presets_bytes: 0,
            external_presets_bytes: 0,
            encoders_bytes: 396 * 1024 * 1024,
            models_bytes: 396 * 1024 * 1024,
            cache_bytes: 0,
          },
          presets: modelsFixture.presets.map((p) => ({ ...p, ready: false })),
        },
        settings: DEFAULT_SETTINGS,
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsEncodersOnlyHtml).toContain("396 MB");
    expect(modelsEncodersOnlyHtml).toContain(">Remove Encoders<");
    expect(modelsEncodersOnlyHtml).not.toContain("without touching external presets");

    // StudioView renders a clean Generate button (no Ctrl+Enter badge), keeps Quality
    // details in custom dark-glass Tooltip popovers (no redundant paragraph or raw title),
    // keeps Output tucked under Advanced (1-to-1 with the walkthrough), and swaps the
    // empty Drop audio zone for the visual chart preview during Walkthrough Step 4.
    expect(studioHtml).not.toContain("Ctrl+Enter");
    expect(studioHtml).toContain(
      'data-tooltip="Builds charts faster with a smaller download."',
    );
    expect(studioHtml).toContain(
      'data-tooltip="Highest chart quality; takes longer to generate."',
    );
    expect(studioHtml).not.toContain(
      "<p class=\"text-[11px] leading-snug text-[#94A3B8]",
    );
    expect(studioHtml).not.toContain("Preview only");

    // Tooltip placement flips cleanly near top/right edges and clamps within viewport.
    const topClip = computeTooltipPlacement(
      { top: 12, left: 200, right: 260, bottom: 44, width: 60, height: 32 },
      { width: 200, height: 48 },
      { width: 1280, height: 800 },
      "top",
    );
    expect(topClip.side).toBe("bottom");
    expect(topClip.top).toBe(52);

    const rightClip = computeTooltipPlacement(
      { top: 300, left: 1200, right: 1268, bottom: 332, width: 68, height: 32 },
      { width: 220, height: 48 },
      { width: 1280, height: 800 },
      "right",
    );
    expect(rightClip.side).toBe("left");
    expect(rightClip.left).toBeLessThan(1200);

    // Mouse-triggered focus after pointerdown must never flash a tooltip open before a popup;
    // keyboard (:focus-visible) focus still opens tooltips cleanly, and clicking non-interactive
    // info elements (metric cards, badges) keeps the tooltip readable instead of dismissing it.
    const kbTarget = { matches: (sel: string) => sel === ":focus-visible" } as unknown as EventTarget;
    const mouseTarget = { matches: () => false } as unknown as EventTarget;
    expect(shouldOpenTooltipOnFocus(true, kbTarget)).toBe(false);
    expect(shouldOpenTooltipOnFocus(false, mouseTarget)).toBe(false);
    expect(shouldOpenTooltipOnFocus(false, kbTarget)).toBe(true);

    // Verify the selector contract passed to Element.closest so dropping :not(:disabled),
    // a[href], or aria-disabled guards fails immediately.
    const selectorParts = INTERACTIVE_TARGET_SELECTOR.split(",").map((s) => s.trim());
    expect(selectorParts).toContain("button:not(:disabled)");
    expect(selectorParts).toContain("a[href]");
    expect(selectorParts).toContain("input:not(:disabled)");
    expect(selectorParts).toContain("select:not(:disabled)");
    expect(selectorParts).toContain("textarea:not(:disabled)");
    expect(selectorParts).toContain("label");
    expect(selectorParts).toContain('[role="button"]:not([aria-disabled="true"])');
    expect(selectorParts).toContain('[role="menuitem"]:not([aria-disabled="true"])');
    expect(selectorParts).toContain('[role="tab"]:not([aria-disabled="true"])');

    const observedSelectors: string[] = [];
    const expectSelectorMatch = (result: Element | null) => ({
      closest: (sel: string) => {
        observedSelectors.push(sel);
        return sel === INTERACTIVE_TARGET_SELECTOR ? result : null;
      },
    }) as unknown as EventTarget;

    const fakeBtn = { tagName: "BUTTON", getAttribute: () => null } as unknown as Element;
    const fakeAriaDisabledBtn = {
      tagName: "BUTTON",
      getAttribute: (name: string) => (name === "aria-disabled" ? "true" : null),
    } as unknown as Element;
    const fakeActiveLabel = {
      tagName: "LABEL",
      control: { disabled: false, matches: () => false, getAttribute: () => null },
      getAttribute: () => null,
    } as unknown as Element;
    const fakeDisabledLabel = {
      tagName: "LABEL",
      control: { disabled: true, matches: (sel: string) => sel === ":disabled", getAttribute: () => null },
      getAttribute: () => null,
    } as unknown as Element;
    const fakeFieldsetDisabledLabel = {
      tagName: "LABEL",
      control: { disabled: false, matches: (sel: string) => sel === ":disabled", getAttribute: () => null },
      getAttribute: () => null,
    } as unknown as Element;
    const fakeAriaDisabledLabel = {
      tagName: "LABEL",
      control: {
        disabled: false,
        matches: () => false,
        getAttribute: (name: string) => (name === "aria-disabled" ? "true" : null),
      },
      getAttribute: () => null,
    } as unknown as Element;
    const fakeUnboundLabel = {
      tagName: "LABEL",
      control: null,
      getAttribute: () => null,
    } as unknown as Element;
    const fakeOutsideBtn = { tagName: "BUTTON", getAttribute: () => null } as unknown as Element;
    const fakeTrigger = {
      contains: (el: Element) =>
        el === fakeBtn ||
        el === fakeAriaDisabledBtn ||
        el === fakeActiveLabel ||
        el === fakeDisabledLabel ||
        el === fakeFieldsetDisabledLabel ||
        el === fakeAriaDisabledLabel ||
        el === fakeUnboundLabel,
    } as unknown as Element;
    const clickableTarget = expectSelectorMatch(fakeBtn);
    const textNodeInsideClickable = {
      parentElement: expectSelectorMatch(fakeBtn),
    } as unknown as EventTarget;
    const ariaDisabledTarget = expectSelectorMatch(fakeAriaDisabledBtn);
    const activeLabelTarget = expectSelectorMatch(fakeActiveLabel);
    const disabledLabelTarget = expectSelectorMatch(fakeDisabledLabel);
    const fieldsetDisabledLabelTarget = expectSelectorMatch(fakeFieldsetDisabledLabel);
    const ariaDisabledLabelTarget = expectSelectorMatch(fakeAriaDisabledLabel);
    const unboundLabelTarget = expectSelectorMatch(fakeUnboundLabel);
    const outsideBoundaryTarget = expectSelectorMatch(fakeOutsideBtn);
    const staticInfoTarget = expectSelectorMatch(null);
    expect(isInteractiveTooltipTarget(clickableTarget, fakeTrigger)).toBe(true);
    expect(isInteractiveTooltipTarget(textNodeInsideClickable, fakeTrigger)).toBe(true);
    expect(isInteractiveTooltipTarget(activeLabelTarget, fakeTrigger)).toBe(true);
    expect(isInteractiveTooltipTarget(ariaDisabledTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(disabledLabelTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(fieldsetDisabledLabelTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(ariaDisabledLabelTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(unboundLabelTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(outsideBoundaryTarget, fakeTrigger)).toBe(false);
    expect(isInteractiveTooltipTarget(staticInfoTarget, fakeTrigger)).toBe(false);
    expect(observedSelectors.filter((s) => s === "[inert]")).toHaveLength(10);
    expect(
      observedSelectors.filter((s) => s === INTERACTIVE_TARGET_SELECTOR),
    ).toHaveLength(10);
    expect(studioHtml).not.toContain("Auto-save");
    expect(studioHtml).toContain("Drop audio");
    expect(studioHtml).not.toContain('data-walkthrough-stage-preview="true"');

    const studioWalkthroughPreviewHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: modelsFixture,
        track: null,
        outputDir: "/tmp/songs",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        walkthroughStagePreview: true,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(studioWalkthroughPreviewHtml).toContain('data-walkthrough-stage-preview="true"');
    expect(studioWalkthroughPreviewHtml).toContain("Preview · appears after Generate");
    expect(studioWalkthroughPreviewHtml).toContain("Play Along");
    expect(studioWalkthroughPreviewHtml).toContain("Auto-save");
    expect(studioWalkthroughPreviewHtml).not.toContain("Drop audio");

    // While a download is running, Remove Models is disabled; ModelsView stays focused
    // on hardware/presets/storage without an app-update card tacked onto the bottom.
    const modelsDownloadingHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: modelsFixture,
        settings: DEFAULT_SETTINGS,
        download: {
          download_id: "dl1",
          preset: "champion",
          status: "running",
          progress: 0.4,
          current_file: "s1.pt",
          bytes_done: 100,
          total_bytes: 250,
          message: "Downloading",
          error: null,
        },
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsDownloadingHtml).toMatch(/disabled=""[^>]*>Remove Models</);
    expect(modelsDownloadingHtml).not.toContain("Check for Updates");
  });

  it("renders live Studio generation status always visible above progress bar", () => {
    const html = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/song.wav",
          filename: "song.wav",
          title: "Test Song",
          artist: "Artist",
          subtitle: "",
          genre: "",
          duration_sec: 120,
          sample_rate: 44100,
          channels: 2,
          format: "wav",
          audio_media_id: "m1",
          audio_url: "/api/media/a1",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: {
          job_id: "j1",
          status: "running",
          stage: "audio",
          stages: [
            { id: "audio", label: "Audio", status: "active", progress: 0.5 },
            { id: "beats", label: "Beats", status: "pending", progress: 0 },
            { id: "stage1", label: "Timing", status: "pending", progress: 0 },
            { id: "stage2", label: "Footwork", status: "pending", progress: 0 },
            { id: "export", label: "Export", status: "pending", progress: 0 },
          ],
          progress: 0.24,
          elapsed_sec: 3.5,
          bpm: null,
          message: "Waiting for previous run to stop…",
          error: null,
          chart: null,
        },
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(html).toContain('role="status"');
    expect(html).toContain("Waiting for previous run to stop…");
    expect(html).toContain("24%");
    expect(html).not.toContain("hidden sm:inline");
    // Single progress bar (WaveformPlayer sweep with role="progressbar"), zero duplicate h-1.5 bar.
    expect(html.match(/role="progressbar"/g)).toHaveLength(1);
    expect(html).toContain('aria-valuenow="24"');
    expect(html).not.toContain("h-1.5 rounded-full bg-white/[0.08]");
    // Generation lockout disables the Studio options fieldset and surfaces lock notice.
    expect(html).toContain('<fieldset disabled="" aria-disabled="true"');
    expect(html).toContain("Options locked while generating");

    const queueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "running",
          pack_name: "Pack",
          output_dir: "/tmp/out",
          items: [
            {
              id: "q1",
              audio_path: "/tmp/song.wav",
              filename: "song.wav",
              title: "Song 1",
              status: "running",
              progress: 0.24,
              stage: "beats",
              message: "Downloading MuQ (42%)",
              error: null,
              chart_id: null,
              chart: null,
            },
          ],
        },
        packName: "Pack",
        outputDir: "/tmp/out",
        onPackNameChange: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onAddFiles: () => {},
        onAddFolder: () => {},
        onStart: () => {},
        onPause: () => {},
        onResume: () => {},
        onCancel: () => {},
        onRetryItem: () => {},
        onRemoveItem: () => {},
        onClear: () => {},
        onOpenChart: () => {},
        onDropPaths: () => {},
      }),
    );
    expect(queueHtml).toContain('role="status"');
    expect(queueHtml).toContain("Downloading MuQ (42%)");
  });
});

describe("GrooveRadar geometry", () => {
  it("clamps radar values into [0, 1] and places top vertex vertically above center", () => {
    expect(clampRadarValue(-0.5)).toBe(0);
    expect(clampRadarValue(1.4)).toBe(1);
    expect(clampRadarValue(Number.NaN)).toBe(0);
    expect(clampRadarValue(Number.POSITIVE_INFINITY)).toBe(0);
    expect(clampRadarValue(Number.NEGATIVE_INFINITY)).toBe(0);

    const top = buildRadarVertex(0, 5, 100, 100, 50);
    expect(top.x).toBe(100);
    expect(top.y).toBe(50);

    const polygon = buildRadarPolygonPoints(
      { stream: 1, voltage: 0.5, air: 0, freeze: 0.8, chaos: 0.25 },
      100,
      100,
      50,
    );
    const pts = polygon.split(" ");
    expect(pts).toHaveLength(5);
    expect(pts[0]).toBe("100,50");

    const radarHtml = renderToStaticMarkup(
      createElement(GrooveRadar, {
        embedded: true,
        playabilityErrors: 0,
        difficulty: {
          name: "Beginner",
          meter: 2,
          steps: 102,
          taps: 99,
          jumps: 3,
          holds: 4,
          rolls: 2,
          peak_nps: 1.3,
          validity_errors: 0,
          radar: { stream: 0.12, voltage: 0.14, air: 0.05, freeze: 0, chaos: 0.02 },
        },
      }),
    );
    expect(radarHtml).toContain(">Beginner<");
    expect(radarHtml).toContain("Lv 2");
    expect(radarHtml).toContain('width="186"');
    expect(radarHtml).toContain('height="156"');
    expect((radarHtml.match(/<polygon /g) ?? []).length).toBe(4);
    expect(radarHtml).toContain("0 playability errors");
    expect(radarHtml).not.toContain("text-[#FF8FA3]");
    expect(radarHtml).toMatch(
      /<svg\b[^>]*role="img"[^>]*aria-label="Beginner groove radar: Stream 12%, Voltage 14%, Air 5%, Freeze 0%, Chaos 2%"[^>]*>/,
    );
    expect(radarHtml).toContain("Voltage");
    expect(radarHtml).toContain("Holds &amp; Rolls");
    expect(radarHtml).toContain(">6<");
    expect(radarHtml).toContain("Peak Speed");

    // Sidebar variant omits duplicate difficulty title echo and shows compact "0 errors"
    const sidebarRadarHtml = renderToStaticMarkup(
      createElement(GrooveRadar, {
        sidebar: true,
        difficulty: {
          name: "Challenge",
          meter: 9,
          steps: 420,
          taps: 387,
          jumps: 18,
          holds: 12,
          rolls: 3,
          peak_nps: 6.4,
          validity_errors: 0,
          radar: { stream: 0.72, voltage: 0.68, air: 0.35, freeze: 0.25, chaos: 0.41 },
        },
      }),
    );
    expect(sidebarRadarHtml).toContain("Groove Radar");
    expect(sidebarRadarHtml).toContain("0 errors");
    expect(sidebarRadarHtml).not.toContain("Challenge · Level 9");
    expect(radarHtml).toContain("steps/s");
    expect(radarHtml).toContain("4-second window");
    expect(radarHtml).toContain("Chart validity check passed");
    expect(radarHtml).toContain("grid-cols-2");
    expect(radarHtml).not.toContain("grid-cols-4");

    // Singular error state, omitted validity badge when undefined, and undefined difficulty fallback.
    const radarErrHtml = renderToStaticMarkup(
      createElement(GrooveRadar, {
        difficulty: {
          name: "Hard",
          meter: 9,
          steps: 400,
          taps: 350,
          jumps: 50,
          holds: 10,
          rolls: 3,
          peak_nps: 8.5,
          validity_errors: 1,
          radar: { stream: 0.7, voltage: 0.8, air: 0.4, freeze: 0.2, chaos: 0.1 },
        },
      }),
    );
    expect(radarErrHtml).toContain("1 playability error");
    expect(radarErrHtml).toContain("1 hold/tail validity issue detected");
    expect(radarErrHtml).toMatch(
      /<span\b[^>]*border-\[#FF3B5C\]\/45[^>]*bg-\[#FF3B5C\]\/10[^>]*text-\[#FF8FA3\][^>]*><span>1 playability error<\/span><\/span>/,
    );
    expect(radarErrHtml).toMatch(
      /<svg\b[^>]*role="img"[^>]*aria-label="Hard groove radar: Stream 70%, Voltage 80%, Air 40%, Freeze 20%, Chaos 10%"[^>]*>/,
    );

    // Out-of-bounds and non-finite radar axes clamp cleanly into [0%, 100%] in rendered aria-label.
    const radarExtremeHtml = renderToStaticMarkup(
      createElement(GrooveRadar, {
        difficulty: {
          name: "Challenge",
          meter: 12,
          steps: 500,
          taps: 450,
          jumps: 50,
          holds: 8,
          rolls: 2,
          peak_nps: 11.2,
          validity_errors: 0,
          radar: {
            stream: Number.NaN,
            voltage: -0.5,
            air: 1.8,
            freeze: Number.POSITIVE_INFINITY,
            chaos: Number.NEGATIVE_INFINITY,
          },
        },
      }),
    );
    expect(radarExtremeHtml).toMatch(
      /<svg\b[^>]*role="img"[^>]*aria-label="Challenge groove radar: Stream 0%, Voltage 0%, Air 100%, Freeze 0%, Chaos 0%"[^>]*>/,
    );

    const radarUnknownHtml = renderToStaticMarkup(
      createElement(GrooveRadar, { difficulty: undefined }),
    );
    expect(radarUnknownHtml).toContain("Chart");
    expect(radarUnknownHtml).toMatch(
      /<svg\b[^>]*role="img"[^>]*aria-label="Groove radar: Stream 0%, Voltage 0%, Air 0%, Freeze 0%, Chaos 0%"[^>]*>/,
    );
    expect(radarUnknownHtml).not.toContain("playability error");
  });
});

describe("Waveform peaks and USB dance pad mapping", () => {
  it("generates deterministic synthetic peaks and downsamples audio buffers", () => {
    const a = buildSyntheticPeaks("song-a", WAVEFORM_BAR_COUNT);
    const b = buildSyntheticPeaks("song-a", WAVEFORM_BAR_COUNT);
    expect(a).toEqual(b);
    expect(a).toHaveLength(WAVEFORM_BAR_COUNT);
    expect(a.every((v) => v >= 0.14 && v <= 1)).toBe(true);

    const samples = new Float32Array(400);
    for (let i = 0; i < samples.length; i++) {
      samples[i] = i >= 200 ? 0.8 : 0.2;
    }
    const down = downsampleAudioPeaks(samples, 4);
    expect(down).toHaveLength(4);
    expect(down[0]).toBeCloseTo(0.25, 2);
    expect(down[3]).toBeCloseTo(1, 2);
  });

  it("maps standard D-pad, face buttons, and axes to DDR lanes", () => {
    const dpad = Array.from({ length: 16 }, () => ({ pressed: false }));
    dpad[14].pressed = true;
    dpad[15].pressed = true;
    expect(mapGamepadButtonsToLanes(dpad)).toEqual([true, false, false, true]);

    const face = [
      { pressed: true },
      { pressed: false },
      { pressed: false },
      { pressed: true },
    ];
    expect(mapGamepadButtonsToLanes(face)).toEqual([false, true, true, false]);

    expect(mapGamepadButtonsToLanes([], [-1, 1])).toEqual([true, true, false, false]);
  });

  it("omits duplicate format line when track artist is empty and styles Track Change as a button", () => {
    const html = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/Zombie Maker.ogg",
          filename: "Zombie Maker.ogg",
          title: "Zombie Maker",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 194,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a1",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const asideHtml = html.slice(0, html.indexOf("</aside>"));
    expect((asideHtml.match(/\bOGG\b/g) ?? []).length).toBe(1);
    expect(asideHtml).toContain("OGG · 3:14");
    expect(asideHtml).toMatch(
      /<button[^>]*h-7 px-2 rounded-lg border border-transparent bg-transparent[^>]*>Change<\/button>/,
    );
  });

  it("renders 2-pane Desktop Studio Chart|Generate sidebar on ready with single-CTA discipline and no bottom footer", () => {
    const baseline = {
      runMode: "offline" as const,
      preset: "fast" as const,
      difficulties: [...ALL_DIFFICULTIES],
      bpmOverride: null,
    };
    expect(isStudioGenerateDirty(baseline, { ...baseline })).toBe(false);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, preset: "champion" }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, difficulties: ["Hard"] }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(baseline, { ...baseline, bpmOverride: 140 }),
    ).toBe(true);
    expect(
      isStudioGenerateDirty(
        { ...baseline, runMode: "online" },
        { ...baseline, runMode: "online", preset: "champion" },
      ),
    ).toBe(false);

    // Sidebar only owns #2563EB primary CTA when dirty on Generate tab AND stage is not paused/results
    expect(resolveSidebarPrimaryCtaOwnership(true, "chart", true, "before")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", false, "before")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "before")).toBe(true);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "playing")).toBe(true);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "paused")).toBe(false);
    expect(resolveSidebarPrimaryCtaOwnership(true, "generate", true, "results")).toBe(false);

    const readyChart = {
      id: "chart-ready",
      title: "Midnight Run",
      artist: "Studio Artist",
      subtitle: "",
      genre: "",
      credit: "StepCOVNet",
      bpm: 155,
      offset_sec: 0,
      sample_start_sec: 20,
      sample_length_sec: 15,
      preset: "fast",
      saved: false,
      sm_path: "/tmp/song/song.sm",
      sm_text: `#TITLE:Midnight Run;\n#BPMS:0.000=155.000;\n#NOTES:\n dance-single:\n :\n Challenge:\n 9:\n 0,0,0,0,0:\n1000\n0100\n0010\n0001\n;`,
      audio_path: "/tmp/song/song.mp3",
      audio_url: "/api/media/a1",
      cover_url: "",
      banner_url: "",
      bg_url: "",
      output_dir: "",
      song_dir: "/tmp/song",
      created_at: "2026-12-29T00:00:00Z",
      difficulties: [
        {
          name: "Challenge" as const,
          meter: 9,
          steps: 229,
          taps: 202,
          jumps: 12,
          holds: 15,
          rolls: 0,
          peak_nps: 5.8,
          validity_errors: 0,
          radar: { stream: 0.6, voltage: 0.5, air: 0.3, freeze: 0.2, chaos: 0.4 },
        },
      ],
      playability_errors: 0,
    };

    const readyChartTabHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: readyChart,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(readyChartTabHtml).toContain(">Chart<");
    expect(readyChartTabHtml).toContain(">Generate<");
    expect(readyChartTabHtml).toContain("Groove Radar");
    expect(readyChartTabHtml).toContain("0 errors");
    expect(readyChartTabHtml).toContain("Save…");
    expect(readyChartTabHtml).toContain("Edit Info");
    expect(readyChartTabHtml).not.toContain('data-chart-footer="true"');
    // Save button uses cyan-outlined elevated style so Play [Space] stays sole #2563EB CTA
    expect(readyChartTabHtml).toContain("border-[#38BDF8]/65 bg-[#38BDF8]/12");

    const readyGenTabHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: readyChart,
        activeJob: null,
        polishBusy: false,
        initialSidebarTab: "generate",
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(readyGenTabHtml).toContain("Difficulties to build");
    expect(readyGenTabHtml).toContain(">Regenerate<");
  });

  it("supports Recent charts dismissal, clearing, and left-rail quick switcher when a track is loaded", async () => {
    setApiToken("tok-rec");
    try {
      const fetchSpy = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ ok: true, removed: true }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ ok: true, removed: 2 }), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          }),
        );
      const rmRes = await removeRecentChart("chart 1");
      expect(rmRes.removed).toBe(true);
      expect(fetchSpy).toHaveBeenNthCalledWith(
        1,
        "/api/recent/chart%201/remove",
        expect.objectContaining({ method: "POST" }),
      );
      const clrRes = await clearRecentCharts();
      expect(clrRes.removed).toBe(2);
      expect(fetchSpy).toHaveBeenNthCalledWith(
        2,
        "/api/recent/clear",
        expect.objectContaining({ method: "POST" }),
      );
    } finally {
      setApiToken(null);
      vi.restoreAllMocks();
    }

    const recentFixtures = [
      {
        id: "r1",
        title: "Alpha Track",
        artist: "Artist A",
        subtitle: "",
        bpm: 140,
        offset_sec: 0,
        sm_path: "/tmp/a.sm",
        sm_text: "",
        song_dir: "/tmp/a",
        output_dir: "/tmp",
        audio_path: "/tmp/a.ogg",
        audio_url: "/api/media/a",
        cover_url: "",
        banner_url: "",
        bg_url: "",
        preset: "fast",
        saved: true,
        difficulties: [],
        created_at: "2026-12-27T00:00:01Z",
      },
      {
        id: "r2",
        title: "Beta Track",
        artist: "Artist B",
        subtitle: "",
        bpm: 175,
        offset_sec: 0,
        sm_path: "/tmp/b.sm",
        sm_text: "",
        song_dir: "/tmp/b",
        output_dir: "/tmp",
        audio_path: "/tmp/b.ogg",
        audio_url: "/api/media/b",
        cover_url: "",
        banner_url: "",
        bg_url: "",
        preset: "champion",
        saved: false,
        difficulties: [],
        created_at: "2026-12-27T00:00:02Z",
      },
    ];

    // RecentChartsMenu renders toggle + open popover with active highlight, Unsaved pill
    // for temporary previews, dismiss, and clear.
    const menuHtml = renderToStaticMarkup(
      createElement(RecentChartsMenu, {
        open: true,
        recent: recentFixtures,
        activeChartId: "r1",
        disabled: false,
        onToggle: () => {},
        onClose: () => {},
        onSelect: () => {},
        onRemove: () => {},
        onClear: () => {},
      }),
    );
    expect(menuHtml).toContain('aria-label="Recent charts"');
    const recentTriggerTag = menuHtml.match(/<button\b[^>]*aria-haspopup="dialog"[^>]*>/)?.[0] ?? "";
    const recentControlsId = recentTriggerTag.match(/aria-controls="([^"]+)"/)?.[1];
    expect(recentControlsId, "Open RecentChartsMenu trigger missing aria-controls").toBeTruthy();
    const escRecentId = recentControlsId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(menuHtml.match(new RegExp(`\\sid="${escRecentId}"`, "g"))).toHaveLength(1);
    const recentDialogTag =
      menuHtml.match(
        new RegExp(`<div\\b(?=[^>]*\\bid="${escRecentId}")(?=[^>]*\\brole="dialog")[^>]*>`),
      )?.[0] ?? "";
    expect(recentDialogTag, "Missing open RecentChartsMenu dialog").toBeTruthy();
    expect(recentDialogTag).not.toContain('aria-label="Recent charts"');
    const recentHeadingId = recentDialogTag.match(/aria-labelledby="([^"]+)"/)?.[1];
    expect(recentHeadingId, "Open RecentChartsMenu dialog missing aria-labelledby").toBeTruthy();
    const escRecentHeadingId = recentHeadingId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(menuHtml.match(new RegExp(`\\sid="${escRecentHeadingId}"`, "g"))).toHaveLength(1);
    expect(menuHtml).toMatch(
      new RegExp(`<h2\\b[^>]*id="${escRecentHeadingId}"[^>]*>Recent Charts \\(2\\)</h2>`),
    );
    expect(menuHtml).toContain("Alpha Track");
    expect(menuHtml).toContain("Beta Track");
    expect((menuHtml.match(/>Unsaved</g) ?? []).length).toBe(1);
    expect(menuHtml).toContain('aria-label="Remove Alpha Track from recent"');
    expect(menuHtml).toMatch(/<button\b[^>]*aria-label="Clear recent charts"[^>]*>Clear<\/button>/);

    const dualRecentHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(RecentChartsMenu, {
          open: true,
          recent: recentFixtures,
          activeChartId: "r1",
          disabled: false,
          onToggle: () => {},
          onClose: () => {},
          onSelect: () => {},
        }),
        createElement(RecentChartsMenu, {
          open: true,
          recent: recentFixtures,
          activeChartId: "r1",
          disabled: false,
          onToggle: () => {},
          onClose: () => {},
          onSelect: () => {},
        }),
      ),
    );
    const dualRecentIds = Array.from(
      dualRecentHtml.matchAll(/aria-controls="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualRecentIds).toHaveLength(2);
    expect(new Set(dualRecentIds).size).toBe(2);
    const dualRecentHeadingIds = Array.from(
      dualRecentHtml.matchAll(/aria-labelledby="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualRecentHeadingIds).toHaveLength(2);
    expect(new Set(dualRecentHeadingIds).size).toBe(2);

    const closedMenuHtml = renderToStaticMarkup(
      createElement(RecentChartsMenu, {
        open: false,
        recent: recentFixtures,
        activeChartId: "r1",
        disabled: true,
        onToggle: () => {},
        onClose: () => {},
        onSelect: () => {},
      }),
    );
    expect(closedMenuHtml).not.toContain("aria-controls=");
    const closedRecentTriggerTag =
      closedMenuHtml.match(/<button\b[^>]*aria-haspopup="dialog"[^>]*>/)?.[0] ?? "";
    expect(closedRecentTriggerTag).toContain('disabled=""');
    expect(closedRecentTriggerTag).toContain("disabled:cursor-not-allowed");
    expect(closedRecentTriggerTag).not.toContain("disabled:pointer-events-none");

    // Empty Studio stage shows inline Recent cards with per-card remove + Clear (no duplicate left-rail toggle).
    const emptyStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const emptyAside = emptyStudioHtml.slice(0, emptyStudioHtml.indexOf("</aside>"));
    expect(emptyAside).not.toContain('aria-label="Recent charts"');
    expect(emptyStudioHtml).toContain('aria-label="Remove Alpha Track from recent"');
    expect((emptyStudioHtml.match(/>Unsaved</g) ?? []).length).toBe(1);
    expect(emptyStudioHtml).toContain("Clear recent history (keeps all saved chart files on disk).");

    // Once a track is loaded, left-rail Track header exposes the Recent quick switcher next to Change.
    const loadedStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/a.ogg",
          filename: "a.ogg",
          title: "Alpha Track",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 120,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const loadedAside = loadedStudioHtml.slice(0, loadedStudioHtml.indexOf("</aside>"));
    expect(loadedAside).toContain('aria-label="Recent charts"');
    expect(loadedAside).toContain(">Change</button>");

    // Left-rail Track card falls back to activeChart.cover_url when track has no embedded art.
    const chartCoverStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: {
          audio_path: "/tmp/sana.ogg",
          filename: "sana.ogg",
          title: "SANA MOLLETE NE ENTE",
          artist: "",
          subtitle: "",
          genre: "",
          duration_sec: 120,
          sample_rate: 44100,
          channels: 2,
          format: "ogg",
          audio_media_id: "m1",
          audio_url: "/api/media/a",
          cover_media_id: "",
          cover_url: "",
        },
        outputDir: "",
        bpmOverride: null,
        recent: recentFixtures,
        activeChart: {
          ...recentFixtures[0],
          title: "SANA MOLLETE NE ENTE",
          audio_path: "/tmp/sana.ogg",
          cover_url: "/api/media/sana-jacket",
        },
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onRemoveRecent: () => {},
        onClearRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    const chartCoverAside = chartCoverStudioHtml.slice(
      0,
      chartCoverStudioHtml.indexOf("</aside>"),
    );
    expect(chartCoverAside).toContain("/api/media/sana-jacket");

    // Completed Batch rows render keyboard-accessible Open affordance.
    const doneQueueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "StepCOVNet Pack",
          output_dir: "/tmp/out",
          items: [
            {
              id: "q-done",
              audio_path: "/tmp/sana.ogg",
              filename: "sana.ogg",
              title: "SANA MOLLETE NE ENTE",
              status: "done",
              progress: 1,
              stage: "export",
              message: "Done",
              error: null,
              chart_id: "r1",
              chart: recentFixtures[0],
            },
          ],
        },
        packName: "StepCOVNet Pack",
        outputDir: "/tmp/out",
        onPackNameChange: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onAddFiles: () => {},
        onAddFolder: () => {},
        onStart: () => {},
        onPause: () => {},
        onResume: () => {},
        onCancel: () => {},
        onRetryItem: () => {},
        onRemoveItem: () => {},
        onClear: () => {},
        onOpenChart: () => {},
        onDropPaths: () => {},
      }),
    );
    expect(doneQueueHtml).not.toContain('role="button"');
    expect(doneQueueHtml).toContain('aria-label="Open SANA MOLLETE NE ENTE"');
    expect(doneQueueHtml).toContain(">Open</button>");
    expect(doneQueueHtml).toContain('aria-label="Remove SANA MOLLETE NE ENTE"');
  });

  it("shows Detecting placeholder in HardwareMenu while startup hardware probe is pending", () => {
    const probingHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: {
          hardware: {
            device_type: "cpu",
            device_name: "Detecting…",
            cuda_available: false,
            mps_available: false,
            torch_version: "",
            force_cpu: false,
            probing: true,
          },
          session: { warm_preset: null, vram_mb: 0, loaded: false },
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          mirror_url: null,
          presets: [],
        },
        settings: DEFAULT_PREFS.settings,
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
      }),
    );
    expect(probingHtml).toContain("Detecting…");
    expect(probingHtml).toContain("Detecting hardware…");
  });

  it("syncs left-rail Track metadata/cover across polish, clear_cover, and pruned 404 errors", () => {
    const baseTrack = {
      audio_path: "/music/source/sana.ogg",
      filename: "sana.ogg",
      title: "SANA MOLLETE NE ENTE",
      artist: "Orig Artist",
      subtitle: "",
      genre: "",
      duration_sec: 120,
      sample_rate: 44100,
      channels: 2,
      format: "ogg",
      audio_media_id: "m1",
      audio_url: "/api/media/a",
      cover_media_id: "c1",
      cover_url: "/api/media/orig-cover",
    };
    const copiedChart = {
      id: "c-gen",
      title: "Renamed Song",
      artist: "New Artist",
      subtitle: "",
      bpm: 140,
      offset_sec: 0,
      sm_path: "/previews/SANA/SANA.sm",
      song_dir: "/previews/SANA",
      output_dir: "/previews",
      audio_path: "/previews/SANA/sana.ogg",
      audio_url: "/api/media/copied-a",
      cover_url: "",
      banner_url: "",
      bg_url: "",
      sm_text: "#TITLE:Renamed Song;",
      difficulties: [],
      playability_errors: 0,
      preset: "default" as const,
      saved: false,
      created_at: "2026-12-28T00:00:00Z",
    };

    // After fresh Generate/Save, chart.audio_path points to the copied file inside song_dir,
    // yet handlePolish must still sync title/artist/cover and never resurrect a cleared cover.
    const cleared = applyPolishToTrack(baseTrack, copiedChart, {
      title: "Renamed Song",
      artist: "New Artist",
      clear_cover: true,
    });
    expect(cleared).not.toBeNull();
    expect(cleared?.title).toBe("Renamed Song");
    expect(cleared?.artist).toBe("New Artist");
    expect(cleared?.cover_url).toBe("");
    expect(resolveTrackCoverUrl("ready", copiedChart, baseTrack)).toBe("");

    // Single-.sm charts (no song_dir) keep track.cover_url fallback when chart has no jacket.
    expect(
      resolveTrackCoverUrl("ready", { ...copiedChart, song_dir: "" }, baseTrack),
    ).toBe("/api/media/orig-cover");
    // Before chart is ready, track.cover_url is shown.
    expect(resolveTrackCoverUrl("loaded", copiedChart, baseTrack)).toBe(
      "/api/media/orig-cover",
    );

    // Setting a new cover image replaces track.cover_url cleanly, and editing
    // non-cover fields on a folder chart with no jacket never leaks stale cur.cover_url.
    const noJacketTitleEdit = applyPolishToTrack(baseTrack, copiedChart, {
      title: "Renamed Song",
    });
    expect(noJacketTitleEdit?.cover_url).toBe("");
    const updatedCover = applyPolishToTrack(
      baseTrack,
      { ...copiedChart, cover_url: "/api/media/new-cover" },
      { cover_image_path: "/tmp/new.png" },
    );
    expect(updatedCover?.cover_url).toBe("/api/media/new-cover");
    expect(applyPolishToTrack(null, copiedChart, { title: "X" })).toBeNull();

    // Opening a recent folder chart respects cleared cover_url AND cleared artist: "".
    const syncedRecent = applyRecentTrackInspection(baseTrack, {
      ...copiedChart,
      artist: "",
    });
    expect(syncedRecent.title).toBe("Renamed Song");
    expect(syncedRecent.artist).toBe("");
    expect(syncedRecent.cover_url).toBe("");

    // Slow in-flight inspectTrack from handleOpenRecent merges against post-polish
    // activeChart so handlePolish neither cancels inspectTrack nor gets reverted.
    const postPolishChart = {
      ...copiedChart,
      title: "Polished While Inspecting",
      artist: "Fresh Artist",
      cover_url: "/api/media/polished-cover",
    };
    const mergedSlowInspect = resolvePostInspectionTrack(
      baseTrack,
      copiedChart,
      postPolishChart,
    );
    expect(mergedSlowInspect.title).toBe("Polished While Inspecting");
    expect(mergedSlowInspect.artist).toBe("Fresh Artist");
    expect(mergedSlowInspect.cover_url).toBe("/api/media/polished-cover");

    // Only 404 responses with body.pruned === true count as deleted-from-disk prunes.
    expect(isPrunedChartError(new ApiError(404, "Gone", { pruned: true }))).toBe(true);
    expect(isPrunedChartError(new ApiError(404, "Chart not found.", {}))).toBe(false);
    expect(isPrunedChartError(new ApiError(500, "Oops", { pruned: true }))).toBe(false);
    expect(isPrunedChartError(new Error("boom"))).toBe(false);
  });

  it("blocks concurrent native file/folder dialogs via single-flight guard", async () => {
    setApiToken("tok-dlg");
    let resolveFirst!: (res: Response) => void;
    const firstResponse = new Promise<Response>((resolve) => {
      resolveFirst = resolve;
    });
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockReturnValueOnce(firstResponse);
    try {
      expect(isNativeDialogOpen()).toBe(false);
      const firstCall = pickFolderNative("Save Chart To Folder");
      expect(isNativeDialogOpen()).toBe(true);

      // A second overlapping click must return null immediately without spawning a 2nd request.
      const secondCall = await pickAudioFileNative();
      expect(secondCall).toBeNull();
      expect(fetchSpy).toHaveBeenCalledTimes(1);

      resolveFirst(
        new Response(JSON.stringify({ path: "/songs/Pack" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
      expect(await firstCall).toBe("/songs/Pack");
      expect(isNativeDialogOpen()).toBe(false);
    } finally {
      setApiToken(null);
      vi.restoreAllMocks();
    }
  });

  it("renders Online mode, Offline engine setup gating, and ModelsView online-only states", () => {
    expect(
      formatHardwareLabel({
        device_type: "online",
        device_name: "Online only",
      }),
    ).toBe("Online · stepcov.net");

    const onlineOnlyModels = {
      hardware: {
        device_type: "online" as const,
        device_name: "Online only",
        cuda_available: false,
        mps_available: false,
        force_cpu: false,
        torch_version: "",
        nvidia_gpu_name: "NVIDIA GeForce RTX 4070",
        offline_engine_installed: false,
        can_install_offline_engine: true,
        can_install_cuda: false,
        can_switch_to_cpu: false,
      },
      session: {
        loaded: false,
        warm_preset: null,
        device: null,
        vram_mb: null,
        vram_total_mb: null,
      },
      disk: {
        app_root: "/tmp/app",
        presets_bytes: 0,
        encoders_bytes: 0,
        models_bytes: 0,
        cache_bytes: 0,
      },
      mirror_url: "https://mirror.example",
      fallback_models_ready: false,
      presets: [
        {
          key: "fast" as const,
          label: "Fast",
          available: true,
          ready: false,
          ready_file_count: 0,
          version: "v1",
          description: "",
          mirror_available: true,
          file_count: 3,
          total_bytes: 0,
          sha_verified: false,
        },
        {
          key: "champion" as const,
          label: "Best",
          available: true,
          ready: false,
          ready_file_count: 0,
          version: "v1",
          description: "",
          mirror_available: true,
          file_count: 18,
          total_bytes: 0,
          sha_verified: false,
        },
      ],
    };

    const longTrack = {
      audio_path: "/songs/marathon.mp3",
      filename: "marathon.mp3",
      title: "Marathon Mix",
      artist: "DJ Test",
      subtitle: "",
      genre: "",
      duration_sec: 420,
      sample_rate: 44100,
      channels: 2,
      format: "mp3",
      audio_media_id: "m-long",
      audio_url: "/api/media/m-long",
      cover_media_id: null,
      cover_url: "",
    };

    const studioOnlineHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: {
          ...DEFAULT_PREFS,
          settings: { ...DEFAULT_SETTINGS, run_mode: "online" },
        },
        models: onlineOnlyModels,
        track: longTrack,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(studioOnlineHtml).toContain("Online");
    expect(studioOnlineHtml).toContain("Offline");
    expect(studioOnlineHtml).toContain("Difficulties");
    expect(studioOnlineHtml).toContain("All 5 difficulties");
    expect(studioOnlineHtml).toContain("Tracks over 6 minutes require Offline mode.");
    expect(studioOnlineHtml).toContain("Switch to Offline");
    expect(studioOnlineHtml).not.toContain(">All</button>");

    const studioOnlineSubsetHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: {
          ...DEFAULT_PREFS,
          settings: {
            ...DEFAULT_SETTINGS,
            run_mode: "online",
            difficulties: ["Hard"],
          },
        },
        models: onlineOnlyModels,
        track: longTrack,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(studioOnlineSubsetHtml).toContain("1 difficulty");
    expect(studioOnlineSubsetHtml).toContain(">All</button>");
    expect(studioOnlineSubsetHtml).toMatch(/aria-pressed="true"[^>]*>[^<]*<span[^>]*><\/span><span>Hard<\/span>/);
    expect(studioOnlineSubsetHtml).toMatch(/aria-pressed="false"[^>]*>[^<]*<span[^>]*><\/span><span>Easy<\/span>/);

    const studioOfflineSetupHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: {
          ...DEFAULT_PREFS,
          settings: { ...DEFAULT_SETTINGS, run_mode: "offline" },
        },
        models: onlineOnlyModels,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onInstallOfflineEngine: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(studioOfflineSetupHtml).toContain("Download for Offline Run");
    expect(studioOfflineSetupHtml).toContain("Install Offline Engine");
    expect(studioOfflineSetupHtml).toContain("RTX 4070");

    const emptyQueue = {
      status: "idle" as const,
      pack_name: "Pack",
      output_dir: "/songs",
      total: 0,
      completed: 0,
      failed: 0,
      current_item_id: null,
      items: [],
    };
    const queueMissingEngineHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: emptyQueue,
        packName: "Pack",
        outputDir: "/songs",
        runMode: "online",
        offlineEngineInstalled: false,
        onEnableOfflineMode: () => {},
        onPackNameChange: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onAddFiles: () => {},
        onAddFolder: () => {},
        onStart: () => {},
        onPause: () => {},
        onResume: () => {},
        onCancel: () => {},
        onRetryItem: () => {},
        onRemoveItem: () => {},
        onClear: () => {},
        onOpenChart: () => {},
        onDropPaths: () => {},
      }),
    );
    expect(queueMissingEngineHtml).toContain(
      "Batch packs require the Offline AI engine",
    );

    const queueOnlineModeHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: emptyQueue,
        packName: "Pack",
        outputDir: "/songs",
        runMode: "online",
        offlineEngineInstalled: true,
        onEnableOfflineMode: () => {},
        onPackNameChange: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onAddFiles: () => {},
        onAddFolder: () => {},
        onStart: () => {},
        onPause: () => {},
        onResume: () => {},
        onCancel: () => {},
        onRetryItem: () => {},
        onRemoveItem: () => {},
        onClear: () => {},
        onOpenChart: () => {},
        onDropPaths: () => {},
      }),
    );
    expect(queueOnlineModeHtml).toContain("Batch Queue runs in Offline mode");

    const modelsOnlineOnlyHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: onlineOnlyModels,
        settings: { ...DEFAULT_SETTINGS, run_mode: "online" },
        download: null,
        busy: false,
        onImportFolder: () => {},
        onDownloadPreset: () => {},
        onInstallOfflineEngine: () => {},
        onRemovePreset: () => {},
        onPickCustomOnset: () => {},
        onClearCustomOnset: () => {},
        onPickCustomArrow: () => {},
        onClearCustomArrow: () => {},
        onClearCache: () => {},
      }),
    );
    expect(modelsOnlineOnlyHtml).toContain("Offline AI Engine");
    expect(modelsOnlineOnlyHtml).toContain("Online Only");
    expect(modelsOnlineOnlyHtml).toContain("Install Engine + Fast");
    expect(modelsOnlineOnlyHtml).toContain("Install Engine + Best");

    const hwOnlineHtml = renderToStaticMarkup(
      createElement(HardwareMenu, {
        open: true,
        models: onlineOnlyModels,
        settings: { ...DEFAULT_SETTINGS, run_mode: "online" },
        acceleration: null,
        busy: false,
        onToggle: () => {},
        onClose: () => {},
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
        onOpenModels: () => {},
      }),
    );
    expect(hwOnlineHtml).toContain("Online");
    expect(hwOnlineHtml).toContain("stepcov.net");
    expect(hwOnlineHtml).toContain("Download for Offline Use");

    const verifyHtml = renderToStaticMarkup(
      createElement(OnlineVerifyModal, {
        open: true,
        cloudApiUrl: "https://stepcov.net",
        requestId: "req-1",
        onToken: () => {},
        onError: () => {},
        onCancel: () => {},
      }),
    );
    expect(verifyHtml).toMatch(/<h2\b[^>]*id="[^"]+"[^>]*>Security check<\/h2>/);
    expect(verifyHtml).toContain('aria-hidden="true"');
    expect(verifyHtml).toMatch(/\binert(?:="")?(?=[\s>])/);
    expect(verifyHtml).toMatch(/<button\b[^>]*tabIndex="-1"[^>]*>Cancel<\/button>/i);
    expect(verifyHtml).toMatch(/<iframe\b[^>]*tabIndex="-1"[^>]*>/i);
    expect(verifyHtml).not.toContain('role="dialog"');
    expect(verifyHtml).not.toContain("aria-labelledby=");
    expect(verifyHtml).not.toMatch(/online generation/i);
    expect(verifyHtml).not.toContain("Online Verification");

    const dualVerifyHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(OnlineVerifyModal, {
          open: true,
          cloudApiUrl: "https://stepcov.net",
          requestId: "req-1",
          onToken: () => {},
          onError: () => {},
          onCancel: () => {},
        }),
        createElement(OnlineVerifyModal, {
          open: true,
          cloudApiUrl: "https://stepcov.net",
          requestId: "req-2",
          onToken: () => {},
          onError: () => {},
          onCancel: () => {},
        }),
      ),
    );
    const dualVerifyIds = Array.from(
      dualVerifyHtml.matchAll(/<h2\b[^>]*id="([^"]+)"[^>]*>Security check<\/h2>/g),
      (m) => m[1],
    );
    expect(dualVerifyIds).toHaveLength(2);
    expect(new Set(dualVerifyIds).size).toBe(2);
  });

  it("renders QueueView action bar states, ModelsView clamped storage bar, and StudioView Idle/Recent craft accurately", () => {
    const queueHandlers = {
      onEnableOfflineMode: () => {},
      onPackNameChange: () => {},
      onPickOutputDir: () => {},
      onOutputDirChange: () => {},
      onAddFiles: () => {},
      onAddFolder: () => {},
      onStart: () => {},
      onPause: () => {},
      onResume: () => {},
      onCancel: () => {},
      onRetryItem: () => {},
      onRemoveItem: () => {},
      onClear: () => {},
      onOpenChart: () => {},
      onDropPaths: () => {},
    };
    const queuedItem = {
      id: "q1",
      audio_path: "/tmp/a.mp3",
      filename: "a.mp3",
      title: "Track A",
      status: "queued" as const,
      progress: 0,
      stage: null,
      message: "",
      error: null,
      chart_id: null,
      chart: null,
    };

    // 1. Empty Queue hides header Add buttons (zero duplication with empty drop well)
    const emptyQueueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "",
          items: [],
        },
        packName: "Pack",
        outputDir: "",
        ...queueHandlers,
      }),
    );
    expect(emptyQueueHtml.match(/\+ Add Files/g)).toHaveLength(1);
    expect(emptyQueueHtml.match(/\+ Add Folder/g)).toHaveLength(1);
    expect(emptyQueueHtml).toContain("Add audio files or a folder to build a pack");
    expect(emptyQueueHtml).not.toContain(">Required<");
    expect(emptyQueueHtml).not.toContain("border-[#F59E0B]/45");
    expect(emptyQueueHtml).not.toContain("<footer");
    expect(emptyQueueHtml).toContain('role="tabpanel"');
    expect(emptyQueueHtml).toContain('id="workspace-panel-queue"');
    expect(emptyQueueHtml).toContain('role="region" aria-label="Batch actions"');
    expect(emptyQueueHtml).toContain('role="status" aria-live="polite"');

    // 2. Queued + offlineBlocked (Online mode) NEVER shows contradictory green "ready"
    const queuedOnlineHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [queuedItem],
        },
        packName: "Pack",
        outputDir: "/songs",
        runMode: "online",
        offlineEngineInstalled: true,
        ...queueHandlers,
      }),
    );
    expect(queuedOnlineHtml).toContain("Switch to Offline mode to start");
    expect(queuedOnlineHtml).not.toContain("1 track ready");
    expect(queuedOnlineHtml).toMatch(/disabled=""[^>]*>Start Batch</);
    const queuedOnlineNoDirHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "",
          items: [queuedItem],
        },
        packName: "Pack",
        outputDir: "",
        runMode: "online",
        offlineEngineInstalled: true,
        ...queueHandlers,
      }),
    );
    expect(queuedOnlineNoDirHtml).not.toContain(">Required<");
    expect(queuedOnlineNoDirHtml).not.toContain("border-[#F59E0B]/45");

    // 3. Queued + missing outputDir prompts output folder; with outputDir shows "1 track ready"
    const queuedNoDirHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "",
          items: [queuedItem],
        },
        packName: "Pack",
        outputDir: "",
        ...queueHandlers,
      }),
    );
    expect(queuedNoDirHtml).toContain("Choose an output folder to start");
    expect(queuedNoDirHtml).toContain(">Required<");
    expect(queuedNoDirHtml).toContain("border-[#F59E0B]/45");

    const queuedReadyHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [queuedItem],
        },
        packName: "Pack",
        outputDir: "/songs",
        ...queueHandlers,
      }),
    );
    expect(queuedReadyHtml).toContain("1 track ready");

    // 4. Paused & finished (done + error + cancelled) states report exact counts
    const pausedHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "paused",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [
            { ...queuedItem, id: "q-done", status: "done", progress: 1 },
            queuedItem,
          ],
        },
        packName: "Pack",
        outputDir: "/songs",
        ...queueHandlers,
      }),
    );
    expect(pausedHtml).toContain("Paused (1 of 2 done)");
    const pausedNoDirHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "paused",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [
            { ...queuedItem, id: "q-done", status: "done", progress: 1 },
            queuedItem,
          ],
        },
        packName: "Pack",
        outputDir: "",
        ...queueHandlers,
      }),
    );
    expect(pausedNoDirHtml).not.toContain(">Required<");
    expect(pausedNoDirHtml).not.toContain("aria-describedby=");
    expect(pausedNoDirHtml).not.toContain("aria-invalid=");
    const pausedDirFor =
      pausedNoDirHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Output Folder<\/label>/)?.[1] ?? "";
    expect(pausedDirFor, "Paused QueueView missing Output Folder label for attribute").toBeTruthy();
    const escPausedDirFor = pausedDirFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(pausedNoDirHtml.match(new RegExp(`\\sid="${escPausedDirFor}"`, "g"))).toHaveLength(1);
    expect(pausedNoDirHtml).toMatch(
      new RegExp(`<input\\b[^>]*id="${escPausedDirFor}"[^>]*border-white\\/\\[0\\.12\\]`),
    );

    // Output-required state wires useId() outputDirId + aria-describedby + aria-invalid to unique Required hint;
    // running items expose aria-valuetext + atomic status live region
    const reqDirHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "",
          items: [queuedItem],
        },
        packName: "Pack",
        outputDir: "",
        ...queueHandlers,
      }),
    );
    expect(reqDirHtml).not.toContain('id="queue-output-dir"');
    expect(reqDirHtml).not.toContain('aria-label="Batch output folder"');
    expect(reqDirHtml).toContain('<h1 class="sr-only">Batch Queue</h1>');
    expect(reqDirHtml).toMatch(/<button\b[^>]*aria-label="Browse output folder"[^>]*>Browse<\/button>/);
    expect(reqDirHtml).toMatch(/<button\b[^>]*aria-label="Clear track queue"[^>]*>Clear<\/button>/);
    const queueSectionIds = Array.from(
      reqDirHtml.matchAll(/<section\b[^>]*aria-labelledby="([^"]+)"[^>]*>/g),
      (m) => m[1],
    );
    expect(queueSectionIds).toHaveLength(2);
    expect(new Set(queueSectionIds).size).toBe(2);
    for (const [secId, headingText] of [
      [queueSectionIds[0], "Pack destination"],
      [queueSectionIds[1], "Track Queue"],
    ] as const) {
      const escSecId = secId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      expect(reqDirHtml.match(new RegExp(`\\sid="${escSecId}"`, "g"))).toHaveLength(1);
      expect(reqDirHtml).toMatch(new RegExp(`<h2\\b[^>]*id="${escSecId}"[^>]*>${headingText}</h2>`));
    }
    const reqDirFor =
      reqDirHtml.match(/<label\b[^>]*for="([^"]+)"[^>]*>Output Folder<\/label>/)?.[1] ?? "";
    expect(reqDirFor, "Required QueueView missing Output Folder label for attribute").toBeTruthy();
    const escReqDirFor = reqDirFor.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(reqDirHtml.match(new RegExp(`\\sid="${escReqDirFor}"`, "g"))).toHaveLength(1);
    const queueDirInputTag =
      reqDirHtml.match(new RegExp(`<input\\b[^>]*id="${escReqDirFor}"[^>]*>`))?.[0] ?? "";
    const reqHintId = queueDirInputTag.match(/aria-describedby="([^"]+)"/)?.[1];
    expect(reqHintId, "Required QueueView output input missing aria-describedby").toBeTruthy();
    expect(queueDirInputTag).toContain('aria-invalid="true"');
    const escReqHintId = reqHintId!.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(reqDirHtml.match(new RegExp(`\\sid="${escReqHintId}"`, "g"))).toHaveLength(1);
    expect(reqDirHtml).toMatch(new RegExp(`<span\\b[^>]*id="${escReqHintId}"[^>]*>Required</span>`));

    const dualReqDirHtml = renderToStaticMarkup(
      createElement(
        Fragment,
        null,
        createElement(QueueView, {
          queue: { status: "idle", pack_name: "P1", output_dir: "", items: [queuedItem] },
          packName: "P1",
          outputDir: "",
          ...queueHandlers,
        }),
        createElement(QueueView, {
          queue: { status: "idle", pack_name: "P2", output_dir: "", items: [queuedItem] },
          packName: "P2",
          outputDir: "",
          ...queueHandlers,
        }),
      ),
    );
    const dualReqIds = Array.from(
      dualReqDirHtml.matchAll(/aria-describedby="([^"]+)"/g),
      (m) => m[1],
    );
    expect(dualReqIds).toHaveLength(2);
    expect(new Set(dualReqIds).size).toBe(2);
    const dualOutputDirIds = Array.from(
      dualReqDirHtml.matchAll(/<label\b[^>]*for="([^"]+)"[^>]*>Output Folder<\/label>/g),
      (m) => m[1],
    );
    expect(dualOutputDirIds).toHaveLength(2);
    expect(new Set(dualOutputDirIds).size).toBe(2);
    const dualSectionHeadingIds = Array.from(
      dualReqDirHtml.matchAll(/<section\b[^>]*aria-labelledby="([^"]+)"[^>]*>/g),
      (m) => m[1],
    );
    expect(dualSectionHeadingIds).toHaveLength(4);
    expect(new Set(dualSectionHeadingIds).size).toBe(4);

    const runningQueueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "running",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [
            {
              ...queuedItem,
              status: "running",
              progress: 0.42,
              message: "Analyzing beats…",
            },
          ],
        },
        packName: "Pack",
        outputDir: "/songs",
        ...queueHandlers,
      }),
    );
    const itemProgBar =
      runningQueueHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(itemProgBar).toContain('aria-valuenow="42"');
    expect(itemProgBar).toContain('aria-valuetext="42%"');
    expect(runningQueueHtml).toMatch(
      /<div\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>Analyzing beats…<\/div>/,
    );
    expect(runningQueueHtml).toMatch(
      /<div\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>[^<]*<span[^>]*>.*?Processing 0 of 1 track…/,
    );

    // QueueView clamps NaN, negative, and >1 progress values cleanly into [0, 100]
    const clampedQueueHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "running",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [
            { ...queuedItem, id: "q-nan", title: "NaN Track", status: "running", progress: Number.NaN },
            { ...queuedItem, id: "q-neg", title: "Neg Track", status: "running", progress: -0.4 },
            { ...queuedItem, id: "q-over", title: "Over Track", status: "running", progress: 1.8 },
          ],
        },
        packName: "Pack",
        outputDir: "/songs",
        ...queueHandlers,
      }),
    );
    const clampedQueueBars = Array.from(
      clampedQueueHtml.matchAll(/<div\b[^>]*role="progressbar"[^>]*>/g),
      (m) => m[0],
    );
    expect(clampedQueueBars).toHaveLength(3);
    expect(clampedQueueBars[0]).toContain('aria-valuenow="0"');
    expect(clampedQueueBars[0]).toContain('aria-valuetext="0%"');
    expect(clampedQueueBars[1]).toContain('aria-valuenow="0"');
    expect(clampedQueueBars[1]).toContain('aria-valuetext="0%"');
    expect(clampedQueueBars[2]).toContain('aria-valuenow="100"');
    expect(clampedQueueBars[2]).toContain('aria-valuetext="100%"');

    const finishedHtml = renderToStaticMarkup(
      createElement(QueueView, {
        queue: {
          status: "idle",
          pack_name: "Pack",
          output_dir: "/songs",
          items: [
            { ...queuedItem, id: "q1", status: "done", progress: 1 },
            { ...queuedItem, id: "q2", status: "error", error: "Decode failed" },
            { ...queuedItem, id: "q3", status: "cancelled" },
          ],
        },
        packName: "Pack",
        outputDir: "/songs",
        ...queueHandlers,
      }),
    );
    expect(finishedHtml).toContain("1 of 3 completed, 1 failed, 1 cancelled");

    // 5. ModelsView storage proportion bar handles 0 bytes, external-only, malformed negative/NaN, and mixed local+external
    const modelsHandlers = {
      settings: DEFAULT_SETTINGS,
      download: null,
      busy: false,
      onImportFolder: () => {},
      onDownloadPreset: () => {},
      onRemovePreset: () => {},
      onPickCustomOnset: () => {},
      onClearCustomOnset: () => {},
      onPickCustomArrow: () => {},
      onClearCustomArrow: () => {},
      onClearCache: () => {},
    };
    const baseOverview = {
      hardware: {
        device_type: "cpu" as const,
        device_name: "CPU",
        cuda_available: false,
        mps_available: false,
        torch_version: "2.10.0",
        force_cpu: false,
        nvidia_gpu_name: null,
        offline_engine_installed: true,
        can_install_offline_engine: false,
      },
      session: {
        warm_preset: null,
        vram_mb: null,
        vram_total_mb: null,
        loaded: false,
      },
      mirror_url: null,
      presets: [],
    };
    const emptyModelsHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        models: {
          ...baseOverview,
          disk: { app_root: "/app", models_bytes: -50, cache_bytes: Number.NaN },
        },
      }),
    );
    expect(emptyModelsHtml).not.toContain('data-storage-bar="true"');
    expect(emptyModelsHtml).not.toContain("NaN%");

    const externalPlusEncodersHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        models: {
          ...baseOverview,
          disk: {
            app_root: "/app",
            models_bytes: 500_000_000,
            presets_bytes: 0,
            external_presets_bytes: 900_000_000,
            encoders_bytes: 500_000_000,
            cache_bytes: 500_000_000,
          },
        },
      }),
    );
    expect(externalPlusEncodersHtml).toContain('data-storage-bar="true"');
    expect(externalPlusEncodersHtml).toContain("Local app folder");
    expect(externalPlusEncodersHtml).not.toContain("bg-[#38BDF8]");
    expect(externalPlusEncodersHtml).toContain("bg-[#10B981]");
    expect(externalPlusEncodersHtml).not.toContain("disabled:pointer-events-none");

    // ModelsView active install + active download expose backend/preset-scoped aria-busy, clamped aria-valuetext, atomic status, and disabled:cursor-not-allowed
    const modelsGenericBusyHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        busy: true,
        onInstallOfflineEngine: () => {},
        models: {
          ...baseOverview,
          hardware: {
            ...baseOverview.hardware,
            nvidia_gpu_name: "NVIDIA GeForce RTX 4070",
            offline_engine_installed: false,
            can_install_offline_engine: true,
          },
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          presets: [
            {
              key: "fast",
              label: "Fast",
              description: "Fast",
              version: "v1",
              ready: false,
              available: true,
              file_count: 1,
              total_bytes: 100,
              sha_verified: false,
              mirror_available: true,
            },
          ],
        },
      }),
    );
    // Generic busy disables controls but never sets aria-busy when no install/download is running
    expect(modelsGenericBusyHtml).not.toContain("aria-busy=");

    const modelsAccelRunningHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        onInstallOfflineEngine: () => {},
        acceleration: {
          op_id: "acc-1",
          backend: "offline_cpu",
          status: "running",
          progress: 0.55,
          message: "Installing offline engine…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        models: {
          ...baseOverview,
          hardware: {
            ...baseOverview.hardware,
            nvidia_gpu_name: "NVIDIA GeForce RTX 4070",
            offline_engine_installed: false,
            can_install_offline_engine: true,
          },
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          presets: [
            {
              key: "fast",
              label: "Fast",
              description: "Fast",
              version: "v1",
              ready: false,
              available: true,
              file_count: 1,
              total_bytes: 100,
              sha_verified: false,
              mirror_available: true,
            },
          ],
        },
      }),
    );
    const accelEngineBar =
      modelsAccelRunningHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(accelEngineBar).toContain('aria-label="Offline engine setup progress"');
    expect(accelEngineBar).toContain('aria-valuenow="55"');
    expect(accelEngineBar).toContain('aria-valuetext="55%"');
    expect(modelsAccelRunningHtml).toMatch(
      /<div\b(?=[^>]*\brole="status")(?=[^>]*\baria-live="polite")(?=[^>]*\baria-atomic="true")[^>]*>Installing offline engine…<\/div>/,
    );
    const cpuInstallBtn =
      modelsAccelRunningHtml.match(
        /<button\b[^>]*>Installing Offline Engine…<\/button>/,
      )?.[0] ?? "";
    expect(cpuInstallBtn).toContain('disabled=""');
    expect(cpuInstallBtn).toContain('aria-busy="true"');
    expect(cpuInstallBtn).toContain("disabled:cursor-not-allowed");
    const gpuInstallBtn =
      modelsAccelRunningHtml.match(
        /<button\b[^>]*>Install with NVIDIA GPU \(GeForce RTX 4070\)<\/button>/,
      )?.[0] ?? "";
    expect(gpuInstallBtn).toContain('disabled=""');
    expect(gpuInstallBtn).not.toContain("aria-busy=");
    expect(gpuInstallBtn).toContain("disabled:cursor-not-allowed");
    const fastInstallEngineBtn =
      modelsAccelRunningHtml.match(/<button\b[^>]*>Installing Engine…<\/button>/)?.[0] ?? "";
    expect(fastInstallEngineBtn).toContain('disabled=""');
    expect(fastInstallEngineBtn).not.toContain("aria-busy=");
    expect(fastInstallEngineBtn).toContain('aria-label="Installing Engine… Fast"');

    const modelsCudaAccelHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        onInstallOfflineEngine: () => {},
        acceleration: {
          op_id: "acc-2",
          backend: "offline_cuda",
          status: "running",
          progress: 1.5,
          message: "Installing CUDA engine…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        models: {
          ...baseOverview,
          hardware: {
            ...baseOverview.hardware,
            nvidia_gpu_name: "NVIDIA GeForce RTX 4070",
            offline_engine_installed: false,
            can_install_offline_engine: true,
          },
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
        },
      }),
    );
    const cudaBar =
      modelsCudaAccelHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(cudaBar).toContain('aria-valuenow="100"');
    expect(cudaBar).toContain('aria-valuetext="100%"');
    const cpuIdleDuringCudaBtn =
      modelsCudaAccelHtml.match(
        /<button\b[^>]*>Install Offline Engine \(CPU\)<\/button>/,
      )?.[0] ?? "";
    expect(cpuIdleDuringCudaBtn).toContain('disabled=""');
    expect(cpuIdleDuringCudaBtn).not.toContain("aria-busy=");
    const gpuActiveDuringCudaBtn =
      modelsCudaAccelHtml.match(
        /<button\b[^>]*>Installing GPU Engine…<\/button>/,
      )?.[0] ?? "";
    expect(gpuActiveDuringCudaBtn).toContain('disabled=""');
    expect(gpuActiveDuringCudaBtn).toContain('aria-busy="true"');

    const modelsDownloadingHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        download: {
          download_id: "dl-1",
          preset: "fast",
          status: "running",
          progress: 0.72,
          bytes_done: 72,
          total_bytes: 100,
          current_file: "model.pt",
          message: "Downloading model.pt…",
          error: null,
        },
        models: {
          ...baseOverview,
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          presets: [
            {
              key: "fast",
              label: "Fast",
              description: "Fast",
              version: "v1",
              ready: false,
              available: true,
              file_count: 1,
              total_bytes: 100,
              sha_verified: false,
              mirror_available: true,
            },
            {
              key: "champion",
              label: "Best",
              description: "Best",
              version: "v1",
              ready: false,
              available: true,
              file_count: 1,
              total_bytes: 200,
              sha_verified: false,
              mirror_available: true,
            },
          ],
        },
      }),
    );
    const dlBar =
      modelsDownloadingHtml.match(/<div\b[^>]*role="progressbar"[^>]*>/)?.[0] ?? "";
    expect(dlBar).toContain('aria-label="Fast download progress"');
    expect(dlBar).toContain('aria-valuenow="72"');
    expect(dlBar).toContain('aria-valuetext="72%"');
    const dlStatusTag =
      modelsDownloadingHtml.match(/<div\b[^>]*role="status"[^>]*>/)?.[0] ?? "";
    expect(dlStatusTag).toContain('aria-live="polite"');
    expect(dlStatusTag).toContain('aria-atomic="true"');
    expect(dlStatusTag).not.toContain("aria-busy=");
    const dlBtn =
      modelsDownloadingHtml.match(/<button\b[^>]*>Downloading…<\/button>/)?.[0] ?? "";
    expect(dlBtn).toContain('disabled=""');
    expect(dlBtn).toContain('aria-busy="true"');
    expect(dlBtn).toContain('aria-label="Downloading… Fast"');
    expect(dlBtn).toContain("disabled:cursor-not-allowed");
    const otherPresetBtn =
      modelsDownloadingHtml.match(/<button\b[^>]*>Download<\/button>/)?.[0] ?? "";
    expect(otherPresetBtn).not.toContain("aria-busy=");
    expect(otherPresetBtn).toContain('aria-label="Download Best"');
    // Wave 57A: semantic headings (h1 -> h2 -> h3), named landmarks, and WCAG 2.5.3 disambiguating aria-labels
    expect(modelsDownloadingHtml).toMatch(/<h1\b[^>]*class="sr-only"[^>]*>Models<\/h1>/);
    for (const heading of ["Offline AI Engine", "Presets", "Custom Models"]) {
      const m = modelsDownloadingHtml.match(
        new RegExp(`<h2\\b[^>]*id="([^"]+)"[^>]*>${heading}</h2>`),
      );
      expect(m, `Missing <h2 id="..."> for ${heading}`).not.toBeNull();
      expect(modelsDownloadingHtml).toContain(`aria-labelledby="${m![1]}"`);
    }
    expect(modelsDownloadingHtml).toMatch(/<h3\b[^>]*>Fast<\/h3>/);
    expect(modelsDownloadingHtml).toMatch(/<h3\b[^>]*>Best<\/h3>/);
    expect(modelsDownloadingHtml).toContain('aria-label="Storage footprint"');
    expect(modelsDownloadingHtml).toContain('aria-label="Browse custom onset model"');
    expect(modelsDownloadingHtml).toContain('aria-label="Browse custom arrow model"');

    // Non-finite/negative progress in ModelsView clamps cleanly to 0%
    const modelsNanProgHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        ...modelsHandlers,
        acceleration: {
          op_id: "acc-nan",
          backend: "offline_cpu",
          status: "running",
          progress: Number.NaN,
          message: "Preparing…",
          error: null,
          restart_required: false,
          relaunching: false,
        },
        download: {
          download_id: "dl-neg",
          preset: "fast",
          status: "running",
          progress: -0.25,
          bytes_done: 0,
          total_bytes: 100,
          current_file: "model.pt",
          message: "Starting…",
          error: null,
        },
        models: {
          ...baseOverview,
          disk: { app_root: "/app", models_bytes: 0, cache_bytes: 0 },
          presets: [
            {
              key: "fast",
              label: "Fast",
              description: "Fast",
              version: "v1",
              ready: false,
              available: true,
              file_count: 1,
              total_bytes: 100,
              sha_verified: false,
              mirror_available: true,
            },
          ],
        },
      }),
    );
    const nanBars = Array.from(
      modelsNanProgHtml.matchAll(/<div\b[^>]*role="progressbar"[^>]*>/g),
      (m) => m[0],
    );
    expect(nanBars).toHaveLength(2);
    for (const bar of nanBars) {
      expect(bar).toContain('aria-valuenow="0"');
      expect(bar).toContain('aria-valuetext="0%"');
    }

    // 6. StudioView Idle shows single Choose File (no sidebar duplicate) + adaptive Recent grid with levelCount
    const recentChart = {
      id: "r1",
      title: "Synth Track",
      artist: "Artist",
      subtitle: "",
      bpm: 128,
      offset_sec: 0,
      audio_path: "/tmp/synth.mp3",
      sm_path: "/tmp/synth.sm",
      output_dir: "/tmp",
      song_dir: "/tmp/synth",
      preset: "fast",
      saved: false,
      created_at: "2027-01-01T00:00:00Z",
      sm_text: "",
      audio_url: "/api/media/a",
      cover_url: null,
      banner_url: null,
      bg_url: null,
      playability_errors: 0,
      difficulties: [
        { name: "Beginner" as const, meter: 2, steps: 100, taps: 98, jumps: 0, holds: 2, rolls: 0, peak_nps: 2, radar: { stream: 0.2, voltage: 0.2, air: 0, freeze: 0.1, chaos: 0 }, validity_errors: 0 },
        { name: "Hard" as const, meter: 8, steps: 320, taps: 301, jumps: 10, holds: 8, rolls: 1, peak_nps: 6, radar: { stream: 0.6, voltage: 0.5, air: 0.2, freeze: 0.2, chaos: 0.1 }, validity_errors: 0 },
      ],
    };
    const idleStudioHtml = renderToStaticMarkup(
      createElement(StudioView, {
        prefs: DEFAULT_PREFS,
        models: null,
        track: null,
        outputDir: "",
        bpmOverride: null,
        recent: [recentChart],
        activeChart: null,
        activeJob: null,
        polishBusy: false,
        onPickTrack: () => {},
        onDropTrackFile: () => {},
        onPickOutputDir: () => {},
        onOutputDirChange: () => {},
        onBpmOverrideChange: () => {},
        onUpdatePrefs: () => {},
        onUpdateSettings: () => {},
        onStartGenerate: () => {},
        onCancelJob: () => {},
        onOpenRecent: () => {},
        onPolish: async () => {},
        onSaveChart: () => {},
        onOpenFolder: () => {},
        onExportZip: () => {},
        onRegenerateChart: () => {},
        onNavigate: () => {},
        onToast: () => {},
      }),
    );
    expect(idleStudioHtml.match(/Choose File/g)).toHaveLength(1);
    expect(idleStudioHtml).toContain("No track selected");
    expect(idleStudioHtml).toContain("2 levels");
    expect(idleStudioHtml).toContain("max-w-md");
  });

  it("restoreFocusIfSafe restores focus safely and skips inert, disabled, hidden, or externally-focused targets", () => {
    const origDocument = globalThis.document;
    const makeEl = (opts: {
      isConnected?: boolean;
      inert?: boolean;
      disabledAttr?: boolean;
      disabledMatches?: boolean;
      ariaDisabled?: string | null;
      rectCount?: number;
    } = {}) => {
      const focusCalls: Array<FocusOptions | undefined> = [];
      const el = {
        isConnected: opts.isConnected ?? true,
        closest: (sel: string) => (sel === "[inert]" && opts.inert ? el : null),
        hasAttribute: (name: string) => name === "disabled" && Boolean(opts.disabledAttr),
        matches: (sel: string) => sel === ":disabled" && Boolean(opts.disabledMatches),
        getAttribute: (name: string) => (name === "aria-disabled" ? (opts.ariaDisabled ?? null) : null),
        getClientRects: () => ({ length: opts.rectCount ?? 1 }),
        focus: (arg?: FocusOptions) => {
          focusCalls.push(arg);
        },
        contains: (node: unknown) => node === el,
      };
      return { el: el as unknown as HTMLElement, focusCalls };
    };

    try {
      const bodyObj = {};
      const docElObj = {};
      const boundary = makeEl();
      const externalEl = {};
      const fakeDoc: { activeElement: unknown; body: unknown; documentElement: unknown } = {
        activeElement: bodyObj,
        body: bodyObj,
        documentElement: docElObj,
      };
      Object.defineProperty(globalThis, "document", { value: fakeDoc, configurable: true });

      // Restores with preventScroll when focus is lost on body or inside boundary
      const good = makeEl();
      restoreFocusIfSafe(good.el, boundary.el);
      expect(good.focusCalls).toEqual([{ preventScroll: true }]);

      fakeDoc.activeElement = boundary.el;
      restoreFocusIfSafe(good.el, boundary.el);
      expect(good.focusCalls).toHaveLength(2);

      // Skips disconnected, inert, disabled, aria-disabled, and hidden (0 rects) targets
      for (const bad of [
        makeEl({ isConnected: false }),
        makeEl({ inert: true }),
        makeEl({ disabledAttr: true }),
        makeEl({ disabledMatches: true }),
        makeEl({ ariaDisabled: "true" }),
        makeEl({ rectCount: 0 }),
      ]) {
        fakeDoc.activeElement = bodyObj;
        restoreFocusIfSafe(bad.el, boundary.el);
        expect(bad.focusCalls).toHaveLength(0);
      }

      // Never steals focus when user already moved focus outside boundary
      fakeDoc.activeElement = externalEl;
      const other = makeEl();
      restoreFocusIfSafe(other.el, boundary.el);
      expect(other.focusCalls).toHaveLength(0);
    } finally {
      Object.defineProperty(globalThis, "document", { value: origDocument, configurable: true });
    }
  });
});
