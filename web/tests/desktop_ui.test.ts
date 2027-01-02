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
  computeAdjustedOffsetSec,
  formatBytes,
  formatDurationSec,
  formatHardwareLabel,
  formatOffsetMs,
  formatVramUsage,
  getAppUpdateStatus,
  getConsoleLogs,
  openExternalUrl,
  previewImageFile,
  removeInstalledModels,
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
import { HelpMenu } from "../desktop/components/HelpMenu";
import { formatLoadedPresetLabel } from "../desktop/components/ModelsView";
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
import {
  WAVEFORM_BAR_COUNT,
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

    // Sidebar mode wires a named <section aria-labelledby> landmark to <h3 id> and guards non-finite peak_nps.
    const radarSidebarHtml = renderToStaticMarkup(
      createElement(GrooveRadar, {
        sidebar: true,
        difficulty: {
          name: "Hard",
          meter: 9,
          steps: 300,
          taps: 280,
          jumps: 20,
          holds: 5,
          rolls: 1,
          peak_nps: Number.NaN,
          validity_errors: 0,
          radar: { stream: 0.5, voltage: 0.6, air: 0.3, freeze: 0.2, chaos: 0.1 },
        },
      }),
    );
    const sectionMatch = radarSidebarHtml.match(
      /<section\b[^>]*aria-labelledby="([^"]+)"[^>]*>/,
    );
    expect(sectionMatch?.[1]).toBeTruthy();
    const escapedId = sectionMatch![1].replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    expect(radarSidebarHtml).toMatch(
      new RegExp(`<h3\\b[^>]*id="${escapedId}"[^>]*>Groove Radar</h3>`),
    );
    expect(radarSidebarHtml).toContain(">0.0</span>");
    expect(radarSidebarHtml).not.toContain("NaN");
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

});
