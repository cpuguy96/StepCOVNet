import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  TOKEN_HEADER,
  basename,
  buildAuthHeaders,
  canStartGeneration,
  computeAdjustedOffsetSec,
  formatBytes,
  formatDurationSec,
  formatOffsetMs,
  getAppUpdateStatus,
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
  buildRadarPolygonPoints,
  buildRadarVertex,
  clampRadarValue,
} from "../desktop/components/GrooveRadar";
import { HelpMenu } from "../desktop/components/HelpMenu";
import { ModelsView, formatLoadedPresetLabel } from "../desktop/components/ModelsView";
import { QuickPolish } from "../desktop/components/QuickPolish";
import {
  WALKTHROUGH_STEPS,
  WalkthroughOverlay,
  clampSpotlightRect,
  computePopoverPlacement,
  resolveNextWalkthroughStep,
  resolvePreviousWalkthroughStep,
} from "../desktop/components/WalkthroughOverlay";
import { QueueView } from "../desktop/components/QueueView";
import { StudioView } from "../desktop/components/StudioView";
import { computeTooltipPlacement } from "../desktop/components/Tooltip";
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
    expect(formatLoadedPresetLabel("champion||")).toBe("Studio Best");
    expect(formatLoadedPresetLabel("default||")).toBe("Fallback");
    expect(formatLoadedPresetLabel("custom|/a.pt|/b.pt")).toBe("Custom");
    expect(formatLoadedPresetLabel(null)).toBe("");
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
    expect(step0Html).toContain('role="dialog"');
    expect(step0Html).toContain("Pick a song");
    expect(step0Html).toContain("1 / 4");
    expect(step0Html).toContain(">Next<");
    expect(step0Html).toContain('aria-label="Close walkthrough"');
    expect(step0Html).not.toContain(">Back<");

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
    expect(step3EmptyHtml).not.toContain("Play, sync &amp; save");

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
    expect(step3Html).toContain("Play, sync &amp; save");
    expect(step3Html).toContain("4 / 4");
    expect(step3Html).toContain("nudge Sync -5 / +5");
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
        onCheckUpdate: () => {},
        onOpenUpdate: () => {},
      }),
    );
    expect(helpMenuHtml).toContain("Quick Tour");
    expect(helpMenuHtml).toContain("Check for Updates");
    expect(helpMenuHtml).toContain("Get v2.1.2");
    expect(helpMenuHtml).toContain("v2.1.1");
  });

  it("renders QuickPolish with a single Edit Info action, cover thumbnail, and clear tooltips", () => {
    const html = renderToStaticMarkup(
      createElement(QuickPolish, {
        chart: {
          id: "c1",
          title: "Zombie Maker",
          artist: "Demo",
          subtitle: "",
          bpm: 140,
          offset_sec: 0.015,
          preset: "fast",
          saved: false,
          sm_path: "/tmp/song.sm",
          sm_text: "",
          audio_path: "/tmp/song.ogg",
          audio_url: "/api/media/a1",
          cover_url: "/api/media/cov1",
          banner_url: "",
          bg_url: "",
          output_dir: "",
          song_dir: "/tmp/song",
          created_at: "2026-12-27T00:00:00Z",
          difficulties: [],
          playability_errors: 0,
        },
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
    expect(html).toContain("/api/media/cov1");
    expect(html).toContain("Shift arrows 5 ms later");
    expect(html).toContain("Shift arrows 5 ms earlier");
    expect(html).toContain("Save playable song folder");
    expect(html).toContain("Export a shareable .zip archive");
  });

  it("clarifies Fast vs Best quality presets and Models vs Cache storage in StudioView and ModelsView", () => {
    const modelsFixture = {
      hardware: {
        device_type: "cpu",
        device_name: "CPU",
        cuda_available: false,
        mps_available: false,
        torch_version: "2.6.0",
        force_cpu: false,
        nvidia_gpu_name: null,
        can_install_cuda: false,
        can_switch_to_cpu: false,
      },
      session: { loaded: false, warm_preset: null, device: null, vram_mb: null },
      disk: { app_root: "/tmp/app", models_bytes: 2_000_000_000, cache_bytes: 5_000_000 },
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
          label: "Studio Best",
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
    expect(studioHtml).toContain("Quick · light");
    expect(studioHtml).toContain("Ensemble · slower");
    expect(studioHtml).toContain(
      "Lighter preset for fast generation and smaller downloads.",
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
        acceleration: null,
        busy: false,
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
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
      "Lighter preset for fast generation and smaller downloads.",
    );
    expect(modelsHtml).toContain(
      "Multi-model ensemble for highest chart polish (larger download, slower).",
    );
    expect(modelsHtml).toContain("preserved when clearing cache");
    expect(modelsHtml).toContain("installer wheel cache");
    expect(modelsHtml).toContain("free GPU and RAM without deleting files");
    expect(modelsHtml).toContain("disabled:pointer-events-none");
    expect(modelsHtml).toContain("Included with Studio Best");
    expect(modelsHtml).not.toMatch(/<button[^>]*disabled[^>]*>Included with Studio Best</);
    expect(modelsHtml).toContain(">Remove<");
    expect(modelsHtml).toContain(">Remove Models<");
    expect(modelsHtml).toContain('aria-label="Clear custom onset model"');
    expect(modelsHtml).toContain('aria-label="Clear custom arrow model"');

    // External/read-only weights (removable_bytes=0, shared_only=false) must never
    // render a dead disabled Remove or Remove Models button.
    const modelsExternalHtml = renderToStaticMarkup(
      createElement(ModelsView, {
        models: {
          ...modelsFixture,
          disk: { app_root: "/tmp/app", models_bytes: 0, cache_bytes: 0 },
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
        acceleration: null,
        busy: false,
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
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
    expect(modelsExternalHtml).not.toContain(">Remove<");
    expect(modelsExternalHtml).not.toContain(">Remove Models<");
    expect(modelsExternalHtml).not.toContain(">Clear Cache<");

    // StudioView renders a clean Generate button (no Ctrl+Enter badge), keeps Quality
    // details in custom dark-glass Tooltip popovers (no redundant paragraph or raw title),
    // keeps Output tucked under Advanced (1-to-1 with the walkthrough), and swaps the
    // empty Drop audio zone for the visual chart preview during Walkthrough Step 4.
    expect(studioHtml).not.toContain("Ctrl+Enter");
    expect(studioHtml).toContain(
      'data-tooltip="Lighter preset for fast generation and smaller downloads."',
    );
    expect(studioHtml).toContain(
      'data-tooltip="Multi-model ensemble for highest chart polish (larger download, slower)."',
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
        acceleration: null,
        busy: false,
        onUnload: () => {},
        onToggleForceCpu: () => {},
        onEnableGpu: () => {},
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
