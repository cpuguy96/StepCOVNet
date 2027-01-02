import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { formatHardwareLabel } from "../desktop/api";
import { HardwareMenu } from "../desktop/components/HardwareMenu";
import { ModelsView } from "../desktop/components/ModelsView";
import { OnlineVerifyModal } from "../desktop/components/OnlineVerifyModal";
import { QueueView } from "../desktop/components/QueueView";
import { StudioView } from "../desktop/components/StudioView";
import { DEFAULT_PREFS, DEFAULT_SETTINGS } from "../desktop/types";

describe("Desktop Online mode and Offline engine setup states", () => {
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

});
