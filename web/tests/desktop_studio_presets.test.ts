import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { HardwareMenu } from "../desktop/components/HardwareMenu";
import { ModelsView } from "../desktop/components/ModelsView";
import { QueueView } from "../desktop/components/QueueView";
import { StudioView } from "../desktop/components/StudioView";
import {
  INTERACTIVE_TARGET_SELECTOR,
  computeTooltipPlacement,
  isInteractiveTooltipTarget,
  shouldOpenTooltipOnFocus,
} from "../desktop/components/Tooltip";
import { DEFAULT_PREFS, DEFAULT_SETTINGS } from "../desktop/types";

describe("Desktop Studio presets, Models storage, Tooltip, and live progress", () => {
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

