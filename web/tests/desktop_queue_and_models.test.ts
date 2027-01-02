import { Fragment, createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelsView } from "../desktop/components/ModelsView";
import { QueueView } from "../desktop/components/QueueView";
import { StudioView } from "../desktop/components/StudioView";
import { DEFAULT_PREFS, DEFAULT_SETTINGS } from "../desktop/types";

describe("Desktop QueueView, ModelsView storage, and StudioView Idle/Recent states", () => {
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

});
