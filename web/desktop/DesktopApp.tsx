import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import {
  LazyChunkBoundary,
  createRetryableLazy,
} from "../src/lib/retryableLazy";
import {
  ApiError,
  addToQueue,
  cancelJob,
  cancelQueue,
  clearConsoleLogs,
  clearModelCache,
  clearQueue,
  clearRecentCharts,
  exportChartZip,
  formatBytes,
  getAppUpdateStatus,
  getBootstrap,
  getModelsOverview,
  hasNativeBridge,
  importModelsFolder,
  inspectTrack,
  listenForNativeFileDrops,
  openChartFromDisk,
  openExternalUrl,
  pauseQueue,
  pickAudioFileNative,
  pickAudioFilesNative,
  pickFolderNative,
  pickModelFileNative,
  polishChart,
  removeInstalledModels,
  removeQueueItem,
  removeRecentChart,
  retryQueueItem,
  revealPathNative,
  saveChartToFolder,
  savePrefs,
  saveZipDialogNative,
  setApiToken,
  startAccelerationSwitch,
  startGenerationJob,
  startModelDownload,
  startQueue,
  subscribeAccelerationEvents,
  subscribeConsoleLogEvents,
  subscribeDownloadEvents,
  subscribeJobEvents,
  subscribeQueueEvents,
  unloadModels,
} from "./api";
import { BrandMark } from "./components/BrandMark";
import { HardwareMenu } from "./components/HardwareMenu";
import { HelpMenu } from "./components/HelpMenu";
import { StudioView } from "./components/StudioView";
import { Tooltip } from "./components/Tooltip";
import type { WalkthroughStep } from "./components/WalkthroughOverlay";
import type {
  AccelerationBackend,
  AccelerationEvent,
  ActiveView,
  AppUpdateInfo,
  BootstrapPayload,
  ChartPayload,
  ConsoleLogEntry,
  DesktopPrefs,
  DesktopSettings,
  JobSnapshot,
  ModelDownloadEvent,
  ModelsOverview,
  PolishPayload,
  QualityPreset,
  QueueSnapshot,
  ToastMessage,
  TrackMetadata,
} from "./types";
import { DEFAULT_PREFS } from "./types";

const lazyConsoleLogsDrawer = createRetryableLazy(() =>
  import("./components/ConsoleLogsDrawer").then((m) => ({
    default: m.ConsoleLogsDrawer,
  })),
);
const lazyModelsView = createRetryableLazy(() =>
  import("./components/ModelsView").then((m) => ({ default: m.ModelsView })),
);
const lazyQueueView = createRetryableLazy(() =>
  import("./components/QueueView").then((m) => ({ default: m.QueueView })),
);
const lazyWalkthroughOverlay = createRetryableLazy(() =>
  import("./components/WalkthroughOverlay").then((m) => ({
    default: m.WalkthroughOverlay,
  })),
);
const lazyOnlineVerifyModal = createRetryableLazy(() =>
  import("./components/OnlineVerifyModal").then((m) => ({
    default: m.OnlineVerifyModal,
  })),
);
const ConsoleLogsDrawer = lazyConsoleLogsDrawer.Component;
const ModelsView = lazyModelsView.Component;
const QueueView = lazyQueueView.Component;
const WalkthroughOverlay = lazyWalkthroughOverlay.Component;
const OnlineVerifyModal = lazyOnlineVerifyModal.Component;

function readInlinedBootstrap(): BootstrapPayload | null {
  if (typeof window === "undefined") return null;
  const inlined = window.__STEPCOVNET_BOOTSTRAP__;
  if (!inlined || typeof inlined !== "object") return null;
  delete window.__STEPCOVNET_BOOTSTRAP__;
  if (inlined.server_token && !window.__STEPCOVNET_TOKEN__) {
    setApiToken(inlined.server_token);
  }
  return inlined;
}

const EMPTY_QUEUE: QueueSnapshot = {
  status: "idle",
  pack_name: "StepCOVNet Pack",
  output_dir: "",
  items: [],
};

export function isPrunedChartError(err: unknown): boolean {
  return err instanceof ApiError && err.status === 404 && err.body?.pruned === true;
}

export function applyRecentTrackInspection(
  inspected: TrackMetadata,
  chart: ChartPayload,
): TrackMetadata {
  return {
    ...inspected,
    title: chart.title || inspected.title,
    artist: chart.artist,
    cover_url: chart.song_dir
      ? chart.cover_url || ""
      : chart.cover_url || inspected.cover_url || "",
  };
}

export function resolvePostInspectionTrack(
  inspected: TrackMetadata,
  openedChart: ChartPayload,
  currentActiveChart: ChartPayload | null,
): TrackMetadata {
  const authoritative =
    currentActiveChart && currentActiveChart.id === openedChart.id
      ? currentActiveChart
      : openedChart;
  return applyRecentTrackInspection(inspected, authoritative);
}

export function applyPolishToTrack(
  cur: TrackMetadata | null,
  updated: ChartPayload,
  payload: PolishPayload,
): TrackMetadata | null {
  if (!cur) return cur;
  const nextCover = updated.song_dir
    ? updated.cover_url || ""
    : payload.clear_cover
      ? ""
      : payload.cover_image_path
        ? updated.cover_url || ""
        : updated.cover_url || cur.cover_url || "";
  return {
    ...cur,
    title: updated.title || cur.title,
    artist: updated.artist,
    cover_url: nextCover,
  };
}

export default function DesktopApp() {
  const initialBootRef = useRef<BootstrapPayload | null | undefined>(undefined);
  if (initialBootRef.current === undefined) {
    initialBootRef.current = readInlinedBootstrap();
  }
  const initialBoot = initialBootRef.current;
  const initialRememberedDir =
    initialBoot?.prefs?.remember_output_folder &&
    initialBoot.prefs.saved_output_dir
      ? initialBoot.prefs.saved_output_dir
      : "";
  const initialQueueState = initialBoot?.queue ?? EMPTY_QUEUE;

  const [view, setView] = useState<ActiveView>("studio");
  const [prefs, setPrefs] = useState<DesktopPrefs>(
    initialBoot?.prefs ?? DEFAULT_PREFS,
  );
  const [models, setModels] = useState<ModelsOverview | null>(
    initialBoot?.models ?? null,
  );
  const [recent, setRecent] = useState<ChartPayload[]>(
    initialBoot?.recent_charts ?? [],
  );
  const [queue, setQueue] = useState<QueueSnapshot>(initialQueueState);
  const [packName, setPackName] = useState(
    initialQueueState.pack_name || "StepCOVNet Pack",
  );

  const [track, setTrack] = useState<TrackMetadata | null>(null);
  // Output folder ALWAYS starts blank unless user explicitly opted into remember_output_folder
  const [outputDir, setOutputDir] = useState(initialRememberedDir);
  const [batchOutputDir, setBatchOutputDir] = useState(
    initialQueueState.output_dir || initialRememberedDir,
  );
  // BPM override is strictly per-song and resets when switching tracks
  const [bpmOverride, setBpmOverride] = useState<number | null>(null);
  const [activeChart, setActiveChart] = useState<ChartPayload | null>(null);
  const [activeJob, setActiveJob] = useState<JobSnapshot | null>(
    initialBoot?.active_job && initialBoot.active_job.status === "running"
      ? initialBoot.active_job
      : null,
  );
  const [download, setDownload] = useState<ModelDownloadEvent | null>(null);
  const [acceleration, setAcceleration] = useState<AccelerationEvent | null>(null);
  const [cloudApiUrl, setCloudApiUrl] = useState<string>(
    initialBoot?.cloud_api_url || "https://stepcov.net",
  );
  const [releaseChannel, setReleaseChannel] = useState<"stable" | "nightly">(
    initialBoot?.release_channel === "nightly" ? "nightly" : "stable",
  );
  const isNightly = releaseChannel === "nightly";
  const [onlineVerifyReqId, setOnlineVerifyReqId] = useState<string | null>(null);
  const pendingOnlineJobRef = useRef<{
    audio_path: string;
    output_dir: string;
    title?: string;
    artist?: string;
    subtitle?: string;
    settings: Partial<DesktopSettings>;
  } | null>(null);
  const pendingAutoDownloadStartedRef = useRef(false);
  const [polishBusy, setPolishBusy] = useState(false);
  const [modelsBusy, setModelsBusy] = useState(false);
  const [updateInfo, setUpdateInfo] = useState<AppUpdateInfo | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState(false);

  const [walkthroughOpen, setWalkthroughOpen] = useState(
    Boolean(initialBoot && !initialBoot.prefs?.walkthrough_completed),
  );
  const [walkthroughStep, setWalkthroughStep] = useState<WalkthroughStep>(0);
  const [hardwareMenuOpen, setHardwareMenuOpen] = useState(false);
  const [helpMenuOpen, setHelpMenuOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(false);
  const [logsMounted, setLogsMounted] = useState(false);
  const [logEntries, setLogEntries] = useState<ConsoleLogEntry[]>([]);

  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastIdRef = useRef(0);
  const modelsReqSeqRef = useRef(0);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);
  useEffect(() => {
    document.title = isNightly ? "StepCOVNet Nightly" : "StepCOVNet";
  }, [isNightly]);
  const applyModels = useCallback((next: ModelsOverview) => {
    modelsReqSeqRef.current += 1;
    setModels(next);
  }, []);
  const refreshModels = useCallback(async () => {
    const seq = ++modelsReqSeqRef.current;
    const next = await getModelsOverview();
    if (mountedRef.current && seq === modelsReqSeqRef.current) {
      setModels(next);
    }
    return next;
  }, []);
  const jobUnsubRef = useRef<(() => void) | null>(null);
  const dlUnsubRef = useRef<(() => void) | null>(null);
  const accelUnsubRef = useRef<(() => void) | null>(null);
  const logUnsubRef = useRef<(() => void) | null>(null);
  const seenBatchChartsRef = useRef<Set<string>>(new Set());
  const openChartReqRef = useRef(0);
  const activeChartRef = useRef<ChartPayload | null>(null);
  activeChartRef.current = activeChart;
  const browserFileInputRef = useRef<HTMLInputElement | null>(null);

  const isGenerating = activeJob !== null && activeJob.status === "running";
  const isQueueRunning = queue.status === "running";
  const hardwareLocked = modelsBusy || isGenerating || isQueueRunning;

  const pushToast = useCallback(
    (text: string, tone: ToastMessage["tone"] = "info") => {
      const id = ++toastIdRef.current;
      setToasts((cur) => {
        if (cur.some((t) => t.text === text && t.tone === tone)) {
          return cur;
        }
        return [...cur.slice(-3), { id, text, tone }];
      });
      window.setTimeout(() => {
        setToasts((cur) => cur.filter((t) => t.id !== id));
      }, 3400);
    },
    [],
  );

  const attachJobStream = useCallback(
    (jobId: string) => {
      jobUnsubRef.current?.();
      jobUnsubRef.current = subscribeJobEvents(
        jobId,
        (ev) => {
          setActiveJob(ev);
          if (ev.status === "done" && ev.chart) {
            const generated = ev.chart;
            openChartReqRef.current += 1;
            setActiveChart(generated);
            setRecent((cur) =>
              [
                generated,
                ...cur.filter(
                  (c) =>
                    c.id !== generated.id &&
                    (!generated.sm_path || c.sm_path !== generated.sm_path),
                ),
              ].slice(0, 12),
            );
            jobUnsubRef.current?.();
            jobUnsubRef.current = null;
            pushToast(
              ev.chart.saved === false ? "Preview ready" : "Chart ready",
              "success",
            );
            void refreshModels().catch(() => {});
          } else if (ev.status === "error") {
            jobUnsubRef.current?.();
            jobUnsubRef.current = null;
            pushToast(ev.error || "Generation failed", "error");
            void refreshModels().catch(() => {});
          } else if (ev.status === "cancelled") {
            jobUnsubRef.current?.();
            jobUnsubRef.current = null;
            pushToast("Cancelled", "info");
            void refreshModels().catch(() => {});
          }
        },
        () => {
          // Verify whether the server restarted / job terminated so UI never hangs
          window.setTimeout(() => {
            void getBootstrap()
              .then((boot) => {
                if (
                  !boot.active_job ||
                  boot.active_job.job_id !== jobId ||
                  boot.active_job.status !== "running"
                ) {
                  jobUnsubRef.current?.();
                  jobUnsubRef.current = null;
                  setActiveJob((cur) => (cur?.job_id === jobId ? null : cur));
                }
              })
              .catch(() => {});
          }, 1200);
        },
      );
    },
    [pushToast, refreshModels],
  );

  // Initial bootstrap + queue SSE subscription
  useEffect(() => {
    let mounted = true;
    const preloaded = initialBootRef.current;
    const init = async () => {
      if (preloaded) {
        for (const item of (preloaded.queue ?? EMPTY_QUEUE).items) {
          if (item.status === "done" && item.chart) {
            seenBatchChartsRef.current.add(item.chart.id);
          }
        }
        if (preloaded.active_job && preloaded.active_job.status === "running") {
          attachJobStream(preloaded.active_job.job_id);
        }
        if (preloaded.models?.hardware?.probing) {
          void refreshModels().catch(() => {});
        }
        return;
      }
      try {
        const data = await getBootstrap();
        if (!mounted) return;
        if (data.server_token && !window.__STEPCOVNET_TOKEN__) {
          setApiToken(data.server_token);
        }
        if (data.cloud_api_url) {
          setCloudApiUrl(data.cloud_api_url);
        }
        if (data.release_channel === "nightly" || data.release_channel === "stable") {
          setReleaseChannel(data.release_channel);
        }
        setPrefs(data.prefs);
        setRecent(data.recent_charts ?? []);
        applyModels(data.models);
        const initialQueue = data.queue ?? EMPTY_QUEUE;
        for (const item of initialQueue.items) {
          if (item.status === "done" && item.chart) {
            seenBatchChartsRef.current.add(item.chart.id);
          }
        }
        setQueue(initialQueue);
        if (initialQueue.pack_name) setPackName(initialQueue.pack_name);
        const rememberedDir =
          data.prefs.remember_output_folder && data.prefs.saved_output_dir
            ? data.prefs.saved_output_dir
            : "";
        if (rememberedDir) {
          setOutputDir(rememberedDir);
        }
        const initialBatchDir = initialQueue.output_dir || rememberedDir;
        if (initialBatchDir) {
          setBatchOutputDir(initialBatchDir);
        }
        if (data.active_job && data.active_job.status === "running") {
          setActiveJob(data.active_job);
          attachJobStream(data.active_job.job_id);
        }
        if (!data.prefs.walkthrough_completed) {
          setWalkthroughOpen(true);
          setWalkthroughStep(0);
        }
        if (data.models?.hardware?.probing) {
          void refreshModels().catch(() => {});
        }
      } catch (err) {
        if (mounted) {
          pushToast(
            err instanceof ApiError
              ? err.message
              : "Could not reach the StepCOVNet app engine. Try restarting the app.",
            "error",
          );
        }
      }
    };
    void init();

    const unsubQueue = subscribeQueueEvents((nextQueue) => {
      setQueue(nextQueue);
      const newlyDone: ChartPayload[] = [];
      for (const item of nextQueue.items) {
        if (
          item.status === "done" &&
          item.chart &&
          item.chart.saved !== false &&
          !seenBatchChartsRef.current.has(item.chart.id)
        ) {
          seenBatchChartsRef.current.add(item.chart.id);
          newlyDone.push(item.chart);
        }
      }
      if (newlyDone.length > 0) {
        const ordered: ChartPayload[] = [];
        const addedIds = new Set<string>();
        const addedPaths = new Set<string>();
        for (const chart of [...newlyDone].reverse()) {
          if (addedIds.has(chart.id)) continue;
          if (chart.sm_path && addedPaths.has(chart.sm_path)) continue;
          ordered.push(chart);
          addedIds.add(chart.id);
          if (chart.sm_path) addedPaths.add(chart.sm_path);
        }
        setRecent((cur) =>
          [
            ...ordered,
            ...cur.filter(
              (c) => !addedIds.has(c.id) && (!c.sm_path || !addedPaths.has(c.sm_path)),
            ),
          ].slice(0, 12),
        );
      }
    });
    return () => {
      mounted = false;
      unsubQueue();
      jobUnsubRef.current?.();
      dlUnsubRef.current?.();
      accelUnsubRef.current?.();
      logUnsubRef.current?.();
    };
  }, [applyModels, attachJobStream, pushToast, refreshModels]);

  // Live SSE console log subscription while Console Logs drawer is open
  useEffect(() => {
    if (!logsOpen) {
      logUnsubRef.current?.();
      logUnsubRef.current = null;
      return;
    }
    logUnsubRef.current?.();
    logUnsubRef.current = subscribeConsoleLogEvents(
      (snap) => {
        setLogEntries(snap.entries);
      },
      (entry) => {
        setLogEntries((cur) => {
          if (
            entry.progress &&
            cur.length > 0 &&
            cur[cur.length - 1].progress &&
            cur[cur.length - 1].stream === entry.stream
          ) {
            return [...cur.slice(0, -1), entry];
          }
          if (cur.length > 0 && cur[cur.length - 1].seq === entry.seq) {
            return cur;
          }
          const next = [...cur, entry];
          return next.length > 2000 ? next.slice(-2000) : next;
        });
      },
      () => {
        setLogEntries([]);
      },
    );
    return () => {
      logUnsubRef.current?.();
      logUnsubRef.current = null;
    };
  }, [logsOpen]);

  // Refresh model readiness whenever entering Models view or opening Hardware popover
  useEffect(() => {
    if (view !== "models" && !hardwareMenuOpen) return;
    void refreshModels().catch(() => {});
  }, [view, hardwareMenuOpen, refreshModels]);

  // Non-blocking background update check (6-hour cached server-side; silent offline)
  useEffect(() => {
    let active = true;
    void getAppUpdateStatus(false)
      .then((info) => {
        if (active) setUpdateInfo(info);
      })
      .catch(() => {
        // Silent when offline
      });
    return () => {
      active = false;
    };
  }, []);

  const handleCheckUpdate = useCallback(async () => {
    setCheckingUpdate(true);
    try {
      const info = await getAppUpdateStatus(true);
      setUpdateInfo(info);
      if (!info.checked) {
        pushToast("Could not reach update server", "warning");
      } else if (info.update_available) {
        pushToast(`StepCOVNet v${info.latest_version} available`, "info");
      } else {
        pushToast(`Up to date (v${info.current_version})`, "success");
      }
    } catch {
      pushToast("Could not check for updates", "warning");
    } finally {
      setCheckingUpdate(false);
    }
  }, [pushToast]);

  const handleOpenUpdate = useCallback(
    async (info: AppUpdateInfo) => {
      try {
        const res = await openExternalUrl(info.download_url);
        if (!res.ok) {
          pushToast("Could not open browser", "warning");
        }
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Could not open update page",
          "warning",
        );
      }
    },
    [pushToast],
  );

  const updatePrefs = useCallback(
    (patch: Partial<Omit<DesktopPrefs, "settings">>) => {
      setPrefs((prev) => {
        const next: DesktopPrefs = { ...prev, ...patch };
        void savePrefs(patch).catch(() => {});
        return next;
      });
    },
    [],
  );

  const updateSettings = useCallback((patch: Partial<DesktopSettings>) => {
    setPrefs((prev) => {
      const merged: DesktopSettings = { ...prev.settings, ...patch };
      void savePrefs({ settings: patch }).catch(() => {});
      return { ...prev, settings: merged };
    });
  }, []);

  const loadAudioPath = useCallback(
    async (audioPath: string) => {
      const reqId = ++openChartReqRef.current;
      try {
        const meta = await inspectTrack(audioPath);
        if (openChartReqRef.current !== reqId) return;
        setTrack(meta);
        setBpmOverride(null);
        setActiveChart(null);
      } catch (err) {
        if (openChartReqRef.current !== reqId) return;
        pushToast(
          err instanceof Error ? err.message : "Could not read audio",
          "error",
        );
      }
    },
    [pushToast],
  );

  // Native drag-and-drop bridge event from pywebview
  useEffect(() => {
    return listenForNativeFileDrops((paths) => {
      if (view === "queue" || paths.length > 1) {
        void addToQueue(paths, { pack_name: packName, output_dir: batchOutputDir })
          .then((q) => {
            setQueue(q);
            setView("queue");
            pushToast(`Added ${paths.length}`, "success");
          })
          .catch((err) =>
            pushToast(
              err instanceof Error ? err.message : "Add failed",
              "error",
            ),
          );
      } else {
        if (isGenerating) {
          pushToast("Cancel generation before switching tracks", "warning");
          return;
        }
        void loadAudioPath(paths[0]);
      }
    });
  }, [batchOutputDir, isGenerating, loadAudioPath, packName, pushToast, view]);

  const handlePickTrack = useCallback(async () => {
    if (isGenerating) {
      pushToast("Cancel generation before switching tracks", "warning");
      return;
    }
    try {
      const picked = await pickAudioFileNative();
      if (picked) {
        await loadAudioPath(picked);
      }
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "Could not open file picker",
        "warning",
      );
    }
  }, [isGenerating, loadAudioPath, pushToast]);

  const handleOutputDirChange = useCallback(
    (dir: string) => {
      setOutputDir(dir);
      if (prefs.remember_output_folder) {
        updatePrefs({ saved_output_dir: dir });
      }
    },
    [prefs.remember_output_folder, updatePrefs],
  );

  const handleOpenRecent = useCallback(
    async (chart: ChartPayload) => {
      const reqId = ++openChartReqRef.current;
      const syncTrackForChart = (targetChart: ChartPayload) => {
        setTrack((cur) =>
          cur && targetChart.audio_path && cur.audio_path !== targetChart.audio_path
            ? null
            : cur,
        );
        if (targetChart.audio_path) {
          void inspectTrack(targetChart.audio_path)
            .then((inspected) => {
              if (openChartReqRef.current === reqId) {
                setTrack(
                  resolvePostInspectionTrack(
                    inspected,
                    targetChart,
                    activeChartRef.current,
                  ),
                );
              }
            })
            .catch(() => {});
        }
      };
      try {
        const res = await openChartFromDisk(chart.id);
        if (openChartReqRef.current !== reqId) return;
        setBpmOverride(null);
        setActiveChart(res.chart);
        setRecent((cur) =>
          cur.map((c) => (c.id === res.chart.id ? res.chart : c)),
        );
        syncTrackForChart(res.chart);
      } catch (err) {
        if (openChartReqRef.current !== reqId) return;
        if (isPrunedChartError(err)) {
          setRecent((cur) => cur.filter((c) => c.id !== chart.id));
          setActiveChart((cur) => (cur?.id === chart.id ? null : cur));
          pushToast(
            "Chart files were moved or deleted (removed from Recent).",
            "warning",
          );
          return;
        }
        pushToast(
          err instanceof Error ? err.message : "Could not reload chart",
          "warning",
        );
        if (chart.sm_text) {
          setBpmOverride(null);
          setActiveChart(chart);
          syncTrackForChart(chart);
        }
      }
    },
    [pushToast],
  );

  const handleRemoveRecent = useCallback(
    async (chartId: string) => {
      try {
        await removeRecentChart(chartId);
        setRecent((cur) => cur.filter((c) => c.id !== chartId));
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Could not remove recent item",
          "warning",
        );
      }
    },
    [pushToast],
  );

  const handleClearRecent = useCallback(async () => {
    try {
      await clearRecentCharts();
      setRecent([]);
      pushToast("Recent history cleared (saved files kept on disk)", "info");
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "Could not clear recent history",
        "warning",
      );
    }
  }, [pushToast]);

  const handlePickOutputDir = useCallback(async () => {
    try {
      const picked = await pickFolderNative("Select Auto-Save Folder");
      if (picked) {
        handleOutputDirChange(picked);
      }
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "Type or paste output folder path",
        "warning",
      );
    }
  }, [handleOutputDirChange, pushToast]);

  const handlePickBatchOutputDir = useCallback(async () => {
    try {
      const picked = await pickFolderNative("Select Batch Output Folder");
      if (picked) {
        setBatchOutputDir(picked);
      }
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "Type or paste output folder path",
        "warning",
      );
    }
  }, [pushToast]);

  const offlineEngineInstalled =
    models?.hardware?.offline_engine_installed !== false;
  const effectiveRunMode =
    prefs.settings.run_mode ?? (offlineEngineInstalled ? "offline" : "online");

  const launchGenerationRequest = useCallback(
    async (
      payload: {
        audio_path: string;
        output_dir: string;
        title?: string;
        artist?: string;
        subtitle?: string;
        settings: Partial<DesktopSettings>;
      },
      turnstileToken?: string,
    ) => {
      openChartReqRef.current += 1;
      try {
        const res = await startGenerationJob({
          ...payload,
          ...(turnstileToken ? { turnstile_token: turnstileToken } : {}),
        });
        setActiveJob(res.job);
        setActiveChart(null);
        attachJobStream(res.job_id);
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Could not start",
          "error",
        );
      }
    },
    [attachJobStream, pushToast],
  );

  const handleStartGenerate = useCallback(async () => {
    if (activeJob?.status === "running" || onlineVerifyReqId !== null) {
      return;
    }
    if (!track) {
      pushToast("Pick a song first", "warning");
      return;
    }
    if (effectiveRunMode === "online" && track.duration_sec > 360) {
      pushToast(
        "Online mode supports tracks up to 6 minutes. Switch to Offline mode for longer tracks.",
        "warning",
      );
      return;
    }
    const payload = {
      audio_path: track.audio_path,
      output_dir: outputDir.trim(),
      title: track.title || undefined,
      artist: track.artist || undefined,
      subtitle: track.subtitle || undefined,
      settings: { ...prefs.settings, run_mode: effectiveRunMode, bpm: bpmOverride },
    };
    if (effectiveRunMode === "online") {
      const reqToken =
        typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
          ? crypto.randomUUID()
          : `v_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      pendingOnlineJobRef.current = payload;
      setOnlineVerifyReqId(reqToken);
      return;
    }
    await launchGenerationRequest(payload);
  }, [
    activeJob?.status,
    bpmOverride,
    effectiveRunMode,
    launchGenerationRequest,
    onlineVerifyReqId,
    outputDir,
    prefs.settings,
    pushToast,
    track,
  ]);

  const handleRegenerateChart = useCallback(
    async (chart: ChartPayload) => {
      if (activeJob?.status === "running" || onlineVerifyReqId !== null) {
        return;
      }
      const targetOut =
        outputDir.trim() || (chart.saved !== false ? chart.output_dir.trim() : "");
      if (!chart.audio_path.trim()) {
        pushToast("Pick a song first", "warning");
        return;
      }
      if (
        effectiveRunMode === "online" &&
        track !== null &&
        track.audio_path === chart.audio_path &&
        track.duration_sec > 360
      ) {
        pushToast(
          "Online mode supports tracks up to 6 minutes. Switch to Offline mode for longer tracks.",
          "warning",
        );
        return;
      }
      const payload = {
        audio_path: chart.audio_path,
        output_dir: targetOut,
        title: chart.title || undefined,
        artist: chart.artist || undefined,
        subtitle: chart.subtitle || undefined,
        settings: { ...prefs.settings, run_mode: effectiveRunMode, bpm: bpmOverride },
      };
      if (effectiveRunMode === "online") {
        const reqToken =
          typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `v_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
        pendingOnlineJobRef.current = payload;
        setOnlineVerifyReqId(reqToken);
        return;
      }
      await launchGenerationRequest(payload);
    },
    [
      activeJob?.status,
      bpmOverride,
      effectiveRunMode,
      launchGenerationRequest,
      onlineVerifyReqId,
      outputDir,
      prefs.settings,
      pushToast,
      track,
    ],
  );

  const handleSaveChart = useCallback(
    async (chart: ChartPayload) => {
      let targetDir = outputDir.trim();
      if (!targetDir) {
        try {
          const picked = await pickFolderNative("Save Chart To Folder");
          if (!picked) return;
          targetDir = picked;
        } catch (err) {
          pushToast(
            err instanceof Error ? err.message : "Pick an output folder first",
            "warning",
          );
          return;
        }
      }
      const reqAtStart = openChartReqRef.current;
      setPolishBusy(true);
      try {
        const saved = await saveChartToFolder(
          chart.id,
          targetDir,
          prefs.settings.export_song_folder,
        );
        if (
          openChartReqRef.current === reqAtStart &&
          activeChartRef.current?.id === chart.id
        ) {
          setActiveChart(saved);
        }
        setRecent((cur) =>
          [
            saved,
            ...cur.filter(
              (c) =>
                c.id !== saved.id &&
                (!saved.sm_path || c.sm_path !== saved.sm_path),
            ),
          ].slice(0, 12),
        );
        pushToast("Saved to folder", "success");
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Save failed",
          "error",
        );
      } finally {
        setPolishBusy(false);
      }
    },
    [outputDir, prefs.settings.export_song_folder, pushToast],
  );

  const handleCancelJob = useCallback(async () => {
    if (!activeJob) return;
    const jobId = activeJob.job_id;
    jobUnsubRef.current?.();
    jobUnsubRef.current = null;
    try {
      const res = await cancelJob(jobId);
      setActiveJob(res.job);
      pushToast("Cancelled", "info");
    } catch (err) {
      setActiveJob(null);
      pushToast(err instanceof Error ? err.message : "Cancel failed", "warning");
    }
  }, [activeJob, pushToast]);

  const handlePolish = useCallback(
    async (payload: PolishPayload) => {
      if (!activeChart) return;
      const targetChartId = activeChart.id;
      const reqAtStart = openChartReqRef.current;
      setPolishBusy(true);
      try {
        const updated = await polishChart(targetChartId, payload);
        setRecent((cur) =>
          cur.map((c) => (c.id === updated.id ? updated : c)),
        );
        if (
          openChartReqRef.current === reqAtStart &&
          activeChartRef.current?.id === targetChartId
        ) {
          activeChartRef.current = updated;
          setActiveChart((cur) => (cur?.id === targetChartId ? updated : cur));
          setTrack((cur) => applyPolishToTrack(cur, updated, payload));
        }
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Save failed",
          "error",
        );
        throw err;
      } finally {
        setPolishBusy(false);
      }
    },
    [activeChart, pushToast],
  );

  const handleOpenFolder = useCallback(
    async (chart: ChartPayload) => {
      const target = chart.song_dir || chart.output_dir;
      if (!target) return;
      const ok = await revealPathNative(target);
      if (!ok) {
        pushToast("Could not open folder", "error");
      }
    },
    [pushToast],
  );

  const handleExportZip = useCallback(
    async (chart: ChartPayload, fallbackTrigger: (() => void) | null) => {
      if (window.pywebview?.api?.save_zip_dialog) {
        const dest = await saveZipDialogNative(`${chart.title}.zip`);
        if (!dest) return;
        try {
          await exportChartZip(chart.id, dest);
          pushToast("Saved .ZIP", "success");
        } catch (err) {
          pushToast(
            err instanceof Error ? err.message : "Export failed",
            "error",
          );
        }
      } else if (fallbackTrigger) {
        fallbackTrigger();
      }
    },
    [pushToast],
  );

  const handleDropTrackFile = useCallback(
    (file: File) => {
      if (isGenerating) {
        pushToast("Cancel generation before switching tracks", "warning");
        return;
      }
      const maybePath =
        (file as File & { pywebviewFullPath?: string; path?: string }).pywebviewFullPath ||
        (file as File & { path?: string }).path;
      if (maybePath) {
        void loadAudioPath(maybePath);
      } else if (!hasNativeBridge()) {
        pushToast("Use Choose File for local path", "warning");
      }
    },
    [isGenerating, loadAudioPath, pushToast],
  );

  const handleQueueDropFiles = useCallback(
    (files: FileList) => {
      const paths: string[] = [];
      for (const f of Array.from(files)) {
        const p =
          (f as File & { pywebviewFullPath?: string; path?: string }).pywebviewFullPath ||
          (f as File & { path?: string }).path;
        if (p) paths.push(p);
      }
      if (paths.length === 0) {
        if (!hasNativeBridge()) {
          pushToast("Use + Add for local files", "warning");
        }
        return;
      }
      void addToQueue(paths, { pack_name: packName, output_dir: batchOutputDir })
        .then(setQueue)
        .catch((err) =>
          pushToast(err instanceof Error ? err.message : "Add failed", "error"),
        );
    },
    [batchOutputDir, packName, pushToast],
  );

  const handleCompleteWalkthrough = useCallback(() => {
    setWalkthroughOpen(false);
    updatePrefs({ walkthrough_completed: true });
  }, [updatePrefs]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toUpperCase() ?? "";
      const isEditable =
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        Boolean(target?.isContentEditable);
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "o" && !isEditable) {
        e.preventDefault();
        if (!isGenerating) {
          void handlePickTrack();
        }
      } else if (mod && e.key === "Enter" && view === "studio" && !isEditable) {
        e.preventDefault();
        void handleStartGenerate();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handlePickTrack, handleStartGenerate, isGenerating, view]);

  const handleUnloadModels = useCallback(async () => {
    setModelsBusy(true);
    try {
      const res = await unloadModels();
      applyModels(res.models);
      pushToast("Models unloaded", "info");
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "Failed to unload models",
        "error",
      );
    } finally {
      setModelsBusy(false);
    }
  }, [applyModels, pushToast]);

  const handleToggleForceCpu = useCallback(
    (next: boolean) => {
      setPrefs((prev) => ({
        ...prev,
        settings: { ...prev.settings, force_cpu: next },
      }));
      void savePrefs({ settings: { force_cpu: next } })
        .then(() => refreshModels())
        .catch(() => {});
    },
    [refreshModels],
  );

  const handleDownloadPreset = useCallback(
    async (preset: QualityPreset) => {
      try {
        dlUnsubRef.current?.();
        const { download_id } = await startModelDownload(preset);
        dlUnsubRef.current = subscribeDownloadEvents(download_id, (ev) => {
          setDownload(ev);
          if (ev.status === "done") {
            dlUnsubRef.current?.();
            dlUnsubRef.current = null;
            void refreshModels().catch(() => {});
            pushToast("Preset ready", "success");
          } else if (ev.status === "error") {
            dlUnsubRef.current?.();
            dlUnsubRef.current = null;
            pushToast(ev.error || "Download failed", "error");
          }
        });
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Download failed",
          "error",
        );
      }
    },
    [pushToast, refreshModels],
  );

  // Resume pending preset download automatically after Windows/AppImage Offline Engine relaunch,
  // or clear stale pending_offline_preset if setup was cancelled and engine is still absent.
  useEffect(() => {
    const pendingPreset = prefs.pending_offline_preset;
    if (
      !pendingPreset ||
      pendingAutoDownloadStartedRef.current ||
      models === null ||
      models.hardware.probing
    ) {
      return;
    }
    if (!offlineEngineInstalled) {
      pendingAutoDownloadStartedRef.current = true;
      void savePrefs({ pending_offline_preset: "" })
        .then(setPrefs)
        .catch(() => {});
      return;
    }
    const presetObj = models.presets.find((p) => p.key === pendingPreset);
    pendingAutoDownloadStartedRef.current = true;
    void savePrefs({ pending_offline_preset: "" })
      .then(setPrefs)
      .catch(() => {});
    if (presetObj && !presetObj.ready && presetObj.mirror_available) {
      pushToast(
        `Offline engine installed! Downloading ${presetObj.label} preset…`,
        "info",
      );
      void handleDownloadPreset(pendingPreset);
    }
  }, [
    handleDownloadPreset,
    models,
    offlineEngineInstalled,
    prefs.pending_offline_preset,
    pushToast,
  ]);

  const handleInstallOfflineEngine = useCallback(
    async (
      backend: AccelerationBackend,
      downloadPreset?: "fast" | "champion",
    ) => {
      if (hardwareLocked) return;
      setModelsBusy(true);
      try {
        accelUnsubRef.current?.();
        const snap = await startAccelerationSwitch(
          backend,
          downloadPreset ? { download_preset: downloadPreset } : undefined,
        );
        setAcceleration(snap);
        if (snap.relaunching) {
          pushToast("Opening Offline Engine setup…", "info");
          return;
        }
        let accelTerminal = false;
        accelUnsubRef.current = subscribeAccelerationEvents(
          snap.op_id,
          (ev) => {
            setAcceleration(ev);
            if (ev.status === "done") {
              accelTerminal = true;
              accelUnsubRef.current?.();
              accelUnsubRef.current = null;
              void refreshModels().catch(() => {});
              if (downloadPreset && !ev.restart_required) {
                setPrefs((prev) => ({
                  ...prev,
                  pending_offline_preset: "",
                  settings: {
                    ...prev.settings,
                    run_mode: "offline",
                    preset: downloadPreset,
                  },
                }));
                void savePrefs({
                  pending_offline_preset: "",
                  settings: {
                    run_mode: "offline",
                    preset: downloadPreset,
                  },
                })
                  .then(setPrefs)
                  .catch(() => {});
                pushToast(
                  "Offline engine ready. Downloading model…",
                  "success",
                );
                void handleDownloadPreset(downloadPreset);
              } else {
                updateSettings({
                  run_mode: "offline",
                  ...(downloadPreset ? { preset: downloadPreset } : {}),
                });
                pushToast(
                  ev.restart_required
                    ? "Offline engine installed; restart StepCOVNet to apply"
                    : "Offline engine ready",
                  "success",
                );
              }
            } else if (ev.status === "error") {
              accelTerminal = true;
              accelUnsubRef.current?.();
              accelUnsubRef.current = null;
              pushToast(ev.error || "Offline engine install failed", "error");
            }
          },
          () => {
            if (accelTerminal) return;
            accelTerminal = true;
            accelUnsubRef.current?.();
            accelUnsubRef.current = null;
            setAcceleration((cur) =>
              cur && (cur.status === "running" || cur.status === "relaunching")
                ? {
                    ...cur,
                    status: "error",
                    relaunching: false,
                    error: "Connection lost during Offline engine install",
                    message: "Offline engine install interrupted",
                  }
                : cur,
            );
            pushToast("Connection lost during Offline engine install", "error");
          },
        );
      } catch (err) {
        pushToast(
          err instanceof Error ? err.message : "Offline engine install failed",
          "error",
        );
      } finally {
        setModelsBusy(false);
      }
    },
    [
      handleDownloadPreset,
      hardwareLocked,
      pushToast,
      refreshModels,
      updateSettings,
    ],
  );

  const handleEnableGpu = useCallback(async () => {
    if (hardwareLocked) return;
    setModelsBusy(true);
    try {
      accelUnsubRef.current?.();
      const snap = await startAccelerationSwitch("cuda");
      setAcceleration(snap);
      if (snap.relaunching) {
        pushToast("Opening GPU setup…", "info");
        return;
      }
      let accelTerminal = false;
      accelUnsubRef.current = subscribeAccelerationEvents(
        snap.op_id,
        (ev) => {
          setAcceleration(ev);
          if (ev.status === "done") {
            accelTerminal = true;
            accelUnsubRef.current?.();
            accelUnsubRef.current = null;
            pushToast("GPU ready after restart", "success");
          } else if (ev.status === "error") {
            accelTerminal = true;
            accelUnsubRef.current?.();
            accelUnsubRef.current = null;
            pushToast(ev.error || "GPU install failed", "error");
          }
        },
        () => {
          if (accelTerminal) return;
          accelTerminal = true;
          accelUnsubRef.current?.();
          accelUnsubRef.current = null;
          setAcceleration((cur) =>
            cur && (cur.status === "running" || cur.status === "relaunching")
              ? {
                  ...cur,
                  status: "error",
                  relaunching: false,
                  error: "Connection lost during GPU update",
                  message: "GPU update interrupted",
                }
              : cur,
          );
          pushToast("Connection lost during GPU update", "error");
        },
      );
    } catch (err) {
      pushToast(
        err instanceof Error ? err.message : "GPU install failed",
        "error",
      );
    } finally {
      setModelsBusy(false);
    }
  }, [hardwareLocked, pushToast]);

  const queueCount = queue.items.filter(
    (it) => it.status === "queued" || it.status === "running",
  ).length;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#06080C] text-[#F8FAFC]">
      <input
        ref={browserFileInputRef}
        type="file"
        accept=".mp3,.wav,.ogg,.flac,.m4a,audio/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleDropTrackFile(f);
          e.target.value = "";
        }}
      />

      {/* Slim 48px Top Bar (borderless-first chrome) */}
      <header className="h-12 px-2 sm:px-4 border-b border-white/[0.08] bg-[#0C1019]/95 flex items-center justify-between gap-1.5 sm:gap-3 shrink-0">
        <div className="flex items-center gap-1.5 sm:gap-3 shrink-0">
          <div className="flex items-center gap-2 shrink-0">
            <BrandMark size={22} />
            <span className="hidden sm:inline text-sm font-semibold tracking-tight text-[#F8FAFC]">
              StepCOVNet
            </span>
            {isNightly && (
              <span className="hidden sm:inline text-xs font-medium text-[#94A3B8]">
                Nightly
              </span>
            )}
          </div>

          <span
            aria-hidden="true"
            className="hidden sm:block h-4 w-px bg-white/[0.1] shrink-0"
          />

          <nav
            role="tablist"
            aria-label="Workspace views"
            onKeyDown={(e) => {
              if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
              const order = ["studio", "queue", "models"] as const;
              const cur = order.indexOf(view);
              let nextIdx = -1;
              if (e.key === "ArrowRight") nextIdx = (cur + 1) % order.length;
              else if (e.key === "ArrowLeft") nextIdx = (cur - 1 + order.length) % order.length;
              else if (e.key === "Home") nextIdx = 0;
              else if (e.key === "End") nextIdx = order.length - 1;
              if (nextIdx < 0) return;
              e.preventDefault();
              setView(order[nextIdx]);
              const tabs = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
              tabs[nextIdx]?.focus();
            }}
            className="inline-flex items-center gap-0.5 shrink-0"
          >
            {(
              [
                { id: "studio", label: "Studio" },
                { id: "queue", label: "Batch", badge: queueCount },
                { id: "models", label: "Models" },
              ] as const
            ).map((tab) => {
              const active = view === tab.id;
              return (
                <button
                  key={tab.id}
                  id={`workspace-tab-${tab.id}`}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  aria-controls={active ? `workspace-panel-${tab.id}` : undefined}
                  tabIndex={active ? 0 : -1}
                  onClick={() => setView(tab.id)}
                  className={`h-8 px-2.5 sm:px-3 rounded-lg text-xs inline-flex items-center gap-1.5 cursor-pointer whitespace-nowrap transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    active
                      ? "bg-[#1E293B] font-semibold text-[#F8FAFC]"
                      : "bg-transparent font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06]"
                  }`}
                >
                  <span>{tab.label}</span>
                  {"badge" in tab && tab.badge > 0 && (
                    <span className="px-1.5 py-0.5 rounded-full bg-[#38BDF8]/18 text-[#7DD3FC] text-xs sc-mono leading-none tabular-nums">
                      {tab.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-1.5 sm:gap-2 min-w-0">
          {updateInfo?.update_available && (
            <Tooltip
              side="bottom"
              className="hidden lg:inline-flex shrink-0"
              content={
                updateInfo.channel === "msix"
                  ? `StepCOVNet v${updateInfo.latest_version} is available in Microsoft Store.`
                  : `StepCOVNet v${updateInfo.latest_version} is available. Open the download page.`
              }
            >
              <button
                type="button"
                onClick={() => void handleOpenUpdate(updateInfo)}
                className="h-8 px-2.5 rounded-lg border border-[#38BDF8]/45 bg-[#38BDF8]/12 hover:bg-[#38BDF8]/20 text-xs sc-mono font-semibold text-[#7DD3FC] inline-flex items-center gap-1.5 cursor-pointer shrink-0 whitespace-nowrap transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <span
                  className="w-1.5 h-1.5 rounded-full bg-[#38BDF8] shrink-0"
                  aria-hidden="true"
                />
                <span>Update v{updateInfo.latest_version}</span>
              </button>
            </Tooltip>
          )}
          <HardwareMenu
            open={hardwareMenuOpen}
            models={models}
            settings={prefs.settings}
            acceleration={acceleration}
            busy={hardwareLocked}
            onToggle={() => {
              setHelpMenuOpen(false);
              setHardwareMenuOpen((prev) => !prev);
            }}
            onClose={() => setHardwareMenuOpen(false)}
            onUnload={() => void handleUnloadModels()}
            onToggleForceCpu={handleToggleForceCpu}
            onEnableGpu={() => void handleEnableGpu()}
            onOpenModels={() => setView("models")}
          />

          <HelpMenu
            open={helpMenuOpen}
            logsOpen={logsOpen}
            updateInfo={updateInfo}
            checkingUpdate={checkingUpdate}
            onToggle={() => {
              setHardwareMenuOpen(false);
              setHelpMenuOpen((v) => !v);
            }}
            onClose={() => setHelpMenuOpen(false)}
            onStartTour={() => {
              setView("studio");
              setWalkthroughStep(0);
              setWalkthroughOpen(true);
            }}
            onToggleLogs={() => {
              setLogsMounted(true);
              setLogsOpen((v) => !v);
            }}
            onCheckUpdate={() => void handleCheckUpdate()}
            onOpenUpdate={(info) => void handleOpenUpdate(info)}
          />
        </div>
      </header>

      {/* Main Content */}
      {view === "studio" && (
        <StudioView
          prefs={prefs}
          models={models}
          track={track}
          outputDir={outputDir}
          bpmOverride={bpmOverride}
          recent={recent}
          activeChart={activeChart}
          activeJob={activeJob}
          acceleration={acceleration}
          verifyingOnline={onlineVerifyReqId !== null}
          polishBusy={polishBusy}
          walkthroughStagePreview={
            walkthroughOpen && view === "studio" && walkthroughStep === 3
          }
          onPickTrack={() => void handlePickTrack()}
          onDropTrackFile={handleDropTrackFile}
          onPickOutputDir={() => void handlePickOutputDir()}
          onOutputDirChange={handleOutputDirChange}
          onBpmOverrideChange={setBpmOverride}
          onUpdatePrefs={updatePrefs}
          onUpdateSettings={updateSettings}
          onStartGenerate={() => void handleStartGenerate()}
          onCancelJob={() => void handleCancelJob()}
          onInstallOfflineEngine={(backend, preset) =>
            void handleInstallOfflineEngine(backend, preset)
          }
          onOpenRecent={(chart) => void handleOpenRecent(chart)}
          onRemoveRecent={(chartId) => void handleRemoveRecent(chartId)}
          onClearRecent={() => void handleClearRecent()}
          onPolish={handlePolish}
          onSaveChart={(chart) => void handleSaveChart(chart)}
          onOpenFolder={(chart) => void handleOpenFolder(chart)}
          onExportZip={(chart, fallback) => void handleExportZip(chart, fallback)}
          onRegenerateChart={(chart) => void handleRegenerateChart(chart)}
          onNavigate={setView}
          onToast={pushToast}
        />
      )}

      {view === "queue" && (
        <LazyChunkBoundary
          resetKey={view}
          label="queue view"
          onRetry={() => lazyQueueView.reset()}
          onDismiss={() => setView("studio")}
        >
          <Suspense
            fallback={
              <div
                role="tabpanel"
                id="workspace-panel-queue"
                aria-labelledby="workspace-tab-queue"
                className="flex-1 min-h-0 flex flex-col"
              >
                <main className="flex-1 min-h-0" aria-busy="true" />
              </div>
            }
          >
            <QueueView
            queue={queue}
            packName={packName}
            outputDir={batchOutputDir}
            runMode={effectiveRunMode}
            offlineEngineInstalled={offlineEngineInstalled}
            onEnableOfflineMode={() => {
              if (offlineEngineInstalled) {
                updateSettings({ run_mode: "offline" });
                pushToast("Switched to Offline mode", "info");
              } else {
                setView("models");
              }
            }}
            onPackNameChange={setPackName}
            onPickOutputDir={() => void handlePickBatchOutputDir()}
            onOutputDirChange={setBatchOutputDir}
            onAddFiles={async () => {
              try {
                const picked = await pickAudioFilesNative();
                if (picked.length > 0) {
                  setQueue(
                    await addToQueue(picked, {
                      pack_name: packName,
                      output_dir: batchOutputDir,
                    }),
                  );
                }
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Add failed", "error");
              }
            }}
            onAddFolder={async () => {
              try {
                const folder = await pickFolderNative("Select Audio Folder");
                if (folder) {
                  setQueue(
                    await addToQueue([folder], {
                      pack_name: packName,
                      output_dir: batchOutputDir,
                    }),
                  );
                }
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Add failed", "error");
              }
            }}
            onStart={async () => {
              try {
                setQueue(
                  await startQueue({
                    pack_name: packName.trim() || "StepCOVNet Pack",
                    output_dir: batchOutputDir,
                    settings: prefs.settings,
                  }),
                );
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Start failed", "error");
              }
            }}
            onPause={() => void pauseQueue().then(setQueue)}
            onResume={async () => {
              try {
                setQueue(
                  await startQueue({
                    pack_name: packName.trim() || "StepCOVNet Pack",
                    output_dir: batchOutputDir || queue.output_dir,
                    settings: prefs.settings,
                  }),
                );
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Resume failed", "error");
              }
            }}
            onCancel={() => void cancelQueue().then(setQueue)}
            onRetryItem={(id) => void retryQueueItem(id).then(setQueue)}
            onRemoveItem={(id) => void removeQueueItem(id).then(setQueue)}
            onClear={() => void clearQueue().then(setQueue)}
            onOpenChart={(chart) => {
              if (isGenerating) {
                pushToast("Cancel generation before switching tracks", "warning");
                return;
              }
              setView("studio");
              void handleOpenRecent(chart);
            }}
            onDropPaths={handleQueueDropFiles}
          />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {view === "models" && (
        <LazyChunkBoundary
          resetKey={view}
          label="models view"
          onRetry={() => lazyModelsView.reset()}
          onDismiss={() => setView("studio")}
        >
          <Suspense
            fallback={
              <div
                role="tabpanel"
                id="workspace-panel-models"
                aria-labelledby="workspace-tab-models"
                className="flex-1 min-h-0 flex flex-col"
              >
                <main className="flex-1 min-h-0" aria-busy="true" />
              </div>
            }
          >
            <ModelsView
            models={models}
            settings={prefs.settings}
            download={download}
            acceleration={acceleration}
            busy={hardwareLocked}
            onImportFolder={async () => {
              try {
                const folder = await pickFolderNative("Select Models Folder");
                if (!folder) return;
                setModelsBusy(true);
                try {
                  const res = await importModelsFolder(folder);
                  applyModels(res.models);
                  pushToast(`Imported ${res.imported_files}`, "success");
                } finally {
                  setModelsBusy(false);
                }
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Import failed", "error");
              }
            }}
            onDownloadPreset={(preset: QualityPreset) =>
              void handleDownloadPreset(preset)
            }
            onInstallOfflineEngine={(backend, preset) =>
              void handleInstallOfflineEngine(backend, preset)
            }
            onRemovePreset={async (preset) => {
              setModelsBusy(true);
              try {
                const res = await removeInstalledModels(preset);
                applyModels(res.models);
                pushToast(
                  res.removed_files > 0
                    ? `Removed ${res.removed_files} files (${formatBytes(res.freed_bytes)})`
                    : "No removable files found",
                  "info",
                );
              } catch (err) {
                pushToast(
                  err instanceof Error ? err.message : "Failed to remove models",
                  "error",
                );
              } finally {
                setModelsBusy(false);
              }
            }}
            onPickCustomOnset={async () => {
              try {
                const picked = await pickModelFileNative();
                if (picked) {
                  updateSettings({ onset_model_path: picked, preset: "custom" });
                }
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Picker unavailable", "warning");
              }
            }}
            onClearCustomOnset={() => {
              const clearingAllCustom = !prefs.settings.arrow_model_path.trim();
              updateSettings({
                onset_model_path: "",
                ...(clearingAllCustom && prefs.settings.preset === "custom"
                  ? { preset: "fast" }
                  : {}),
              });
            }}
            onPickCustomArrow={async () => {
              try {
                const picked = await pickModelFileNative();
                if (picked) {
                  updateSettings({ arrow_model_path: picked, preset: "custom" });
                }
              } catch (err) {
                pushToast(err instanceof Error ? err.message : "Picker unavailable", "warning");
              }
            }}
            onClearCustomArrow={() => {
              const clearingAllCustom = !prefs.settings.onset_model_path.trim();
              updateSettings({
                arrow_model_path: "",
                ...(clearingAllCustom && prefs.settings.preset === "custom"
                  ? { preset: "fast" }
                  : {}),
              });
            }}
            onClearCache={async () => {
              setModelsBusy(true);
              try {
                const res = await clearModelCache();
                applyModels(res.models);
                if (Array.isArray(res.recent_charts)) {
                  setRecent(res.recent_charts);
                }
                if (
                  Array.isArray(res.pruned_chart_ids) &&
                  activeChart &&
                  res.pruned_chart_ids.includes(activeChart.id)
                ) {
                  const prunedAudioPath = activeChart.audio_path;
                  setActiveChart(null);
                  setTrack((cur) =>
                    cur && prunedAudioPath && cur.audio_path === prunedAudioPath
                      ? null
                      : cur,
                  );
                }
                pushToast("Cache cleared", "info");
              } finally {
                setModelsBusy(false);
              }
            }}
          />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {logsMounted && (
        <LazyChunkBoundary
          active={logsOpen}
          label="console logs"
          onRetry={() => lazyConsoleLogsDrawer.reset()}
          onDismiss={() => {
            setLogsOpen(false);
            setLogsMounted(false);
          }}
        >
          <Suspense fallback={null}>
            <ConsoleLogsDrawer
              open={logsOpen}
              entries={logEntries}
              onClose={() => setLogsOpen(false)}
              onClear={() => {
                void clearConsoleLogs()
                  .then(() => setLogEntries([]))
                  .catch(() => pushToast("Could not clear logs", "warning"));
              }}
              onCopySuccess={() => pushToast("Copied logs to clipboard", "success")}
            />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {walkthroughOpen && view === "studio" && (
        <LazyChunkBoundary
          resetKey={walkthroughStep}
          label="walkthrough"
          variant="fixed"
          onRetry={() => lazyWalkthroughOverlay.reset()}
          onDismiss={handleCompleteWalkthrough}
        >
          <Suspense fallback={null}>
            <WalkthroughOverlay
              open={walkthroughOpen && view === "studio"}
              step={walkthroughStep}
              hasTrack={track !== null}
              hasChart={activeChart !== null}
              isGenerating={activeJob !== null && activeJob.status === "running"}
              onStepChange={setWalkthroughStep}
              onComplete={handleCompleteWalkthrough}
            />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {onlineVerifyReqId !== null && (
        <LazyChunkBoundary
          resetKey={onlineVerifyReqId}
          label="verification dialog"
          variant="fixed"
          onRetry={() => lazyOnlineVerifyModal.reset()}
          onDismiss={() => {
            pendingOnlineJobRef.current = null;
            setOnlineVerifyReqId(null);
          }}
        >
          <Suspense fallback={null}>
            <OnlineVerifyModal
              open={true}
              cloudApiUrl={cloudApiUrl}
              requestId={onlineVerifyReqId}
              onToken={(token) => {
                const pending = pendingOnlineJobRef.current;
                pendingOnlineJobRef.current = null;
                setOnlineVerifyReqId(null);
                if (pending) {
                  void launchGenerationRequest(pending, token);
                }
              }}
              onError={(msg) => {
                pendingOnlineJobRef.current = null;
                setOnlineVerifyReqId(null);
                pushToast(msg, "error");
              }}
              onCancel={() => {
                pendingOnlineJobRef.current = null;
                setOnlineVerifyReqId(null);
              }}
            />
          </Suspense>
        </LazyChunkBoundary>
      )}

      {/* Non-blocking Toasts */}
      {toasts.length > 0 && (
        <div
          aria-live="polite"
          className={`fixed right-4 z-50 flex flex-col gap-2 pointer-events-none ${
            walkthroughOpen && view === "studio" ? "bottom-40" : "bottom-4"
          }`}
        >
          {toasts.map((t) => {
            const toneCls =
              t.tone === "success"
                ? "border-[#10B981]/50 text-[#A7F3D0]"
                : t.tone === "error"
                  ? "border-[#FF3B5C]/55 text-[#FECDD3]"
                  : t.tone === "warning"
                    ? "border-[#F59E0B]/55 text-[#FDE68A]"
                    : "border-[#38BDF8]/45 text-[#F8FAFC]";
            return (
              <div
                key={t.id}
                role="status"
                className={`sc-toast pointer-events-auto rounded-xl bg-[#0C1019]/95 backdrop-blur-md border px-3.5 py-2 text-xs font-medium shadow-2xl ${toneCls}`}
              >
                {t.text}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
