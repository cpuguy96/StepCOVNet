import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import type { StudioPlayMode } from "../../src/components/chart/ChartPreviewer";
import type { StagePhase } from "../../src/components/chart/chartConstants";
import type { DifficultyName } from "../../src/components/chart/SmParser";
import {
  LazyChunkBoundary,
  createRetryableLazy,
} from "../../src/lib/retryableLazy";
import {
  basename,
  canStartGeneration,
  formatDurationSec,
  withTokenQuery,
} from "../api";
import type {
  AccelerationBackend,
  AccelerationEvent,
  ActiveView,
  ChartPayload,
  DesktopPrefs,
  DesktopSettings,
  JobSnapshot,
  JobStageId,
  JobStageState,
  ModelsOverview,
  PolishPayload,
  QualityPreset,
  RunMode,
  TrackMetadata,
} from "../types";
import { ALL_DIFFICULTIES } from "../types";
import { useDancePadGamepad } from "./GamepadListener";
import { GrooveRadar } from "./GrooveRadar";
import { QuickPolish } from "./QuickPolish";
import { RecentChartsMenu } from "./RecentChartsMenu";
import { Tooltip } from "./Tooltip";
import { WalkthroughStagePreview } from "./WalkthroughStagePreview";
import { WaveformPlayer } from "./WaveformPlayer";

const lazyChartPreviewer = createRetryableLazy(
  () => import("../../src/components/chart/ChartPreviewer"),
);
const ChartPreviewer = lazyChartPreviewer.Component;

const AUDIO_FORMAT_PILLS = ["MP3", "WAV", "OGG", "FLAC", "M4A"] as const;

const STAGE_ORDER: ReadonlyArray<{ id: JobStageId; label: string }> = [
  { id: "audio", label: "Audio" },
  { id: "beats", label: "Beats" },
  { id: "stage1", label: "Timing" },
  { id: "stage2", label: "Footwork" },
  { id: "export", label: "Export" },
];

const DIFF_PILL_STYLES: Record<
  DifficultyName,
  { dotClass: string; active: string }
> = {
  Beginner: {
    dotClass: "bg-[#38BDF8]",
    active:
      "border-[#38BDF8]/50 bg-[#38BDF8]/14 text-[#7DD3FC] font-semibold",
  },
  Easy: {
    dotClass: "bg-[#10B981]",
    active:
      "border-[#10B981]/50 bg-[#10B981]/14 text-[#34D399] font-semibold",
  },
  Medium: {
    dotClass: "bg-[#F59E0B]",
    active:
      "border-[#F59E0B]/50 bg-[#F59E0B]/14 text-[#FBBF24] font-semibold",
  },
  Hard: {
    dotClass: "bg-[#FF3B5C]",
    active:
      "border-[#FF3B5C]/50 bg-[#FF3B5C]/15 text-[#FF6B84] font-semibold",
  },
  Challenge: {
    dotClass: "bg-[#A855F7]",
    active:
      "border-[#A855F7]/50 bg-[#A855F7]/16 text-[#C084FC] font-semibold",
  },
};

export interface StudioViewProps {
  prefs: DesktopPrefs;
  models: ModelsOverview | null;
  track: TrackMetadata | null;
  outputDir: string;
  bpmOverride: number | null;
  recent: ChartPayload[];
  activeChart: ChartPayload | null;
  activeJob: JobSnapshot | null;
  acceleration?: AccelerationEvent | null;
  verifyingOnline?: boolean;
  polishBusy: boolean;
  walkthroughStagePreview?: boolean;
  initialSidebarTab?: "chart" | "generate";
  onPickTrack: () => void;
  onDropTrackFile: (file: File) => void;
  onPickOutputDir: () => void;
  onOutputDirChange: (dir: string) => void;
  onBpmOverrideChange: (bpm: number | null) => void;
  onUpdatePrefs: (patch: Partial<Omit<DesktopPrefs, "settings">>) => void;
  onUpdateSettings: (patch: Partial<DesktopSettings>) => void;
  onStartGenerate: () => void;
  onCancelJob: () => void;
  onInstallOfflineEngine?: (
    backend: AccelerationBackend,
    downloadPreset?: "fast" | "champion",
  ) => void;
  onOpenRecent: (chart: ChartPayload) => void;
  onRemoveRecent?: (chartId: string) => void;
  onClearRecent?: () => void;
  onPolish: (payload: PolishPayload) => Promise<void>;
  onSaveChart: (chart: ChartPayload) => void;
  onOpenFolder: (chart: ChartPayload) => void;
  onExportZip: (chart: ChartPayload, fallbackTrigger: (() => void) | null) => void;
  onRegenerateChart: (chart: ChartPayload) => void;
  onNavigate: (view: ActiveView) => void;
  onToast: (text: string, tone?: "info" | "success" | "warning" | "error") => void;
}

function buildStages(activeJob: JobSnapshot | null): JobStageState[] {
  if (activeJob?.stages && activeJob.stages.length > 0) {
    return activeJob.stages;
  }
  const curIdx = activeJob
    ? STAGE_ORDER.findIndex((s) => s.id === activeJob.stage)
    : -1;
  return STAGE_ORDER.map((s, idx) => ({
    id: s.id,
    label: s.label,
    status:
      activeJob?.status === "done"
        ? "done"
        : idx < curIdx
          ? "done"
          : idx === curIdx
            ? activeJob?.status === "error"
              ? "error"
              : "active"
            : "pending",
    progress: idx < curIdx ? 1 : idx === curIdx ? activeJob?.progress ?? 0 : 0,
  }));
}

export interface StudioGenerateConfig {
  runMode: RunMode;
  preset: QualityPreset;
  difficulties: ReadonlyArray<DifficultyName>;
  bpmOverride: number | null;
}

export function isStudioGenerateDirty(
  baseline: StudioGenerateConfig | null,
  current: StudioGenerateConfig,
): boolean {
  if (!baseline) return false;
  if (baseline.runMode !== current.runMode) return true;
  if (baseline.bpmOverride !== current.bpmOverride) return true;
  if (current.runMode === "offline" && baseline.preset !== current.preset) {
    return true;
  }
  if (baseline.difficulties.length !== current.difficulties.length) return true;
  for (let i = 0; i < baseline.difficulties.length; i++) {
    if (baseline.difficulties[i] !== current.difficulties[i]) return true;
  }
  return false;
}

export function resolveSidebarPrimaryCtaOwnership(
  stageReady: boolean,
  sidebarTab: "chart" | "generate",
  generateDirty: boolean,
  stagePhase: StagePhase,
): boolean {
  if (!stageReady || sidebarTab !== "generate" || !generateDirty) {
    return false;
  }
  // Stage Pause & Results always keep their primary #2563EB CTA; sidebar yields.
  return stagePhase !== "paused" && stagePhase !== "results";
}

export function resolveTrackCoverUrl(
  stageState: "empty" | "loaded" | "generating" | "ready",
  activeChart: ChartPayload | null,
  track: TrackMetadata,
): string {
  if (stageState === "ready" && activeChart) {
    return activeChart.song_dir
      ? activeChart.cover_url || ""
      : activeChart.cover_url || track.cover_url || "";
  }
  return track.cover_url || "";
}

export function StudioView({
  prefs,
  models,
  track,
  outputDir,
  bpmOverride,
  recent,
  activeChart,
  activeJob,
  acceleration = null,
  verifyingOnline = false,
  polishBusy,
  walkthroughStagePreview = false,
  initialSidebarTab = "chart",
  onPickTrack,
  onDropTrackFile,
  onPickOutputDir,
  onOutputDirChange,
  onBpmOverrideChange,
  onUpdatePrefs,
  onUpdateSettings,
  onStartGenerate,
  onCancelJob,
  onInstallOfflineEngine,
  onOpenRecent,
  onRemoveRecent,
  onClearRecent,
  onPolish,
  onSaveChart,
  onOpenFolder,
  onExportZip,
  onRegenerateChart,
  onNavigate,
  onToast,
}: StudioViewProps) {
  const [dragOver, setDragOver] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [recentMenuOpen, setRecentMenuOpen] = useState(false);
  const [showAllRecent, setShowAllRecent] = useState(false);
  const [playMode, setPlayMode] = useState<StudioPlayMode>("watch");
  const [selectedDiff, setSelectedDiff] = useState<DifficultyName>("Hard");

  // Warm the lazy ChartPreviewer chunk as soon as a track or chart enters Studio
  useEffect(() => {
    if (track || activeJob || activeChart) {
      void lazyChartPreviewer.load().catch(() => {});
    }
  }, [track, activeJob, activeChart]);
  const [offlineInstallGpu, setOfflineInstallGpu] = useState(false);
  const [sidebarTab, setSidebarTab] = useState<"chart" | "generate">(
    initialSidebarTab,
  );
  const [stagePhase, setStagePhase] = useState<StagePhase>("before");
  const [chartBaseline, setChartBaseline] = useState<StudioGenerateConfig | null>(
    null,
  );
  const downloadZipRef = useRef<(() => void) | null>(null);
  const lastChartIdRef = useRef<string | null>(activeChart?.id ?? null);
  const advancedSectionRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (
      !advancedOpen ||
      typeof window === "undefined" ||
      typeof window.requestAnimationFrame !== "function"
    ) {
      return;
    }
    const raf = window.requestAnimationFrame(() => {
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
      advancedSectionRef.current?.scrollIntoView?.({
        block: "nearest",
        behavior: reduced ? "auto" : "smooth",
      });
    });
    return () => {
      if (typeof window.cancelAnimationFrame === "function") {
        window.cancelAnimationFrame(raf);
      }
    };
  }, [advancedOpen]);

  const isGenerating =
    activeJob !== null && activeJob.status === "running";
  const hw = models?.hardware ?? null;
  const offlineEngineInstalled = hw?.offline_engine_installed !== false;
  const runMode: RunMode =
    prefs.settings.run_mode ?? (offlineEngineInstalled ? "offline" : "online");
  const isOnlineMode = runMode === "online";
  const needsOfflineInstall = !isOnlineMode && !offlineEngineInstalled;
  const accelRunning =
    acceleration !== null &&
    (acceleration.status === "running" || acceleration.status === "relaunching");
  const onlineDurationTooLong =
    isOnlineMode && track !== null && track.duration_sec > 360;

  const stageState: "empty" | "loaded" | "generating" | "ready" = isGenerating
    ? "generating"
    : activeChart
      ? "ready"
      : track
        ? "loaded"
        : "empty";

  // USB Dance Pad support when actively in Play Along view
  useDancePadGamepad(stageState === "ready" && playMode === "play");

  const readyByPreset = useMemo(() => {
    const map: Record<string, boolean> = {};
    for (const p of models?.presets ?? []) {
      map[p.key] = p.ready;
    }
    return map;
  }, [models]);

  const activePresetReady = readyByPreset[prefs.settings.preset] ?? true;
  const outputMissing = outputDir.trim().length === 0;
  const canGenerate =
    canStartGeneration(track?.audio_path ?? "") &&
    !isGenerating &&
    !verifyingOnline &&
    !needsOfflineInstall &&
    !onlineDurationTooLong;
  const canRegenerate =
    Boolean(activeChart && (activeChart.audio_path || track?.audio_path)) &&
    !isGenerating &&
    !verifyingOnline &&
    !needsOfflineInstall &&
    !onlineDurationTooLong;

  const selectedDiffs: DifficultyName[] = useMemo(
    () =>
      Array.isArray(prefs.settings.difficulties) &&
      prefs.settings.difficulties.length > 0
        ? prefs.settings.difficulties
        : [...ALL_DIFFICULTIES],
    [prefs.settings.difficulties],
  );
  const allDiffsSelected = selectedDiffs.length === ALL_DIFFICULTIES.length;

  const currentGenerateConfig: StudioGenerateConfig = useMemo(
    () => ({
      runMode,
      preset: prefs.settings.preset,
      difficulties: selectedDiffs,
      bpmOverride,
    }),
    [bpmOverride, prefs.settings.preset, runMode, selectedDiffs],
  );

  // Auto-open Chart tab and capture generation baseline whenever a new chart loads.
  useEffect(() => {
    const nextId = activeChart?.id ?? null;
    if (nextId !== lastChartIdRef.current) {
      lastChartIdRef.current = nextId;
      setStagePhase("before");
      if (nextId) {
        setSidebarTab("chart");
        setChartBaseline({
          runMode,
          preset: prefs.settings.preset,
          difficulties: [...selectedDiffs],
          bpmOverride,
        });
      } else {
        setChartBaseline(null);
      }
    } else if (nextId && chartBaseline === null) {
      setChartBaseline({
        runMode,
        preset: prefs.settings.preset,
        difficulties: [...selectedDiffs],
        bpmOverride,
      });
    }
  }, [
    activeChart?.id,
    bpmOverride,
    chartBaseline,
    prefs.settings.preset,
    runMode,
    selectedDiffs,
  ]);

  const generateDirty =
    stageState === "ready" &&
    isStudioGenerateDirty(chartBaseline, currentGenerateConfig);

  const sidebarOwnsPrimaryCta = resolveSidebarPrimaryCtaOwnership(
    stageState === "ready",
    sidebarTab,
    generateDirty,
    stagePhase,
  );

  const handleResetGenerateSettings = () => {
    if (!chartBaseline) return;
    onUpdateSettings({
      run_mode: chartBaseline.runMode,
      preset: chartBaseline.preset,
      difficulties: [...chartBaseline.difficulties],
    });
    onBpmOverrideChange(chartBaseline.bpmOverride);
  };

  const defaultStageDifficulty: DifficultyName = useMemo(() => {
    if (!activeChart || activeChart.difficulties.length === 0) return "Hard";
    return (
      activeChart.difficulties.find((d) => d.name === "Hard")?.name ??
      activeChart.difficulties[activeChart.difficulties.length - 1].name
    );
  }, [activeChart]);

  const toggleDifficulty = (name: DifficultyName) => {
    const exists = selectedDiffs.includes(name);
    if (exists && selectedDiffs.length === 1) return;
    const next = exists
      ? selectedDiffs.filter((d) => d !== name)
      : ALL_DIFFICULTIES.filter((d) => d === name || selectedDiffs.includes(d));
    onUpdateSettings({ difficulties: next });
  };

  const selectedDifficultySummary = useMemo(() => {
    if (!activeChart) return undefined;
    return (
      activeChart.difficulties.find((d) => d.name === selectedDiff) ??
      activeChart.difficulties[activeChart.difficulties.length - 1]
    );
  }, [activeChart, selectedDiff]);

  const stages = useMemo(() => buildStages(activeJob), [activeJob]);

  const qualityOptions = useMemo(() => {
    const opts: Array<{
      id: QualityPreset;
      label: string;
      tag: string;
      detail: string;
    }> = [
      {
        id: "fast",
        label: "Fast",
        tag: "Quicker",
        detail: "Builds charts faster with a smaller download.",
      },
      {
        id: "champion",
        label: "Best",
        tag: "Top quality",
        detail: "Highest chart quality; takes longer to generate.",
      },
    ];
    const hasCustomPreset =
      prefs.settings.preset === "custom" ||
      Boolean(prefs.settings.onset_model_path.trim()) ||
      Boolean(prefs.settings.arrow_model_path.trim());
    if (hasCustomPreset) {
      opts.push({
        id: "custom",
        label: "Custom",
        tag: "Local .pt",
        detail: "Uses your own custom timing and step models.",
      });
    }
    return opts;
  }, [
    prefs.settings.preset,
    prefs.settings.onset_model_path,
    prefs.settings.arrow_model_path,
  ]);

  const showChartInspector = stageState === "ready" && activeChart !== null && sidebarTab === "chart";
  const activeCoverUrl =
    activeChart && track
      ? resolveTrackCoverUrl(stageState, activeChart, track)
      : activeChart?.cover_url || track?.cover_url || "";

  return (
    <div
      role="tabpanel"
      id="workspace-panel-studio"
      aria-labelledby="workspace-tab-studio"
      className="flex-1 min-h-0 flex flex-col md:flex-row overflow-y-auto md:overflow-hidden sc-scroll"
    >
      {/* Left Pane: contextual 2-tab inspector (Chart | Generate when chart ready; pure Generate before) */}
      <aside className="w-full md:w-[296px] lg:w-[304px] shrink-0 border-b md:border-b-0 md:border-r border-white/[0.08] bg-[#0C1019] p-4 [@media(max-height:700px)]:p-3 flex flex-col gap-4 [@media(max-height:700px)]:gap-2.5 md:overflow-y-auto sc-scroll">
        {stageState === "ready" && activeChart && (
          <div className="relative flex items-center justify-between gap-2 pb-3 [@media(max-height:700px)]:pb-2 border-b border-white/[0.08] shrink-0">
            <div
              role="tablist"
              aria-label="Sidebar mode"
              onKeyDown={(e) => {
                if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
                const order = ["chart", "generate"] as const;
                const cur = order.indexOf(sidebarTab);
                let nextIdx = -1;
                if (e.key === "ArrowRight") nextIdx = (cur + 1) % order.length;
                else if (e.key === "ArrowLeft") nextIdx = (cur - 1 + order.length) % order.length;
                else if (e.key === "Home") nextIdx = 0;
                else if (e.key === "End") nextIdx = order.length - 1;
                if (nextIdx < 0) return;
                e.preventDefault();
                setSidebarTab(order[nextIdx]);
                const tabs = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
                tabs[nextIdx]?.focus();
              }}
              className="inline-flex items-center gap-0.5 shrink-0"
            >
              <button
                id="studio-sidebar-tab-chart"
                type="button"
                role="tab"
                aria-selected={sidebarTab === "chart"}
                aria-controls={
                  sidebarTab === "chart" ? "studio-sidebar-panel-chart" : undefined
                }
                tabIndex={sidebarTab === "chart" ? 0 : -1}
                onClick={() => setSidebarTab("chart")}
                className={`h-7 px-2.5 rounded-lg text-xs cursor-pointer transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                  sidebarTab === "chart"
                    ? "bg-[#1E293B] font-semibold text-[#F8FAFC]"
                    : "bg-transparent font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06]"
                }`}
              >
                Chart
              </button>
              <button
                id="studio-sidebar-tab-generate"
                type="button"
                role="tab"
                aria-selected={sidebarTab === "generate"}
                aria-controls={
                  sidebarTab === "generate"
                    ? "studio-sidebar-panel-generate"
                    : undefined
                }
                tabIndex={sidebarTab === "generate" ? 0 : -1}
                onClick={() => setSidebarTab("generate")}
                className={`h-7 px-2.5 rounded-lg text-xs inline-flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                  sidebarTab === "generate"
                    ? "bg-[#1E293B] font-semibold text-[#F8FAFC]"
                    : "bg-transparent font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06]"
                }`}
              >
                <span>Generate</span>
                {generateDirty && (
                  <span
                    className="w-1.5 h-1.5 rounded-full bg-[#F59E0B] shrink-0"
                    aria-label="Unsaved generation changes"
                  />
                )}
              </button>
            </div>

            <div className="flex items-center gap-0.5 shrink-0">
              {recent.length > 0 && (
                <RecentChartsMenu
                  open={recentMenuOpen}
                  recent={recent}
                  activeChartId={activeChart.id}
                  disabled={isGenerating}
                  onToggle={() => setRecentMenuOpen((v) => !v)}
                  onClose={() => setRecentMenuOpen(false)}
                  onSelect={onOpenRecent}
                  onRemove={onRemoveRecent}
                  onClear={onClearRecent}
                />
              )}
              <button
                type="button"
                onClick={onPickTrack}
                className="h-7 px-2 rounded-lg border border-transparent bg-transparent hover:bg-white/[0.06] text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Change
              </button>
            </div>
          </div>
        )}

        {showChartInspector && activeChart ? (
          <div
            role="tabpanel"
            id="studio-sidebar-panel-chart"
            aria-labelledby="studio-sidebar-tab-chart"
            className="flex flex-col gap-4 [@media(max-height:700px)]:gap-2.5 min-w-0"
          >
            {/* Compact Track Identity */}
            <section data-walkthrough-target="track" className="flex items-center gap-2.5 min-w-0">
              {activeCoverUrl ? (
                <img
                  src={withTokenQuery(activeCoverUrl)}
                  alt=""
                  className="w-11 h-11 rounded-lg object-cover border border-white/[0.1] shrink-0"
                />
              ) : (
                <div className="w-11 h-11 rounded-lg bg-[#06080C] border border-white/[0.08] flex items-center justify-center shrink-0 text-[#94A3B8]">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                    <path d="M9 18V5l12-2v13" />
                    <circle cx="6" cy="18" r="3" />
                    <circle cx="18" cy="16" r="3" />
                  </svg>
                </div>
              )}
              <div className="min-w-0 flex-1">
                <div className="text-sm font-semibold text-[#F8FAFC] leading-snug break-words">
                  {activeChart.title || track?.title || track?.filename}
                </div>
                {(activeChart.artist || track?.artist)?.trim() && (
                  <div className="text-xs text-[#94A3B8] truncate">
                    {activeChart.artist || track?.artist}
                  </div>
                )}
                <div className="text-xs sc-mono text-[#94A3B8] tabular-nums">
                  {Math.round(activeChart.bpm)} BPM
                  {track?.duration_sec
                    ? ` · ${formatDurationSec(track.duration_sec)}`
                    : ""}
                </div>
              </div>
            </section>

            {/* Groove Radar & Stats synced live to stage active difficulty */}
            <div className="pt-3 [@media(max-height:700px)]:pt-2 border-t border-white/[0.08]">
              <GrooveRadar
                sidebar
                difficulty={selectedDifficultySummary}
                playabilityErrors={activeChart.playability_errors}
              />
            </div>

            {/* Output & Metadata Actions (Save / Open Folder + .ZIP, Edit Info) */}
            <div className="pt-3 [@media(max-height:700px)]:pt-2 border-t border-white/[0.08]">
              <QuickPolish
                sidebar
                hideRegenerate
                chart={activeChart}
                busy={polishBusy}
                onPolish={onPolish}
                onSaveChart={() => onSaveChart(activeChart)}
                onOpenFolder={() => onOpenFolder(activeChart)}
                onExportZip={() => onExportZip(activeChart, downloadZipRef.current)}
              />
            </div>
          </div>
        ) : (
        <div
          role={stageState === "ready" && activeChart ? "tabpanel" : undefined}
          id={
            stageState === "ready" && activeChart
              ? "studio-sidebar-panel-generate"
              : undefined
          }
          aria-labelledby={
            stageState === "ready" && activeChart
              ? "studio-sidebar-tab-generate"
              : undefined
          }
          className="min-w-0 flex flex-col"
        >
        <fieldset
          disabled={isGenerating}
          aria-disabled={isGenerating}
          className={`min-w-0 border-0 p-0 m-0 flex flex-col gap-4 [@media(max-height:700px)]:gap-2.5 transition-opacity ${
            isGenerating ? "opacity-55 select-none" : ""
          }`}
        >
        {/* 1. Track */}
        <section data-walkthrough-target="track" className="space-y-2">
          {stageState !== "ready" && (
            <div className="relative flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-[#94A3B8]">Track</span>
              {(track || (recent.length > 0 && stageState !== "empty")) && (
                <div className="flex items-center gap-0.5 shrink-0">
                  {recent.length > 0 && stageState !== "empty" && (
                    <RecentChartsMenu
                      open={recentMenuOpen}
                      recent={recent}
                      activeChartId={activeChart?.id ?? null}
                      disabled={isGenerating}
                      onToggle={() => setRecentMenuOpen((v) => !v)}
                      onClose={() => setRecentMenuOpen(false)}
                      onSelect={onOpenRecent}
                      onRemove={onRemoveRecent}
                      onClear={onClearRecent}
                    />
                  )}
                  {track && (
                    <button
                      type="button"
                      onClick={onPickTrack}
                      className="h-7 px-2 rounded-lg border border-transparent bg-transparent hover:bg-white/[0.06] text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:pointer-events-none transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Change
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
          {track ? (
            (() => {
              const trackCoverUrl = resolveTrackCoverUrl(
                stageState,
                activeChart,
                track,
              );
              return (
                <div className="rounded-xl border border-white/[0.08] bg-[#131927]/75 p-2.5 flex items-center gap-2.5 min-w-0">
                  {trackCoverUrl ? (
                    <img
                      src={withTokenQuery(trackCoverUrl)}
                      alt=""
                      className="w-11 h-11 rounded-lg object-cover border border-white/[0.1] shrink-0"
                    />
                  ) : (
                    <div className="w-11 h-11 rounded-lg bg-[#06080C] border border-white/[0.08] flex items-center justify-center shrink-0 text-[#94A3B8]">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                        <path d="M9 18V5l12-2v13" />
                        <circle cx="6" cy="18" r="3" />
                        <circle cx="18" cy="16" r="3" />
                      </svg>
                    </div>
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-semibold text-[#F8FAFC] truncate">
                      {track.title || track.filename}
                    </div>
                    {track.artist?.trim() && (
                      <div className="text-xs text-[#94A3B8] truncate">
                        {track.artist}
                      </div>
                    )}
                    <div className="text-xs sc-mono text-[#94A3B8] tabular-nums">
                      {track.format.toUpperCase()} · {formatDurationSec(track.duration_sec)}
                    </div>
                  </div>
                </div>
              );
            })()
          ) : (
            <div className="rounded-xl border border-white/[0.08] bg-[#06080C]/75 px-3 py-2 flex items-center justify-between gap-2 min-w-0">
              <div className="flex items-center gap-2 min-w-0">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.9"
                  aria-hidden="true"
                  className="text-[#94A3B8] shrink-0"
                >
                  <path d="M9 18V5l12-2v13" />
                  <circle cx="6" cy="18" r="3" />
                  <circle cx="18" cy="16" r="3" />
                </svg>
                <span className="text-xs text-[#94A3B8] truncate">
                  No track selected
                </span>
              </div>
              <button
                type="button"
                onClick={onPickTrack}
                className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] inline-flex items-center justify-center shrink-0 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Browse
              </button>
            </div>
          )}
        </section>

        {/* 2 & 3. Mode + Difficulties + Quality */}
        <div
          data-walkthrough-target="options"
          className="space-y-4 [@media(max-height:700px)]:space-y-2.5"
        >
        <section className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">Run Mode</span>
            <span className="text-xs sc-mono text-[#94A3B8]">
              {isOnlineMode ? "stepcov.net" : offlineEngineInstalled ? "On this PC" : "Setup needed"}
            </span>
          </div>
          <div
            role="group"
            aria-label="Run mode"
            className="grid grid-cols-2 gap-1 rounded-xl border border-white/[0.1] bg-[#06080C] p-1"
          >
            <button
              type="button"
              aria-pressed={isOnlineMode}
              onClick={() => onUpdateSettings({ run_mode: "online" })}
              className={
                isOnlineMode
                  ? "h-8 rounded-lg bg-[#1E293B] border border-white/[0.18] text-[#F8FAFC] text-xs font-semibold cursor-pointer transition inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                  : "h-8 rounded-lg border border-transparent text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.05] text-xs font-medium cursor-pointer transition inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              }
            >
              Online
            </button>
            <button
              type="button"
              aria-pressed={!isOnlineMode}
              onClick={() => onUpdateSettings({ run_mode: "offline" })}
              className={
                !isOnlineMode
                  ? "h-8 rounded-lg bg-[#1E293B] border border-white/[0.18] text-[#F8FAFC] text-xs font-semibold cursor-pointer transition inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
                  : "h-8 rounded-lg border border-transparent text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.05] text-xs font-medium cursor-pointer transition inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10"
              }
            >
              Offline
            </button>
          </div>
        </section>

        <section className="space-y-2">
          <div className="min-h-[28px] flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">
              {stageState === "ready" ? "Difficulties to build" : "Difficulties"}
            </span>
            {!allDiffsSelected && (
              <button
                type="button"
                onClick={() =>
                  onUpdateSettings({ difficulties: [...ALL_DIFFICULTIES] })
                }
                className="h-7 px-2 rounded-lg text-xs font-medium text-[#7DD3FC] hover:bg-white/[0.06] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                All
              </button>
            )}
          </div>
          <div
            role="group"
            aria-label={stageState === "ready" ? "Difficulties to build" : "Difficulties"}
            className="flex flex-wrap gap-1.5"
          >
            {ALL_DIFFICULTIES.map((name) => {
              const active = selectedDiffs.includes(name);
              const tone = DIFF_PILL_STYLES[name];
              return (
                <button
                  key={name}
                  type="button"
                  aria-pressed={active}
                  onClick={() => toggleDifficulty(name)}
                  className={
                    active
                      ? `h-7 px-2.5 rounded-lg border text-xs cursor-pointer transition whitespace-nowrap inline-flex items-center justify-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${tone.active}`
                      : "h-7 px-2.5 rounded-lg border border-white/[0.1] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-[#F8FAFC] text-xs font-medium cursor-pointer transition whitespace-nowrap inline-flex items-center justify-center gap-1.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  }
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                      active ? tone.dotClass : "bg-[#94A3B8]/35"
                    }`}
                    aria-hidden="true"
                  />
                  <span>{name}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* 3. Quality / Online info */}
        {isOnlineMode ? (
          <section className="rounded-xl border border-white/[0.08] bg-[#06080C]/80 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[#F8FAFC]">
                Online · Fast
              </span>
              <span className="text-xs sc-mono text-[#7DD3FC]">
                {allDiffsSelected
                  ? "All 5 difficulties"
                  : `${selectedDiffs.length} ${selectedDiffs.length === 1 ? "difficulty" : "difficulties"}`}
              </span>
            </div>
            <p className="text-xs leading-relaxed text-[#94A3B8]">
              Makes your chart online via stepcov.net with no downloads (up to 25 MB / 6 min). We never save your audio.
            </p>
            {onlineDurationTooLong && (
              <div
                role="status"
                className="rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-2.5 py-2 text-xs text-[#FBBF24] space-y-1.5"
              >
                <div>Tracks over 6 minutes require Offline mode.</div>
                <button
                  type="button"
                  onClick={() => onUpdateSettings({ run_mode: "offline" })}
                  className="rounded text-xs font-semibold text-[#FDE68A] underline underline-offset-2 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Switch to Offline
                </button>
              </div>
            )}
          </section>
        ) : (
        <section className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">Quality</span>
            {offlineEngineInstalled && !activePresetReady && (
              <button
                type="button"
                onClick={() => onNavigate("models")}
                className="h-7 px-2.5 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 hover:border-[#F59E0B]/70 text-xs font-medium text-[#FBBF24] inline-flex items-center justify-center cursor-pointer disabled:pointer-events-none transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Models
              </button>
            )}
          </div>
          <div
            className={`grid gap-2 ${
              qualityOptions.length === 3 ? "grid-cols-3" : "grid-cols-2"
            }`}
          >
            {qualityOptions.map((opt) => {
              const active = prefs.settings.preset === opt.id;
              const ready =
                opt.id === "custom"
                  ? true
                  : models !== null
                    ? (readyByPreset[opt.id] ?? false)
                    : null;
              return (
                <Tooltip
                  key={opt.id}
                  side="bottom"
                  className="flex min-w-0"
                  label={opt.label}
                  badge={
                    ready === true
                      ? { text: "Ready", tone: "emerald" }
                      : ready === false
                        ? { text: "Auto-downloads", tone: "cyan" }
                        : undefined
                  }
                  content={opt.detail}
                >
                  <button
                    type="button"
                    aria-pressed={active}
                    onClick={() => onUpdateSettings({ preset: opt.id })}
                    className={
                      active
                        ? "w-full px-2.5 py-2 rounded-xl border border-white/[0.22] bg-[#1E293B] text-left cursor-pointer transition min-w-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                        : "w-full px-2.5 py-2 rounded-xl border border-white/[0.08] bg-[#06080C]/80 hover:border-white/[0.18] text-left cursor-pointer transition min-w-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    }
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <span
                        className={`text-xs font-semibold truncate ${
                          active ? "text-[#F8FAFC]" : "text-[#CBD5E1]"
                        }`}
                      >
                        {opt.label}
                      </span>
                      {ready === true && (
                        <svg
                          width="13"
                          height="13"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke={active ? "#10B981" : "#64748B"}
                          strokeWidth="2.5"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          className="shrink-0"
                          aria-hidden="true"
                        >
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      )}
                      {ready === false && (
                        <svg
                          width="13"
                          height="13"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="#94A3B8"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          className="shrink-0"
                          aria-hidden="true"
                        >
                          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                          <polyline points="7 10 12 15 17 10" />
                          <line x1="12" y1="15" x2="12" y2="3" />
                        </svg>
                      )}
                    </div>
                    <div className="mt-0.5 text-xs text-[#94A3B8] truncate">
                      {opt.tag}
                    </div>
                  </button>
                </Tooltip>
              );
            })}
          </div>
        </section>
        )}
        </div>

        {/* 4. Generate / Regenerate CTA or Offline Engine Setup Card */}
        <div data-walkthrough-target="generate" className="pt-1">
          {needsOfflineInstall ? (
            <div className="rounded-xl border border-[#38BDF8]/35 bg-[#0A1120] p-3 space-y-2.5">
              <div className="text-xs font-semibold text-[#F8FAFC]">
                Download for Offline Run
              </div>
              <p className="text-xs leading-relaxed text-[#94A3B8]">
                Downloads the offline chart engine and the{" "}
                {prefs.settings.preset === "champion" ? "Best" : "Fast"} model so you can make unlimited charts and batch packs on this PC.
              </p>
              {hw?.nvidia_gpu_name && (
                <label className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border border-white/[0.08] bg-[#06080C] text-xs text-[#CBD5E1] cursor-pointer select-none">
                  <span className="truncate">
                    Include NVIDIA GPU ({hw.nvidia_gpu_name.replace(/^NVIDIA\s+/i, "")})
                  </span>
                  <input
                    type="checkbox"
                    checked={offlineInstallGpu}
                    onChange={(e) => setOfflineInstallGpu(e.target.checked)}
                    className="w-3.5 h-3.5 shrink-0 rounded accent-[#2563EB] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
                  />
                </label>
              )}
              {accelRunning && acceleration && (
                <div className="space-y-1">
                  <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                    <div
                      className="h-full bg-[#38BDF8] rounded-full animate-pulse transition-all"
                      style={{
                        width: `${Math.max(15, Math.round(acceleration.progress * 100))}%`,
                      }}
                    />
                  </div>
                  <div className="text-xs sc-mono text-[#94A3B8]">
                    {acceleration.message}
                  </div>
                </div>
              )}
              {hw?.can_install_offline_engine && onInstallOfflineEngine ? (
                <button
                  type="button"
                  disabled={accelRunning}
                  onClick={() =>
                    onInstallOfflineEngine(
                      offlineInstallGpu ? "offline_cuda" : "offline_cpu",
                      prefs.settings.preset === "champion" ? "champion" : "fast",
                    )
                  }
                  className={`w-full h-9 px-3 rounded-lg text-xs font-semibold flex items-center justify-center cursor-pointer disabled:opacity-45 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    stageState !== "ready" || sidebarOwnsPrimaryCta
                      ? "btn-accent text-white focus-visible:ring-offset-1 focus-visible:ring-offset-[#0A1120]"
                      : "bg-[#1E293B] border border-white/[0.16] hover:border-white/[0.28] text-[#F8FAFC]"
                  }`}
                >
                  {accelRunning
                    ? "Installing Offline Engine…"
                    : `Install Offline Engine + ${prefs.settings.preset === "champion" ? "Best" : "Fast"}`}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onNavigate("models")}
                  className="w-full h-9 px-3 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-white/[0.28] hover:bg-white/[0.06] text-xs font-semibold text-[#F8FAFC] flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Open Offline Setup in Models
                </button>
              )}
            </div>
          ) : stageState === "ready" && activeChart ? (
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                {generateDirty && (
                  <button
                    type="button"
                    onClick={handleResetGenerateSettings}
                    className="h-10 px-3 rounded-xl border border-white/[0.12] bg-transparent hover:bg-white/[0.06] text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] cursor-pointer transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Reset
                  </button>
                )}
                <button
                  type="button"
                  disabled={!canRegenerate}
                  onClick={() => onRegenerateChart(activeChart)}
                  className={`flex-1 h-10 px-4 rounded-xl text-sm font-semibold flex items-center justify-center gap-2 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    sidebarOwnsPrimaryCta
                      ? "btn-accent text-white focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
                      : "bg-[#1E293B] border border-white/[0.16] hover:border-white/[0.28] text-[#F8FAFC]"
                  }`}
                >
                  <span>
                    {verifyingOnline
                      ? "Verifying…"
                      : generateDirty
                        ? "Apply & regenerate"
                        : "Regenerate"}
                  </span>
                </button>
              </div>
            </div>
          ) : (
          <button
            type="button"
            disabled={!canGenerate}
            onClick={onStartGenerate}
            className="w-full h-10 px-4 rounded-xl btn-accent text-sm font-semibold flex items-center justify-center gap-2 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed disabled:filter-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
          >
            <span>
              {verifyingOnline
                ? "Verifying…"
                : isGenerating
                  ? "Generating…"
                  : isOnlineMode
                    ? "Generate Online"
                    : "Generate"}
            </span>
          </button>
          )}
          {isGenerating && (
            <div
              role="note"
              className="mt-2 flex items-center justify-center gap-1.5 text-xs text-[#94A3B8]"
            >
              <svg
                width="11"
                height="11"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                aria-hidden="true"
              >
                <rect x="3" y="11" width="18" height="11" rx="2" />
                <path d="M7 11V7a5 5 0 0 1 10 0v4" />
              </svg>
              <span>Options locked while generating</span>
            </div>
          )}
        </div>

        {/* 5. Collapsible Advanced overrides (Auto-save folder, Remember folder, BPM) */}
        <section className="pt-2 border-t border-white/[0.06]">
          <button
            type="button"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((v) => !v)}
            className="w-[calc(100%+12px)] -mx-1.5 px-1.5 min-h-[32px] rounded-lg flex items-center justify-between gap-2 py-1.5 text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <span className="inline-flex items-center gap-1.5">
              <svg
                width="12"
                height="12"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                aria-hidden="true"
                className={`transition-transform duration-150 ${advancedOpen ? "rotate-90" : ""}`}
              >
                <polyline points="9 18 15 12 9 6" />
              </svg>
              <span>Advanced</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              {!outputMissing && (
                <span className="px-1.5 py-0.5 rounded bg-[#38BDF8]/15 border border-[#38BDF8]/35 text-xs sc-mono text-[#7DD3FC] leading-none">
                  Auto-save
                </span>
              )}
              {bpmOverride !== null && (
                <span className="px-1.5 py-0.5 rounded bg-[#38BDF8]/15 border border-[#38BDF8]/35 text-xs sc-mono text-[#7DD3FC] leading-none tabular-nums">
                  {bpmOverride} BPM
                </span>
              )}
            </span>
          </button>

          {advancedOpen && (
            <div
              ref={advancedSectionRef}
              className="pt-2.5 [@media(max-height:700px)]:pt-2 space-y-3 [@media(max-height:700px)]:space-y-2 scroll-mb-3"
            >
              <div className="space-y-1.5">
                <Tooltip
                  side="right"
                  className="inline-flex"
                  content="Automatically save generated songs here instead of clicking Save after previewing."
                >
                  <label htmlFor="studio-output-dir" className="block text-xs text-[#CBD5E1]">
                    Auto-save folder
                  </label>
                </Tooltip>
                <div className="flex items-center gap-1.5">
                  <input
                    id="studio-output-dir"
                    type="text"
                    value={outputDir}
                    onChange={(e) => onOutputDirChange(e.target.value)}
                    placeholder="Off (save manually)"
                    aria-label="Auto-save output folder"
                    title={outputDir || undefined}
                    className="flex-1 min-w-0 h-8 px-2.5 rounded-lg border border-white/[0.1] bg-[#06080C] text-xs sc-mono text-[#E2E8F0] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  />
                  {!outputMissing && (
                    <button
                      type="button"
                      aria-label="Clear auto-save folder"
                      onClick={() => onOutputDirChange("")}
                      className="w-7 h-8 rounded-lg border border-white/[0.08] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      <svg
                        width="13"
                        height="13"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <line x1="18" y1="6" x2="6" y2="18" />
                        <line x1="6" y1="6" x2="18" y2="18" />
                      </svg>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={onPickOutputDir}
                    className="h-8 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs font-medium text-[#E2E8F0] shrink-0 cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Browse
                  </button>
                </div>
              </div>

              <Tooltip
                side="right"
                className="block"
                content="Keep this auto-save folder selected next time you open StepCOVNet."
              >
                <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
                  <span className="text-xs text-[#CBD5E1]">Remember output folder</span>
                  <span className="relative inline-flex items-center shrink-0">
                    <input
                      type="checkbox"
                      role="switch"
                      checked={prefs.remember_output_folder}
                      onChange={(e) =>
                        onUpdatePrefs({
                          remember_output_folder: e.target.checked,
                          saved_output_dir: e.target.checked ? outputDir.trim() : "",
                        })
                      }
                      className="peer sr-only"
                    />
                    <span
                      aria-hidden="true"
                      className="w-8 h-[18px] rounded-full border border-white/[0.14] bg-[#06080C] peer-checked:bg-[#2563EB] peer-checked:border-[#3B82F6] peer-focus-visible:ring-2 peer-focus-visible:ring-[#38BDF8]/70 peer-focus-visible:ring-offset-1 peer-focus-visible:ring-offset-[#0C1019] transition-colors"
                    />
                    <span
                      aria-hidden="true"
                      className="pointer-events-none absolute left-0.5 top-0.5 w-3.5 h-3.5 rounded-full bg-[#CBD5E1] peer-checked:bg-white peer-checked:translate-x-3.5 transition-transform"
                    />
                  </span>
                </label>
              </Tooltip>

              <div className="flex items-center justify-between gap-3">
                <label htmlFor="studio-bpm-override" className="text-xs text-[#CBD5E1]">
                  BPM Override
                </label>
                <div className="flex items-center gap-1">
                  <input
                    id="studio-bpm-override"
                    type="text"
                    inputMode="numeric"
                    value={bpmOverride ?? ""}
                    placeholder="Auto"
                    aria-label="BPM override"
                    onChange={(e) => {
                      const digits = e.target.value.replace(/[^0-9]/g, "").slice(0, 3);
                      if (!digits) {
                        onBpmOverrideChange(null);
                        return;
                      }
                      const parsed = Number.parseInt(digits, 10);
                      onBpmOverrideChange(parsed > 0 ? parsed : null);
                    }}
                    className="w-20 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-right text-[#F8FAFC] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  />
                  {bpmOverride !== null && (
                    <button
                      type="button"
                      aria-label="Clear BPM override"
                      onClick={() => onBpmOverrideChange(null)}
                      className="w-7 h-8 rounded-lg border border-white/[0.08] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      <svg
                        width="13"
                        height="13"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <line x1="18" y1="6" x2="6" y2="18" />
                        <line x1="6" y1="6" x2="18" y2="18" />
                      </svg>
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>
        </fieldset>
        </div>
        )}
      </aside>

      {/* Right Focal Stage (full-height chart runway on ready; scrollable on empty/loaded/generating) */}
      <main
        onDragOver={(e) => {
          e.preventDefault();
          if (!isGenerating) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (isGenerating) return;
          const file = e.dataTransfer.files[0];
          if (file) onDropTrackFile(file);
        }}
        className={`flex-none md:flex-1 min-w-0 md:min-h-0 bg-[#06080C] flex flex-col ${
          stageState === "ready"
            ? "min-h-[620px] md:overflow-y-auto sc-scroll p-3 lg:p-4"
            : "md:overflow-y-auto sc-scroll p-4 lg:p-6"
        } ${
          dragOver ? "ring-2 ring-inset ring-[#38BDF8]/60 bg-[#38BDF8]/[0.03]" : ""
        }`}
      >
        {walkthroughStagePreview && (stageState === "empty" || stageState === "loaded") ? (
          <div className="my-auto w-full min-h-[320px] lg:min-h-[420px] flex flex-col items-center justify-center">
            <WalkthroughStagePreview />
          </div>
        ) : (
          <>
        {stageState === "empty" && (
          <div className="my-auto w-full max-w-3xl mx-auto flex flex-col gap-6">
            <div
              data-walkthrough-target="stage"
              onClick={onPickTrack}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onPickTrack();
                }
              }}
              className={`group rounded-2xl border border-dashed px-6 py-10 lg:py-14 flex flex-col items-center justify-center gap-4 text-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                dragOver
                  ? "border-[#38BDF8]/75 bg-[#38BDF8]/[0.06]"
                  : "border-white/[0.16] hover:border-white/[0.28] bg-[#0C1019]/75 hover:bg-[#131927]/70"
              }`}
            >
              <div
                className={`w-12 h-12 rounded-2xl border flex items-center justify-center transition ${
                  dragOver
                    ? "bg-[#38BDF8]/12 border-[#38BDF8]/50 text-[#38BDF8]"
                    : "bg-[#131927] border-white/[0.12] group-hover:border-white/[0.24] text-[#CBD5E1] group-hover:text-[#F8FAFC]"
                }`}
              >
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                  <path d="M9 18V5l12-2v13" />
                  <circle cx="6" cy="18" r="3" />
                  <circle cx="18" cy="16" r="3" />
                </svg>
              </div>
              <div className="space-y-2">
                <div className="sc-display text-xl font-semibold tracking-[-0.02em] text-[#F8FAFC]">
                  Drop audio
                </div>
                <ul
                  className="flex flex-wrap items-center justify-center gap-1.5 list-none m-0 p-0"
                  aria-label="Supported audio formats"
                >
                  {AUDIO_FORMAT_PILLS.map((fmt) => (
                    <li
                      key={fmt}
                      className="px-2 py-0.5 rounded-md border border-white/[0.08] bg-[#06080C]/85 text-xs sc-mono text-[#94A3B8]"
                    >
                      {fmt}
                    </li>
                  ))}
                </ul>
              </div>
              <span className="mt-1 h-9 px-4 rounded-xl btn-accent text-xs font-semibold inline-flex items-center justify-center gap-1.5">
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  aria-hidden="true"
                >
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
                <span>Choose File</span>
              </span>
            </div>

            {recent.length > 0 && (
              <section className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[#94A3B8]">
                    Recent
                    {recent.length > 6 && !showAllRecent ? ` (${recent.length})` : ""}
                  </span>
                  <div className="flex items-center gap-2">
                    {recent.length > 6 && (
                      <button
                        type="button"
                        onClick={() => setShowAllRecent((v) => !v)}
                        className="rounded px-1 text-xs text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      >
                        {showAllRecent ? "Show fewer" : `Show all (${recent.length})`}
                      </button>
                    )}
                    {onClearRecent && (
                      <Tooltip
                        side="top"
                        content="Clear recent history (keeps all saved chart files on disk)."
                      >
                        <button
                          type="button"
                          onClick={onClearRecent}
                          className="h-7 px-2.5 rounded-lg border border-white/[0.1] bg-[#0C1019] hover:border-white/[0.22] text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                        >
                          Clear
                        </button>
                      </Tooltip>
                    )}
                  </div>
                </div>
                <div
                  className={
                    recent.length === 1
                      ? "grid grid-cols-1 max-w-md gap-2.5"
                      : "grid grid-cols-1 sm:grid-cols-2 gap-2.5"
                  }
                >
                  {(showAllRecent ? recent : recent.slice(0, 6)).map((item) => {
                    const levelCount = item.difficulties?.length ?? 0;
                    return (
                      <div
                        key={item.id}
                        className="rounded-xl border border-white/[0.08] bg-[#0C1019] hover:border-white/[0.18] hover:bg-[#131927] flex items-center min-w-0 transition"
                      >
                        <button
                          type="button"
                          onClick={() => onOpenRecent(item)}
                          className="flex-1 min-w-0 p-2.5 rounded-xl flex items-center gap-3 text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                        >
                          {item.cover_url ? (
                            <img
                              src={withTokenQuery(item.cover_url)}
                              alt=""
                              className="w-11 h-11 rounded-lg object-cover border border-white/[0.1] shrink-0"
                            />
                          ) : (
                            <div className="w-11 h-11 rounded-lg bg-[#06080C] border border-white/[0.08] shrink-0 flex items-center justify-center text-xs sc-mono text-[#CBD5E1] tabular-nums">
                              {Math.round(item.bpm)}
                            </div>
                          )}
                          <div className="min-w-0 flex-1 space-y-0.5">
                            <div className="text-xs font-semibold text-[#F8FAFC] truncate">
                              {item.title}
                            </div>
                            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 min-w-0">
                              <span className="text-xs sc-mono text-[#CBD5E1] tabular-nums shrink-0">
                                {Math.round(item.bpm)} BPM
                              </span>
                              {levelCount > 0 && (
                                <>
                                  <span className="text-xs text-[#94A3B8]" aria-hidden="true">
                                    ·
                                  </span>
                                  <span className="text-xs text-[#94A3B8] shrink-0">
                                    {levelCount} {levelCount === 1 ? "level" : "levels"}
                                  </span>
                                </>
                              )}
                              {item.saved === false && (
                                <span className="px-1.5 py-0.5 rounded bg-[#F59E0B]/12 border border-[#F59E0B]/30 text-xs sc-mono text-[#FBBF24] leading-none shrink-0">
                                  Unsaved
                                </span>
                              )}
                            </div>
                          </div>
                        </button>
                        {onRemoveRecent && (
                          <Tooltip
                            side="top"
                            content="Remove from Recent (keeps files on disk)."
                          >
                            <button
                              type="button"
                              aria-label={`Remove ${item.title} from recent`}
                              onClick={() => onRemoveRecent(item.id)}
                              className="mr-2 w-7 h-7 rounded-lg text-[#94A3B8] hover:text-[#FF8FA3] hover:bg-[#FF3B5C]/10 inline-flex items-center justify-center shrink-0 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                            >
                              <svg
                                width="13"
                                height="13"
                                viewBox="0 0 24 24"
                                fill="none"
                                stroke="currentColor"
                                strokeWidth="2.2"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                                aria-hidden="true"
                              >
                                <line x1="18" y1="6" x2="6" y2="18" />
                                <line x1="6" y1="6" x2="18" y2="18" />
                              </svg>
                            </button>
                          </Tooltip>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>
            )}
          </div>
        )}

        {stageState === "loaded" && track && (
          <div
            data-walkthrough-target="stage"
            className="my-auto w-full max-w-3xl mx-auto flex flex-col gap-5"
          >
            <div className="flex items-center gap-4 min-w-0">
              {track.cover_url ? (
                <img
                  src={withTokenQuery(track.cover_url)}
                  alt=""
                  className="w-20 h-20 rounded-2xl object-cover border border-white/[0.12] shrink-0 shadow-xl"
                />
              ) : (
                <div className="w-20 h-20 rounded-2xl bg-[#0C1019] border border-white/[0.1] flex items-center justify-center shrink-0 text-[#CBD5E1]">
                  <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
                    <path d="M9 18V5l12-2v13" />
                    <circle cx="6" cy="18" r="3" />
                    <circle cx="18" cy="16" r="3" />
                  </svg>
                </div>
              )}
              <div className="min-w-0 flex-1 space-y-1.5">
                <h1 className="text-2xl font-semibold text-[#F8FAFC] truncate tracking-tight">
                  {track.title || track.filename}
                </h1>
                {track.artist?.trim() && (
                  <div className="text-sm text-[#94A3B8] truncate">{track.artist}</div>
                )}
                <div className="flex flex-wrap items-center gap-2 text-xs sc-mono text-[#94A3B8]">
                  <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08]">
                    {track.format.toUpperCase()}
                  </span>
                  <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] tabular-nums">
                    {formatDurationSec(track.duration_sec)}
                  </span>
                  {track.sample_rate > 0 && (
                    <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] tabular-nums">
                      {(track.sample_rate / 1000).toFixed(1)} kHz
                    </span>
                  )}
                </div>
              </div>
            </div>

            <WaveformPlayer
              audioUrl={track.audio_url}
              titleSeed={track.audio_path}
              durationHintSec={track.duration_sec}
            />
          </div>
        )}
          </>
        )}

        {stageState === "generating" && activeJob && (
          <div
            data-walkthrough-target="stage"
            className="my-auto w-full max-w-3xl mx-auto flex flex-col gap-5"
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-3 min-w-0">
                <h1 className="text-lg font-semibold text-[#F8FAFC] truncate">
                  {track?.title || track?.filename || "Generating"}
                </h1>
                {activeJob.bpm !== null && (
                  <span className="px-2.5 py-0.5 rounded-full bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-xs sc-mono text-[#7DD3FC] font-semibold shrink-0 tabular-nums">
                    {Math.round(activeJob.bpm)} BPM
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <span className="text-xs sc-mono text-[#94A3B8] tabular-nums">
                  {formatDurationSec(activeJob.elapsed_sec)}
                </span>
                <button
                  type="button"
                  onClick={onCancelJob}
                  className="h-8 px-3 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-[#FF3B5C]/60 hover:text-[#FF8FA3] text-xs font-medium text-[#E2E8F0] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Cancel
                </button>
              </div>
            </div>

            <WaveformPlayer
              audioUrl={track?.audio_url ?? ""}
              titleSeed={track?.audio_path ?? activeJob.job_id}
              durationHintSec={track?.duration_sec ?? 0}
              sweepProgress={activeJob.progress}
              progressLabel={activeJob.message || "Working…"}
            />

            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-3 text-xs">
                <span
                  role="status"
                  className="inline-flex items-center gap-2 text-[#E2E8F0] font-medium min-w-0"
                >
                  <span
                    className="w-1.5 h-1.5 rounded-full bg-[#38BDF8] animate-pulse shrink-0"
                    aria-hidden="true"
                  />
                  <span
                    className="truncate"
                    title={activeJob.message || undefined}
                  >
                    {activeJob.message || "Working…"}
                  </span>
                </span>
                <span className="sc-mono text-[#94A3B8] tabular-nums shrink-0">
                  {Math.round(Math.max(0, Math.min(100, activeJob.progress * 100)))}%
                </span>
              </div>

              <div className="grid grid-cols-5 gap-2">
                {stages.map((st) => {
                  const cls =
                    st.status === "done"
                      ? "border-[#10B981]/45 bg-[#10B981]/10 text-[#34D399]"
                      : st.status === "active"
                        ? "border-[#38BDF8]/65 bg-[#38BDF8]/12 text-[#7DD3FC] animate-pulse"
                        : st.status === "error"
                          ? "border-[#FF3B5C]/60 bg-[#FF3B5C]/12 text-[#FF6B84]"
                          : "border-white/[0.07] bg-[#0C1019] text-[#94A3B8]";
                  return (
                    <div
                      key={st.id}
                      className={`px-2 py-2 rounded-xl border text-center text-xs font-medium truncate inline-flex items-center justify-center gap-1 ${cls}`}
                    >
                      {st.status === "done" && (
                        <svg
                          width="11"
                          height="11"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2.6"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          className="shrink-0"
                          aria-hidden="true"
                        >
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      )}
                      <span className="truncate">{st.label}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {stageState === "ready" && activeChart && (
          <div
            data-walkthrough-target="stage"
            className="flex-1 min-h-0 flex flex-col"
          >
            <LazyChunkBoundary
              resetKey={activeChart.id}
              label="chart player"
              onRetry={() => lazyChartPreviewer.reset()}
            >
              <Suspense
                fallback={
                  <div
                    role="status"
                    aria-live="polite"
                    className="flex-1 min-h-0 flex items-center justify-center rounded-2xl border border-white/[0.08] bg-[#06080C]"
                  >
                    <span className="text-xs text-[#94A3B8]">
                      Loading chart player…
                    </span>
                  </div>
                }
              >
                <ChartPreviewer
                  key={activeChart.id}
                  chartId={activeChart.id}
                  title={activeChart.title}
                  smText={activeChart.sm_text}
                  audioUrl={withTokenQuery(activeChart.audio_url)}
                  audioFilename={basename(activeChart.audio_path)}
                  bannerUrl={
                    activeChart.banner_url
                      ? withTokenQuery(activeChart.banner_url)
                      : undefined
                  }
                  backgroundUrl={
                    activeChart.bg_url
                      ? withTokenQuery(activeChart.bg_url)
                      : undefined
                  }
                  jacketUrl={
                    activeChart.cover_url
                      ? withTokenQuery(activeChart.cover_url)
                      : undefined
                  }
                  defaultDifficulty={defaultStageDifficulty}
                  playMode={playMode}
                  onPlayModeChange={setPlayMode}
                  onDifficultyChange={setSelectedDiff}
                  onStatusToast={(msg) => onToast(msg, "info")}
                  downloadTriggerRef={downloadZipRef}
                  hideDesktopExport
                  inlineLayout="studio"
                  primaryCtaYields={sidebarOwnsPrimaryCta}
                  onStagePhaseChange={setStagePhase}
                />
              </Suspense>
            </LazyChunkBoundary>
          </div>
        )}
      </main>
    </div>
  );
}
