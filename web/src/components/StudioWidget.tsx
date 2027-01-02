import { Suspense, useCallback, useEffect, useId, useRef, useState } from "react";
import { LazyChunkBoundary, createRetryableLazy } from "../lib/retryableLazy";
import ChartPreviewer, { type StudioPlayMode } from "./chart/ChartPreviewer";
import { TrackSwitcherMenu } from "./chart/TrackSwitcherMenu";
import { UploadComingSoonCard } from "./UploadComingSoonCard";
import type { GeneratedChartResult } from "./LiveGenerator";

const lazyLiveGenerator = createRetryableLazy(() => import("./LiveGenerator"));
const LiveGenerator = lazyLiveGenerator.Component;

export interface SampleTrackMeta {
  id: string;
  title: string;
  genre: string;
  bpm: number;
  durationSec: number;
  audioUrl: string;
  smUrl: string;
  bannerUrl?: string;
  backgroundUrl?: string;
  jacketUrl?: string;
  license: string;
}

export interface StudioWidgetProps {
  samples: SampleTrackMeta[];
  initialSmBySample: Record<string, string>;
}

const UPLOAD_ENABLED = import.meta.env.PUBLIC_UPLOAD_ENABLED === "true";

export interface StudioTrackState {
  uploadedTrack: GeneratedChartResult | null;
  viewingUploaded: boolean;
  sampleIdx: number;
}

export function selectStudioTrack(
  state: StudioTrackState,
  trackId: string,
  sampleIds: readonly string[],
): StudioTrackState {
  if (trackId === "__uploaded__") {
    return state.uploadedTrack
      ? { ...state, viewingUploaded: true }
      : state;
  }
  const nextIdx = sampleIds.indexOf(trackId);
  if (nextIdx < 0) return state;
  // Preserve uploadedTrack in session memory when switching to a sample track.
  return {
    ...state,
    viewingUploaded: false,
    sampleIdx: nextIdx,
  };
}

export default function StudioWidget({
  samples,
  initialSmBySample,
}: StudioWidgetProps) {
  const [tab, setTab] = useState<"studio" | "upload">("studio");
  const [uploadMounted, setUploadMounted] = useState(false);
  const [sampleIdx, setSampleIdx] = useState(0);
  const [playMode, setPlayMode] = useState<StudioPlayMode>("watch");
  const [isStudioPlaying, setIsStudioPlaying] = useState(false);
  const [stagePhase, setStagePhase] = useState<"before" | "playing" | "paused" | "results">("before");
  const [isDownloadingZip, setIsDownloadingZip] = useState(false);
  const [isGeneratingUpload, setIsGeneratingUpload] = useState(false);
  const [uploadedTrack, setUploadedTrack] =
    useState<GeneratedChartResult | null>(null);
  const [viewingUploaded, setViewingUploaded] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [mobileOptionsOpen, setMobileOptionsOpen] = useState(false);
  const mobileOptionsMenuId = useId();
  const mobileOptionsBtnRef = useRef<HTMLButtonElement | null>(null);
  const downloadZipRef = useRef<(() => void) | null>(null);
  const uploadedUrlRef = useRef<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const replaceUploadedTrack = (next: GeneratedChartResult | null) => {
    const prevUrl = uploadedUrlRef.current;
    if (prevUrl) {
      URL.revokeObjectURL(prevUrl);
      uploadedUrlRef.current = null;
    }
    if (!next) {
      setUploadedTrack(null);
      setViewingUploaded(false);
      return;
    }
    if (next.audioBlob) {
      const ownedUrl = URL.createObjectURL(next.audioBlob);
      uploadedUrlRef.current = ownedUrl;
      setUploadedTrack({ ...next, audioUrl: ownedUrl });
    } else {
      setUploadedTrack(next);
    }
    setViewingUploaded(true);
  };

  useEffect(() => {
    return () => {
      if (uploadedUrlRef.current) {
        URL.revokeObjectURL(uploadedUrlRef.current);
        uploadedUrlRef.current = null;
      }
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
        toastTimerRef.current = null;
      }
    };
  }, []);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      toastTimerRef.current = null;
      setToast((cur) => (cur === msg ? null : cur));
    }, 3000);
  }, []);

  const openUploadTab = useCallback(() => {
    setMobileOptionsOpen(false);
    setUploadMounted(true);
    setTab("upload");
  }, []);

  useEffect(() => {
    window.addEventListener("stepcovnet:open-upload", openUploadTab);
    return () =>
      window.removeEventListener("stepcovnet:open-upload", openUploadTab);
  }, [openUploadTab]);

  const activeSample = samples[sampleIdx] ?? samples[0];
  const activeUploaded = viewingUploaded ? uploadedTrack : null;
  const previewTitle = activeUploaded ? activeUploaded.title : activeSample.title;
  const previewSm = activeUploaded
    ? activeUploaded.smText
    : (initialSmBySample[activeSample.id] ?? "");
  const previewAudioUrl = activeUploaded
    ? activeUploaded.audioUrl
    : activeSample.audioUrl;
  const previewAudioFilename = activeUploaded
    ? activeUploaded.audioFilename
    : (activeSample.audioUrl.split("/").pop() ?? `${activeSample.id}.mp3`);
  const fullStageTracks = [
    ...(uploadedTrack
      ? [
          {
            id: "__uploaded__",
            title:
              uploadedTrack.source === "audius"
                ? uploadedTrack.title
                : `Your song: ${uploadedTrack.title}`,
            bpm: uploadedTrack.bpm,
          },
        ]
      : []),
    ...samples.map((s) => ({ id: s.id, title: s.title, bpm: s.bpm })),
  ];
  const activeIsAudius = activeUploaded?.source === "audius";
  const handleAudiusExportSm = useCallback(async () => {
    if (!activeUploaded) return;
    const { buildStepManiaSmFile } = await import("./chart/SmPackager");
    const { smBlob, smFilename } = buildStepManiaSmFile({
      title: activeUploaded.title,
      smText: activeUploaded.smText,
      audioFilename: activeUploaded.audioFilename,
    });
    const url = URL.createObjectURL(smBlob);
    const a = document.createElement("a");
    a.href = url;
    a.download = smFilename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
    showToast(`Downloaded ${smFilename}`);
  }, [activeUploaded, showToast]);
  const activeTrackId = activeUploaded ? "__uploaded__" : activeSample.id;
  const sampleIds = samples.map((s) => s.id);
  const handleSelectTrackById = (trackId: string) => {
    const next = selectStudioTrack(
      { uploadedTrack, viewingUploaded, sampleIdx },
      trackId,
      sampleIds,
    );
    setViewingUploaded(next.viewingUploaded);
    setSampleIdx(next.sampleIdx);
  };

  return (
    <div className="sc-instrument rounded-2xl relative">
      {/* Single Compact Studio Header: Borderless Song Switcher + Upload/Export */}
      <div className="rounded-t-2xl px-2.5 sm:px-4 py-2 border-b border-white/[0.08] bg-[#080B12] flex items-center justify-between gap-2">
        {tab === "studio" ? (
          <>
            <TrackSwitcherMenu
              tracks={fullStageTracks}
              activeTrackId={activeTrackId}
              isPlaying={isStudioPlaying}
              midRun={playMode === "play" && (stagePhase === "playing" || stagePhase === "paused")}
              onSelectTrack={handleSelectTrackById}
            />

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  openUploadTab();
                }}
                aria-label={UPLOAD_ENABLED ? undefined : "Add song (coming soon)"}
                title={
                  UPLOAD_ENABLED
                    ? "Search free songs or upload your own"
                    : "Song browsing and upload are coming soon"
                }
                className="h-11 sm:h-8 px-2 sm:px-2.5 rounded-lg text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] hover:bg-white/[0.06] transition cursor-pointer inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <circle cx="11" cy="11" r="8" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                <span>Add song</span>
                {UPLOAD_ENABLED && isGeneratingUpload && (
                  <>
                    <span
                      className="w-2 h-2 rounded-full bg-[#38BDF8] animate-pulse shrink-0"
                      aria-hidden="true"
                    />
                    <span className="sr-only">Generation in progress</span>
                  </>
                )}
                {!UPLOAD_ENABLED && (
                  <span className="hidden sm:inline text-xs sc-mono px-1.5 py-0.5 rounded bg-white/[0.06] text-[#94A3B8] leading-none shrink-0">
                    Soon
                  </span>
                )}
              </button>

              <button
                ref={mobileOptionsBtnRef}
                type="button"
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  setMobileOptionsOpen((v) => !v);
                }}
                aria-label="Chart options and export"
                aria-haspopup="dialog"
                aria-expanded={mobileOptionsOpen}
                aria-controls={mobileOptionsMenuId}
                title="Options & export"
                className={`sm:hidden w-11 h-11 min-h-[44px] rounded-lg border inline-flex items-center justify-center shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                  mobileOptionsOpen
                    ? "bg-[#1E293B] border-white/[0.22] text-[#F8FAFC]"
                    : "bg-white/[0.04] border-white/[0.12] text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.08]"
                }`}
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <circle cx="5" cy="12" r="2" />
                  <circle cx="12" cy="12" r="2" />
                  <circle cx="19" cy="12" r="2" />
                </svg>
              </button>

              <button
                type="button"
                disabled={isDownloadingZip}
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  downloadZipRef.current?.();
                }}
                title={
                  activeIsAudius
                    ? "Export StepMania chart (.sm)"
                    : "Export this song & chart folder (.zip) for StepMania"
                }
                className="hidden sm:inline-flex items-center gap-1.5 h-8 px-2.5 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] transition cursor-pointer disabled:opacity-60 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="7 10 12 15 17 10" />
                  <line x1="12" y1="15" x2="12" y2="3" />
                </svg>
                <span>{isDownloadingZip ? "Exporting…" : "Export"}</span>
              </button>
            </div>
          </>
        ) : (
          <div className="flex items-center justify-between gap-2 w-full">
            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                setTab("studio");
              }}
              className="h-11 sm:h-8 px-2.5 rounded-lg border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] hover:bg-white/[0.08] active:bg-white/[0.08] text-xs font-semibold inline-flex items-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polyline points="15 18 9 12 15 6" />
              </svg>
              <span>Back to songs</span>
            </button>
            <span className="text-xs font-semibold text-[#CBD5E1] inline-flex items-center gap-1.5">
              <span>Add song</span>
              {!UPLOAD_ENABLED && (
                <span className="text-xs sc-mono px-1.5 py-0.5 rounded bg-white/[0.06] text-[#94A3B8] leading-none">
                  Soon
                </span>
              )}
            </span>
          </div>
        )}
      </div>

      {tab === "studio" && (
        <div className="p-3 sm:p-3.5 space-y-2.5">
          {uploadedTrack && (
            <div
              className={
                activeUploaded
                  ? "rounded-xl bg-[#10B981]/10 border border-[#10B981]/40 px-3 py-1.5 flex items-center justify-between gap-2 text-xs"
                  : "rounded-xl bg-white/[0.03] border border-white/[0.12] px-3 py-1.5 flex items-center justify-between gap-2 text-xs"
              }
            >
              <span
                className={
                  activeUploaded
                    ? "text-[#34D399] font-medium truncate"
                    : "text-[#94A3B8] font-medium truncate"
                }
              >
                {activeUploaded
                  ? uploadedTrack.source === "audius"
                    ? "Audius: "
                    : "Your song: "
                  : "Saved song: "}
                <span className="sc-mono text-[#F8FAFC]">
                  {uploadedTrack.source === "audius"
                    ? `${uploadedTrack.title}${uploadedTrack.artist ? ` - ${uploadedTrack.artist}` : ""} · ${Math.round(uploadedTrack.bpm)} BPM`
                    : `${uploadedTrack.audioFilename} · ${Math.round(uploadedTrack.bpm)} BPM`}
                </span>
              </span>
              <div className="flex items-center gap-2 sm:gap-3 shrink-0">
                {uploadedTrack.source === "audius" && uploadedTrack.sourceUrl && (
                  <a
                    href={uploadedTrack.sourceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hidden sm:inline-flex items-center rounded px-1 text-[#94A3B8] hover:text-[#F8FAFC] underline underline-offset-2 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Audius
                  </a>
                )}
                {!activeUploaded && (
                  <button
                    type="button"
                    onClick={() => setViewingUploaded(true)}
                    className="min-h-[44px] sm:min-h-0 inline-flex items-center rounded px-1.5 sm:px-1 text-[#7DD3FC] hover:text-[#F8FAFC] font-semibold cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Play
                  </button>
                )}
                <button
                  type="button"
                  onClick={openUploadTab}
                  className="min-h-[44px] sm:min-h-0 inline-flex items-center rounded px-1.5 sm:px-1 text-[#E2E8F0] hover:text-[#F8FAFC] font-medium cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  New song
                </button>
                {activeUploaded ? (
                  <button
                    type="button"
                    onClick={() => setViewingUploaded(false)}
                    className="min-h-[44px] sm:min-h-0 inline-flex items-center rounded px-1.5 sm:px-1 text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Samples
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => replaceUploadedTrack(null)}
                    title="Remove saved song from this session"
                    className="min-h-[44px] sm:min-h-0 inline-flex items-center rounded px-1.5 sm:px-1 text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
          )}

          <ChartPreviewer
            title={previewTitle}
            smText={previewSm}
            audioUrl={previewAudioUrl}
            audioFilename={previewAudioFilename}
            audioBlob={activeUploaded?.audioBlob ?? null}
            bannerUrl={activeUploaded ? undefined : activeSample.bannerUrl}
            backgroundUrl={
              activeUploaded ? undefined : activeSample.backgroundUrl
            }
            jacketUrl={activeUploaded ? undefined : activeSample.jacketUrl}
            bannerData={activeUploaded?.bannerData ?? null}
            backgroundData={activeUploaded?.backgroundData ?? null}
            jacketData={activeUploaded?.jacketData ?? null}
            jacketFilename={activeUploaded?.jacketFilename}
            onExportZip={activeIsAudius ? handleAudiusExportSm : undefined}
            mobileExportLabel={activeIsAudius ? "Export chart (.sm)" : undefined}
            playMode={playMode}
            onPlayModeChange={setPlayMode}
            onPlayingChange={setIsStudioPlaying}
            onStagePhaseChange={setStagePhase}
            onStatusToast={showToast}
            downloadTriggerRef={downloadZipRef}
            onDownloadingChange={setIsDownloadingZip}
            hideDesktopExport
            inlineLayout="web"
            tracks={fullStageTracks}
            activeTrackId={activeTrackId}
            onSelectTrack={handleSelectTrackById}
            mobileOptionsMenuId={mobileOptionsMenuId}
            mobileOptionsTriggerRef={mobileOptionsBtnRef}
            mobileOptionsOpen={mobileOptionsOpen}
            onMobileOptionsOpenChange={setMobileOptionsOpen}
          />
        </div>
      )}

      {uploadMounted && (
        <div className={tab === "upload" ? "p-3.5 sm:p-4" : "hidden"}>
          {!UPLOAD_ENABLED ? (
            <UploadComingSoonCard onBackToStudio={() => setTab("studio")} />
          ) : (
            <LazyChunkBoundary
              active={tab === "upload"}
              label="song uploader"
              onRetry={() => lazyLiveGenerator.reset()}
              onDismiss={() => {
                setUploadMounted(false);
                setTab("studio");
              }}
            >
              <Suspense
                fallback={
                  <div
                    role="status"
                    aria-live="polite"
                    className="py-12 text-center text-xs text-[#94A3B8]"
                  >
                    Loading uploader…
                  </div>
                }
              >
                <LiveGenerator
                  disabled={false}
                  active={tab === "upload"}
                  onBackToStudio={() => setTab("studio")}
                  onGenerated={(res, options) => {
                    const isSameSong =
                      uploadedTrack &&
                      ((res.audioBlob && res.audioBlob === uploadedTrack.audioBlob) ||
                        (!res.audioBlob &&
                          !uploadedTrack.audioBlob &&
                          res.audioUrl === uploadedTrack.audioUrl &&
                          res.smText === uploadedTrack.smText));
                    if (isSameSong) {
                      setViewingUploaded(true);
                    } else {
                      replaceUploadedTrack(res);
                    }
                    setPlayMode(options?.startPlay ? "play" : "watch");
                    setTab("studio");
                  }}
                  onStatusToast={showToast}
                  onBusyChange={setIsGeneratingUpload}
                  onInteractionNeeded={openUploadTab}
                />
              </Suspense>
            </LazyChunkBoundary>
          )}
        </div>
      )}

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 right-4 z-50 bg-[#0C1019]/95 border border-white/[0.14] backdrop-blur-md text-[#F8FAFC] px-4 py-2.5 rounded-xl text-xs shadow-2xl"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
