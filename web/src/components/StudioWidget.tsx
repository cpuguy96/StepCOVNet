import { useCallback, useEffect, useRef, useState } from "react";
import ChartPreviewer, { type StudioPlayMode } from "./chart/ChartPreviewer";
import LiveGenerator, { type GeneratedChartResult } from "./LiveGenerator";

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
  const [sampleIdx, setSampleIdx] = useState(0);
  const [playMode, setPlayMode] = useState<StudioPlayMode>("watch");
  const [isStudioPlaying, setIsStudioPlaying] = useState(false);
  const [isDownloadingZip, setIsDownloadingZip] = useState(false);
  const [isGeneratingUpload, setIsGeneratingUpload] = useState(false);
  const [uploadedTrack, setUploadedTrack] =
    useState<GeneratedChartResult | null>(null);
  const [viewingUploaded, setViewingUploaded] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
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
    const ownedUrl = URL.createObjectURL(next.audioBlob);
    uploadedUrlRef.current = ownedUrl;
    setUploadedTrack({ ...next, audioUrl: ownedUrl });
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
            title: `Your Song: ${uploadedTrack.title}`,
            bpm: uploadedTrack.bpm,
          },
        ]
      : []),
    ...samples.map((s) => ({ id: s.id, title: s.title, bpm: s.bpm })),
  ];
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

  const eqPlayState = tab === "studio" && isStudioPlaying ? "running" : "paused";

  return (
    <div className="sc-instrument rounded-2xl overflow-hidden">
      {/* Studio Mode Toggle Header: full-width segmented bar on mobile */}
      <div className="px-3.5 sm:px-4 py-3 border-b border-white/[0.07] bg-white/[0.02] flex items-center justify-between gap-2">
        <div className="grid grid-cols-2 w-full sm:w-auto sm:inline-flex rounded-xl bg-[#07090F]/90 p-1 border border-white/[0.08] text-xs font-semibold">
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              setTab("studio");
            }}
            className={
              tab === "studio"
                ? "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg bg-[#1E293B] border border-white/[0.14] text-[#F8FAFC] shadow-sm cursor-pointer text-center whitespace-nowrap transition"
                : "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg border border-transparent text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer text-center whitespace-nowrap transition"
            }
          >
            Play Studio
          </button>
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              openUploadTab();
            }}
            title={UPLOAD_ENABLED ? undefined : "Online upload is coming soon"}
            className={
              !UPLOAD_ENABLED
                ? tab === "upload"
                  ? "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg bg-[#1E293B] border border-white/[0.14] text-[#F8FAFC] shadow-sm cursor-pointer text-center inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition"
                  : "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg border border-transparent text-[#94A3B8] hover:text-[#CBD5E1] cursor-pointer text-center inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition"
                : tab === "upload"
                  ? "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg bg-[#2563EB] text-white cursor-pointer text-center inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition"
                  : "px-2.5 sm:px-3 py-2 sm:py-1.5 rounded-lg border border-transparent text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer text-center inline-flex items-center justify-center gap-1.5 whitespace-nowrap transition"
            }
          >
            <span>
              Upload<span className="hidden sm:inline"> Your Song</span>
            </span>
            {UPLOAD_ENABLED && isGeneratingUpload && tab !== "upload" && (
              <>
                <span
                  className="w-2 h-2 rounded-full bg-[#38BDF8] animate-pulse shrink-0"
                  aria-hidden="true"
                />
                <span className="sr-only">Generation in progress</span>
              </>
            )}
            {!UPLOAD_ENABLED && (
              <span className="text-[11px] sc-mono px-1.5 py-0.5 rounded bg-[#38BDF8]/[0.1] border border-[#38BDF8]/25 text-[#7DD3FC] leading-none shrink-0">
                Soon
              </span>
            )}
          </button>
        </div>

        {tab === "studio" && (
          <button
            type="button"
            disabled={isDownloadingZip}
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              downloadZipRef.current?.();
            }}
            title="Export this song & chart folder (.zip) for StepMania"
            className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white/[0.04] border border-white/[0.11] text-xs font-medium text-[#E2E8F0] hover:bg-white/[0.09] hover:border-[#38BDF8]/55 hover:text-[#F8FAFC] transition cursor-pointer disabled:opacity-60 whitespace-nowrap shrink-0"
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
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7 10 12 15 17 10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            <span>{isDownloadingZip ? "Exporting…" : "Export Chart"}</span>
          </button>
        )}
      </div>

      {tab === "studio" && (
        <div className="p-3.5 sm:p-4 space-y-3">
          {/* Mobile: clean single-row dropdown (zero horizontal scrollbars); Desktop: 3-card row */}
          <div className="sm:hidden">
            <label htmlFor="mobile-sample-select" className="sr-only">
              Select track
            </label>
            <select
              id="mobile-sample-select"
              value={activeUploaded ? "__uploaded__" : String(sampleIdx)}
              onChange={(e) => {
                e.currentTarget.blur();
                if (e.target.value === "__uploaded__") {
                  if (uploadedTrack) setViewingUploaded(true);
                  return;
                }
                const idx = Number.parseInt(e.target.value, 10);
                if (Number.isFinite(idx) && idx >= 0 && idx < samples.length) {
                  setViewingUploaded(false);
                  setSampleIdx(idx);
                }
              }}
              className="w-full px-3 py-2.5 rounded-xl border border-[#26334A] bg-[#0B0F18] text-xs font-semibold text-[#F8FAFC] focus:outline-none focus:border-[#3B82F6]"
            >
              {uploadedTrack && (
                <option value="__uploaded__" className="bg-[#0B0F18] text-[#F8FAFC]">
                  Your Song: {uploadedTrack.title} ({Math.round(uploadedTrack.bpm)} BPM)
                </option>
              )}
              {samples.map((s, idx) => (
                <option key={s.id} value={String(idx)} className="bg-[#0B0F18] text-[#F8FAFC]">
                  {s.title} ({s.genre}, {Math.round(s.bpm)} BPM)
                </option>
              ))}
            </select>
          </div>
          <div className="hidden sm:grid sm:grid-cols-3 gap-2 text-xs">
            {samples.map((s, idx) => {
              const selected = !activeUploaded && idx === sampleIdx;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    setViewingUploaded(false);
                    setSampleIdx(idx);
                  }}
                  className={
                    selected
                      ? "text-left px-3 py-2.5 rounded-xl border border-[#38BDF8]/50 bg-[#151D30] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)] transition cursor-pointer"
                      : "text-left px-3 py-2.5 rounded-xl border border-white/[0.07] bg-[#0A0E17]/90 hover:border-white/[0.16] hover:bg-[#101624] transition cursor-pointer"
                  }
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="font-semibold text-[#F8FAFC] truncate">
                      {s.title}
                    </div>
                    {selected && (
                      <span
                        className="inline-flex items-end gap-[2px] h-2.5 shrink-0"
                        aria-hidden="true"
                      >
                        <span
                          className="w-[2px] h-full rounded-full bg-[#38BDF8] sc-eq-bar"
                          style={{ animationPlayState: eqPlayState }}
                        />
                        <span
                          className="w-[2px] h-full rounded-full bg-[#38BDF8] sc-eq-bar"
                          style={{
                            animationDelay: "0.22s",
                            animationPlayState: eqPlayState,
                          }}
                        />
                        <span
                          className="w-[2px] h-full rounded-full bg-[#38BDF8] sc-eq-bar"
                          style={{
                            animationDelay: "0.45s",
                            animationPlayState: eqPlayState,
                          }}
                        />
                      </span>
                    )}
                  </div>
                  <div className="text-[#94A3B8] sc-mono text-[11px] mt-0.5">
                    {s.genre} · {Math.round(s.bpm)} BPM
                  </div>
                </button>
              );
            })}
          </div>

          {uploadedTrack && (
            <div
              className={
                activeUploaded
                  ? "rounded-xl bg-[#10B981]/10 border border-[#10B981]/40 px-3 py-2 flex items-center justify-between gap-2 text-xs"
                  : "rounded-xl bg-white/[0.03] border border-white/[0.12] px-3 py-2 flex items-center justify-between gap-2 text-xs"
              }
            >
              <span
                className={
                  activeUploaded
                    ? "text-[#10B981] font-medium truncate"
                    : "text-[#94A3B8] font-medium truncate"
                }
              >
                {activeUploaded ? "Your song: " : "Saved song: "}
                <span className="sc-mono text-[#F8FAFC]">
                  {uploadedTrack.audioFilename} ·{" "}
                  {Math.round(uploadedTrack.bpm)} BPM
                </span>
              </span>
              <div className="flex items-center gap-3 shrink-0">
                {!activeUploaded && (
                  <button
                    type="button"
                    onClick={() => setViewingUploaded(true)}
                    className="text-[#38BDF8] hover:text-[#7DD3FC] font-semibold cursor-pointer"
                  >
                    Play Your Song
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setTab("upload")}
                  className="text-[#E2E8F0] hover:text-[#38BDF8] font-medium cursor-pointer"
                >
                  New song
                </button>
                {activeUploaded ? (
                  <button
                    type="button"
                    onClick={() => setViewingUploaded(false)}
                    className="text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
                  >
                    Samples
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => replaceUploadedTrack(null)}
                    title="Remove saved song from this session"
                    className="text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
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
            bannerData={activeUploaded?.bannerData ?? null}
            backgroundData={activeUploaded?.backgroundData ?? null}
            jacketData={activeUploaded?.jacketData ?? null}
            jacketFilename={activeUploaded?.jacketFilename}
            playMode={playMode}
            onPlayModeChange={setPlayMode}
            onPlayingChange={setIsStudioPlaying}
            onStatusToast={showToast}
            downloadTriggerRef={downloadZipRef}
            onDownloadingChange={setIsDownloadingZip}
            hideDesktopExport
            tracks={fullStageTracks}
            activeTrackId={activeTrackId}
            onSelectTrack={handleSelectTrackById}
          />
        </div>
      )}

      <div className={tab === "upload" ? "p-3.5 sm:p-4" : "hidden"}>
        <LiveGenerator
          disabled={!UPLOAD_ENABLED}
          onBackToStudio={() => setTab("studio")}
          onGenerated={(res, options) => {
            if (uploadedTrack && res.audioBlob === uploadedTrack.audioBlob) {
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
      </div>

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 right-4 z-50 bg-[#161D2E] border border-[#3B82F6] text-[#F8FAFC] px-4 py-2.5 rounded-xl text-xs shadow-2xl"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
