import { useEffect, useId, useMemo, useRef, useState } from "react";
import { useDialogFocus } from "../components/ChunkErrorBoundary";
import { formatSec, formatSignedOffsetMs } from "@chart/chartConstants";
import {
  CloseIcon,
  ImageIcon,
  RotateCcwIcon,
  ShareIcon,
  TrashIcon,
} from "../components/Icons";
import {
  isFilePickerCanceledError,
  pickCoverImage,
  type PickedCoverImage,
} from "../services/audioPick";
import { toFriendlyMobileError } from "../services/userError";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import { personalBestKey } from "../services/libraryStore";
import { parseSmOffsetSec, parseSmTag } from "../services/smEdit";
import type { LibrarySong, PersonalBest } from "../types/song";

export interface SongEditPatch {
  title: string;
  subtitle: string;
  offsetSec: number;
  customJacketBytes?: Uint8Array;
  customJacketFilename?: string;
}

export interface SongEditSheetProps {
  song: LibrarySong;
  personalBests: Record<string, PersonalBest>;
  exporting?: boolean;
  saving?: boolean;
  onClose: () => void;
  onSave?: (song: LibrarySong, patch: SongEditPatch) => Promise<void> | void;
  onExportSong: (song: LibrarySong) => void;
  onResetScores: (song: LibrarySong) => Promise<void> | void;
  onDeleteSong?: (song: LibrarySong) => Promise<void> | void;
}

const MIN_DELTA_MS = -200;
const MAX_DELTA_MS = 200;

function clampDeltaMs(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(MIN_DELTA_MS, Math.min(MAX_DELTA_MS, Math.round(value)));
}

function revokeBlobUrl(url: string | undefined): void {
  if (
    url &&
    url.startsWith("blob:") &&
    typeof URL !== "undefined" &&
    URL.revokeObjectURL
  ) {
    URL.revokeObjectURL(url);
  }
}

export type SongEditBackAction =
  | "absorb"
  | "cancel-delete"
  | "cancel-reset"
  | "close";

export function resolveSongEditBackAction(state: {
  saving: boolean;
  confirmDelete: boolean;
  confirmReset: boolean;
}): SongEditBackAction {
  if (state.saving) return "absorb";
  if (state.confirmDelete) return "cancel-delete";
  if (state.confirmReset) return "cancel-reset";
  return "close";
}

export function SongEditSheet({
  song,
  personalBests,
  exporting = false,
  saving = false,
  onClose,
  onSave,
  onExportSong,
  onResetScores,
  onDeleteSong,
}: SongEditSheetProps) {
  const initialArtist = useMemo(() => {
    const tag = song.smText ? parseSmTag(song.smText, "ARTIST") : "";
    if (tag) return tag;
    return song.subtitle === "Saved offline" ? "" : song.subtitle;
  }, [song.smText, song.subtitle]);

  const baseOffsetMs = useMemo(() => {
    if (!song.smText) return 0;
    return Math.round(parseSmOffsetSec(song.smText) * 1000);
  }, [song.smText]);

  const hasScores = useMemo(
    () =>
      song.difficulties.some((d) =>
        Boolean(personalBests[personalBestKey(song.id, d.difficulty)]),
      ),
    [personalBests, song.difficulties, song.id],
  );

  const [title, setTitle] = useState<string>(song.title);
  const [artist, setArtist] = useState<string>(initialArtist);
  const [offsetDeltaMs, setOffsetDeltaMs] = useState<number>(0);
  const [timingOpen, setTimingOpen] = useState<boolean>(false);
  const [pickedCover, setPickedCover] = useState<PickedCoverImage | null>(null);
  const [coverError, setCoverError] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState<boolean>(false);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [pickingCover, setPickingCover] = useState<boolean>(false);
  const formId = useId();
  const titleInputId = useId();
  const artistInputId = useId();
  const timingPanelId = useId();
  const coverUrlRef = useRef<string | undefined>(undefined);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(true, dialogRef);

  useEffect(() => {
    const prev = coverUrlRef.current;
    coverUrlRef.current = pickedCover?.previewUrl;
    if (prev && prev !== pickedCover?.previewUrl) {
      revokeBlobUrl(prev);
    }
  }, [pickedCover]);

  useEffect(() => {
    return () => {
      revokeBlobUrl(coverUrlRef.current);
      coverUrlRef.current = undefined;
    };
  }, []);

  // Android back swipe & Escape: cancel destructive confirm prompts first, then close sheet
  useBackHandler(BACK_PRIORITY.EDIT_SHEET, () => {
    const action = resolveSongEditBackAction({
      saving,
      confirmDelete,
      confirmReset,
    });
    if (action === "absorb") return true;
    if (action === "cancel-delete") {
      setConfirmDelete(false);
      return true;
    }
    if (action === "cancel-reset") {
      setConfirmReset(false);
      return true;
    }
    onClose();
    return true;
  });

  const currentArtUrl =
    pickedCover?.previewUrl ||
    song.jacketUrl ||
    song.backgroundUrl ||
    song.bannerUrl;
  const isStarterBgThumb = Boolean(
    !pickedCover?.previewUrl &&
      !song.jacketUrl &&
      currentArtUrl &&
      currentArtUrl.includes("-bg.png"),
  );

  const effectiveOffsetMs = baseOffsetMs + offsetDeltaMs;
  const canSave = !saving && title.trim().length > 0;

  const handlePickCover = async () => {
    setCoverError(null);
    setPickingCover(true);
    try {
      const picked = await pickCoverImage();
      if (picked) {
        setPickedCover(picked);
      }
    } catch (err) {
      if (isFilePickerCanceledError(err)) return;
      setCoverError(
        toFriendlyMobileError(err, "Could not read that image. Please choose another image."),
      );
    } finally {
      setPickingCover(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSave || !onSave) return;
    void onSave(song, {
      title: title.trim(),
      subtitle: artist.trim(),
      offsetSec: effectiveOffsetMs / 1000,
      customJacketBytes: pickedCover?.bytes,
      customJacketFilename: pickedCover?.filename,
    });
  };

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-label={song.isStarter ? `${song.title} info` : `Edit ${song.title}`}
      className="absolute inset-0 z-50 pt-[calc(var(--sc-safe-top)+1.5rem)] [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)] flex flex-col justify-end focus:outline-none"
    >
      {/* Frosted tap-to-close backdrop */}
      <button
        type="button"
        tabIndex={-1}
        disabled={saving}
        aria-label="Close song sheet"
        onClick={onClose}
        className="sc-sheet-backdrop absolute inset-0 bg-black/65 backdrop-blur-sm cursor-pointer disabled:cursor-default"
      />

      {/* Slide-up panel */}
      <div className="sc-sheet-panel relative z-10 w-full max-h-[88%] [@media(max-height:500px)]:max-h-[96%] rounded-t-3xl bg-[#0B0F18] border-t border-white/[0.12] shadow-2xl flex flex-col overflow-hidden pb-[calc(var(--sc-safe-bottom)+0.75rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)]">
        <div
          aria-hidden="true"
          className="mx-auto mt-2.5 mb-1 [@media(max-height:500px)]:hidden h-1 w-10 rounded-full bg-white/[0.18] shrink-0"
        />

        {/* Sheet header */}
        <div className="px-4 py-2.5 [@media(max-height:500px)]:py-1 flex items-center justify-between gap-3 border-b border-white/[0.08] shrink-0">
          <h2 className="text-[17px] font-semibold tracking-tight text-[#F8FAFC]">
            {song.isStarter ? "Song Info" : "Edit Song"}
          </h2>
          <button
            type="button"
            disabled={saving}
            onClick={onClose}
            aria-label="Close"
            className="w-11 h-11 rounded-xl bg-white/[0.05] border border-white/[0.1] text-[#CBD5E1] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <CloseIcon />
          </button>
        </div>

        {/* Scrollable content */}
        <div className="flex-1 min-h-0 sc-scroll px-4 py-4 space-y-5 [@media(max-height:500px)]:py-2 [@media(max-height:500px)]:space-y-2">
          {song.isStarter ? (
            <>
              {/* Starter track clean summary card (zero fake/disabled inputs) */}
              <div className="flex items-center gap-3.5 rounded-2xl bg-[#0C1019] border border-white/[0.08] p-3.5 [@media(max-height:500px)]:p-2 [@media(max-height:500px)]:gap-2.5">
                <div className="w-[72px] h-[72px] [@media(max-height:500px)]:w-14 [@media(max-height:500px)]:h-14 rounded-xl overflow-hidden bg-[#131927] border border-white/[0.1] shrink-0">
                  {currentArtUrl ? (
                    <img
                      src={currentArtUrl}
                      alt=""
                      className={`w-full h-full object-cover ${
                        isStarterBgThumb ? "scale-[1.28]" : "scale-100"
                      }`}
                    />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-[#CBD5E1] font-bold text-lg sc-mono tabular-nums">
                      {Math.round(song.bpm)}
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="text-[16px] font-semibold text-[#F8FAFC] leading-snug line-clamp-2 break-words">
                    {song.title}
                  </div>
                  {song.subtitle && (
                    <div className="text-[13px] text-[#CBD5E1] truncate">
                      {song.subtitle}
                    </div>
                  )}
                  <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums flex items-center gap-1.5">
                    <span>{Math.round(song.bpm)} BPM</span>
                    {song.durationSec > 0 && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>{formatSec(song.durationSec)}</span>
                      </>
                    )}
                  </div>
                  <div className="text-[12px] text-[#94A3B8]">
                    Included starter track
                  </div>
                </div>
              </div>

              {song.license && (
                <div className="rounded-2xl bg-[#0C1019]/80 border border-white/[0.07] p-3.5 [@media(max-height:500px)]:p-2 space-y-1 [@media(max-height:500px)]:space-y-0.5">
                  <div className="text-[12px] font-medium text-[#CBD5E1]">
                    Attribution
                  </div>
                  <p className="text-[12px] text-[#94A3B8] leading-relaxed [@media(max-height:500px)]:leading-snug">
                    {song.license}
                  </p>
                </div>
              )}
            </>
          ) : (
            <form id={formId} onSubmit={handleSubmit} className="space-y-4 [@media(max-height:500px)]:space-y-2.5">
              {/* Cover art row */}
              <div className="flex items-center gap-3.5 [@media(max-height:500px)]:gap-2.5">
                <div className="w-[72px] h-[72px] [@media(max-height:500px)]:w-14 [@media(max-height:500px)]:h-14 rounded-xl overflow-hidden bg-[#131927] border border-white/[0.1] shrink-0">
                  {currentArtUrl ? (
                    <img
                      src={currentArtUrl}
                      alt=""
                      className="w-full h-full object-cover scale-100"
                    />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-[#CBD5E1] font-bold text-lg sc-mono tabular-nums">
                      {Math.round(song.bpm)}
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1 space-y-1.5">
                  <button
                    type="button"
                    disabled={pickingCover || saving}
                    aria-busy={pickingCover || undefined}
                    onClick={() => void handlePickCover()}
                    className="min-h-[44px] px-3.5 rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-medium text-[#F8FAFC] inline-flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    <ImageIcon />
                    <span>{pickingCover ? "Opening…" : "Change Cover"}</span>
                  </button>
                  <div className="text-[12px] text-[#94A3B8] truncate">
                    {pickedCover
                      ? `Selected: ${pickedCover.filename}`
                      : "PNG, JPG, or WebP up to 5 MB"}
                  </div>
                </div>
              </div>

              {coverError && (
                <div
                  role="alert"
                  className="rounded-xl border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 px-3 py-2 text-[13px] text-[#FECDD3]"
                >
                  {coverError}
                </div>
              )}

              {/* Title input (16px avoids iOS/Android WebView auto-zoom) */}
              <div className="space-y-1.5">
                <label
                  htmlFor={titleInputId}
                  className="block text-[13px] font-medium text-[#CBD5E1]"
                >
                  Song Title
                </label>
                <input
                  id={titleInputId}
                  type="text"
                  disabled={saving}
                  value={title}
                  maxLength={80}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Enter song title"
                  className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 transition"
                />
              </div>

              {/* Artist / Subtitle input */}
              <div className="space-y-1.5">
                <label
                  htmlFor={artistInputId}
                  className="block text-[13px] font-medium text-[#CBD5E1]"
                >
                  Artist or Subtitle
                </label>
                <input
                  id={artistInputId}
                  type="text"
                  disabled={saving}
                  value={artist}
                  maxLength={80}
                  onChange={(e) => setArtist(e.target.value)}
                  placeholder="Optional artist or genre"
                  className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 transition"
                />
              </div>

              {/* Collapsed per-song timing adjustment */}
              <div className="rounded-2xl bg-[#0C1019] border border-white/[0.08] overflow-hidden">
                <button
                  type="button"
                  disabled={saving}
                  aria-expanded={timingOpen}
                  aria-controls={timingOpen ? timingPanelId : undefined}
                  onClick={() => setTimingOpen((v) => !v)}
                  className={`w-full min-h-[48px] px-3.5 flex items-center justify-between gap-3 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                    timingOpen ? "rounded-t-2xl" : "rounded-2xl"
                  }`}
                >
                  <span className="text-[14px] font-medium text-[#E2E8F0]">
                    Song Timing
                  </span>
                  <span className="inline-flex items-center gap-2">
                    <span className="text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                      {formatSignedOffsetMs(effectiveOffsetMs)}
                    </span>
                    <svg
                      width="14"
                      height="14"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                      className={`text-[#94A3B8] transition-transform ${
                        timingOpen ? "rotate-180" : ""
                      }`}
                    >
                      <polyline points="6 9 12 15 18 9" />
                    </svg>
                  </span>
                </button>
                <span
                  className="sr-only"
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                >
                  Song timing {formatSignedOffsetMs(effectiveOffsetMs)}
                </span>

                {timingOpen && (
                  <div
                    id={timingPanelId}
                    className="px-3.5 pb-3.5 pt-2 border-t border-white/[0.07] space-y-3"
                  >
                    <div
                      role="group"
                      aria-label="Song timing"
                      className="grid grid-cols-3 gap-2"
                    >
                      <button
                        type="button"
                        aria-label="Decrease song timing (−5 ms)"
                        disabled={saving || offsetDeltaMs <= MIN_DELTA_MS}
                        onClick={() => setOffsetDeltaMs((d) => clampDeltaMs(d - 5))}
                        className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      >
                        −5 ms
                      </button>
                      <button
                        type="button"
                        aria-label="Reset song timing"
                        disabled={saving || offsetDeltaMs === 0}
                        onClick={() => setOffsetDeltaMs(0)}
                        className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-medium text-[#CBD5E1] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      >
                        Reset
                      </button>
                      <button
                        type="button"
                        aria-label="Increase song timing (+5 ms)"
                        disabled={saving || offsetDeltaMs >= MAX_DELTA_MS}
                        onClick={() => setOffsetDeltaMs((d) => clampDeltaMs(d + 5))}
                        className="min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold sc-mono tabular-nums text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      >
                        +5 ms
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <button
                type="submit"
                disabled={!canSave}
                aria-busy={saving || undefined}
                className="btn-accent w-full h-12 rounded-xl text-[15px] font-semibold cursor-pointer disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B0F18]"
              >
                {saving ? "Saving…" : "Save Changes"}
              </button>
            </form>
          )}

          {/* Secondary actions */}
          <div className="rounded-2xl bg-[#0C1019] border border-white/[0.08] divide-y divide-white/[0.07] overflow-hidden">
            <button
              type="button"
              disabled={exporting || saving}
              aria-busy={exporting || undefined}
              onClick={() => onExportSong(song)}
              className={`w-full min-h-[48px] px-4 flex items-center gap-3 text-[14px] font-medium text-[#E2E8F0] active:bg-white/[0.04] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                hasScores || (!song.isStarter && onDeleteSong)
                  ? "rounded-t-2xl"
                  : "rounded-2xl"
              }`}
            >
              <ShareIcon />
              <span>{exporting ? "Exporting…" : "Export Chart (.zip)"}</span>
            </button>

            {hasScores &&
              (confirmReset ? (
                <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-[140px] flex-1 text-[13px] text-[#CBD5E1]">
                    Reset best scores for this song?
                  </span>
                  <div className="flex items-center gap-2 shrink-0 ml-auto">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => setConfirmReset(false)}
                      className="min-h-[44px] px-3 rounded-xl border border-white/[0.12] bg-[#0B0F18] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => {
                        setConfirmReset(false);
                        void onResetScores(song);
                      }}
                      className="min-h-[44px] px-3.5 rounded-xl bg-[#F59E0B]/15 border border-[#F59E0B]/40 text-[13px] font-semibold text-[#FCD34D] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Reset
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => {
                    setConfirmDelete(false);
                    setConfirmReset(true);
                  }}
                  className={`w-full min-h-[48px] px-4 flex items-center gap-3 text-[14px] font-medium text-[#E2E8F0] active:bg-white/[0.04] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                    !song.isStarter && onDeleteSong ? "" : "rounded-b-2xl"
                  }`}
                >
                  <RotateCcwIcon />
                  <span>Reset Best Scores</span>
                </button>
              ))}

            {!song.isStarter &&
              onDeleteSong &&
              (confirmDelete ? (
                <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-[140px] flex-1 text-[13px] text-[#FF8FA3] font-medium">
                    Delete saved song?
                  </span>
                  <div className="flex items-center gap-2 shrink-0 ml-auto">
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => setConfirmDelete(false)}
                      className="min-h-[44px] px-3 rounded-xl border border-white/[0.12] bg-[#0B0F18] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => {
                        setConfirmDelete(false);
                        void onDeleteSong(song);
                      }}
                      className="min-h-[44px] px-3.5 rounded-xl bg-[#FF3B5C]/15 border border-[#FF3B5C]/45 text-[13px] font-semibold text-[#FF8FA3] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => {
                    setConfirmReset(false);
                    setConfirmDelete(true);
                  }}
                  className="w-full min-h-[48px] px-4 rounded-b-2xl flex items-center gap-3 text-[14px] font-medium text-[#FF8FA3] active:bg-white/[0.04] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  <TrashIcon />
                  <span>Delete Song</span>
                </button>
              ))}
          </div>
        </div>
      </div>
    </div>
  );
}
