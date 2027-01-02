import { useId, useMemo, useRef, useState } from "react";
import { useDialogFocus } from "../components/ChunkErrorBoundary";
import { DifficultyStepper } from "@chart/DifficultyStepper";
import {
  GRADE_COLORS,
  formatSec,
  formatSignedOffsetMs,
  formatSpeed,
} from "@chart/chartConstants";
import { type DifficultyName } from "@chart/SmParser";
import {
  BackIcon,
  EditIcon,
  EyeIcon,
  PlayIcon,
  ShareIcon,
} from "../components/Icons";
import { SongSamplePreviewButton } from "../components/SongSamplePreviewButton";
import {
  buildPrepDifficultyOptions,
  pickInitialPrepDifficulty,
  useSongSamplePreview,
} from "../hooks/useSongSamplePreview";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import { personalBestKey } from "../services/libraryStore";
import {
  MAX_AUDIO_OFFSET_MS,
  MAX_SCROLL_SPEED,
  MIN_AUDIO_OFFSET_MS,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
  clampAudioOffsetMs,
  clampScrollSpeed,
} from "../services/settingsStore";
import type {
  LibrarySong,
  PersonalBest,
  PlayLaunchConfig,
  ScrollDirection,
} from "../types/song";

export interface SongPrepSheetProps {
  song: LibrarySong;
  personalBests: Record<string, PersonalBest>;
  defaultScrollSpeed: number;
  defaultScrollDirection: ScrollDirection;
  audioOffsetMs?: number;
  initialDifficulty?: DifficultyName;
  initialAutoplay?: boolean;
  onChangeScrollSpeed?: (speed: number) => void;
  onChangeScrollDirection?: (dir: ScrollDirection) => void;
  onChangeAudioOffset?: (offsetMs: number) => void;
  onEditSong?: (song: LibrarySong) => void;
  onExportSong?: (song: LibrarySong) => void;
  exporting?: boolean;
  isOccluded?: boolean;
  onBack: () => void;
  onPlay: (song: LibrarySong, config: PlayLaunchConfig) => void;
}

/**
 * Calm, unified Mobile App song-prep screen (Ready Card):
 * - Silent DifficultyStepper (0px shift, separated Difficulty + mono Lv N, +5 pips)
 * - Instant chorus preview (`#SAMPLESTART`) + 48px #2563EB Play CTA
 * - 44px Options summary row opening Before -> Options modal (live controls only;
 *   never duplicates parent Difficulty or floats orphan Playback headers).
 */
export function SongPrepSheet({
  song,
  personalBests,
  defaultScrollSpeed,
  defaultScrollDirection,
  audioOffsetMs: initialAudioOffsetMs = 0,
  initialDifficulty,
  initialAutoplay = false,
  onChangeScrollSpeed,
  onChangeScrollDirection,
  onChangeAudioOffset,
  onEditSong,
  onExportSong,
  exporting = false,
  isOccluded = false,
  onBack,
  onPlay,
}: SongPrepSheetProps) {
  const options = useMemo(
    () => buildPrepDifficultyOptions({ difficulties: song.difficulties, smText: song.smText }),
    [song.difficulties, song.smText],
  );

  const [selectedDiff, setSelectedDiff] = useState<DifficultyName>(() =>
    pickInitialPrepDifficulty(options, initialDifficulty),
  );
  const [scrollSpeed, setScrollSpeed] = useState<number>(() =>
    clampScrollSpeed(defaultScrollSpeed),
  );
  const [scrollDirection, setScrollDirection] = useState<ScrollDirection>(
    defaultScrollDirection,
  );
  const [audioOffsetMs, setAudioOffsetMs] = useState<number>(() =>
    clampAudioOffsetMs(initialAudioOffsetMs),
  );
  const [autoplay, setAutoplay] = useState<boolean>(initialAutoplay);
  const [optionsOpen, setOptionsOpen] = useState<boolean>(false);

  const {
    previewState,
    previewProgress,
    previewError,
    togglePreview,
    stopPreview,
  } = useSongSamplePreview({
    audioUrl: song.audioUrl,
    smText: song.smText,
    durationSec: song.durationSec,
    disabled: optionsOpen || isOccluded,
  });

  // Android back swipe & Escape: dismiss Before -> Options first, then return to Library.
  useBackHandler(
    BACK_PRIORITY.MODAL,
    () => {
      setOptionsOpen(false);
      return true;
    },
    optionsOpen,
  );
  useBackHandler(BACK_PRIORITY.SONG_PREP, () => {
    stopPreview();
    onBack();
    return true;
  });

  const activeOption =
    options.find((o) => o.difficulty === selectedDiff) ?? options[0];
  const activePb =
    personalBests[personalBestKey(song.id, activeOption.difficulty)];

  const artUrl = song.jacketUrl ?? song.backgroundUrl ?? song.bannerUrl;
  const isStarterBg = Boolean(
    !song.jacketUrl && artUrl && artUrl.includes("-bg.png"),
  );

  const handleSpeedStep = (delta: number) => {
    const next = clampScrollSpeed(scrollSpeed + delta);
    setScrollSpeed(next);
    onChangeScrollSpeed?.(next);
  };

  const handleDirectionChange = (next: ScrollDirection) => {
    setScrollDirection(next);
    onChangeScrollDirection?.(next);
  };

  const handleOffsetStep = (delta: number) => {
    const next = clampAudioOffsetMs(audioOffsetMs + delta);
    setAudioOffsetMs(next);
    onChangeAudioOffset?.(next);
  };

  const sheetRef = useRef<HTMLDivElement | null>(null);
  const optionsDialogRef = useRef<HTMLDivElement | null>(null);
  const optionsTitleId = useId();
  useDialogFocus(true, sheetRef, { active: !optionsOpen && !isOccluded });
  useDialogFocus(optionsOpen, optionsDialogRef, { active: !isOccluded });

  const handleLaunch = () => {
    stopPreview();
    onPlay(song, {
      difficulty: activeOption.difficulty,
      scrollSpeed,
      scrollDirection,
      autoplay,
    });
  };

  return (
    <div
      ref={sheetRef}
      tabIndex={-1}
      role="dialog"
      aria-modal={!optionsOpen && !isOccluded ? "true" : undefined}
      aria-label={`Prepare ${song.title}`}
      className="absolute inset-0 z-40 flex flex-col bg-[#06080C] overflow-hidden focus:outline-none"
    >
      <div
        aria-hidden={optionsOpen ? "true" : undefined}
        inert={optionsOpen}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
      {/* Subtle atmospheric jacket veil */}
      {artUrl && (
        <div
          aria-hidden="true"
          className="absolute inset-x-0 top-0 h-72 overflow-hidden pointer-events-none"
        >
          <img
            src={artUrl}
            alt=""
            className={`w-full h-full object-cover blur-xl opacity-24 ${
              isStarterBg ? "scale-[1.35]" : "scale-110"
            }`}
          />
          <div className="absolute inset-0 bg-gradient-to-b from-[#06080C]/35 via-[#06080C]/78 to-[#06080C]" />
        </div>
      )}

      {/* Tactile frosted top bar (prevents scrolled title bleed on short/landscape viewports) */}
      <header className="relative z-20 px-4 pt-safe-top pb-2 [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.25rem)] [@media(max-height:500px)]:pb-1.5 bg-[#06080C]/88 backdrop-blur-md border-b border-white/[0.06] flex items-center justify-between gap-3 shrink-0">
        <button
          type="button"
          onClick={() => {
            stopPreview();
            onBack();
          }}
          aria-label="Back to library"
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <BackIcon />
          <span>Back</span>
        </button>

        {!song.isStarter && onEditSong ? (
          <button
            type="button"
            onClick={() => {
              stopPreview();
              onEditSong(song);
            }}
            aria-label={`Edit ${song.title}`}
            className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <EditIcon />
            <span>Edit</span>
          </button>
        ) : onExportSong ? (
          <button
            type="button"
            disabled={exporting}
            aria-busy={exporting || undefined}
            onClick={() => onExportSong(song)}
            aria-label={
              exporting
                ? `Exporting ${song.title}`
                : `Export ${song.title} as StepMania ZIP`
            }
            className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <ShareIcon />
            <span>{exporting ? "Exporting…" : "Export"}</span>
          </button>
        ) : (
          <span className="w-11 h-11 shrink-0" />
        )}
      </header>

      {/* Vertically balanced calm Ready Card body */}
      <div className="relative z-10 flex-1 min-h-0 sc-scroll px-4 pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)] flex flex-col">
        <div className="my-auto w-full max-w-md [@media(max-height:500px)]:max-w-lg mx-auto pt-2 pb-4 space-y-5 [@media(min-height:501px)_and_(max-height:600px)]:pb-2 [@media(min-height:501px)_and_(max-height:600px)]:space-y-3.5 [@media(max-height:500px)]:py-1.5 [@media(max-height:500px)]:space-y-2">
          {/* Song identity (compact horizontal row in landscape so Play + Options sit cleanly above 390px) */}
          <section className="flex flex-col items-center text-center gap-3 [@media(min-height:501px)_and_(max-height:600px)]:gap-2 [@media(max-height:500px)_and_(min-width:420px)]:flex-row [@media(max-height:500px)_and_(min-width:420px)]:items-center [@media(max-height:500px)_and_(min-width:420px)]:text-left [@media(max-height:500px)_and_(min-width:420px)]:gap-3.5">
            <div className="w-32 h-32 [@media(min-height:501px)_and_(max-height:600px)]:w-24 [@media(min-height:501px)_and_(max-height:600px)]:h-24 [@media(max-height:500px)]:w-16 [@media(max-height:500px)]:h-16 rounded-2xl [@media(max-height:500px)]:rounded-xl overflow-hidden bg-[#131927] ring-1 ring-white/[0.14] shadow-[0_18px_40px_rgba(0,0,0,0.65)] shrink-0">
              {artUrl ? (
                <img
                  src={artUrl}
                  alt=""
                  className={`w-full h-full object-cover ${
                    isStarterBg ? "scale-[1.28]" : "scale-100"
                  }`}
                />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-[#CBD5E1] font-bold text-2xl [@media(max-height:500px)]:text-lg sc-mono tabular-nums">
                  {Math.round(song.bpm)}
                </div>
              )}
            </div>

            <div className="space-y-1 [@media(max-height:500px)]:space-y-0.5 max-w-full min-w-0 flex-1 px-2 [@media(max-height:500px)_and_(min-width:420px)]:px-0">
              <h1 className="text-[22px] [@media(max-height:500px)]:text-[18px] font-semibold tracking-tight text-[#F8FAFC] leading-snug break-words [@media(max-height:500px)]:line-clamp-2">
                {song.title}
              </h1>
              <div className="flex flex-col items-center [@media(max-height:500px)_and_(min-width:420px)]:flex-row [@media(max-height:500px)_and_(min-width:420px)]:flex-wrap [@media(max-height:500px)_and_(min-width:420px)]:items-center [@media(max-height:500px)_and_(min-width:420px)]:gap-x-2">
                {song.subtitle && (
                  <div className="text-[13px] text-[#CBD5E1] break-words">
                    {song.subtitle}
                  </div>
                )}
                <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums flex items-center justify-center [@media(max-height:500px)_and_(min-width:420px)]:justify-start gap-2 pt-0.5 [@media(max-height:500px)_and_(min-width:420px)]:pt-0">
                  <span>{Math.round(song.bpm)} BPM</span>
                  {song.durationSec > 0 && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span>{formatSec(song.durationSec)}</span>
                    </>
                  )}
                </div>
              </div>
            </div>

            {song.audioUrl && (
              <SongSamplePreviewButton
                audioUrl={song.audioUrl}
                previewState={previewState}
                previewProgress={previewProgress}
                onToggle={togglePreview}
              />
            )}
          </section>

          {previewError && (
            <p
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="rounded-xl border border-white/[0.1] bg-[#0B0F17] px-3 py-2 text-[12px] text-[#CBD5E1] text-center"
            >
              {previewError}
            </p>
          )}

          {/* Silent Difficulty Stepper + live note count / PB */}
          <section aria-label="Difficulty" className="space-y-2.5">
            <DifficultyStepper
              charts={options}
              selected={activeOption.difficulty}
              onSelect={setSelectedDiff}
            />

            <div className="flex items-center justify-between gap-2 px-1 text-[12px] sc-mono tabular-nums text-[#94A3B8]">
              <span>
                {activeOption.noteCount !== null
                  ? `${activeOption.noteCount} notes`
                  : "4-panel"}
              </span>
              {activePb ? (
                <span
                  className={`px-2 py-0.5 rounded-md border font-semibold leading-none ${GRADE_COLORS[activePb.bestGrade]}`}
                >
                  Best {activePb.bestGrade} {activePb.bestAccuracy.toFixed(1)}%
                </span>
              ) : (
                <span>Not played yet</span>
              )}
            </div>
          </section>

          {/* Primary Play CTA + single-line Options summary */}
          <section className="space-y-2.5">
            <button
              type="button"
              onClick={handleLaunch}
              className="btn-accent w-full h-12 rounded-2xl text-[15px] font-semibold inline-flex items-center justify-center gap-2 cursor-pointer text-white active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
            >
              {autoplay ? <EyeIcon /> : <PlayIcon />}
              <span>{autoplay ? "Autoplay" : "Play"}</span>
            </button>

            <button
              type="button"
              onClick={() => setOptionsOpen(true)}
              className="w-full min-h-[44px] px-4 rounded-xl border border-white/[0.1] bg-[#0B0F17] hover:bg-[#131927] flex items-center justify-between gap-3 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <span className="text-[14px] font-medium text-[#E2E8F0] shrink-0">
                Options
              </span>
              <span className="min-w-0 inline-flex items-center gap-2 text-[12px] sc-mono tabular-nums text-[#94A3B8]">
                <span className="truncate">
                  {formatSpeed(scrollSpeed)}{" "}
                  <span aria-hidden="true">·</span>{" "}
                  <span aria-hidden="true">
                    {scrollDirection === "down" ? "↓" : "↑"}
                  </span>{" "}
                  {scrollDirection === "down" ? "Down" : "Up"}
                  {autoplay && (
                    <span className="text-[#7DD3FC] font-sans font-semibold">
                      {" "}
                      <span aria-hidden="true">·</span> Autoplay
                    </span>
                  )}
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
                  className="shrink-0"
                >
                  <polyline points="9 18 15 12 9 6" />
                </svg>
              </span>
            </button>
          </section>
        </div>
      </div>

      </div>

      {/* Before -> Options modal (live controls only; zero duplicated Difficulty or orphan headers) */}
      {optionsOpen && (
        <div
          ref={optionsDialogRef}
          tabIndex={-1}
          role="dialog"
          aria-modal="true"
          aria-labelledby={optionsTitleId}
          className="absolute inset-0 z-50 bg-[#06080C]/82 backdrop-blur-md flex flex-col px-4 pt-safe-top pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)] sc-scroll focus:outline-none"
        >
          <div className="my-auto w-full max-w-[360px] mx-auto rounded-2xl border border-white/[0.12] bg-[#0C1019] p-3.5 min-[360px]:p-4 space-y-4 [@media(max-height:500px)]:p-3 [@media(max-height:500px)]:space-y-2 shadow-2xl">
            <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="justify-self-start min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <BackIcon />
                <span>Back</span>
              </button>
              <h2
                id={optionsTitleId}
                className="text-center text-[15px] font-semibold text-[#F8FAFC] whitespace-nowrap"
              >
                Options
              </h2>
              <span aria-hidden="true" />
            </div>

            <div className="space-y-3 [@media(max-height:500px)]:space-y-1.5">
              {/* Scroll Speed (zero-shift rail: 156px at <360px, 180px at >=360px) */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[14px] font-medium text-[#E2E8F0]">
                  Scroll Speed
                </span>
                <div
                  role="group"
                  aria-label="Scroll speed"
                  className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden"
                >
                  <button
                    type="button"
                    aria-label="Decrease scroll speed"
                    disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                    onClick={() => handleSpeedStep(-SCROLL_SPEED_STEP)}
                    className="h-11 rounded-l-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    −
                  </button>
                  <span
                    role="status"
                    aria-live="polite"
                    aria-atomic="true"
                    className="text-center text-[14px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                  >
                    {formatSpeed(scrollSpeed)}
                  </span>
                  <button
                    type="button"
                    aria-label="Increase scroll speed"
                    disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                    onClick={() => handleSpeedStep(SCROLL_SPEED_STEP)}
                    className="h-11 rounded-r-xl inline-flex items-center justify-center text-[18px] font-semibold text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    +
                  </button>
                </div>
              </div>

              {/* Direction (zero-shift rail, neutral #1E293B active pill) */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[14px] font-medium text-[#E2E8F0]">
                  Direction
                </span>
                <div
                  role="group"
                  aria-label="Scroll direction"
                  className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-2 p-0.5 rounded-xl border border-white/[0.1] bg-[#06080C]"
                >
                  {(["up", "down"] as const).map((dir) => {
                    const active = scrollDirection === dir;
                    return (
                      <button
                        key={dir}
                        type="button"
                        aria-pressed={active}
                        onClick={() => handleDirectionChange(dir)}
                        className={`relative min-h-[44px] rounded-[10px] text-[13px] font-semibold border transition cursor-pointer inline-flex items-center justify-center focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                          active
                            ? "bg-[#1E293B] border-white/[0.16] text-[#F8FAFC]"
                            : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#F8FAFC]"
                        }`}
                      >
                        <span aria-hidden="true" className="mr-1">
                          {dir === "down" ? "↓" : "↑"}
                        </span>
                        <span>{dir === "down" ? "Down" : "Up"}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Audio Sync (zero-shift rail) */}
              {onChangeAudioOffset && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-[#E2E8F0]">
                    Audio Sync
                  </span>
                  <div
                    role="group"
                    aria-label="Audio sync"
                    className="w-[156px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden"
                  >
                    <button
                      type="button"
                      aria-label="Decrease audio sync"
                      disabled={audioOffsetMs <= MIN_AUDIO_OFFSET_MS}
                      onClick={() => handleOffsetStep(-5)}
                      className="h-11 rounded-l-xl inline-flex items-center justify-center text-[14px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      −5
                    </button>
                    <span
                      role="status"
                      aria-live="polite"
                      aria-atomic="true"
                      className="text-center text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                    >
                      {formatSignedOffsetMs(audioOffsetMs)}
                    </span>
                    <button
                      type="button"
                      aria-label="Increase audio sync"
                      disabled={audioOffsetMs >= MAX_AUDIO_OFFSET_MS}
                      onClick={() => handleOffsetStep(5)}
                      className="h-11 rounded-r-xl inline-flex items-center justify-center text-[14px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                    >
                      +5
                    </button>
                  </div>
                </div>
              )}

              {/* Autoplay */}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[14px] font-medium text-[#E2E8F0]">
                  Autoplay
                </span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={autoplay}
                  aria-label="Toggle autoplay"
                  onClick={() => setAutoplay((prev) => !prev)}
                  className="relative w-14 min-h-[44px] rounded-xl inline-flex items-center justify-end shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  <span
                    aria-hidden="true"
                    className={`w-12 h-7 rounded-full border transition flex items-center px-0.5 ${
                      autoplay
                        ? "bg-[#1E293B] border-[#38BDF8]/65 justify-end"
                        : "bg-[#06080C] border-white/[0.16] justify-start"
                    }`}
                  >
                    <span
                      className={`w-5 h-5 rounded-full shadow transition ${
                        autoplay ? "bg-[#38BDF8]" : "bg-[#94A3B8]"
                      }`}
                    />
                  </span>
                </button>
              </div>
            </div>

            <button
              type="button"
              onClick={() => setOptionsOpen(false)}
              className="btn-accent w-full h-12 [@media(max-height:500px)]:h-11 rounded-xl text-[15px] font-semibold text-white cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
            >
              Done
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
