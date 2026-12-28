import { useMemo, useState } from "react";
import {
  GRADE_COLORS,
  formatSec,
  formatSpeed,
} from "@chart/chartConstants";
import { parseSm, type DifficultyName } from "@chart/SmParser";
import {
  BackIcon,
  CheckIcon,
  EditIcon,
  EyeIcon,
  PlayIcon,
  ShareIcon,
} from "../components/Icons";
import { personalBestKey } from "../services/libraryStore";
import {
  MAX_SCROLL_SPEED,
  MIN_SCROLL_SPEED,
  SCROLL_SPEED_STEP,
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
  initialDifficulty?: DifficultyName;
  initialAutoplay?: boolean;
  onChangeScrollSpeed?: (speed: number) => void;
  onChangeScrollDirection?: (dir: ScrollDirection) => void;
  onEditSong?: (song: LibrarySong) => void;
  onExportSong?: (song: LibrarySong) => void;
  exporting?: boolean;
  onBack: () => void;
  onPlay: (song: LibrarySong, config: PlayLaunchConfig) => void;
}

interface PrepDifficultyOption {
  difficulty: DifficultyName;
  meter: number;
  noteCount: number | null;
}

const DIFF_ACCENT: Record<
  DifficultyName,
  { bar: string; selected: string; badge: string }
> = {
  Beginner: {
    bar: "border-l-[#38BDF8]",
    selected: "bg-[#38BDF8]/[0.12] border-[#38BDF8]/55 text-[#F8FAFC]",
    badge: "text-[#7DD3FC]",
  },
  Easy: {
    bar: "border-l-[#22C55E]",
    selected: "bg-[#22C55E]/[0.12] border-[#22C55E]/55 text-[#F8FAFC]",
    badge: "text-[#4ADE80]",
  },
  Medium: {
    bar: "border-l-[#F59E0B]",
    selected: "bg-[#F59E0B]/[0.12] border-[#F59E0B]/55 text-[#F8FAFC]",
    badge: "text-[#FBBF24]",
  },
  Hard: {
    bar: "border-l-[#FF3B5C]",
    selected: "bg-[#FF3B5C]/[0.12] border-[#FF3B5C]/55 text-[#F8FAFC]",
    badge: "text-[#FF6B84]",
  },
  Challenge: {
    bar: "border-l-[#A855F7]",
    selected: "bg-[#A855F7]/[0.12] border-[#A855F7]/55 text-[#F8FAFC]",
    badge: "text-[#C084FC]",
  },
};

function pickInitialDifficulty(
  options: readonly PrepDifficultyOption[],
  preferred?: DifficultyName,
): DifficultyName {
  if (preferred && options.some((o) => o.difficulty === preferred)) {
    return preferred;
  }
  if (options.some((o) => o.difficulty === "Hard")) return "Hard";
  if (options.some((o) => o.difficulty === "Medium")) return "Medium";
  return options[options.length - 1]?.difficulty ?? "Hard";
}

export function SongPrepSheet({
  song,
  personalBests,
  defaultScrollSpeed,
  defaultScrollDirection,
  initialDifficulty,
  initialAutoplay = false,
  onChangeScrollSpeed,
  onChangeScrollDirection,
  onEditSong,
  onExportSong,
  exporting = false,
  onBack,
  onPlay,
}: SongPrepSheetProps) {
  const options = useMemo<PrepDifficultyOption[]>(() => {
    const parsed = song.smText ? parseSm(song.smText) : null;
    if (parsed && parsed.charts.length > 0) {
      return parsed.charts.map((c) => ({
        difficulty: c.difficulty,
        meter: c.meter,
        noteCount: c.notes.filter((n) => n.kind !== "mine").length,
      }));
    }
    if (song.difficulties.length > 0) {
      return song.difficulties.map((d) => ({
        difficulty: d.difficulty,
        meter: d.meter,
        noteCount: null,
      }));
    }
    return [{ difficulty: "Hard", meter: 1, noteCount: null }];
  }, [song.difficulties, song.smText]);

  const [selectedDiff, setSelectedDiff] = useState<DifficultyName>(() =>
    pickInitialDifficulty(options, initialDifficulty),
  );
  const [scrollSpeed, setScrollSpeed] = useState<number>(() =>
    clampScrollSpeed(defaultScrollSpeed),
  );
  const [scrollDirection, setScrollDirection] = useState<ScrollDirection>(
    defaultScrollDirection,
  );
  const [autoplay, setAutoplay] = useState<boolean>(initialAutoplay);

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

  const handleLaunch = () => {
    const activeDiff = options.some((o) => o.difficulty === selectedDiff)
      ? selectedDiff
      : options[0].difficulty;
    onPlay(song, {
      difficulty: activeDiff,
      scrollSpeed,
      scrollDirection,
      autoplay,
    });
  };

  return (
    <div
      role="dialog"
      aria-label={`Prepare ${song.title}`}
      className="absolute inset-0 z-40 flex flex-col bg-[#06080C] overflow-hidden"
    >
      {/* Subtle atmospheric jacket veil */}
      {artUrl && (
        <div
          aria-hidden="true"
          className="absolute inset-x-0 top-0 h-56 overflow-hidden pointer-events-none"
        >
          <img
            src={artUrl}
            alt=""
            className={`w-full h-full object-cover blur-xl opacity-25 ${
              isStarterBg ? "scale-[1.35]" : "scale-110"
            }`}
          />
          <div className="absolute inset-0 bg-gradient-to-b from-[#06080C]/40 via-[#06080C]/75 to-[#06080C]" />
        </div>
      )}

      {/* Top navigation row */}
      <header className="relative z-10 px-4 pt-safe-top pb-2 flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back to library"
          className="w-11 h-11 shrink-0 rounded-xl bg-[#0B0F17]/80 border border-white/[0.12] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition"
        >
          <BackIcon />
        </button>

        {!song.isStarter && onEditSong ? (
          <button
            type="button"
            onClick={() => onEditSong(song)}
            aria-label={`Edit ${song.title}`}
            className="min-w-[44px] h-11 px-3 rounded-xl bg-[#0B0F17]/80 border border-white/[0.12] text-[#E2E8F0] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-95 transition"
          >
            <EditIcon />
            <span>Edit</span>
          </button>
        ) : onExportSong ? (
          <button
            type="button"
            disabled={exporting}
            onClick={() => onExportSong(song)}
            aria-label={`Export ${song.title} as StepMania ZIP`}
            className="min-w-[44px] h-11 px-3 rounded-xl bg-[#0B0F17]/80 border border-white/[0.12] text-[#E2E8F0] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 active:scale-95 transition"
          >
            <ShareIcon />
            <span>{exporting ? "Exporting..." : "Export"}</span>
          </button>
        ) : (
          <span className="w-11 h-11 shrink-0" />
        )}
      </header>

      {/* Main scrollable prep body */}
      <div className="relative z-10 flex-1 min-h-0 sc-scroll px-4 pb-6 space-y-5">
        {/* Hero artwork + metadata */}
        <section className="flex items-center gap-4 pt-1">
          <div className="w-[84px] h-[84px] rounded-2xl overflow-hidden bg-[#131927] border border-white/[0.12] shadow-2xl shrink-0">
            {artUrl ? (
              <img
                src={artUrl}
                alt=""
                className={`w-full h-full object-cover ${
                  isStarterBg ? "scale-[1.28]" : "scale-100"
                }`}
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-[#38BDF8] font-bold text-xl sc-mono tabular-nums">
                {Math.round(song.bpm)}
              </div>
            )}
          </div>
          <div className="min-w-0 flex-1 space-y-1">
            <h1 className="text-[20px] font-semibold tracking-tight text-[#F8FAFC] leading-snug line-clamp-2">
              {song.title}
            </h1>
            {song.subtitle && (
              <div className="text-[13px] text-[#CBD5E1] truncate">
                {song.subtitle}
              </div>
            )}
            <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums flex items-center gap-2.5 pt-0.5">
              <span>{Math.round(song.bpm)} BPM</span>
              {song.durationSec > 0 && <span>{formatSec(song.durationSec)}</span>}
            </div>
          </div>
        </section>

        {/* Difficulty selector list */}
        <section aria-label="Select difficulty" className="space-y-2.5">
          <div className="flex items-center justify-between px-0.5">
            <h2 className="text-[14px] font-semibold text-[#E2E8F0]">
              Difficulty
            </h2>
            <span className="text-[12px] text-[#94A3B8] sc-mono tabular-nums">
              {options.length} chart{options.length === 1 ? "" : "s"}
            </span>
          </div>

          <div
            className={`grid gap-2.5 ${
              options.length > 1 ? "grid-cols-2" : "grid-cols-1"
            }`}
          >
            {options.map((opt) => {
              const active = opt.difficulty === selectedDiff;
              const accent = DIFF_ACCENT[opt.difficulty];
              const pb = personalBests[personalBestKey(song.id, opt.difficulty)];
              return (
                <button
                  key={opt.difficulty}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setSelectedDiff(opt.difficulty)}
                  className={`min-h-[76px] rounded-2xl p-3 text-left border border-l-[3px] transition cursor-pointer flex flex-col justify-between gap-2 active:scale-[0.985] ${
                    accent.bar
                  } ${
                    active
                      ? accent.selected
                      : "bg-[#0B0F17] border-white/[0.08] text-[#E2E8F0] hover:border-white/[0.15]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[14px] font-semibold tracking-tight flex items-center gap-1.5 min-w-0 truncate">
                      {active && (
                        <span className={accent.badge}>
                          <CheckIcon />
                        </span>
                      )}
                      <span className="truncate">{opt.difficulty}</span>
                    </span>
                    <span
                      className={`shrink-0 text-[12px] font-semibold sc-mono tabular-nums ${
                        active ? accent.badge : "text-[#94A3B8]"
                      }`}
                    >
                      Lv {opt.meter}
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 text-[11px] sc-mono tabular-nums">
                    <span className={active ? "text-[#CBD5E1]" : "text-[#94A3B8]"}>
                      {opt.noteCount !== null ? `${opt.noteCount} notes` : "4-panel"}
                    </span>
                    {pb ? (
                      <span
                        className={`px-1.5 py-0.5 rounded border font-semibold leading-none ${GRADE_COLORS[pb.bestGrade]}`}
                      >
                        {pb.bestGrade} {pb.bestAccuracy.toFixed(1)}%
                      </span>
                    ) : (
                      <span className="text-[#64748B] font-sans">Not played</span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Play options */}
        <section
          aria-label="Play options"
          className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-4"
        >
          {/* Symmetric Scroll Direction toggle */}
          <div className="space-y-2">
            <div className="text-[13px] font-medium text-[#E2E8F0]">
              Scroll Direction
            </div>
            <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-[#070A10] border border-white/[0.08]">
              {(["down", "up"] as const).map((dir) => {
                const active = scrollDirection === dir;
                return (
                  <button
                    key={dir}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleDirectionChange(dir)}
                    className={`min-h-[44px] rounded-lg text-[14px] font-semibold border transition cursor-pointer ${
                      active
                        ? "bg-[#1C263B] border-[#38BDF8]/55 text-[#F8FAFC]"
                        : "bg-transparent border-transparent text-[#94A3B8] hover:text-[#CBD5E1]"
                    }`}
                  >
                    {dir === "down" ? "Downscroll" : "Upscroll"}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Scroll Speed */}
          <div className="flex items-center justify-between gap-3 pt-3 border-t border-white/[0.07]">
            <div>
              <div className="text-[13px] font-medium text-[#E2E8F0]">
                Scroll Speed
              </div>
              <div className="text-[12px] text-[#94A3B8]">
                Note reading speed
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label="Decrease scroll speed"
                disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                onClick={() => handleSpeedStep(-SCROLL_SPEED_STEP)}
                className="w-11 h-11 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35 active:scale-95"
              >
                -
              </button>
              <span
                aria-live="polite"
                className="w-16 text-center text-[15px] font-semibold sc-mono tabular-nums text-[#38BDF8]"
              >
                {formatSpeed(scrollSpeed)}
              </span>
              <button
                type="button"
                aria-label="Increase scroll speed"
                disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                onClick={() => handleSpeedStep(SCROLL_SPEED_STEP)}
                className="w-11 h-11 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35 active:scale-95"
              >
                +
              </button>
            </div>
          </div>

          {/* Autoplay / Watch toggle */}
          <div className="flex items-center justify-between gap-3 pt-3 border-t border-white/[0.07]">
            <div className="flex items-center gap-2.5 min-w-0">
              <span className="w-9 h-9 rounded-xl bg-[#131927] border border-white/[0.08] text-[#38BDF8] inline-flex items-center justify-center shrink-0">
                <EyeIcon />
              </span>
              <div className="min-w-0">
                <div className="text-[14px] font-medium text-[#E2E8F0]">
                  Autoplay (Watch)
                </div>
                <div className="text-[12px] text-[#94A3B8]">
                  Preview chart without saving score
                </div>
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={autoplay}
              aria-label="Toggle autoplay watch mode"
              onClick={() => setAutoplay((prev) => !prev)}
              className="relative w-14 min-h-[44px] inline-flex items-center justify-end shrink-0 cursor-pointer"
            >
              <span
                className={`w-12 h-7 rounded-full border transition flex items-center px-0.5 ${
                  autoplay
                    ? "bg-[#2563EB] border-[#38BDF8]/60 justify-end"
                    : "bg-[#131927] border-white/[0.16] justify-start"
                }`}
              >
                <span className="w-5 h-5 rounded-full bg-[#F8FAFC] shadow" />
              </span>
            </button>
          </div>
        </section>
      </div>

      {/* Frosted bottom action bar */}
      <footer className="relative z-10 px-4 pt-3 pb-safe-nav bg-[#06080C]/90 backdrop-blur-xl border-t border-white/[0.08]">
        <button
          type="button"
          onClick={handleLaunch}
          className="btn-accent w-full h-14 rounded-2xl text-[16px] font-semibold tracking-wide inline-flex items-center justify-center gap-2.5 cursor-pointer"
        >
          {autoplay ? <EyeIcon /> : <PlayIcon />}
          <span>{autoplay ? "Watch" : "Play"}</span>
        </button>
      </footer>
    </div>
  );
}
