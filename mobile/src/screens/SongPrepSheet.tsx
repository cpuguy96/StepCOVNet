import { useMemo, useState } from "react";
import {
  DIFFICULTY_STYLES,
  GRADE_COLORS,
  formatSec,
  formatSpeed,
} from "@chart/chartConstants";
import { parseSm, type DifficultyName } from "@chart/SmParser";
import { BackIcon, CheckIcon, EyeIcon, PlayIcon } from "../components/Icons";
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
  onBack: () => void;
  onPlay: (song: LibrarySong, config: PlayLaunchConfig) => void;
}

interface PrepDifficultyOption {
  difficulty: DifficultyName;
  meter: number;
  noteCount: number | null;
}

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
  const isStarterBg = Boolean(artUrl && artUrl.includes("-bg.png"));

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
      {/* Blurred song artwork backdrop */}
      {artUrl && (
        <div
          aria-hidden="true"
          className="absolute inset-x-0 top-0 h-64 overflow-hidden pointer-events-none"
        >
          <img
            src={artUrl}
            alt=""
            className={`w-full h-full object-cover blur-2xl opacity-35 ${
              isStarterBg ? "scale-[1.45]" : "scale-125"
            }`}
          />
          <div className="absolute inset-0 bg-gradient-to-b from-[#06080C]/45 via-[#06080C]/70 to-[#06080C]" />
        </div>
      )}

      {/* Header */}
      <header className="relative z-10 px-4 pt-safe-top pb-4 flex items-center gap-3">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back to library"
          className="w-11 h-11 shrink-0 rounded-xl bg-[#0C1019]/80 border border-white/[0.14] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition"
        >
          <BackIcon />
        </button>
        <div className="min-w-0 flex-1">
          <h1 className="text-[20px] font-bold tracking-tight text-[#F8FAFC] truncate leading-tight">
            {song.title}
          </h1>
          <div className="text-[13px] text-[#CBD5E1] sc-mono tabular-nums mt-0.5 flex items-center gap-2.5">
            <span>{Math.round(song.bpm)} BPM</span>
            {song.durationSec > 0 && <span>{formatSec(song.durationSec)}</span>}
            {song.subtitle && (
              <span className="font-sans text-[#94A3B8] truncate">{song.subtitle}</span>
            )}
          </div>
        </div>
      </header>

      {/* Main scrollable prep body */}
      <div className="relative z-10 flex-1 min-h-0 sc-scroll px-4 pb-6 space-y-5">
        {/* Difficulty selector grid */}
        <section aria-label="Select difficulty" className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-[13px] font-semibold uppercase tracking-wider text-[#94A3B8]">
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
              const style = DIFFICULTY_STYLES[opt.difficulty];
              const pb = personalBests[personalBestKey(song.id, opt.difficulty)];
              return (
                <button
                  key={opt.difficulty}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setSelectedDiff(opt.difficulty)}
                  className={`min-h-[76px] rounded-2xl p-3 text-left border transition cursor-pointer flex flex-col justify-between gap-2 active:scale-[0.985] ${
                    active
                      ? `${style.active} ring-1 ring-current shadow-lg`
                      : "bg-[#0C1019]/92 border-white/[0.1] text-[#E2E8F0]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[14px] font-bold tracking-tight flex items-center gap-1.5">
                      {active && <CheckIcon />}
                      <span>{opt.difficulty}</span>
                    </span>
                    <span className="px-1.5 py-0.5 rounded-md bg-black/30 text-[12px] font-bold sc-mono tabular-nums">
                      Lv {opt.meter}
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 text-[11px] sc-mono tabular-nums">
                    <span className={active ? "opacity-90" : "text-[#94A3B8]"}>
                      {opt.noteCount !== null ? `${opt.noteCount} notes` : "4-panel"}
                    </span>
                    {pb ? (
                      <span
                        className={`px-1.5 py-0.5 rounded border font-bold leading-none ${GRADE_COLORS[pb.bestGrade]}`}
                      >
                        {pb.bestGrade} · {pb.bestAccuracy.toFixed(1)}%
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
          className="rounded-2xl bg-[#0C1019]/92 border border-white/[0.09] p-4 space-y-4"
        >
          {/* Scroll Direction */}
          <div className="space-y-2">
            <div className="text-[13px] font-semibold text-[#E2E8F0]">
              Scroll Direction
            </div>
            <div className="grid grid-cols-2 gap-2">
              {(["down", "up"] as const).map((dir) => {
                const active = scrollDirection === dir;
                return (
                  <button
                    key={dir}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleDirectionChange(dir)}
                    className={`min-h-[48px] rounded-xl border text-[14px] font-semibold transition cursor-pointer ${
                      active
                        ? "bg-[#2563EB]/25 border-[#38BDF8] text-[#F8FAFC]"
                        : "bg-[#131927] border-white/[0.1] text-[#94A3B8]"
                    }`}
                  >
                    {dir === "down" ? "Downscroll" : "Upscroll"}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Scroll Speed */}
          <div className="flex items-center justify-between gap-3 pt-1 border-t border-white/[0.07]">
            <div>
              <div className="text-[13px] font-semibold text-[#E2E8F0]">
                Scroll Speed
              </div>
              <div className="text-[12px] text-[#94A3B8]">
                Note reading speed
              </div>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                aria-label="Decrease scroll speed"
                disabled={scrollSpeed <= MIN_SCROLL_SPEED}
                onClick={() => handleSpeedStep(-SCROLL_SPEED_STEP)}
                className="w-12 h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-bold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35 active:scale-95"
              >
                -
              </button>
              <span
                aria-live="polite"
                className="w-16 text-center text-[16px] font-bold sc-mono tabular-nums text-[#38BDF8]"
              >
                {formatSpeed(scrollSpeed)}
              </span>
              <button
                type="button"
                aria-label="Increase scroll speed"
                disabled={scrollSpeed >= MAX_SCROLL_SPEED}
                onClick={() => handleSpeedStep(SCROLL_SPEED_STEP)}
                className="w-12 h-12 rounded-xl bg-[#131927] border border-white/[0.12] text-[20px] font-bold text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-35 active:scale-95"
              >
                +
              </button>
            </div>
          </div>

          {/* Autoplay / Watch toggle */}
          <div className="flex items-center justify-between gap-3 pt-2 border-t border-white/[0.07]">
            <div className="flex items-center gap-2.5 min-w-0">
              <span className="w-9 h-9 rounded-xl bg-[#131927] border border-white/[0.1] text-[#38BDF8] inline-flex items-center justify-center shrink-0">
                <EyeIcon />
              </span>
              <div className="min-w-0">
                <div className="text-[14px] font-semibold text-[#E2E8F0]">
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
              className="relative w-14 min-h-[48px] inline-flex items-center justify-end shrink-0 cursor-pointer"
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

      {/* Bottom safe-area action bar */}
      <footer className="relative z-10 px-4 pt-3 pb-safe-nav bg-gradient-to-t from-[#06080C] via-[#06080C]/95 to-transparent">
        <button
          type="button"
          onClick={handleLaunch}
          className="btn-accent w-full h-14 rounded-2xl text-[17px] font-bold tracking-wide inline-flex items-center justify-center gap-2.5 cursor-pointer"
        >
          {autoplay ? <EyeIcon /> : <PlayIcon />}
          <span>{autoplay ? "WATCH" : "PLAY"}</span>
        </button>
      </footer>
    </div>
  );
}
