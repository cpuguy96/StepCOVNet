import { useCallback, useEffect, useMemo, useState } from "react";
import { GRADE_COLORS, formatSec } from "@chart/chartConstants";
import type { LibrarySong, PersonalBest } from "../types/song";
import { personalBestKey } from "../services/libraryStore";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import {
  CloseIcon,
  MoreHorizontalIcon,
  MusicNoteIcon,
  PlayIcon,
  PlusIcon,
  SearchIcon,
} from "../components/Icons";

type LibraryFilter = "all" | "user" | "starters";

export interface LibraryScreenProps {
  songs: LibrarySong[];
  personalBests: Record<string, PersonalBest>;
  loading: boolean;
  onPlaySong: (song: LibrarySong) => void;
  onEditSong: (song: LibrarySong) => void;
  onGoToGenerate: () => void;
}

function bestAcrossDifficulties(
  song: LibrarySong,
  personalBests: Record<string, PersonalBest>,
): PersonalBest | null {
  let best: PersonalBest | null = null;
  for (const d of song.difficulties) {
    const entry = personalBests[personalBestKey(song.id, d.difficulty)];
    if (!entry) continue;
    if (!best || entry.bestAccuracy > best.bestAccuracy) {
      best = entry;
    }
  }
  return best;
}

function difficultyRangeLabel(song: LibrarySong): string | null {
  if (song.difficulties.length === 0) return null;
  const meters = song.difficulties
    .map((d) => d.meter)
    .filter((m) => Number.isFinite(m));
  if (meters.length === 0) return null;
  const min = Math.min(...meters);
  const max = Math.max(...meters);
  return min === max ? `Lv ${min}` : `Lv ${min}-${max}`;
}

export function shouldLibraryBackClearSearch(
  showSearch: boolean,
  query: string,
): boolean {
  return showSearch && query.trim().length > 0;
}

export function LibraryScreen({
  songs,
  personalBests,
  loading,
  onPlaySong,
  onEditSong,
  onGoToGenerate,
}: LibraryScreenProps) {
  const [filter, setFilter] = useState<LibraryFilter>("all");
  const [query, setQuery] = useState<string>("");

  const userSongs = useMemo(() => songs.filter((s) => !s.isStarter), [songs]);
  const starterSongs = useMemo(() => songs.filter((s) => s.isStarter), [songs]);

  const normalizedQuery = query.trim().toLowerCase();
  const matchesQuery = useCallback(
    (song: LibrarySong) => {
      if (!normalizedQuery) return true;
      return (
        song.title.toLowerCase().includes(normalizedQuery) ||
        song.subtitle.toLowerCase().includes(normalizedQuery)
      );
    },
    [normalizedQuery],
  );

  const filteredUserSongs = useMemo(
    () => userSongs.filter(matchesQuery),
    [matchesQuery, userSongs],
  );
  const filteredStarterSongs = useMemo(
    () => starterSongs.filter(matchesQuery),
    [matchesQuery, starterSongs],
  );

  const showSearch = songs.length > 3;

  // Clear hidden search query if songs are deleted down to <= 3 so it can never filter invisibly
  useEffect(() => {
    if (!showSearch && query.length > 0) {
      setQuery("");
    }
  }, [query.length, showSearch]);

  // Swiping back (or Escape) clears an active visible Library search filter before leaving the app
  useBackHandler(
    BACK_PRIORITY.TAB_SUBSTATE,
    () => {
      setQuery("");
      return true;
    },
    shouldLibraryBackClearSearch(showSearch, query),
  );

  const visibleCount =
    filter === "user"
      ? filteredUserSongs.length
      : filter === "starters"
        ? filteredStarterSongs.length
        : filteredUserSongs.length + filteredStarterSongs.length;

  const renderSongRow = (song: LibrarySong) => {
    const best = bestAcrossDifficulties(song, personalBests);
    const rangeLabel = difficultyRangeLabel(song);
    const thumbUrl = song.jacketUrl ?? song.backgroundUrl ?? song.bannerUrl;
    const isStarterBgThumb = Boolean(
      !song.jacketUrl && thumbUrl && thumbUrl.includes("-bg.png"),
    );

    return (
      <article
        key={song.id}
        className="group rounded-2xl bg-[#0B0F17] border border-white/[0.08] hover:border-white/[0.14] transition flex items-center gap-2 pr-1.5 pl-2.5 py-2.5"
      >
        {/* Tap-anywhere main row opening Song Prep */}
        <button
          type="button"
          onClick={() => onPlaySong(song)}
          aria-label={`Open ${song.title}`}
          className="min-w-0 flex-1 flex items-center gap-3 text-left cursor-pointer active:opacity-85 transition"
        >
          <div className="relative w-16 h-16 rounded-xl overflow-hidden bg-[#131927] border border-white/[0.08] shrink-0">
            {thumbUrl ? (
              <img
                src={thumbUrl}
                alt=""
                className={`w-full h-full object-cover ${
                  isStarterBgThumb ? "scale-[1.28]" : "scale-100"
                }`}
                loading="lazy"
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-[#38BDF8] font-bold text-base sc-mono tabular-nums">
                {Math.round(song.bpm)}
              </div>
            )}
          </div>

          <div className="min-w-0 flex-1 space-y-1">
            <h3 className="text-[15px] font-semibold text-[#F8FAFC] line-clamp-2 leading-snug break-words">
              {song.title}
            </h3>
            <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums flex flex-wrap items-center gap-x-2 gap-y-0.5 min-w-0">
              <span className="shrink-0">{Math.round(song.bpm)} BPM</span>
              {song.durationSec > 0 && (
                <span className="shrink-0">{formatSec(song.durationSec)}</span>
              )}
              <span className="font-sans text-[#94A3B8] truncate">
                {song.subtitle}
              </span>
            </div>
            {(rangeLabel || best) && (
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 pt-0.5">
                {rangeLabel && (
                  <span className="text-[12px] font-medium sc-mono tabular-nums text-[#94A3B8]">
                    {rangeLabel}
                  </span>
                )}
                {best && (
                  <span
                    aria-label={`Personal best ${best.bestGrade}, ${best.bestAccuracy.toFixed(1)} percent`}
                    className={`px-1.5 py-0.5 rounded-md border text-[12px] font-semibold sc-mono tabular-nums leading-none ${GRADE_COLORS[best.bestGrade]}`}
                  >
                    {best.bestGrade} {best.bestAccuracy.toFixed(0)}%
                  </span>
                )}
              </div>
            )}
          </div>
        </button>

        {/* Compact right-side actions (>= 44x44 touch targets) */}
        <div className="flex items-center gap-0.5 shrink-0">
          <button
            type="button"
            onClick={() => onPlaySong(song)}
            aria-label={`Play ${song.title}`}
            className="w-11 h-11 rounded-full bg-[#2563EB]/20 border border-[#38BDF8]/40 text-[#7DD3FC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition"
          >
            <PlayIcon />
          </button>
          <button
            type="button"
            onClick={() => onEditSong(song)}
            aria-label={`More options for ${song.title}`}
            className="w-11 h-11 rounded-full text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center cursor-pointer active:scale-95 transition"
          >
            <MoreHorizontalIcon />
          </button>
        </div>
      </article>
    );
  };

  const renderAddOwnPrompt = () => (
    <button
      type="button"
      onClick={onGoToGenerate}
      className="w-full rounded-2xl bg-[#0B111E] border border-[#38BDF8]/25 hover:border-[#38BDF8]/45 px-4 py-3.5 flex items-center gap-3.5 text-left cursor-pointer active:scale-[0.99] transition"
    >
      <div className="w-11 h-11 rounded-xl bg-[#2563EB]/18 border border-[#38BDF8]/35 text-[#38BDF8] inline-flex items-center justify-center shrink-0">
        <MusicNoteIcon />
      </div>
      <div className="min-w-0 flex-1">
        <div className="text-[14px] font-semibold text-[#F8FAFC]">
          Add your own song
        </div>
        <p className="text-[12px] text-[#94A3B8] mt-0.5">
          Turn any song into a playable chart
        </p>
      </div>
      <span className="text-[#7DD3FC] shrink-0">
        <PlusIcon />
      </span>
    </button>
  );

  const filterItems: ReadonlyArray<{ id: LibraryFilter; label: string }> = [
    { id: "all", label: "All" },
    { id: "user", label: "My Songs" },
    { id: "starters", label: "Starters" },
  ];

  return (
    <div className="px-4 pt-3 pb-6 max-w-lg mx-auto space-y-4">
      {/* Studio header */}
      <header className="flex items-center justify-between gap-3 pt-1">
        <div className="flex items-center gap-2.5 min-w-0">
          <img
            src="./icon.png"
            alt=""
            className="w-8 h-8 rounded-lg border border-white/[0.1] shrink-0"
          />
          <h1 className="text-[22px] font-semibold tracking-tight text-[#F8FAFC] leading-tight">
            Library
          </h1>
        </div>
        {userSongs.length > 0 && (
          <button
            type="button"
            aria-label="Add song"
            onClick={onGoToGenerate}
            className="min-h-[44px] px-4 rounded-full bg-[#131927] border border-white/[0.14] text-[#F8FAFC] text-[13px] font-semibold inline-flex items-center gap-1.5 shrink-0 cursor-pointer active:scale-95 transition"
          >
            <PlusIcon />
            <span>Add</span>
          </button>
        )}
      </header>

      {/* Symmetric filter segmented control */}
      <div
        role="group"
        aria-label="Filter library"
        className="grid grid-cols-3 gap-1 p-1 rounded-2xl bg-[#0B0F17] border border-white/[0.08]"
      >
        {filterItems.map((item) => {
          const active = filter === item.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={active}
              onClick={() => setFilter(item.id)}
              className={`min-h-[44px] rounded-xl text-[13px] font-medium transition cursor-pointer ${
                active
                  ? "bg-[#1E293B] text-[#F8FAFC] border border-white/[0.18] shadow-sm"
                  : "bg-transparent text-[#94A3B8] border border-transparent hover:text-[#CBD5E1]"
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </div>

      {/* Clean search bar when library has more than 3 songs */}
      {showSearch && (
        <div className="relative flex items-center">
          <span className="absolute left-3.5 text-[#64748B] pointer-events-none">
            <SearchIcon />
          </span>
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search songs or artists"
            aria-label="Search songs"
            className="w-full min-h-[44px] pl-10 pr-11 rounded-xl bg-[#0B0F17] border border-white/[0.09] text-[16px] text-[#F8FAFC] placeholder:text-[#64748B]"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear search"
              className="absolute right-0 w-11 h-11 inline-flex items-center justify-center text-[#94A3B8] cursor-pointer"
            >
              <CloseIcon />
            </button>
          )}
        </div>
      )}

      {loading && songs.length === 0 ? (
        <div className="rounded-2xl border border-white/[0.08] bg-[#0B0F17] p-6 text-center text-[14px] text-[#94A3B8]">
          Loading...
        </div>
      ) : (
        <div className="space-y-5">
          {!normalizedQuery && userSongs.length === 0 && filter !== "starters" && (
            renderAddOwnPrompt()
          )}

          {filter === "all" && !normalizedQuery ? (
            <>
              {filteredUserSongs.length > 0 && (
                <section aria-label="My Songs" className="space-y-2.5">
                  <div className="flex items-center justify-between px-0.5">
                    <h2 className="text-[14px] font-semibold text-[#E2E8F0]">
                      My Songs
                    </h2>
                    <span className="text-[12px] sc-mono tabular-nums text-[#94A3B8]">
                      {filteredUserSongs.length}
                    </span>
                  </div>
                  <div className="space-y-2">{filteredUserSongs.map(renderSongRow)}</div>
                </section>
              )}

              {filteredStarterSongs.length > 0 && (
                <section aria-label="Starter Tracks" className="space-y-2.5">
                  <div className="flex items-center justify-between px-0.5">
                    <h2 className="text-[14px] font-semibold text-[#E2E8F0]">
                      Starter Tracks
                    </h2>
                  </div>
                  <div className="space-y-2">{filteredStarterSongs.map(renderSongRow)}</div>
                </section>
              )}
            </>
          ) : visibleCount > 0 ? (
            <section
              aria-label={filter === "user" ? "My Songs" : filter === "starters" ? "Starter Tracks" : "Search results"}
              className="space-y-2"
            >
              {(filter === "user"
                ? filteredUserSongs
                : filter === "starters"
                  ? filteredStarterSongs
                  : [...filteredUserSongs, ...filteredStarterSongs]
              ).map(renderSongRow)}
            </section>
          ) : normalizedQuery ? (
            <div className="rounded-2xl border border-white/[0.08] bg-[#0B0F17] p-6 text-center space-y-3">
              <p className="text-[14px] text-[#94A3B8]">
                No songs match &ldquo;{query.trim()}&rdquo;.
              </p>
              <button
                type="button"
                onClick={() => setQuery("")}
                className="min-h-[44px] px-4 rounded-xl bg-[#131927] border border-white/[0.12] text-[13px] font-medium text-[#F8FAFC] cursor-pointer"
              >
                Clear Search
              </button>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
