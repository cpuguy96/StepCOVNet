import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  SortIcon,
} from "../components/Icons";

type LibraryFilter = "all" | "user" | "starters";
export type LibrarySort = "recent" | "title" | "bpm";

const SORT_ORDER: readonly LibrarySort[] = ["recent", "title", "bpm"];

const SORT_LABELS: Record<LibrarySort, string> = {
  recent: "Recent",
  title: "A–Z",
  bpm: "BPM",
};

export function nextLibrarySort(current: LibrarySort): LibrarySort {
  const idx = SORT_ORDER.indexOf(current);
  return SORT_ORDER[(idx + 1) % SORT_ORDER.length];
}

export function sortLibrarySongs(
  songs: readonly LibrarySong[],
  sortMode: LibrarySort,
): LibrarySong[] {
  if (sortMode === "recent" || songs.length <= 1) {
    return songs.slice();
  }
  const copy = songs.slice();
  if (sortMode === "title") {
    copy.sort((a, b) =>
      a.title.localeCompare(b.title, undefined, { sensitivity: "base" }),
    );
    return copy;
  }
  copy.sort((a, b) => {
    const aBpm = Number.isFinite(a.bpm) && a.bpm > 0 ? a.bpm : -1;
    const bBpm = Number.isFinite(b.bpm) && b.bpm > 0 ? b.bpm : -1;
    if (bBpm !== aBpm) return bBpm - aBpm;
    return a.title.localeCompare(b.title, undefined, { sensitivity: "base" });
  });
  return copy;
}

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
  return min === max ? `Lv ${min}` : `Lv ${min}–${max}`;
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
  const [sortMode, setSortMode] = useState<LibrarySort>("recent");
  const [sortAnnouncement, setSortAnnouncement] = useState<string>("");
  const [query, setQuery] = useState<string>("");
  const searchInputRef = useRef<HTMLInputElement>(null);

  const handleClearSearch = useCallback(() => {
    setQuery("");
    searchInputRef.current?.focus({ preventScroll: true });
  }, []);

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
    () => sortLibrarySongs(userSongs.filter(matchesQuery), sortMode),
    [matchesQuery, sortMode, userSongs],
  );
  const filteredStarterSongs = useMemo(
    () => sortLibrarySongs(starterSongs.filter(matchesQuery), sortMode),
    [matchesQuery, sortMode, starterSongs],
  );

  const showSearch = songs.length > 3;

  // Clear hidden search query and reset sort if songs shrink back to <= 3
  useEffect(() => {
    if (!showSearch) {
      if (query.length > 0) setQuery("");
      if (sortMode !== "recent") setSortMode("recent");
      if (sortAnnouncement) setSortAnnouncement("");
    }
  }, [query.length, showSearch, sortAnnouncement, sortMode]);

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
        className="group rounded-2xl bg-[#0B0F17] border border-white/[0.08] hover:border-white/[0.14] transition flex items-center gap-1 min-[360px]:gap-2 pr-1 pl-2 py-2 min-[360px]:pr-1.5 min-[360px]:pl-2.5 min-[360px]:py-2.5"
      >
        {/* Tap-anywhere main row opening Song Prep */}
        <button
          type="button"
          onClick={() => onPlaySong(song)}
          aria-label={`Open ${song.title}`}
          className="min-w-0 flex-1 rounded-xl flex items-center gap-2 min-[360px]:gap-3 text-left cursor-pointer active:opacity-85 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <div className="relative w-12 h-12 min-[360px]:w-16 min-[360px]:h-16 rounded-xl overflow-hidden bg-[#131927] border border-white/[0.08] shrink-0">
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
              <div className="w-full h-full flex items-center justify-center text-[#CBD5E1] font-bold text-base sc-mono tabular-nums">
                {Math.round(song.bpm)}
              </div>
            )}
          </div>

          <div className="min-w-0 flex-1 space-y-0.5 min-[360px]:space-y-1">
            <h3 className="text-[14px] min-[360px]:text-[15px] font-semibold text-[#F8FAFC] line-clamp-2 leading-snug break-words">
              {song.title}
            </h3>
            <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums flex items-center gap-1.5 min-w-0">
              <span className="text-[#CBD5E1] shrink-0">{Math.round(song.bpm)} BPM</span>
              {song.durationSec > 0 && (
                <>
                  <span aria-hidden="true" className="shrink-0">·</span>
                  <span className="shrink-0">{formatSec(song.durationSec)}</span>
                </>
              )}
            </div>
            {(rangeLabel || song.subtitle || best) && (
              <div className="flex flex-wrap items-center gap-x-1 min-[360px]:gap-x-1.5 gap-y-1 pt-0.5 min-w-0">
                {rangeLabel && (
                  <span className="px-1 min-[360px]:px-1.5 py-0.5 rounded-md bg-white/[0.04] border border-white/[0.08] text-[12px] font-medium sc-mono tabular-nums text-[#CBD5E1] leading-none whitespace-nowrap shrink-0">
                    {rangeLabel}
                  </span>
                )}
                {best && (
                  <span
                    className={`px-1.5 py-0.5 rounded-md border text-[12px] font-semibold sc-mono tabular-nums leading-none whitespace-nowrap shrink-0 ${GRADE_COLORS[best.bestGrade]}`}
                  >
                    {best.bestGrade} {best.bestAccuracy.toFixed(0)}%
                  </span>
                )}
                {song.subtitle && (
                  <span className="text-[12px] text-[#94A3B8] truncate max-w-full min-w-0">
                    {song.subtitle}
                  </span>
                )}
              </div>
            )}
          </div>
        </button>

        {/* Compact right-side actions (>= 44x44 touch targets) */}
        <div className="flex items-center gap-0 min-[360px]:gap-0.5 shrink-0">
          <button
            type="button"
            onClick={() => onPlaySong(song)}
            aria-label={`Play ${song.title}`}
            className="relative w-11 h-11 rounded-full bg-[#131927] border border-white/[0.14] text-[#F8FAFC] hover:border-white/[0.28] hover:text-white inline-flex items-center justify-center cursor-pointer active:scale-95 transition focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <PlayIcon />
          </button>
          <button
            type="button"
            onClick={() => onEditSong(song)}
            aria-label={`More options for ${song.title}`}
            className="relative w-11 h-11 rounded-full text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center cursor-pointer active:scale-95 transition focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
      className="w-full min-h-[44px] rounded-2xl bg-[#0B0F17] border border-white/[0.1] hover:border-white/[0.18] px-3.5 py-2.5 flex items-center gap-3 text-left cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
    >
      <div className="w-10 h-10 rounded-xl bg-[#131927] border border-white/[0.1] text-[#CBD5E1] inline-flex items-center justify-center shrink-0">
        <MusicNoteIcon />
      </div>
      <div className="min-w-0 flex-1">
        <div className="text-[14px] font-semibold text-[#F8FAFC] leading-snug">
          Add your own song
        </div>
        <p className="text-[12px] text-[#94A3B8]">
          Turn any song into a playable chart
        </p>
      </div>
      <span className="w-8 h-8 rounded-lg bg-[#131927] border border-white/[0.1] text-[#E2E8F0] inline-flex items-center justify-center shrink-0">
        <PlusIcon />
      </span>
    </button>
  );

  const renderEmptyMySongs = () => (
    <section
      aria-label="Empty saved songs"
      className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] px-5 py-8 flex flex-col items-center text-center gap-3.5"
    >
      <div className="w-12 h-12 rounded-2xl bg-[#131927] border border-white/[0.1] text-[#CBD5E1] inline-flex items-center justify-center">
        <MusicNoteIcon />
      </div>
      <div className="space-y-1">
        <h2 className="text-[16px] font-semibold text-[#F8FAFC]">
          No saved songs yet
        </h2>
        <p className="text-[13px] text-[#94A3B8]">
          Turn any audio file into a playable chart.
        </p>
      </div>
      <button
        type="button"
        onClick={onGoToGenerate}
        className="btn-accent w-full min-h-[48px] px-5 rounded-xl text-[15px] font-semibold cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B0F17]"
      >
        Add your own song
      </button>
    </section>
  );

  const filterItems: ReadonlyArray<{ id: LibraryFilter; label: string }> = [
    { id: "all", label: "All" },
    { id: "user", label: "My Songs" },
    { id: "starters", label: "Starters" },
  ];

  return (
    <div className="px-3 min-[360px]:px-4 pt-2.5 min-[360px]:pt-3 pb-6 max-w-lg mx-auto space-y-3 min-[360px]:space-y-4">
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
            className="min-h-[44px] px-4 rounded-full bg-[#131927] border border-white/[0.14] text-[#F8FAFC] hover:border-white/[0.26] text-[13px] font-semibold inline-flex items-center gap-1.5 shrink-0 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
              className={`relative min-h-[44px] rounded-xl text-[13px] font-medium transition cursor-pointer focus-visible:z-10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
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

      {/* Clean search + sort bar when library has more than 3 songs */}
      {showSearch && (
        <div className="flex items-center gap-2">
          <div className="relative flex items-center flex-1 min-w-0">
            <span className="absolute left-3.5 text-[#94A3B8] pointer-events-none">
              <SearchIcon />
            </span>
            <input
              ref={searchInputRef}
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search songs"
              aria-label="Search songs"
              className={`w-full min-h-[44px] pl-10 ${
                query ? "pr-11" : "pr-3"
              } rounded-xl bg-[#0B0F17] border border-white/[0.09] text-[16px] text-[#F8FAFC] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 transition`}
            />
            {query && (
              <button
                type="button"
                onClick={handleClearSearch}
                aria-label="Clear search"
                className="absolute right-0 w-11 h-11 rounded-xl inline-flex items-center justify-center text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <CloseIcon />
              </button>
            )}
          </div>
          <button
            type="button"
            onClick={() => {
              const next = nextLibrarySort(sortMode);
              setSortMode(next);
              setSortAnnouncement(`Sorted by ${SORT_LABELS[next]}`);
            }}
            aria-label={`Sort: ${SORT_LABELS[sortMode]}`}
            className="min-w-[92px] min-h-[44px] px-3 rounded-xl bg-[#0B0F17] border border-white/[0.09] hover:border-white/[0.2] text-[13px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 shrink-0 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <SortIcon />
            <span>{SORT_LABELS[sortMode]}</span>
          </button>
          <span
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className="sr-only"
          >
            {sortAnnouncement}
          </span>
        </div>
      )}

      {loading && songs.length === 0 ? (
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="rounded-2xl border border-white/[0.08] bg-[#0B0F17] p-6 text-center text-[14px] text-[#94A3B8]"
        >
          Loading…
        </div>
      ) : (
        <div className="space-y-4">
          {!normalizedQuery && userSongs.length === 0 && filter === "all" && (
            renderAddOwnPrompt()
          )}
          {!normalizedQuery && userSongs.length === 0 && filter === "user" && (
            renderEmptyMySongs()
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
                  : sortLibrarySongs(
                      [...filteredUserSongs, ...filteredStarterSongs],
                      sortMode,
                    )
              ).map(renderSongRow)}
            </section>
          ) : normalizedQuery ? (
            <div className="rounded-2xl border border-white/[0.08] bg-[#0B0F17] p-6 text-center space-y-3">
              <p
                role="status"
                aria-live="polite"
                aria-atomic="true"
                className="text-[14px] text-[#94A3B8]"
              >
                No songs match &ldquo;{query.trim()}&rdquo;.
              </p>
              <button
                type="button"
                onClick={handleClearSearch}
                className="min-h-[44px] px-4 rounded-xl bg-[#131927] border border-white/[0.12] hover:border-white/[0.24] text-[13px] font-medium text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Clear search
              </button>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
