import { useState } from "react";
import {
  DIFFICULTY_STYLES,
  GRADE_COLORS,
  MOBILE_DIFF_LABELS,
  formatSec,
} from "@chart/chartConstants";
import type { LibrarySong, PersonalBest } from "../types/song";
import { personalBestKey } from "../services/libraryStore";
import { PlayIcon, ShareIcon, TrashIcon } from "../components/Icons";

export interface LibraryScreenProps {
  songs: LibrarySong[];
  personalBests: Record<string, PersonalBest>;
  loading: boolean;
  exportingSongId: string | null;
  onPlaySong: (song: LibrarySong) => void;
  onExportSong: (song: LibrarySong) => void;
  onDeleteSong: (song: LibrarySong) => void;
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

export function LibraryScreen({
  songs,
  personalBests,
  loading,
  exportingSongId,
  onPlaySong,
  onExportSong,
  onDeleteSong,
  onGoToGenerate,
}: LibraryScreenProps) {
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const userSongs = songs.filter((s) => !s.isStarter);
  const starterSongs = songs.filter((s) => s.isStarter);

  const renderSongCard = (song: LibrarySong) => {
    const best = bestAcrossDifficulties(song, personalBests);
    const isExporting = exportingSongId === song.id;
    const isConfirmingDelete = confirmDeleteId === song.id;
    const thumbUrl = song.jacketUrl ?? song.backgroundUrl ?? song.bannerUrl;
    const isStarterBgThumb = Boolean(
      !song.jacketUrl && thumbUrl && thumbUrl.includes("-bg.png"),
    );

    return (
      <article
        key={song.id}
        className="rounded-2xl bg-[#0C1019] border border-white/[0.09] overflow-hidden"
      >
        <div className="flex items-stretch gap-3 p-3">
          {/* Cover art thumbnail */}
          <div className="relative w-20 h-20 rounded-xl overflow-hidden bg-[#131927] border border-white/[0.08] shrink-0">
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
              <div className="w-full h-full flex items-center justify-center text-[#38BDF8] font-bold text-lg sc-mono">
                {Math.round(song.bpm)}
              </div>
            )}
          </div>

          <div className="min-w-0 flex-1 flex flex-col justify-between gap-1.5">
            <div className="min-w-0">
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-[15px] font-semibold text-[#F8FAFC] truncate leading-snug">
                  {song.title}
                </h3>
                {best && (
                  <span
                    aria-label={`Personal best ${best.bestGrade}, ${best.bestAccuracy.toFixed(1)} percent`}
                    className={`shrink-0 px-1.5 py-0.5 rounded-md border text-[11px] font-bold sc-mono tabular-nums ${GRADE_COLORS[best.bestGrade]}`}
                  >
                    {best.bestGrade} {best.bestAccuracy.toFixed(0)}%
                  </span>
                )}
              </div>
              <div className="text-[12px] text-[#94A3B8] sc-mono tabular-nums mt-0.5 flex flex-wrap items-center gap-x-2">
                <span>{Math.round(song.bpm)} BPM</span>
                {song.durationSec > 0 && <span>{formatSec(song.durationSec)}</span>}
                <span className="font-sans text-[#94A3B8]">{song.subtitle}</span>
              </div>
            </div>

            {song.difficulties.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {song.difficulties.map((d) => {
                  const style = DIFFICULTY_STYLES[d.difficulty];
                  return (
                    <span
                      key={d.difficulty}
                      className={`px-1.5 py-0.5 rounded border text-[11px] sc-mono tabular-nums leading-none ${style.active}`}
                    >
                      {MOBILE_DIFF_LABELS[d.difficulty]} {d.meter}
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Action bar with >=44px touch targets */}
        <div className="px-3 pb-3 pt-1 flex items-center gap-2">
          {isConfirmingDelete ? (
            <>
              <span className="flex-1 text-[13px] text-[#FF5C77] font-medium">
                Delete saved song?
              </span>
              <button
                type="button"
                onClick={() => setConfirmDeleteId(null)}
                className="min-h-[44px] px-3 rounded-xl border border-white/[0.14] bg-white/[0.04] text-[13px] font-medium text-[#E2E8F0] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  setConfirmDeleteId(null);
                  onDeleteSong(song);
                }}
                className="min-h-[44px] px-3.5 rounded-xl bg-[#FF3B5C] text-white text-[13px] font-semibold cursor-pointer"
              >
                Delete
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={() => onPlaySong(song)}
                className="btn-accent flex-1 min-h-[44px] px-4 rounded-xl text-[14px] font-semibold inline-flex items-center justify-center gap-2 cursor-pointer"
              >
                <PlayIcon />
                <span>Play</span>
              </button>

              <button
                type="button"
                disabled={isExporting}
                onClick={() => onExportSong(song)}
                aria-label={`Export ${song.title} as StepMania ZIP`}
                title="Export .sm ZIP"
                className="min-h-[44px] min-w-[44px] px-3 rounded-xl bg-[#131927] border border-white/[0.12] text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 text-[13px] font-medium cursor-pointer disabled:opacity-50"
              >
                <ShareIcon />
                <span className="hidden min-[380px]:inline">
                  {isExporting ? "Exporting..." : "Export"}
                </span>
              </button>

              {!song.isStarter && (
                <button
                  type="button"
                  onClick={() => setConfirmDeleteId(song.id)}
                  aria-label={`Delete ${song.title}`}
                  title="Delete song"
                  className="min-h-[44px] min-w-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[#FF5C77] inline-flex items-center justify-center cursor-pointer"
                >
                  <TrashIcon />
                </button>
              )}
            </>
          )}
        </div>
      </article>
    );
  };

  return (
    <div className="px-4 pt-safe-top pb-6 max-w-lg mx-auto space-y-6">
      <header className="flex items-center justify-between gap-3 pt-1">
        <div className="flex items-center gap-2.5 min-w-0">
          <img
            src="./icon.png"
            alt=""
            className="w-8 h-8 rounded-lg border border-white/[0.1] shrink-0"
          />
          <div className="min-w-0">
            <h1 className="text-[20px] font-bold tracking-tight text-[#F8FAFC] leading-tight">
              Library
            </h1>
            <p className="text-[13px] text-[#94A3B8]">
              Play offline anywhere
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onGoToGenerate}
          className="min-h-[44px] px-3.5 rounded-xl bg-[#131927] border border-[#38BDF8]/45 text-[#7DD3FC] text-[13px] font-semibold shrink-0 cursor-pointer"
        >
          New Song
        </button>
      </header>

      {loading && songs.length === 0 ? (
        <div className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-6 text-center text-[14px] text-[#94A3B8]">
          Loading offline library...
        </div>
      ) : (
        <>
          {userSongs.length > 0 && (
            <section aria-label="Your generated charts" className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-[14px] font-semibold text-[#E2E8F0]">
                  Saved Songs
                </h2>
                <span className="text-[12px] sc-mono tabular-nums text-[#94A3B8]">
                  {userSongs.length}
                </span>
              </div>
              <div className="space-y-3">{userSongs.map(renderSongCard)}</div>
            </section>
          )}

          <section aria-label="Starter tracks" className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold text-[#E2E8F0]">
                Starter Tracks
              </h2>
              <span className="text-[12px] text-[#94A3B8]">
                Included offline
              </span>
            </div>
            <div className="space-y-3">{starterSongs.map(renderSongCard)}</div>
          </section>
        </>
      )}
    </div>
  );
}
