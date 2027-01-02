import { useCallback, useEffect, useRef, useState } from "react";

export const AUDIUS_BROWSE_GENRES = [
  "Electronic",
  "Dance",
  "House",
  "Drum & Bass",
  "Techno",
  "Pop",
  "Hip-Hop/Rap",
  "All",
] as const;

export type AudiusBrowseGenre = (typeof AUDIUS_BROWSE_GENRES)[number];

export interface AudiusTrack {
  id: string;
  title: string;
  artist: string;
  handle: string;
  genre: string;
  duration_sec: number;
  bpm: number | null;
  artwork_url: string | null;
  permalink_url: string;
  stream_url: string;
  cached: boolean;
}

export interface AudiusSongBrowserProps {
  busy: boolean;
  /** False when hidden (e.g. switched to Studio or Upload tab) so active audio previews stop immediately. */
  active?: boolean;
  activeTrackId?: string | null;
  onSelectTrack: (track: AudiusTrack) => void;
}

const AUDIUS_URL_HINT_RE = /^(?:https?:\/\/)?(?:www\.)?audius\.co\/\S+/i;

export function isAudiusLinkInput(raw: string): boolean {
  return AUDIUS_URL_HINT_RE.test(raw.trim());
}

export function formatTrackDuration(totalSec: number): string {
  if (!Number.isFinite(totalSec) || totalSec <= 0) return "0:00";
  const rounded = Math.max(0, Math.round(totalSec));
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function AudiusSongBrowser({
  busy,
  active = true,
  activeTrackId = null,
  onSelectTrack,
}: AudiusSongBrowserProps) {
  const [genre, setGenre] = useState<AudiusBrowseGenre>("Electronic");
  const [query, setQuery] = useState("");
  const [tracks, setTracks] = useState<AudiusTrack[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loadedArtworkIds, setLoadedArtworkIds] = useState<Record<string, true>>(
    {},
  );
  const [brokenArtworkIds, setBrokenArtworkIds] = useState<Record<string, true>>(
    {},
  );
  const [listMode, setListMode] = useState<"trending" | "search" | "link">(
    "trending",
  );
  const [previewTrack, setPreviewTrack] = useState<AudiusTrack | null>(null);
  const [previewState, setPreviewState] = useState<
    "idle" | "loading" | "playing"
  >("idle");
  const [previewError, setPreviewError] = useState<string | null>(null);

  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const previewSeqRef = useRef(0);
  const previewTrackRef = useRef<AudiusTrack | null>(null);
  previewTrackRef.current = previewTrack;
  const fetchAbortRef = useRef<AbortController | null>(null);
  const debounceTimerRef = useRef<number | null>(null);
  const busyRef = useRef(busy);
  busyRef.current = busy;
  const genreRef = useRef(genre);
  genreRef.current = genre;
  const onSelectTrackRef = useRef(onSelectTrack);
  onSelectTrackRef.current = onSelectTrack;

  const stopPreview = useCallback(() => {
    previewSeqRef.current += 1;
    const audio = previewAudioRef.current;
    if (audio) {
      try {
        audio.pause();
        if (audio.hasAttribute("src")) {
          audio.removeAttribute("src");
          audio.load();
        }
      } catch {
        // Ignore media reset errors in non-DOM/jsdom environments
      }
    }
    setPreviewTrack(null);
    setPreviewState("idle");
  }, []);

  const togglePreview = useCallback(
    (track: AudiusTrack) => {
      if (previewTrack?.id === track.id && previewState !== "idle") {
        stopPreview();
        setPreviewError(null);
        return;
      }

      const audio = previewAudioRef.current;
      if (!audio) return;

      const seq = previewSeqRef.current + 1;
      previewSeqRef.current = seq;
      setPreviewError(null);
      setPreviewTrack(track);
      setPreviewState("loading");

      try {
        audio.pause();
        audio.src = track.stream_url;
        audio.volume = 0.7;
        const playPromise = audio.play();
        if (playPromise && typeof playPromise.then === "function") {
          playPromise
            .then(() => {
              if (previewSeqRef.current !== seq) return;
              setPreviewState("playing");
            })
            .catch(() => {
              if (previewSeqRef.current !== seq) return;
              setPreviewTrack(null);
              setPreviewState("idle");
              setPreviewError("Could not preview this song. Try another track.");
            });
        } else {
          setPreviewState("playing");
        }
      } catch {
        if (previewSeqRef.current !== seq) return;
        setPreviewTrack(null);
        setPreviewState("idle");
        setPreviewError("Could not preview this song. Try another track.");
      }
    },
    [previewState, previewTrack, stopPreview],
  );

  // Stop any playing preview whenever the browser panel hides or generation starts
  useEffect(() => {
    if (!active || busy) {
      stopPreview();
    }
  }, [active, busy, stopPreview]);

  const clearPendingDebounce = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
  }, []);

  const loadTrending = useCallback(
    async (selectedGenre: AudiusBrowseGenre) => {
      clearPendingDebounce();
      fetchAbortRef.current?.abort();
      const controller = new AbortController();
      fetchAbortRef.current = controller;

      setListMode("trending");
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await fetch(
          `/api/audius/trending?genre=${encodeURIComponent(selectedGenre)}`,
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        const body = (await res.json().catch(() => null)) as {
          tracks?: AudiusTrack[];
          error?: string;
        } | null;
        if (controller.signal.aborted) return;
        if (!res.ok || !body || !Array.isArray(body.tracks)) {
          setTracks([]);
          setErrorMsg(
            body?.error ||
              "Could not load trending songs right now. Please try again.",
          );
          return;
        }
        setTracks(body.tracks);
      } catch {
        if (controller.signal.aborted) return;
        setTracks([]);
        setErrorMsg(
          "Could not load trending songs. Check your connection and try again.",
        );
      } finally {
        if (fetchAbortRef.current === controller) {
          setLoading(false);
        }
      }
    },
    [clearPendingDebounce],
  );

  const runSearchOrResolve = useCallback(
    async (rawInput: string, autoStartResolved = false) => {
      clearPendingDebounce();
      const trimmed = rawInput.trim();
      if (!trimmed) {
        void loadTrending(genreRef.current);
        return;
      }

      fetchAbortRef.current?.abort();
      const controller = new AbortController();
      fetchAbortRef.current = controller;

      const isLink = isAudiusLinkInput(trimmed);
      setListMode(isLink ? "link" : "search");
      setLoading(true);
      setErrorMsg(null);

      try {
        const endpoint = isLink
          ? `/api/audius/resolve?url=${encodeURIComponent(trimmed)}`
          : `/api/audius/search?q=${encodeURIComponent(trimmed)}`;
        const res = await fetch(endpoint, { signal: controller.signal });
        if (controller.signal.aborted) return;

        const body = (await res.json().catch(() => null)) as {
          track?: AudiusTrack;
          tracks?: AudiusTrack[];
          error?: string;
        } | null;
        if (controller.signal.aborted) return;

        if (!res.ok || !body) {
          setTracks([]);
          setErrorMsg(
            body?.error ||
              (isLink
                ? "Could not find a playable song at that link."
                : "Could not search songs right now. Please try again."),
          );
          return;
        }

        if (isLink) {
          if (!body.track) {
            setTracks([]);
            setErrorMsg("Could not find a playable song at that link.");
            return;
          }
          setTracks([body.track]);
          if (autoStartResolved && !busyRef.current) {
            stopPreview();
            onSelectTrackRef.current(body.track);
          }
          return;
        }

        setTracks(Array.isArray(body.tracks) ? body.tracks : []);
      } catch {
        if (controller.signal.aborted) return;
        setTracks([]);
        setErrorMsg(
          "Could not reach the song catalog. Check your connection and try again.",
        );
      } finally {
        if (fetchAbortRef.current === controller) {
          setLoading(false);
        }
      }
    },
    [clearPendingDebounce, loadTrending, stopPreview],
  );

  // Initial and genre-change trending fetch (when search query is empty)
  useEffect(() => {
    if (query.trim().length > 0) return;
    void loadTrending(genre);
  }, [genre, loadTrending, query]);

  // Debounced live search / link resolve driven strictly by query changes
  // (never re-triggered by parent timer ticks or generation state changes).
  useEffect(() => {
    clearPendingDebounce();
    const trimmed = query.trim();
    if (!trimmed) return;
    if (!isAudiusLinkInput(trimmed) && trimmed.length < 2) {
      fetchAbortRef.current?.abort();
      fetchAbortRef.current = null;
      setLoading(false);
      return;
    }

    const delayMs = isAudiusLinkInput(trimmed) ? 120 : 350;
    debounceTimerRef.current = window.setTimeout(() => {
      debounceTimerRef.current = null;
      void runSearchOrResolve(trimmed, false);
    }, delayMs);
    return clearPendingDebounce;
  }, [clearPendingDebounce, query, runSearchOrResolve]);

  // Abort pending browse fetch, debounce timer, and audio preview on unmount
  useEffect(() => {
    return () => {
      clearPendingDebounce();
      fetchAbortRef.current?.abort();
      fetchAbortRef.current = null;
      stopPreview();
    };
  }, [clearPendingDebounce, stopPreview]);

  const showingTrending = query.trim().length === 0;
  const linkMode = isAudiusLinkInput(query);

  return (
    <div className="space-y-3">
      <audio
        ref={previewAudioRef}
        preload="none"
        // eslint-disable-next-line react/no-unknown-property -- iOS Safari inline media hint
        playsInline
        className="hidden"
        onPlaying={(e) => {
          const activeUrl = previewTrackRef.current?.stream_url;
          if (!activeUrl || e.currentTarget.getAttribute("src") !== activeUrl) {
            return;
          }
          setPreviewState((cur) => (cur === "loading" ? "playing" : cur));
        }}
        onEnded={() => {
          setPreviewTrack(null);
          setPreviewState("idle");
        }}
        onError={(e) => {
          const activeUrl = previewTrackRef.current?.stream_url;
          if (
            !activeUrl ||
            !e.currentTarget.error ||
            e.currentTarget.getAttribute("src") !== activeUrl
          ) {
            return;
          }
          setPreviewTrack(null);
          setPreviewState("idle");
          setPreviewError("Could not preview this song. Try another track.");
        }}
      />

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runSearchOrResolve(query, linkMode);
        }}
        className="flex items-center gap-2"
      >
        <div className="flex-1 min-w-0 flex items-center rounded-xl bg-[#06080C] border border-white/[0.14] focus-within:border-white/30 transition">
          <span
            aria-hidden="true"
            className="pl-3 pr-1.5 text-[#94A3B8] inline-flex items-center shrink-0 pointer-events-none"
          >
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </span>
          <input
            type="text"
            inputMode="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search or paste Audius link"
            aria-label="Search songs or paste an audius.co link"
            className="flex-1 min-w-0 h-11 sm:h-9 px-1.5 rounded-xl bg-transparent text-sm text-[#F8FAFC] placeholder:text-[#94A3B8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 transition"
          />
          {query.length > 0 && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear search"
              className="w-11 h-11 sm:w-8 sm:h-8 rounded-lg inline-flex items-center justify-center shrink-0 text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
            >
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
              >
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          )}
        </div>

        <button
          type="submit"
          disabled={loading && query.trim().length > 0}
          className="h-11 sm:h-9 px-3.5 rounded-xl bg-[#131927] hover:bg-[#1E293B] border border-white/[0.14] text-xs font-semibold text-[#F8FAFC] whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          {linkMode ? "Open" : "Search"}
        </button>
      </form>

      {showingTrending && (
        <div
          role="group"
          aria-label="Filter trending songs by genre"
          className="flex flex-wrap items-center gap-1"
        >
          {AUDIUS_BROWSE_GENRES.map((item) => {
            const activeGenre = genre === item;
            return (
              <button
                key={item}
                type="button"
                aria-pressed={activeGenre}
                onClick={() => setGenre(item)}
                className={
                  activeGenre
                    ? "min-h-[44px] sm:min-h-0 sm:h-7 px-2.5 rounded-lg bg-[#1E293B] border border-white/[0.18] text-xs font-semibold text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    : "min-h-[44px] sm:min-h-0 sm:h-7 px-2.5 rounded-lg border border-transparent text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                }
              >
                {item}
              </button>
            );
          })}
        </div>
      )}

      {previewTrack && previewState !== "idle" && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-xl border border-[#38BDF8]/35 bg-[#0B1220] px-3 py-1.5 flex items-center justify-between gap-2 text-xs"
        >
          <span className="inline-flex items-center gap-2 min-w-0">
            <span
              className={`w-2 h-2 rounded-full bg-[#38BDF8] shrink-0 ${
                previewState === "playing" ? "animate-pulse" : "opacity-60"
              }`}
              aria-hidden="true"
            />
            <span className="text-[#CBD5E1] truncate">
              {previewState === "loading" ? "Loading preview: " : "Previewing: "}
              <span className="text-[#F8FAFC] font-medium">
                {previewTrack.title}
              </span>
            </span>
          </span>
          <button
            type="button"
            onClick={stopPreview}
            className="min-h-[44px] sm:min-h-0 sm:h-7 px-2.5 rounded-lg border border-white/[0.12] bg-white/[0.04] hover:bg-white/[0.08] text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] shrink-0 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Stop
          </button>
        </div>
      )}

      {previewError && (
        <div
          role="alert"
          className="rounded-xl border border-[#FF3B5C]/30 bg-[#FF3B5C]/10 px-3 py-2 flex items-center justify-between gap-2 text-xs text-[#F8FAFC]"
        >
          <span>{previewError}</span>
          <button
            type="button"
            onClick={() => setPreviewError(null)}
            className="min-h-[44px] sm:min-h-0 px-2 rounded text-[#CBD5E1] hover:text-[#F8FAFC] underline underline-offset-2 shrink-0 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Dismiss
          </button>
        </div>
      )}

      <div
        aria-busy={loading}
        className="rounded-xl border border-white/[0.09] bg-[#06080C]/90 overflow-hidden"
      >
        {loading ? (
          <div
            role="status"
            aria-live="polite"
            className="divide-y divide-white/[0.06]"
          >
            <span className="sr-only">Loading songs…</span>
            {[0, 1, 2, 3].map((idx) => (
              <div
                key={idx}
                className="px-3 py-2.5 flex items-center gap-3 animate-pulse"
                aria-hidden="true"
              >
                <div className="w-10 h-10 rounded-lg bg-white/[0.06] shrink-0" />
                <div className="flex-1 min-w-0 space-y-2">
                  <div className="h-3.5 w-2/3 rounded bg-white/[0.08]" />
                  <div className="h-3 w-1/3 rounded bg-white/[0.05]" />
                </div>
                <div className="h-3 w-10 rounded bg-white/[0.06] shrink-0" />
              </div>
            ))}
          </div>
        ) : errorMsg ? (
          <div role="alert" className="p-5 text-center space-y-3">
            <p className="text-sm text-[#CBD5E1]">{errorMsg}</p>
            <button
              type="button"
              onClick={() => {
                if (showingTrending) {
                  void loadTrending(genre);
                } else {
                  void runSearchOrResolve(query, false);
                }
              }}
              className="min-h-[44px] sm:min-h-0 sm:h-8 px-3.5 rounded-lg bg-[#131927] hover:bg-[#1E293B] border border-white/[0.14] text-xs font-semibold text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              Try again
            </button>
          </div>
        ) : tracks.length === 0 ? (
          <div role="status" className="p-5 text-center text-sm text-[#94A3B8]">
            {listMode === "trending"
              ? "No trending songs available in this genre right now."
              : "No matching songs under 6 minutes found. Try another search."}
          </div>
        ) : (
          <>
            <span role="status" aria-live="polite" className="sr-only">
              {tracks.length} {tracks.length === 1 ? "song" : "songs"} available
            </span>
            <ul
              aria-label={
                listMode === "trending"
                  ? `Trending ${genre} songs`
                  : "Matching songs"
              }
              className="divide-y divide-white/[0.06] max-h-[296px] overflow-y-auto"
            >
              {tracks.map((track) => {
                const isSelected = activeTrackId === track.id;
                const isPreviewing =
                  previewTrack?.id === track.id && previewState !== "idle";
                const isPreviewLoading =
                  previewTrack?.id === track.id && previewState === "loading";
                const rowDisabled = busy;
                const showArtwork =
                  Boolean(track.artwork_url) && !brokenArtworkIds[track.id];
                const artworkReady = Boolean(loadedArtworkIds[track.id]);

                return (
                  <li
                    key={track.id}
                    className={`flex items-center gap-2 pl-2.5 pr-1 transition ${
                      isSelected
                        ? "bg-[#1E293B]/80"
                        : isPreviewing
                          ? "bg-[#0B1220]"
                          : "hover:bg-white/[0.03]"
                    }`}
                  >
                    <button
                      type="button"
                      disabled={rowDisabled}
                      aria-label={
                        isPreviewing
                          ? `Stop preview of ${track.title}`
                          : `Preview ${track.title}`
                      }
                      aria-pressed={isPreviewing}
                      title={isPreviewing ? "Stop preview" : "Preview audio"}
                      onClick={() => togglePreview(track)}
                      className={`group relative w-11 h-11 sm:w-10 sm:h-10 rounded-lg overflow-hidden bg-[#0F1625] border inline-flex items-center justify-center shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                        isPreviewing
                          ? "border-[#38BDF8]/70 text-[#38BDF8]"
                          : rowDisabled
                            ? "border-white/[0.08] text-[#94A3B8] opacity-55 cursor-not-allowed"
                            : "border-white/[0.12] hover:border-white/30 text-[#E2E8F0] cursor-pointer"
                      }`}
                    >
                      {showArtwork && (
                        <img
                          src={track.artwork_url!}
                          alt=""
                          loading="lazy"
                          decoding="async"
                          referrerPolicy="no-referrer"
                          onLoad={() =>
                            setLoadedArtworkIds((prev) =>
                              prev[track.id]
                                ? prev
                                : { ...prev, [track.id]: true },
                            )
                          }
                          onError={() =>
                            setBrokenArtworkIds((prev) => ({
                              ...prev,
                              [track.id]: true,
                            }))
                          }
                          className={`absolute inset-0 w-full h-full object-cover transition-opacity duration-150 ${
                            artworkReady ? "opacity-100" : "opacity-0"
                          }`}
                        />
                      )}
                      <span
                        aria-hidden="true"
                        className={`relative z-10 w-full h-full inline-flex items-center justify-center transition ${
                          isPreviewing
                            ? "bg-[#06080C]/70 text-[#38BDF8]"
                            : "bg-[#06080C]/50 group-hover:bg-[#06080C]/70 text-[#F8FAFC]"
                        }`}
                      >
                        {isPreviewLoading ? (
                          <span className="w-4 h-4 rounded-full border-2 border-[#38BDF8]/30 border-t-[#38BDF8] animate-spin" />
                        ) : isPreviewing ? (
                          <svg
                            width="13"
                            height="13"
                            viewBox="0 0 24 24"
                            fill="currentColor"
                          >
                            <rect x="6" y="5" width="4" height="14" rx="1" />
                            <rect x="14" y="5" width="4" height="14" rx="1" />
                          </svg>
                        ) : (
                          <svg
                            width="13"
                            height="13"
                            viewBox="0 0 24 24"
                            fill="currentColor"
                          >
                            <polygon points="7 5 20 12 7 19 7 5" />
                          </svg>
                        )}
                      </span>
                    </button>

                    <button
                      type="button"
                      disabled={rowDisabled}
                      onClick={() => {
                        stopPreview();
                        onSelectTrack(track);
                      }}
                      className={`flex-1 min-w-0 min-h-[56px] px-2 py-2 rounded-lg text-left flex items-center justify-between gap-2.5 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                        rowDisabled
                          ? "opacity-55 cursor-not-allowed"
                          : "active:bg-white/[0.06] cursor-pointer"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-medium text-[#F8FAFC] truncate">
                          {track.title}
                        </div>
                        <div className="mt-0.5 flex items-center gap-2.5 text-xs text-[#94A3B8] min-w-0">
                          <span className="truncate">{track.artist}</span>
                          <span className="sc-mono tabular-nums shrink-0">
                            {formatTrackDuration(track.duration_sec)}
                          </span>
                          {track.bpm ? (
                            <span className="hidden min-[400px]:inline sc-mono tabular-nums shrink-0">
                              {track.bpm} BPM
                            </span>
                          ) : null}
                        </div>
                      </div>

                      <span
                        className={`shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-md border text-xs font-semibold ${
                          isSelected
                            ? "border-[#38BDF8]/35 bg-[#38BDF8]/10 text-[#7DD3FC]"
                            : track.cached
                              ? "border-[#10B981]/35 bg-[#10B981]/10 text-[#34D399]"
                              : "border-white/[0.12] bg-white/[0.04] text-[#E2E8F0]"
                        }`}
                      >
                        {isSelected ? (
                          <span>Loading…</span>
                        ) : (
                          <>
                            <span>{track.cached ? "Play" : "Chart"}</span>
                            {track.cached && (
                              <span className="sr-only"> (Instant play)</span>
                            )}
                          </>
                        )}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#94A3B8]">
        <span>
          Streamed via{" "}
          <a
            href="https://audius.co"
            target="_blank"
            rel="noopener noreferrer"
            className="rounded text-[#CBD5E1] hover:text-[#F8FAFC] underline underline-offset-2 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Audius
          </a>
        </span>
        <span>Songs up to 6 minutes.</span>
      </div>
    </div>
  );
}
