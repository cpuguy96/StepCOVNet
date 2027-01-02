import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  basename,
  pickImageFileNative,
  previewImageFile,
  withTokenQuery,
} from "../api";
import type { ChartPayload, PolishPayload } from "../types";
import { Tooltip } from "./Tooltip";

export interface EditChartModalProps {
  open: boolean;
  chart: ChartPayload;
  busy: boolean;
  onClose: () => void;
  onSave: (payload: PolishPayload) => Promise<void>;
}

interface ArtSlotState {
  stagedPath: string | null;
  previewUrl: string | null;
  cleared: boolean;
}

const EMPTY_ART: ArtSlotState = {
  stagedPath: null,
  previewUrl: null,
  cleared: false,
};

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

export function resolveInitialOffsetMs(offsetSec: number | null | undefined): number {
  return typeof offsetSec === "number" && Number.isFinite(offsetSec)
    ? Math.round(offsetSec * 1000)
    : 0;
}

export function EditChartModal({
  open,
  chart,
  busy,
  onClose,
  onSave,
}: EditChartModalProps) {
  const [title, setTitle] = useState(chart.title);
  const [artist, setArtist] = useState(chart.artist);
  const [subtitle, setSubtitle] = useState(chart.subtitle);
  const [genre, setGenre] = useState(chart.genre ?? "");
  const [offsetMs, setOffsetMs] = useState(String(resolveInitialOffsetMs(chart.offset_sec)));
  const [sampleStart, setSampleStart] = useState(
    String(chart.sample_start_sec ?? 0),
  );
  const [sampleLength, setSampleLength] = useState(
    String(chart.sample_length_sec ?? 15),
  );
  const [cover, setCover] = useState<ArtSlotState>(EMPTY_ART);
  const [banner, setBanner] = useState<ArtSlotState>(EMPTY_ART);
  const [bg, setBg] = useState<ArtSlotState>(EMPTY_ART);
  const backdropRef = useRef<HTMLDivElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  const descId = useId();
  const isOpenRef = useRef(false);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const restoreRafRef = useRef<number>(0);
  const slotReqRef = useRef<{ cover: number; banner: number; bg: number }>({
    cover: 0,
    banner: 0,
    bg: 0,
  });

  useEffect(() => {
    isOpenRef.current = open;
    if (!open || typeof document === "undefined") return;
    if (restoreRafRef.current && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(restoreRafRef.current);
      restoreRafRef.current = 0;
    }
    const activeEl = document.activeElement as HTMLElement | null;
    if (
      !restoreFocusRef.current &&
      activeEl &&
      activeEl !== document.body &&
      !dialogRef.current?.contains(activeEl)
    ) {
      restoreFocusRef.current = activeEl;
    }

    // Occlude background document.body siblings from assistive tech & Tab order
    // while keeping live regions and portaled tooltips untouched.
    const occluded: Array<{
      el: HTMLElement;
      prevAriaHidden: string | null;
      prevInert: boolean;
      hadInertAttr: boolean;
    }> = [];
    const hostBackdrop = backdropRef.current;
    for (const child of Array.from(document.body.children)) {
      if (!(child instanceof HTMLElement)) continue;
      if (child === hostBackdrop || (hostBackdrop && child.contains(hostBackdrop))) {
        continue;
      }
      const tag = child.tagName;
      if (tag === "SCRIPT" || tag === "STYLE" || tag === "LINK" || tag === "NOSCRIPT") {
        continue;
      }
      const role = child.getAttribute("role");
      if (
        role === "status" ||
        role === "alert" ||
        role === "tooltip" ||
        child.hasAttribute("aria-live")
      ) {
        continue;
      }
      occluded.push({
        el: child,
        prevAriaHidden: child.getAttribute("aria-hidden"),
        prevInert: Boolean((child as HTMLElement & { inert?: boolean }).inert),
        hadInertAttr: child.hasAttribute("inert"),
      });
      child.setAttribute("aria-hidden", "true");
      (child as HTMLElement & { inert?: boolean }).inert = true;
      child.setAttribute("inert", "");
    }

    dialogRef.current?.focus({ preventScroll: true });
    return () => {
      for (const entry of occluded) {
        if (entry.prevAriaHidden === null) {
          entry.el.removeAttribute("aria-hidden");
        } else {
          entry.el.setAttribute("aria-hidden", entry.prevAriaHidden);
        }
        (entry.el as HTMLElement & { inert?: boolean }).inert = entry.prevInert;
        if (!entry.hadInertAttr) {
          entry.el.removeAttribute("inert");
        }
      }
      isOpenRef.current = false;
      const prev = restoreFocusRef.current;
      if (typeof requestAnimationFrame === "function") {
        restoreRafRef.current = requestAnimationFrame(() => {
          restoreRafRef.current = 0;
          if (isOpenRef.current) return;
          restoreFocusRef.current = null;
          if (prev && prev.isConnected) {
            prev.focus({ preventScroll: true });
          }
        });
      } else {
        restoreFocusRef.current = null;
        if (prev && prev.isConnected) {
          prev.focus({ preventScroll: true });
        }
      }
    };
  }, [open]);

  const hasSongDir = Boolean(
    chart.song_dir &&
      (!chart.output_dir || chart.song_dir.trim() !== chart.output_dir.trim()),
  );

  // Sync form state whenever the modal opens or switches to a different chart.
  useEffect(() => {
    if (!open) return;
    slotReqRef.current.cover += 1;
    slotReqRef.current.banner += 1;
    slotReqRef.current.bg += 1;
    setTitle(chart.title);
    setArtist(chart.artist);
    setSubtitle(chart.subtitle);
    setGenre(chart.genre ?? "");
    setOffsetMs(String(resolveInitialOffsetMs(chart.offset_sec)));
    setSampleStart(String(chart.sample_start_sec ?? 0));
    setSampleLength(String(chart.sample_length_sec ?? 15));
    setCover(EMPTY_ART);
    setBanner(EMPTY_ART);
    setBg(EMPTY_ART);
  }, [
    open,
    chart.id,
    chart.title,
    chart.artist,
    chart.subtitle,
    chart.genre,
    chart.offset_sec,
    chart.sample_start_sec,
    chart.sample_length_sec,
  ]);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (
          e.defaultPrevented ||
          e.repeat ||
          e.metaKey ||
          e.ctrlKey ||
          e.altKey ||
          busy
        ) {
          return;
        }
        // Let a visible tooltip inside the modal dismiss before closing the modal.
        if (
          Array.from(document.querySelectorAll('[role="tooltip"]')).some(
            (el) => el.getClientRects().length > 0,
          )
        ) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        onClose();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const focusables = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR),
        ).filter((el) => el.tabIndex >= 0);
        if (focusables.length === 0) {
          e.preventDefault();
          dialogRef.current.focus({ preventScroll: true });
          return;
        }
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        const active = document.activeElement as HTMLElement | null;
        if (e.shiftKey) {
          if (
            !active ||
            active === first ||
            active === dialogRef.current ||
            !dialogRef.current.contains(active)
          ) {
            e.preventDefault();
            last.focus();
          }
        } else if (!active || active === last || !dialogRef.current.contains(active)) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, busy, onClose]);

  if (!open) return null;

  const pickArtSlot = async (
    slotKey: "cover" | "banner" | "bg",
    dialogTitle: string,
    setter: (next: ArtSlotState) => void,
  ) => {
    try {
      const picked = await pickImageFileNative(dialogTitle);
      if (!picked) return;
      const reqId = ++slotReqRef.current[slotKey];
      setter({ stagedPath: picked, previewUrl: null, cleared: false });
      try {
        const res = await previewImageFile(picked);
        if (slotReqRef.current[slotKey] === reqId && res.url) {
          setter({ stagedPath: picked, previewUrl: res.url, cleared: false });
        }
      } catch {
        // Keep filename staged even if preview fetch fails
      }
    } catch {
      // Ignore if native picker is unavailable
    }
  };

  const resetArtSlot = (
    slotKey: "cover" | "banner" | "bg",
    setter: (next: ArtSlotState) => void,
    next: ArtSlotState,
  ) => {
    slotReqRef.current[slotKey] += 1;
    setter(next);
  };

  const nudgeOffset = (delta: number) => {
    const cur = Number.parseFloat(offsetMs);
    const base = Number.isFinite(cur) ? cur : resolveInitialOffsetMs(chart.offset_sec);
    setOffsetMs(String(Math.round(base + delta)));
  };

  const handleSubmit = async () => {
    const parsedOffsetMs = Number.parseFloat(offsetMs);
    const initialOffsetMs = resolveInitialOffsetMs(chart.offset_sec);
    const parsedSampleStart = Number.parseFloat(sampleStart);
    const parsedSampleLength = Number.parseFloat(sampleLength);

    const payload: PolishPayload = {
      title: title.trim() || chart.title,
      artist: artist.trim(),
      subtitle: subtitle.trim(),
      genre: genre.trim(),
    };
    if (
      Number.isFinite(parsedOffsetMs) &&
      Math.round(parsedOffsetMs) !== initialOffsetMs
    ) {
      payload.offset_sec = Math.round(parsedOffsetMs) / 1000;
    }
    if (Number.isFinite(parsedSampleStart) && parsedSampleStart >= 0) {
      payload.sample_start_sec = parsedSampleStart;
    }
    if (Number.isFinite(parsedSampleLength) && parsedSampleLength > 0) {
      payload.sample_length_sec = parsedSampleLength;
    }
    if (cover.stagedPath) payload.cover_image_path = cover.stagedPath;
    else if (cover.cleared) payload.clear_cover = true;

    if (banner.stagedPath) payload.banner_image_path = banner.stagedPath;
    else if (banner.cleared) payload.clear_banner = true;

    if (bg.stagedPath) payload.bg_image_path = bg.stagedPath;
    else if (bg.cleared) payload.clear_bg = true;

    try {
      await onSave(payload);
      onClose();
    } catch {
      // Keep dialog open so the user can fix or retry
    }
  };

  const artSlots: ReadonlyArray<{
    key: "cover" | "banner" | "bg";
    label: string;
    hint: string;
    dialogTitle: string;
    currentUrl: string | null;
    state: ArtSlotState;
    setter: (next: ArtSlotState) => void;
    thumbClass: string;
  }> = [
    {
      key: "cover",
      label: "Cover / Jacket",
      hint: "Square song-list jacket",
      dialogTitle: "Select Cover Image",
      currentUrl: chart.cover_url,
      state: cover,
      setter: setCover,
      thumbClass: "w-11 h-11",
    },
    {
      key: "banner",
      label: "Banner",
      hint: "Wide song-wheel & header banner",
      dialogTitle: "Select Banner Image",
      currentUrl: chart.banner_url,
      state: banner,
      setter: setBanner,
      thumbClass: "w-16 h-9",
    },
    {
      key: "bg",
      label: "Background",
      hint: "Full-stage image behind arrows",
      dialogTitle: "Select Background Image",
      currentUrl: chart.bg_url,
      state: bg,
      setter: setBg,
      thumbClass: "w-16 h-9",
    },
  ];

  const dialog = (
    <div
      ref={backdropRef}
      className="fixed inset-0 z-[75] flex items-center justify-center p-3 sm:p-4 bg-[#03050A]/75 backdrop-blur-sm"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busy) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descId}
        tabIndex={-1}
        className="w-full max-w-xl max-h-full flex flex-col rounded-2xl bg-[#0C1019] border border-white/[0.12] shadow-[0_24px_72px_rgba(0,0,0,0.85)] overflow-hidden focus:outline-none"
      >
        {/* Header */}
        <div className="px-4 sm:px-5 py-2.5 sm:py-3 [@media(max-height:700px)]:py-2 border-b border-white/[0.08] flex items-center justify-between gap-3 shrink-0">
          <div className="min-w-0">
            <h2 id={titleId} className="text-sm font-semibold text-[#F8FAFC]">
              Edit Chart Info
            </h2>
            <p id={descId} className="text-xs text-[#94A3B8]">
              Updates the chart metadata, timing offset, and artwork in place.
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            aria-label="Close edit chart info"
            onClick={onClose}
            className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-white inline-flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-40 disabled:pointer-events-none transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>

        {/* Scrollable Form Body + Footer */}
        <form
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            if (!busy) void handleSubmit();
          }}
          className="flex-1 min-h-0 flex flex-col overflow-hidden"
        >
        <div className="flex-1 min-h-0 overflow-y-auto sc-scroll px-4 sm:px-5 py-3 space-y-3.5 [@media(max-height:700px)]:py-2 [@media(max-height:700px)]:space-y-2.5">
          {/* 1. Track Info */}
          <section className="space-y-2">
            <h3 className="text-xs font-medium text-[#94A3B8]">Song Metadata</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Title</span>
                <input
                  type="text"
                  disabled={busy}
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Title"
                  aria-label="Chart title"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>
              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Artist</span>
                <input
                  type="text"
                  disabled={busy}
                  value={artist}
                  onChange={(e) => setArtist(e.target.value)}
                  placeholder="Artist"
                  aria-label="Chart artist"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>
              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Subtitle</span>
                <input
                  type="text"
                  disabled={busy}
                  value={subtitle}
                  onChange={(e) => setSubtitle(e.target.value)}
                  placeholder="Subtitle (optional)"
                  aria-label="Chart subtitle"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>
              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Genre</span>
                <input
                  type="text"
                  disabled={busy}
                  value={genre}
                  onChange={(e) => setGenre(e.target.value)}
                  placeholder="Genre (optional)"
                  aria-label="Chart genre"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>
            </div>
          </section>

          {/* 2. Timing & Song-Select Preview */}
          <section className="space-y-2">
            <h3 className="text-xs font-medium text-[#94A3B8]">Timing &amp; Song Preview</h3>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              <div className="space-y-1">
                <Tooltip
                  side="top"
                  className="inline-flex"
                  content="Chart timing offset in milliseconds. Increase (+) for earlier arrows, decrease (−) for later arrows."
                >
                  <label htmlFor="edit-chart-offset" className="text-xs text-[#94A3B8]">
                    Offset (ms)
                  </label>
                </Tooltip>
                <div className="flex items-center rounded-lg border border-white/[0.12] focus-within:border-[#38BDF8] bg-[#06080C] overflow-hidden h-8 transition">
                  <button
                    type="button"
                    disabled={busy}
                    aria-label="Decrease offset by 5 ms"
                    onClick={() => nudgeOffset(-5)}
                    className="px-2 h-full rounded-l-lg text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    −5
                  </button>
                  <input
                    id="edit-chart-offset"
                    type="number"
                    disabled={busy}
                    step="1"
                    value={offsetMs}
                    placeholder="0"
                    onChange={(e) => setOffsetMs(e.target.value)}
                    aria-label="Timing offset in milliseconds"
                    className="flex-1 min-w-0 h-full px-1.5 bg-transparent border-x border-white/[0.08] text-xs sc-mono text-center text-[#F8FAFC] font-semibold tabular-nums disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  />
                  <button
                    type="button"
                    disabled={busy}
                    aria-label="Increase offset by 5 ms"
                    onClick={() => nudgeOffset(5)}
                    className="px-2 h-full rounded-r-lg text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    +5
                  </button>
                </div>
              </div>

              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Preview Start (s)</span>
                <input
                  type="number"
                  disabled={busy}
                  min="0"
                  step="0.5"
                  value={sampleStart}
                  onChange={(e) => setSampleStart(e.target.value)}
                  aria-label="Song preview start seconds"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs sc-mono text-[#F8FAFC] tabular-nums disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>

              <label className="space-y-1">
                <span className="text-xs text-[#94A3B8]">Preview Length (s)</span>
                <input
                  type="number"
                  disabled={busy}
                  min="1"
                  step="1"
                  value={sampleLength}
                  onChange={(e) => setSampleLength(e.target.value)}
                  aria-label="Song preview length seconds"
                  className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs sc-mono text-[#F8FAFC] tabular-nums disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                />
              </label>
            </div>
          </section>

          {/* 3. Artwork (Cover, Banner, Background) */}
          <section className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-xs font-medium text-[#94A3B8]">Artwork</h3>
              {!hasSongDir && (
                <span className="text-xs text-[#94A3B8]">
                  Requires song folder export
                </span>
              )}
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#06080C]/85 divide-y divide-white/[0.06] overflow-hidden">
              {artSlots.map((slot) => {
                const activeUrl = slot.state.cleared
                  ? ""
                  : slot.state.stagedPath
                    ? slot.state.previewUrl
                      ? withTokenQuery(slot.state.previewUrl)
                      : ""
                    : slot.currentUrl
                      ? withTokenQuery(slot.currentUrl)
                      : "";
                const hasExistingOrStaged = Boolean(
                  !slot.state.cleared && (slot.state.stagedPath || slot.currentUrl),
                );
                const statusText = slot.state.cleared
                  ? "Will be removed on save"
                  : slot.state.stagedPath
                    ? basename(slot.state.stagedPath)
                    : slot.currentUrl
                      ? "Current image"
                      : "None";

                return (
                  <div
                    key={slot.key}
                    data-art-slot={slot.key}
                    className="flex flex-col min-[460px]:flex-row min-[460px]:items-center gap-2 min-[460px]:gap-3 px-3 py-2.5 min-w-0"
                  >
                    <div className="flex items-center gap-2.5 min-[460px]:gap-3 min-w-0 flex-1">
                      {activeUrl ? (
                        <img
                          src={activeUrl}
                          alt={`${slot.label} preview`}
                          className={`${slot.thumbClass} rounded-md object-cover border border-white/[0.12] shrink-0`}
                        />
                      ) : (
                        <div
                          className={`${slot.thumbClass} rounded-md bg-[#131927] border border-white/[0.08] flex items-center justify-center text-[#94A3B8] shrink-0`}
                        >
                          <svg
                            width="15"
                            height="15"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="1.8"
                            aria-hidden="true"
                          >
                            <rect x="3" y="3" width="18" height="18" rx="2" />
                            <circle cx="8.5" cy="8.5" r="1.5" />
                            <polyline points="21 15 16 10 5 21" />
                          </svg>
                        </div>
                      )}

                      <div className="min-w-0 flex-1 overflow-hidden">
                        <div className="text-xs font-medium text-[#F8FAFC] truncate">
                          {slot.label}
                        </div>
                        <div className="text-xs text-[#94A3B8] truncate">
                          {statusText} · {slot.hint}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center justify-end gap-1.5 shrink-0">
                      <button
                        type="button"
                        disabled={busy || !hasSongDir}
                        onClick={() =>
                          void pickArtSlot(slot.key, slot.dialogTitle, slot.setter)
                        }
                        className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:pointer-events-none transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                      >
                        {hasExistingOrStaged ? "Change" : "Choose"}
                      </button>
                      {slot.state.stagedPath || slot.state.cleared ? (
                        <Tooltip side="top" content={`Revert ${slot.label.toLowerCase()} change`}>
                          <button
                            type="button"
                            disabled={busy}
                            aria-label={`Revert ${slot.label}`}
                            onClick={() =>
                              resetArtSlot(slot.key, slot.setter, EMPTY_ART)
                            }
                            className="h-7 px-2 rounded-lg border border-white/[0.08] bg-[#131927] hover:border-white/[0.22] text-xs text-[#94A3B8] hover:text-white cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Undo
                          </button>
                        </Tooltip>
                      ) : slot.currentUrl && hasSongDir ? (
                        <Tooltip side="top" content={`Remove ${slot.label.toLowerCase()}`}>
                          <button
                            type="button"
                            aria-label={`Remove ${slot.label}`}
                            disabled={busy}
                            onClick={() =>
                              resetArtSlot(slot.key, slot.setter, {
                                stagedPath: null,
                                previewUrl: null,
                                cleared: true,
                              })
                            }
                            className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF8FA3] text-[#94A3B8] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:pointer-events-none transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                              <line x1="18" y1="6" x2="6" y2="18" />
                              <line x1="6" y1="6" x2="18" y2="18" />
                            </svg>
                          </button>
                        </Tooltip>
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        {/* Footer */}
        <div className="px-4 sm:px-5 py-3 [@media(max-height:700px)]:py-2 border-t border-white/[0.08] bg-[#090D16] flex items-center justify-end gap-2 shrink-0">
          <button
            type="button"
            disabled={busy}
            onClick={onClose}
            className="h-8 px-3 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-white cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy}
            aria-busy={busy || undefined}
            className="btn-accent h-8 px-4 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#090D16]"
          >
            {busy ? "Saving…" : "Save Changes"}
          </button>
        </div>
        </form>
      </div>
    </div>
  );

  if (typeof document !== "undefined") {
    return createPortal(dialog, document.body);
  }
  return dialog;
}
