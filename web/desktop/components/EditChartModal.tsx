import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { pickImageFileNative, previewImageFile } from "../api";
import type { ChartPayload, PolishPayload } from "../types";
import {
  EMPTY_ART,
  EditChartArtworkSection,
  type ArtSlotConfig,
  type ArtSlotKey,
  type ArtSlotState,
} from "./EditChartArtworkSection";
import { EditChartMetadataSection } from "./EditChartMetadataSection";

export interface EditChartModalProps {
  open: boolean;
  chart: ChartPayload;
  busy: boolean;
  onClose: () => void;
  onSave: (payload: PolishPayload) => Promise<void>;
}

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

export function resolveInitialOffsetMs(
  offsetSec: number | null | undefined,
): number {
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
  const [offsetMs, setOffsetMs] = useState(
    String(resolveInitialOffsetMs(chart.offset_sec)),
  );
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
      activeEl !== document.documentElement &&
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
      if (
        child === hostBackdrop ||
        (hostBackdrop && child.contains(hostBackdrop))
      ) {
        continue;
      }
      const tag = child.tagName;
      if (
        tag === "SCRIPT" ||
        tag === "STYLE" ||
        tag === "LINK" ||
        tag === "NOSCRIPT"
      ) {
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

    const modalEl = dialogRef.current;
    modalEl?.focus({ preventScroll: true });

    const restorePreviousFocus = (prev: HTMLElement | null) => {
      if (
        !prev ||
        !prev.isConnected ||
        prev.hasAttribute("disabled") ||
        Boolean(prev.matches?.(":disabled")) ||
        prev.getAttribute("aria-disabled") === "true" ||
        Boolean(prev.closest("[inert]"))
      ) {
        return;
      }
      const cur = document.activeElement;
      if (
        !cur ||
        cur === document.body ||
        cur === document.documentElement ||
        Boolean(modalEl?.contains(cur))
      ) {
        prev.focus({ preventScroll: true });
      }
    };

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
          restorePreviousFocus(prev);
        });
      } else {
        restoreFocusRef.current = null;
        restorePreviousFocus(prev);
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
            last.focus({ preventScroll: true });
          }
        } else if (
          !active ||
          active === last ||
          !dialogRef.current.contains(active)
        ) {
          e.preventDefault();
          first.focus({ preventScroll: true });
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, busy, onClose]);

  if (!open) return null;

  const setSlotState = (slotKey: ArtSlotKey, next: ArtSlotState) => {
    if (slotKey === "cover") setCover(next);
    else if (slotKey === "banner") setBanner(next);
    else setBg(next);
  };

  const pickArtSlot = async (slotKey: ArtSlotKey, dialogTitle: string) => {
    try {
      const picked = await pickImageFileNative(dialogTitle);
      if (!picked) return;
      const reqId = ++slotReqRef.current[slotKey];
      setSlotState(slotKey, {
        stagedPath: picked,
        previewUrl: null,
        cleared: false,
      });
      try {
        const res = await previewImageFile(picked);
        if (slotReqRef.current[slotKey] === reqId && res.url) {
          setSlotState(slotKey, {
            stagedPath: picked,
            previewUrl: res.url,
            cleared: false,
          });
        }
      } catch {
        // Keep filename staged even if preview fetch fails
      }
    } catch {
      // Ignore if native picker is unavailable
    }
  };

  const resetArtSlot = (slotKey: ArtSlotKey, next: ArtSlotState) => {
    slotReqRef.current[slotKey] += 1;
    setSlotState(slotKey, next);
  };

  const nudgeOffset = (delta: number) => {
    const cur = Number.parseFloat(offsetMs);
    const base = Number.isFinite(cur)
      ? cur
      : resolveInitialOffsetMs(chart.offset_sec);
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

  const artSlots: readonly ArtSlotConfig[] = [
    {
      key: "cover",
      label: "Cover / Jacket",
      hint: "Square song-list jacket",
      dialogTitle: "Select Cover Image",
      currentUrl: chart.cover_url,
      state: cover,
      thumbClass: "w-11 h-11",
    },
    {
      key: "banner",
      label: "Banner",
      hint: "Wide song-wheel & header banner",
      dialogTitle: "Select Banner Image",
      currentUrl: chart.banner_url,
      state: banner,
      thumbClass: "w-16 h-9",
    },
    {
      key: "bg",
      label: "Background",
      hint: "Full-stage image behind arrows",
      dialogTitle: "Select Background Image",
      currentUrl: chart.bg_url,
      state: bg,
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
            className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-white inline-flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
            <EditChartMetadataSection
              title={title}
              artist={artist}
              subtitle={subtitle}
              genre={genre}
              offsetMs={offsetMs}
              sampleStart={sampleStart}
              sampleLength={sampleLength}
              busy={busy}
              onChangeTitle={setTitle}
              onChangeArtist={setArtist}
              onChangeSubtitle={setSubtitle}
              onChangeGenre={setGenre}
              onChangeOffsetMs={setOffsetMs}
              onNudgeOffset={nudgeOffset}
              onChangeSampleStart={setSampleStart}
              onChangeSampleLength={setSampleLength}
            />

            {/* 3. Artwork (Cover, Banner, Background) */}
            <EditChartArtworkSection
              artSlots={artSlots}
              hasSongDir={hasSongDir}
              busy={busy}
              onPickSlot={(slotKey, dialogTitle) =>
                void pickArtSlot(slotKey, dialogTitle)
              }
              onResetSlot={resetArtSlot}
            />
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
