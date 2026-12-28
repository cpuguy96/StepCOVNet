import { useEffect, useRef, useState } from "react";
import {
  basename,
  formatOffsetMs,
  pickImageFileNative,
  previewImageFile,
  withTokenQuery,
} from "../api";
import type { ChartPayload, PolishPayload } from "../types";
import { Tooltip } from "./Tooltip";

export interface QuickPolishProps {
  chart: ChartPayload;
  busy: boolean;
  onPolish: (payload: PolishPayload) => Promise<void>;
  onSaveChart: () => void;
  onOpenFolder: () => void;
  onExportZip: () => void;
  onRegenerate: () => void;
}

export function QuickPolish({
  chart,
  busy,
  onPolish,
  onSaveChart,
  onOpenFolder,
  onExportZip,
  onRegenerate,
}: QuickPolishProps) {
  const isSaved = chart.saved !== false;
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(chart.title);
  const [artist, setArtist] = useState(chart.artist);
  const [subtitle, setSubtitle] = useState(chart.subtitle);
  const [coverPath, setCoverPath] = useState<string | null>(null);
  const [coverPreviewUrl, setCoverPreviewUrl] = useState<string | null>(null);
  const previewReqRef = useRef(0);
  const editFormRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (editing && typeof editFormRef.current?.scrollIntoView === "function") {
      editFormRef.current.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [editing]);

  useEffect(() => {
    previewReqRef.current += 1;
    setTitle(chart.title);
    setArtist(chart.artist);
    setSubtitle(chart.subtitle);
    setCoverPath(null);
    setCoverPreviewUrl(null);
    setEditing(false);
  }, [chart.id]);

  useEffect(() => {
    if (editing) return;
    setTitle(chart.title);
    setArtist(chart.artist);
    setSubtitle(chart.subtitle);
  }, [editing, chart.title, chart.artist, chart.subtitle]);

  const handleCancelEdit = () => {
    previewReqRef.current += 1;
    setTitle(chart.title);
    setArtist(chart.artist);
    setSubtitle(chart.subtitle);
    setCoverPath(null);
    setCoverPreviewUrl(null);
    setEditing(false);
  };

  const handlePickCover = async () => {
    try {
      const picked = await pickImageFileNative();
      if (!picked) return;
      const reqId = ++previewReqRef.current;
      setCoverPath(picked);
      setCoverPreviewUrl(null);
      try {
        const res = await previewImageFile(picked);
        if (previewReqRef.current === reqId && res.url) {
          setCoverPreviewUrl(res.url);
        }
      } catch {
        // Keep filename selected even if preview fetch fails
      }
    } catch {
      // Ignore if no GUI picker available
    }
  };

  const handleClearCover = () => {
    previewReqRef.current += 1;
    setCoverPath(null);
    setCoverPreviewUrl(null);
  };

  const handleSaveMeta = async () => {
    const payload: PolishPayload = {
      title: title.trim() || chart.title,
      artist: artist.trim(),
      subtitle: subtitle.trim(),
    };
    if (coverPath) payload.cover_image_path = coverPath;
    try {
      await onPolish(payload);
      previewReqRef.current += 1;
      setCoverPath(null);
      setCoverPreviewUrl(null);
      setEditing(false);
    } catch {
      // Keep the edit form and staged cover intact so user can retry
    }
  };

  const activeCoverUrl = coverPath
    ? coverPreviewUrl
      ? withTokenQuery(coverPreviewUrl)
      : ""
    : chart.cover_url
      ? withTokenQuery(chart.cover_url)
      : "";
  const selectedCoverName = coverPath ? basename(coverPath) : "";

  return (
    <div className="flex-1 rounded-xl bg-[#0C1019] border border-white/[0.08] p-3 flex flex-col justify-between gap-3 min-w-0">
      <div className="flex items-center justify-between gap-2">
        <Tooltip
          side="top"
          content="Shift arrow timing earlier (+) or later (-) relative to the audio."
        >
          <span className="text-xs font-medium text-[#94A3B8]">Sync</span>
        </Tooltip>
        <div className="inline-flex items-center rounded-lg border border-white/[0.1] bg-[#06080C] overflow-hidden">
          <Tooltip side="top" content="Shift arrows 5 ms later.">
            <button
              type="button"
              disabled={busy}
              aria-label="Nudge timing minus 5 ms"
              onClick={() => void onPolish({ offset_delta_ms: -5 }).catch(() => {})}
              className="px-2.5 py-1 text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white disabled:opacity-40 disabled:pointer-events-none cursor-pointer transition"
            >
              -5
            </button>
          </Tooltip>
          <Tooltip side="top" content="Current timing offset.">
            <span className="px-2.5 py-1 text-xs sc-mono text-[#38BDF8] font-semibold border-x border-white/[0.08] min-w-[66px] text-center tabular-nums">
              {formatOffsetMs(chart.offset_sec)}
            </span>
          </Tooltip>
          <Tooltip side="top" content="Shift arrows 5 ms earlier.">
            <button
              type="button"
              disabled={busy}
              aria-label="Nudge timing plus 5 ms"
              onClick={() => void onPolish({ offset_delta_ms: 5 }).catch(() => {})}
              className="px-2.5 py-1 text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white disabled:opacity-40 disabled:pointer-events-none cursor-pointer transition"
            >
              +5
            </button>
          </Tooltip>
        </div>
      </div>

      {editing ? (
        <div ref={editFormRef} className="space-y-2">
          <div className="grid grid-cols-2 gap-1.5">
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Title"
              aria-label="Chart title"
              className="w-full min-w-0 px-2.5 py-1.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] focus:border-[#38BDF8] focus:outline-none"
            />
            <input
              type="text"
              value={artist}
              onChange={(e) => setArtist(e.target.value)}
              placeholder="Artist"
              aria-label="Chart artist"
              className="w-full min-w-0 px-2.5 py-1.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] focus:border-[#38BDF8] focus:outline-none"
            />
          </div>
          <input
            type="text"
            value={subtitle}
            onChange={(e) => setSubtitle(e.target.value)}
            placeholder="Subtitle"
            aria-label="Chart subtitle"
            className="w-full min-w-0 px-2.5 py-1.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] focus:border-[#38BDF8] focus:outline-none"
          />

          {/* Selected Cover Preview Strip */}
          <div className="flex items-center gap-2.5 p-1.5 rounded-lg bg-[#06080C] border border-white/[0.1] min-w-0">
            {activeCoverUrl ? (
              <img
                src={activeCoverUrl}
                alt={selectedCoverName || "Cover preview"}
                className="w-10 h-10 rounded-md object-cover border border-white/[0.12] shrink-0"
              />
            ) : (
              <div className="w-10 h-10 rounded-md bg-[#131927] border border-white/[0.08] flex items-center justify-center text-[#64748B] shrink-0">
                <svg
                  width="16"
                  height="16"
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
            <div className="min-w-0 flex-1">
              <div
                className="text-xs font-medium text-[#E2E8F0] truncate"
                title={coverPath || undefined}
              >
                {coverPath
                  ? selectedCoverName
                  : chart.cover_url
                    ? "Current cover"
                    : "No cover selected"}
              </div>
              <div className="text-[11px] text-[#64748B] truncate">
                {coverPath
                  ? coverPreviewUrl
                    ? "New cover preview"
                    : "Selected cover"
                  : chart.cover_url
                    ? "Jacket & banner art"
                    : "PNG, JPG, WEBP, or GIF"}
              </div>
            </div>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => void handlePickCover()}
                className="px-2.5 py-1.5 rounded-lg border border-white/[0.12] bg-[#131927] text-xs text-[#E2E8F0] hover:border-[#38BDF8] cursor-pointer transition"
              >
                {coverPath || chart.cover_url ? "Change" : "Choose"}
              </button>
              {coverPath && (
                <Tooltip side="top" content="Revert to current cover">
                  <button
                    type="button"
                    aria-label="Clear selected cover"
                    onClick={handleClearCover}
                    className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#131927] hover:border-white/[0.22] text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition"
                  >
                    ×
                  </button>
                </Tooltip>
              )}
            </div>
          </div>

          <div className="flex items-center justify-end gap-1.5">
            <button
              type="button"
              onClick={handleCancelEdit}
              className="px-2.5 py-1 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSaveMeta()}
              className="btn-accent px-3 py-1 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50"
            >
              Save
            </button>
          </div>
        </div>
      ) : (
        <div className="space-y-2">
          <div className="w-full px-2.5 py-1.5 rounded-lg bg-[#06080C]/80 border border-white/[0.06] flex items-center gap-2 min-w-0">
            {chart.cover_url ? (
              <img
                src={withTokenQuery(chart.cover_url)}
                alt=""
                className="w-6 h-6 rounded object-cover border border-white/[0.1] shrink-0"
              />
            ) : (
              <span className="w-6 h-6 rounded bg-[#131927] border border-white/[0.08] flex items-center justify-center text-[#38BDF8] shrink-0">
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <path d="M9 18V5l12-2v13" />
                  <circle cx="6" cy="18" r="3" />
                  <circle cx="18" cy="16" r="3" />
                </svg>
              </span>
            )}
            <div className="min-w-0 truncate">
              <span className="text-xs font-semibold text-[#F8FAFC]">{chart.title}</span>
              {chart.artist && (
                <span className="text-xs text-[#94A3B8]"> · {chart.artist}</span>
              )}
            </div>
          </div>
          <div className="grid grid-cols-2 xl:grid-cols-4 gap-1.5">
            <Tooltip
              side="top"
              className="flex min-w-0"
              content="Edit song title, artist, subtitle, and cover art."
            >
              <button
                type="button"
                onClick={() => setEditing(true)}
                className="w-full px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-white/[0.22] text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
              >
                Edit Info
              </button>
            </Tooltip>
            {isSaved ? (
              <Tooltip
                side="top"
                className="flex min-w-0"
                content="Open the saved song folder in your file explorer."
              >
                <button
                  type="button"
                  onClick={onOpenFolder}
                  className="w-full px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-white/[0.22] text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
                >
                  Open Folder
                </button>
              </Tooltip>
            ) : (
              <Tooltip
                side="top"
                className="flex min-w-0"
                content="Save playable song folder (.sm, audio, and artwork) to disk."
              >
                <button
                  type="button"
                  disabled={busy}
                  onClick={onSaveChart}
                  className="w-full btn-accent px-2 py-2 rounded-lg text-xs font-semibold cursor-pointer whitespace-nowrap disabled:opacity-50 disabled:pointer-events-none"
                >
                  Save…
                </button>
              </Tooltip>
            )}
            <Tooltip
              side="top"
              className="flex min-w-0"
              content="Export a shareable .zip archive of this chart."
            >
              <button
                type="button"
                onClick={onExportZip}
                className="w-full px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-[#38BDF8]/60 text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
              >
                .ZIP
              </button>
            </Tooltip>
            <Tooltip
              side="top"
              className="flex min-w-0"
              content="Generate a fresh chart for this track."
            >
              <button
                type="button"
                onClick={onRegenerate}
                className="w-full px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-[#38BDF8]/60 text-xs font-medium text-[#7DD3FC] cursor-pointer whitespace-nowrap transition"
              >
                Regenerate
              </button>
            </Tooltip>
          </div>
        </div>
      )}
    </div>
  );
}
