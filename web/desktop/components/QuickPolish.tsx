import { useEffect, useState } from "react";
import { formatOffsetMs, pickImageFileNative } from "../api";
import type { ChartPayload, PolishPayload } from "../types";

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

  useEffect(() => {
    setTitle(chart.title);
    setArtist(chart.artist);
    setSubtitle(chart.subtitle);
    setCoverPath(null);
  }, [chart.id, chart.title, chart.artist, chart.subtitle]);

  const handleSaveMeta = async () => {
    const payload: PolishPayload = {
      title: title.trim() || chart.title,
      artist: artist.trim(),
      subtitle: subtitle.trim(),
    };
    if (coverPath) payload.cover_image_path = coverPath;
    await onPolish(payload);
    setEditing(false);
  };

  return (
    <div className="rounded-xl bg-[#0C1019] border border-white/[0.08] p-3 flex flex-col justify-between gap-3 min-w-0">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-[#94A3B8]">Sync</span>
        <div className="inline-flex items-center rounded-lg border border-white/[0.1] bg-[#06080C] overflow-hidden">
          <button
            type="button"
            disabled={busy}
            aria-label="Nudge timing minus 5 ms"
            onClick={() => void onPolish({ offset_delta_ms: -5 })}
            className="px-2.5 py-1 text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white disabled:opacity-40 cursor-pointer transition"
          >
            -5
          </button>
          <span className="px-2.5 py-1 text-xs sc-mono text-[#38BDF8] font-semibold border-x border-white/[0.08] min-w-[66px] text-center">
            {formatOffsetMs(chart.offset_sec)}
          </span>
          <button
            type="button"
            disabled={busy}
            aria-label="Nudge timing plus 5 ms"
            onClick={() => void onPolish({ offset_delta_ms: 5 })}
            className="px-2.5 py-1 text-xs sc-mono text-[#CBD5E1] hover:bg-white/[0.07] hover:text-white disabled:opacity-40 cursor-pointer transition"
          >
            +5
          </button>
        </div>
      </div>

      {editing ? (
        <div className="space-y-2">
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
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={subtitle}
              onChange={(e) => setSubtitle(e.target.value)}
              placeholder="Subtitle"
              aria-label="Chart subtitle"
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] focus:border-[#38BDF8] focus:outline-none"
            />
            <button
              type="button"
              onClick={async () => {
                try {
                  const picked = await pickImageFileNative();
                  if (picked) setCoverPath(picked);
                } catch {
                  // Ignore if no GUI picker available
                }
              }}
              className="px-2.5 py-1.5 rounded-lg border border-white/[0.12] bg-[#131927] text-xs text-[#E2E8F0] hover:border-[#38BDF8] shrink-0 cursor-pointer"
            >
              {coverPath ? "Cover ✓" : "Cover"}
            </button>
          </div>
          <div className="flex items-center justify-end gap-1.5">
            <button
              type="button"
              onClick={() => setEditing(false)}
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
          <button
            type="button"
            onClick={() => setEditing(true)}
            className="w-full text-left px-2.5 py-1.5 rounded-lg bg-[#06080C]/80 border border-white/[0.06] hover:border-white/[0.16] flex items-center justify-between gap-2 min-w-0 cursor-pointer transition"
          >
            <div className="min-w-0 truncate">
              <span className="text-xs font-semibold text-[#F8FAFC]">{chart.title}</span>
              {chart.artist && (
                <span className="text-xs text-[#94A3B8]"> · {chart.artist}</span>
              )}
            </div>
            <span className="text-xs text-[#64748B] shrink-0">Edit</span>
          </button>
          <div className="grid grid-cols-2 xl:grid-cols-4 gap-1.5">
            <button
              type="button"
              onClick={() => setEditing(true)}
              className="px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-white/[0.22] text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
            >
              Edit Info
            </button>
            {isSaved ? (
              <button
                type="button"
                onClick={onOpenFolder}
                className="px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-white/[0.22] text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
              >
                Open Folder
              </button>
            ) : (
              <button
                type="button"
                disabled={busy}
                onClick={onSaveChart}
                className="btn-accent px-2 py-2 rounded-lg text-xs font-semibold cursor-pointer whitespace-nowrap disabled:opacity-50"
              >
                Save…
              </button>
            )}
            <button
              type="button"
              onClick={onExportZip}
              className="px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-[#38BDF8]/60 text-xs font-medium text-[#E2E8F0] cursor-pointer whitespace-nowrap transition"
            >
              .ZIP
            </button>
            <button
              type="button"
              onClick={onRegenerate}
              className="px-2 py-2 rounded-lg border border-white/[0.1] bg-[#131927]/70 hover:border-[#38BDF8]/60 text-xs font-medium text-[#7DD3FC] cursor-pointer whitespace-nowrap transition"
            >
              Regenerate
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
