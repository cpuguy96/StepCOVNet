import { useId } from "react";
import { Tooltip } from "./Tooltip";

export interface EditChartMetadataSectionProps {
  title: string;
  artist: string;
  subtitle: string;
  genre: string;
  offsetMs: string;
  sampleStart: string;
  sampleLength: string;
  busy: boolean;
  onChangeTitle: (value: string) => void;
  onChangeArtist: (value: string) => void;
  onChangeSubtitle: (value: string) => void;
  onChangeGenre: (value: string) => void;
  onChangeOffsetMs: (value: string) => void;
  onNudgeOffset: (delta: number) => void;
  onChangeSampleStart: (value: string) => void;
  onChangeSampleLength: (value: string) => void;
}

export function EditChartMetadataSection({
  title,
  artist,
  subtitle,
  genre,
  offsetMs,
  sampleStart,
  sampleLength,
  busy,
  onChangeTitle,
  onChangeArtist,
  onChangeSubtitle,
  onChangeGenre,
  onChangeOffsetMs,
  onNudgeOffset,
  onChangeSampleStart,
  onChangeSampleLength,
}: EditChartMetadataSectionProps) {
  const metadataHeadingId = useId();
  const timingHeadingId = useId();

  return (
    <>
      {/* 1. Track Info */}
      <section aria-labelledby={metadataHeadingId} className="space-y-2">
        <h3
          id={metadataHeadingId}
          className="text-xs font-medium text-[#94A3B8]"
        >
          Song Metadata
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <label className="space-y-1">
            <span className="text-xs text-[#94A3B8]">Title</span>
            <input
              type="text"
              disabled={busy}
              value={title}
              onChange={(e) => onChangeTitle(e.target.value)}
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
              onChange={(e) => onChangeArtist(e.target.value)}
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
              onChange={(e) => onChangeSubtitle(e.target.value)}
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
              onChange={(e) => onChangeGenre(e.target.value)}
              placeholder="Genre (optional)"
              aria-label="Chart genre"
              className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            />
          </label>
        </div>
      </section>

      {/* 2. Timing & Song-Select Preview */}
      <section aria-labelledby={timingHeadingId} className="space-y-2">
        <h3
          id={timingHeadingId}
          className="text-xs font-medium text-[#94A3B8]"
        >
          Timing &amp; Song Preview
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
          <div className="space-y-1">
            <Tooltip
              side="top"
              className="inline-flex"
              content="Chart timing offset in milliseconds. Increase (+) for earlier arrows, decrease (−) for later arrows."
            >
              <label
                htmlFor="edit-chart-offset"
                className="text-xs text-[#94A3B8]"
              >
                Offset (ms)
              </label>
            </Tooltip>
            <div className="flex items-center rounded-lg border border-white/[0.12] focus-within:border-[#38BDF8] bg-[#06080C] overflow-hidden h-8 transition">
              <button
                type="button"
                disabled={busy}
                aria-label="Decrease offset by 5 ms"
                onClick={() => onNudgeOffset(-5)}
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
                onChange={(e) => onChangeOffsetMs(e.target.value)}
                aria-label="Timing offset in milliseconds"
                className="flex-1 min-w-0 h-full px-1.5 bg-transparent border-x border-white/[0.08] text-xs sc-mono text-center text-[#F8FAFC] font-semibold tabular-nums disabled:opacity-50 disabled:cursor-not-allowed focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
              />
              <button
                type="button"
                disabled={busy}
                aria-label="Increase offset by 5 ms"
                onClick={() => onNudgeOffset(5)}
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
              onChange={(e) => onChangeSampleStart(e.target.value)}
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
              onChange={(e) => onChangeSampleLength(e.target.value)}
              aria-label="Song preview length seconds"
              className="w-full h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs sc-mono text-[#F8FAFC] tabular-nums disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            />
          </label>
        </div>
      </section>
    </>
  );
}
