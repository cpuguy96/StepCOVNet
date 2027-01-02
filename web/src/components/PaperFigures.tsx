import { useEffect, useRef, useState } from "react";

export interface PaperFigureItem {
  src: string;
  width: number;
  height: number;
  shortLabel: string;
  title: string;
  caption: string;
  alt: string;
}

export interface PaperFiguresProps {
  figures: readonly PaperFigureItem[];
}

export default function PaperFigures({ figures }: PaperFiguresProps) {
  const [activeIdx, setActiveIdx] = useState(0);
  const [displayedIdx, setDisplayedIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const loadSeqRef = useRef(0);
  const prefetchedRef = useRef(false);

  useEffect(() => {
    return () => {
      loadSeqRef.current += 1;
    };
  }, []);

  // Warm browser cache only once #figures approaches the viewport (avoids ~1.6 MB eager fetch on initial load)
  useEffect(() => {
    const el = containerRef.current;
    if (!el || prefetchedRef.current) return;
    const warmAll = () => {
      if (prefetchedRef.current) return;
      prefetchedRef.current = true;
      for (const fig of figures) {
        const preload = new Image();
        preload.src = fig.src;
      }
    };
    if (typeof IntersectionObserver === "undefined") {
      warmAll();
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          warmAll();
          observer.disconnect();
        }
      },
      { rootMargin: "400px 0px" },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [figures]);

  const selectFigure = (nextIdx: number) => {
    if (nextIdx === activeIdx) return;
    setActiveIdx(nextIdx);
    const nextFig = figures[nextIdx];
    if (!nextFig) return;

    const seq = ++loadSeqRef.current;
    const probe = new Image();
    let settled = false;
    const commit = () => {
      if (settled || seq !== loadSeqRef.current) return;
      settled = true;
      setDisplayedIdx(nextIdx);
      setLoading(false);
    };

    setLoading(true);
    probe.onload = () => {
      if (typeof probe.decode === "function") {
        void probe.decode().catch(() => {}).finally(commit);
      } else {
        commit();
      }
    };
    probe.onerror = commit;
    probe.src = nextFig.src;
    if (probe.complete && probe.naturalWidth > 0) {
      commit();
    }
  };

  const handleTabKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) {
      return;
    }
    let target: number | null = null;
    if (e.key === "ArrowRight") target = (idx + 1) % figures.length;
    else if (e.key === "ArrowLeft")
      target = (idx - 1 + figures.length) % figures.length;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = figures.length - 1;
    if (target === null) return;
    e.preventDefault();
    selectFigure(target);
    tabRefs.current[target]?.focus({ preventScroll: true });
  };

  const activeFig = figures[activeIdx] ?? figures[0];
  const shownFig = figures[displayedIdx] ?? activeFig;

  return (
    <div ref={containerRef} className="sc-instrument rounded-2xl overflow-hidden">
      {/* Segmented Figure Selector Bar */}
      <div className="px-2.5 min-[360px]:px-3.5 py-2.5 sm:py-3 border-b border-white/[0.08] bg-[#0A0E16]">
        <div
          role="tablist"
          aria-label="Paper figures"
          className="grid grid-cols-2 sm:flex sm:flex-wrap xl:flex-nowrap xl:overflow-x-auto sc-scroll items-center gap-1.5 lg:gap-1 shrink-0"
        >
          {figures.map((fig, idx) => {
            const selected = idx === activeIdx;
            const spanLastOdd =
              figures.length % 2 === 1 && idx === figures.length - 1;
            return (
              <button
                key={fig.src}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                type="button"
                role="tab"
                id={`paper-fig-tab-${idx}`}
                tabIndex={selected ? 0 : -1}
                aria-selected={selected}
                aria-controls="paper-fig-panel"
                aria-label={`Figure ${idx + 1}: ${fig.shortLabel}`}
                onClick={() => selectFigure(idx)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className={`min-h-[44px] lg:min-h-0 px-2 min-[360px]:px-2.5 lg:px-2 py-2 lg:py-1.5 rounded-lg border text-xs font-medium inline-flex items-center gap-1.5 lg:gap-1 transition cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                  spanLastOdd ? "col-span-2 sm:col-span-1" : ""
                } ${
                  selected
                    ? "bg-[#1E293B] border-white/[0.18] text-[#F8FAFC]"
                    : "bg-[#080B13] border-white/[0.07] text-[#94A3B8] hover:text-[#E2E8F0] hover:border-white/[0.16]"
                }`}
              >
                <span
                  aria-hidden="true"
                  className={`hidden min-[360px]:inline sc-mono text-xs ${
                    selected ? "text-[#CBD5E1]" : "text-[#94A3B8]"
                  }`}
                >
                  0{idx + 1}
                </span>
                <span className="truncate">{fig.shortLabel}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Inline Soft-Framed Figure Stage */}
      <div
        id="paper-fig-panel"
        role="tabpanel"
        aria-labelledby={`paper-fig-tab-${activeIdx}`}
        aria-busy={loading || undefined}
        className="p-4 sm:p-5 bg-[#06080E] space-y-2"
      >
        <button
          type="button"
          data-lightbox-index={activeIdx}
          aria-label={`Zoom Figure ${activeIdx + 1}: ${activeFig.title}`}
          className="block w-full rounded-xl bg-[#F3F6FA] p-2.5 sm:p-4 ring-1 ring-white/10 hover:ring-white/25 transition cursor-zoom-in text-left relative focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <img
            src={shownFig.src}
            alt={shownFig.alt}
            width={shownFig.width}
            height={shownFig.height}
            loading="lazy"
            className={`w-full h-auto max-h-[360px] object-contain mx-auto block transition-opacity duration-150 ${
              loading ? "opacity-60" : "opacity-100"
            }`}
          />
        </button>
        <div className="sm:hidden text-center text-xs text-[#94A3B8]">
          Tap figure to inspect full resolution
        </div>
      </div>

      {/* Caption & Actions */}
      <div className="px-5 py-3.5 border-t border-white/[0.08] bg-[#0A0E16] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="min-w-0 space-y-0.5">
          <div className="flex items-center gap-2">
            <span className="sc-mono text-xs text-[#CBD5E1] font-semibold">
              FIG 0{activeIdx + 1}
            </span>
            <h3 className="sc-display text-sm font-semibold text-[#F8FAFC]">
              {activeFig.title}
            </h3>
          </div>
          <p className="text-xs sm:text-sm text-[#94A3B8] leading-relaxed">
            {activeFig.caption}
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0 self-start sm:self-center">
          <button
            type="button"
            data-lightbox-index={activeIdx}
            aria-label={`Expand Figure ${activeIdx + 1}: ${activeFig.title}`}
            className="min-h-[44px] sm:min-h-0 px-3 py-2 sm:py-1.5 rounded-lg bg-white/[0.05] border border-white/[0.12] text-xs font-medium text-[#E2E8F0] hover:bg-white/[0.08] hover:border-white/25 transition cursor-pointer inline-flex items-center gap-1.5 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="13"
              height="13"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
              className="shrink-0 opacity-80"
            >
              <polyline points="15 3 21 3 21 9" />
              <polyline points="9 21 3 21 3 15" />
              <line x1="21" y1="3" x2="14" y2="10" />
              <line x1="3" y1="21" x2="10" y2="14" />
            </svg>
            <span>Expand</span>
          </button>
          <a
            href={activeFig.src}
            target="_blank"
            rel="noopener noreferrer"
            className="min-h-[44px] sm:min-h-0 inline-flex items-center px-1.5 -mx-1.5 py-2 sm:py-1 rounded-md text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] underline decoration-white/25 underline-offset-4 hover:decoration-white/60 transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Open full image
          </a>
        </div>
      </div>
    </div>
  );
}
