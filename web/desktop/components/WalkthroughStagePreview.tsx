export function WalkthroughStagePreview() {
  const lanes: ReadonlyArray<{
    key: string;
    label: string;
    rotate: number;
    color: string;
    notes: ReadonlyArray<{ topPct: number; holdHeightPct?: number }>;
  }> = [
    {
      key: "D",
      label: "Left",
      rotate: 90,
      color: "#38BDF8",
      notes: [{ topPct: 16 }, { topPct: 68 }],
    },
    {
      key: "F",
      label: "Down",
      rotate: 0,
      color: "#FF3B5C",
      notes: [{ topPct: 36, holdHeightPct: 28 }],
    },
    {
      key: "J",
      label: "Up",
      rotate: 180,
      color: "#A855F7",
      notes: [{ topPct: 6 }, { topPct: 58 }],
    },
    {
      key: "K",
      label: "Right",
      rotate: -90,
      color: "#F59E0B",
      notes: [{ topPct: 28 }, { topPct: 72 }],
    },
  ];

  return (
    <div
      role="img"
      aria-label="Chart stage preview showing difficulty switcher, Play Along mode, four arrow lanes, and export actions"
      data-walkthrough-target="stage"
      data-walkthrough-stage-preview="true"
      className="w-full max-w-2xl mx-auto select-none"
    >
      <div className="sc-instrument rounded-2xl p-3 sm:p-4 border border-white/[0.12] bg-[#0C1019]/95 space-y-3">
        {/* Preview banner + Player controls strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-white/[0.07]">
          <div className="inline-flex items-center gap-2">
            <span className="px-2 py-0.5 rounded-full border border-white/[0.1] bg-white/[0.05] text-xs sc-mono font-medium text-[#CBD5E1]">
              Preview · appears after Generate
            </span>
          </div>
          <div className="flex items-center gap-2 text-xs" aria-hidden="true">
            <div className="hidden sm:inline-flex items-center gap-1 rounded-lg bg-[#06080C] p-0.5 border border-white/[0.08] text-xs">
              {(["Beginner", "Easy", "Medium", "Hard", "Challenge"] as const).map(
                (diff) => (
                  <span
                    key={diff}
                    className={`px-2 py-0.5 rounded-md border ${
                      diff === "Hard"
                        ? "bg-[#FF3B5C]/15 border-[#FF3B5C]/35 text-[#FF6B84] font-semibold"
                        : "border-transparent text-[#94A3B8] font-medium"
                    }`}
                  >
                    {diff}
                  </span>
                ),
              )}
            </div>
            <div className="inline-flex items-center rounded-lg bg-[#06080C] p-0.5 border border-white/[0.08] text-xs">
              <span className="px-2 py-0.5 rounded-md text-[#94A3B8]">Watch</span>
              <span className="px-2 py-0.5 rounded-md bg-[#1E293B] text-[#F8FAFC] font-semibold">
                Play Along
              </span>
            </div>
          </div>
        </div>

        {/* Visual 4-lane arrow highway preview */}
        <div
          aria-hidden="true"
          className="relative rounded-xl border border-white/[0.08] bg-[#06080C] px-4 py-3 overflow-hidden"
        >
          <div className="flex items-center justify-between text-xs sc-mono text-[#94A3B8] mb-2">
            <span>128 BPM · Lv 8</span>
            <span className="text-[#34D399]">Play Along ready</span>
          </div>

          <div className="relative mx-auto max-w-[300px] h-[180px] grid grid-cols-4 gap-2">
            {/* Subtle horizontal beat guide lines */}
            <div className="pointer-events-none absolute inset-x-0 top-[24%] border-t border-white/[0.05]" />
            <div className="pointer-events-none absolute inset-x-0 top-[48%] border-t border-white/[0.05]" />
            <div className="pointer-events-none absolute inset-x-0 top-[72%] border-t border-white/[0.05]" />

            {lanes.map((lane) => (
              <div
                key={lane.key}
                className="relative rounded-lg bg-white/[0.02] border border-white/[0.05] flex flex-col items-center py-1.5"
              >
                {/* Receptor arrow at top */}
                <div className="w-8 h-8 rounded-lg border border-white/[0.18] bg-white/[0.03] flex items-center justify-center text-[#94A3B8] shrink-0">
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    style={{ transform: `rotate(${lane.rotate}deg)` }}
                  >
                    <path d="M12 5v14" />
                    <path d="m19 12-7 7-7-7" />
                  </svg>
                </div>

                {/* Dedicated middle note track so arrows never overlap receptors or keycaps */}
                <div className="relative flex-1 w-full my-1 overflow-hidden">
                  {lane.notes.map((note, idx) => (
                    <div
                      key={idx}
                      className="absolute left-1/2 -translate-x-1/2 flex flex-col items-center"
                      style={{ top: `${note.topPct}%` }}
                    >
                      {note.holdHeightPct && (
                        <div
                          className="absolute top-3 w-3 rounded-b-md opacity-40"
                          style={{
                            height: `${note.holdHeightPct}px`,
                            background: `linear-gradient(180deg, ${lane.color}, transparent)`,
                          }}
                        />
                      )}
                      <div
                        className="relative w-7 h-7 rounded-lg flex items-center justify-center shadow-lg"
                        style={{
                          backgroundColor: `${lane.color}26`,
                          border: `1.5px solid ${lane.color}`,
                          color: lane.color,
                        }}
                      >
                        <svg
                          width="15"
                          height="15"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth="2.6"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          style={{ transform: `rotate(${lane.rotate}deg)` }}
                        >
                          <path d="M12 5v14" />
                          <path d="m19 12-7 7-7-7" />
                        </svg>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Bottom keycap hint */}
                <div className="px-2 py-0.5 rounded bg-[#0C1019] border border-white/[0.12] text-xs sc-mono font-semibold text-[#CBD5E1] shrink-0">
                  {lane.key}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom unified chart stats & export dock preview */}
        <div
          aria-hidden="true"
          className="rounded-xl bg-[#06080C] border border-white/[0.08] px-3 py-2.5 flex flex-wrap items-center justify-between gap-2.5"
        >
          <div className="inline-flex items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-[#FF3B5C]" />
              <span className="font-semibold text-[#FF6B84]">Hard</span>
              <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                Lv 8
              </span>
            </span>
            <span className="px-2 py-0.5 rounded-md border border-[#10B981]/30 bg-[#10B981]/10 text-xs sc-mono text-[#34D399] inline-flex items-center gap-1">
              <svg
                width="11"
                height="11"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <polyline points="20 6 9 17 4 12" />
              </svg>
              <span>0 errors</span>
            </span>
          </div>

          <div className="flex items-center gap-2 text-xs font-medium">
            <span className="px-2.5 py-1 rounded-lg border border-white/[0.1] bg-[#0C1019] text-[#CBD5E1]">
              Edit Info
            </span>
            <span className="px-2.5 py-1 rounded-lg border border-white/[0.12] bg-[#131927] text-[#E2E8F0]">
              .ZIP
            </span>
            <span className="px-3 py-1 rounded-lg border border-[#38BDF8]/65 bg-[#38BDF8]/12 text-[#F8FAFC] font-semibold">
              Save…
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
