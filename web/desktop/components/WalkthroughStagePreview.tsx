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
      color: "#F43F5E",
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
      data-walkthrough-target="stage"
      data-walkthrough-stage-preview="true"
      className="w-full max-w-2xl mx-auto select-none"
    >
      <div className="sc-instrument rounded-2xl p-3 sm:p-4 border border-[#38BDF8]/30 bg-[#0C1019]/95 space-y-3">
        {/* Preview banner + Player controls strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-white/[0.07]">
          <div className="inline-flex items-center gap-2">
            <span className="px-2 py-0.5 rounded-full border border-[#38BDF8]/40 bg-[#38BDF8]/12 text-[11px] sc-mono font-semibold text-[#7DD3FC]">
              Preview · appears after Generate
            </span>
          </div>
          <div className="flex items-center gap-2 text-xs" aria-hidden="true">
            <div className="hidden sm:inline-flex items-center gap-1 rounded-lg bg-[#06080C] p-0.5 border border-white/[0.08] text-[11px]">
              {(["Beginner", "Easy", "Medium", "Hard", "Challenge"] as const).map(
                (diff) => (
                  <span
                    key={diff}
                    className={`px-2 py-0.5 rounded-md font-medium ${
                      diff === "Hard"
                        ? "bg-[#2563EB] text-white"
                        : "text-[#94A3B8]"
                    }`}
                  >
                    {diff}
                  </span>
                ),
              )}
            </div>
            <div className="inline-flex items-center rounded-lg bg-[#06080C] p-0.5 border border-white/[0.08] text-[11px]">
              <span className="px-2 py-0.5 rounded-md text-[#94A3B8]">Watch</span>
              <span className="px-2 py-0.5 rounded-md bg-[#2563EB] text-white font-semibold">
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
          <div className="flex items-center justify-between text-[11px] sc-mono text-[#94A3B8] mb-2">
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
                <div className="px-2 py-0.5 rounded bg-[#0C1019] border border-white/[0.12] text-[10px] sc-mono font-semibold text-[#CBD5E1] shrink-0">
                  {lane.key}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Bottom polish & export bar preview */}
        <div
          aria-hidden="true"
          className="rounded-xl bg-[#06080C] border border-white/[0.08] px-3 py-2.5 flex flex-wrap items-center justify-between gap-2.5"
        >
          <div className="inline-flex items-center gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">Sync</span>
            <div className="inline-flex items-center rounded-lg border border-white/[0.1] bg-[#0C1019] text-xs sc-mono">
              <span className="px-2 py-1 text-[#CBD5E1]">-5</span>
              <span className="px-2 py-1 text-[#38BDF8] font-semibold border-x border-white/[0.08]">
                +0 ms
              </span>
              <span className="px-2 py-1 text-[#CBD5E1]">+5</span>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs font-medium">
            <span className="px-2.5 py-1 rounded-lg border border-white/[0.1] bg-[#131927] text-[#CBD5E1]">
              Edit Info
            </span>
            <span className="px-2.5 py-1 rounded-lg border border-white/[0.1] bg-[#131927] text-[#CBD5E1]">
              .ZIP
            </span>
            <span className="px-3 py-1 rounded-lg bg-[#2563EB] text-white font-semibold">
              Save…
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
