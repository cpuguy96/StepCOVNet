import { PIPELINE_STAGES, WAVE_BARS } from "./benchmarkData";

export function StageVisual({ activeIdx }: { activeIdx: number }) {
  const stage = PIPELINE_STAGES[activeIdx] ?? PIPELINE_STAGES[0];
  return (
    <div
      id="pipeline-stage-panel"
      role="tabpanel"
      aria-labelledby={`pipeline-stage-tab-${activeIdx}`}
      className="rounded-xl bg-[#06080E] border border-white/[0.08] p-4 sm:p-5 overflow-hidden"
    >
      <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
        {/* Bespoke darkroom signal-chain SVG showing how one musical bar becomes 4-panel steps */}
        <div className="md:col-span-7">
          <svg
            viewBox="0 0 460 176"
            className="w-full h-auto block"
            role="img"
            aria-label="Visual schematic showing audio waveform transforming into beat grid and 4-panel dance arrows"
          >
            <rect
              x="0"
              y="0"
              width="460"
              height="176"
              rx="10"
              fill="#070A11"
            />

            {[46, 102, 158, 214, 270].map((x, i) => (
              <g key={x}>
                <line
                  x1={x}
                  y1="14"
                  x2={x}
                  y2="162"
                  stroke={
                    activeIdx === 2
                      ? "rgba(56, 189, 248, 0.45)"
                      : "rgba(148, 163, 184, 0.14)"
                  }
                  strokeWidth={i % 2 === 0 ? 1.25 : 0.9}
                  strokeDasharray={i % 2 === 0 ? undefined : "3 3"}
                />
                <text
                  x={x}
                  y="12"
                  textAnchor="middle"
                  fill={activeIdx === 2 ? "#38BDF8" : "#94A3B8"}
                  fontSize="8"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {`B${i + 1}`}
                </text>
              </g>
            ))}

            {/* Stage 01: Raw audio waveform */}
            <g opacity={activeIdx === 0 ? 1 : 0.72}>
              <text
                x="10"
                y="34"
                fill={activeIdx === 0 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                AUDIO
              </text>
              {WAVE_BARS.map((h, i) => {
                const bx = 46 + i * 8.4;
                const bh = h * 0.42;
                const isPeak = h >= 50;
                return (
                  <rect
                    key={i}
                    x={bx}
                    y={46 - bh / 2}
                    width="4"
                    height={bh}
                    rx="2"
                    fill={
                      activeIdx === 0 && isPeak
                        ? "#38BDF8"
                        : activeIdx === 0
                          ? "#CBD5E1"
                          : "#475569"
                    }
                  />
                );
              })}
            </g>

            {/* Stage 02: Separated drum attacks + melodic contour */}
            <g opacity={activeIdx === 1 ? 1 : 0.72}>
              <text
                x="10"
                y="90"
                fill={activeIdx === 1 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                MUSIC
              </text>
              <path
                d="M 46 96 C 72 78, 88 106, 114 84 C 138 68, 162 104, 188 86 C 212 72, 238 98, 270 80"
                fill="none"
                stroke={activeIdx === 1 ? "#38BDF8" : "#475569"}
                strokeWidth={activeIdx === 1 ? 2.2 : 1.4}
                strokeLinecap="round"
              />
              {[46, 102, 158, 186, 214, 270].map((cx) => (
                <circle
                  key={cx}
                  cx={cx}
                  cy="96"
                  r={activeIdx === 1 ? 3.5 : 2.5}
                  fill={activeIdx === 1 ? "#38BDF8" : "#94A3B8"}
                />
              ))}
            </g>

            {/* Stage 03: Beat-aligned step triggers & hold span */}
            <g opacity={activeIdx === 2 ? 1 : 0.72}>
              <text
                x="10"
                y="142"
                fill={activeIdx === 2 ? "#F8FAFC" : "#94A3B8"}
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                fontWeight="600"
              >
                STEPS
              </text>
              <rect
                x="214"
                y="134"
                width="56"
                height="8"
                rx="4"
                fill={
                  activeIdx === 2
                    ? "rgba(16, 185, 129, 0.35)"
                    : "rgba(16, 185, 129, 0.16)"
                }
                stroke="#10B981"
                strokeWidth="1.2"
              />
              {[
                { x: 46, color: "#38BDF8" },
                { x: 102, color: "#38BDF8" },
                { x: 158, color: "#38BDF8" },
                { x: 186, color: "#CBD5E1" },
                { x: 214, color: "#10B981" },
              ].map((pt) => (
                <circle
                  key={pt.x}
                  cx={pt.x}
                  cy="138"
                  r={activeIdx === 2 ? 5.2 : 4}
                  fill={pt.color}
                  stroke="#06080E"
                  strokeWidth="1.5"
                />
              ))}
            </g>

            <path
              d="M 288 88 L 314 88 M 308 82 L 314 88 L 308 94"
              fill="none"
              stroke={activeIdx === 3 ? "#38BDF8" : "#475569"}
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            />

            {/* Stage 04: 4-Panel Dance Chart Preview with L/R foot alternation */}
            <g opacity={activeIdx === 3 ? 1 : 0.72}>
              <rect
                x="324"
                y="14"
                width="124"
                height="148"
                rx="8"
                fill="#0B0F18"
                stroke={
                  activeIdx === 3
                    ? "rgba(56, 189, 248, 0.55)"
                    : "rgba(255, 255, 255, 0.1)"
                }
                strokeWidth="1.25"
              />
              {[355, 386, 417].map((lx) => (
                <line
                  key={lx}
                  x1={lx}
                  y1="16"
                  x2={lx}
                  y2="160"
                  stroke="rgba(148, 163, 184, 0.1)"
                  strokeWidth="1"
                />
              ))}
              {[
                { cx: 339.5, rot: 180 },
                { cx: 370.5, rot: 90 },
                { cx: 401.5, rot: -90 },
                { cx: 432.5, rot: 0 },
              ].map((r) => (
                <g
                  key={r.cx}
                  transform={`translate(${r.cx}, 32) rotate(${r.rot})`}
                >
                  <path
                    d="M 7 0 L 0 -6.5 L -2 -4.5 L 1.5 -1.8 L -6.5 -1.8 L -6.5 1.8 L 1.5 1.8 L -2 4.5 L 0 6.5 Z"
                    fill="none"
                    stroke="#475569"
                    strokeWidth="1.3"
                  />
                </g>
              ))}
              <rect
                x="427"
                y="128"
                width="11"
                height="26"
                rx="4"
                fill="rgba(16, 185, 129, 0.3)"
                stroke="#10B981"
                strokeWidth="1.2"
              />
              {[
                {
                  cx: 339.5,
                  cy: 62,
                  rot: 180,
                  color: "#FF3B5C",
                  foot: "L",
                  labelDy: 14,
                },
                {
                  cx: 401.5,
                  cy: 84,
                  rot: -90,
                  color: "#FF3B5C",
                  foot: "R",
                  labelDy: 14,
                },
                {
                  cx: 370.5,
                  cy: 104,
                  rot: 90,
                  color: "#38BDF8",
                  foot: "L",
                  labelDy: 14,
                },
                {
                  cx: 432.5,
                  cy: 124,
                  rot: 0,
                  color: "#FF3B5C",
                  foot: "R",
                  labelDy: -11,
                },
              ].map((n) => (
                <g key={`${n.cx}-${n.cy}`}>
                  <g transform={`translate(${n.cx}, ${n.cy}) rotate(${n.rot})`}>
                    <path
                      d="M 7 0 L 0 -6.5 L -2 -4.5 L 1.5 -1.8 L -6.5 -1.8 L -6.5 1.8 L 1.5 1.8 L -2 4.5 L 0 6.5 Z"
                      fill={n.color}
                      stroke="#06080E"
                      strokeWidth="1.2"
                    />
                  </g>
                  <text
                    x={n.cx}
                    y={n.cy + n.labelDy}
                    textAnchor="middle"
                    fill={activeIdx === 3 ? "#E2E8F0" : "#94A3B8"}
                    fontSize="7.5"
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight="700"
                  >
                    {n.foot}
                  </text>
                </g>
              ))}
            </g>
          </svg>
        </div>

        {/* Active stage plain-English caption */}
        <div className="md:col-span-5 space-y-2.5 md:pl-2">
          <div className="flex items-center gap-2 sc-mono text-xs">
            <span className="text-[#38BDF8] font-semibold">
              Stage {stage.num}
            </span>
            <span className="text-[#475569]" aria-hidden="true">
              /
            </span>
            <span className="text-[#94A3B8]">04</span>
          </div>
          <h3 className="sc-display text-lg font-bold tracking-[-0.02em] text-[#F8FAFC]">
            {stage.title}
          </h3>
          <p className="text-sm text-[#CBD5E1] leading-relaxed">
            {stage.summary}
          </p>
          <p className="text-sm text-[#94A3B8] leading-relaxed">
            {stage.detail}
          </p>
        </div>
      </div>
    </div>
  );
}
