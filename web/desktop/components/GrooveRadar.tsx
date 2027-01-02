import { useId } from "react";
import type { DifficultyName } from "../../src/components/chart/SmParser";
import type { DifficultySummary, GrooveRadarData } from "../types";
import { Tooltip } from "./Tooltip";

export const RADAR_AXES: ReadonlyArray<{
  key: keyof GrooveRadarData;
  label: string;
}> = [
  { key: "stream", label: "Stream" },
  { key: "voltage", label: "Voltage" },
  { key: "air", label: "Air" },
  { key: "freeze", label: "Freeze" },
  { key: "chaos", label: "Chaos" },
];

export const DIFF_ACCENT: Record<DifficultyName, string> = {
  Beginner: "#38BDF8",
  Easy: "#10B981",
  Medium: "#F59E0B",
  Hard: "#FF3B5C",
  Challenge: "#A855F7",
};

/** High-contrast tonal text colors (>= 6.0:1 on #06080C / #0C1019). */
export const DIFF_TEXT_ACCENT: Record<DifficultyName, string> = {
  Beginner: "#7DD3FC",
  Easy: "#34D399",
  Medium: "#FBBF24",
  Hard: "#FF6B84",
  Challenge: "#C084FC",
};

export interface RadarPoint {
  x: number;
  y: number;
}

export function clampRadarValue(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

export function buildRadarVertex(
  index: number,
  total: number,
  cx: number,
  cy: number,
  radius: number,
): RadarPoint {
  const angle = -Math.PI / 2 + (index * 2 * Math.PI) / total;
  return {
    x: Math.round((cx + Math.cos(angle) * radius) * 100) / 100,
    y: Math.round((cy + Math.sin(angle) * radius) * 100) / 100,
  };
}

export function buildRadarPolygonPoints(
  radar: GrooveRadarData,
  cx: number,
  cy: number,
  radius: number,
): string {
  return RADAR_AXES.map((axis, idx) => {
    const val = Math.max(0.06, clampRadarValue(radar[axis.key]));
    const pt = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius * val);
    return `${pt.x},${pt.y}`;
  }).join(" ");
}

export interface GrooveRadarProps {
  difficulty: DifficultySummary | undefined;
  playabilityErrors?: number;
  embedded?: boolean;
  /** Compact vertical layout for Desktop Studio 2-pane left sidebar (`Chart` tab). */
  sidebar?: boolean;
}

export function GrooveRadar({
  difficulty,
  playabilityErrors,
  embedded = false,
  sidebar = false,
}: GrooveRadarProps) {
  const headingId = useId();
  const cx = 125;
  const cy = 104;
  const radius = 64;
  const color = difficulty ? DIFF_ACCENT[difficulty.name] : "#38BDF8";
  const textColor = difficulty ? DIFF_TEXT_ACCENT[difficulty.name] : "#7DD3FC";
  const errorCount = difficulty?.validity_errors ?? playabilityErrors;
  const radar: GrooveRadarData = difficulty?.radar ?? {
    stream: 0,
    voltage: 0,
    air: 0,
    freeze: 0,
    chaos: 0,
  };

  const outerPoints = RADAR_AXES.map((_, idx) => {
    const pt = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius);
    return `${pt.x},${pt.y}`;
  }).join(" ");

  const twoThirdsPoints = RADAR_AXES.map((_, idx) => {
    const pt = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius * (2 / 3));
    return `${pt.x},${pt.y}`;
  }).join(" ");

  const oneThirdPoints = RADAR_AXES.map((_, idx) => {
    const pt = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius / 3);
    return `${pt.x},${pt.y}`;
  }).join(" ");

  const dataPoints = buildRadarPolygonPoints(radar, cx, cy, radius);
  const radarSummary = RADAR_AXES.map(
    (axis) =>
      `${axis.label} ${Math.round(clampRadarValue(radar[axis.key]) * 100)}%`,
  ).join(", ");

  const holdsCount = difficulty?.holds ?? 0;
  const rollsCount = difficulty?.rolls ?? 0;

  const stats: ReadonlyArray<{
    label: string;
    value: string;
    unit?: string;
    tooltip: string;
  }> = [
    {
      label: "Steps",
      value: String(difficulty?.steps ?? 0),
      tooltip: "Total step rows in this difficulty (taps, jumps, holds, and rolls).",
    },
    {
      label: "Jumps",
      value: String(difficulty?.jumps ?? 0),
      tooltip: "Simultaneous multi-arrow steps (jumps and hands).",
    },
    {
      label: "Holds & Rolls",
      value: String(holdsCount + rollsCount),
      tooltip: `Sustained holds (${holdsCount}) and rapid-tap rolls (${rollsCount}).`,
    },
    {
      label: "Peak Speed",
      value: (
        typeof difficulty?.peak_nps === "number" &&
        Number.isFinite(difficulty.peak_nps)
          ? difficulty.peak_nps
          : 0
      ).toFixed(1),
      unit: "steps/s",
      tooltip: "Fastest burst density in steps per second across any 4-second window.",
    },
  ];

  const radarSvg = (
    <Tooltip
      side="top"
      label="Groove Radar"
      content="Chart profile: Stream (density), Voltage (peak bursts), Air (jumps), Freeze (holds & rolls), and Chaos (off-beat rhythms)."
      className={
        sidebar
          ? "inline-flex self-center shrink-0"
          : "inline-flex self-center sm:self-auto shrink-0"
      }
    >
      <svg
        viewBox="0 0 250 204"
        width={sidebar ? "196" : "186"}
        height={sidebar ? "160" : "156"}
        role="img"
        aria-label={
          difficulty
            ? `${difficulty.name} groove radar: ${radarSummary}`
            : `Groove radar: ${radarSummary}`
        }
        className="shrink-0"
      >
        <polygon
          points={outerPoints}
          fill="rgba(255,255,255,0.025)"
          stroke="rgba(255,255,255,0.13)"
          strokeWidth="1"
        />
        <polygon
          points={twoThirdsPoints}
          fill="none"
          stroke="rgba(255,255,255,0.08)"
          strokeWidth="1"
        />
        <polygon
          points={oneThirdPoints}
          fill="none"
          stroke="rgba(255,255,255,0.06)"
          strokeWidth="1"
        />
        {RADAR_AXES.map((axis, idx) => {
          const outer = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius);
          const lbl = buildRadarVertex(
            idx,
            RADAR_AXES.length,
            cx,
            cy,
            radius + 26,
          );
          return (
            <g key={axis.key}>
              <line
                x1={cx}
                y1={cy}
                x2={outer.x}
                y2={outer.y}
                stroke="rgba(255,255,255,0.08)"
                strokeWidth="1"
              />
              <text
                x={lbl.x}
                y={lbl.y + 4}
                textAnchor="middle"
                fill="#94A3B8"
                fontSize="12.5"
                fontFamily="Geist, sans-serif"
                fontWeight="500"
              >
                {axis.label}
              </text>
            </g>
          );
        })}
        <polygon
          points={dataPoints}
          fill={`${color}34`}
          stroke={color}
          strokeWidth="2.2"
          strokeLinejoin="round"
        />
      </svg>
    </Tooltip>
  );

  const errorBadge =
    errorCount !== undefined ? (
      <Tooltip
        side="top"
        content={
          errorCount === 0
            ? "Chart validity check passed: no overlapping holds, taps during holds, or unclosed hold tails."
            : `${errorCount} hold/tail validity ${errorCount === 1 ? "issue" : "issues"} detected (overlapping holds, taps during holds, or unclosed hold tails).`
        }
      >
        <span
          className={
            errorCount === 0
              ? "px-2 py-0.5 rounded-md border border-[#10B981]/35 bg-[#10B981]/10 text-xs sc-mono text-[#34D399] font-medium shrink-0 tabular-nums whitespace-nowrap inline-flex items-center gap-1"
              : "px-2 py-0.5 rounded-md border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 text-xs sc-mono text-[#FF8FA3] font-medium shrink-0 tabular-nums whitespace-nowrap inline-flex items-center gap-1"
          }
        >
          {errorCount === 0 && (
            <svg
              width="11"
              height="11"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.6"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
              className="shrink-0"
            >
              <polyline points="20 6 9 17 4 12" />
            </svg>
          )}
          <span>
            {sidebar
              ? errorCount === 0
                ? "0 errors"
                : `${errorCount} ${errorCount === 1 ? "error" : "errors"}`
              : `${errorCount} ${errorCount === 1 ? "playability error" : "playability errors"}`}
          </span>
        </span>
      </Tooltip>
    ) : null;

  if (sidebar) {
    return (
      <section aria-labelledby={headingId} className="space-y-3 min-w-0 flex flex-col">
        <div className="flex items-center justify-between gap-2">
          <h3 id={headingId} className="text-xs font-medium text-[#94A3B8]">
            Groove Radar
          </h3>
          {errorBadge}
        </div>

        <div className="flex justify-center py-0.5">{radarSvg}</div>

        <div className="rounded-xl border border-white/[0.08] bg-[#06080C]/85 overflow-hidden grid grid-cols-2">
          {stats.map((item, idx) => (
            <Tooltip
              key={item.label}
              side="top"
              content={item.tooltip}
              className={`block min-w-0 ${idx % 2 === 0 ? "border-r border-white/[0.06]" : ""} ${idx < 2 ? "border-b border-white/[0.06]" : ""}`}
            >
              <div className="px-3 py-2.5 min-w-0">
                <div className="text-xs text-[#94A3B8] leading-snug whitespace-nowrap">
                  {item.label}
                </div>
                <div className="mt-0.5 flex items-baseline gap-1 whitespace-nowrap">
                  <span className="text-sm sc-mono font-semibold text-[#F8FAFC] tabular-nums leading-tight">
                    {item.value}
                  </span>
                  {item.unit && (
                    <span className="text-xs sc-mono text-[#94A3B8] font-normal">
                      {item.unit}
                    </span>
                  )}
                </div>
              </div>
            </Tooltip>
          ))}
        </div>
      </section>
    );
  }

  return (
    <div
      className={
        embedded
          ? "flex-1 min-w-0 flex flex-col sm:flex-row sm:items-center gap-4 sm:gap-5"
          : "rounded-2xl bg-[#0C1019] border border-white/[0.08] p-4 flex flex-col sm:flex-row sm:items-center gap-4 sm:gap-5 min-w-0"
      }
    >
      {radarSvg}

      <div className="flex-1 min-w-0 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-2">
            <span
              className="text-base font-semibold tracking-tight"
              style={{ color: textColor }}
            >
              {difficulty ? difficulty.name : "Chart"}
            </span>
            {difficulty && (
              <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] text-xs sc-mono text-[#F8FAFC] tabular-nums">
                Lv {difficulty.meter}
              </span>
            )}
          </div>
          {errorBadge}
        </div>

        <div className="grid grid-cols-2 gap-2.5">
          {stats.map((item) => (
            <Tooltip
              key={item.label}
              side="top"
              content={item.tooltip}
              className="block min-w-0"
            >
              <div className="rounded-xl bg-[#06080C]/85 border border-white/[0.07] hover:border-white/[0.14] px-3 py-2 min-w-0 transition">
                <div className="text-xs text-[#94A3B8] leading-snug whitespace-nowrap">
                  {item.label}
                </div>
                <div className="mt-0.5 flex items-baseline gap-1 whitespace-nowrap">
                  <span className="text-base sc-mono font-semibold text-[#F8FAFC] tabular-nums leading-tight">
                    {item.value}
                  </span>
                  {item.unit && (
                    <span className="text-xs sc-mono text-[#94A3B8] font-normal">
                      {item.unit}
                    </span>
                  )}
                </div>
              </div>
            </Tooltip>
          ))}
        </div>
      </div>
    </div>
  );
}
