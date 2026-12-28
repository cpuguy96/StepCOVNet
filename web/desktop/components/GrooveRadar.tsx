import type { DifficultyName } from "../../src/components/chart/SmParser";
import type { DifficultySummary, GrooveRadarData } from "../types";

export const RADAR_AXES: ReadonlyArray<{
  key: keyof GrooveRadarData;
  label: string;
}> = [
  { key: "stream", label: "Stream" },
  { key: "voltage", label: "Volt" },
  { key: "air", label: "Air" },
  { key: "freeze", label: "Freeze" },
  { key: "chaos", label: "Chaos" },
];

export const DIFF_ACCENT: Record<DifficultyName, string> = {
  Beginner: "#38BDF8",
  Easy: "#22C55E",
  Medium: "#F59E0B",
  Hard: "#FF3B5C",
  Challenge: "#A855F7",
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
  playabilityErrors: number;
  embedded?: boolean;
}

export function GrooveRadar({
  difficulty,
  playabilityErrors,
  embedded = false,
}: GrooveRadarProps) {
  const cx = 100;
  const cy = 94;
  const radius = 56;
  const color = difficulty ? DIFF_ACCENT[difficulty.name] : "#38BDF8";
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

  const midPoints = RADAR_AXES.map((_, idx) => {
    const pt = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius * 0.5);
    return `${pt.x},${pt.y}`;
  }).join(" ");

  const dataPoints = buildRadarPolygonPoints(radar, cx, cy, radius);

  const stats: ReadonlyArray<{ label: string; value: string }> = [
    { label: "Steps", value: String(difficulty?.steps ?? 0) },
    { label: "Jumps", value: String(difficulty?.jumps ?? 0) },
    {
      label: "Holds",
      value: String((difficulty?.holds ?? 0) + (difficulty?.rolls ?? 0)),
    },
    { label: "Peak", value: `${(difficulty?.peak_nps ?? 0).toFixed(1)}/s` },
  ];

  return (
    <div
      className={
        embedded
          ? "flex-1 min-w-0 flex items-center gap-4"
          : "rounded-2xl bg-[#0C1019] border border-white/[0.08] p-4 flex items-center gap-4 min-w-0"
      }
    >
      <svg
        viewBox="0 0 200 184"
        width="126"
        height="116"
        role="img"
        aria-label={
          difficulty ? `${difficulty.name} groove radar` : "Groove radar"
        }
        className="shrink-0"
      >
        <polygon
          points={outerPoints}
          fill="rgba(255,255,255,0.025)"
          stroke="rgba(255,255,255,0.12)"
          strokeWidth="1"
        />
        <polygon
          points={midPoints}
          fill="none"
          stroke="rgba(255,255,255,0.07)"
          strokeWidth="1"
        />
        {RADAR_AXES.map((axis, idx) => {
          const outer = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius);
          const lbl = buildRadarVertex(idx, RADAR_AXES.length, cx, cy, radius + 20);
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
                fontSize="12"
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
          fill={`${color}30`}
          stroke={color}
          strokeWidth="2"
          strokeLinejoin="round"
        />
      </svg>

      <div className="flex-1 min-w-0 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-semibold truncate" style={{ color }}>
            {difficulty ? `${difficulty.name} ${difficulty.meter}` : "Chart"}
          </span>
          <span
            className={
              playabilityErrors === 0
                ? "px-2 py-0.5 rounded-md border border-[#10B981]/35 bg-[#10B981]/10 text-[11px] sc-mono text-[#34D399] font-medium shrink-0 tabular-nums"
                : "px-2 py-0.5 rounded-md border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 text-[11px] sc-mono text-[#FF5C77] font-medium shrink-0 tabular-nums"
            }
          >
            {playabilityErrors} {playabilityErrors === 1 ? "error" : "errors"}
          </span>
        </div>

        <div className="grid grid-cols-4 gap-2">
          {stats.map((item) => (
            <div
              key={item.label}
              className="rounded-lg bg-[#06080C]/80 border border-white/[0.06] px-2.5 py-1.5 min-w-0"
            >
              <div className="text-[11px] text-[#94A3B8] truncate">
                {item.label}
              </div>
              <div className="text-xs sc-mono font-semibold text-[#F8FAFC] tabular-nums truncate">
                {item.value}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
