import type { ComponentType } from "react";
import ChartPreviewer, {
  type ChartPreviewerProps,
  type StudioPlayMode,
} from "@chart/ChartPreviewer";
import type { GameSummary } from "@chart/GameEngine";
import type { DifficultyName } from "@chart/SmParser";

export type GameResultsSummary = GameSummary;

/**
 * Optional props added to shared ChartPreviewer by chart-hooks.
 * Typing them here lets mobile compile cleanly before and after chart-hooks merges.
 */
export interface ChartHookBridgeProps {
  audioOffsetMs?: number;
  onApplySuggestedOffset?: (nextOffsetMs: number) => void;
  onTapHaptic?: () => void;
  onFinishResult?: (
    summary: GameResultsSummary,
    meta: { difficulty: DifficultyName; speed: number },
  ) => void;
  initialPlayMode?: StudioPlayMode;
  onExitPlayAlong?: () => void;
  onExportZip?: () => Promise<void> | void;
}

export type MobileChartPreviewerProps = Omit<
  ChartPreviewerProps,
  keyof ChartHookBridgeProps
> &
  ChartHookBridgeProps;

export const BridgedChartPreviewer: ComponentType<MobileChartPreviewerProps> =
  ChartPreviewer;
