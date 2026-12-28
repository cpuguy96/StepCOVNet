import { useCallback, useEffect } from "react";
import { App } from "@capacitor/app";
import { Capacitor } from "@capacitor/core";
import { ScreenOrientation } from "@capacitor/screen-orientation";
import { KeepAwake } from "@capacitor-community/keep-awake";
import type { DifficultyName } from "@chart/SmParser";
import {
  BridgedChartPreviewer,
  type GameResultsSummary,
} from "../types/chartBridge";
import { exportSongAsSmZip, isShareCanceledError } from "../services/exportSm";
import { triggerTapHaptic } from "../services/haptics";
import type { LibrarySong } from "../types/song";

export interface PlayAlongScreenProps {
  song: LibrarySong;
  tracks: ReadonlyArray<{ id: string; title: string; bpm: number }>;
  audioOffsetMs: number;
  hapticsEnabled: boolean;
  onSelectTrack: (trackId: string) => void;
  onApplySuggestedOffset: (nextOffsetMs: number) => void;
  onRecordResult: (
    songId: string,
    summary: GameResultsSummary,
    meta: { difficulty: DifficultyName; speed: number },
  ) => void;
  onStatusToast: (msg: string) => void;
  onExit: () => void;
}

export function PlayAlongScreen({
  song,
  tracks,
  audioOffsetMs,
  hapticsEnabled,
  onSelectTrack,
  onApplySuggestedOffset,
  onRecordResult,
  onStatusToast,
  onExit,
}: PlayAlongScreenProps) {
  // Lock orientation to portrait & keep screen awake during active Play Along
  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return;
    void ScreenOrientation.lock({ orientation: "portrait" }).catch(() => undefined);
    void KeepAwake.keepAwake().catch(() => undefined);
    return () => {
      void KeepAwake.allowSleep().catch(() => undefined);
      void ScreenOrientation.unlock().catch(() => undefined);
    };
  }, []);

  // Intercept Android hardware Back button to return cleanly to Library
  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return;
    let removed = false;
    let removeFn: (() => Promise<void>) | null = null;
    void App.addListener("backButton", () => {
      if (!removed) onExit();
    }).then((handle) => {
      if (removed) {
        void handle.remove();
      } else {
        removeFn = () => handle.remove();
      }
    });
    return () => {
      removed = true;
      if (removeFn) void removeFn();
    };
  }, [onExit]);

  const handleTapHaptic = useCallback(() => {
    void triggerTapHaptic(hapticsEnabled);
  }, [hapticsEnabled]);

  const handleFinishResult = useCallback(
    (
      summary: GameResultsSummary,
      meta: { difficulty: DifficultyName; speed: number },
    ) => {
      onRecordResult(song.id, summary, meta);
    },
    [onRecordResult, song.id],
  );

  const handleExportZip = useCallback(async () => {
    try {
      const zipName = await exportSongAsSmZip(song);
      if (zipName) {
        onStatusToast(`Exported ${zipName}`);
      }
    } catch (err) {
      if (!isShareCanceledError(err)) {
        onStatusToast(err instanceof Error ? err.message : "Export failed.");
      }
    }
  }, [onStatusToast, song]);

  return (
    <div className="fixed inset-0 z-50 bg-[#06080C] flex flex-col">
      <BridgedChartPreviewer
        chartId={song.id}
        title={song.title}
        smText={song.smText}
        audioUrl={song.audioUrl}
        audioFilename={song.audioFilename}
        bannerUrl={song.bannerUrl}
        backgroundUrl={song.backgroundUrl}
        jacketFilename={song.jacketFilename}
        defaultDifficulty="Hard"
        initialPlayMode="play"
        playMode="play"
        audioOffsetMs={audioOffsetMs}
        onApplySuggestedOffset={onApplySuggestedOffset}
        onTapHaptic={handleTapHaptic}
        onFinishResult={handleFinishResult}
        onExitPlayAlong={onExit}
        onExportZip={handleExportZip}
        onStatusToast={onStatusToast}
        tracks={tracks}
        activeTrackId={song.id}
        onSelectTrack={onSelectTrack}
        hideDesktopExport={false}
      />
    </div>
  );
}
