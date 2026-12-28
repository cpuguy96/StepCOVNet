import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { KeepAwake } from "@capacitor-community/keep-awake";
import type { DifficultyName } from "@chart/SmParser";
import { BottomNav } from "./components/BottomNav";
import { GenerateScreen, type GeneratePhase } from "./screens/GenerateScreen";
import { LibraryScreen } from "./screens/LibraryScreen";
import { PlayAlongScreen } from "./screens/PlayAlongScreen";
import { SettingsScreen } from "./screens/SettingsScreen";
import type { GameResultsSummary } from "./types/chartBridge";
import type {
  AppSettings,
  LibrarySong,
  PendingJobRecord,
  PersonalBest,
  TabId,
} from "./types/song";
import { pickAndValidateAudio, type PickedAudioFile } from "./services/audioPick";
import { createMobileJob } from "./services/cloudApi";
import { exportSongAsSmZip, isShareCanceledError } from "./services/exportSm";
import { libraryStore, loadStarterLibrarySongs } from "./services/libraryStore";
import {
  pendingJobStore,
  resumePendingJob,
  subscribeAppResume,
} from "./services/pendingJobStore";
import { DEFAULT_SETTINGS, settingsStore } from "./services/settingsStore";

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("library");
  const [songs, setSongs] = useState<LibrarySong[]>([]);
  const [personalBests, setPersonalBests] = useState<Record<string, PersonalBest>>({});
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [storageBytes, setStorageBytes] = useState<number>(0);
  const [loadingLibrary, setLoadingLibrary] = useState<boolean>(true);
  const [activePlaySong, setActivePlaySong] = useState<LibrarySong | null>(null);
  const [exportingSongId, setExportingSongId] = useState<string | null>(null);
  const [clearingCache, setClearingCache] = useState<boolean>(false);

  // Generation state
  const [genPhase, setGenPhase] = useState<GeneratePhase>("idle");
  const [selectedAudio, setSelectedAudio] = useState<PickedAudioFile | null>(null);
  const [genElapsedSec, setGenElapsedSec] = useState<number>(0);
  const [genStatusHint, setGenStatusHint] = useState<string>(
    "Usually 15-30s (up to ~1 min if waking up the cloud GPU).",
  );
  const [genError, setGenError] = useState<string | null>(null);
  const [pendingJob, setPendingJob] = useState<PendingJobRecord | null>(null);

  const [toast, setToast] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const resumingRef = useRef<boolean>(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      toastTimerRef.current = null;
      setToast(null);
    }, 3200);
  }, []);

  const refreshLibrary = useCallback(async () => {
    try {
      const [starters, userMetas, bests, bytes] = await Promise.all([
        loadStarterLibrarySongs().catch(() => [] as LibrarySong[]),
        libraryStore.listUserSongsMeta(),
        libraryStore.getAllPersonalBests(),
        libraryStore.getStorageUsageBytes(),
      ]);
      const loadedUserSongs = (
        await Promise.all(userMetas.map((m) => libraryStore.loadUserSongForPlay(m)))
      ).filter((s): s is LibrarySong => s !== null);
      setSongs([...loadedUserSongs, ...starters]);
      setPersonalBests(bests);
      setStorageBytes(bytes);
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  // Initial load
  useEffect(() => {
    void refreshLibrary();
    void settingsStore.load().then(setSettings);
    void pendingJobStore.load().then(setPendingJob);
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, [refreshLibrary]);

  // Elapsed timer while generating
  useEffect(() => {
    if (genPhase !== "uploading" && genPhase !== "generating") {
      setGenElapsedSec(0);
      return;
    }
    const started = Date.now();
    setGenElapsedSec(0);
    if (Capacitor.isNativePlatform()) {
      void KeepAwake.keepAwake().catch(() => undefined);
    }
    const id = window.setInterval(() => {
      const sec = Math.max(0, Math.floor((Date.now() - started) / 1000));
      setGenElapsedSec(sec);
      if (sec >= 25) {
        setGenStatusHint("Finishing 4-panel chart generation on cloud GPU...");
      }
    }, 1000);
    return () => {
      window.clearInterval(id);
      if (Capacitor.isNativePlatform()) {
        void KeepAwake.allowSleep().catch(() => undefined);
      }
    };
  }, [genPhase]);

  const runResume = useCallback(
    async (record: PendingJobRecord) => {
      if (resumingRef.current) return;
      resumingRef.current = true;
      setGenPhase("generating");
      setGenError(null);
      setGenStatusHint("Checking your chart job status...");
      try {
        const savedMeta = await resumePendingJob(record);
        setPendingJob(null);
        setSelectedAudio(null);
        await refreshLibrary();
        const playable = await libraryStore.loadUserSongForPlay(savedMeta);
        showToast(`Saved "${savedMeta.title}" offline.`);
        setActiveTab("library");
        if (playable) {
          setActivePlaySong(playable);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Could not resume chart job.";
        setGenError(msg);
        const stillPending = await pendingJobStore.load();
        setPendingJob(stillPending);
      } finally {
        resumingRef.current = false;
        setGenPhase("idle");
      }
    },
    [refreshLibrary, showToast],
  );

  // Auto-resume active pending job when user switches back to the app
  useEffect(() => {
    return subscribeAppResume(() => {
      if (resumingRef.current) return;
      void pendingJobStore.load().then((rec) => {
        if (rec) {
          setPendingJob(rec);
          void runResume(rec);
        }
      });
    });
  }, [runResume]);

  const handlePickAudio = useCallback(async () => {
    setGenError(null);
    setGenPhase("picking");
    try {
      const picked = await pickAndValidateAudio();
      if (picked) {
        setSelectedAudio(picked);
      }
    } catch (err) {
      setGenError(err instanceof Error ? err.message : "Could not read audio file.");
    } finally {
      setGenPhase("idle");
    }
  }, []);

  const handleStartGenerate = useCallback(async () => {
    if (!selectedAudio || resumingRef.current) return;
    setGenError(null);
    setGenPhase("uploading");
    setGenStatusHint("Verifying and uploading your audio...");
    const stagingKey = `staging-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    let localAudioPath: string | null = null;
    try {
      const audioBytes = new Uint8Array(await selectedAudio.blob.arrayBuffer());
      localAudioPath = await libraryStore.savePendingAudio(
        stagingKey,
        audioBytes,
        selectedAudio.ext,
      );

      const { job_id: jobId } = await createMobileJob({
        audioBlob: selectedAudio.blob,
        filename: selectedAudio.filename,
        title: selectedAudio.title,
        mimeType: selectedAudio.mimeType,
      });

      const record: PendingJobRecord = {
        jobId,
        localAudioPath,
        audioFilename: selectedAudio.filename,
        audioMimeType: selectedAudio.mimeType,
        audioSizeBytes: selectedAudio.sizeBytes,
        title: selectedAudio.title,
        createdAt: Date.now(),
      };
      await pendingJobStore.save(record);
      setPendingJob(record);

      await runResume(record);
    } catch (err) {
      if (localAudioPath) {
        await libraryStore.deletePendingAudio(localAudioPath).catch(() => undefined);
      }
      setGenError(
        err instanceof Error ? err.message : "Could not start chart generation.",
      );
      setGenPhase("idle");
    }
  }, [runResume, selectedAudio]);

  const handleDiscardPending = useCallback(async () => {
    if (!pendingJob) return;
    await libraryStore.deletePendingAudio(pendingJob.localAudioPath);
    await pendingJobStore.clear();
    setPendingJob(null);
    setGenError(null);
  }, [pendingJob]);

  const handleExportSong = useCallback(
    async (song: LibrarySong) => {
      setExportingSongId(song.id);
      try {
        const zipName = await exportSongAsSmZip(song);
        if (zipName) {
          showToast(`Exported ${zipName}`);
        }
      } catch (err) {
        if (!isShareCanceledError(err)) {
          showToast(err instanceof Error ? err.message : "Export failed.");
        }
      } finally {
        setExportingSongId(null);
      }
    },
    [showToast],
  );

  const handleDeleteSong = useCallback(
    async (song: LibrarySong) => {
      await libraryStore.deleteUserSong(song.id);
      if (activePlaySong?.id === song.id) {
        setActivePlaySong(null);
      }
      await refreshLibrary();
      showToast(`Deleted "${song.title}".`);
    },
    [activePlaySong?.id, refreshLibrary, showToast],
  );

  const handleChangeOffset = useCallback(async (nextOffsetMs: number) => {
    const saved = await settingsStore.setAudioOffsetMs(nextOffsetMs);
    setSettings(saved);
  }, []);

  const handleApplySuggestedOffset = useCallback(
    (nextOffsetMs: number) => {
      void handleChangeOffset(nextOffsetMs);
      showToast(`Audio offset updated to ${nextOffsetMs > 0 ? `+${nextOffsetMs}` : nextOffsetMs} ms.`);
    },
    [handleChangeOffset, showToast],
  );

  const handleToggleHaptics = useCallback(async (enabled: boolean) => {
    const saved = await settingsStore.setHapticsEnabled(enabled);
    setSettings(saved);
  }, []);

  const handleClearCache = useCallback(async () => {
    setClearingCache(true);
    try {
      await libraryStore.clearCache();
      showToast("Temporary export cache cleared.");
    } finally {
      setClearingCache(false);
    }
  }, [showToast]);

  const handleRecordResult = useCallback(
    (
      songId: string,
      summary: GameResultsSummary,
      meta: { difficulty: DifficultyName; speed: number },
    ) => {
      void libraryStore
        .recordPersonalBest({
          songId,
          difficulty: meta.difficulty,
          accuracyPct: summary.accuracyPct,
          grade: summary.grade,
          maxCombo: summary.maxCombo,
        })
        .then(async ({ updated }) => {
          const all = await libraryStore.getAllPersonalBests();
          setPersonalBests(all);
          if (updated) {
            showToast(`New personal best: ${summary.grade} (${summary.accuracyPct.toFixed(1)}%)`);
          }
        });
    },
    [showToast],
  );

  const trackOptions = useMemo(
    () => songs.map((s) => ({ id: s.id, title: s.title, bpm: s.bpm })),
    [songs],
  );

  const userSongCount = useMemo(
    () => songs.filter((s) => !s.isStarter).length,
    [songs],
  );

  return (
    <div className="h-[100dvh] w-full flex flex-col sc-stage-bg text-[#F8FAFC] overflow-hidden">
      <main className="flex-1 min-h-0 sc-scroll">
        {activeTab === "library" && (
          <LibraryScreen
            songs={songs}
            personalBests={personalBests}
            loading={loadingLibrary}
            exportingSongId={exportingSongId}
            onPlaySong={setActivePlaySong}
            onExportSong={(s) => void handleExportSong(s)}
            onDeleteSong={(s) => void handleDeleteSong(s)}
            onGoToGenerate={() => setActiveTab("generate")}
          />
        )}
        {activeTab === "generate" && (
          <GenerateScreen
            phase={genPhase}
            selectedAudio={selectedAudio}
            elapsedSec={genElapsedSec}
            statusHint={genStatusHint}
            errorMsg={genError}
            pendingJob={pendingJob}
            onPickAudio={() => void handlePickAudio()}
            onStartGenerate={() => void handleStartGenerate()}
            onClearSelected={() => {
              setSelectedAudio(null);
              setGenError(null);
            }}
            onResumePending={() => {
              if (pendingJob) void runResume(pendingJob);
            }}
            onDiscardPending={() => void handleDiscardPending()}
          />
        )}
        {activeTab === "settings" && (
          <SettingsScreen
            settings={settings}
            storageBytes={storageBytes}
            userSongCount={userSongCount}
            clearingCache={clearingCache}
            onChangeOffset={(val) => void handleChangeOffset(val)}
            onToggleHaptics={(enabled) => void handleToggleHaptics(enabled)}
            onClearCache={() => void handleClearCache()}
          />
        )}
      </main>

      <BottomNav
        activeTab={activeTab}
        hasPendingJob={Boolean(pendingJob)}
        onSelectTab={setActiveTab}
      />

      {activePlaySong && (
        <PlayAlongScreen
          song={activePlaySong}
          tracks={trackOptions}
          audioOffsetMs={settings.audioOffsetMs}
          hapticsEnabled={settings.hapticsEnabled}
          onSelectTrack={(trackId) => {
            const next = songs.find((s) => s.id === trackId);
            if (next) setActivePlaySong(next);
          }}
          onApplySuggestedOffset={handleApplySuggestedOffset}
          onRecordResult={handleRecordResult}
          onStatusToast={showToast}
          onExit={() => setActivePlaySong(null)}
        />
      )}

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-20 left-1/2 -translate-x-1/2 z-[60] max-w-[calc(100vw-2rem)] px-4 py-2.5 rounded-xl bg-[#0E1525]/95 border border-[#38BDF8]/40 text-[13px] font-medium text-[#F8FAFC] shadow-2xl text-center pointer-events-none"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
