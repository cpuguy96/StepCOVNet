import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { KeepAwake } from "@capacitor-community/keep-awake";
import {
  computeLeadInSec,
  type FinishResultMeta,
} from "@chart/chartConstants";
import type { GameSummary } from "@chart/GameEngine";
import { parseSm } from "@chart/SmParser";
import { BottomNav } from "./components/BottomNav";
import { GenerateScreen, type GeneratePhase } from "./screens/GenerateScreen";
import { LibraryScreen } from "./screens/LibraryScreen";
import { PlayAlongScreen } from "./screens/PlayAlongScreen";
import { SettingsScreen } from "./screens/SettingsScreen";
import { SongPrepSheet } from "./screens/SongPrepSheet";
import type {
  AppSettings,
  LibrarySong,
  PendingJobRecord,
  PersonalBest,
  PlayLaunchConfig,
  ScrollDirection,
  TabId,
} from "./types/song";
import { pickAndValidateAudio, type PickedAudioFile } from "./services/audioPick";
import { createMobileJob } from "./services/cloudApi";
import { exportSongAsSmZip, isShareCanceledError } from "./services/exportSm";
import {
  libraryStore,
  loadStarterLibrarySongs,
  personalBestKey,
} from "./services/libraryStore";
import {
  pendingJobStore,
  resumePendingJob,
  subscribeAppResume,
} from "./services/pendingJobStore";
import { DEFAULT_SETTINGS, settingsStore } from "./services/settingsStore";

interface ActivePlaySession {
  song: LibrarySong;
  config: PlayLaunchConfig;
  launchId: number;
}

export default function App() {
  const isNative = Capacitor.isNativePlatform();
  const [activeTab, setActiveTab] = useState<TabId>("library");
  const [songs, setSongs] = useState<LibrarySong[]>([]);
  const [personalBests, setPersonalBests] = useState<Record<string, PersonalBest>>({});
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [storageBytes, setStorageBytes] = useState<number>(0);
  const [loadingLibrary, setLoadingLibrary] = useState<boolean>(true);
  const [prepSong, setPrepSong] = useState<LibrarySong | null>(null);
  const [activePlay, setActivePlay] = useState<ActivePlaySession | null>(null);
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
  const sharedAudioRef = useRef<HTMLAudioElement | null>(null);
  const audioUnlockTokenRef = useRef<number>(0);
  const launchCounterRef = useRef<number>(0);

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
      if (sharedAudioRef.current) {
        sharedAudioRef.current.pause();
        sharedAudioRef.current.src = "";
        sharedAudioRef.current = null;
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
    if (isNative) {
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
      if (isNative) {
        void KeepAwake.allowSleep().catch(() => undefined);
      }
    };
  }, [genPhase, isNative]);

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
          setActivePlay(null);
          setPrepSong(playable);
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
      if (prepSong?.id === song.id) {
        setPrepSong(null);
      }
      if (activePlay?.song.id === song.id) {
        setActivePlay(null);
      }
      await refreshLibrary();
      showToast(`Deleted "${song.title}".`);
    },
    [activePlay?.song.id, prepSong?.id, refreshLibrary, showToast],
  );

  const handleChangeOffset = useCallback(async (nextOffsetMs: number) => {
    const saved = await settingsStore.setAudioOffsetMs(nextOffsetMs);
    setSettings(saved);
  }, []);

  const handleApplySuggestedOffset = useCallback(
    (nextOffsetMs: number) => {
      void handleChangeOffset(nextOffsetMs);
      showToast(
        `Audio offset updated to ${nextOffsetMs > 0 ? `+${nextOffsetMs}` : nextOffsetMs} ms.`,
      );
    },
    [handleChangeOffset, showToast],
  );

  const handleToggleHaptics = useCallback(async (enabled: boolean) => {
    const saved = await settingsStore.setHapticsEnabled(enabled);
    setSettings(saved);
  }, []);

  const handleChangeScrollDirection = useCallback(
    async (direction: ScrollDirection) => {
      const saved = await settingsStore.setScrollDirection(direction);
      setSettings(saved);
    },
    [],
  );

  const handleChangeScrollSpeed = useCallback(async (speed: number) => {
    const saved = await settingsStore.setScrollSpeed(speed);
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

  const handleLaunchPlay = useCallback(
    (song: LibrarySong, config: PlayLaunchConfig) => {
      // Prime & unlock HTMLAudioElement synchronously inside the PLAY tap gesture
      if (typeof Audio !== "undefined") {
        const audio = sharedAudioRef.current ?? new Audio();
        sharedAudioRef.current = audio;
        audio.setAttribute("playsinline", "true");
        audio.preload = "auto";
        if (audio.dataset.scSrc !== song.audioUrl) {
          audio.src = song.audioUrl;
          audio.dataset.scSrc = song.audioUrl;
        }
        try {
          audio.currentTime = 0;
        } catch {
          // ignore seek before metadata ready
        }
        const parsed = song.smText ? parseSm(song.smText) : null;
        const chart =
          parsed?.charts.find((c) => c.difficulty === config.difficulty) ??
          parsed?.charts[parsed.charts.length - 1];
        const leadIn = computeLeadInSec(chart);
        const token = String(++audioUnlockTokenRef.current);
        audio.dataset.scUnlockToken = token;
        if (leadIn <= 0.02) {
          audio.dataset.scUnlockState = "playing";
          audio.muted = false;
          void audio.play().catch(() => {
            if (audio.dataset.scUnlockToken === token) {
              delete audio.dataset.scUnlockState;
            }
          });
        } else {
          // Grant gesture activation on the element while staying silent during lead-in.
          // PlayAlongScreen coordinates via scUnlockState so it never unmutes prematurely.
          audio.dataset.scUnlockState = "priming";
          audio.muted = true;
          void audio
            .play()
            .then(() => {
              if (
                audio.dataset.scUnlockToken === token &&
                audio.dataset.scUnlockState === "priming"
              ) {
                audio.pause();
                try {
                  audio.currentTime = 0;
                } catch {
                  // ignore
                }
                audio.muted = false;
                delete audio.dataset.scUnlockState;
              }
            })
            .catch(() => {
              if (audio.dataset.scUnlockToken === token) {
                audio.muted = false;
                delete audio.dataset.scUnlockState;
              }
            });
        }
      }
      launchCounterRef.current += 1;
      setPrepSong(null);
      setActivePlay({
        song,
        config,
        launchId: launchCounterRef.current,
      });
    },
    [],
  );

  const handleRecordResult = useCallback(
    (songId: string, summary: GameSummary, meta: FinishResultMeta) => {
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
            showToast(
              `New personal best: ${summary.grade} (${summary.accuracyPct.toFixed(1)}%)`,
            );
          }
        });
    },
    [showToast],
  );

  const userSongCount = useMemo(
    () => songs.filter((s) => !s.isStarter).length,
    [songs],
  );

  const appShell = (
    <div
      className={`${
        isNative ? "w-full h-[100dvh]" : "sc-phone-shell"
      } relative flex flex-col sc-stage-bg text-[#F8FAFC] overflow-hidden`}
    >
      <main className="flex-1 min-h-0 sc-scroll">
        {activeTab === "library" && (
          <LibraryScreen
            songs={songs}
            personalBests={personalBests}
            loading={loadingLibrary}
            exportingSongId={exportingSongId}
            onPlaySong={setPrepSong}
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
            onChangeScrollDirection={(dir) => void handleChangeScrollDirection(dir)}
            onChangeScrollSpeed={(speed) => void handleChangeScrollSpeed(speed)}
            onClearCache={() => void handleClearCache()}
          />
        )}
      </main>

      <BottomNav
        activeTab={activeTab}
        hasPendingJob={Boolean(pendingJob)}
        onSelectTab={setActiveTab}
      />

      {prepSong && !activePlay && (
        <SongPrepSheet
          song={prepSong}
          personalBests={personalBests}
          defaultScrollSpeed={settings.scrollSpeed}
          defaultScrollDirection={settings.scrollDirection}
          onChangeScrollSpeed={(speed) => void handleChangeScrollSpeed(speed)}
          onChangeScrollDirection={(dir) => void handleChangeScrollDirection(dir)}
          onBack={() => setPrepSong(null)}
          onPlay={handleLaunchPlay}
        />
      )}

      {activePlay && (
        <PlayAlongScreen
          key={activePlay.launchId}
          song={activePlay.song}
          difficulty={activePlay.config.difficulty}
          scrollSpeed={activePlay.config.scrollSpeed}
          scrollDirection={activePlay.config.scrollDirection}
          autoplay={activePlay.config.autoplay}
          audioOffsetMs={settings.audioOffsetMs}
          hapticsEnabled={settings.hapticsEnabled}
          currentBest={
            personalBests[
              personalBestKey(activePlay.song.id, activePlay.config.difficulty)
            ] ?? null
          }
          preUnlockedAudio={sharedAudioRef.current}
          onChangeAudioOffset={(val) => void handleChangeOffset(val)}
          onChangeScrollSpeed={(speed) => void handleChangeScrollSpeed(speed)}
          onApplySuggestedOffset={handleApplySuggestedOffset}
          onRecordResult={handleRecordResult}
          onStatusToast={showToast}
          onOpenSongSetup={() => {
            const song = activePlay.song;
            setActivePlay(null);
            setPrepSong(song);
          }}
          onExit={() => setActivePlay(null)}
        />
      )}

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="absolute bottom-20 left-1/2 -translate-x-1/2 z-[60] max-w-[calc(100%-2rem)] px-4 py-2.5 rounded-xl bg-[#0E1525]/95 border border-[#38BDF8]/40 text-[13px] font-medium text-[#F8FAFC] shadow-2xl text-center pointer-events-none"
        >
          {toast}
        </div>
      )}
    </div>
  );

  if (isNative) {
    return appShell;
  }

  return <div className="sc-preview-backdrop">{appShell}</div>;
}
