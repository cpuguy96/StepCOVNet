import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { KeepAwake } from "@capacitor-community/keep-awake";
import { type DifficultyName } from "@chart/SmParser";
import {
  configurePlaybackAudioSession,
  type FinishResultMeta,
} from "@chart/chartConstants";
import type { GameSummary } from "@chart/GameEngine";
import { BottomNav } from "./components/BottomNav";
import {
  ChunkErrorBoundary,
  OverlayLoadingFallback,
  TabLoadingFallback,
  createRetryableLazy,
} from "./components/ChunkErrorBoundary";
import type { GeneratePhase } from "./screens/GenerateScreen";
import { LibraryScreen } from "./screens/LibraryScreen";
import type { SongEditPatch } from "./screens/SongEditSheet";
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
import {
  isFilePickerCanceledError,
  pickAndValidateAudio,
  type PickedAudioFile,
  type PickedCoverImage,
} from "./services/audioPick";
import {
  BACK_PRIORITY,
  installBackNavigationRoot,
  useBackHandler,
} from "./services/backNavigation";
import { createMobileJob } from "./services/cloudApi";
import { exportSongAsSmZip, isShareCanceledError } from "./services/exportSm";
import { toFriendlyMobileError } from "./services/userError";
import {
  libraryStore,
  loadStarterLibrarySongs,
  personalBestKey,
  resolveJacketExt,
} from "./services/libraryStore";
import {
  pendingJobStore,
  resumePendingJob,
  subscribeAppResume,
} from "./services/pendingJobStore";
import { DEFAULT_SETTINGS, settingsStore } from "./services/settingsStore";

const lazyGenerateScreen = createRetryableLazy(() =>
  import("./screens/GenerateScreen").then((m) => ({
    default: m.GenerateScreen,
  })),
);
const lazyPlayAlongScreen = createRetryableLazy(() =>
  import("./screens/PlayAlongScreen").then((m) => ({
    default: m.PlayAlongScreen,
  })),
);
const lazySettingsScreen = createRetryableLazy(() =>
  import("./screens/SettingsScreen").then((m) => ({
    default: m.SettingsScreen,
  })),
);
const lazySongEditSheet = createRetryableLazy(() =>
  import("./screens/SongEditSheet").then((m) => ({
    default: m.SongEditSheet,
  })),
);
const lazyAudioSyncModal = createRetryableLazy(() =>
  import("./components/AudioSyncModal").then((m) => ({
    default: m.AudioSyncModal,
  })),
);

const GenerateScreenComp = lazyGenerateScreen.Component;
const PlayAlongScreenComp = lazyPlayAlongScreen.Component;
const SettingsScreenComp = lazySettingsScreen.Component;
const SongEditSheetComp = lazySongEditSheet.Component;
const AudioSyncModalComp = lazyAudioSyncModal.Component;

interface ActivePlaySession {
  song: LibrarySong;
  config: PlayLaunchConfig;
  launchId: number;
}

function revokeCoverPreview(url: string | undefined): void {
  if (
    url &&
    url.startsWith("blob:") &&
    typeof URL !== "undefined" &&
    URL.revokeObjectURL
  ) {
    URL.revokeObjectURL(url);
  }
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
  const [prepInitialDifficulty, setPrepInitialDifficulty] =
    useState<DifficultyName | undefined>(undefined);
  const [editSong, setEditSong] = useState<LibrarySong | null>(null);
  const [savingEdit, setSavingEdit] = useState<boolean>(false);
  const [activePlay, setActivePlay] = useState<ActivePlaySession | null>(null);
  const [audioSyncOpen, setAudioSyncOpen] = useState<boolean>(false);
  const [exportingSongId, setExportingSongId] = useState<string | null>(null);
  const [clearingCache, setClearingCache] = useState<boolean>(false);

  // Generation state
  const [genPhase, setGenPhase] = useState<GeneratePhase>("idle");
  const [selectedAudio, setSelectedAudio] = useState<PickedAudioFile | null>(null);
  const [customTitle, setCustomTitle] = useState<string>("");
  const [customArtist, setCustomArtist] = useState<string>("");
  const [customCover, setCustomCover] = useState<PickedCoverImage | null>(null);
  const [genElapsedSec, setGenElapsedSec] = useState<number>(0);
  const [genStatusHint, setGenStatusHint] = useState<string>(
    "Usually takes under a minute.",
  );
  const [genError, setGenError] = useState<string | null>(null);
  const [pendingJob, setPendingJob] = useState<PendingJobRecord | null>(null);

  const [toast, setToast] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const resumingRef = useRef<boolean>(false);
  const sharedAudioRef = useRef<HTMLAudioElement | null>(null);
  const audioUnlockSeqRef = useRef<number>(0);
  const launchCounterRef = useRef<number>(0);
  const customCoverUrlRef = useRef<string | undefined>(undefined);

  useEffect(() => {
    const prev = customCoverUrlRef.current;
    customCoverUrlRef.current = customCover?.previewUrl;
    if (prev && prev !== customCover?.previewUrl) {
      revokeCoverPreview(prev);
    }
  }, [customCover]);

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

  const refreshLibrary = useCallback(async (): Promise<LibrarySong[]> => {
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
      const nextSongs = [...loadedUserSongs, ...starters];
      setSongs(nextSongs);
      setPersonalBests(bests);
      setStorageBytes(bytes);
      return nextSongs;
    } finally {
      setLoadingLibrary(false);
    }
  }, []);

  // Single permanent native Android back-gesture + Escape key coordinator
  useEffect(() => installBackNavigationRoot(), []);

  // Warm lazy PlayAlongScreen & SongEditSheet chunks while on SongPrepSheet so taps open cleanly
  useEffect(() => {
    if (prepSong) {
      void lazyPlayAlongScreen.load().catch(() => {});
      void lazySongEditSheet.load().catch(() => {});
    }
  }, [prepSong]);

  // Warm AudioSyncModal chunk when visiting Settings so Calibrate opens cleanly
  useEffect(() => {
    if (activeTab === "settings") {
      void lazyAudioSyncModal.load().catch(() => {});
    }
  }, [activeTab]);

  // Android Material 3 bottom-nav rule: swiping back on non-home tabs returns to Library
  useBackHandler(
    BACK_PRIORITY.ROOT_TAB,
    () => {
      setActiveTab("library");
      return true;
    },
    activeTab !== "library",
  );

  // Initial load
  useEffect(() => {
    void refreshLibrary();
    void settingsStore.load().then(setSettings);
    void pendingJobStore.load().then(setPendingJob);
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      revokeCoverPreview(customCoverUrlRef.current);
      customCoverUrlRef.current = undefined;
      if (sharedAudioRef.current) {
        sharedAudioRef.current.pause();
        sharedAudioRef.current.src = "";
        sharedAudioRef.current = null;
      }
    };
  }, [refreshLibrary]);

  // Elapsed timer while generating
  const isGeneratingBusy =
    genPhase === "uploading" ||
    genPhase === "generating" ||
    genPhase === "saving";
  useEffect(() => {
    if (!isGeneratingBusy) {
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
    }, 1000);
    return () => {
      window.clearInterval(id);
      if (isNative) {
        void KeepAwake.allowSleep().catch(() => undefined);
      }
    };
  }, [isGeneratingBusy, isNative]);

  const runResume = useCallback(
    async (record: PendingJobRecord) => {
      if (resumingRef.current) return;
      resumingRef.current = true;
      setGenPhase("generating");
      setGenError(null);
      setGenStatusHint("Usually takes under a minute.");
      try {
        const savedMeta = await resumePendingJob(record, {
          onSaving: () => {
            setGenPhase("saving");
            setGenStatusHint("Saving to your library…");
          },
        });
        setPendingJob(null);
        setSelectedAudio(null);
        setCustomTitle("");
        setCustomArtist("");
        setCustomCover(null);
        await refreshLibrary();
        const playable = await libraryStore.loadUserSongForPlay(savedMeta);
        showToast(`Saved "${savedMeta.title}" offline.`);
        setActiveTab("library");
        if (playable) {
          setActivePlay(null);
          setEditSong(null);
          setAudioSyncOpen(false);
          setPrepInitialDifficulty(undefined);
          setPrepSong(playable);
        }
      } catch (err) {
        setGenError(
          toFriendlyMobileError(
            err,
            "Could not finish making your chart. Please try again.",
          ),
        );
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
        setCustomTitle(picked.title);
        setCustomArtist("");
        setCustomCover(null);
      }
    } catch (err) {
      if (!isFilePickerCanceledError(err)) {
        setGenError(
          toFriendlyMobileError(
            err,
            "Could not read that audio file. Please choose another song.",
          ),
        );
      }
    } finally {
      setGenPhase("idle");
    }
  }, []);

  const handleStartGenerate = useCallback(async () => {
    if (!selectedAudio || resumingRef.current) return;
    const effectiveTitle = customTitle.trim() || selectedAudio.title;
    const effectiveArtist = customArtist.trim();
    setGenError(null);
    setGenPhase("uploading");
    setGenStatusHint("Uploading your song…");
    const stagingKey = `staging-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    let localAudioPath: string | null = null;
    let customJacketPath: string | null = null;
    try {
      const audioBytes = new Uint8Array(await selectedAudio.blob.arrayBuffer());
      localAudioPath = await libraryStore.savePendingAudio(
        stagingKey,
        audioBytes,
        selectedAudio.ext,
      );

      if (customCover && customCover.bytes.byteLength > 0) {
        const jacketExt = resolveJacketExt(customCover.filename).replace(/^\./, "");
        customJacketPath = await libraryStore.savePendingAudio(
          `${stagingKey}-jacket`,
          customCover.bytes,
          jacketExt,
        );
      }

      const { job_id: jobId } = await createMobileJob({
        audioBlob: selectedAudio.blob,
        filename: selectedAudio.filename,
        title: effectiveTitle,
        mimeType: selectedAudio.mimeType,
      });

      const record: PendingJobRecord = {
        jobId,
        localAudioPath,
        audioFilename: selectedAudio.filename,
        audioMimeType: selectedAudio.mimeType,
        audioSizeBytes: selectedAudio.sizeBytes,
        title: effectiveTitle,
        ...(effectiveArtist ? { artist: effectiveArtist } : {}),
        ...(customJacketPath && customCover
          ? { customJacketPath, customJacketFilename: customCover.filename }
          : {}),
        createdAt: Date.now(),
      };
      await pendingJobStore.save(record);
      setPendingJob(record);

      await runResume(record);
    } catch (err) {
      if (localAudioPath) {
        await libraryStore.deletePendingAudio(localAudioPath).catch(() => undefined);
      }
      if (customJacketPath) {
        await libraryStore.deletePendingAudio(customJacketPath).catch(() => undefined);
      }
      setGenError(
        toFriendlyMobileError(
          err,
          "Could not start making your chart. Please try again.",
        ),
      );
      setGenPhase("idle");
    }
  }, [customArtist, customCover, customTitle, runResume, selectedAudio]);

  const handleDiscardPending = useCallback(async () => {
    if (!pendingJob) return;
    try {
      await libraryStore.deletePendingAudio(pendingJob.localAudioPath);
      if (pendingJob.customJacketPath) {
        await libraryStore
          .deletePendingAudio(pendingJob.customJacketPath)
          .catch(() => undefined);
      }
      await pendingJobStore.clear();
      setPendingJob(null);
      setGenError(null);
    } catch (err) {
      showToast(
        toFriendlyMobileError(
          err,
          "Could not discard pending job. Please try again.",
        ),
      );
    }
  }, [pendingJob, showToast]);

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
          showToast(
            toFriendlyMobileError(
              err,
              "Could not export this song. Please try again.",
            ),
          );
        }
      } finally {
        setExportingSongId(null);
      }
    },
    [showToast],
  );

  const handleSaveSongEdit = useCallback(
    async (song: LibrarySong, patch: SongEditPatch) => {
      setSavingEdit(true);
      try {
        const updated = await libraryStore.updateUserSong(song.id, patch);
        if (!updated) {
          showToast("Could not find song to update.");
          return;
        }
        const refreshedSongs = await refreshLibrary();
        const refreshedMatch =
          refreshedSongs.find((s) => s.id === song.id) ?? null;
        if (prepSong?.id === song.id && refreshedMatch) {
          setPrepSong(refreshedMatch);
        }
        setEditSong(null);
        showToast(`Updated "${updated.title}".`);
      } catch (err) {
        showToast(toFriendlyMobileError(err, "Could not save changes. Please try again."));
      } finally {
        setSavingEdit(false);
      }
    },
    [prepSong?.id, refreshLibrary, showToast],
  );

  const handleResetScores = useCallback(
    async (song: LibrarySong) => {
      try {
        await libraryStore.clearPersonalBestsForSong(song.id);
        const nextBests = await libraryStore.getAllPersonalBests();
        setPersonalBests(nextBests);
        showToast(`Reset scores for "${song.title}".`);
      } catch (err) {
        showToast(
          toFriendlyMobileError(err, "Could not reset scores. Please try again."),
        );
      }
    },
    [showToast],
  );

  const handleDeleteSong = useCallback(
    async (song: LibrarySong) => {
      try {
        await libraryStore.deleteUserSong(song.id);
        if (prepSong?.id === song.id) {
          setPrepSong(null);
          setPrepInitialDifficulty(undefined);
        }
        if (editSong?.id === song.id) {
          setEditSong(null);
        }
        if (activePlay?.song.id === song.id) {
          setActivePlay(null);
        }
        await refreshLibrary();
        showToast(`Deleted "${song.title}".`);
      } catch (err) {
        showToast(
          toFriendlyMobileError(err, "Could not delete song. Please try again."),
        );
      }
    },
    [activePlay?.song.id, editSong?.id, prepSong?.id, refreshLibrary, showToast],
  );

  const handleChangeOffset = useCallback(async (nextOffsetMs: number) => {
    const saved = await settingsStore.setAudioOffsetMs(nextOffsetMs);
    setSettings(saved);
  }, []);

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
      const nextBytes = await libraryStore.getStorageUsageBytes().catch(() => null);
      if (nextBytes !== null) {
        setStorageBytes(nextBytes);
      }
      showToast("Cache cleared.");
    } catch (err) {
      showToast(
        toFriendlyMobileError(err, "Could not clear cache. Please try again."),
      );
    } finally {
      setClearingCache(false);
    }
  }, [showToast]);

  const handleLaunchPlay = useCallback(
    (song: LibrarySong, config: PlayLaunchConfig) => {
      // Configure iOS/Safari playback audio session & prime HTMLAudioElement inside the Play gesture
      configurePlaybackAudioSession();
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
        const unlockSeq = String(++audioUnlockSeqRef.current);
        audio.dataset.scUnlockSeq = unlockSeq;
        // PlayAlongScreen always starts with a Get ready 3-2-1 prep countdown, so grant
        // gesture activation silently here and start audible playback cleanly at t = 0.
        audio.dataset.scUnlockState = "priming";
        audio.muted = true;
        void audio
          .play()
          .then(() => {
            if (
              audio.dataset.scUnlockSeq === unlockSeq &&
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
            if (audio.dataset.scUnlockSeq === unlockSeq) {
              audio.muted = false;
              delete audio.dataset.scUnlockState;
            }
          });
      }
      launchCounterRef.current += 1;
      setPrepSong(null);
      setPrepInitialDifficulty(undefined);
      setEditSong(null);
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

  const hasBlockingOverlay = Boolean(
    activePlay || prepSong || editSong || audioSyncOpen,
  );
  const prepOccluded = Boolean(editSong || audioSyncOpen);

  const appShell = (
    <div
      className={`${
        isNative ? "w-full h-[100dvh]" : "sc-phone-shell"
      } relative flex flex-col sc-stage-bg text-[#F8FAFC] overflow-hidden`}
    >
      <div className="shrink-0 sc-safe-top-bar" aria-hidden="true" />
      <div
        aria-hidden={hasBlockingOverlay ? "true" : undefined}
        inert={hasBlockingOverlay}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
      <main className="flex-1 min-h-0 sc-scroll">
        {activeTab === "library" && (
          <LibraryScreen
            songs={songs}
            personalBests={personalBests}
            loading={loadingLibrary}
            onPlaySong={(song) => {
              setPrepInitialDifficulty(undefined);
              setPrepSong(song);
            }}
            onEditSong={setEditSong}
            onGoToGenerate={() => setActiveTab("generate")}
          />
        )}
        <ChunkErrorBoundary
          resetKey={activeTab}
          backPriority={BACK_PRIORITY.ROOT_TAB}
          dismissLabel="Back to library"
          onRetry={() => {
            if (activeTab === "generate") lazyGenerateScreen.reset();
            if (activeTab === "settings") lazySettingsScreen.reset();
          }}
          onDismiss={() => setActiveTab("library")}
        >
          <Suspense fallback={<TabLoadingFallback />}>
            {activeTab === "generate" && (
              <GenerateScreenComp
                phase={genPhase}
                selectedAudio={selectedAudio}
                customTitle={customTitle}
                customArtist={customArtist}
                customCover={customCover}
                elapsedSec={genElapsedSec}
                statusHint={genStatusHint}
                errorMsg={genError}
                pendingJob={pendingJob}
                onChangeTitle={setCustomTitle}
                onChangeArtist={setCustomArtist}
                onChangeCover={setCustomCover}
                onPickAudio={() => void handlePickAudio()}
                onStartGenerate={() => void handleStartGenerate()}
                onClearSelected={() => {
                  setSelectedAudio(null);
                  setCustomTitle("");
                  setCustomArtist("");
                  setCustomCover(null);
                  setGenError(null);
                }}
                onResumePending={() => {
                  if (pendingJob) void runResume(pendingJob);
                }}
                onDiscardPending={() => void handleDiscardPending()}
              />
            )}
            {activeTab === "settings" && (
              <SettingsScreenComp
                settings={settings}
                storageBytes={storageBytes}
                userSongCount={userSongCount}
                clearingCache={clearingCache}
                onChangeOffset={(val) => void handleChangeOffset(val)}
                onToggleHaptics={(enabled) => void handleToggleHaptics(enabled)}
                onChangeScrollDirection={(dir) => void handleChangeScrollDirection(dir)}
                onChangeScrollSpeed={(speed) => void handleChangeScrollSpeed(speed)}
                onClearCache={() => void handleClearCache()}
                onOpenAudioSync={() => setAudioSyncOpen(true)}
              />
            )}
          </Suspense>
        </ChunkErrorBoundary>
      </main>

      <BottomNav
        activeTab={activeTab}
        hasPendingJob={Boolean(pendingJob)}
        onSelectTab={setActiveTab}
        onPreloadTab={(tab) => {
          if (tab === "generate") {
            void lazyGenerateScreen.load().catch(() => {});
          } else if (tab === "settings") {
            void lazySettingsScreen.load().catch(() => {});
          }
        }}
      />
      </div>

      {prepSong && !activePlay && (
        <div
          aria-hidden={prepOccluded ? "true" : undefined}
          inert={prepOccluded}
          className="absolute inset-0 z-40"
        >
          <SongPrepSheet
            key={prepSong.id}
            song={prepSong}
            personalBests={personalBests}
            defaultScrollSpeed={settings.scrollSpeed}
            defaultScrollDirection={settings.scrollDirection}
            audioOffsetMs={settings.audioOffsetMs}
            initialDifficulty={prepInitialDifficulty}
            exporting={exportingSongId === prepSong.id}
            isOccluded={prepOccluded}
            onChangeScrollSpeed={(speed) => void handleChangeScrollSpeed(speed)}
            onChangeScrollDirection={(dir) => void handleChangeScrollDirection(dir)}
            onChangeAudioOffset={(val) => void handleChangeOffset(val)}
            onEditSong={setEditSong}
            onExportSong={(s) => void handleExportSong(s)}
            onBack={() => {
              setEditSong(null);
              setPrepSong(null);
              setPrepInitialDifficulty(undefined);
            }}
            onPlay={handleLaunchPlay}
          />
        </div>
      )}

      {editSong && !activePlay && (
        <ChunkErrorBoundary
          resetKey={editSong.id}
          backPriority={BACK_PRIORITY.EDIT_SHEET}
          dismissLabel="Close"
          onRetry={() => lazySongEditSheet.reset()}
          onDismiss={() => setEditSong(null)}
        >
          <Suspense
            fallback={
              <OverlayLoadingFallback
                label="Loading song info"
                backPriority={BACK_PRIORITY.EDIT_SHEET}
                onCancel={() => setEditSong(null)}
              />
            }
          >
            <SongEditSheetComp
              key={editSong.id}
              song={editSong}
              personalBests={personalBests}
              exporting={exportingSongId === editSong.id}
              saving={savingEdit}
              onClose={() => setEditSong(null)}
              onSave={handleSaveSongEdit}
              onExportSong={(s) => void handleExportSong(s)}
              onResetScores={handleResetScores}
              onDeleteSong={handleDeleteSong}
            />
          </Suspense>
        </ChunkErrorBoundary>
      )}

      {audioSyncOpen && !activePlay && (
        <ChunkErrorBoundary
          resetKey="audio-sync"
          backPriority={BACK_PRIORITY.MODAL}
          dismissLabel="Close"
          onRetry={() => lazyAudioSyncModal.reset()}
          onDismiss={() => setAudioSyncOpen(false)}
        >
          <Suspense
            fallback={
              <OverlayLoadingFallback
                label="Loading audio sync"
                backPriority={BACK_PRIORITY.MODAL}
                onCancel={() => setAudioSyncOpen(false)}
              />
            }
          >
            <AudioSyncModalComp
              currentOffsetMs={settings.audioOffsetMs}
              hapticsEnabled={settings.hapticsEnabled}
              onSave={(nextMs) => {
                void handleChangeOffset(nextMs);
                setAudioSyncOpen(false);
              }}
              onClose={() => setAudioSyncOpen(false)}
            />
          </Suspense>
        </ChunkErrorBoundary>
      )}

      {activePlay && (
        <ChunkErrorBoundary
          resetKey={activePlay.launchId}
          backPriority={BACK_PRIORITY.PLAY_STAGE}
          dismissLabel="Back to library"
          onRetry={() => lazyPlayAlongScreen.reset()}
          onDismiss={() => setActivePlay(null)}
        >
          <Suspense
            fallback={
              <OverlayLoadingFallback
                label="Loading play stage"
                backPriority={BACK_PRIORITY.PLAY_STAGE}
                onCancel={() => setActivePlay(null)}
              />
            }
          >
            <PlayAlongScreenComp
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
              onChangeScrollSpeed={(speed) => {
                void handleChangeScrollSpeed(speed);
                setActivePlay((prev) =>
                  prev
                    ? { ...prev, config: { ...prev.config, scrollSpeed: speed } }
                    : prev,
                );
              }}
              onChangeScrollDirection={(dir) => {
                void handleChangeScrollDirection(dir);
                setActivePlay((prev) =>
                  prev
                    ? {
                        ...prev,
                        config: { ...prev.config, scrollDirection: dir },
                      }
                    : prev,
                );
              }}
              onRecordResult={handleRecordResult}
              onStatusToast={showToast}
              onSelectDifficulty={(nextDiff) =>
                handleLaunchPlay(activePlay.song, {
                  ...activePlay.config,
                  difficulty: nextDiff,
                })
              }
              onPlayManually={(nextDiff) =>
                handleLaunchPlay(activePlay.song, {
                  ...activePlay.config,
                  difficulty: nextDiff,
                  autoplay: false,
                })
              }
              onOpenSongSetup={() => {
                const song = activePlay.song;
                const prevDiff = activePlay.config.difficulty;
                setActivePlay(null);
                setPrepInitialDifficulty(prevDiff);
                setPrepSong(song);
              }}
              onExit={() => setActivePlay(null)}
            />
          </Suspense>
        </ChunkErrorBoundary>
      )}

      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className={
          toast
            ? "sc-toast-offset absolute left-1/2 -translate-x-1/2 z-[60] max-w-[calc(100%-2rem)] px-4 py-2.5 rounded-xl bg-[#0E1525]/95 border border-[#38BDF8]/40 text-[13px] font-medium text-[#F8FAFC] shadow-2xl text-center pointer-events-none"
            : "sr-only"
        }
      >
        {toast ?? ""}
      </div>
    </div>
  );

  if (isNative) {
    return appShell;
  }

  return <div className="sc-preview-backdrop">{appShell}</div>;
}
