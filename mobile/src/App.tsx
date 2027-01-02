import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { type DifficultyName } from "@chart/SmParser";
import { configurePlaybackAudioSession } from "@chart/chartConstants";
import { BottomNav } from "./components/BottomNav";
import {
  ChunkErrorBoundary,
  OverlayLoadingFallback,
  TabLoadingFallback,
  createRetryableLazy,
} from "./components/ChunkErrorBoundary";
import { useMobileGeneration } from "./hooks/useMobileGeneration";
import { useMobileLibrary } from "./hooks/useMobileLibrary";
import { LibraryScreen } from "./screens/LibraryScreen";
import type { SongEditPatch } from "./screens/SongEditSheet";
import { SongPrepSheet } from "./screens/SongPrepSheet";
import type { LibrarySong, PlayLaunchConfig, TabId } from "./types/song";
import {
  BACK_PRIORITY,
  installBackNavigationRoot,
  useBackHandler,
} from "./services/backNavigation";
import { personalBestKey } from "./services/libraryStore";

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

export default function App() {
  const isNative = Capacitor.isNativePlatform();
  const [activeTab, setActiveTab] = useState<TabId>("library");
  const [prepSong, setPrepSong] = useState<LibrarySong | null>(null);
  const [prepInitialDifficulty, setPrepInitialDifficulty] =
    useState<DifficultyName | undefined>(undefined);
  const [editSong, setEditSong] = useState<LibrarySong | null>(null);
  const [activePlay, setActivePlay] = useState<ActivePlaySession | null>(null);
  const [audioSyncOpen, setAudioSyncOpen] = useState<boolean>(false);

  const [toast, setToast] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const sharedAudioRef = useRef<HTMLAudioElement | null>(null);
  const audioUnlockSeqRef = useRef<number>(0);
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

  const handleSongUpdated = useCallback((updated: LibrarySong) => {
    setPrepSong((prev) => (prev?.id === updated.id ? updated : prev));
  }, []);

  const prepSongId = prepSong?.id ?? null;
  const handleSongDeleted = useCallback(
    (songId: string) => {
      if (prepSongId === songId) {
        setPrepSong(null);
        setPrepInitialDifficulty(undefined);
      }
      setEditSong((prev) => (prev?.id === songId ? null : prev));
      setActivePlay((prev) => (prev?.song.id === songId ? null : prev));
    },
    [prepSongId],
  );

  const lib = useMobileLibrary({
    showToast,
    onSongUpdated: handleSongUpdated,
    onSongDeleted: handleSongDeleted,
  });

  const handleSavedGeneratedSong = useCallback(
    (playable: LibrarySong | null) => {
      setActiveTab("library");
      if (playable) {
        setActivePlay(null);
        setEditSong(null);
        setAudioSyncOpen(false);
        setPrepInitialDifficulty(undefined);
        setPrepSong(playable);
      }
    },
    [],
  );

  const gen = useMobileGeneration({
    isNative,
    refreshLibrary: lib.refreshLibrary,
    showToast,
    onSavedPlayable: handleSavedGeneratedSong,
  });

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

  // Toast timer & shared audio teardown on unmount
  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      if (sharedAudioRef.current) {
        sharedAudioRef.current.pause();
        sharedAudioRef.current.removeAttribute("src");
        sharedAudioRef.current.load();
        sharedAudioRef.current = null;
      }
    };
  }, []);

  const saveSongEditAction = lib.handleSaveSongEdit;
  const handleSaveSongEdit = useCallback(
    async (song: LibrarySong, patch: SongEditPatch) => {
      const saved = await saveSongEditAction(song, patch);
      if (saved) {
        setEditSong(null);
      }
    },
    [saveSongEditAction],
  );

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
              songs={lib.songs}
              personalBests={lib.personalBests}
              loading={lib.loadingLibrary}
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
                  phase={gen.genPhase}
                  selectedAudio={gen.selectedAudio}
                  customTitle={gen.customTitle}
                  customArtist={gen.customArtist}
                  customCover={gen.customCover}
                  elapsedSec={gen.genElapsedSec}
                  statusHint={gen.genStatusHint}
                  errorMsg={gen.genError}
                  pendingJob={gen.pendingJob}
                  onChangeTitle={gen.setCustomTitle}
                  onChangeArtist={gen.setCustomArtist}
                  onChangeCover={gen.setCustomCover}
                  onPickAudio={() => void gen.handlePickAudio()}
                  onStartGenerate={() => void gen.handleStartGenerate()}
                  onClearSelected={gen.handleClearSelected}
                  onResumePending={gen.handleResumePending}
                  onDiscardPending={() => void gen.handleDiscardPending()}
                />
              )}
              {activeTab === "settings" && (
                <SettingsScreenComp
                  settings={lib.settings}
                  storageBytes={lib.storageBytes}
                  userSongCount={lib.userSongCount}
                  clearingCache={lib.clearingCache}
                  onChangeOffset={(val) => void lib.handleChangeOffset(val)}
                  onToggleHaptics={(enabled) =>
                    void lib.handleToggleHaptics(enabled)
                  }
                  onChangeScrollDirection={(dir) =>
                    void lib.handleChangeScrollDirection(dir)
                  }
                  onChangeScrollSpeed={(speed) =>
                    void lib.handleChangeScrollSpeed(speed)
                  }
                  onClearCache={() => void lib.handleClearCache()}
                  onOpenAudioSync={() => setAudioSyncOpen(true)}
                />
              )}
            </Suspense>
          </ChunkErrorBoundary>
        </main>

        <BottomNav
          activeTab={activeTab}
          hasPendingJob={Boolean(gen.pendingJob)}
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
            personalBests={lib.personalBests}
            defaultScrollSpeed={lib.settings.scrollSpeed}
            defaultScrollDirection={lib.settings.scrollDirection}
            audioOffsetMs={lib.settings.audioOffsetMs}
            initialDifficulty={prepInitialDifficulty}
            exporting={lib.exportingSongId === prepSong.id}
            isOccluded={prepOccluded}
            onChangeScrollSpeed={(speed) =>
              void lib.handleChangeScrollSpeed(speed)
            }
            onChangeScrollDirection={(dir) =>
              void lib.handleChangeScrollDirection(dir)
            }
            onChangeAudioOffset={(val) => void lib.handleChangeOffset(val)}
            onEditSong={setEditSong}
            onExportSong={(s) => void lib.handleExportSong(s)}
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
              personalBests={lib.personalBests}
              audioOffsetMs={lib.settings.audioOffsetMs}
              exporting={lib.exportingSongId === editSong.id}
              saving={lib.savingEdit}
              onClose={() => setEditSong(null)}
              onSave={handleSaveSongEdit}
              onExportSong={(s) => void lib.handleExportSong(s)}
              onResetScores={lib.handleResetScores}
              onDeleteSong={lib.handleDeleteSong}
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
              currentOffsetMs={lib.settings.audioOffsetMs}
              hapticsEnabled={lib.settings.hapticsEnabled}
              onSave={(nextMs) => {
                void lib.handleChangeOffset(nextMs);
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
              audioOffsetMs={lib.settings.audioOffsetMs}
              hapticsEnabled={lib.settings.hapticsEnabled}
              currentBest={
                lib.personalBests[
                  personalBestKey(
                    activePlay.song.id,
                    activePlay.config.difficulty,
                  )
                ] ?? null
              }
              preUnlockedAudio={sharedAudioRef.current}
              onChangeAudioOffset={(val) => void lib.handleChangeOffset(val)}
              onChangeScrollSpeed={(speed) => {
                void lib.handleChangeScrollSpeed(speed);
                setActivePlay((prev) =>
                  prev
                    ? {
                        ...prev,
                        config: { ...prev.config, scrollSpeed: speed },
                      }
                    : prev,
                );
              }}
              onChangeScrollDirection={(dir) => {
                void lib.handleChangeScrollDirection(dir);
                setActivePlay((prev) =>
                  prev
                    ? {
                        ...prev,
                        config: { ...prev.config, scrollDirection: dir },
                      }
                    : prev,
                );
              }}
              onRecordResult={lib.handleRecordResult}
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
