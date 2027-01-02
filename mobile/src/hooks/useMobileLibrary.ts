import { useCallback, useEffect, useMemo, useState } from "react";
import type { FinishResultMeta } from "@chart/chartConstants";
import type { GameSummary } from "@chart/GameEngine";
import type { SongEditPatch } from "../screens/SongEditSheet";
import { exportSongAsSmZip, isShareCanceledError } from "../services/exportSm";
import {
  libraryStore,
  loadStarterLibrarySongs,
} from "../services/libraryStore";
import { DEFAULT_SETTINGS, settingsStore } from "../services/settingsStore";
import { toFriendlyMobileError } from "../services/userError";
import type {
  AppSettings,
  LibrarySong,
  PersonalBest,
  ScrollDirection,
} from "../types/song";

export interface UseMobileLibraryOptions {
  showToast: (msg: string) => void;
  onSongUpdated: (updated: LibrarySong) => void;
  onSongDeleted: (songId: string) => void;
}

export interface MobileLibraryController {
  songs: LibrarySong[];
  userSongCount: number;
  personalBests: Record<string, PersonalBest>;
  settings: AppSettings;
  storageBytes: number;
  loadingLibrary: boolean;
  savingEdit: boolean;
  exportingSongId: string | null;
  clearingCache: boolean;
  refreshLibrary: () => Promise<LibrarySong[]>;
  handleExportSong: (song: LibrarySong) => Promise<void>;
  handleSaveSongEdit: (
    song: LibrarySong,
    patch: SongEditPatch,
  ) => Promise<boolean>;
  handleResetScores: (song: LibrarySong) => Promise<void>;
  handleDeleteSong: (song: LibrarySong) => Promise<void>;
  handleChangeOffset: (nextOffsetMs: number) => Promise<void>;
  handleToggleHaptics: (enabled: boolean) => Promise<void>;
  handleChangeScrollDirection: (direction: ScrollDirection) => Promise<void>;
  handleChangeScrollSpeed: (speed: number) => Promise<void>;
  handleClearCache: () => Promise<void>;
  handleRecordResult: (
    songId: string,
    summary: GameSummary,
    meta: FinishResultMeta,
  ) => void;
}

export function useMobileLibrary({
  showToast,
  onSongUpdated,
  onSongDeleted,
}: UseMobileLibraryOptions): MobileLibraryController {
  const [songs, setSongs] = useState<LibrarySong[]>([]);
  const [personalBests, setPersonalBests] = useState<
    Record<string, PersonalBest>
  >({});
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [storageBytes, setStorageBytes] = useState<number>(0);
  const [loadingLibrary, setLoadingLibrary] = useState<boolean>(true);
  const [savingEdit, setSavingEdit] = useState<boolean>(false);
  const [exportingSongId, setExportingSongId] = useState<string | null>(null);
  const [clearingCache, setClearingCache] = useState<boolean>(false);

  const refreshLibrary = useCallback(async (): Promise<LibrarySong[]> => {
    try {
      const [starters, userMetas, bests, bytes] = await Promise.all([
        loadStarterLibrarySongs().catch(() => [] as LibrarySong[]),
        libraryStore.listUserSongsMeta(),
        libraryStore.getAllPersonalBests(),
        libraryStore.getStorageUsageBytes(),
      ]);
      const loadedUserSongs = (
        await Promise.all(
          userMetas.map((m) => libraryStore.loadUserSongForPlay(m)),
        )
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

  useEffect(() => {
    void refreshLibrary().catch(() => {});
    void settingsStore
      .load()
      .then(setSettings)
      .catch(() => {});
  }, [refreshLibrary]);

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
    async (song: LibrarySong, patch: SongEditPatch): Promise<boolean> => {
      setSavingEdit(true);
      try {
        const updated = await libraryStore.updateUserSong(song.id, patch);
        if (!updated) {
          showToast("Could not find song to update.");
          return false;
        }
        const refreshedSongs = await refreshLibrary();
        const refreshedMatch =
          refreshedSongs.find((s) => s.id === song.id) ?? null;
        if (refreshedMatch) {
          onSongUpdated(refreshedMatch);
        }
        showToast(`Updated "${updated.title}".`);
        return true;
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not save changes. Please try again.",
          ),
        );
        return false;
      } finally {
        setSavingEdit(false);
      }
    },
    [onSongUpdated, refreshLibrary, showToast],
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
          toFriendlyMobileError(
            err,
            "Could not reset scores. Please try again.",
          ),
        );
      }
    },
    [showToast],
  );

  const handleDeleteSong = useCallback(
    async (song: LibrarySong) => {
      try {
        await libraryStore.deleteUserSong(song.id);
        onSongDeleted(song.id);
        await refreshLibrary();
        showToast(`Deleted "${song.title}".`);
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not delete song. Please try again.",
          ),
        );
      }
    },
    [onSongDeleted, refreshLibrary, showToast],
  );

  const handleChangeOffset = useCallback(
    async (nextOffsetMs: number) => {
      try {
        const saved = await settingsStore.setAudioOffsetMs(nextOffsetMs);
        setSettings(saved);
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not save audio sync. Please try again.",
          ),
        );
      }
    },
    [showToast],
  );

  const handleToggleHaptics = useCallback(
    async (enabled: boolean) => {
      try {
        const saved = await settingsStore.setHapticsEnabled(enabled);
        setSettings(saved);
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not save vibration setting. Please try again.",
          ),
        );
      }
    },
    [showToast],
  );

  const handleChangeScrollDirection = useCallback(
    async (direction: ScrollDirection) => {
      try {
        const saved = await settingsStore.setScrollDirection(direction);
        setSettings(saved);
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not save scroll direction. Please try again.",
          ),
        );
      }
    },
    [showToast],
  );

  const handleChangeScrollSpeed = useCallback(
    async (speed: number) => {
      try {
        const saved = await settingsStore.setScrollSpeed(speed);
        setSettings(saved);
      } catch (err) {
        showToast(
          toFriendlyMobileError(
            err,
            "Could not save scroll speed. Please try again.",
          ),
        );
      }
    },
    [showToast],
  );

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
        })
        .catch(() => {});
    },
    [showToast],
  );

  const userSongCount = useMemo(
    () => songs.filter((s) => !s.isStarter).length,
    [songs],
  );

  return {
    songs,
    userSongCount,
    personalBests,
    settings,
    storageBytes,
    loadingLibrary,
    savingEdit,
    exportingSongId,
    clearingCache,
    refreshLibrary,
    handleExportSong,
    handleSaveSongEdit,
    handleResetScores,
    handleDeleteSong,
    handleChangeOffset,
    handleToggleHaptics,
    handleChangeScrollDirection,
    handleChangeScrollSpeed,
    handleClearCache,
    handleRecordResult,
  };
}
