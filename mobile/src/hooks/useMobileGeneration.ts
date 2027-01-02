import { useCallback, useEffect, useRef, useState } from "react";
import { KeepAwake } from "@capacitor-community/keep-awake";
import type { GeneratePhase } from "../screens/GenerateScreen";
import {
  isFilePickerCanceledError,
  pickAndValidateAudio,
  type PickedAudioFile,
  type PickedCoverImage,
} from "../services/audioPick";
import { createMobileJob } from "../services/cloudApi";
import { libraryStore, resolveJacketExt } from "../services/libraryStore";
import {
  pendingJobStore,
  resumePendingJob,
  subscribeAppResume,
} from "../services/pendingJobStore";
import { toFriendlyMobileError } from "../services/userError";
import type { LibrarySong, PendingJobRecord } from "../types/song";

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

export interface UseMobileGenerationOptions {
  isNative: boolean;
  refreshLibrary: () => Promise<LibrarySong[]>;
  showToast: (msg: string) => void;
  onSavedPlayable: (playable: LibrarySong | null) => void;
}

export interface MobileGenerationController {
  genPhase: GeneratePhase;
  selectedAudio: PickedAudioFile | null;
  customTitle: string;
  customArtist: string;
  customCover: PickedCoverImage | null;
  genElapsedSec: number;
  genStatusHint: string;
  genError: string | null;
  pendingJob: PendingJobRecord | null;
  setCustomTitle: (value: string) => void;
  setCustomArtist: (value: string) => void;
  setCustomCover: (cover: PickedCoverImage | null) => void;
  handlePickAudio: () => Promise<void>;
  handleStartGenerate: () => Promise<void>;
  handleClearSelected: () => void;
  handleResumePending: () => void;
  handleDiscardPending: () => Promise<void>;
}

export function useMobileGeneration({
  isNative,
  refreshLibrary,
  showToast,
  onSavedPlayable,
}: UseMobileGenerationOptions): MobileGenerationController {
  const [genPhase, setGenPhase] = useState<GeneratePhase>("idle");
  const [selectedAudio, setSelectedAudio] = useState<PickedAudioFile | null>(
    null,
  );
  const [customTitle, setCustomTitle] = useState<string>("");
  const [customArtist, setCustomArtist] = useState<string>("");
  const [customCover, setCustomCover] = useState<PickedCoverImage | null>(null);
  const [genElapsedSec, setGenElapsedSec] = useState<number>(0);
  const [genStatusHint, setGenStatusHint] = useState<string>(
    "Usually takes under a minute.",
  );
  const [genError, setGenError] = useState<string | null>(null);
  const [pendingJob, setPendingJob] = useState<PendingJobRecord | null>(null);

  const resumingRef = useRef<boolean>(false);
  const startingRef = useRef<boolean>(false);
  const customCoverUrlRef = useRef<string | undefined>(undefined);

  useEffect(() => {
    const prev = customCoverUrlRef.current;
    customCoverUrlRef.current = customCover?.previewUrl;
    if (prev && prev !== customCover?.previewUrl) {
      revokeCoverPreview(prev);
    }
  }, [customCover]);

  useEffect(() => {
    void pendingJobStore
      .load()
      .then(setPendingJob)
      .catch(() => {});
    return () => {
      revokeCoverPreview(customCoverUrlRef.current);
      customCoverUrlRef.current = undefined;
    };
  }, []);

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
        onSavedPlayable(playable);
      } catch (err) {
        setGenError(
          toFriendlyMobileError(
            err,
            "Could not finish making your chart. Please try again.",
          ),
        );
        const stillPending = await pendingJobStore.load().catch(() => null);
        setPendingJob(stillPending);
      } finally {
        resumingRef.current = false;
        setGenPhase("idle");
      }
    },
    [onSavedPlayable, refreshLibrary, showToast],
  );

  // Auto-resume active pending job when user switches back to the app
  useEffect(() => {
    return subscribeAppResume(() => {
      if (resumingRef.current || startingRef.current) return;
      void pendingJobStore
        .load()
        .then((rec) => {
          if (rec && !resumingRef.current && !startingRef.current) {
            setPendingJob(rec);
            void runResume(rec);
          }
        })
        .catch(() => {});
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
    if (!selectedAudio || resumingRef.current || startingRef.current) return;
    startingRef.current = true;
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
        const jacketExt = resolveJacketExt(customCover.filename).replace(
          /^\./,
          "",
        );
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
        await libraryStore
          .deletePendingAudio(localAudioPath)
          .catch(() => undefined);
      }
      if (customJacketPath) {
        await libraryStore
          .deletePendingAudio(customJacketPath)
          .catch(() => undefined);
      }
      setGenError(
        toFriendlyMobileError(
          err,
          "Could not start making your chart. Please try again.",
        ),
      );
      setGenPhase("idle");
    } finally {
      startingRef.current = false;
    }
  }, [customArtist, customCover, customTitle, runResume, selectedAudio]);

  const handleDiscardPending = useCallback(async () => {
    if (!pendingJob || resumingRef.current || startingRef.current) return;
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

  const handleClearSelected = useCallback(() => {
    setSelectedAudio(null);
    setCustomTitle("");
    setCustomArtist("");
    setCustomCover(null);
    setGenError(null);
  }, []);

  const handleResumePending = useCallback(() => {
    if (pendingJob && !resumingRef.current && !startingRef.current) {
      void runResume(pendingJob);
    }
  }, [pendingJob, runResume]);

  return {
    genPhase,
    selectedAudio,
    customTitle,
    customArtist,
    customCover,
    genElapsedSec,
    genStatusHint,
    genError,
    pendingJob,
    setCustomTitle,
    setCustomArtist,
    setCustomCover,
    handlePickAudio,
    handleStartGenerate,
    handleClearSelected,
    handleResumePending,
    handleDiscardPending,
  };
}
