import { App } from "@capacitor/app";
import { Capacitor } from "@capacitor/core";
import { base64ToUint8Array } from "@chart/SmPackager";
import type { PendingJobRecord, UserSongMeta } from "../types/song";
import {
  isCloudApiError,
  pollMobileJobUntilDone,
  type CloudClientOptions,
  type JobPollResponse,
} from "./cloudApi";
import {
  isSafePendingRelPath,
  libraryStore,
  type LibraryStore,
} from "./libraryStore";
import {
  createDefaultPreferencesAdapter,
  type PreferencesAdapter,
} from "./settingsStore";
import { UserFacingError } from "./userError";

function safeDecodeBase64(b64?: string | null): Uint8Array | null {
  if (typeof b64 !== "string" || !b64.trim()) return null;
  try {
    return base64ToUint8Array(b64);
  } catch {
    return null;
  }
}

const PENDING_JOB_KEY = "sc_mobile_pending_job_v1";

export class PendingJobStore {
  private readonly prefs: PreferencesAdapter;

  constructor(prefs: PreferencesAdapter = createDefaultPreferencesAdapter()) {
    this.prefs = prefs;
  }

  async load(): Promise<PendingJobRecord | null> {
    const raw = await this.prefs.get(PENDING_JOB_KEY);
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw) as Partial<PendingJobRecord> | null;
      if (
        !parsed ||
        typeof parsed !== "object" ||
        Array.isArray(parsed) ||
        typeof parsed.jobId !== "string" ||
        !parsed.jobId.trim() ||
        typeof parsed.localAudioPath !== "string" ||
        !parsed.localAudioPath.trim() ||
        typeof parsed.audioFilename !== "string" ||
        !parsed.audioFilename.trim()
      ) {
        return null;
      }
      const localAudioPath = parsed.localAudioPath.trim();
      if (!isSafePendingRelPath(localAudioPath)) {
        return null;
      }
      const rec: PendingJobRecord = {
        jobId: parsed.jobId.trim(),
        localAudioPath,
        audioFilename: parsed.audioFilename.trim(),
        audioMimeType:
          typeof parsed.audioMimeType === "string" && parsed.audioMimeType.trim()
            ? parsed.audioMimeType.trim()
            : "audio/mpeg",
        audioSizeBytes:
          typeof parsed.audioSizeBytes === "number" &&
          Number.isFinite(parsed.audioSizeBytes) &&
          parsed.audioSizeBytes >= 0
            ? parsed.audioSizeBytes
            : 0,
        title:
          typeof parsed.title === "string" && parsed.title.trim()
            ? parsed.title.trim()
            : parsed.audioFilename.trim(),
        createdAt:
          typeof parsed.createdAt === "number" &&
          Number.isFinite(parsed.createdAt) &&
          parsed.createdAt > 0
            ? parsed.createdAt
            : Date.now(),
      };
      if (typeof parsed.artist === "string" && parsed.artist.trim()) {
        rec.artist = parsed.artist.trim();
      }
      if (
        typeof parsed.customJacketPath === "string" &&
        isSafePendingRelPath(parsed.customJacketPath.trim())
      ) {
        rec.customJacketPath = parsed.customJacketPath.trim();
      }
      if (
        typeof parsed.customJacketFilename === "string" &&
        parsed.customJacketFilename.trim()
      ) {
        rec.customJacketFilename = parsed.customJacketFilename.trim();
      }
      return rec;
    } catch {
      return null;
    }
  }

  async save(record: PendingJobRecord): Promise<void> {
    await this.prefs.set(PENDING_JOB_KEY, JSON.stringify(record));
  }

  async clear(): Promise<void> {
    await this.prefs.remove(PENDING_JOB_KEY);
  }
}

export async function finalizePendingJob(
  record: PendingJobRecord,
  poll: JobPollResponse,
  deps: {
    store?: LibraryStore;
    pending?: PendingJobStore;
  } = {},
): Promise<UserSongMeta> {
  const store = deps.store ?? libraryStore;
  const pending = deps.pending ?? pendingJobStore;

  const exists = await store.hasPendingAudio(record.localAudioPath);
  if (!exists) {
    if (record.customJacketPath) {
      await store.deletePendingAudio(record.customJacketPath).catch(() => undefined);
    }
    await pending.clear();
    throw new UserFacingError(
      "We could not find your song file on this device. Please select the song again.",
    );
  }
  if (typeof poll.sm_text !== "string" || !poll.sm_text.trim()) {
    throw new UserFacingError("Could not build a chart for this song. Please try again.");
  }

  const customJacketBytes = record.customJacketPath
    ? await store.readPendingAudio(record.customJacketPath)
    : null;

  const savedMeta = await store.saveGeneratedSong({
    title: record.title || poll.title || record.audioFilename,
    customTitle: record.title,
    customSubtitle: record.artist,
    smText: poll.sm_text,
    audioSourcePath: record.localAudioPath,
    audioSizeBytes: record.audioSizeBytes,
    audioFilename: record.audioFilename,
    audioMimeType: record.audioMimeType,
    bpm: poll.bpm,
    bannerData: safeDecodeBase64(poll.banner_b64),
    backgroundData: safeDecodeBase64(poll.background_b64),
    jacketData: safeDecodeBase64(poll.jacket_b64),
    jacketFilename: poll.jacket_filename || undefined,
    customJacketBytes: customJacketBytes ?? undefined,
    customJacketFilename: record.customJacketFilename,
  });

  if (record.customJacketPath) {
    await store.deletePendingAudio(record.customJacketPath).catch(() => undefined);
  }

  await pending.clear();
  return savedMeta;
}

export function isTerminalPendingJobError(err: unknown): boolean {
  if (!isCloudApiError(err)) return false;
  return (
    err.status === 404 ||
    err.status === 410 ||
    (err.status === undefined && err.code === "server")
  );
}

export async function resumePendingJob(
  record: PendingJobRecord,
  deps: {
    store?: LibraryStore;
    pending?: PendingJobStore;
    cloud?: CloudClientOptions;
    signal?: AbortSignal;
    onProgress?: (info: { attempt: number; status: JobPollResponse["status"] }) => void;
    onSaving?: () => void;
    pollIntervalMs?: number;
    maxAttempts?: number;
    sleepFn?: (ms: number) => Promise<void>;
  } = {},
): Promise<UserSongMeta> {
  const store = deps.store ?? libraryStore;
  const pending = deps.pending ?? pendingJobStore;

  try {
    const completed = await pollMobileJobUntilDone(record.jobId, {
      ...deps.cloud,
      signal: deps.signal,
      onProgress: deps.onProgress,
      pollIntervalMs: deps.pollIntervalMs,
      maxAttempts: deps.maxAttempts,
      sleepFn: deps.sleepFn,
    });
    deps.onSaving?.();
    return await finalizePendingJob(record, completed, { store, pending });
  } catch (err) {
    if (isTerminalPendingJobError(err)) {
      await store.deletePendingAudio(record.localAudioPath).catch(() => undefined);
      if (record.customJacketPath) {
        await store.deletePendingAudio(record.customJacketPath).catch(() => undefined);
      }
      await pending.clear();
    }
    throw err;
  }
}

/**
 * Listens for Android foreground resume via @capacitor/app appStateChange.
 * Returns an async cleanup function.
 */
export function subscribeAppResume(onResume: () => void): () => void {
  if (!Capacitor.isNativePlatform()) {
    if (typeof document === "undefined") {
      return () => {};
    }
    const handler = () => {
      if (document.visibilityState === "visible") onResume();
    };
    document.addEventListener("visibilitychange", handler);
    return () => document.removeEventListener("visibilitychange", handler);
  }

  let removed = false;
  let removeFn: (() => Promise<void>) | null = null;
  void App.addListener("appStateChange", ({ isActive }) => {
    if (isActive && !removed) {
      onResume();
    }
  })
    .then((handle) => {
      if (removed) {
        void handle.remove().catch(() => {});
      } else {
        removeFn = () => handle.remove().catch(() => {});
      }
    })
    .catch(() => {});

  return () => {
    removed = true;
    if (removeFn) void removeFn();
  };
}

export const pendingJobStore = new PendingJobStore();
