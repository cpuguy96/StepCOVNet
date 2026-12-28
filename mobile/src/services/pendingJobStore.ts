import { App } from "@capacitor/app";
import { Capacitor } from "@capacitor/core";
import { base64ToUint8Array } from "@chart/SmPackager";
import type { PendingJobRecord, UserSongMeta } from "../types/song";
import {
  pollMobileJobUntilDone,
  type CloudClientOptions,
  type JobPollResponse,
} from "./cloudApi";
import { libraryStore, type LibraryStore } from "./libraryStore";
import {
  createDefaultPreferencesAdapter,
  type PreferencesAdapter,
} from "./settingsStore";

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
      const parsed = JSON.parse(raw) as Partial<PendingJobRecord>;
      if (!parsed.jobId || !parsed.localAudioPath || !parsed.audioFilename) {
        return null;
      }
      return {
        jobId: parsed.jobId,
        localAudioPath: parsed.localAudioPath,
        audioFilename: parsed.audioFilename,
        audioMimeType: parsed.audioMimeType || "audio/mpeg",
        audioSizeBytes:
          typeof parsed.audioSizeBytes === "number" ? parsed.audioSizeBytes : 0,
        title: parsed.title || parsed.audioFilename,
        createdAt:
          typeof parsed.createdAt === "number" ? parsed.createdAt : Date.now(),
      };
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

  const audioBytes = await store.readPendingAudio(record.localAudioPath);
  if (!audioBytes || audioBytes.byteLength === 0) {
    await pending.clear();
    throw new Error("Local audio copy was removed before the chart finished saving.");
  }
  if (!poll.sm_text) {
    throw new Error("Finished job did not include chart data.");
  }

  const savedMeta = await store.saveGeneratedSong({
    title: poll.title || record.title,
    smText: poll.sm_text,
    audioBytes,
    audioFilename: record.audioFilename,
    audioMimeType: record.audioMimeType,
    bpm: poll.bpm,
    bannerData: poll.banner_b64 ? base64ToUint8Array(poll.banner_b64) : null,
    backgroundData: poll.background_b64
      ? base64ToUint8Array(poll.background_b64)
      : null,
    jacketData: poll.jacket_b64 ? base64ToUint8Array(poll.jacket_b64) : null,
    jacketFilename: poll.jacket_filename || undefined,
  });

  await store.deletePendingAudio(record.localAudioPath);
  await pending.clear();
  return savedMeta;
}

export async function resumePendingJob(
  record: PendingJobRecord,
  deps: {
    store?: LibraryStore;
    pending?: PendingJobStore;
    cloud?: CloudClientOptions;
    signal?: AbortSignal;
    onProgress?: (info: { attempt: number; status: JobPollResponse["status"] }) => void;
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
    return await finalizePendingJob(record, completed, { store, pending });
  } catch (err) {
    const message = err instanceof Error ? err.message : "";
    if (
      message !== "Cancelled" &&
      (message.includes("failed") || message.includes("404") || message.includes("not found"))
    ) {
      await store.deletePendingAudio(record.localAudioPath);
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
}

export const pendingJobStore = new PendingJobStore();
