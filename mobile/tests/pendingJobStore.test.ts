import { describe, expect, it } from "vitest";
import {
  LibraryStore,
  type SongFileStorageAdapter,
} from "../src/services/libraryStore";
import {
  PendingJobStore,
  finalizePendingJob,
  resumePendingJob,
} from "../src/services/pendingJobStore";
import type { PreferencesAdapter } from "../src/services/settingsStore";

function makeMemoryEnv() {
  const prefMap = new Map<string, string>();
  const fileMap = new Map<string, Uint8Array | string>();

  const prefs: PreferencesAdapter = {
    async get(k) {
      return prefMap.get(k) ?? null;
    },
    async set(k, v) {
      prefMap.set(k, v);
    },
    async remove(k) {
      prefMap.delete(k);
    },
  };

  const moveCalls: Array<[string, string]> = [];
  const readBinaryCalls: string[] = [];

  const files: SongFileStorageAdapter = {
    async writeBinary(p, b) {
      fileMap.set(p, new Uint8Array(b));
      return p;
    },
    async readBinary(p) {
      readBinaryCalls.push(p);
      const v = fileMap.get(p);
      return v instanceof Uint8Array ? v : null;
    },
    async writeText(p, t) {
      fileMap.set(p, t);
      return p;
    },
    async readText(p) {
      const v = fileMap.get(p);
      return typeof v === "string" ? v : null;
    },
    async getPlayableUrl(p) {
      return `file://${p}`;
    },
    async moveFile(fromPath, toPath) {
      moveCalls.push([fromPath, toPath]);
      const v = fileMap.get(fromPath);
      if (!(v instanceof Uint8Array)) {
        throw new Error(`Missing source: ${fromPath}`);
      }
      fileMap.set(toPath, v);
      fileMap.delete(fromPath);
      return toPath;
    },
    async fileExists(p) {
      return fileMap.has(p);
    },
    async deleteDir(dir) {
      for (const k of Array.from(fileMap.keys())) {
        if (k.startsWith(`${dir}/`)) fileMap.delete(k);
      }
    },
    async deleteFile(p) {
      fileMap.delete(p);
    },
    async clearCache() {},
  };

  return {
    prefs,
    files,
    fileMap,
    moveCalls,
    readBinaryCalls,
    library: new LibraryStore(prefs, files),
    pending: new PendingJobStore(prefs),
  };
}

describe("pendingJobStore", () => {
  it("persists and resumes a pending job, saving chart offline and cleaning up pending audio", async () => {
    const env = makeMemoryEnv();
    const audioPath = await env.library.savePendingAudio(
      "job-99",
      new Uint8Array([9, 8, 7, 6]),
      "mp3",
    );
    const record = {
      jobId: "job-99",
      localAudioPath: audioPath,
      audioFilename: "resume.mp3",
      audioMimeType: "audio/mpeg",
      audioSizeBytes: 4,
      title: "Resume Track",
      createdAt: 500,
    };
    await env.pending.save(record);
    expect(await env.pending.load()).toEqual(record);

    let savingCalledBeforeMove = false;
    const saved = await resumePendingJob(record, {
      store: env.library,
      pending: env.pending,
      sleepFn: async () => {},
      onSaving: () => {
        savingCalledBeforeMove = env.moveCalls.length === 0;
      },
      cloud: {
        fetchImpl: (async () =>
          new Response(
            JSON.stringify({
              status: "completed",
              title: "Resume Track",
              bpm: 150,
              sm_text: "#TITLE:Resume Track;\n#BPMS:0.000=150.000;",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          )) as typeof fetch,
      },
    });

    expect(savingCalledBeforeMove).toBe(true);
    expect(saved.title).toBe("Resume Track");
    expect(saved.bpm).toBe(150);
    expect(env.readBinaryCalls).toEqual([]);
    expect(env.moveCalls.length).toBe(1);
    expect(env.moveCalls[0][0]).toBe(audioPath);
    expect(env.moveCalls[0][1]).toMatch(/^songs\/song-.*\/audio\.mp3$/);
    expect(await env.pending.load()).toBeNull();
    expect(env.fileMap.has(audioPath)).toBe(false);
    expect((await env.library.listUserSongsMeta()).length).toBe(1);
  });

  it("clears pending job and audio when backend reports failed status", async () => {
    const env = makeMemoryEnv();
    const audioPath = await env.library.savePendingAudio(
      "job-fail",
      new Uint8Array([1, 2]),
      "ogg",
    );
    const record = {
      jobId: "job-fail",
      localAudioPath: audioPath,
      audioFilename: "bad.ogg",
      audioMimeType: "audio/ogg",
      audioSizeBytes: 2,
      title: "Bad Track",
      createdAt: 600,
    };
    await env.pending.save(record);

    await expect(
      resumePendingJob(record, {
        store: env.library,
        pending: env.pending,
        sleepFn: async () => {},
        cloud: {
          fetchImpl: (async () =>
            new Response(
              JSON.stringify({ status: "failed", error: "Chart generation failed" }),
              { status: 200, headers: { "Content-Type": "application/json" } },
            )) as typeof fetch,
        },
      }),
    ).rejects.toThrow("Chart generation failed");

    expect(await env.pending.load()).toBeNull();
    expect(env.fileMap.has(audioPath)).toBe(false);
  });

  it("preserves pending job and local audio on transient 503 and 429 poll errors", async () => {
    const env = makeMemoryEnv();
    const audioPath = await env.library.savePendingAudio(
      "job-transient",
      new Uint8Array([3, 4, 5]),
      "mp3",
    );
    const record = {
      jobId: "job-transient",
      localAudioPath: audioPath,
      audioFilename: "keep.mp3",
      audioMimeType: "audio/mpeg",
      audioSizeBytes: 3,
      title: "Keep Track",
      createdAt: 700,
    };
    await env.pending.save(record);

    await expect(
      resumePendingJob(record, {
        store: env.library,
        pending: env.pending,
        sleepFn: async () => {},
        maxAttempts: 3,
        cloud: {
          fetchImpl: (async () => new Response("Service Unavailable", { status: 503 })) as typeof fetch,
        },
      }),
    ).rejects.toMatchObject({
      status: 503,
      code: "server",
      message: "Could not check chart progress right now. Please try again.",
    });

    expect(await env.pending.load()).toEqual(record);
    expect(env.fileMap.has(audioPath)).toBe(true);

    await expect(
      resumePendingJob(record, {
        store: env.library,
        pending: env.pending,
        sleepFn: async () => {},
        maxAttempts: 1,
        cloud: {
          fetchImpl: (async () => new Response("Too Many Requests", { status: 429 })) as typeof fetch,
        },
      }),
    ).rejects.toMatchObject({
      status: 429,
      code: "quota",
      message: "Could not check chart progress right now. Please try again.",
    });

    expect(await env.pending.load()).toEqual(record);
    expect(env.fileMap.has(audioPath)).toBe(true);
  });

  it("clears pending job and local audio on terminal 404 response", async () => {
    const env = makeMemoryEnv();
    const audioPath = await env.library.savePendingAudio(
      "job-gone",
      new Uint8Array([7, 8]),
      "wav",
    );
    const record = {
      jobId: "job-gone",
      localAudioPath: audioPath,
      audioFilename: "gone.wav",
      audioMimeType: "audio/wav",
      audioSizeBytes: 2,
      title: "Gone Track",
      createdAt: 800,
    };
    await env.pending.save(record);

    await expect(
      resumePendingJob(record, {
        store: env.library,
        pending: env.pending,
        sleepFn: async () => {},
        maxAttempts: 1,
        cloud: {
          fetchImpl: (async () => new Response("Not Found", { status: 404 })) as typeof fetch,
        },
      }),
    ).rejects.toMatchObject({
      status: 404,
      code: "server",
      message: "Could not check chart progress right now. Please try again.",
    });

    expect(await env.pending.load()).toBeNull();
    expect(env.fileMap.has(audioPath)).toBe(false);
  });

  it("still clears pending job on terminal error even if deleting local staging audio rejects", async () => {
    const env = makeMemoryEnv();
    const record = {
      jobId: "job-broken-fs",
      localAudioPath: "pending/job-broken-fs.mp3",
      audioFilename: "broken.mp3",
      audioMimeType: "audio/mpeg",
      audioSizeBytes: 12,
      title: "Broken FS Track",
      createdAt: 900,
    };
    await env.pending.save(record);

    const failingStore = new LibraryStore(env.prefs, {
      ...env.files,
      async deleteFile() {
        throw new Error("EIO: storage delete failed");
      },
    });

    await expect(
      resumePendingJob(record, {
        store: failingStore,
        pending: env.pending,
        sleepFn: async () => {},
        maxAttempts: 1,
        cloud: {
          fetchImpl: (async () =>
            new Response("Gone", { status: 410 })) as typeof fetch,
        },
      }),
    ).rejects.toMatchObject({ status: 410 });

    // Must never leave a zombie pending-job banner when file deletion throws
    expect(await env.pending.load()).toBeNull();
  });

  it("rejects corrupted array JSON in PendingJobStore.load()", async () => {
    const env = makeMemoryEnv();
    await env.prefs.set("sc_mobile_pending_job_v1", "[]");
    expect(await env.pending.load()).toBeNull();
  });

  it("sanitizes negative/non-finite numeric fields and whitespace jacket paths in PendingJobStore.load()", async () => {
    const env = makeMemoryEnv();
    await env.prefs.set(
      "sc_mobile_pending_job_v1",
      JSON.stringify({
        jobId: " job-clean ",
        localAudioPath: " pending/job-clean.mp3 ",
        audioFilename: " song.mp3 ",
        audioSizeBytes: -42,
        createdAt: 0,
        artist: "  Synth Artist  ",
        customJacketPath: "   ",
        customJacketFilename: "   ",
      }),
    );
    const loaded = await env.pending.load();
    expect(loaded).not.toBeNull();
    expect(loaded?.jobId).toBe("job-clean");
    expect(loaded?.audioSizeBytes).toBe(0);
    expect(loaded?.createdAt).toBeGreaterThan(0);
    expect(loaded?.artist).toBe("Synth Artist");
    expect(loaded?.customJacketPath).toBeUndefined();
    expect(loaded?.customJacketFilename).toBeUndefined();
  });

  it("deletes orphaned customJacketPath when pending local audio is missing during finalizePendingJob", async () => {
    const env = makeMemoryEnv();
    const jacketPath = await env.library.savePendingAudio(
      "job-orphan-jacket",
      new Uint8Array([0x89, 0x50, 0x4e, 0x47]),
      "png",
    );
    const record = {
      jobId: "job-orphan",
      localAudioPath: "pending/missing-audio.mp3",
      audioFilename: "missing.mp3",
      audioMimeType: "audio/mpeg",
      audioSizeBytes: 100,
      title: "Orphan Track",
      customJacketPath: jacketPath,
      customJacketFilename: "cover.png",
      createdAt: 1000,
    };
    await env.pending.save(record);

    await expect(
      finalizePendingJob(
        record,
        { status: "completed", sm_text: "#TITLE:Orphan;" },
        { store: env.library, pending: env.pending },
      ),
    ).rejects.toThrow("We could not find your song file on this device.");

    expect(await env.pending.load()).toBeNull();
    expect(env.fileMap.has(jacketPath)).toBe(false);
  });

  it("rejects unconfined localAudioPath/customJacketPath in load() and never deletes songs/ files during finalizePendingJob", async () => {
    const env = makeMemoryEnv();
    await env.files.writeBinary("songs/song-1/audio.mp3", new Uint8Array([1, 2, 3]));

    // Unconfined localAudioPath -> load() returns null
    await env.prefs.set(
      "sc_mobile_pending_job_v1",
      JSON.stringify({
        jobId: "j-escape",
        localAudioPath: "songs/song-1/audio.mp3",
        audioFilename: "a.mp3",
      }),
    );
    expect(await env.pending.load()).toBeNull();

    // Traversal customJacketPath is dropped while valid pending localAudioPath is kept
    await env.prefs.set(
      "sc_mobile_pending_job_v1",
      JSON.stringify({
        jobId: "j-jacket-escape",
        localAudioPath: "pending/j-jacket-escape.mp3",
        audioFilename: "a.mp3",
        customJacketPath: "songs/song-1/audio.mp3",
      }),
    );
    const loaded = await env.pending.load();
    expect(loaded?.localAudioPath).toBe("pending/j-jacket-escape.mp3");
    expect(loaded?.customJacketPath).toBeUndefined();

    // Even if a direct caller passes an unconfined customJacketPath, finalizePendingJob refuses to delete outside pending/
    await expect(
      finalizePendingJob(
        {
          jobId: "j-direct",
          localAudioPath: "pending/missing.mp3",
          audioFilename: "a.mp3",
          audioMimeType: "audio/mpeg",
          audioSizeBytes: 3,
          title: "Direct",
          customJacketPath: "songs/song-1/audio.mp3",
          createdAt: 1000,
        },
        { status: "completed", sm_text: "#TITLE:Direct;" },
        { store: env.library, pending: env.pending },
      ),
    ).rejects.toThrow("We could not find your song file on this device.");
    expect(env.fileMap.has("songs/song-1/audio.mp3")).toBe(true);
  });
});
