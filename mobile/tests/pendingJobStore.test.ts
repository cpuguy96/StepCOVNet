import { describe, expect, it } from "vitest";
import {
  LibraryStore,
  type SongFileStorageAdapter,
} from "../src/services/libraryStore";
import {
  PendingJobStore,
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

  const files: SongFileStorageAdapter = {
    async writeBinary(p, b) {
      fileMap.set(p, new Uint8Array(b));
      return p;
    },
    async readBinary(p) {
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

    const saved = await resumePendingJob(record, {
      store: env.library,
      pending: env.pending,
      sleepFn: async () => {},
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

    expect(saved.title).toBe("Resume Track");
    expect(saved.bpm).toBe(150);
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
});
