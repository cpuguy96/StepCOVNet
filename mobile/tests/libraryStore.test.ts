import { describe, expect, it } from "vitest";
import {
  LibraryStore,
  personalBestKey,
  shouldReplacePersonalBest,
  type SongFileStorageAdapter,
} from "../src/services/libraryStore";
import type { PreferencesAdapter } from "../src/services/settingsStore";

const SAMPLE_SM = `#TITLE:Neon Pulse;
#ARTIST:Test;
#MUSIC:song.mp3;
#OFFSET:0;
#BPMS:0.000=128.000;
#NOTES:
     dance-single:
     :
     Easy:
     3:
     0,0,0,0,0:
1000
0000
0000
0000
;
#NOTES:
     dance-single:
     :
     Hard:
     8:
     0,0,0,0,0:
1000
0100
0010
0001
;
`;

function createMemoryAdapters(): {
  prefs: PreferencesAdapter;
  files: SongFileStorageAdapter;
  rawFiles: Map<string, Uint8Array | string>;
} {
  const prefMap = new Map<string, string>();
  const rawFiles = new Map<string, Uint8Array | string>();

  const prefs: PreferencesAdapter = {
    async get(key) {
      return prefMap.get(key) ?? null;
    },
    async set(key, value) {
      prefMap.set(key, value);
    },
    async remove(key) {
      prefMap.delete(key);
    },
  };

  const files: SongFileStorageAdapter = {
    async writeBinary(relPath, bytes) {
      rawFiles.set(relPath, new Uint8Array(bytes));
      return `mem://${relPath}`;
    },
    async readBinary(relPath) {
      const val = rawFiles.get(relPath);
      return val instanceof Uint8Array ? val : null;
    },
    async writeText(relPath, text) {
      rawFiles.set(relPath, text);
      return `mem://${relPath}`;
    },
    async readText(relPath) {
      const val = rawFiles.get(relPath);
      return typeof val === "string" ? val : null;
    },
    async getPlayableUrl(relPath) {
      return `https://localhost/_capacitor_file_/${relPath}`;
    },
    async deleteDir(relDir) {
      const prefix = `${relDir}/`;
      for (const k of Array.from(rawFiles.keys())) {
        if (k.startsWith(prefix)) rawFiles.delete(k);
      }
    },
    async deleteFile(relPath) {
      rawFiles.delete(relPath);
    },
    async clearCache() {},
  };

  return { prefs, files, rawFiles };
}

describe("libraryStore", () => {
  it("saves generated song assets, loads playable metadata, and deletes cleanly", async () => {
    const { prefs, files, rawFiles } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    const saved = await store.saveGeneratedSong({
      id: "song-1",
      title: "Neon Pulse",
      smText: SAMPLE_SM,
      audioBytes: new Uint8Array([10, 20, 30, 40]),
      audioFilename: "neon.mp3",
      audioMimeType: "audio/mpeg",
      bannerData: new Uint8Array([1, 2, 3]),
      backgroundData: new Uint8Array([4, 5, 6]),
      createdAt: 1000,
    });

    expect(saved.bpm).toBe(128);
    expect(saved.difficulties).toEqual([
      { difficulty: "Easy", meter: 3 },
      { difficulty: "Hard", meter: 8 },
    ]);
    expect(rawFiles.has("songs/song-1/audio.mp3")).toBe(true);
    expect(rawFiles.has("songs/song-1/chart.sm")).toBe(true);
    expect(rawFiles.has("songs/song-1/banner.png")).toBe(true);
    expect(rawFiles.has("songs/song-1/background.png")).toBe(true);
    expect(await store.getStorageUsageBytes()).toBe(4);

    const playable = await store.loadUserSongForPlay(saved);
    expect(playable?.title).toBe("Neon Pulse");
    expect(playable?.audioUrl).toContain("songs/song-1/audio.mp3");
    expect(playable?.bannerUrl).toContain("songs/song-1/banner.png");

    await store.recordPersonalBest({
      songId: "song-1",
      difficulty: "Hard",
      accuracyPct: 92.4,
      grade: "A",
      maxCombo: 44,
    });
    expect((await store.getAllPersonalBests())[personalBestKey("song-1", "Hard")]).toBeDefined();

    await store.deleteUserSong("song-1");
    expect(await store.listUserSongsMeta()).toEqual([]);
    expect(rawFiles.size).toBe(0);
    expect(await store.getAllPersonalBests()).toEqual({});
  });

  it("updates personal best only when accuracy improves or combo breaks a tie", async () => {
    const { prefs, files } = createMemoryAdapters();
    const store = new LibraryStore(prefs, files);

    expect(shouldReplacePersonalBest(undefined, { accuracyPct: 80, maxCombo: 10 })).toBe(true);

    const first = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 88.2,
      grade: "A",
      maxCombo: 30,
      updatedAt: 100,
    });
    expect(first.updated).toBe(true);

    const worse = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 85.0,
      grade: "B",
      maxCombo: 90,
      updatedAt: 200,
    });
    expect(worse.updated).toBe(false);
    expect(worse.best.bestAccuracy).toBe(88.2);

    const tieBetterCombo = await store.recordPersonalBest({
      songId: "s",
      difficulty: "Medium",
      accuracyPct: 88.2,
      grade: "A",
      maxCombo: 42,
      updatedAt: 300,
    });
    expect(tieBetterCombo.updated).toBe(true);
    expect(tieBetterCombo.best.bestMaxCombo).toBe(42);
  });
});
